"""CPU unit tests for tools/vllm_aot_warmup.py using a local mock OpenAI HTTP server."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

import vllm_aot_warmup as warmup


def test_make_tiny_png_data_uri_valid_png() -> None:
    uri = warmup._make_tiny_png_data_uri(width=32, height=32)
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"

    # Parse chunks and verify every CRC32
    pos = 8
    chunks: dict[bytes, bytes] = {}
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        data = raw[pos + 8 : pos + 8 + length]
        crc = struct.unpack(">I", raw[pos + 8 + length : pos + 12 + length])[0]
        assert (zlib.crc32(ctype + data) & 0xFFFFFFFF) == crc
        chunks[ctype] = data
        pos += 12 + length

    assert b"IHDR" in chunks and b"IDAT" in chunks and b"IEND" in chunks
    w, h, bit_depth, color_type = struct.unpack(">IIBB", chunks[b"IHDR"][:10])
    assert (w, h, bit_depth, color_type) == (32, 32, 8, 2)
    decompressed = zlib.decompress(chunks[b"IDAT"])
    assert len(decompressed) == 32 * (1 + 32 * 3)


def test_build_prefix_scales_deterministically() -> None:
    p_small = warmup._build_prefix(512)
    p_large = warmup._build_prefix(4600)
    assert p_small == warmup._build_prefix(512)
    assert len(p_large) > len(p_small) * 6
    assert "[0000]" in p_large


class _MockState:
    def __init__(self, support_vision: bool = True, fail_health_first: int = 1) -> None:
        self.support_vision = support_vision
        self.fail_health_first = fail_health_first
        self.health_calls = 0
        self.chat_payloads: list[dict[str, Any]] = []
        self.lock = threading.Lock()


def _start_mock_server(state: _MockState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                with state.lock:
                    state.health_calls += 1
                    ok = state.health_calls > state.fail_health_first
                self.send_response(200 if ok else 503)
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = json.dumps({
                    "data": [{"id": "Qwen4-35B-A3B-UD-Q6_K_XL", "max_model_len": 163840}]
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode())
            with state.lock:
                state.chat_payloads.append(payload)

            # Detect multimodal Stage 4 request
            is_vision = any(
                isinstance(m.get("content"), list) for m in payload.get("messages", [])
            )
            if is_vision and not state.support_vision:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"vision unsupported"}')
                return

            reply = "blue" if is_vision else "READY"
            body = json.dumps({
                "choices": [{"message": {"content": reply}}],
                "usage": {
                    "prompt_tokens": 5005,
                    "completion_tokens": 8,
                    "prompt_tokens_details": {"cached_tokens": 2048},
                },
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


@pytest.mark.parametrize("support_vision", [True, False])
def test_end_to_end_aot_warmup_stages(support_vision: bool) -> None:
    state = _MockState(support_vision=support_vision, fail_health_first=1)
    srv, base_url = _start_mock_server(state)
    try:
        wait_s = warmup._wait_health(base_url, timeout_s=10.0)
        assert wait_s >= 0.0
        assert state.health_calls >= 2

        model, max_len = warmup._discover_model(base_url)
        assert model == "Qwen4-35B-A3B-UD-Q6_K_XL"
        assert max_len == 163840

        asyncio.run(warmup._run_warmup(base_url, model, long_tokens=512, concurrency=2))

        # Stage 1 (1) + Stage 2 (2) + Stage 2b (1) + Stage 3 (1) + Stage 4 (1) = 6 requests
        assert len(state.chat_payloads) == 6
        assert any(p.get("temperature") == 0.7 for p in state.chat_payloads)
        assert any(
            isinstance(m.get("content"), list)
            for p in state.chat_payloads
            for m in p.get("messages", [])
        )
    finally:
        srv.shutdown()
        srv.server_close()
