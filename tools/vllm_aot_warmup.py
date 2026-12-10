#!/usr/bin/env python3
"""Model-agnostic vLLM startup health-check and AOT Triton kernel warmup.

Waits for /health, inspects /v1/models, and executes a compact 3-stage warmup
sequence designed to trigger all lazy Triton/CUDA specializations before real
user traffic hits:
  1. Long prompt (~4,600 tokens, greedy, max_tokens=16): crosses sparse-attention
     thresholds (e.g. QSA >2048) and writes multiple aligned recurrent/Mamba blocks.
  2. Concurrent B=2 follow-up sharing the exact Stage-1 prefix (+200 unique tokens,
     T=0.7, max_tokens=16): exercises prefix-cache / Mamba-align copy & spec replay,
     sparse top-k rejection, and non-greedy rejection sampling.
  3. Short sanity ping (<=64 tokens, greedy, max_tokens=8): verifies clean reply.

Safe to run as a systemd ExecStartPost= hook or manual post-launch gate for any
model (Q4S GGUF/NVFP4, Q27 NVFP4, Inkling-2-Mini, or vanilla vLLM).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from typing import Any


def _http_get_json(url: str, timeout: float = 5.0) -> Any:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_health(base_url: str, timeout_s: float) -> float:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3.0) as resp:
                if resp.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"vllm_aot_warmup: {health_url} not ready after {timeout_s:.0f}s")


def _discover_model(base_url: str) -> tuple[str, int]:
    data = _http_get_json(f"{base_url.rstrip('/')}/v1/models", timeout=10.0)
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"vllm_aot_warmup: /v1/models returned empty list: {data}")
    m0 = models[0]
    return str(m0["id"]), int(m0.get("max_model_len") or 32768)


def _post_chat_sync(base_url: str, payload: dict[str, Any], timeout: float = 120.0) -> tuple[int, str, dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
        msg = (obj.get("choices") or [{}])[0].get("message") or {}
        text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        return resp.status, text, obj.get("usage") or {}


def _make_tiny_png_data_uri(width: int = 32, height: int = 32) -> str:
    """Create a valid minimal RGB PNG data URI with zero external dependencies."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + (b"\x40\x80\xc0" * width) for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows, level=1))
        + _chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _build_prefix(target_tokens: int) -> str:
    # Deterministic technical text (~5.0 chars/token in Qwen4 BPE) so Stage 1 cleanly
    # exceeds 4096 tokens (>=2 full 2048-tok blocks + sparse QSA threshold).
    unit = (
        "module warmup_block: verifies sparse attention indexing, aligned recurrent "
        "checkpoint replay, prefix block hash continuity, and speculative verify paths.\n"
    )
    reps = max(8, int((target_tokens * 5.2) / len(unit)))
    return "".join(f"[{i:04d}] {unit}" for i in range(reps))


async def _run_warmup(base_url: str, model: str, long_tokens: int, concurrency: int) -> None:
    prefix = _build_prefix(long_tokens)
    loop = asyncio.get_running_loop()

    # Stage 1: Cold long prompt (>2048 sparse threshold + >=2 aligned 2048-tok Mamba blocks)
    t0 = time.perf_counter()
    p1 = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Warmup health check. Reply briefly."},
            {"role": "user", "content": prefix + "\nSummarize status in one short sentence."},
        ],
        "max_tokens": 16,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    st1, txt1, u1 = await loop.run_in_executor(None, _post_chat_sync, base_url, p1, 180.0)
    dt1 = time.perf_counter() - t0
    assert st1 == 200 and len(txt1.strip()) > 0, f"Stage 1 failed: status={st1} txt={txt1!r}"
    print(
        f"[vllm_aot_warmup] Stage 1 (long cold): {dt1:.2f}s "
        f"(prompt={u1.get('prompt_tokens')}, comp={u1.get('completion_tokens')})",
        flush=True,
    )

    # Stage 2: Concurrent B>=2 prefix-hit follow-ups with non-greedy sampling
    t1 = time.perf_counter()
    coros = []
    for i in range(max(2, concurrency)):
        uniq_tail = f"\nFollow-up query #{i}: " + " ".join(
            f"check_item_{i}_{j}" for j in range(60)
        ) + "\nReply with OK and the query number."
        p2 = {
            "model": model,
            "messages": [
                {"role": "system", "content": "Warmup health check. Reply briefly."},
                {"role": "user", "content": prefix + uniq_tail},
            ],
            "max_tokens": 16,
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        coros.append(loop.run_in_executor(None, _post_chat_sync, base_url, p2, 180.0))
    res2 = await asyncio.gather(*coros)
    dt2 = time.perf_counter() - t1
    for idx, (st, txt, _) in enumerate(res2):
        assert st == 200 and len(txt.strip()) > 0, f"Stage 2[{idx}] failed: status={st}"
    cached_list = [
        (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        for _, _, u in res2
    ]
    print(
        f"[vllm_aot_warmup] Stage 2 (B={len(res2)} prefix-hit + T=0.7): {dt2:.2f}s "
        f"(cached_tokens={cached_list})",
        flush=True,
    )

    # Stage 2b: Exact Stage-1 repeat (guaranteed M=1 single-token uncached tail -> PLE M=1 kernel)
    p2b = dict(p1, max_tokens=4)
    st2b, txt2b, u2b = await loop.run_in_executor(None, _post_chat_sync, base_url, p2b, 60.0)
    assert st2b == 200 and len(txt2b.strip()) > 0, f"Stage 2b failed: status={st2b}"

    # Stage 3: Short latency/health verification + 1-token M=1 prefix-tail probe
    t2 = time.perf_counter()
    p3 = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly: READY"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    st3, txt3, _ = await loop.run_in_executor(None, _post_chat_sync, base_url, p3, 60.0)
    dt3 = time.perf_counter() - t2
    assert st3 == 200 and len(txt3.strip()) > 0, f"Stage 3 failed: status={st3}"

    # Stage 4 (best-effort): Tiny 32x32 PNG vision warmup (auto-skips on text-only models)
    t3 = time.perf_counter()
    vision_note = "skipped (text-only)"
    try:
        p4 = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _make_tiny_png_data_uri(32, 32)}},
                        {"type": "text", "text": "One word color?"},
                    ],
                }
            ],
            "max_tokens": 4,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        st4, txt4, _ = await loop.run_in_executor(None, _post_chat_sync, base_url, p4, 60.0)
        if st4 == 200:
            vision_note = f"OK ({(time.perf_counter() - t3):.2f}s -> {txt4.strip()[:24]!r})"
    except urllib.error.HTTPError as exc:
        if exc.code not in (400, 422):
            vision_note = f"ignored HTTP {exc.code}"
    except Exception as exc:
        vision_note = f"ignored ({type(exc).__name__})"

    dt_tot = dt1 + dt2 + dt3 + (time.perf_counter() - t3)
    print(
        f"[vllm_aot_warmup] Stage 3 (short ping): {dt3*1000:.0f}ms -> {txt3.strip()[:40]!r} | "
        f"Stage 4 (vision): {vision_note} | TOTAL AOT warmup={dt_tot:.2f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="vLLM startup health-check + AOT Triton warmup")
    ap.add_argument("--base-url", default="http://127.0.0.1:8001")
    ap.add_argument("--timeout", type=float, default=300.0, help="Seconds to wait for /health")
    ap.add_argument("--long-tokens", type=int, default=4600, help="Target prompt length for sparse/align warmup")
    ap.add_argument("--concurrency", type=int, default=2, help="Concurrent prefix-hit requests in Stage 2")
    ap.add_argument("--model", default="", help="Override model ID (auto-detected from /v1/models by default)")
    args = ap.parse_args()

    wait_s = _wait_health(args.base_url, args.timeout)
    model, max_len = _discover_model(args.base_url)
    if args.model:
        model = args.model
    long_toks = min(args.long_tokens, max(512, max_len // 4))
    print(
        f"[vllm_aot_warmup] {args.base_url} healthy after {wait_s:.1f}s | "
        f"model={model} max_model_len={max_len} warmup_long_tokens={long_toks}",
        flush=True,
    )
    asyncio.run(_run_warmup(args.base_url, model, long_toks, args.concurrency))


if __name__ == "__main__":
    main()
