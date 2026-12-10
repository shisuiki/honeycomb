#!/usr/bin/env python3
"""Prefix-cache-aware + least-in-flight DP=2 OpenAI API router for 2x TP4 vLLM replicas.

Why this instead of native vLLM --data-parallel-size 2 on MoE models:
1. Native vLLM puts MoE models into DPEngineCoreProc, which runs lockstep dummy batches
   and cross-DP all-reduces across PCIe roots even without EP=8.
2. Native DPLBAsyncMPClient routes purely by least-loaded (breaking multi-turn agent
   prefix caches across replicas).
3. Independent TP4 replicas get disjoint VLLM_V41_PIN_CORES/ENGINE CPU pinning,
   zero cross-board sync overhead, idle power downclocking on unused boards, and
   aggregated /metrics for Prometheus + collab-world dashboards.

Upgrades (v1.6.1 swarm trace analysis):
- Single JSON parse per inference request (shared between routing & LAN context cap).
- Richer multi-turn prefix affinity keys: lookup longest-first across
  `msgs[:-1]`, `msgs[:-2]` (assistant+tool turn pair), `msgs[:-3]` (2 tool results),
  `msgs[:4]`, `msgs[:2]`, plus `msgs[2:4]` fallback (robust to msg[1] image pruning),
  and record current full `msgs` so Turn T+1 matches Turn T directly.
- Text-size-scaled spill_delta: keeps short prompts balanced (`spill_delta=4`,
  single-turn `2`) while protecting warm long-context (>=32 KB text) prefixes
  from spilling to a cold replica (`spill_long_delta=8`, hard cap `15`).
- Fixed `_enforce_lan_context_cap` fast-path: strips base64 data-URI image blobs
  before estimating token count (`text_bytes * 0.6 + img_count * 2048`), avoiding
  unnecessary synchronous `/tokenize` round-trips on ~30K-token prompts and images.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import Any

import aiohttp
from aiohttp import web

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [dp2_router] %(levelname)s %(message)s",
)
log = logging.getLogger("dp2_router")

HOP_BY_HOP = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
    "x-dp-context-profile",
})

LAN_MAX_MODEL_LEN = int(os.environ.get("DP_LAN_MAX_MODEL_LEN", "98304"))
VISION_BACKENDS = frozenset(
    int(x.strip()) for x in os.environ.get("DP_VISION_BACKENDS", "").split(",") if x.strip().isdigit()
)
LONG_TEXT_BYTES = int(os.environ.get("DP_LONG_TEXT_BYTES", "32768"))
SPILL_LONG_DELTA = int(os.environ.get("DP_SPILL_LONG_DELTA", "8"))
MAX_VISUAL_TOKENS_PER_IMG = int(os.environ.get("DP_MAX_VISUAL_TOKENS_PER_IMG", "2048"))

AVG_METRIC_SUBSTRS = (
    "kv_cache_usage_perc",
    "gpu_cache_usage_perc",
    "cpu_cache_usage_perc",
    "prefix_cache_hit_rate",
)

PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|NaN|[+-]?Inf)$"
)


def _scan_text_and_images(obj: Any) -> tuple[int, int]:
    """Return (non-base64 text UTF-8 byte estimate, image count) without re-serializing blobs."""
    text_bytes = 0
    img_count = 0
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if cur.startswith("data:image/") and len(cur) > 256:
                # Base64-encoded image payload; counted via image token budget, not text bytes.
                continue
            text_bytes += len(cur.encode("utf-8", "ignore"))
        elif isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, dict):
            t = cur.get("type")
            if t in ("image_url", "input_image", "image") or "image_url" in cur:
                img_count += 1
            for k, v in cur.items():
                if k == "url" and isinstance(v, str) and v.startswith("data:image/"):
                    continue
                if k == "data" and isinstance(v, str) and len(v) > 256 and cur.get("type") == "base64":
                    continue
                stack.append(v)
    return text_bytes, img_count


class PrefixDP2Router:
    def __init__(
        self,
        backends: list[str],
        max_cache: int = 8192,
        ttl_s: float = 1800.0,
        spill_delta: int = 4,
        spill_single_delta: int = 2,
        spill_long_delta: int = SPILL_LONG_DELTA,
        long_text_bytes: int = LONG_TEXT_BYTES,
    ) -> None:
        self.backends = [b.rstrip("/") for b in backends]
        self.n = len(self.backends)
        self.healthy = [True] * self.n
        self.in_flight = [0] * self.n
        self.req_counts = [0] * self.n
        self.prefix_hits = 0
        self.prefix_misses = 0
        self.tokenize_bypasses = 0
        self.tokenize_calls = 0
        self.rr_cursor = 0
        self.max_cache = max_cache
        self.ttl_s = ttl_s
        self.spill_delta = spill_delta
        self.spill_single_delta = spill_single_delta
        self.spill_long_delta = spill_long_delta
        self.long_text_bytes = long_text_bytes
        # prefix_key -> (backend_idx, last_used_monotonic)
        self.prefix_map: OrderedDict[str, tuple[int, float]] = OrderedDict()
        self.session: aiohttp.ClientSession | None = None
        self._health_task: asyncio.Task[None] | None = None

    async def start(self, _app: web.Application) -> None:
        connector = aiohttp.TCPConnector(limit=0, keepalive_timeout=60, force_close=False)
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=None)
        self.session = aiohttp.ClientSession(connector=connector, timeout=timeout, auto_decompress=False)
        await self._probe_once()
        self._health_task = asyncio.create_task(self._health_loop())

    async def close(self, _app: web.Application) -> None:
        if self._health_task is not None:
            self._health_task.cancel()
            try:
                await self._health_task
            except asyncio.CancelledError:
                pass
        if self.session is not None:
            await self.session.close()

    async def _probe_once(self) -> None:
        assert self.session is not None
        async def check(i: int) -> None:
            ok = False
            try:
                async with self.session.get(
                    f"{self.backends[i]}/health",
                    timeout=aiohttp.ClientTimeout(total=2.0),
                ) as r:
                    ok = r.status == 200
            except Exception:
                ok = False
            if ok != self.healthy[i]:
                log.warning("Backend %d (%s) health -> %s", i, self.backends[i], "UP" if ok else "DOWN")
            self.healthy[i] = ok

        await asyncio.gather(*(check(i) for i in range(self.n)))

    async def _health_loop(self) -> None:
        while True:
            await asyncio.sleep(2.0)
            await self._probe_once()

    @staticmethod
    def _hash_obj(obj: Any) -> str:
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.blake2b(raw, digest_size=12).hexdigest()

    def _extract_prefix_keys(
        self, path: str, data: dict[str, Any] | None
    ) -> tuple[list[str], list[str], bool]:
        """Return (lookup_keys_longest_first, record_keys, is_single_turn_minimal)."""
        if not isinstance(data, dict):
            return [], [], True

        lookup: list[str] = []
        record: list[str] = []
        if "messages" in data and isinstance(data["messages"], list) and data["messages"]:
            msgs = data["messages"]
            tools_sig = self._hash_obj(data["tools"]) if data.get("tools") else ""
            if data.get("system"):
                sys_sig = self._hash_obj(data["system"])
                tools_sig = f"{sys_sig}:{tools_sig}" if tools_sig else sys_sig

            def _mk(tag: str, slice_obj: Any) -> str:
                return f"{tag}:{tools_sig}:{self._hash_obj(slice_obj)}"

            # Never key solely on messages[:1] (shared system prompt) so distinct agents split evenly
            # across DP0 and DP1 on Round 1 while sticking to their assigned replica on Rounds 2..N.
            n_msgs = len(msgs)
            if n_msgs >= 3:
                # Longest-first prefix lookup covering 1-msg, 2-msg (assistant+tool), and 3-msg appends.
                seen: set[str] = set()
                for cut in (n_msgs - 1, n_msgs - 2, n_msgs - 3):
                    if cut >= 2:
                        k = _mk("m", msgs[:cut])
                        if k not in seen:
                            lookup.append(k)
                            seen.add(k)
                if n_msgs >= 5:
                    k4 = _mk("m", msgs[:4])
                    if k4 not in seen:
                        lookup.append(k4)
                        seen.add(k4)
                k2 = _mk("m", msgs[:2])
                if k2 not in seen:
                    lookup.append(k2)
                    seen.add(k2)
                # Fallback anchor on turns 2..3 (msgs[2:4]) so pruning/stripping an image in msgs[1]
                # does not break session affinity on later rounds.
                if n_msgs >= 4:
                    k24 = _mk("m24", msgs[2:4])
                    if k24 not in seen:
                        lookup.append(k24)
                        seen.add(k24)
                # Record full current history + anchor keys so the NEXT turn's msgs[:-1]/[:-2]/[:-3] hits!
                record.append(_mk("m", msgs))
                record.extend(lookup)
                return lookup, record, False
            if n_msgs == 2:
                k2 = _mk("m", msgs[:2])
                lookup.append(k2)
                record.append(k2)
                return lookup, record, False
            # Single-message prompt: key on truncated content with tighter load-spill threshold
            content = str(msgs[0].get("content", ""))[:2048]
            ks = "s:" + tools_sig + ":" + self._hash_obj([msgs[0].get("role"), content])
            return [ks], [ks], True

        if "prompt" in data:
            p = data["prompt"]
            if isinstance(p, list) and p:
                p = p[0]
            p_str = str(p)[:2048]
            kp = "p:" + self._hash_obj(p_str)
            return [kp], [kp], True

        return [], [], True

    def _record_keys(self, keys: list[str], backend_idx: int, now: float) -> None:
        for k in keys:
            self.prefix_map[k] = (backend_idx, now)
            self.prefix_map.move_to_end(k)
        while len(self.prefix_map) > self.max_cache:
            self.prefix_map.popitem(last=False)

    @staticmethod
    def _has_multimodal_content(body: bytes) -> bool:
        if not body:
            return False
        return (
            b'"image_url"' in body
            or b'"input_image"' in body
            or b'"type":"image"' in body
            or b'"type": "image"' in body
        )

    def _choose_backend(
        self,
        path: str,
        body: bytes,
        data: dict[str, Any] | None,
        text_bytes: int,
    ) -> tuple[int, bool]:
        live = [i for i in range(self.n) if self.healthy[i]]
        if not live:
            return -1, False
        needs_vision = self._has_multimodal_content(body)
        if needs_vision and VISION_BACKENDS:
            vis_live = [i for i in live if i in VISION_BACKENDS]
            if vis_live:
                live = vis_live
        live_set = set(live)
        if len(live) == 1:
            return live[0], False

        now = time.monotonic()
        lookup_keys, record_keys, is_single = self._extract_prefix_keys(path, data)
        pref: int | None = None
        for k in lookup_keys:
            entry = self.prefix_map.get(k)
            if entry is not None:
                idx, ts = entry
                if now - ts <= self.ttl_s and idx in live_set:
                    pref = idx
                    self.prefix_map.move_to_end(k)
                    break

        # Find least-loaded healthy backend (round-robin tie-break)
        best_idx = live[0]
        best_load = 10**9
        for off in range(self.n):
            i = (self.rr_cursor + off) % self.n
            if i not in live_set:
                continue
            if self.in_flight[i] < best_load:
                best_load = self.in_flight[i]
                best_idx = i

        if pref is not None:
            is_long = (not is_single) and text_bytes >= self.long_text_bytes
            if is_single:
                delta_lim = self.spill_single_delta
                hard_cap = 14
            elif is_long:
                delta_lim = self.spill_long_delta
                hard_cap = 15
            else:
                delta_lim = self.spill_delta
                hard_cap = 14
            # Keep affinity unless preferred replica is markedly more loaded than the least-loaded one
            if self.in_flight[pref] < best_load + delta_lim and self.in_flight[pref] < hard_cap:
                self.prefix_hits += 1
                self._record_keys(record_keys, pref, now)
                return pref, True

        # New conversation or overloaded preferred replica -> least-loaded + RR tie-break
        self.prefix_misses += 1
        self.rr_cursor = (best_idx + 1) % self.n
        self._record_keys(record_keys, best_idx, now)
        return best_idx, False

    async def handle_health(self, _request: web.Request) -> web.Response:
        if any(self.healthy):
            return web.Response(status=200, text="")
        return web.Response(status=503, text="no healthy backends\n")

    async def handle_dp_status(self, _request: web.Request) -> web.Response:
        return web.json_response({
            "backends": [
                {
                    "id": i,
                    "url": self.backends[i],
                    "healthy": self.healthy[i],
                    "vision": i in VISION_BACKENDS,
                    "in_flight": self.in_flight[i],
                    "requests_total": self.req_counts[i],
                }
                for i in range(self.n)
            ],
            "prefix_affinity_hits": self.prefix_hits,
            "prefix_affinity_misses": self.prefix_misses,
            "prefix_entries": len(self.prefix_map),
            "tokenize_fastpath_bypasses": self.tokenize_bypasses,
            "tokenize_calls": self.tokenize_calls,
        })

    async def handle_metrics(self, _request: web.Request) -> web.Response:
        assert self.session is not None
        async def fetch(i: int) -> str:
            if not self.healthy[i]:
                return ""
            try:
                async with self.session.get(
                    f"{self.backends[i]}/metrics",
                    timeout=aiohttp.ClientTimeout(total=3.0),
                ) as r:
                    return await r.text() if r.status == 200 else ""
            except Exception:
                return ""

        texts = await asyncio.gather(*(fetch(i) for i in range(self.n)))
        valid_texts = [t for t in texts if t]
        if not valid_texts:
            return web.Response(status=503, text="# no healthy backends\n")

        # Aggregate Prometheus exposition cleanly across replicas
        headers: dict[str, list[str]] = {}
        order: list[tuple[str, str]] = []
        vals: dict[tuple[str, str], list[float]] = {}
        for txt in valid_texts:
            for line in txt.splitlines():
                if not line:
                    continue
                if line.startswith("# HELP ") or line.startswith("# TYPE "):
                    parts = line.split(None, 3)
                    if len(parts) >= 3:
                        mname = parts[2]
                        hlist = headers.setdefault(mname, [])
                        if line not in hlist:
                            hlist.append(line)
                    continue
                if line.startswith("#"):
                    continue
                m = PROM_LINE_RE.match(line)
                if not m:
                    continue
                name, labels, raw_v = m.group(1), m.group(2) or "", m.group(3)
                try:
                    v = float(raw_v)
                except ValueError:
                    continue
                # Normalize engine index across independent replicas so sums merge cleanly
                labels_norm = re.sub(r'engine="[^"]*"', 'engine="0"', labels)
                key = (name, labels_norm)
                if key not in vals:
                    order.append(key)
                    vals[key] = []
                vals[key].append(v)

        out_lines: list[str] = []
        emitted_header: set[str] = set()
        for name, labels in order:
            if name not in emitted_header and name in headers:
                out_lines.extend(headers[name])
                emitted_header.add(name)
            vs = vals[(name, labels)]
            if any(sub in name for sub in AVG_METRIC_SUBSTRS):
                agg = sum(vs) / len(vs)
            else:
                agg = sum(vs)
            out_lines.append(f"{name}{labels} {agg:g}")

        out_lines.append("# HELP vllm_dp_router_healthy_replicas Healthy TP4 DP replicas")
        out_lines.append("# TYPE vllm_dp_router_healthy_replicas gauge")
        out_lines.append(f"vllm_dp_router_healthy_replicas {sum(1 for h in self.healthy if h)}")
        for i in range(self.n):
            out_lines.append(f'vllm_dp_router_in_flight{{replica="{i}"}} {self.in_flight[i]}')
            out_lines.append(f'vllm_dp_router_requests_total{{replica="{i}"}} {self.req_counts[i]}')
        out_lines.append(f"vllm_dp_router_prefix_affinity_hits_total {self.prefix_hits}")
        out_lines.append(f"vllm_dp_router_prefix_affinity_misses_total {self.prefix_misses}")
        out_lines.append(f"vllm_dp_router_tokenize_bypasses_total {self.tokenize_bypasses}")
        out_lines.append(f"vllm_dp_router_tokenize_calls_total {self.tokenize_calls}")
        return web.Response(
            status=200,
            text="\n".join(out_lines) + "\n",
            content_type="text/plain",
            charset="utf-8",
        )

    async def handle_reset_prefix_cache(self, request: web.Request) -> web.Response:
        assert self.session is not None
        qs = f"?{request.query_string}" if request.query_string else ""
        self.prefix_map.clear()
        async def fwd(i: int) -> int:
            if not self.healthy[i]:
                return 503
            async with self.session.post(f"{self.backends[i]}{request.path}{qs}") as r:
                await r.read()
                return r.status
        codes = await asyncio.gather(*(fwd(i) for i in range(self.n)))
        ok = all(c == 200 for c in codes)
        return web.Response(status=200 if ok else 502, text=json.dumps({"statuses": codes}))

    async def _enforce_lan_context_cap(
        self,
        idx: int,
        path: str,
        body: bytes,
        data: dict[str, Any] | None,
        text_bytes: int,
        img_count: int,
    ) -> tuple[web.Response | None, bytes]:
        """Enforce LAN_MAX_MODEL_LEN (96K) for direct LAN callers while extended gateway gets full engine max_len."""
        if LAN_MAX_MODEL_LEN <= 0 or not isinstance(data, dict):
            return None, body

        req_max = data.get("max_completion_tokens")
        max_field = "max_completion_tokens"
        if req_max is None:
            req_max = data.get("max_tokens")
            max_field = "max_tokens"
        if req_max is None:
            req_max = data.get("max_output_tokens")
            max_field = "max_output_tokens"

        if isinstance(req_max, int) and not isinstance(req_max, bool) and req_max > LAN_MAX_MODEL_LEN:
            return web.json_response(
                {
                    "object": "error",
                    "message": (
                        f"{max_field}={req_max} cannot be greater than "
                        f"max_model_len=max_total_tokens={LAN_MAX_MODEL_LEN}. "
                        f"Please request fewer output tokens."
                    ),
                    "type": "BadRequestError",
                    "param": max_field,
                    "code": 400,
                },
                status=400,
            ), body

        eff_req_max = req_max if (isinstance(req_max, int) and not isinstance(req_max, bool) and req_max > 0) else 0
        # Fast-path bypass (0ms overhead): base64 image data URIs were already excluded from
        # `text_bytes` and bounded via `img_count * MAX_VISUAL_TOKENS_PER_IMG`. Use a conservative
        # 0.6 tok/byte upper bound on text content (real English/code is ~0.25-0.35 tok/byte),
        # so 30K-token (~115 KB) coding prompts and vision payloads skip /tokenize cleanly.
        est_prompt_tokens = (text_bytes * 6) // 10 + img_count * MAX_VISUAL_TOKENS_PER_IMG + 512
        if est_prompt_tokens + eff_req_max <= LAN_MAX_MODEL_LEN:
            self.tokenize_bypasses += 1
            return None, body

        tok_payload: dict[str, Any] = {"model": data.get("model", "")}
        if path in ("/v1/chat/completions", "/v1/messages") and isinstance(data.get("messages"), list):
            msgs_for_tok = list(data["messages"])
            if path == "/v1/messages" and data.get("system"):
                sys_val = data["system"]
                sys_txt = sys_val if isinstance(sys_val, str) else json.dumps(sys_val, ensure_ascii=False)
                msgs_for_tok.insert(0, {"role": "system", "content": sys_txt})
            tok_payload["messages"] = msgs_for_tok
            if data.get("tools"):
                tok_payload["tools"] = data["tools"]
        elif path == "/v1/completions" and data.get("prompt") is not None:
            p_val = data["prompt"]
            tok_payload["prompt"] = p_val[0] if (isinstance(p_val, list) and p_val) else str(p_val)
        elif path == "/v1/responses" and data.get("input") is not None:
            inp = data["input"]
            inst = data.get("instructions")
            inp_txt = inp if isinstance(inp, str) else json.dumps(inp, ensure_ascii=False)
            if inst:
                inp_txt = str(inst) + "\n" + inp_txt
            tok_payload["prompt"] = inp_txt
        else:
            return None, body

        assert self.session is not None
        self.tokenize_calls += 1
        prompt_tokens: int | None = None
        try:
            async with self.session.post(
                f"{self.backends[idx]}/tokenize",
                json=tok_payload,
                timeout=aiohttp.ClientTimeout(total=10.0),
            ) as tr:
                if tr.status == 200:
                    tj = await tr.json()
                    cnt = tj.get("count")
                    if isinstance(cnt, int):
                        prompt_tokens = cnt
        except Exception:
            prompt_tokens = None

        if prompt_tokens is None:
            return None, body

        needed = prompt_tokens + max(eff_req_max, 1)
        if needed > LAN_MAX_MODEL_LEN:
            return web.json_response(
                {
                    "object": "error",
                    "message": (
                        f"This model's maximum context length is {LAN_MAX_MODEL_LEN} tokens. "
                        f"However, you requested {max(eff_req_max, 1)} output tokens and your prompt "
                        f"contains {prompt_tokens} input tokens, for a total of {needed} tokens. "
                        f"Please reduce the length of the input prompt or the number of requested output tokens."
                    ),
                    "type": "BadRequestError",
                    "param": "input_tokens" if prompt_tokens >= LAN_MAX_MODEL_LEN else max_field,
                    "code": 400,
                },
                status=400,
            ), body

        if eff_req_max == 0 and path in ("/v1/chat/completions", "/v1/completions"):
            rem = LAN_MAX_MODEL_LEN - prompt_tokens
            if rem > 0:
                data["max_tokens"] = rem
                body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        return None, body

    async def handle_proxy(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        body = await request.read()
        path = request.path
        qs = f"?{request.query_string}" if request.query_string else ""

        is_infer = request.method == "POST" and path in (
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
        )
        data: dict[str, Any] | None = None
        text_bytes = 0
        img_count = 0
        if is_infer:
            if body:
                try:
                    parsed = json.loads(body)
                    if isinstance(parsed, dict):
                        data = parsed
                        text_bytes, img_count = _scan_text_and_images(parsed)
                except Exception:
                    data = None
            idx, _hit = self._choose_backend(path, body, data, text_bytes)
        else:
            live = [i for i in range(self.n) if self.healthy[i]]
            idx = live[0] if live else -1

        if idx < 0:
            return web.json_response({"error": "No healthy DP backends available"}, status=503)

        is_extended = (request.headers.get("X-DP-Context-Profile") or "").strip().lower() == "extended"

        if request.method == "GET" and (path == "/v1/models" or path.startswith("/v1/models/")) and not is_extended and LAN_MAX_MODEL_LEN > 0:
            try:
                async with self.session.get(
                    f"{self.backends[idx]}{path}{qs}",
                    timeout=aiohttp.ClientTimeout(total=5.0),
                ) as up_m:
                    raw_m = await up_m.read()
                    if up_m.status == 200:
                        mj = json.loads(raw_m.decode("utf-8", "replace"))
                        if isinstance(mj, dict):
                            ml_top = mj.get("max_model_len")
                            if isinstance(ml_top, int) and ml_top > LAN_MAX_MODEL_LEN:
                                mj["max_model_len"] = LAN_MAX_MODEL_LEN
                            for item in mj.get("data") or []:
                                if isinstance(item, dict):
                                    ml = item.get("max_model_len")
                                    if isinstance(ml, int) and ml > LAN_MAX_MODEL_LEN:
                                        item["max_model_len"] = LAN_MAX_MODEL_LEN
                        return web.json_response(mj, status=200)
                    return web.Response(status=up_m.status, body=raw_m, content_type=up_m.content_type)
            except Exception as e:
                log.error("Models proxy error to backend %d: %s", idx, e)
                return web.json_response({"error": f"Upstream backend {idx} error: {e}"}, status=502)

        if is_infer and not is_extended:
            err_resp, body = await self._enforce_lan_context_cap(idx, path, body, data, text_bytes, img_count)
            if err_resp is not None:
                return err_resp

        fwd_headers = {
            k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP
        }
        url = f"{self.backends[idx]}{path}{qs}"

        if is_infer:
            self.in_flight[idx] += 1
            self.req_counts[idx] += 1
        resp = None
        try:
            async with self.session.request(
                request.method,
                url,
                headers=fwd_headers,
                data=body if body else None,
            ) as up:
                resp_headers = {
                    k: v for k, v in up.headers.items() if k.lower() not in HOP_BY_HOP
                }
                resp_headers["X-DP-Replica"] = str(idx)
                resp = web.StreamResponse(status=up.status, headers=resp_headers)
                await resp.prepare(request)
                async for chunk in up.content.iter_any():
                    if chunk:
                        await resp.write(chunk)
                await resp.write_eof()
                return resp
        except (ConnectionResetError, aiohttp.ClientConnectionError):
            # Client disconnected mid-stream; closing `up` cancels upstream generation cleanly.
            return resp if (resp is not None and resp.prepared) else web.Response(status=499)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.error("Proxy error to backend %d (%s): %s", idx, url, e)
            return web.json_response({"error": f"Upstream backend {idx} error: {e}"}, status=502)
        finally:
            if is_infer:
                self.in_flight[idx] = max(0, self.in_flight[idx] - 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--backends", nargs="+", default=["http://127.0.0.1:8011", "http://127.0.0.1:8012"])
    args = ap.parse_args()

    router = PrefixDP2Router(args.backends)
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(router.start)
    app.on_cleanup.append(router.close)
    app.router.add_get("/health", router.handle_health)
    app.router.add_get("/dp_status", router.handle_dp_status)
    app.router.add_get("/metrics", router.handle_metrics)
    app.router.add_post("/reset_prefix_cache", router.handle_reset_prefix_cache)
    app.router.add_route("*", "/{tail:.*}", router.handle_proxy)

    log.info("Starting DP=2 prefix-aware router on %s:%d -> %s", args.host, args.port, args.backends)
    web.run_app(app, host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
