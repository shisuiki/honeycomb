#!/usr/bin/env python3
"""Unified 4-panel benchmark harness for Zeagarden / 1Cat-vLLM / llama.cpp comparison cards.

Panels:
  A. agentic  - Multi-user agentic Pareto: Aggregate Output Throughput (tok/s) vs Per-User Interactivity (tok/s/user)
                over concurrent multi-turn coding-agent sessions with mixed prefill+decode and mixed KV lengths
                (4k mode: 0.5K..6K; long mode: 8K..32K, avg ~20K, tail ~31-32K).
  B. prefill  - Prefill-only across short/agentic (1x128, 1x256, 4x128) and long compute (1x1K..1x32K) regimes.
  C. decode   - Pure steady-state decode throughput (tok/s) vs concurrency C
                (measured over the active all-decoding overlap window so prefill and tail drain never pollute decode speed).
  D. kv       - Served KV cache capacity recorded from server startup metadata.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import statistics
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import httpx

CORPUS_BLOCKS = [
    (
        "In distributed consensus protocols like Raft, leader election relies on randomized "
        "election timeouts to prevent split votes across partitions. When a follower fails to "
        "receive a heartbeat within its election window, it increments its current term, transitions "
        "to candidate state, votes for itself, and dispatches RequestVote RPCs to all peer nodes. "
        "Safety requires that a candidate's log be at least as up-to-date as any majority quorum, "
        "comparing the term of the last log entry first and breaking ties by log length. Once a "
        "leader is elected, AppendEntries RPCs replicate state-machine commands and advance the "
        "commit index only for entries written in the leader's current term."
    ),
    (
        "Volta SM70 tensor cores execute warp-level matrix multiply-accumulate instructions via "
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32, consuming FP16 operands and accumulating "
        "into FP32 registers across 32 threads organized into four 8-thread quadpairs. Because HBM2 "
        "bandwidth on a Tesla V100-SXM2 peaks near 900 GB/s while FP16 tensor throughput reaches "
        "125 TFLOP/s, the arithmetic intensity ridge point sits around 139 FLOPs per byte. Weight-only "
        "quantized linear projections at small batch sizes remain strictly memory-bandwidth bound."
    ),
    (
        "```python\n"
        "def dijkstra_shortest_paths(adj: dict[int, list[tuple[int, float]]], src: int) -> dict[int, float]:\n"
        "    import heapq\n"
        "    dist: dict[int, float] = {src: 0.0}\n"
        "    pq: list[tuple[float, int]] = [(0.0, src)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in adj.get(u, ()):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
        "```\n"
        "Lazy deletion in a binary heap gives O((V + E) log V) worst-case complexity with cache-friendly arrays."
    ),
    (
        "PostgreSQL MVCC isolates concurrent readers and writers by stamping every heap tuple with "
        "xmin and xmax transaction identifiers rather than mutating rows in place. While this removes "
        "read-write lock contention under snapshot isolation, dead tuple versions accumulate until "
        "autovacuum reclaims space and updates the visibility map so index-only scans avoid heap fetches."
    ),
    (
        "Linux epoll multiplexes tens of thousands of sockets in O(1) per ready descriptor by storing "
        "interest registrations in a kernel red-black tree and appending awakened sockets onto a ready "
        "linked list. Edge-triggered mode (EPOLLET) notifies user space only on state transitions from "
        "unreadable to readable, requiring non-blocking drain loops until EAGAIN."
    ),
    (
        "Paged KV-cache allocators divide sequence attention states into fixed-size physical blocks mapped "
        "through per-request indirection tables, eliminating external fragmentation when requests arrive "
        "and finish asynchronously at widely different lengths. Prefix caching hashes complete logical "
        "blocks by token content and parent block hash, enabling copy-on-write sharing of system prompts."
    ),
    (
        "In modern compilers, Static Single Assignment (SSA) form simplifies data-flow analyses such as "
        "sparse conditional constant propagation, global value numbering, and loop-invariant code motion "
        "by ensuring every virtual register has a single static definition site. Control-flow merges insert "
        "phi nodes at dominance frontiers computed via Lengauer-Tarjan dominator trees."
    ),
    (
        "```cpp\n"
        "template <typename T>\n"
        "class LockFreeRingBuffer {\n"
        "    std::vector<T> buf_;\n"
        "    alignas(64) std::atomic<size_t> head_{0};\n"
        "    alignas(64) std::atomic<size_t> tail_{0};\n"
        "public:\n"
        "    explicit LockFreeRingBuffer(size_t cap_pow2) : buf_(cap_pow2) {}\n"
        "    bool try_push(const T& v) {\n"
        "        size_t t = tail_.load(std::memory_order_relaxed);\n"
        "        size_t next = (t + 1) & (buf_.size() - 1);\n"
        "        if (next == head_.load(std::memory_order_acquire)) return false;\n"
        "        buf_[t] = v;\n"
        "        tail_.store(next, std::memory_order_release);\n"
        "        return true;\n"
        "    }\n"
        "};\n"
        "```\n"
        "Padding head and tail atomics to separate 64-byte cache lines prevents false sharing."
    ),
]

QUESTIONS = [
    "Provide a clear engineering analysis of the failure modes, algorithmic trade-offs, and code-level mitigations for the systems described above.",
    "Write a concise technical design note comparing latency, memory footprint, and concurrency scaling across these subsystems with Python pseudocode.",
    "Explain step-by-step how to profile, diagnose, and fix tail-latency regressions in a production deployment combining these components.",
    "Summarize the architectural invariants required for correctness under concurrency and propose three targeted optimizations.",
    "Draft a focused code review identifying subtle race conditions, numerical precision hazards, and cache-locality issues with concrete fixes.",
]

AGENT_SYS = (
    "You are a senior systems engineer debugging a distributed LLM inference runtime. "
    "Analyze traces, propose targeted code changes, and explain root causes concisely."
)

AGENT_FILES = [
    "vllm/v1/core/sched/scheduler.py",
    "vllm/v1/worker/gpu/model_runner.py",
    "vllm/model_executor/layers/mamba/gdn.py",
    "vllm/v1/spec_decode/eagle.py",
    "vllm/distributed/device_communicators/cuda_communicator.py",
    "vllm/attention/backends/flash_v100.py",
    "vllm/v1/core/kv_cache_manager.py",
    "vllm/model_executor/layers/fused_moe/layer.py",
]


def build_prompt(target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    target_chars = max(120, int(target_tokens * 3.85))
    parts = [f"[Doc #{seed} | target={target_tokens} tok]\n"]
    cur = len(parts[0])
    idx = 0
    while cur < target_chars:
        blk = CORPUS_BLOCKS[rng.randrange(len(CORPUS_BLOCKS))]
        piece = f"\n## Section {idx} (ref={seed}-{idx}, id={rng.randint(10000,99999)})\n{blk}\n"
        parts.append(piece)
        cur += len(piece)
        idx += 1
    parts.append("\nTask: " + QUESTIONS[seed % len(QUESTIONS)] + "\nAnswer:\n")
    return "".join(parts)


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


@dataclass
class ReqRes:
    submit_t: float
    first_t: float | None = None
    end_t: float | None = None
    chunk_ts: list[float] = field(default_factory=list)
    prompt_toks: int = 0
    out_toks: int = 0
    text: str = ""
    err: str | None = None

    @property
    def ttft_ms(self) -> float | None:
        return None if self.first_t is None else (self.first_t - self.submit_t) * 1000.0

    @property
    def tpot_ms(self) -> float | None:
        if self.first_t is None or self.end_t is None or self.out_toks <= 1:
            return None
        return (self.end_t - self.first_t) * 1000.0 / (self.out_toks - 1)

    @property
    def itls_ms(self) -> list[float]:
        return [(b - a) * 1000.0 for a, b in zip(self.chunk_ts, self.chunk_ts[1:])]


async def call_completion(
    client: httpx.AsyncClient, base_url: str, model: str, prompt: str,
    max_tokens: int, temperature: float, ignore_eos: bool = True,
) -> ReqRes:
    r = ReqRes(submit_t=time.perf_counter())
    payload: dict[str, Any] = {
        "model": model, "prompt": prompt, "max_tokens": max_tokens,
        "temperature": temperature, "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
    }
    if temperature > 0:
        payload.update({"top_p": 0.95, "top_k": 20, "seed": 42})
    chunks: list[str] = []
    try:
        async with client.stream("POST", f"{base_url}/v1/completions", json=payload, timeout=900.0) as resp:
            if resp.status_code != 200:
                r.err = f"HTTP {resp.status_code}: {(await resp.aread()).decode('utf-8','replace')[:200]}"
                r.end_t = time.perf_counter()
                return r
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if ds == "[DONE]":
                    break
                try:
                    obj = json.loads(ds)
                except json.JSONDecodeError:
                    continue
                now = time.perf_counter()
                usage = obj.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens") is not None:
                        r.prompt_toks = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        r.out_toks = int(usage["completion_tokens"])
                ch = obj.get("choices") or []
                if ch:
                    txt = ch[0].get("text") or ""
                    if txt or (ch[0].get("finish_reason") is not None and r.first_t is None):
                        if r.first_t is None:
                            r.first_t = now
                        r.chunk_ts.append(now)
                        if txt:
                            chunks.append(txt)
        r.end_t = time.perf_counter()
        r.text = "".join(chunks)
        if r.out_toks == 0:
            r.out_toks = len(r.chunk_ts)
    except Exception as exc:
        r.err = f"{type(exc).__name__}: {exc}"
        r.end_t = time.perf_counter()
    return r


async def call_chat(
    client: httpx.AsyncClient, base_url: str, model: str,
    messages: list[dict[str, str]], max_tokens: int, temperature: float,
    ignore_eos: bool = True,
) -> ReqRes:
    r = ReqRes(submit_t=time.perf_counter())
    payload: dict[str, Any] = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": temperature, "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0:
        payload.update({"top_p": 0.95, "top_k": 20, "seed": 42})
    chunks: list[str] = []
    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload, timeout=900.0) as resp:
            if resp.status_code != 200:
                r.err = f"HTTP {resp.status_code}: {(await resp.aread()).decode('utf-8','replace')[:200]}"
                r.end_t = time.perf_counter()
                return r
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if ds == "[DONE]":
                    break
                try:
                    obj = json.loads(ds)
                except json.JSONDecodeError:
                    continue
                now = time.perf_counter()
                usage = obj.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens") is not None:
                        r.prompt_toks = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        r.out_toks = int(usage["completion_tokens"])
                ch = obj.get("choices") or []
                if ch:
                    delta = ch[0].get("delta") or {}
                    txt = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if txt or (ch[0].get("finish_reason") is not None and r.first_t is None):
                        if r.first_t is None:
                            r.first_t = now
                        r.chunk_ts.append(now)
                        if txt:
                            chunks.append(txt)
        r.end_t = time.perf_counter()
        r.text = "".join(chunks)
        if r.out_toks == 0:
            r.out_toks = len(r.chunk_ts)
    except Exception as exc:
        r.err = f"{type(exc).__name__}: {exc}"
        r.end_t = time.perf_counter()
    return r


def _agent_session_lengths(S: int, context_mode: str) -> list[int]:
    if context_mode == "long":
        # Consistent ~19-20K mean and ~30-31K tail across all concurrency levels S
        if S == 1:
            return [18432]
        if S == 2:
            return [7680, 27648]
        pat = [7680, 13312, 20480, 27648]
        return [pat[i % len(pat)] for i in range(S)]
    pat = [512, 1536, 3072, 6144]
    return [pat[i % len(pat)] for i in range(S)]


def _decode_lengths(C: int, context_mode: str, decode_ctx: int) -> list[int]:
    if context_mode == "long":
        if C == 1:
            return [18432]  # ~19-20.5K (exact midpoint of 8K..32K)
        if C == 2:
            return [27648, 7680]  # longest-first so shorter finishes prefill last
        pat = [27648, 21504, 14336, 7680]
        return sorted([pat[i % len(pat)] for i in range(C)], reverse=True)
    return [decode_ctx for _ in range(C)]


async def run_panel_a_agentic(
    client: httpx.AsyncClient, base_url: str, model: str, levels: list[int],
    context_mode: str = "4k", kv_capacity: int = 0,
) -> dict[str, Any]:
    turn_lens = [384, 512, 640] if context_mode == "long" else [128, 192, 256]
    desc = "8K..32K (avg ~20K, 1536 out/sess)" if context_mode == "long" else "0.5K..6K"
    print(f"\n=== Panel A: Multi-User Agentic Pareto (mixed prefill+decode & mixed KV {desc}, S={levels}) ===", flush=True)
    out: dict[str, Any] = {}
    for S in levels:
        sess_lens = _agent_session_lengths(S, context_mode)
        # Estimate peak simultaneous KV needed across S sessions (with 1.13x tokenizer + multi-turn margin)
        est_kv = int(sum(sess_lens) * 1.13 + S * (sum(turn_lens) + 400))
        if kv_capacity > 0 and est_kv > int(kv_capacity * 0.96):
            print(f"  S={S:2d}: SKIPPED (est_kv={est_kv:,} > 0.96 * kv_cap={kv_capacity:,})", flush=True)
            out[str(S)] = {"sessions": S, "skipped_overflow": True, "est_kv": est_kv, "kv_capacity": kv_capacity}
            continue

        all_turns: list[ReqRes] = []

        async def run_session(sess_idx: int) -> None:
            await asyncio.sleep(sess_idx * 0.12)
            fname = AGENT_FILES[sess_idx % len(AGENT_FILES)]
            init_toks = sess_lens[sess_idx]
            dossier = build_prompt(init_toks, 4000 + S * 100 + sess_idx)
            msgs = [
                {"role": "system", "content": AGENT_SYS},
                {"role": "user", "content": f"Session {sess_idx} ({fname}):\n{dossier}\nDiagnose and propose your first tool call."},
            ]
            tool_outputs = [
                f"[Tool grep_search({fname})]\n114: def admit_batch(waiting, running, budget):\n"
                f"142: chunk = min(req.rem, self.max_batched)\n"
                f"Trace(s={sess_idx}): p50 ITL=12.4ms, max stall=380ms during 4K admission. Propose the patch.",
                f"[Tool run_pytest(tests/test_{fname.split('/')[-1]})]\n"
                f"13 passed, 1 failed: test_slot_exhaustion_fallback (s={sess_idx}).\n"
                f"AssertionError: empty step emitted under KV pressure. Provide the verified final patch summary.",
            ]
            for t_idx in range(3):
                m = await call_chat(
                    client, base_url, model, msgs,
                    max_tokens=turn_lens[t_idx], temperature=0.6, ignore_eos=True,
                )
                all_turns.append(m)
                if m.err or not m.text:
                    break
                msgs.append({"role": "assistant", "content": m.text[:900]})
                if t_idx < 2:
                    msgs.append({"role": "user", "content": tool_outputs[t_idx]})

        t0 = time.perf_counter()
        await asyncio.gather(*(run_session(i) for i in range(S)))
        wall = time.perf_counter() - t0

        ok = [m for m in all_turns if m.err is None and m.first_t is not None]
        errs = [m for m in all_turns if m.err is not None or m.first_t is None]
        tot_out = sum(m.out_toks for m in ok)
        tot_in = sum(m.prompt_toks for m in ok)
        max_prompt = max((m.prompt_toks for m in ok), default=0)
        mean_prompt = statistics.mean([m.prompt_toks for m in ok]) if ok else 0.0
        tpots = [m.tpot_ms for m in ok if m.tpot_ms is not None and m.tpot_ms > 0]
        ttfts = [m.ttft_ms for m in ok if m.ttft_ms is not None]
        itls = [x for m in ok for x in m.itls_ms]
        req_tps = [1000.0 / t for t in tpots]
        agg_out = tot_out / max(wall, 1e-6)
        inter_p50 = pct(req_tps, 50)
        inter_mean = statistics.mean(req_tps) if req_tps else 0.0
        rec = {
            "sessions": S, "n_ok": len(ok), "n_err": len(errs),
            "wall_s": round(wall, 3), "total_prompt_tokens": tot_in, "total_output_tokens": tot_out,
            "mean_prompt_tokens": round(mean_prompt, 1), "max_prompt_tokens": max_prompt,
            "agg_out_tok_s": round(agg_out, 2),
            "interactivity_tok_s_p50": round(inter_p50, 2),
            "interactivity_tok_s_mean": round(inter_mean, 2),
            "ttft_ms_p50": round(pct(ttfts, 50), 1), "ttft_ms_p95": round(pct(ttfts, 95), 1),
            "itl_ms_p99": round(pct(itls, 99), 1),
        }
        out[str(S)] = rec
        print(
            f"  S={S:2d}: agg_out={agg_out:6.1f} tok/s | interactivity={inter_p50:6.1f} tok/s/user "
            f"| prompt mean/max={mean_prompt:.0f}/{max_prompt} | TTFT p50/p95={rec['ttft_ms_p50']:.0f}/{rec['ttft_ms_p95']:.0f}ms "
            f"| ITL p99={rec['itl_ms_p99']:.0f}ms | wall={wall:.1f}s | err={len(errs)}",
            flush=True,
        )
    return out


async def run_panel_b_prefill(
    client: httpx.AsyncClient, base_url: str, model: str, regimes: list[tuple[str, int, int]],
    use_chat: bool = False, kv_capacity: int = 0,
) -> dict[str, Any]:
    print(f"\n=== Panel B: Prefill-Only Across Regimes (cold non-cached, max_tokens=1, T=0, use_chat={use_chat}) ===", flush=True)
    out: dict[str, Any] = {}
    seed_base = 8000
    for name, batch_n, tok_len in regimes:
        est_kv = int(batch_n * tok_len * 1.15)
        if kv_capacity > 0 and est_kv > int(kv_capacity * 0.96):
            print(f"  {name:7s}: SKIPPED (est_kv={est_kv:,} > 0.96 * kv_cap={kv_capacity:,})", flush=True)
            out[name] = {"batch": batch_n, "target_len": tok_len, "skipped_overflow": True}
            continue
        trials_ms: list[float] = []
        trials_tps: list[float] = []
        actual_toks = 0
        errs = 0
        # Extra trials for small batched prefills so 1ms HTTP arrival splits don't skew median
        if batch_n > 1 and batch_n * tok_len <= 1024:
            n_trials = 5
        elif batch_n * tok_len <= 4096:
            n_trials = 3
        else:
            n_trials = 2
        for tr in range(n_trials):
            prompts = [build_prompt(tok_len, seed_base + tr * 17 + j) for j in range(batch_n)]
            seed_base += 50
            t0 = time.perf_counter()
            if use_chat:
                res = await asyncio.gather(*(
                    call_chat(client, base_url, model, [{"role": "user", "content": p}], 1, 0.0, True)
                    for p in prompts
                ))
            else:
                res = await asyncio.gather(*(call_completion(client, base_url, model, p, 1, 0.0, True) for p in prompts))
            wall_s = time.perf_counter() - t0
            ok = [m for m in res if m.err is None and m.first_t is not None]
            errs += len(res) - len(ok)
            if len(ok) == batch_n:
                tot_in = sum(m.prompt_toks if m.prompt_toks > 0 else tok_len for m in ok)
                actual_toks = tot_in
                if batch_n == 1:
                    lat_ms = ok[0].ttft_ms or (wall_s * 1000.0)
                else:
                    lat_ms = wall_s * 1000.0
                trials_ms.append(lat_ms)
                trials_tps.append(tot_in / (lat_ms / 1000.0))
        med_ms = statistics.median(trials_ms) if trials_ms else 0.0
        med_tps = statistics.median(trials_tps) if trials_tps else 0.0
        out[name] = {
            "batch": batch_n, "target_len": tok_len, "actual_total_tokens": actual_toks,
            "ttft_ms_median": round(med_ms, 1), "prefill_tok_s": round(med_tps, 1), "n_err": errs,
        }
        print(f"  {name:7s} (actual {actual_toks:5d} tok): {med_ms:7.1f} ms | {med_tps:7.1f} tok/s | err={errs}", flush=True)
    return out


async def run_panel_c_decode(
    client: httpx.AsyncClient, base_url: str, model: str, levels: list[int], ctx_len: int = 4096, out_len: int = 192,
    use_chat: bool = False, context_mode: str = "4k", kv_capacity: int = 0,
) -> dict[str, Any]:
    desc = "mixed 8K..32K (avg ~20K, tail ~31K)" if context_mode == "long" else f"ctx={ctx_len}"
    print(f"\n=== Panel C: Steady-State Decode vs Concurrency ({desc}, base_out={out_len}, T=0, C={levels}, use_chat={use_chat}) ===", flush=True)
    out: dict[str, Any] = {}
    for C in levels:
        lens = _decode_lengths(C, context_mode, ctx_len)
        if context_mode == "long":
            if C >= 32:
                eff_out = max(out_len, 1024)
            elif C >= 24:
                eff_out = max(out_len, 896)
            elif C >= 16:
                eff_out = max(out_len, 640)
            elif C >= 12:
                eff_out = max(out_len, 448)
            else:
                eff_out = out_len
        else:
            eff_out = out_len
        est_kv = int(sum(lens) * 1.13 + C * (eff_out + 64))
        if kv_capacity > 0 and est_kv > int(kv_capacity * 0.96):
            print(f"  C={C:2d}: SKIPPED (est_kv={est_kv:,} > 0.96 * kv_cap={kv_capacity:,})", flush=True)
            out[str(C)] = {"C": C, "skipped_overflow": True, "est_kv": est_kv, "kv_capacity": kv_capacity}
            continue
        prompts = [build_prompt(lens[i], 15000 + C * 100 + i) for i in range(C)]
        t0 = time.perf_counter()
        if use_chat:
            res = await asyncio.gather(*(
                call_chat(client, base_url, model, [{"role": "user", "content": p}], eff_out, 0.0, True)
                for p in prompts
            ))
        else:
            res = await asyncio.gather(*(call_completion(client, base_url, model, p, eff_out, 0.0, True) for p in prompts))
        wall = time.perf_counter() - t0
        ok = [m for m in res if m.err is None and m.first_t is not None and m.end_t is not None and m.out_toks > 1]
        errs = len(res) - len(ok)
        if not ok:
            out[str(C)] = {"C": C, "agg_decode_tok_s": 0.0, "per_user_tok_s": 0.0, "n_err": errs}
            print(f"  C={C:2d}: FAILED err={errs}", flush=True)
            continue
        w_start = max(m.first_t for m in ok)
        w_end = min(m.end_t for m in ok)
        per_req_rates = [(m.out_toks - 1) / max(m.end_t - m.first_t, 1e-6) for m in ok]
        sum_rate = sum(per_req_rates)
        if w_end - w_start >= 0.25 and len(ok) == C:
            in_win = 0.0
            for m in ok:
                tok_per_chunk = m.out_toks / max(len(m.chunk_ts), 1)
                cnt = sum(1 for ts in m.chunk_ts if w_start < ts <= w_end)
                in_win += cnt * tok_per_chunk
            steady_agg = in_win / (w_end - w_start)
            method = "overlap_window"
        else:
            tot_dec_toks = sum(m.out_toks - 1 for m in ok)
            dec_span = max(m.end_t for m in ok) - min(m.first_t for m in ok)
            steady_agg = tot_dec_toks / max(dec_span, 1e-6)
            method = "decode_span"
        per_user = statistics.median(per_req_rates)
        tot_prompt = sum(m.prompt_toks for m in ok)
        max_prompt = max(m.prompt_toks for m in ok)
        out[str(C)] = {
            "C": C, "n_ok": len(ok), "n_err": errs, "wall_s": round(wall, 2),
            "out_len": eff_out, "overlap_s": round(w_end - w_start, 3),
            "kv_overflow_queue": (method != "overlap_window"),
            "total_prompt_tokens": tot_prompt, "mean_prompt_tokens": round(tot_prompt / len(ok), 1),
            "max_prompt_tokens": max_prompt,
            "agg_decode_tok_s": round(steady_agg, 1),
            "sum_req_decode_tok_s": round(sum_rate, 1),
            "per_user_tok_s_p50": round(per_user, 2),
            "method": method,
        }
        print(
            f"  C={C:2d} (out={eff_out:4d}): steady_agg={steady_agg:7.1f} tok/s ({method}, ov={w_end-w_start:+.2f}s) | per_user={per_user:6.1f} tok/s "
            f"| prompt mean/max={tot_prompt/len(ok):.0f}/{max_prompt} | wall={wall:.1f}s | err={errs}",
            flush=True,
        )
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--panels", default="agentic,prefill,decode")
    ap.add_argument("--context-mode", choices=["4k", "long"], default="long")
    ap.add_argument("--agent-levels", default="1,2,4,8,16,24,32")
    ap.add_argument("--decode-levels", default="1,2,4,8,16,24,32")
    ap.add_argument("--decode-ctx", type=int, default=4096)
    ap.add_argument("--decode-out", type=int, default=192)
    ap.add_argument("--kv-capacity", type=int, default=0, help="Skip concurrency levels whose est KV exceeds 96% of this capacity")
    ap.add_argument("--use-chat", action="store_true", help="Use /v1/chat/completions for all panels")
    ap.add_argument("--merge", action="store_true", help="Merge newly run panels/levels into existing --out JSON")
    args = ap.parse_args()

    model = args.model
    if not model:
        with urllib.request.urlopen(f"{args.base_url}/v1/models", timeout=15) as resp:
            model = json.loads(resp.read().decode())["data"][0]["id"]

    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    agent_levels = [int(x) for x in args.agent_levels.split(",") if x.strip()]
    decode_levels = [int(x) for x in args.decode_levels.split(",") if x.strip()]

    print(
        f"=== Card Benchmark: label={args.label} model={model} mode={args.context_mode} "
        f"panels={panels} kv_cap={args.kv_capacity} use_chat={args.use_chat} ===",
        flush=True,
    )
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
    async with httpx.AsyncClient(limits=limits) as client:
        # Warmup
        if args.use_chat:
            await call_chat(client, args.base_url, model, [{"role": "user", "content": build_prompt(256, 1)}], 16, 0.0, True)
            await call_chat(client, args.base_url, model, [{"role": "user", "content": build_prompt(256, 2)}], 16, 0.6, True)
        else:
            await call_completion(client, args.base_url, model, build_prompt(256, 1), 16, 0.0, True)
            await call_completion(client, args.base_url, model, build_prompt(256, 2), 16, 0.6, True)

        report: dict[str, Any] = {
            "label": args.label, "model": model, "context_mode": args.context_mode,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "panels": {},
        }
        if "agentic" in panels:
            report["panels"]["agentic"] = await run_panel_a_agentic(
                client, args.base_url, model, agent_levels,
                context_mode=args.context_mode, kv_capacity=args.kv_capacity,
            )
        if "prefill" in panels:
            if args.context_mode == "long":
                regimes = [
                    ("1x128", 1, 128), ("1x256", 1, 256), ("4x128", 4, 128),
                    ("1x1K", 1, 1024), ("1x4K", 1, 4096), ("1x8K", 1, 8192),
                    ("1x16K", 1, 16384), ("1x32K", 1, 28000),
                ]
            else:
                regimes = [
                    ("1x128", 1, 128), ("1x256", 1, 256), ("4x128", 4, 128),
                    ("1x1K", 1, 1024), ("1x4K", 1, 4096), ("1x8K", 1, 8192), ("4x2K", 4, 2048),
                ]
            report["panels"]["prefill"] = await run_panel_b_prefill(
                client, args.base_url, model, regimes,
                use_chat=args.use_chat, kv_capacity=args.kv_capacity,
            )
        if "decode" in panels:
            report["panels"]["decode"] = await run_panel_c_decode(
                client, args.base_url, model, decode_levels,
                ctx_len=args.decode_ctx, out_len=args.decode_out,
                use_chat=args.use_chat, context_mode=args.context_mode, kv_capacity=args.kv_capacity,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if args.merge and os.path.exists(args.out):
        existing = json.load(open(args.out))
        existing.setdefault("panels", {})
        for pk, pv in report["panels"].items():
            if pk == "decode" and pk in existing["panels"] and isinstance(existing["panels"][pk], dict) and isinstance(pv, dict):
                existing["panels"][pk].update(pv)
            else:
                existing["panels"][pk] = pv
        existing["timestamp"] = report["timestamp"]
        report = existing
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved card benchmark -> {args.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
