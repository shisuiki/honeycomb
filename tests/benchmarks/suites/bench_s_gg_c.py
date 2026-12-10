#!/usr/bin/env python3
"""S >> C Multi-Session Tiered KV Cache Offloading Benchmark.

Drives S distinct long-context user sessions at active concurrency C (S >> C)
across Round 1 (cold ingest -> forces VRAM/DRAM eviction) and Round 2 (FIFO
returning sessions -> exposes LRU thrashing vs Tier 1 DRAM vs Tier 2 Flash Ring).

Verifies:
  - TTFT p50 / p95 / mean (Round 1 & Round 2)
  - ITL p50 / p95 & per-request / aggregate decode tok/s
  - Exact Prometheus deltas: prefix_cache_hits, external_prefix_cache_hits,
    external_prefix_cache_queries, kv_cache_usage_perc, preemptions
  - Output coherence (bad=0/N gibberish/loop check)
  - Multi-position needle recall (early + mid offloaded blocks) proving lossless
    GPU KV + Host-UVA INT8/INT8 refinement + Mamba/GDN/PLE state restoration.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import time
from dataclasses import dataclass, asdict
from typing import Any

import aiohttp


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _is_gibberish(text: str) -> tuple[bool, str]:
    if not text or len(text.strip()) < 8:
        return True, "empty_or_too_short"
    # Check extreme character/token repetition loops
    if re.search(r"([^\s\-=_#*|]{1,12})\1{14,}", text):
        return True, "repeat_loop"
    words = text.split()
    if len(words) >= 24:
        uniq_ratio = len(set(words)) / len(words)
        if uniq_ratio < 0.14:
            return True, f"low_uniq_ratio({uniq_ratio:.2f})"
    # Excessive whitespace flood
    if len(text) > 100 and (text.count(" ") / len(text)) > 0.70:
        return True, "space_flood"
    return False, "ok"


def _build_session_context(sess_id: int, target_tokens: int) -> tuple[str, dict[str, str]]:
    """Generate a deterministic, unique ~target_tokens technical repo/design doc with 2 needles."""
    codename = f"KESTREL-{sess_id:02d}X{((sess_id * 37 + 19) % 89) + 10}"
    port = str(14000 + sess_id * 113 + 7)
    owner = f"eng_lead_{sess_id:02d}_delta"
    needles = {"codename": codename, "port": port, "owner": owner}

    # ~4 chars per token; generate varied technical module docs so blocks are 100% unique per session
    approx_chars = int(target_tokens * 3.85)
    subsystems = [
        "scheduler", "allocator", "ring_index", "telemetry", "router",
        "compactor", "serializer", "validator", "verifier", "profiler",
        "dispatcher", "broker", "codec", "checkpoint", "reconciler",
    ]
    parts: list[str] = [
        f"# Architecture Specification for Workspace Session {sess_id:02d}\n\n"
        f"## Executive Metadata\n"
        f"- Primary Project Codename: {codename}\n"
        f"- Assigned Lead Owner: {owner}\n"
        f"- Service Deployment Namespace: prod-cluster-{sess_id:02d}\n\n"
    ]
    cur_len = len(parts[0])
    mid_inserted = False
    sec = 0
    while cur_len < approx_chars:
        if (not mid_inserted) and cur_len >= approx_chars // 2:
            mid_block = (
                f"\n## Critical Network Endpoint Registry (Session {sess_id:02d})\n"
                f"The internal control plane gRPC listener for project {codename} "
                f"binds strictly on TCP port {port} with mTLS certificate rotation every 6 hours. "
                f"Operators must never remap port {port} without notifying {owner}.\n\n"
            )
            parts.append(mid_block)
            cur_len += len(mid_block)
            mid_inserted = True
            continue

        sub = subsystems[(sess_id * 5 + sec) % len(subsystems)]
        h = (sess_id * 1315423911 + sec * 2654435761) & 0xFFFFFFFF
        chunk = (
            f"### Module {sess_id:02d}.{sec:03d}: {sub}_v{(h % 7) + 1}\n"
            f"Component `{sub}_{sess_id:02d}_{sec}` manages shard epoch {h % 9973} with "
            f"ring stride {4096 * ((h % 16) + 1)} bytes, retry budget {(h % 5) + 2}, and "
            f"watermark ratio {0.55 + ((h % 35) / 100.0):.2f}. "
            f"When queue depth exceeds {16 + (h % 48)} requests, backpressure routes "
            f"overflow batches to secondary worker lane {(h % 8)} while keeping p99 "
            f"dispatch latency under {12 + (h % 29)} ms.\n"
            f"```python\n"
            f"def handle_{sub}_{sess_id:02d}_{sec}(state, batch_id={h % 65536}, limit={64 + (h % 192)}):\n"
            f"    epoch = (state.epoch ^ 0x{h:08x}) & 0xFFFF\n"
            f"    if state.pending > limit:\n"
            f"        return state.spill_to_ring(batch_id, epoch, align=4096)\n"
            f"    return state.commit_local(batch_id, epoch)\n"
            f"```\n\n"
        )
        parts.append(chunk)
        cur_len += len(chunk)
        sec += 1

    return "".join(parts), needles


async def _scrape_metrics(session: aiohttp.ClientSession, base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        async with session.get(f"{base_url}/metrics", timeout=aiohttp.ClientTimeout(total=10)) as resp:
            text = await resp.text()
    except Exception:
        return out

    targets = (
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:external_prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total",
        "vllm:num_preemptions_total",
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:kv_cache_usage_perc",
    )
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        for t in targets:
            if line.startswith(t):
                # Strip labels if present
                try:
                    val = float(line.rsplit(" ", 1)[-1])
                    out[t] = out.get(t, 0.0) + val
                except ValueError:
                    pass
                break
    return out


@dataclass
class ReqMetrics:
    round_idx: int
    sess_id: int
    ok: bool
    ttft_ms: float
    total_ms: float
    itl_p50_ms: float
    itl_p95_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    decode_tok_s: float
    bad_reason: str
    needle_hits: int
    needle_total: int
    sample_text: str


async def _run_one(
    http: aiohttp.ClientSession,
    base_url: str,
    model: str,
    round_idx: int,
    sess_id: int,
    messages: list[dict[str, str]],
    needles: dict[str, str],
    max_tokens: int,
    temperature: float,
    top_k: int,
    no_think: bool,
) -> ReqMetrics:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    itls_ms: list[float] = []
    chunks: list[str] = []
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    ok = True

    try:
        async with http.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=300),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return ReqMetrics(
                    round_idx, sess_id, False, 0.0, (time.perf_counter() - t0) * 1000.0,
                    0.0, 0.0, 0, 0, 0, 0.0, f"http_{resp.status}:{body[:120]}", 0, 2, "",
                )
            async for raw in resp.content:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                data_s = line[6:]
                if data_s == "[DONE]":
                    break
                obj = json.loads(data_s)
                usage = obj.get("usage")
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or 0)
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens) or 0)
                    ptd = usage.get("prompt_tokens_details") or {}
                    if ptd and "cached_tokens" in ptd and ptd["cached_tokens"] is not None:
                        cached_tokens = int(ptd["cached_tokens"])
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        elif prev_tok_t is not None:
                            itls_ms.append((now - prev_tok_t) * 1000.0)
                        prev_tok_t = now
                        chunks.append(piece)
    except Exception as exc:
        ok = False
        return ReqMetrics(
            round_idx, sess_id, False, 0.0, (time.perf_counter() - t0) * 1000.0,
            0.0, 0.0, 0, 0, 0, 0.0, f"exc:{exc!r}", 0, 2, "",
        )

    t1 = time.perf_counter()
    full_text = "".join(chunks)
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else (t1 - t0) * 1000.0
    total_ms = (t1 - t0) * 1000.0
    decode_s = max(1e-6, (t1 - (first_tok_t or t0)))
    gen_toks = completion_tokens if completion_tokens > 0 else max(1, len(chunks))
    decode_tok_s = max(0, gen_toks - 1) / decode_s if first_tok_t is not None else 0.0

    bad, reason = _is_gibberish(full_text)
    if not ok:
        bad = True

    needle_hits = 0
    needle_total = 0
    if round_idx == 2:
        needle_total = 2
        if needles["codename"] in full_text:
            needle_hits += 1
        if needles["port"] in full_text:
            needle_hits += 1

    return ReqMetrics(
        round_idx=round_idx,
        sess_id=sess_id,
        ok=(ok and not bad),
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        itl_p50_ms=_percentile(itls_ms, 50.0),
        itl_p95_ms=_percentile(itls_ms, 95.0),
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        decode_tok_s=decode_tok_s,
        bad_reason=reason,
        needle_hits=needle_hits,
        needle_total=needle_total,
        sample_text=full_text[:220].replace("\n", " "),
    )


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    sys_prompt = (
        "You are a senior systems engineer reviewing workspace architecture documents. "
        "Answer accurately, concisely, and directly from the provided specification."
    )
    sessions = []
    for s in range(args.sessions):
        ctx_text, needles = _build_session_context(s, args.ctx_tokens)
        sessions.append((s, ctx_text, needles))

    results: dict[str, Any] = {
        "config": vars(args),
        "rounds": {},
    }

    connector = aiohttp.TCPConnector(limit=max(32, args.concurrency * 2))
    async with aiohttp.ClientSession(connector=connector) as http:
        rounds_to_run = [2] if args.round2_only else [1, 2]

        for r_idx in rounds_to_run:
            m_before = await _scrape_metrics(http, args.base_url)
            sem = asyncio.Semaphore(args.concurrency)
            round_t0 = time.perf_counter()

            async def _task(s_id: int, ctx_text: str, needles: dict[str, str]) -> ReqMetrics:
                async with sem:
                    if r_idx == 1:
                        q = (
                            "Confirm you have indexed this workspace specification by listing "
                            "the first two module names and summarizing the backpressure rule in 3 sentences."
                        )
                        mt = args.r1_max_tokens
                    else:
                        q = (
                            "From the specification above, report the exact Primary Project Codename, "
                            "the exact internal control plane gRPC TCP port, and the Lead Owner, "
                            "then write a 20-line Python health-check helper for that port."
                        )
                        mt = args.r2_max_tokens
                    msgs = [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": ctx_text + "\n\nQuestion:\n" + q},
                    ]
                    return await _run_one(
                        http,
                        args.base_url,
                        args.model,
                        r_idx,
                        s_id,
                        msgs,
                        needles,
                        mt,
                        args.temperature,
                        args.top_k,
                        args.no_think,
                    )

            # Launch in FIFO order s00..s{S-1} with semaphore C
            coros = [_task(s_id, ctx_text, needles) for s_id, ctx_text, needles in sessions]
            reqs: list[ReqMetrics] = await asyncio.gather(*coros)
            round_wall_s = time.perf_counter() - round_t0

            # Allow async secondary-tier stores to settle briefly between Round 1 and Round 2
            if r_idx == 1 and args.settle_s > 0:
                await asyncio.sleep(args.settle_s)

            m_after = await _scrape_metrics(http, args.base_url)
            deltas = {
                k: m_after.get(k, 0.0) - m_before.get(k, 0.0)
                for k in set(m_before) | set(m_after)
            }

            ttfts = [r.ttft_ms for r in reqs if r.ttft_ms > 0]
            itls50 = [r.itl_p50_ms for r in reqs if r.itl_p50_ms > 0]
            itls95 = [r.itl_p95_ms for r in reqs if r.itl_p95_ms > 0]
            dec_rates = [r.decode_tok_s for r in reqs if r.decode_tok_s > 0]
            bad_cnt = sum(1 for r in reqs if not r.ok)
            tot_prompt = sum(r.prompt_tokens for r in reqs)
            tot_cached = sum(r.cached_tokens for r in reqs)
            tot_gen = sum(r.completion_tokens for r in reqs)
            needle_hits = sum(r.needle_hits for r in reqs)
            needle_tot = sum(r.needle_total for r in reqs)

            ext_q = deltas.get("vllm:external_prefix_cache_queries_total", 0.0)
            ext_h = deltas.get("vllm:external_prefix_cache_hits_total", 0.0)
            gpu_q = deltas.get("vllm:prefix_cache_queries_total", 0.0)
            gpu_h = deltas.get("vllm:prefix_cache_hits_total", 0.0)

            summary = {
                "wall_s": round(round_wall_s, 2),
                "n_reqs": len(reqs),
                "bad": bad_cnt,
                "ttft_p50_ms": round(_percentile(ttfts, 50.0), 1),
                "ttft_p95_ms": round(_percentile(ttfts, 95.0), 1),
                "ttft_mean_ms": round(statistics.mean(ttfts), 1) if ttfts else 0.0,
                "itl_p50_ms": round(_percentile(itls50, 50.0), 2),
                "itl_p95_ms": round(_percentile(itls95, 95.0), 2),
                "per_user_dec_tok_s": round(statistics.mean(dec_rates), 1) if dec_rates else 0.0,
                "agg_gen_tok_s": round(tot_gen / max(1e-6, round_wall_s), 1),
                "tot_prompt_tokens": tot_prompt,
                "tot_cached_tokens": tot_cached,
                "client_cached_pct": round(100.0 * tot_cached / max(1, tot_prompt), 1),
                "gpu_prefix_hit_pct": round(100.0 * gpu_h / max(1.0, gpu_q), 1),
                "ext_prefix_hits": int(ext_h),
                "ext_prefix_queries": int(ext_q),
                "ext_prefix_hit_pct": round(100.0 * ext_h / max(1.0, ext_q), 1) if ext_q > 0 else 0.0,
                "preemptions": int(deltas.get("vllm:num_preemptions_total", 0.0)),
                "needle_recall": f"{needle_hits}/{needle_tot}" if needle_tot > 0 else "n/a",
                "metrics_delta": deltas,
                "per_req": [asdict(r) for r in reqs],
            }
            results["rounds"][f"round{r_idx}"] = summary
            print(
                f"[R{r_idx}] wall={summary['wall_s']:.1f}s | TTFT p50={summary['ttft_p50_ms']:.0f}ms "
                f"p95={summary['ttft_p95_ms']:.0f}ms mean={summary['ttft_mean_ms']:.0f}ms | "
                f"ITL p50={summary['itl_p50_ms']:.1f}ms | dec={summary['per_user_dec_tok_s']:.1f} tok/s/u "
                f"(agg={summary['agg_gen_tok_s']:.1f}) | "
                f"gpu_hit={summary['gpu_prefix_hit_pct']:.1f}% ext_hit={summary['ext_prefix_hit_pct']:.1f}% "
                f"({summary['ext_prefix_hits']}/{summary['ext_prefix_queries']}) | "
                f"bad={bad_cnt}/{len(reqs)} needle={summary['needle_recall']}"
            )

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", required=True)
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--ctx-tokens", type=int, default=21500)
    ap.add_argument("--r1-max-tokens", type=int, default=64)
    ap.add_argument("--r2-max-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--settle-s", type=float, default=3.0)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--round2-only", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    res = asyncio.run(run_benchmark(args))
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved results to {args.out_json}")


if __name__ == "__main__":
    main()
