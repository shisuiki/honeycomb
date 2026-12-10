#!/usr/bin/env python3
"""Swarm-realistic near-saturated benchmark harness for Honeycomb / 1Cat-vLLM.

Exercises the exact real swarm regime discovered from 13,713 agentic coding requests:
- Long context (L ~ 28K-32K tokens, 100% sparse QSA / TS-QJL2 + Host-UVA refine)
- Realistic concurrency B = 1, 4, 8, 12
- Non-greedy swarm sampling (T=0.7, top_p=0.95, top_k=20) AND greedy (T=0.0)
- Mixed prefill+decode stress (7 active long-ctx decodes + 1 fresh 8K uncached prefill)
- Automatic output coherence / repetition-collapse check + Prometheus /metrics delta
"""
import argparse
import asyncio
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from urllib.parse import urlparse

import aiohttp


def make_text_block(seed_idx: int, approx_tokens: int) -> str:
    """Generate realistic, high-entropy code+prose text (~4 chars/tok, varied tokens)."""
    chunks = []
    # Mix Python, TypeScript, C++/CUDA, and technical design notes to avoid artificial
    # trivial repetition while keeping deterministic per-seed structure.
    templates = [
        (
            "def compute_shard_schedule_{k}(blocks, capacity, stride={s}):\n"
            "    \"\"\"Balance KV cache pages across worker shard {k} with hysteresis.\"\"\"\n"
            "    acc = 0.0\n"
            "    out = []\n"
            "    for idx, blk in enumerate(blocks):\n"
            "        weight = (blk.tokens * 0.875 + blk.ref_count * 12.5) / max(1, capacity)\n"
            "        if (idx + {k}) % stride == 0 and weight > 0.35:\n"
            "            out.append((blk.page_id, round(weight, 4), blk.layer_group))\n"
            "            acc += weight\n"
            "    return out, acc\n\n"
        ),
        (
            "// Module {k}: Async SSE tool router & incremental AST diff tracker\n"
            "export class AgentWorkspace_{k} {{\n"
            "  private pendingEdits = new Map<string, number>();\n"
            "  constructor(private readonly zoneId: string, private readonly budget = {b}) {{}}\n"
            "  applyPatch(file: string, deltaLines: number, hash: string): boolean {{\n"
            "    const prev = this.pendingEdits.get(file) ?? 0;\n"
            "    if (prev + deltaLines > this.budget) return false;\n"
            "    this.pendingEdits.set(file, prev + deltaLines);\n"
            "    return hash.startsWith('{h}');\n"
            "  }}\n"
            "}}\n\n"
        ),
        (
            "### Architecture Note {k} (Rev {r})\n"
            "In high-concurrency agentic coding bursts (B=6..12), speculative verifier steps "
            "spend disproportionate wall-clock time on sparse key sieving, un-deduplicated "
            "PCIe UVA host refinement gathers, and full-vocabulary multinomial sampling when "
            "temperature > 0. Component {k} tracks shard latency percentiles (p50={p50}ms, "
            "p95={p95}ms) and triggers prefix-aware routing whenever prompt size exceeds {kb}KB.\n\n"
        ),
        (
            "__device__ __forceinline__ float warp_reduce_score_{k}(float val, int lane) {{\n"
            "    #pragma unroll\n"
            "    for (int off = 16; off > 0; off >>= 1)\n"
            "        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));\n"
            "    return val + float((lane + {k}) & 7) * 1e-4f;\n"
            "}}\n\n"
        ),
    ]
    target_chars = int(approx_tokens * 3.7)
    cur = 0
    step = 0
    while cur < target_chars:
        k = seed_idx * 10007 + step
        t = templates[step % len(templates)]
        piece = t.format(
            k=k,
            s=(step % 7) + 2,
            b=128 + (k % 512),
            h=f"{(k * 2654435761) & 0xffff:04x}",
            r=(step % 19) + 1,
            p50=24 + (k % 37),
            p95=48 + (k % 91),
            kb=16 + (k % 64),
        )
        chunks.append(piece)
        cur += len(piece)
        step += 1
    return "".join(chunks)


def check_coherence(text: str) -> tuple[bool, str]:
    """Detect token repetition collapse or empty/garbage generations."""
    s = text.strip()
    if len(s) < 40:
        return False, f"too_short({len(s)})"
    # Check 20-char sliding window repetition
    words = s.split()
    if len(words) >= 20:
        trigrams = list(zip(words, words[1:], words[2:]))
        if trigrams:
            top_tri, top_cnt = Counter(trigrams).most_common(1)[0]
            ratio = top_cnt / len(trigrams)
            if ratio > 0.35 and top_cnt >= 8:
                return False, f"trigram_loop({top_tri}:{top_cnt}/{len(trigrams)})"
    # Check repeated single char runs (e.g. '     ...' or '1 1 1 1')
    if re.search(r"(.)\1{25,}", s):
        return False, "char_run_loop"
    if re.search(r"\b(\w{1,4})\b(?:\s+\1\b){10,}", s):
        return False, "token_loop"
    return True, "ok"


async def scrape_metrics(session: aiohttp.ClientSession, base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        async with session.get(f"{base_url}/metrics", timeout=aiohttp.ClientTimeout(total=5)) as r:
            txt = await r.text()
    except Exception:
        return out
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+0-9.eE]+)$", line.strip())
        if m:
            try:
                out[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return out


def metric_delta(m0: dict[str, float], m1: dict[str, float], prefix: str) -> float:
    s0 = sum(v for k, v in m0.items() if k.startswith(prefix))
    s1 = sum(v for k, v in m1.items() if k.startswith(prefix))
    return s1 - s0


async def run_one_stream(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    req_id: str,
    delay_s: float = 0.0,
) -> dict:
    if delay_s > 0:
        await asyncio.sleep(delay_s)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if temperature > 0:
        payload["top_p"] = top_p
        payload["top_k"] = top_k

    t0 = time.perf_counter()
    first_tok_t = None
    last_tok_t = None
    chunk_itls = []
    text_parts = []
    reason_parts = []
    usage = {}
    err = None

    try:
        async with session.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=300),
        ) as resp:
            if resp.status != 200:
                err = f"HTTP {resp.status}: {(await resp.text())[:200]}"
            else:
                buf = b""
                async for raw in resp.content.iter_any():
                    buf += raw
                    while b"\n" in buf:
                        line_b, buf = buf.split(b"\n", 1)
                        line = line_b.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        if obj.get("usage"):
                            usage = obj["usage"]
                        choices = obj.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            c = delta.get("content") or ""
                            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            if c or rc:
                                now = time.perf_counter()
                                if first_tok_t is None:
                                    first_tok_t = now
                                else:
                                    chunk_itls.append((now - last_tok_t) * 1000.0)
                                last_tok_t = now
                                if c:
                                    text_parts.append(c)
                                if rc:
                                    reason_parts.append(rc)
    except Exception as e:
        err = repr(e)

    t1 = time.perf_counter()
    full_text = "".join(reason_parts) + "\n" + "".join(text_parts)
    ok_coh, coh_reason = (False, err) if err else check_coherence(full_text)
    comp_toks = usage.get("completion_tokens", 0)
    prompt_toks = usage.get("prompt_tokens", 0)
    cached_toks = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else (t1 - t0) * 1000.0
    decode_s = ((t1 - first_tok_t) if first_tok_t else max(1e-6, t1 - t0))
    return {
        "req_id": req_id,
        "err": err,
        "ok": ok_coh,
        "coh_reason": coh_reason,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": ttft_ms,
        "total_s": t1 - t0,
        "decode_s": decode_s,
        "per_user_tps": (comp_toks - 1) / max(1e-6, decode_s) if comp_toks > 1 else 0.0,
        "chunk_itls": chunk_itls,
        "sample": full_text.strip().replace("\n", " ")[:160],
    }


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = min(len(sv) - 1, max(0, int(math.ceil(p / 100.0 * len(sv))) - 1))
    return sv[idx]


async def run_case(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    name: str,
    shared_prefix: str,
    batch_size: int,
    unique_toks: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed_base: int,
    prime_prefix: bool = False,
    mixed_prefill_toks: int = 0,
):
    if prime_prefix:
        # Prime the shared prefix into APC before measuring decode steady-state
        prime_msgs = [
            {"role": "system", "content": shared_prefix},
            {"role": "user", "content": "Acknowledge readiness in one word."},
        ]
        await run_one_stream(session, base_url, model, prime_msgs, 4, 0.0, 1.0, -1, "prime")

    m0 = await scrape_metrics(session, base_url)
    t_start = time.perf_counter()

    tasks = []
    for i in range(batch_size):
        uniq = make_text_block(seed_base + i, unique_toks)
        prompt_q = (
            f"Agent q{i+1:02d}: Review module notes above and write a concrete, step-by-step "
            f"implementation plan with code snippets to optimize shard scheduler #{seed_base + i} "
            f"for low-latency batched inference."
        )
        msgs = [
            {"role": "system", "content": shared_prefix},
            {"role": "user", "content": uniq + "\n\n" + prompt_q},
        ]
        tasks.append(
            run_one_stream(
                session, base_url, model, msgs, max_tokens, temperature, top_p, top_k, f"q{i+1:02d}"
            )
        )

    if mixed_prefill_toks > 0:
        # Inject a fresh uncached 8K-token prefill 1.0s after the decode batch starts
        fresh_sys = make_text_block(seed_base + 900, mixed_prefill_toks)
        fresh_msgs = [
            {"role": "system", "content": fresh_sys},
            {"role": "user", "content": "Summarize the key modules above in 4 bullet points with code."},
        ]
        tasks.append(
            run_one_stream(
                session, base_url, model, fresh_msgs, max_tokens, temperature, top_p, top_k,
                "prefill_inj", delay_s=1.0
            )
        )

    results = await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - t_start
    m1 = await scrape_metrics(session, base_url)

    dec_results = [r for r in results if r["req_id"] != "prefill_inj"]
    inj_results = [r for r in results if r["req_id"] == "prefill_inj"]

    tot_comp = sum(r["completion_tokens"] for r in results)
    tot_prompt = sum(r["prompt_tokens"] for r in results)
    tot_cached = sum(r["cached_tokens"] for r in results)
    bad = [r for r in results if not r["ok"]]
    ttfts = [r["ttft_ms"] for r in dec_results]
    all_itls = [x for r in dec_results for x in r["chunk_itls"]]
    per_user = [r["per_user_tps"] for r in dec_results]

    # Decode-only steady-state aggregate throughput: sum(comp_tokens) / max(decode_s)
    max_dec_s = max((r["decode_s"] for r in dec_results), default=wall_s)
    dec_comp = sum(r["completion_tokens"] for r in dec_results)
    agg_dec_tps = dec_comp / max(1e-6, max_dec_s)
    agg_wall_tps = tot_comp / max(1e-6, wall_s)

    drafts = metric_delta(m0, m1, "vllm:spec_decode_num_draft_tokens_total")
    accepted = metric_delta(m0, m1, "vllm:spec_decode_num_accepted_tokens_total")
    num_drafts = metric_delta(m0, m1, "vllm:spec_decode_num_drafts_total")
    tau = (1.0 + accepted / num_drafts) if num_drafts > 0 else 1.0
    acc_rate = (100.0 * accepted / drafts) if drafts > 0 else 0.0

    rec = {
        "case": name,
        "B": batch_size,
        "mixed_pf": mixed_prefill_toks,
        "temp": temperature,
        "prompt_toks_avg": round(tot_prompt / max(1, len(results)), 1),
        "cache_hit_pct": round(100.0 * tot_cached / max(1, tot_prompt), 1),
        "comp_toks_tot": tot_comp,
        "wall_s": round(wall_s, 2),
        "agg_wall_tps": round(agg_wall_tps, 1),
        "agg_dec_tps": round(agg_dec_tps, 1),
        "user_tps_med": round(statistics.median(per_user) if per_user else 0.0, 1),
        "ttft_p50_ms": round(pct(ttfts, 50), 1),
        "ttft_p95_ms": round(pct(ttfts, 95), 1),
        "itl_p50_ms": round(pct(all_itls, 50), 1),
        "itl_p95_ms": round(pct(all_itls, 95), 1),
        "itl_max_ms": round(max(all_itls) if all_itls else 0.0, 1),
        "tau": round(tau, 2),
        "acc_pct": round(acc_rate, 1),
        "bad": len(bad),
        "total_reqs": len(results),
    }
    if inj_results:
        rec["inj_ttft_ms"] = round(inj_results[0]["ttft_ms"], 1)

    print(
        f"[{name:24s}] B={batch_size:2d} ctx~{rec['prompt_toks_avg']:7.0f} "
        f"hit={rec['cache_hit_pct']:4.1f}% | agg_dec={rec['agg_dec_tps']:6.1f} tok/s "
        f"(wall={rec['agg_wall_tps']:6.1f}, user={rec['user_tps_med']:5.1f}) | "
        f"TTFT p50={rec['ttft_p50_ms']:6.0f}ms | ITL p50={rec['itl_p50_ms']:4.1f} "
        f"p95={rec['itl_p95_ms']:5.1f} max={rec['itl_max_ms']:6.1f}ms | "
        f"tau={rec['tau']:.2f} ({rec['acc_pct']:4.1f}%) | bad={rec['bad']}/{rec['total_reqs']}"
        + (f" | inj_TTFT={rec['inj_ttft_ms']:.0f}ms" if "inj_ttft_ms" in rec else "")
    )
    if bad:
        for b in bad[:3]:
            print(f"   BAD {b['req_id']}: {b['coh_reason']} | {b['sample']}")
    else:
        print(f"   sample[{dec_results[0]['req_id']}]: {dec_results[0]['sample'][:120]}")
    sys.stdout.flush()
    return rec


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", default="")
    ap.add_argument("--ctx-shared", type=int, default=26000)
    ap.add_argument("--ctx-unique", type=int, default=4000)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--batches", default="1,4,8,12")
    ap.add_argument("--skip-greedy", action="store_true")
    ap.add_argument("--skip-mixed", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    conn = aiohttp.TCPConnector(limit=64)
    async with aiohttp.ClientSession(connector=conn) as session:
        model = args.model
        if not model:
            async with session.get(f"{args.url}/v1/models") as r:
                data = await r.json()
                model = data["data"][0]["id"]
        print(f"Target: {args.url} | model={model}")

        # Quick warmups (greedy + non-greedy top_k=20 to avoid 1-time Triton JIT in B=1)
        await run_one_stream(
            session, args.url, model,
            [{"role": "user", "content": "Say hello in 5 words."}],
            16, 0.0, 1.0, -1, "warmup_g"
        )
        await run_one_stream(
            session, args.url, model,
            [{"role": "user", "content": "Say hello in 5 words."}],
            16, 0.7, 0.95, 20, "warmup_s"
        )

        shared_prefix = make_text_block(42, args.ctx_shared)
        batches = [int(x) for x in args.batches.split(",") if x.strip()]
        summary = []

        # 1. Exact swarm non-greedy regime (T=0.7, top_p=0.95, top_k=20) at L~30K
        seed = 100
        for idx, b in enumerate(batches):
            rec = await run_case(
                session, args.url, model,
                f"swarm_T07_B{b}",
                shared_prefix, b, args.ctx_unique, args.max_tokens,
                temperature=0.7, top_p=0.95, top_k=20,
                seed_base=seed, prime_prefix=(idx == 0),
            )
            summary.append(rec)
            seed += 50

        # 2. Greedy regime (T=0.0) at B=1 and B=8 (verify sparse_target vs greedy fastpath)
        if not args.skip_greedy:
            for b in [x for x in (1, 8) if x in batches or len(batches) >= 2]:
                rec = await run_case(
                    session, args.url, model,
                    f"greedy_T00_B{b}",
                    shared_prefix, b, args.ctx_unique, args.max_tokens,
                    temperature=0.0, top_p=1.0, top_k=-1,
                    seed_base=seed, prime_prefix=False,
                )
                summary.append(rec)
                seed += 50

        # 3. Mixed prefill+decode stress (7 long-ctx decodes + 1 fresh 8K prefill)
        if not args.skip_mixed:
            rec = await run_case(
                session, args.url, model,
                "mixed_7dec_1x8Kpf",
                shared_prefix, 7, args.ctx_unique, args.max_tokens,
                temperature=0.7, top_p=0.95, top_k=20,
                seed_base=seed, prime_prefix=False, mixed_prefill_toks=8000,
            )
            summary.append(rec)

        if args.out_json:
            with open(args.out_json, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"Saved JSON summary to {args.out_json}")


if __name__ == "__main__":
    asyncio.run(main())
