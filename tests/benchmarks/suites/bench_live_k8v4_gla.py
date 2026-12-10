#!/usr/bin/env python3
"""Unified live vLLM benchmark suite for K8V4 (+ ExactVPool) & GLA-g4 sweeps.

Measures against a live OpenAI-compatible vLLM server (default http://127.0.0.1:8000):
  1. Steady-state pure concurrent decode throughput & ITL (C=1,4,8,16,32 at 8K context)
  2. Cold prefill TTFT (1K, 4K, 8K, 16K tokens, 0% prefix hit)
  3. Live paged-KV continuation quality (prime prefix into paged KV, then score continuation
     logprobs & non-argmax against exact quantized paged KV blocks)
  4. Live synthetic multi-needle RULER (16K, 32K, 64K tokens; 3 prompts x 4 needles = 12 needles/len)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
import urllib.request
import uuid
from pathlib import Path

_VOCAB = [
    "kernel", "volta", "tensor", "matrix", "stream", "warp", "memory", "cache",
    "block", "shared", "register", "pipeline", "attention", "expert", "router",
    "residual", "norm", "softmax", "logit", "token", "layer", "graph", "nvlink",
    "quant", "scale", "vector", "stride", "offset", "buffer", "device", "thread",
    "latency",
]

_FILLER_SENTS = [
    "The telemetry collector aggregates latency percentiles across distributed storage nodes, tracking median response times, compaction backlogs, cache eviction ratios, and network saturation every interval.",
    "Automated scheduling controllers inspect rolling buffer occupancy windows to prevent queue congestion collapse during concurrent burst workloads across multi-socket accelerators.",
    "Incremental page-table allocation aligns physical cache blocks along fixed stride boundaries so asynchronous prefix reuse completes without unnecessary host-to-device copy stalls.",
    "Thermal balancing across interconnected accelerator modules matches steady power envelopes to the efficiency knee of the slowest silicon bin under sustained collective synchronization.",
    "Deterministic state-machine replication appends sequenced transaction frames to replicated ring logs prior to committing durable acknowledgments back to downstream subscribers.",
    "Spectral preconditioning regularizes ill-conditioned projection subspaces so reduced-precision floating-point encodings retain dynamic range across rare outlier activation channels.",
]


def _post_json(url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_stream_sync(url: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    tok_times: list[float] = []
    chunks: list[str] = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("text")
                if delta is None:
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                if delta:
                    tok_times.append(time.perf_counter())
                    chunks.append(delta)
    if not tok_times:
        raise RuntimeError(f"Empty SSE stream from {url} (usage={usage})")
    ttft_ms = (tok_times[0] - t0) * 1000.0
    gen_ms = (tok_times[-1] - tok_times[0]) * 1000.0
    comp_toks = int((usage or {}).get("completion_tokens", len(tok_times)))
    prompt_toks = int((usage or {}).get("prompt_tokens", 0))
    return {
        "text": "".join(chunks),
        "ttft_ms": ttft_ms,
        "gen_ms": gen_ms,
        "tok_times": tok_times,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "itl_ms": gen_ms / max(len(tok_times) - 1, 1),
    }


def _make_shared_ctx_prompt(ctx_tokens: int, req_id: int, prefix_seed: int) -> str:
    n_shared = max(64, int((ctx_tokens - 32) * 0.90))
    shared = [f"SharedDocument {prefix_seed}:"]
    for i in range(n_shared):
        shared.append(_VOCAB[(i * 7 + prefix_seed * 11) % len(_VOCAB)])
    suffix = [f"QueryVariant {req_id}:"]
    for i in range(24):
        suffix.append(_VOCAB[(i * 5 + req_id * 17) % len(_VOCAB)])
    suffix.append("Answer concisely:")
    return " ".join(shared) + " " + " ".join(suffix)


def _make_cold_prompt(target_tokens: int, seed: int) -> str:
    n_words = max(32, int(target_tokens * 0.90))
    out = [f"ColdUniquePrompt-{seed}-{uuid.uuid4().hex[:6]}:"]
    for i in range(n_words):
        out.append(_VOCAB[(i * 7 + seed * 13) % len(_VOCAB)])
    out.append("Summarize:")
    return " ".join(out)


async def run_concurrent_decode(
    comp_url: str,
    model: str,
    conc: int,
    ctx_tokens: int,
    max_tokens: int,
    prefix_seed: int,
) -> dict:
    loop = asyncio.get_running_loop()
    # Prime shared prefix once
    await loop.run_in_executor(
        None,
        _post_stream_sync,
        comp_url,
        {
            "model": model,
            "prompt": _make_shared_ctx_prompt(ctx_tokens, req_id=99999, prefix_seed=prefix_seed),
            "max_tokens": 2,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )

    async def one(idx: int) -> dict:
        payload = {
            "model": model,
            "prompt": _make_shared_ctx_prompt(ctx_tokens, req_id=idx, prefix_seed=prefix_seed),
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        return await loop.run_in_executor(None, _post_stream_sync, comp_url, payload)

    results = await asyncio.gather(*(one(i) for i in range(conc)))
    t_start = max(r["tok_times"][min(2, len(r["tok_times"]) - 1)] for r in results)
    t_end = min(r["tok_times"][-1] for r in results)
    if t_end > t_start + 0.05:
        win_toks = 0.0
        for r in results:
            n_chunks = max(1, len(r["tok_times"]))
            toks_per_chunk = float(r["completion_tokens"]) / float(n_chunks)
            in_win = sum(1 for t in r["tok_times"] if t_start <= t <= t_end)
            win_toks += in_win * toks_per_chunk
        agg_tps = win_toks / (t_end - t_start)
    else:
        tot_tok = sum(r["completion_tokens"] for r in results)
        tot_s = max(r["tok_times"][-1] for r in results) - min(r["tok_times"][0] for r in results)
        agg_tps = tot_tok / max(tot_s, 1e-6)
    per_req_tps = agg_tps / conc
    med_ttft = statistics.median(r["ttft_ms"] for r in results)
    mean_pt = round(statistics.mean(r["prompt_tokens"] for r in results), 1)
    return {
        "C": conc,
        "prompt_tokens": mean_pt,
        "agg_tok_s": round(agg_tps, 1),
        "per_req_tok_s": round(per_req_tps, 1),
        "itl_ms": round(1000.0 / max(per_req_tps, 1e-6), 2),
        "med_ttft_ms": round(med_ttft, 1),
    }


def run_cold_ttft(comp_url: str, model: str, lengths: list[int], reps: int) -> list[dict]:
    out = []
    seed = 5000
    for L in lengths:
        ttfts = []
        ptoks = []
        for _ in range(reps):
            seed += 1
            r = _post_stream_sync(
                comp_url,
                {
                    "model": model,
                    "prompt": _make_cold_prompt(L, seed),
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            ttfts.append(r["ttft_ms"])
            ptoks.append(r["prompt_tokens"])
        med_ms = statistics.median(ttfts)
        mean_pt = round(statistics.mean(ptoks), 1)
        out.append({
            "target_len": L,
            "prompt_tokens": mean_pt,
            "ttft_ms": round(med_ms, 1),
            "prefill_tok_s": round(mean_pt / (med_ms / 1000.0), 1),
        })
    return out


def _make_ruler_prompt(target_tokens: int, seed: int, family: str) -> tuple[str, list[tuple[str, str]]]:
    rng = random.Random(seed)
    needles = [
        (f"KEY_ALPHA_{seed}", f"{rng.randint(100000, 999999)}"),
        (f"KEY_BETA_{seed}", f"{rng.randint(100000, 999999)}"),
        (f"KEY_GAMMA_{seed}", f"{rng.randint(100000, 999999)}"),
        (f"KEY_DELTA_{seed}", f"{rng.randint(100000, 999999)}"),
    ]
    # ~35 tokens per filler line
    n_lines = max(40, int((target_tokens - 260) / 36))
    depths = [
        max(1, int(n_lines * 0.10)),
        max(2, int(n_lines * 0.35)),
        max(3, int(n_lines * 0.65)),
        max(4, int(n_lines * 0.90)),
    ]
    d_map = {depths[i]: needles[i] for i in range(4)}

    parts = [f"TELEMETRY ARCHIVE STREAM {seed} (SALT {uuid.uuid4().hex[:6]}).\n"]
    for idx in range(n_lines):
        if idx in d_map:
            k, v = d_map[idx]
            parts.append(f"IMPORTANT RECORD: The exact 6-digit passkey for {k} is {v}.\n")
        sent = _FILLER_SENTS[(idx + seed) % len(_FILLER_SENTS)]
        parts.append(f"[Line {idx:04d} rev={rng.randint(10,99)}.{rng.randint(100,999)}] {sent}\n")

    q = (
        f"\nExtract the exact 6-digit passkeys for {needles[0][0]}, {needles[1][0]}, "
        f"{needles[2][0]}, and {needles[3][0]} from the archive above. "
        "Output ONLY four lines in the exact format `KEY = VALUE` with no extra commentary.\n"
    )
    body = "".join(parts) + q
    if family == "q27":
        # Raw ChatML with closed empty <think></think> so Qwen3.8 never truncates on thinking!
        prompt = (
            f"<|im_start|>user\n{body}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n"
        )
    else:
        # Native Inkling-2-Mini zero-thinking chat format!
        prompt = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{body}<|end_message|>"
            "<|message_model|><|content_text|>"
        )
    return prompt, needles


def run_ruler_sweep(comp_url: str, model: str, family: str, lengths: list[int], n_prompts: int) -> dict:
    by_len = {}
    tot_hits = 0
    tot_needles = 0
    for L in lengths:
        hits = 0
        total = 0
        ptoks = []
        samples = []
        for pi in range(n_prompts):
            seed = 1000 + L // 100 + pi * 17
            prompt, needles = _make_ruler_prompt(L, seed, family)
            res = _post_json(
                comp_url,
                {
                    "model": model,
                    "prompt": prompt,
                    "max_tokens": 160,
                    "temperature": 0.0,
                },
                timeout=600,
            )
            txt = res["choices"][0]["text"]
            pt = int((res.get("usage") or {}).get("prompt_tokens", 0))
            ptoks.append(pt)
            h_i = 0
            for _, val in needles:
                total += 1
                if val in txt:
                    hits += 1
                    h_i += 1
            samples.append({"seed": seed, "prompt_tokens": pt, "hits": h_i, "total": len(needles)})
        tot_hits += hits
        tot_needles += total
        by_len[str(L)] = {
            "hits": hits,
            "total": total,
            "acc_pct": round(100.0 * hits / max(total, 1), 2),
            "mean_prompt_tokens": round(statistics.mean(ptoks), 1),
            "samples": samples,
        }
        print(
            f"  [RULER {L:5d}] {hits:2d}/{total:2d} ({by_len[str(L)]['acc_pct']:5.1f}%) | "
            f"mean_pt={by_len[str(L)]['mean_prompt_tokens']:.0f}",
            flush=True,
        )
    return {
        "overall_hits": tot_hits,
        "overall_total": tot_needles,
        "overall_acc_pct": round(100.0 * tot_hits / max(tot_needles, 1), 2),
        "by_len": by_len,
    }


def run_q27_paged_quality(comp_url: str, model: str, n_docs: int = 12) -> dict:
    """Evaluate continuation tokens strictly through quantized paged KV (docs with prefix >= 4096)."""
    prompts_all = json.load(open("/data/1cat/work/prefill3/results/prompts.json"))
    ref_gen_all = json.load(open("/data/1cat/work/prefill4/results/q2/today_s.json"))
    # Select docs with prefix >= 4096 so with max_num_batched_tokens=4096, 100% of continuation
    # tokens execute in Chunk >=2 (Route B2) reading strictly from quantized paged KV!
    pairs = [(p, r) for p, r in zip(prompts_all, ref_gen_all) if len(p["ids"]) >= 4096][:n_docs]
    salt_base = uuid.uuid4().hex[:8]
    cont_lps: list[float] = []
    cont_ranks: list[int] = []
    cached_fracs: list[float] = []
    per_doc = []
    for i, (p, r) in enumerate(pairs):
        prefix_ids = p["ids"]
        gen_ids = r["gen_ids"]
        seq = prefix_ids + gen_ids
        salt = f"pq_{salt_base}_{i}"
        t = _post_json(comp_url, {
            "model": model,
            "prompt": seq,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 1,
            "cache_salt": salt,
        })
        usage = t.get("usage") or {}
        ptd = usage.get("prompt_tokens_details") or {}
        cached = int(ptd.get("cached_tokens", 0) or 0)
        cached_fracs.append(cached / max(len(prefix_ids), 1))
        pl = t["choices"][0].get("prompt_logprobs") or t.get("prompt_logprobs")
        lps = []
        rks = []
        for j in range(len(prefix_ids), len(seq)):
            e = pl[j]
            v = e.get(str(seq[j]))
            lps.append(float(v["logprob"]))
            rks.append(int(v.get("rank", 1)))
        cont_lps.extend(lps)
        cont_ranks.extend(rks)
        per_doc.append({"doc": i, "prefix_len": len(prefix_ids), "mean_nll": round(-statistics.mean(lps), 5)})
    mean_nll = -statistics.mean(cont_lps)
    nonargmax = 100.0 * sum(1 for rk in cont_ranks if rk > 1) / max(len(cont_ranks), 1)
    return {
        "n_docs": len(pairs),
        "n_cont_toks": len(cont_lps),
        "cont_mean_nll": round(mean_nll, 5),
        "cont_nonargmax_pct": round(nonargmax, 2),
        "mean_cached_frac": round(statistics.mean(cached_fracs), 4),
        "cont_lps": [round(x, 6) for x in cont_lps],
        "per_doc": per_doc,
    }


def run_inkling_paged_quality(comp_url: str, model: str, n_docs: int = 8) -> dict:
    """Evaluate 256-tok continuations after 4096-tok prefixes strictly from Inkling's quantized paged KV."""
    import torch
    sh = torch.load("/data/dfly2-checkpoints/i2m/eval/eval_shard.pt", map_location="cpu", weights_only=False)
    ids_all = sh["input_ids"]
    salt_base = uuid.uuid4().hex[:8]
    cont_lps: list[float] = []
    cont_ranks: list[int] = []
    used = 0
    row_i = 48
    while used < n_docs and row_i < len(ids_all):
        buf: list[int] = []
        while len(buf) < 4352 and row_i < len(ids_all):
            buf.extend(ids_all[row_i].tolist())
            row_i += 1
        if len(buf) < 4352:
            break
        seq_t = buf[:4352]
        prefix_len = 4096
        salt = f"ipq_{salt_base}_{used}"
        t = _post_json(comp_url, {
            "model": model,
            "prompt": seq_t,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 1,
            "cache_salt": salt,
        })
        pl = t["choices"][0].get("prompt_logprobs") or t.get("prompt_logprobs")
        for j in range(prefix_len, len(seq_t)):
            e = pl[j]
            v = e.get(str(seq_t[j]))
            cont_lps.append(float(v["logprob"]))
            cont_ranks.append(int(v.get("rank", 1)))
        used += 1
    mean_nll = -statistics.mean(cont_lps)
    nonargmax = 100.0 * sum(1 for rk in cont_ranks if rk > 1) / max(len(cont_ranks), 1)
    return {
        "n_docs": used,
        "n_cont_toks": len(cont_lps),
        "cont_mean_nll": round(mean_nll, 5),
        "cont_nonargmax_pct": round(nonargmax, 2),
        "mean_cached_frac": 0.0,
        "cont_lps": [round(x, 6) for x in cont_lps],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", choices=("q27", "inkling"), required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--decode-concs", default="1,4,8,16,32")
    ap.add_argument("--decode-ctx", type=int, default=8192)
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--ttft-lens", default="1024,4096,8192,16384")
    ap.add_argument("--ttft-reps", type=int, default=2)
    ap.add_argument("--ruler-lens", default="16384,32768,65536")
    ap.add_argument("--ruler-prompts", type=int, default=3)
    ap.add_argument("--q27-paged-quality", action="store_true")
    ap.add_argument("--inkling-paged-quality", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    comp_url = args.url.rstrip("/") + "/v1/completions"
    t0 = time.time()
    print(f"=== Live Benchmark: {args.label or args.model} ({args.family}) ===", flush=True)

    # Warmup request
    _post_json(comp_url, {"model": args.model, "prompt": "Hello world.", "max_tokens": 8, "temperature": 0.0})

    report: dict = {
        "label": args.label,
        "model": args.model,
        "family": args.family,
    }

    if args.decode_concs.strip():
        concs = [int(x) for x in args.decode_concs.split(",") if x.strip()]
        dec_res = []
        for idx, c in enumerate(concs):
            r = asyncio.run(run_concurrent_decode(
                comp_url, args.model, c, args.decode_ctx, args.decode_tokens, prefix_seed=900 + idx
            ))
            dec_res.append(r)
            print(
                f"  [DEC C={c:2d} @ {args.decode_ctx}] agg={r['agg_tok_s']:7.1f} tok/s | "
                f"req={r['per_req_tok_s']:6.1f} tok/s | ITL={r['itl_ms']:6.2f} ms | pt={r['prompt_tokens']:.0f}",
                flush=True,
            )
        report["decode"] = dec_res

    if args.ttft_lens.strip():
        lens = [int(x) for x in args.ttft_lens.split(",") if x.strip()]
        ttft_res = run_cold_ttft(comp_url, args.model, lens, args.ttft_reps)
        for r in ttft_res:
            print(
                f"  [TTFT L={r['target_len']:5d}] {r['ttft_ms']:7.1f} ms | "
                f"prefill={r['prefill_tok_s']:7.1f} tok/s | pt={r['prompt_tokens']:.0f}",
                flush=True,
            )
        report["ttft"] = ttft_res

    if args.q27_paged_quality:
        qres = run_q27_paged_quality(comp_url, args.model, n_docs=12)
        print(
            f"  [PAGED QUAL] cont_mean_NLL={qres['cont_mean_nll']:.5f} | "
            f"nonargmax={qres['cont_nonargmax_pct']:.2f}% | cached_frac={100*qres['mean_cached_frac']:.1f}%",
            flush=True,
        )
        report["paged_quality"] = qres

    if args.inkling_paged_quality:
        qres = run_inkling_paged_quality(comp_url, args.model, n_docs=8)
        print(
            f"  [PAGED QUAL] cont_mean_NLL={qres['cont_mean_nll']:.5f} | "
            f"nonargmax={qres['cont_nonargmax_pct']:.2f}% | cached_frac={100*qres['mean_cached_frac']:.1f}%",
            flush=True,
        )
        report["paged_quality"] = qres

    if args.ruler_lens.strip():
        rlens = [int(x) for x in args.ruler_lens.split(",") if x.strip()]
        report["ruler"] = run_ruler_sweep(comp_url, args.model, args.family, rlens, args.ruler_prompts)

    report["elapsed_s"] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {args.out} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
