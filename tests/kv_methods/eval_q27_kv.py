#!/usr/bin/env python3
"""Single-pass 64-layer offline KV compression benchmark for Qwen3.8-27B-NVFP4.

Streams `/data/models/Qwen3.8-27B-NVFP4` layer-by-layer ONCE on 1x V100-16GB, evaluating
all selected KV compression formulations simultaneously (TurboQuant Lloyd-Max / QJL,
Variant 3 Adaptive Block-SVD + Sparse Outliers, Two-Stage QJL / Quest, and K8V4 anchor)
against exact FP8 KV on both held-out `eval_shard` documents and multi-needle retrieval prompts.

Zero edits to serving code; safe to run on any single free GPU via `CUDA_VISIBLE_DEVICES=X`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "packages/q27fuse/tools"))

from distill_gla_g4 import (  # noqa: E402
    FULL_SET,
    HD,
    NVFP4Loader,
    apply_partial_rope_64,
    build_cos_sin,
    extract_clean_docs,
    gemma_rmsnorm,
    run_gdn_layer,
)
from kv_methods import (  # noqa: E402
    BlockSVDStats,
    KVMethodSpec,
    LogitMetricsAccumulator,
    compress_kv_pair,
    default_eval_specs,
    extreme_crossover_specs,
    k6v4_serving_specs,
    quant_fp8_e4m3,
    twostage_causal_attention,
)


def extract_assistant_docs(tok, shard_path: str, n_docs: int, max_len: int) -> list[tuple[torch.Tensor, int, int]]:
    """Extract real eval_shard documents containing `<|im_start|>assistant\\n`.

    Returns list of (input_ids, eval_start_pos, needle_tail_len=0) so we score ONLY
    well-calibrated assistant continuation tokens (matching live serving decode!).
    """
    sh = torch.load(shard_path, map_location="cpu", weights_only=False)
    ids_all = sh["input_ids"]
    doc_offs = sh.get("doc_offsets", None)
    asst_seq = tok.encode("<|im_start|>assistant\n")
    al = len(asst_seq)
    out: list[tuple[torch.Tensor, int, int]] = []
    for ri in range(len(ids_all)):
        row = ids_all[ri]
        offs = doc_offs[ri] if doc_offs is not None and ri < len(doc_offs) else [0, len(row)]
        for a, b in zip(offs[:-1], offs[1:]):
            if b - a < 900:
                continue
            d = row[a : min(b, a + max_len)].long()
            lst = d.tolist()
            pos = -1
            for k in range(len(lst) - al):
                if lst[k : k + al] == asst_seq:
                    pos = k + al
                    break
            if 120 <= pos <= len(d) - 256:
                out.append((d, pos, 0))
                break
        if len(out) >= n_docs:
            break
    return out


def make_chat_needle_prompt(
    tok,
    haystack_text: str,
    seed: int,
) -> tuple[torch.Tensor, int, int]:
    """Build a realistic chat-templated non-repetitive ~1.3K-tok 5-needle prompt.

    Returns (input_ids, eval_start_pos, needle_tail_len) where eval_start_pos points
    right after `<|im_start|>assistant\\n<think>\\n</think>\\n` so ONLY the verbatim
    needle answer tokens are scored.
    """
    rng = random.Random(seed)
    keys = [
        f"KEY-{rng.randint(100,999)}",
        f"TOKEN-{rng.randint(100,999)}",
        f"NODE-{rng.randint(100,999)}",
        f"PORT-{rng.randint(100,999)}",
        f"HASH-{rng.randint(100,999)}",
    ]
    vals = [str(rng.randint(100000, 999999)) for _ in range(5)]

    # Split natural haystack into ~10 chunks and interleave 5 verified secret entries across the document
    words = haystack_text.split()
    n_chunks = 10
    chunk_sz = max(20, len(words) // n_chunks)
    chunks = [" ".join(words[i * chunk_sz : (i + 1) * chunk_sz]) for i in range(n_chunks)]
    insert_at = sorted(rng.sample(range(1, n_chunks - 1), 5))
    ins_map = {pos_i: (keys[j], vals[j]) for j, pos_i in enumerate(insert_at)}

    body = []
    for ci, ch in enumerate(chunks):
        body.append(ch)
        if ci in ins_map:
            k, v = ins_map[ci]
            body.append(f"\n[VERIFIED RECORD] The secret value for {k} is {v}.\n")

    prefix_str = (
        "<|im_start|>user\n"
        "Read the following technical document carefully and extract every [VERIFIED RECORD] secret value verbatim.\n\n"
        + "\n".join(body)
        + "\n\nList all 5 verified secret values verbatim, one per line as `NAME: VALUE`:\n"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    )
    answer_str = "".join(f"{k}: {v}\n" for k, v in zip(keys, vals))

    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
    full_ids = tok.encode(prefix_str + answer_str, add_special_tokens=False)
    answer_len = max(1, len(full_ids) - len(prefix_ids))
    return torch.tensor(full_ids, dtype=torch.long), len(prefix_ids), answer_len


def format_markdown_table(rows: list[dict]) -> str:
    lines = [
        "| Method | Family | Ratio vs FP8 (mid) | Ratio (total) | ΔNLL | KL mean | Top-1 % | Needle ΔNLL | Needle Top-1 % | Extra Diagnostics |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        extra = ""
        if "svd_k" in r:
            sk, sv = r["svd_k"], r["svd_v"]
            extra = (
                f"K:{sk['ratio_vs_fp8']:.2f}x (r/B={sk['mean_r_over_B']:.2f}, out={sk['mean_outlier_pct']:.1f}%, fb={sk['fallback_pct']:.0f}%, E38={sk['e375_pct']:.1f}%) | "
                f"V:{sv['ratio_vs_fp8']:.2f}x (r/B={sv['mean_r_over_B']:.2f}, out={sv['mean_outlier_pct']:.1f}%, fb={sv['fallback_pct']:.0f}%, E38={sv['e375_pct']:.1f}%)"
            )
        elif "mid_mass_recall" in r:
            extra = (
                f"VRAM-idx:{r['vram_index_ratio_vs_fp8']:.1f}x | "
                f"mid-recall:{100.0*r['mid_mass_recall']:.1f}% | "
                f"fetch:{100.0*r['avg_exact_fetch_frac']:.1f}%"
            )
        lines.append(
            f"| `{r['name']}` | {r['family']} | {r['mid_ratio_vs_fp8']:.2f}x | {r['total_ratio_vs_fp8']:.2f}x | "
            f"{r['dnll']:+.6f} | {r['kl_mean']:.6f} | {r['top1_pct']:.2f}% | "
            f"{r.get('needle_dnll', 0.0):+.6f} | {r.get('needle_top1_pct', 100.0):.2f}% | {extra} |"
        )
    return "\n".join(lines)


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="/data/models/Qwen3.8-27B-NVFP4")
    ap.add_argument("--eval-shard", default="/data/dfly2-checkpoints/q27/eval/eval_shard.pt")
    ap.add_argument("--n-docs", type=int, default=6, help="Held-out assistant-turn documents from eval_shard")
    ap.add_argument("--doc-len", type=int, default=1536)
    ap.add_argument("--n-needles", type=int, default=4, help="Chat-templated non-repetitive 5-needle prompts")
    ap.add_argument("--needle-haystack-toks", type=int, default=900, help="Haystack slice tokens per needle prompt")
    ap.add_argument("--n-sink", type=int, default=4)
    ap.add_argument("--n-recent", type=int, default=64)
    ap.add_argument("--suite", choices=["default", "extreme", "k6v4"], default="default")
    ap.add_argument("--methods", default="", help="Comma-separated subset of method names (always includes fp8_kv)")
    ap.add_argument("--rope-unfactored-svd", action="store_true", default=True, help="Keep Q27 64-dim RoPE slice unfactored in Block-SVD")
    ap.add_argument("--no-rope-unfactored-svd", dest="rope_unfactored_svd", action="store_false")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.suite == "extreme":
        specs = extreme_crossover_specs(n_sink=args.n_sink, n_recent=args.n_recent)
    elif args.suite == "k6v4":
        specs = k6v4_serving_specs(n_sink=args.n_sink, n_recent=args.n_recent)
    else:
        specs = default_eval_specs(n_sink=args.n_sink, n_recent=args.n_recent)
        specs.insert(
            14,
            KVMethodSpec(name="bsvd64_adp_t22_f4", family="block_svd", n_sink=args.n_sink, n_recent=args.n_recent, block_size=64, svd_mode="adaptive_sparse", tau=0.22, factor_bits=4, fallback_bits=4, rope_bits=4),
        )
        specs.insert(
            15,
            KVMethodSpec(name="bsvd128_adp_t28_f4", family="block_svd", n_sink=args.n_sink, n_recent=args.n_recent, block_size=128, svd_mode="adaptive_sparse", tau=0.28, factor_bits=4, fallback_bits=4, rope_bits=4),
        )
    if args.methods.strip():
        wanted = {m.strip() for m in args.methods.split(",") if m.strip()}
        wanted.add("fp8_kv")
        specs = [s for s in specs if s.name in wanted]
    assert specs[0].name == "fp8_kv", "fp8_kv must be first as reference"

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    seqs: list[torch.Tensor] = []
    eval_starts: list[int] = []
    needle_tails: list[int] = []
    if args.n_docs > 0 and Path(args.eval_shard).exists():
        docs_info = extract_assistant_docs(tok, args.eval_shard, args.n_docs, args.doc_len)
        for d, estart, ntail in docs_info:
            seqs.append(d)
            eval_starts.append(estart)
            needle_tails.append(ntail)
    # Use disjoint non-repetitive prose slices from eval_shard rows 10..13 as realistic haystack!
    haystack_docs = extract_clean_docs(args.eval_shard, max(args.n_needles, 1), args.needle_haystack_toks + 160, start_row=10)
    for k in range(args.n_needles):
        htxt = tok.decode(haystack_docs[k % len(haystack_docs)][80 : 80 + args.needle_haystack_toks].tolist(), skip_special_tokens=True)
        ids, estart, n_ans = make_chat_needle_prompt(tok, htxt, seed=500 + k)
        seqs.append(ids)
        eval_starts.append(estart)
        needle_tails.append(n_ans)

    n_methods = len(specs)
    n_seqs = len(seqs)
    max_T = max(s.numel() for s in seqs)
    total_scored = sum(max(0, s.numel() - 1 - max(0, es - 1)) for s, es in zip(seqs, eval_starts))
    print(
        f"[Q27 KV Bench] {n_methods} methods | {n_seqs} seqs "
        f"({sum(s.numel() for s in seqs)} toks, max_T={max_T}, scored_asst={total_scored} toks, needle_ans={sum(needle_tails)} toks) | dev={dev}",
        flush=True,
    )

    loader = NVFP4Loader(args.model_dir, dev)
    cos_all, sin_all = build_cos_sin(max_T, dev)
    causal_full = torch.triu(torch.ones((max_T, max_T), dtype=torch.bool, device=dev), diagonal=1)

    emb_w = loader.get_raw("model.language_model.embed_tokens.weight", torch.float16, to_dev=False)
    h_init = [F.embedding(ids, emb_w).contiguous() for ids in seqs]
    del emb_w

    # h_states[m][si] -> [T, 5120] FP16 on CPU (all methods advance lockstep through each layer!)
    h_states: list[list[torch.Tensor]] = [[h.clone() for h in h_init] for _ in range(n_methods)]

    # Accumulators per method
    raw_bytes_m = [0.0] * n_methods
    comp_bytes_m = [0.0] * n_methods
    mid_raw_bytes_m = [0.0] * n_methods
    mid_comp_bytes_m = [0.0] * n_methods
    svd_k_m = [BlockSVDStats() for _ in range(n_methods)]
    svd_v_m = [BlockSVDStats() for _ in range(n_methods)]
    ts_recall_sum = [0.0] * n_methods
    ts_fetch_sum = [0.0] * n_methods
    ts_vram_ratio_sum = [0.0] * n_methods
    ts_cnt = [0] * n_methods

    rope_svd_dim = 64 if args.rope_unfactored_svd else 0

    for li in range(64):
        if li not in FULL_SET:
            run_gdn_layer(loader, li, h_states, dev)
            continue

        tl = time.time()
        pfx = f"model.language_model.layers.{li}"
        in_ln = loader.get_raw(f"{pfx}.input_layernorm.weight", torch.float32)
        post_ln = loader.get_raw(f"{pfx}.post_attention_layernorm.weight", torch.float32)
        qn_w = loader.get_raw(f"{pfx}.self_attn.q_norm.weight", torch.float32)
        kn_w = loader.get_raw(f"{pfx}.self_attn.k_norm.weight", torch.float32)
        wq = loader.get_fp8_linear(f"{pfx}.self_attn.q_proj")
        wk = loader.get_fp8_linear(f"{pfx}.self_attn.k_proj")
        wv = loader.get_fp8_linear(f"{pfx}.self_attn.v_proj")
        wo = loader.get_fp8_linear(f"{pfx}.self_attn.o_proj")
        k_sc_fp8 = float(loader.get_raw(f"{pfx}.self_attn.k_scale", torch.float32, to_dev=False).max().item()) if f"{pfx}.self_attn.k_scale" in loader.idx else 1.0
        v_sc_fp8 = float(loader.get_raw(f"{pfx}.self_attn.v_scale", torch.float32, to_dev=False).max().item()) if f"{pfx}.self_attn.v_scale" in loader.idx else 1.0

        w_gate = loader.dequant_nvfp4_linear(f"{pfx}.mlp.gate_proj")
        w_up = loader.dequant_nvfp4_linear(f"{pfx}.mlp.up_proj")
        w_down = loader.dequant_nvfp4_linear(f"{pfx}.mlp.down_proj")

        for mi, spec in enumerate(specs):
            for si in range(n_seqs):
                h = h_states[mi][si].to(dev)
                T = h.shape[0]
                cos_t, sin_t = cos_all[:T], sin_all[:T]
                cmask = causal_full[:T, :T].unsqueeze(0)

                hn = gemma_rmsnorm(h, in_ln).half()
                qg = F.linear(hn, wq).view(T, 24, 2, HD)
                q = apply_partial_rope_64(gemma_rmsnorm(qg[:, :, 0, :], qn_w), cos_t, sin_t)
                gate = qg[:, :, 1, :].float()
                k_raw = F.linear(hn, wk).view(T, 4, HD)
                k = apply_partial_rope_64(gemma_rmsnorm(k_raw, kn_w), cos_t, sin_t)
                v = F.linear(hn, wv).view(T, 4, HD).float()

                if spec.family == "twostage":
                    k_fp8 = quant_fp8_e4m3(k, k_sc_fp8)
                    v_fp8 = quant_fp8_e4m3(v, v_sc_fp8)
                    o_raw, ts_st = twostage_causal_attention(
                        q, k_fp8, v_fp8, spec, scale=HD ** -0.5, layer_seed=li
                    )
                    o_all = o_raw * torch.sigmoid(gate)
                    raw_bytes_m[mi] += ts_st["raw_bytes"]
                    comp_bytes_m[mi] += ts_st["vram_bytes"]
                    n_mid = max(0, T - min(spec.n_sink, T) - spec.n_recent)
                    mid_raw_bytes_m[mi] += float(n_mid * 4 * 2 * HD)
                    mid_comp_bytes_m[mi] += float(n_mid * 4 * 2 * HD) / ts_st["vram_index_ratio_vs_fp8"]
                    ts_recall_sum[mi] += ts_st["mid_mass_recall"]
                    ts_fetch_sum[mi] += ts_st["avg_exact_fetch_frac"]
                    ts_vram_ratio_sum[mi] += ts_st["vram_index_ratio_vs_fp8"]
                    ts_cnt[mi] += 1
                else:
                    k_hat, v_hat, meta = compress_kv_pair(
                        k, v, spec,
                        k_fp8_scale=k_sc_fp8,
                        v_fp8_scale=v_sc_fp8,
                        rope_dim=rope_svd_dim,
                        layer_seed=li,
                    )
                    raw_bytes_m[mi] += meta["raw_bytes"]
                    comp_bytes_m[mi] += meta["comp_bytes"]
                    s0 = min(spec.n_sink, T)
                    s1 = max(s0, T - spec.n_recent)
                    n_mid = s1 - s0
                    exact_b = float((T - n_mid) * 4 * 2 * HD)
                    mid_raw_bytes_m[mi] += max(0.0, meta["raw_bytes"] - exact_b)
                    mid_comp_bytes_m[mi] += max(0.0, meta["comp_bytes"] - exact_b)
                    if "svd_k" in meta:
                        svd_k_m[mi].merge(meta["svd_k"])
                        svd_v_m[mi].merge(meta["svd_v"])

                    o_all = torch.empty((T, 24, HD), dtype=torch.float32, device=dev)
                    for g in range(4):
                        sc = (torch.einsum("thd,sd->hts", q[:, g * 6 : (g + 1) * 6], k_hat[:, g]) * (HD ** -0.5)).masked_fill(cmask, float("-inf"))
                        p = torch.softmax(sc, dim=-1)
                        o_all[:, g * 6 : (g + 1) * 6] = torch.einsum("hts,sd->thd", p, v_hat[:, g]) * torch.sigmoid(gate[:, g * 6 : (g + 1) * 6])

                h = (h.float() + F.linear(o_all.reshape(T, 6144).half(), wo).float()).half()
                hn2 = gemma_rmsnorm(h, post_ln).half()
                act = (F.silu(F.linear(hn2, w_gate).float()) * F.linear(hn2, w_up).float()).half()
                h = (h.float() + F.linear(act, w_down).float()).half()
                h_states[mi][si] = h.cpu()

        del wq, wk, wv, wo, w_gate, w_up, w_down
        torch.cuda.empty_cache()
        print(f"  [Full-Attn L{li:2d}] done ({time.time() - tl:.1f}s | elapsed {time.time() - t0:.0f}s)", flush=True)

    # Final norm + memory-safe chunked lm_head evaluation STRICTLY on assistant continuation positions!
    final_ln = loader.get_raw("model.language_model.norm.weight", torch.float32)
    lm_w = loader.get_fp8_linear("lm_head") if "lm_head.weight" in loader.idx else loader.get_raw("model.language_model.embed_tokens.weight", torch.float16)

    accs = [LogitMetricsAccumulator() for _ in range(n_methods)]
    ref_nll_sum = 0.0
    ref_nll_cnt = 0
    tok_chunk = 256
    for si in range(n_seqs):
        ids = seqs[si]
        T = ids.numel()
        estart = max(1, eval_starts[si])
        ntail = needle_tails[si]
        # Predicting ids[estart .. T-1] from hidden positions [estart-1 .. T-2]
        p0 = estart - 1
        p1 = T - 1
        n_scored = p1 - p0
        if n_scored <= 0:
            continue
        nm_full = None
        if ntail > 0:
            nm_full = torch.zeros((n_scored,), dtype=torch.bool)
            nm_full[-min(ntail, n_scored) :] = True

        h_ref = gemma_rmsnorm(h_states[0][si][p0:p1].to(dev), final_ln).half()
        for c0 in range(0, n_scored, tok_chunk):
            c1 = min(c0 + tok_chunk, n_scored)
            lr = F.linear(h_ref[c0:c1], lm_w).float()
            tgt = ids[estart + c0 : estart + c1]
            ref_nll_sum += float(F.cross_entropy(lr, tgt.to(dev), reduction="sum").item())
            ref_nll_cnt += int(tgt.numel())
            nm = nm_full[c0:c1] if nm_full is not None else None
            accs[0].update(lr, lr, tgt, nm)
            for mi in range(1, n_methods):
                hm = gemma_rmsnorm(h_states[mi][si][p0 + c0 : p0 + c1].to(dev), final_ln).half()
                lt = F.linear(hm, lm_w).float()
                accs[mi].update(lr, lt, tgt, nm)
    print(f"  [Ref fp8_kv] assistant-only mean NLL = {ref_nll_sum / max(ref_nll_cnt, 1):.4f} over {ref_nll_cnt} tokens", flush=True)
    del lm_w
    torch.cuda.empty_cache()

    results = []
    for mi, spec in enumerate(specs):
        row = {
            "name": spec.name,
            "family": spec.family,
            "total_ratio_vs_fp8": round(raw_bytes_m[mi] / max(comp_bytes_m[mi], 1.0), 3),
            "mid_ratio_vs_fp8": round(mid_raw_bytes_m[mi] / max(mid_comp_bytes_m[mi], 1.0), 3) if mid_comp_bytes_m[mi] > 0 else 1.0,
        }
        row.update(accs[mi].summary())
        if spec.family == "block_svd":
            row["svd_k"] = svd_k_m[mi].summary()
            row["svd_v"] = svd_v_m[mi].summary()
        elif spec.family == "twostage" and ts_cnt[mi] > 0:
            row["mid_mass_recall"] = round(ts_recall_sum[mi] / ts_cnt[mi], 4)
            row["avg_exact_fetch_frac"] = round(ts_fetch_sum[mi] / ts_cnt[mi], 4)
            row["vram_index_ratio_vs_fp8"] = round(ts_vram_ratio_sum[mi] / ts_cnt[mi], 2)
        results.append(row)

    print(f"\n=== Qwen3.8-27B Offline KV Compression Sweep ({time.time() - t0:.1f}s) ===\n")
    print(format_markdown_table(results))

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"model": "Qwen3.8-27B-NVFP4", "args": vars(args), "results": results}, indent=2) + "\n")
        print(f"\nSaved JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
