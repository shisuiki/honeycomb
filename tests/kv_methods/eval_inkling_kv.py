#!/usr/bin/env python3
"""Single-pass 48-visit offline KV compression benchmark for Inkling-2-Mini.

Streams Inkling-2-Mini weights (24 physical / 48 logical looped visits, NVFP4 + MXFP8 MoE)
ONCE on 1x V100-16GB, evaluating all selected KV compression formulations simultaneously on
the 8 global attention visits (L5, L11x3, L17x3, L23; local SWA-1024 kept exact FP8 by default)
against exact FP8 KV on multi-domain prompts + long multi-needle retrieval prompts.

Zero edits to serving code; safe to run on any single free GPU via `CUDA_VISIBLE_DEVICES=X`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO_ROOT / "packages/inkling-v100/tools"))

from eval_fp8_oracle import (  # noqa: E402
    PROMPTS,
    WeightStore,
    attn_res_f32,
    dequant_mxfp8_expert,
    dequant_nvfp4_expert,
    dynamic_sconv_f32,
    l2_clip_f32,
    rms_norm_f32,
    static_sconv_f32,
)
from kv_methods import (  # noqa: E402
    BlockSVDStats,
    LogitMetricsAccumulator,
    compress_kv_pair,
    default_eval_specs,
    extreme_crossover_specs,
    k6v4_serving_specs,
    quant_fp8_e4m3,
    twostage_causal_attention,
)


def make_long_prose_prompts(tok, target_len: int = 0) -> list[tuple[torch.Tensor, int]]:
    """Build realistic multi-domain documents; when target_len > 0, compose ~target_len non-repetitive tokens."""
    from eval_lossy_oracle import CALIB_TEXTS

    extra_code = (
        "\n\n# Extend with an interval tree and thread-safe LRU cache with O(1) eviction:\n"
        "class LRUCache:\n    def __init__(self, cap: int):\n        self.cap = cap\n"
        "        self.map = {}\n        self.head = [None, None, None, None]\n"
        "        self.head[0] = self.head[1] = self.head\n"
        "    def _remove(self, node):\n        p, n = node[0], node[1]\n        p[1] = n\n        n[0] = p\n"
        "    def _push_front(self, node):\n        nxt = self.head[1]\n        node[0] = self.head\n"
        "        node[1] = nxt\n        self.head[1] = node\n        nxt[0] = node\n"
        "    def get(self, key):\n        node = self.map.get(key)\n        if node is None: return -1\n"
        "        self._remove(node); self._push_front(node); return node[3]\n"
    )
    parts = [PROMPTS[0][1] + extra_code, PROMPTS[1][1], PROMPTS[2][1], PROMPTS[3][1]]
    if target_len > 1000:
        parts.extend(CALIB_TEXTS)
    doc_ids = tok.encode("\n\n---\n\n".join(parts))
    if target_len > 0:
        # Ensure we hit target_len cleanly (e.g. 2116 = 4 + 4*512 + 64) for exact full B=512 blocks
        while len(doc_ids) < target_len:
            doc_ids = doc_ids + tok.encode("\n\n" + CALIB_TEXTS[len(doc_ids) % len(CALIB_TEXTS)])
        doc_ids = doc_ids[:target_len]
    return [(torch.tensor(doc_ids, dtype=torch.long), 0)]


def make_long_needle_prompt(tok, seed: int, n_filler: int = 38) -> tuple[torch.Tensor, int]:
    """Generate a ~1.1K-token multi-needle prompt and return (input_ids, answer_suffix_tok_len)."""
    rng = random.Random(seed)
    keys = [
        f"KEY-{rng.randint(100,999)}",
        f"TOKEN-{rng.randint(100,999)}",
        f"NODE-{rng.randint(100,999)}",
        f"PORT-{rng.randint(100,999)}",
        f"HASH-{rng.randint(100,999)}",
    ]
    vals = [str(rng.randint(100000, 999999)) for _ in range(5)]
    fillers = [
        "Volta Tensor Core HMMA.884 scheduling overlaps shared-memory loads with register-file matrix accumulations to sustain peak memory throughput.",
        "Distributed consensus engines enforce strict log matching across term boundaries before committing replicated state-machine entries to disk.",
        "Adaptive page-table caching reduces prefix recomputation latency across multi-turn agentic coding sessions while bounding VRAM fragmentation.",
        "Thermal balance across NVLink-connected SXM2 accelerators benefits from per-GPU power-cap matching at the slowest silicon bin efficiency knee.",
        "Spectral preconditioners damp ill-conditioned singular modes so low-precision FP8 latent representations avoid catastrophic quantization clipping.",
        "Incremental static analysis tracks interprocedural alias sets across SSA basic blocks without triggering quadratic worst-case fixpoint blowup.",
        "Vectorized Walsh-Hadamard butterflies redistribute outlier coordinate energy uniformly across head dimensions without adding global memory reads.",
    ]
    prefix_parts = ["Cluster Operations Ledger:\n"]
    positions = sorted(rng.sample(range(2, n_filler - 2), 5))
    pos_map = {p: (keys[j], vals[j]) for j, p in enumerate(positions)}
    for idx in range(n_filler):
        if idx in pos_map:
            k, v = pos_map[idx]
            prefix_parts.append(f"[ENTRY {idx:02d}] Verified secret value for {k} = {v}.\n")
        prefix_parts.append(f"Log {idx:02d}: {fillers[(idx + seed) % len(fillers)]} (seq {rng.randint(1000,9999)})\n")
    prefix_parts.append("\nList every verified secret value verbatim:\n")
    prefix_str = "".join(prefix_parts)
    answer_str = "".join(f"{k}: {v}\n" for k, v in zip(keys, vals))

    prefix_ids = tok.encode(prefix_str)
    full_ids = tok.encode(prefix_str + answer_str)
    answer_len = max(1, len(full_ids) - len(prefix_ids))
    return torch.tensor(full_ids, dtype=torch.long), answer_len


def format_markdown_table(rows: list[dict]) -> str:
    lines = [
        "| Method | Family | Global Ratio (mid) | Global Ratio (total) | ΔNLL | KL mean | Top-1 % | Needle ΔNLL | Needle Top-1 % | Extra Diagnostics |",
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
    ap.add_argument("--model-dir", default=os.environ.get("INKLING_MODEL_DIR", "/data/models/Inkling-2-Mini"))
    ap.add_argument("--n-needles", type=int, default=4)
    ap.add_argument("--needle-filler", type=int, default=38)
    ap.add_argument("--prose-len", type=int, default=0, help="Target length for prose doc (e.g. 2116 for exact 4x512 blocks)")
    ap.add_argument("--n-sink", type=int, default=4)
    ap.add_argument("--n-recent", type=int, default=64)
    ap.add_argument("--suite", choices=["default", "extreme", "k6v4"], default="default")
    ap.add_argument("--include-local", action="store_true", help="Also compress local SWA-1024 layers (default: global only)")
    ap.add_argument("--methods", default="", help="Comma-separated subset of method names (always includes fp8_kv)")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir)
    cfg_all = json.loads((model_dir / "config.json").read_text())
    cfg = cfg_all.get("text_config", cfg_all)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    if args.suite == "extreme":
        specs = extreme_crossover_specs(n_sink=args.n_sink, n_recent=args.n_recent)
    elif args.suite == "k6v4":
        specs = k6v4_serving_specs(n_sink=args.n_sink, n_recent=args.n_recent)
    else:
        specs = default_eval_specs(n_sink=args.n_sink, n_recent=args.n_recent)
    if args.methods.strip():
        wanted = {m.strip() for m in args.methods.split(",") if m.strip()}
        wanted.add("fp8_kv")
        specs = [s for s in specs if s.name in wanted]
    assert specs[0].name == "fp8_kv"

    seq_pairs = make_long_prose_prompts(tok, target_len=args.prose_len)
    for k in range(args.n_needles):
        seq_pairs.append(make_long_needle_prompt(tok, seed=700 + k, n_filler=args.needle_filler))
    seqs = [p[0] for p in seq_pairs]
    needle_tails = [p[1] for p in seq_pairs]

    n_methods = len(specs)
    n_seqs = len(seqs)
    print(
        f"[Inkling KV Bench] {n_methods} methods | {n_seqs} seqs "
        f"({sum(s.numel() for s in seqs)} toks, needle_ans={sum(needle_tails)} toks) | dev={dev}",
        flush=True,
    )

    ws = WeightStore(None, set(), torch.float16, model_dir=model_dir)
    H = cfg["hidden_size"]
    num_layers = cfg["num_hidden_layers"]
    local_ids = set(cfg["local_layer_ids"])
    core_start = cfg["loop_config"]["core_start"]
    core_end = cfg["loop_config"]["core_end"]
    num_passes = cfg["loop_config"]["num_passes"]
    block_size = cfg["n_layers_per_attn_res_block"]
    eps = cfg["rms_norm_eps"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    d_rel = cfg["d_rel"]
    rel_extent = cfg["rel_extent"]
    sw = cfg["sliding_window_size"]
    qk_clip = cfg["qk_l2_clip_threshold"]
    rel_clip = cfg["rel_l2_clip_threshold"]
    gate_cap = cfg["mlp_gate_softcap"]
    up_cap = cfg["mlp_up_softcap"]
    route_scale = cfg["route_scale"]
    topk = cfg["num_experts_per_tok"]
    softcap = cfg["final_logit_softcapping"]
    unpadded_vocab = cfg["unpadded_vocab_size"]
    rep = n_heads // n_kv

    inv_sqrt_h = H ** -0.5
    attn_queries = [
        ws.get(f"model.llm.attn_res.attn_queries.{i}", torch.float32).view(-1, H) * inv_sqrt_h
        for i in range(num_layers - 1)
    ]
    mlp_queries = [
        ws.get(f"model.llm.attn_res.mlp_queries.{i}", torch.float32).view(1, H) * inv_sqrt_h
        for i in range(num_layers)
    ]
    output_query = ws.get("model.llm.attn_res.output_query", torch.float32).view(1, H) * inv_sqrt_h
    q_cp = ws.get("model.llm.middle_cycle_cross_pass_queries", torch.float32).view(-1, 2, H)
    kv_cp = ws.get("model.llm.middle_cycle_cross_pass_kv_queries", torch.float32).view(-1, 2, H)
    msg_queries = torch.stack((q_cp[:, 0], kv_cp[:, 0], kv_cp[:, 1], q_cp[:, 1]), dim=1) * inv_sqrt_h

    embed_w = ws.get("model.llm.embed.weight")
    embed_norm_w = ws.get("model.llm.embed_norm.weight")
    final_norm_w = ws.get("model.llm.norm.weight")

    # Initialize per-(method, seq) state stored cleanly in CPU FP16 to support 19 methods on 1x V100-16GB!
    tau_list = []
    init_s0 = []
    for ids in seqs:
        T = ids.numel()
        pos = torch.arange(T, device=dev, dtype=torch.float32)
        tau = 1.0 + cfg["log_scaling_alpha"] * torch.log(((pos + 1.0) / cfg["log_scaling_n_floor"]).clamp_min(1.0))
        tau_list.append(tau)
        emb = F.embedding(ids.to(dev), embed_w)
        init_s0.append(rms_norm_f32(emb, embed_norm_w, eps).half().cpu())
    del embed_w

    def make_state(mi: int, si: int) -> dict:
        T = seqs[si].numel()
        stack = torch.zeros((6, T, H), dtype=torch.float16)
        stack[0].copy_(init_s0[si])
        return {
            "mi": mi,
            "si": si,
            "T": T,
            "stack": stack,
            "num_blocks": 0,
            "inputs": None,
            "bank": None,
            "prelude_blocks": None,
            "prelude_partial": None,
            "prelude_dests": None,
        }

    states = [make_state(mi, si) for mi in range(n_methods) for si in range(n_seqs)]

    visits = [(i, 0) for i in range(core_start)]
    visits += [(i, p) for p in range(num_passes) for i in range(core_start, core_end)]
    visits += [(i, 0) for i in range(core_end, num_layers)]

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

    def lin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.mm(x.half(), w.half().t(), out_dtype=torch.float32)

    for visit, (i, pass_idx) in enumerate(visits):
        tv = time.time()
        is_local = i in local_ids
        looped = pass_idx > 0
        pfx = f"model.llm.layers.{i}"

        if is_local:
            an_w = ws.get(f"{pfx}.attn_norm.weight").view(1, H)
        else:
            an_w = torch.stack([
                ws.get(f"{pfx}.q_input_norm.weight"),
                ws.get(f"{pfx}.k_input_norm.weight"),
                ws.get(f"{pfx}.v_input_norm.weight"),
            ], dim=0)
        mn_w = ws.get(f"{pfx}.mlp_norm.weight").view(1, H)

        wq = ws.get(f"{pfx}.attn.wq_du.weight")
        wr = ws.get(f"{pfx}.attn.wr_du.weight")
        wg = ws.get(f"{pfx}.attn.gate_attn.weight")
        wsink = ws.get(f"{pfx}.attn.attn_sink_proj.weight")
        wk = ws.get(f"{pfx}.attn.wk_dv.weight")
        wv = ws.get(f"{pfx}.attn.wv_dv.weight")
        wo = ws.get(f"{pfx}.attn.wo_ud.weight")
        q_scale = ws.get(f"{pfx}.attn.q_l2_clip.scale").view(n_heads, hd)
        r_scale = ws.get(f"{pfx}.attn.rel_l2_clip.scale").view(n_heads, d_rel)
        rel_proj = ws.get(f"{pfx}.attn.rel_logits_proj.proj")
        if is_local:
            k_sw = ws.get(f"{pfx}.attn.k_sconv.weight")
            v_sw = ws.get(f"{pfx}.attn.v_sconv.weight")
            k_wp = v_wp = None
        else:
            k_sw = ws.get(f"{pfx}.attn.k_sconv.static_w")
            v_sw = ws.get(f"{pfx}.attn.v_sconv.static_w")
            k_wp = ws.get(f"{pfx}.attn.k_sconv.weight_proj")
            v_wp = ws.get(f"{pfx}.attn.v_sconv.weight_proj")
        attn_sw = ws.get(f"{pfx}.attn_sconv.weight")
        mlp_sw = ws.get(f"{pfx}.mlp_sconv.weight")

        if looped:
            c_down = torch.stack([ws.get(f"{pfx}.controllers.{s}.down_weight") for s in ("attn", "k", "v", "mlp")], 0)
            c_gain = torch.stack([ws.get(f"{pfx}.controllers.{s}.gain_weight") for s in ("attn", "k", "v", "mlp")], 0)
            c_fgt = torch.stack([ws.get(f"{pfx}.controllers.{s}.forget_weight") for s in ("attn", "k", "v", "mlp")], 0)
        else:
            c_down = c_gain = c_fgt = None

        gate_w = ws.get(f"{pfx}.mlp.gate.weight")
        gate_b = ws.get(f"{pfx}.mlp.gate.bias", torch.float32)

        is_nvfp4 = i < 20
        sf = ws.sf
        w13_slice = sf.get_slice(f"{pfx}.mlp.experts.w13_weight")
        s13_slice = sf.get_slice(f"{pfx}.mlp.experts.w13_weight_scale")
        w2_slice = sf.get_slice(f"{pfx}.mlp.experts.w2_weight")
        s2_slice = sf.get_slice(f"{pfx}.mlp.experts.w2_weight_scale")
        if is_nvfp4:
            g13_all = (sf.get_tensor(f"{pfx}.mlp.experts.w13_weight_amax").float()
                       / sf.get_tensor(f"{pfx}.mlp.experts.w13_weight_outer_scale_denominator").float())
            g2_all = (sf.get_tensor(f"{pfx}.mlp.experts.w2_weight_amax").float()
                      / sf.get_tensor(f"{pfx}.mlp.experts.w2_weight_outer_scale_denominator").float())

        if visit + 1 == len(visits):
            next_q = output_query
            next_nw = final_norm_w.view(1, H)
        else:
            ni, npass = visits[visit + 1]
            next_q = attn_queries[ni - 1]
            if npass:
                next_nw = None
            elif ni in local_ids:
                next_nw = ws.get(f"model.llm.layers.{ni}.attn_norm.weight").view(1, H)
            else:
                next_nw = torch.stack([
                    ws.get(f"model.llm.layers.{ni}.q_input_norm.weight"),
                    ws.get(f"model.llm.layers.{ni}.k_input_norm.weight"),
                    ws.get(f"model.llm.layers.{ni}.v_input_norm.weight"),
                ], dim=0)

        pre_mlp = []
        active_experts: set[int] = set()
        compress_here = (not is_local) or args.include_local

        for st in states:
            mi = st["mi"]
            si = st["si"]
            spec = specs[mi]
            T = st["T"]
            stack = st["stack"].to(dev, dtype=torch.float32)
            nb = st["num_blocks"]
            inputs = st["inputs"].to(dev, dtype=torch.float32) if st["inputs"] is not None else None
            bank = st["bank"].to(dev, dtype=torch.float32) if st["bank"] is not None else None

            if i == core_start and not looped:
                st["prelude_blocks"] = nb
                st["prelude_partial"] = stack[nb].half().cpu().clone()
            elif i == core_start:
                bank = stack[st["prelude_blocks"] + 1 : nb + 1].clone()
                st["bank"] = bank.half().cpu()
                nb = st["prelude_blocks"]
                st["num_blocks"] = nb
                stack[nb].copy_(st["prelude_partial"].to(dev, dtype=torch.float32))
                if st["prelude_dests"] is None:
                    pd = attn_res_f32(stack[:nb], stack[nb], None, attn_queries[i - 1], None, 0.0, True)
                    st["prelude_dests"] = pd.half().cpu()
                    inputs = pd
                else:
                    inputs = st["prelude_dests"].to(dev, dtype=torch.float32)

            partial = stack[nb]
            messages = None
            if looped:
                assert bank is not None and inputs is not None
                messages = attn_res_f32(bank[:1], bank[1], None, msg_queries[i - core_start], None, 0.0, True)
                dests = inputs.expand(3, -1, -1) if is_local else inputs
                nw = an_w.expand(3, -1) if is_local else an_w
                attn_in = []
                for s_idx in range(3):
                    d_norm = rms_norm_f32(dests[s_idx], None, 1e-6)
                    m_norm = rms_norm_f32(messages[s_idx], None, 1e-6)
                    pair = torch.cat([d_norm, m_norm], dim=-1)
                    hid = lin(pair, c_down[s_idx]).half()
                    gain = torch.tanh(lin(hid, c_gain[s_idx]))
                    fgt = torch.tanh(lin(hid, c_fgt[s_idx]))
                    blended = (1.0 - fgt) * dests[s_idx] + gain * messages[s_idx]
                    attn_in.append(rms_norm_f32(blended, nw[s_idx], eps))
                x_q, x_k, x_v = attn_in[0], attn_in[1], attn_in[2]
            elif inputs is None:
                x_q = rms_norm_f32(partial, an_w[0], eps)
                x_k = x_v = x_q
            else:
                x_q = inputs[0]
                x_k = inputs[0] if is_local else inputs[1]
                x_v = inputs[0] if is_local else inputs[2]

            q = lin(x_q, wq).view(T, n_heads, hd)
            r = lin(x_q, wr).view(T, n_heads, d_rel)
            gate_a = lin(x_q, wg)
            sinks = lin(x_q, wsink)
            k = lin(x_k, wk)
            v = lin(x_v, wv)

            if is_local:
                k = static_sconv_f32(k, k_sw)
                v = static_sconv_f32(v, v_sw)
            else:
                k = dynamic_sconv_f32(k, k_sw, lin(x_k, k_wp), hd)
                v = dynamic_sconv_f32(v, v_sw, lin(x_v, v_wp), hd)

            q_c = l2_clip_f32(q * q_scale.float().unsqueeze(0), qk_clip, eps).half().float()
            r_c = l2_clip_f32(r * r_scale.float().unsqueeze(0), rel_clip, eps).half().float()
            if not is_local:
                q_c = q_c * tau_list[si][:, None, None]
                r_c = r_c * tau_list[si][:, None, None]
            k_c = l2_clip_f32(k.view(T, n_kv, hd), qk_clip, eps)
            v_c = rms_norm_f32(v.view(T, n_kv, hd), None, eps)

            # Build sheared relative bias [n_heads, T, T]
            idx = torch.arange(T, device=dev)
            rel_all = torch.einsum("thd,de->the", r_c, rel_proj.float())
            dist = idx[:, None] - idx[None, :]
            in_rel = (dist >= 0) & (dist < rel_extent)
            safe_dist = dist.clamp(0, rel_extent - 1)
            rel_b = rel_all.permute(1, 0, 2).gather(2, safe_dist.unsqueeze(0).expand(n_heads, T, T))
            rel_b = torch.where(in_rel.unsqueeze(0), rel_b, torch.zeros_like(rel_b))

            if compress_here and spec.family == "twostage":
                k_fp8 = quant_fp8_e4m3(k_c)
                v_fp8 = quant_fp8_e4m3(v_c)
                o, ts_st = twostage_causal_attention(
                    q_c, k_fp8, v_fp8, spec, scale=hd ** -0.5, rel_bias=rel_b, sinks=sinks, layer_seed=visit
                )
                o = o * torch.sigmoid(gate_a.view(T, n_heads, hd))
                raw_bytes_m[mi] += ts_st["raw_bytes"]
                comp_bytes_m[mi] += ts_st["vram_bytes"]
                n_mid = max(0, T - min(spec.n_sink, T) - spec.n_recent)
                mid_raw_bytes_m[mi] += float(n_mid * n_kv * 2 * hd)
                mid_comp_bytes_m[mi] += float(n_mid * n_kv * 2 * hd) / ts_st["vram_index_ratio_vs_fp8"]
                ts_recall_sum[mi] += ts_st["mid_mass_recall"]
                ts_fetch_sum[mi] += ts_st["avg_exact_fetch_frac"]
                ts_vram_ratio_sum[mi] += ts_st["vram_index_ratio_vs_fp8"]
                ts_cnt[mi] += 1
            else:
                if compress_here:
                    k_use, v_use, meta = compress_kv_pair(
                        k_c, v_c, spec, rope_dim=0, layer_seed=visit
                    )
                    raw_bytes_m[mi] += meta["raw_bytes"]
                    comp_bytes_m[mi] += meta["comp_bytes"]
                    s0 = min(spec.n_sink, T)
                    s1 = max(s0, T - spec.n_recent)
                    n_mid = s1 - s0
                    exact_b = float((T - n_mid) * n_kv * 2 * hd)
                    mid_raw_bytes_m[mi] += max(0.0, meta["raw_bytes"] - exact_b)
                    mid_comp_bytes_m[mi] += max(0.0, meta["comp_bytes"] - exact_b)
                    if "svd_k" in meta:
                        svd_k_m[mi].merge(meta["svd_k"])
                        svd_v_m[mi].merge(meta["svd_v"])
                else:
                    k_use = quant_fp8_e4m3(k_c)
                    v_use = quant_fp8_e4m3(v_c)

                k_exp = k_use.repeat_interleave(rep, dim=1)
                v_exp = v_use.repeat_interleave(rep, dim=1)
                scores = torch.einsum("thd,shd->hts", q_c, k_exp) * (hd ** -0.5) + rel_b
                causal_mask = dist >= 0
                if is_local:
                    causal_mask = causal_mask & (dist < sw)
                scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
                lse = torch.logsumexp(scores, dim=-1)
                probs = torch.softmax(scores, dim=-1)
                o = torch.einsum("hts,shd->thd", probs, v_exp)
                o = o * torch.sigmoid(gate_a.view(T, n_heads, hd))
                o = o * torch.sigmoid(lse.t() - sinks).unsqueeze(-1)

            attn_out = static_sconv_f32(lin(o.reshape(T, n_heads * hd), wo), attn_sw)

            first = (i % block_size == 0)
            mlp_q = mlp_queries[i]
            mlp_nw = None if messages is not None else mn_w
            if first:
                mlp_in = attn_res_f32(stack[: nb + 1], attn_out, None, mlp_q, mlp_nw, eps, True)
            else:
                mlp_in = attn_res_f32(stack[:nb], partial, attn_out, mlp_q, mlp_nw, eps, True)
            if messages is not None:
                d_norm = rms_norm_f32(mlp_in[0], None, 1e-6)
                m_norm = rms_norm_f32(messages[3], None, 1e-6)
                pair = torch.cat([d_norm, m_norm], dim=-1)
                hid = lin(pair, c_down[3]).half()
                gain = torch.tanh(lin(hid, c_gain[3]))
                fgt = torch.tanh(lin(hid, c_fgt[3]))
                blended = (1.0 - fgt) * mlp_in[0] + gain * messages[3]
                mlp_x = rms_norm_f32(blended, mn_w[0], eps).half()
            else:
                mlp_x = mlp_in[0].half()

            residual = None if first else partial
            if residual is None:
                nb += 1
                st["num_blocks"] = nb

            r_logits = torch.mm(mlp_x, gate_w.half().t(), out_dtype=torch.float32)
            sel = torch.sigmoid(r_logits) + gate_b.unsqueeze(0)
            top_idx = torch.topk(sel, k=topk, dim=-1).indices
            r_w = torch.softmax(F.logsigmoid(r_logits.gather(1, top_idx)), dim=-1) * route_scale
            active_experts.update(top_idx.unique().tolist())

            # Store lightweight per-state pre-MLP tensors on CPU so GPU VRAM stays tiny
            pre_mlp.append((
                st,
                mlp_x.cpu(),
                top_idx.cpu(),
                r_w.cpu(),
                attn_out.half().cpu(),
                residual.half().cpu() if residual is not None else None,
            ))
            st["stack"].copy_(stack.half().cpu())

        # Single-pass BATCHED MoE expert dequantization: 1 Tensor-Core GEMM per expert across ALL methods & seqs!
        seq_lens = [st["T"] for st in states]
        mlp_x_all = torch.cat([item[1] for item in pre_mlp], dim=0)     # [N_tot, H] fp16 CPU
        top_idx_all = torch.cat([item[2] for item in pre_mlp], dim=0)   # [N_tot, topk] long CPU
        r_w_all = torch.cat([item[3] for item in pre_mlp], dim=0)       # [N_tot, topk] fp32 CPU
        N_tot = mlp_x_all.shape[0]
        moe_all = torch.zeros((N_tot, H), dtype=torch.float32)

        flat_e = top_idx_all.reshape(-1)
        flat_tok = torch.arange(N_tot, dtype=torch.long).repeat_interleave(topk)
        flat_w = r_w_all.reshape(-1)
        perm = torch.argsort(flat_e, stable=False)
        sorted_e = flat_e[perm]
        sorted_tok = flat_tok[perm]
        sorted_w = flat_w[perm]
        n_exp_total = int(gate_w.shape[0])
        counts = torch.bincount(sorted_e, minlength=n_exp_total).tolist()
        offs = 0
        for e in range(n_exp_total):
            cnt = counts[e]
            if cnt == 0:
                continue
            tok_e = sorted_tok[offs : offs + cnt]
            w_e = sorted_w[offs : offs + cnt]
            offs += cnt
            if is_nvfp4:
                we13 = dequant_nvfp4_expert(w13_slice[e].to(dev), s13_slice[e].to(dev), float(g13_all[e].item())).half()
                we2 = dequant_nvfp4_expert(w2_slice[e].to(dev), s2_slice[e].to(dev), float(g2_all[e].item())).half()
            else:
                we13 = dequant_mxfp8_expert(w13_slice[e].to(dev), s13_slice[e].to(dev)).half()
                we2 = dequant_mxfp8_expert(w2_slice[e].to(dev), s2_slice[e].to(dev)).half()
            # Chunk large token batches so GPU memory stays bounded on V100-16GB
            for c0 in range(0, cnt, 8192):
                c1 = min(c0 + 8192, cnt)
                tc = tok_e[c0:c1]
                xin = mlp_x_all[tc].to(dev)
                gu = torch.mm(xin, we13.t(), out_dtype=torch.float32)
                g_val = gate_cap * torch.tanh(gu[:, 0::2] / gate_cap)
                u_val = up_cap * torch.tanh(gu[:, 1::2] / up_cap)
                dn = torch.mm((F.silu(g_val) * u_val).half(), we2.t(), out_dtype=torch.float32)
                moe_all.index_add_(0, tc, (dn * w_e[c0:c1].to(dev).unsqueeze(-1)).cpu())
            del we13, we2
        moe_outs = list(torch.split(moe_all, seq_lens, dim=0))

        for bi, (st, _, _, _, attn_out_c, residual_c) in enumerate(pre_mlp):
            nb = st["num_blocks"]
            stack = st["stack"].to(dev, dtype=torch.float32)
            m_conv = static_sconv_f32(moe_outs[bi].to(dev), mlp_sw)
            acc = attn_out_c.to(dev, dtype=torch.float32)
            if residual_c is not None:
                acc = acc + residual_c.to(dev, dtype=torch.float32)
            stack[nb].copy_(acc + m_conv)
            st["inputs"] = attn_res_f32(stack[:nb], stack[nb], None, next_q, next_nw, eps, True).half().cpu()
            st["stack"].copy_(stack.half().cpu())

        if not is_local or visit % 8 == 0:
            tag = "GLOBAL" if not is_local else "local "
            print(f"  [Visit {visit:2d}/48 L{i:2d} p{pass_idx} {tag}] experts={len(active_experts)} dt={time.time() - tv:.1f}s", flush=True)

    # Final chunked lm_head evaluation against fp8_kv reference (mi == 0)
    lm_w = ws.get("model.llm.unembed.weight")[:unpadded_vocab].half()
    accs = [LogitMetricsAccumulator() for _ in range(n_methods)]
    tok_chunk = 256
    for si in range(n_seqs):
        ids = seqs[si]
        T = ids.numel()
        ntail = needle_tails[si]
        n_pos = T - 1
        nm_full = None
        if ntail > 0:
            nm_full = torch.zeros((n_pos,), dtype=torch.bool)
            nm_full[-min(ntail, n_pos) :] = True

        st_ref = states[0 * n_seqs + si]
        h_ref = st_ref["inputs"][0][:-1].to(dev, dtype=torch.float16)
        for t0_c in range(0, n_pos, tok_chunk):
            t1_c = min(t0_c + tok_chunk, n_pos)
            lr = softcap * torch.tanh(torch.mm(h_ref[t0_c:t1_c], lm_w.t(), out_dtype=torch.float32) / softcap)
            tgt = ids[1 + t0_c : 1 + t1_c]
            nm = nm_full[t0_c:t1_c] if nm_full is not None else None
            accs[0].update(lr, lr, tgt, nm)
            for mi in range(1, n_methods):
                hm = states[mi * n_seqs + si]["inputs"][0][t0_c:t1_c].to(dev, dtype=torch.float16)
                lt = softcap * torch.tanh(torch.mm(hm, lm_w.t(), out_dtype=torch.float32) / softcap)
                accs[mi].update(lr, lt, tgt, nm)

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

    print(f"\n=== Inkling-2-Mini Offline KV Compression Sweep ({time.time() - t0:.1f}s) ===\n")
    print(format_markdown_table(results))

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"model": "Inkling-2-Mini", "args": vars(args), "results": results}, indent=2) + "\n")
        print(f"\nSaved JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
