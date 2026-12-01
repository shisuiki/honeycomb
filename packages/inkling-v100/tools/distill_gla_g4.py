#!/usr/bin/env python3
"""Sequential student-forced KL + W_O-weighted STE-FP8 GLA-g4 distillation for Inkling-2-Mini.

Distills post-prologue TP4-native GLA-g4 projectors `(w_down, u_k_t, u_v)` across all 8 global
logical visits (`l5_p0`, `l11_p0..2`, `l17_p0..2`, `l23_p0`) plus shared ELR projectors
(`l11_elr`, `l17_elr`) in parallel across 4 GPUs (1 TP group per GPU).

Key improvements over zero-retrain SVD:
  1. Damped Q/O metric (`reg=1e-2`) + DCT-II orthogonal latent variance equalization init
     (fixes ill-conditioned 500x-6000x FP8 latent outliers & needle-retrieval collapse).
  2. Sequential student-forced propagation: each global visit sees real student activations
     carrying upstream GLA errors (including recurrent core passes 0->1->2) and actively
     compensates via post-W_O output matching + exact attention-distribution KL (with sink).
  3. Straight-Through Estimator (STE) for BOTH FP16 projector weights and unit-scale FP8
     E4M3FN latent quantization (`+-448`) + soft headroom penalty (`|c| <= 360`) so the saved
     FP16 `.safetensors` checkpoint has zero runtime quantization drop.
  4. Strictly disjoint training data: on-policy Inkling rollouts (`eval_shard.pt[:24]`) +
     synthetic 1,350-token multi-needle retrieval sequences (seeds 100..111); evaluated on
     strictly held-out `PROMPTS`, needle seeds 0..1, and `eval_shard.pt[56:60]`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_fp8_oracle import (  # noqa: E402
    DEVICE,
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
from eval_lossy_oracle import eval_metrics, run_inkling_variant  # noqa: E402

GLOBAL_LAYERS = {5, 11, 17, 23}


def make_dct_orth(n: int, dtype=torch.float64) -> torch.Tensor:
    k = torch.arange(n, dtype=dtype).unsqueeze(1)
    i = torch.arange(n, dtype=dtype).unsqueeze(0)
    c = torch.cos(math.pi * (i + 0.5) * k / n)
    c[0] *= math.sqrt(1.0 / n)
    c[1:] *= math.sqrt(2.0 / n)
    return c


def make_needle_prompt(seed: int, n_filler: int = 24) -> str:
    rng = random.Random(seed)
    keys = [
        f"ALPHA-{rng.randint(100,999)}",
        f"BETA-{rng.randint(100,999)}",
        f"GAMMA-{rng.randint(100,999)}",
        f"DELTA-{rng.randint(100,999)}",
    ]
    vals = [str(rng.randint(100000, 999999)) for _ in range(4)]
    filler_bank = [
        "Distributed log compaction merges immutable SSTable segments across NVMe tiers while keeping read amplification bounded under skewed Zipfian workloads.",
        "Thermal throttling on dense GPU nodes depends on coolant inlet temperature, TIM contact pressure, and transient power-limit headroom during collective all-reduce bursts.",
        "Quasi-geostrophic potential vorticity conservation connects meridional temperature gradients to vertical wind shear across synoptic-scale midlatitude eddies.",
        "Linear-scan register allocation splits live intervals around cold exception paths so inner loops keep matrix accumulators resident without stack traffic.",
        "Biaxial tensile strain lifts conduction-band valley degeneracy in silicon MOSFET channels and suppresses intervalley phonon scattering at room temperature.",
        "Deterministic state-machine replication appends sequenced transactions to an RDMA ring buffer before acknowledging fills to downstream subscribers.",
    ]
    parts = ["System Configuration & Passkey Archive:\n"]
    positions = sorted(rng.sample(range(n_filler), 4))
    pos_map = {p: (keys[j], vals[j]) for j, p in enumerate(positions)}
    for idx in range(n_filler):
        if idx in pos_map:
            k, v = pos_map[idx]
            parts.append(f"[RECORD {idx:02d}] Secret passkey for {k} is {v}. Keep exact.\n")
        parts.append(f"Note {idx:02d}: {filler_bank[(idx + seed) % len(filler_bank)]} "
                     f"(rev {rng.randint(10,99)}.{rng.randint(100,999)})\n")
    parts.append("\nRecall every recorded passkey in order:\n")
    for k, v in zip(keys, vals):
        parts.append(f"- {k} = {v}\n")
    return "".join(parts)


def ste_fp16(x: torch.Tensor) -> torch.Tensor:
    return x + (x.half().float() - x).detach()


def ste_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    q = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return x + (q - x).detach()


def fit_single_group_qo_dct(
    X: torch.Tensor,
    cq_pair: list[torch.Tensor],
    mv_pair: tuple[torch.Tensor, torch.Tensor],
    rank: int,
    reg: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Fixed damped Q/O-weighted SVD + DCT-II orthogonal variance equalization."""
    hd = 128
    blocks_m, blocks_inv = [], []
    for sub in range(2):
        cq = 0.5 * (cq_pair[sub] + cq_pair[sub].t())
        tr_c = float(torch.trace(cq).item()) / hd
        cq = cq / max(tr_c, 1e-12) + reg * torch.eye(hd, dtype=torch.float64)
        L = torch.linalg.cholesky(cq)
        blocks_m.append(L.t())
        blocks_inv.append(torch.linalg.inv(L.t()))
    for sub in range(2):
        mv = 0.5 * (mv_pair[sub] + mv_pair[sub].t())
        tr_m = float(torch.trace(mv).item()) / hd
        mv = mv / max(tr_m, 1e-12) + reg * torch.eye(hd, dtype=torch.float64)
        L = torch.linalg.cholesky(mv)
        blocks_m.append(L.t())
        blocks_inv.append(torch.linalg.inv(L.t()))

    M = torch.block_diag(*blocks_m)
    Minv = torch.block_diag(*blocks_inv)
    Xm = X @ M.t()
    _, S, Vh = torch.linalg.svd(Xm, full_matrices=False)
    Vr = Vh[:rank]
    tail_e = float((S[rank:].square().sum() / S.square().sum()).item())

    # DCT-II orthogonal rotation equalizes singular-mode variance across all `rank` FP8 channels!
    R = make_dct_orth(rank, dtype=torch.float64)
    w_down_f64 = M.t() @ Vr.t() @ R.t()  # [512, r]
    w_up_f64 = R @ Vr @ Minv.t()         # [r, 512]

    # Calibrate static FP8 latent scale with generous headroom (absmax <= 260 inside +-448)
    lat_cal = (X @ w_down_f64).abs().amax().item()
    s_lat = max(lat_cal / 260.0, 1e-4)

    w_down_s = (w_down_f64 / s_lat).to(torch.float16)
    w_up_s = (w_up_f64 * s_lat).to(torch.float16)
    u_k_t = torch.stack(
        [w_up_s[:, 0:hd].t().contiguous(), w_up_s[:, hd : 2 * hd].t().contiguous()], dim=0
    )
    u_v = torch.stack(
        [w_up_s[:, 2 * hd : 3 * hd].contiguous(), w_up_s[:, 3 * hd : 4 * hd].contiguous()], dim=0
    )
    return w_down_s, u_k_t, u_v, tail_e


def build_gla_projs_from_st(
    st_dict: dict[str, torch.Tensor], use_elr: bool, dev: torch.device = DEVICE
) -> dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    one = torch.tensor(1.0, dtype=torch.float32, device=dev)
    projs: dict[tuple[int, int], list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
    visits = [(5, 0), (11, 0), (11, 1), (11, 2), (17, 0), (17, 1), (17, 2), (23, 0)]
    for layer_id, pass_idx in visits:
        key = f"l{layer_id}_elr" if (use_elr and layer_id in (11, 17)) else f"l{layer_id}_p{pass_idx}"
        wd = st_dict[f"{key}.w_down"].to(dev)
        ukt = st_dict[f"{key}.u_k_t"].to(dev)
        uv = st_dict[f"{key}.u_v"].to(dev)
        g_list = []
        for g in range(4):
            w_up = torch.cat([ukt[g, 0].t(), ukt[g, 1].t(), uv[g, 0], uv[g, 1]], dim=-1).float()
            g_list.append((wd[g].float(), w_up, one))
        projs[(layer_id, pass_idx)] = g_list
    return projs


def compute_rel_bias_group(r_c: torch.Tensor, rel_proj: torch.Tensor, rel_extent: int) -> torch.Tensor:
    """Compute causal-masked sheared relative bias [6, T, T] fp16 for one TP group (6 Q heads)."""
    T = r_c.shape[0]
    rel_all = torch.einsum("thd,de->the", r_c.float(), rel_proj.float())
    idx = torch.arange(T, device=r_c.device)
    dist = idx[:, None] - idx[None, :]
    in_rel = (dist >= 0) & (dist < rel_extent)
    safe_dist = dist.clamp(0, rel_extent - 1)
    rel_b = rel_all.permute(1, 0, 2).gather(2, safe_dist.unsqueeze(0).expand(6, T, T))
    rel_b = torch.where(in_rel.unsqueeze(0), rel_b, torch.zeros_like(rel_b))
    rel_b = rel_b.masked_fill((dist < 0).unsqueeze(0), float("-inf"))
    return rel_b


def distill_one_group(
    g: int,
    gpu_id: int,
    init_wd: torch.Tensor,     # [512, r] fp16 CPU (pre-divided by s_lat)
    init_ukt: torch.Tensor,    # [2, 128, r] fp16 CPU (pre-multiplied by s_lat)
    init_uv: torch.Tensor,     # [2, r, 128] fp16 CPU (pre-multiplied by s_lat)
    wo_g_cpu: torch.Tensor,    # [2304, 768] fp16 CPU
    seq_pack: list[dict],
    *,
    steps: int = 320,
    batch_seqs: int = 4,
    lr: float = 3e-4,
    kl_w: float = 0.20,
    anchor_w: float = 1e-4,
) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Optimize (w_down, u_k_t, u_v) in scale-balanced unit coordinates on GPU `gpu_id`."""
    dev = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(dev)
    hd = 128
    scale = hd ** -0.5

    wo_g = wo_g_cpu.to(dev, dtype=torch.float32)  # [2304, 768]
    # Keep staged sequences in FP16 on GPU (~4x lower VRAM, zero OOM even on 90-seq ELR!)
    gpu_seqs = []
    for item in seq_pack:
        gpu_seqs.append({
            "q_stu": item["q_stu"].to(dev),
            "kv_stu": item["kv_stu"].to(dev),
            "r_stu": item["r_stu"].to(dev),
            "sinks_stu": item["sinks_stu"].to(dev),
            "gate_stu": item["gate_stu"].to(dev),
            "y_tea": item["y_tea"].to(dev),
            "q_tea": item["q_tea"].to(dev),
            "k_tea": item["k_tea"].to(dev),
            "r_tea": item["r_tea"].to(dev),
            "sinks_tea": item["sinks_tea"].to(dev),
            "w_tok": item["w_tok"].to(dev, dtype=torch.float32),
        })
    rel_proj = seq_pack[0]["rel_proj"].to(dev, dtype=torch.float32)
    rel_extent = int(seq_pack[0]["rel_extent"])

    # Unfold s_lat into balanced unit-scale coordinates so wd, ukt, uv share identical O(0.05) scale!
    wd_f = init_wd.to(dev, dtype=torch.float32)
    ukt_f = init_ukt.to(dev, dtype=torch.float32)
    uv_f = init_uv.to(dev, dtype=torch.float32)
    up_rms = math.sqrt(float((ukt_f.square().mean() + uv_f.square().mean()).item()) * 0.5)
    dn_rms = math.sqrt(float(wd_f.square().mean().item()))
    s_lat = max(math.sqrt(up_rms / max(dn_rms, 1e-8)), 1e-4)

    wd0 = (wd_f * s_lat).detach()
    ukt0 = (ukt_f / s_lat).detach()
    uv0 = (uv_f / s_lat).detach()

    wd = wd0.clone().requires_grad_(True)
    ukt = ukt0.clone().requires_grad_(True)
    uv = uv0.clone().requires_grad_(True)

    opt = torch.optim.AdamW([wd, ukt, uv], lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    warmup = min(20, max(1, steps // 10))

    def lr_lambda(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = float(step_i - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def seq_loss_fn(s: dict, wd_eff: torch.Tensor, ukt_eff: torch.Tensor, uv_eff: torch.Tensor, s_use: float, use_ste: bool):
        kv_stu = s["kv_stu"].float()
        q_stu = s["q_stu"].float()
        r_stu = s["r_stu"].float()
        sinks_stu = s["sinks_stu"].float()
        gate_stu = s["gate_stu"].float()
        y_tea = s["y_tea"].float()
        w_tok = s["w_tok"]
        T = kv_stu.shape[0]

        c_scaled = (kv_stu @ wd_eff) / s_use  # unit-scale FP8 coordinates (target absmax <= 280)
        if use_ste:
            c_q = ste_fp8_e4m3(c_scaled) * s_use
        else:
            c_q = c_scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s_use
        sat = F.relu(c_scaled.abs() - 350.0).square().mean()

        q_lat = torch.einsum("tgqh,ghr->tgqr", q_stu.view(T, 2, 3, hd), ukt_eff).reshape(T, 6, -1)
        scores_stu = torch.einsum("thr,sr->hts", q_lat, c_q) * scale
        rel_b_stu = compute_rel_bias_group(r_stu, rel_proj, rel_extent)
        scores_stu = scores_stu + rel_b_stu
        lse_stu = torch.logsumexp(scores_stu, dim=-1)
        lse_aug_stu = torch.logaddexp(lse_stu, sinks_stu.t())
        probs_stu = torch.exp(scores_stu - lse_stu.unsqueeze(-1))
        o_lat = torch.einsum("hts,sr->thr", probs_stu, c_q).view(T, 2, 3, -1)
        o_stu = torch.einsum("tgqr,grh->tgqh", o_lat, uv_eff).reshape(T, 6, hd)
        o_stu = o_stu * torch.sigmoid(gate_stu)
        o_stu = o_stu * torch.sigmoid(lse_stu.t() - sinks_stu).unsqueeze(-1)
        y_stu = o_stu.reshape(T, 768) @ wo_g.t()

        diff_sq = (y_stu - y_tea).square().mean(dim=-1)
        ref_sq = y_tea.square().mean(dim=-1).clamp_min(1e-4)
        mse_i = ((diff_sq / ref_sq) * w_tok).sum() / w_tok.sum()

        with torch.no_grad():
            k_tea_exp = s["k_tea"].float().repeat_interleave(3, dim=1)
            scores_tea = torch.einsum("thd,shd->hts", s["q_tea"].float(), k_tea_exp) * scale
            rel_b_tea = compute_rel_bias_group(s["r_tea"].float(), rel_proj, rel_extent)
            scores_tea = scores_tea + rel_b_tea
            lse_tea = torch.logsumexp(scores_tea, dim=-1)
            sinks_tea = s["sinks_tea"].float()
            lse_aug_tea = torch.logaddexp(lse_tea, sinks_tea.t())
            log_p_tea = scores_tea - lse_aug_tea.unsqueeze(-1)
            p_tea = torch.exp(log_p_tea)
            log_psink_tea = sinks_tea.t() - lse_aug_tea
            psink_tea = torch.exp(log_psink_tea)

        log_p_stu = scores_stu - lse_aug_stu.unsqueeze(-1)
        log_psink_stu = sinks_stu.t() - lse_aug_stu
        kl_tok = torch.where(
            p_tea > 1e-12, p_tea * (log_p_tea - log_p_stu), torch.zeros_like(p_tea)
        ).sum(dim=-1) + psink_tea * (log_psink_tea - log_psink_stu)
        kl_i = (kl_tok.mean(dim=0) * w_tok).sum() / w_tok.sum()
        return mse_i, kl_i, sat

    @torch.no_grad()
    def fold_to_fp16(wd_t: torch.Tensor, ukt_t: torch.Tensor, uv_t: torch.Tensor):
        cmax = 0.0
        for s in gpu_seqs:
            cm = float((s["kv_stu"].float() @ wd_t).abs().amax().item())
            if cm > cmax:
                cmax = cm
        s_new = max(cmax / 260.0, 1e-4)
        return (
            (wd_t / s_new).half().contiguous(),
            (ukt_t * s_new).half().contiguous(),
            (uv_t * s_new).half().contiguous(),
            s_new,
        )

    @torch.no_grad()
    def eval_folded_all(wd_h: torch.Tensor, ukt_h: torch.Tensor, uv_h: torch.Tensor) -> tuple[float, float, float]:
        # Evaluate EXACT runtime FP16 folded weights + unit-scale FP8 E4M3FN!
        wd_e, ukt_e, uv_e = wd_h.float(), ukt_h.float(), uv_h.float()
        m_sum = 0.0
        k_sum = 0.0
        for s in gpu_seqs:
            mi, ki, _ = seq_loss_fn(s, wd_e, ukt_e, uv_e, 1.0, use_ste=False)
            m_sum += float(mi.item())
            k_sum += float(ki.item())
        n = len(gpu_seqs)
        m_avg, k_avg = m_sum / n, k_sum / n
        return m_avg + kl_w * k_avg, m_avg, k_avg

    best_loss, mse0, kl0 = eval_folded_all(init_wd.to(dev), init_ukt.to(dev), init_uv.to(dev))
    best_state = (init_wd.clone(), init_ukt.clone(), init_uv.clone())

    rng = random.Random(1234 + g)
    n_total = len(gpu_seqs)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        idxs = rng.sample(range(n_total), min(batch_seqs, n_total))
        nb = float(len(idxs))
        # Per-sequence gradient accumulation keeps peak VRAM < 1.5 GB per GPU!
        for si in idxs:
            wd_eff = ste_fp16(wd / s_lat) * s_lat
            ukt_eff = ste_fp16(ukt * s_lat) / s_lat
            uv_eff = ste_fp16(uv * s_lat) / s_lat
            mi, ki, sati = seq_loss_fn(gpu_seqs[si], wd_eff, ukt_eff, uv_eff, s_lat, use_ste=True)
            ((mi + kl_w * ki + 1e-3 * sati) / nb).backward()
        if anchor_w > 0.0:
            anc = anchor_w * ((wd - wd0).square().mean() + (ukt - ukt0).square().mean() + (uv - uv0).square().mean())
            anc.backward()
        torch.nn.utils.clip_grad_norm_([wd, ukt, uv], max_norm=1.0)
        opt.step()
        sched.step()
        if (step + 1) % 80 == 0 or step + 1 == steps:
            wd_h, ukt_h, uv_h, _ = fold_to_fp16(wd.detach(), ukt.detach(), uv.detach())
            val_loss, _, _ = eval_folded_all(wd_h, ukt_h, uv_h)
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = (wd_h.cpu(), ukt_h.cpu(), uv_h.cpu())

    _, mse1, kl1 = eval_folded_all(best_state[0].to(dev), best_state[1].to(dev), best_state[2].to(dev))
    del gpu_seqs, wo_g, wd, ukt, uv, wd0, ukt0, uv0
    torch.cuda.synchronize(dev)

    return g, best_state[0], best_state[1], best_state[2], {
        "mse0": round(mse0, 6), "mse1": round(mse1, 6),
        "kl0": round(kl0, 6), "kl1": round(kl1, 6),
    }


def init_states(input_ids_list: list[torch.Tensor], cfg: dict, embed_w: torch.Tensor, embed_norm_w: torch.Tensor):
    H = cfg["hidden_size"]
    eps = cfg["rms_norm_eps"]
    states = []
    for p_idx, ids in enumerate(input_ids_list):
        T = ids.numel()
        pos = torch.arange(T, device=DEVICE, dtype=torch.float32)
        tau = 1.0 + cfg["log_scaling_alpha"] * torch.log(
            ((pos + 1.0) / cfg["log_scaling_n_floor"]).clamp_min(1.0)
        )
        emb = F.embedding(ids, embed_w)
        s0 = rms_norm_f32(emb, embed_norm_w, eps)
        stack = torch.zeros((6, T, H), dtype=torch.float32, device=DEVICE)
        stack[0].copy_(s0)
        states.append({
            "p_idx": p_idx, "T": T, "tau": tau, "stack": stack, "num_blocks": 0,
            "inputs": None, "bank": None, "prelude_blocks": None,
            "prelude_partial": None, "prelude_dests": None,
        })
    return states


@torch.no_grad()
def run_distillation_for_rank(
    rank: int,
    train_ids: list[torch.Tensor],
    is_needle: list[bool],
    cfg: dict,
    ws: WeightStore,
    out_init_path: Path,
    out_dist_path: Path,
    *,
    steps: int = 320,
    lr: float = 2e-3,
    kl_w: float = 0.15,
    n_gpus: int = 4,
) -> dict:
    t0 = time.time()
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

    tea_states = init_states(train_ids, cfg, embed_w, embed_norm_w)
    stu_states = init_states(train_ids, cfg, embed_w, embed_norm_w)
    del embed_w

    visits = [(i, 0) for i in range(core_start)]
    visits += [(i, p) for p in range(num_passes) for i in range(core_start, core_end)]
    visits += [(i, 0) for i in range(core_end, num_layers)]

    def lin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.mm(x.half(), w.half().t(), out_dtype=torch.float32)

    init_tensors: dict[str, torch.Tensor] = {}
    dist_tensors: dict[str, torch.Tensor] = {}
    # Keep per-layer pass stats for ELR shared projector distillation (L11 & L17)
    elr_buf: dict[int, dict] = {11: {"passes": [], "cq": None, "mv": None}, 17: {"passes": [], "cq": None, "mv": None}}
    summary: dict[str, dict] = {}

    for visit, (i, pass_idx) in enumerate(visits):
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

        def prep_qkv_for_state(st: dict):
            T = st["T"]
            stack = st["stack"]
            nb = st["num_blocks"]
            inputs = st["inputs"]
            bank = st["bank"]
            if i == core_start and not looped:
                st["prelude_blocks"] = nb
                st["prelude_partial"] = stack[nb].clone()
            elif i == core_start:
                bank = stack[st["prelude_blocks"] + 1 : nb + 1].clone()
                st["bank"] = bank
                nb = st["prelude_blocks"]
                st["num_blocks"] = nb
                stack[nb].copy_(st["prelude_partial"])
                if st["prelude_dests"] is None:
                    st["prelude_dests"] = attn_res_f32(
                        stack[:nb], st["prelude_partial"], None, attn_queries[i - 1], None, 0.0, True
                    )
                inputs = st["prelude_dests"]
            partial = stack[nb]
            messages = None
            if looped:
                messages = attn_res_f32(bank[:1], bank[1], None, msg_queries[i - core_start], None, 0.0, True)
                dests = inputs.expand(3, -1, -1) if is_local else inputs
                nw = an_w.expand(3, -1) if is_local else an_w
                attn_in = []
                for s_idx in range(3):
                    d_norm = rms_norm_f32(dests[s_idx], None, 1e-6)
                    m_norm = rms_norm_f32(messages[s_idx], None, 1e-6)
                    hid = lin(torch.cat([d_norm, m_norm], dim=-1), c_down[s_idx]).half()
                    gain = torch.tanh(lin(hid, c_gain[s_idx]))
                    fgt = torch.tanh(lin(hid, c_fgt[s_idx]))
                    attn_in.append(rms_norm_f32((1.0 - fgt) * dests[s_idx] + gain * messages[s_idx], nw[s_idx], eps))
                x_q, x_k, x_v = attn_in[0].half(), attn_in[1].half(), attn_in[2].half()
            elif inputs is None:
                x_q = rms_norm_f32(partial, an_w[0], eps).half()
                x_k = x_v = x_q
            else:
                x_q = inputs[0].half()
                x_k = (inputs[0] if is_local else inputs[1]).half()
                x_v = (inputs[0] if is_local else inputs[2]).half()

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
            q_c = l2_clip_f32(q * q_scale.float().unsqueeze(0), qk_clip, eps)
            r_c = l2_clip_f32(r * r_scale.float().unsqueeze(0), rel_clip, eps)
            if not is_local:
                q_c = q_c.half().float() * st["tau"][:, None, None]
                r_c = r_c.half().float() * st["tau"][:, None, None]
            k_c = l2_clip_f32(k.view(T, n_kv, hd), qk_clip, eps)
            v_c = rms_norm_f32(v.view(T, n_kv, hd), None, eps)
            return messages, q_c, r_c, k_c, v_c, gate_a, sinks

        def run_attn_post(T: int, q_c, r_c, k_c, v_c, gate_a, sinks):
            rep = n_heads // n_kv
            k_exp = k_c.repeat_interleave(rep, dim=1)
            v_exp = v_c.repeat_interleave(rep, dim=1)
            scores = torch.einsum("thd,shd->hts", q_c.half().float(), k_exp) * (hd ** -0.5)
            idx = torch.arange(T, device=DEVICE)
            rel_all = torch.einsum("thd,de->the", r_c.half().float(), rel_proj.float())
            dist = idx[:, None] - idx[None, :]
            in_rel = (dist >= 0) & (dist < rel_extent)
            safe_dist = dist.clamp(0, rel_extent - 1)
            rel_b = rel_all.permute(1, 0, 2).gather(2, safe_dist.unsqueeze(0).expand(n_heads, T, T))
            rel_b = torch.where(in_rel.unsqueeze(0), rel_b, torch.zeros_like(rel_b))
            scores = scores + rel_b
            causal_mask = dist >= 0
            if is_local:
                causal_mask = causal_mask & (dist < sw)
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
            lse = torch.logsumexp(scores, dim=-1)
            probs = torch.softmax(scores, dim=-1)
            o = torch.einsum("hts,shd->thd", probs, v_exp)
            o = o * torch.sigmoid(gate_a.view(T, n_heads, hd))
            o = o * torch.sigmoid(lse.t() - sinks).unsqueeze(-1)
            return o

        # ---- Global visit: distill GLA projectors BEFORE advancing student! ----
        distilled_projs_g = None
        if not is_local:
            key = f"l{i}_p{pass_idx}"
            wo_f = wo.float().view(H, 4, 2, 3, hd)
            mv_list = []
            for g in range(4):
                m0 = torch.einsum("rqd,rqe->de", wo_f[:, g, 0], wo_f[:, g, 0]).double().cpu()
                m1 = torch.einsum("rqd,rqe->de", wo_f[:, g, 1], wo_f[:, g, 1]).double().cpu()
                mv_list.append((m0, m1))

            kv_list = [[] for _ in range(4)]
            cq_sum = [[torch.zeros(hd, hd, dtype=torch.float64), torch.zeros(hd, hd, dtype=torch.float64)] for _ in range(4)]
            group_packs: list[list[dict]] = [[] for _ in range(4)]
            tea_cache = []
            stu_cache = []
            rel_proj_cpu = rel_proj.detach().half().cpu()

            for si, (st_t, st_s) in enumerate(zip(tea_states, stu_states)):
                T = st_t["T"]
                msg_t, qt, rt, kt, vt, gt, skt = prep_qkv_for_state(st_t)
                msg_s, qs, rs, ks, vs, gs, sks = prep_qkv_for_state(st_s)
                # Teacher exact FP8-KV attention output
                kt_q = kt.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                vt_q = vt.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                ot = run_attn_post(T, qt, rt, kt_q, vt_q, gt, skt)  # [T, 24, 128]
                tea_cache.append((msg_t, ot))
                stu_cache.append((msg_s, qs, rs, ks, vs, gs, sks))

                w_tok = torch.ones((T,), dtype=torch.float32)
                if is_needle[si] and T > 96:
                    w_tok[-96:] = 4.0

                q_g_s = qs.view(T, 4, 2, 3, hd)
                for g in range(4):
                    kv_g = torch.cat([ks[:, 2 * g], ks[:, 2 * g + 1], vs[:, 2 * g], vs[:, 2 * g + 1]], dim=-1)
                    kv_list[g].append(kv_g.double().cpu())
                    for sub in range(2):
                        qsub = q_g_s[:, g, sub].reshape(-1, hd).double()
                        cq_sum[g][sub] += (qsub.t() @ qsub).cpu()
                    wo_g = wo[:, g * 768 : (g + 1) * 768].float()
                    y_tea_g = ot[:, g * 6 : (g + 1) * 6, :].reshape(T, 768) @ wo_g.t()
                    group_packs[g].append({
                        "q_stu": qs[:, g * 6 : (g + 1) * 6].half().cpu(),
                        "kv_stu": kv_g.half().cpu(),
                        "r_stu": rs[:, g * 6 : (g + 1) * 6].half().cpu(),
                        "sinks_stu": sks[:, g * 6 : (g + 1) * 6].half().cpu(),
                        "gate_stu": gs.view(T, n_heads, hd)[:, g * 6 : (g + 1) * 6].half().cpu(),
                        "y_tea": y_tea_g.half().cpu(),
                        "q_tea": qt[:, g * 6 : (g + 1) * 6].half().cpu(),
                        "k_tea": kt_q[:, 2 * g : 2 * g + 2].half().cpu(),
                        "r_tea": rt[:, g * 6 : (g + 1) * 6].half().cpu(),
                        "sinks_tea": skt[:, g * 6 : (g + 1) * 6].half().cpu(),
                        "w_tok": w_tok,
                        "rel_proj": rel_proj_cpu,
                        "rel_extent": rel_extent,
                    })

            # Fit damped Q/O + DCT init for all 4 groups
            init_wds, init_ukts, init_uvs, tails = [], [], [], []
            for g in range(4):
                X = torch.cat(kv_list[g], dim=0)
                wd0, ukt0, uv0, tail_e = fit_single_group_qo_dct(X, cq_sum[g], mv_list[g], rank, reg=1e-2)
                init_wds.append(wd0)
                init_ukts.append(ukt0)
                init_uvs.append(uv0)
                tails.append(tail_e)
            init_tensors[f"{key}.w_down"] = torch.stack(init_wds, dim=0).contiguous()
            init_tensors[f"{key}.u_k_t"] = torch.stack(init_ukts, dim=0).contiguous()
            init_tensors[f"{key}.u_v"] = torch.stack(init_uvs, dim=0).contiguous()

            # Parallel 4-GPU distillation across TP groups g = 0..3!
            torch.cuda.synchronize()
            wo_cpu_slices = [wo[:, g * 768 : (g + 1) * 768].detach().half().cpu() for g in range(4)]
            dist_wds: list[torch.Tensor | None] = [None] * 4
            dist_ukts: list[torch.Tensor | None] = [None] * 4
            dist_uvs: list[torch.Tensor | None] = [None] * 4
            g_stats: list[dict | None] = [None] * 4
            with torch.enable_grad():
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, n_gpus)) as ex:
                    futs = [
                        ex.submit(
                            distill_one_group, g, g % n_gpus,
                            init_wds[g], init_ukts[g], init_uvs[g], wo_cpu_slices[g], group_packs[g],
                            steps=steps, lr=lr, kl_w=kl_w,
                        )
                        for g in range(4)
                    ]
                    for f in concurrent.futures.as_completed(futs):
                        g_id, wd_d, ukt_d, uv_d, st_d = f.result()
                        dist_wds[g_id] = wd_d
                        dist_ukts[g_id] = ukt_d
                        dist_uvs[g_id] = uv_d
                        g_stats[g_id] = st_d
            torch.cuda.set_device(DEVICE)

            dist_tensors[f"{key}.w_down"] = torch.stack(dist_wds, dim=0).contiguous()  # type: ignore[arg-type]
            dist_tensors[f"{key}.u_k_t"] = torch.stack(dist_ukts, dim=0).contiguous()  # type: ignore[arg-type]
            dist_tensors[f"{key}.u_v"] = torch.stack(dist_uvs, dim=0).contiguous()    # type: ignore[arg-type]

            m0 = sum(s["mse0"] for s in g_stats) / 4  # type: ignore[index]
            m1 = sum(s["mse1"] for s in g_stats) / 4  # type: ignore[index]
            k0 = sum(s["kl0"] for s in g_stats) / 4   # type: ignore[index]
            k1 = sum(s["kl1"] for s in g_stats) / 4   # type: ignore[index]
            summary[key] = {"tail_pct": round(100 * sum(tails) / 4, 2), "mse0": round(m0, 5), "mse1": round(m1, 5), "kl0": round(k0, 5), "kl1": round(k1, 5)}
            print(
                f"  [r={rank}] {key:7s}: tail={100*sum(tails)/4:4.2f}% | "
                f"relMSE {m0:.5f} -> {m1:.5f} ({m1/max(m0,1e-9):.2f}x) | "
                f"attnKL {k0:.5f} -> {k1:.5f} ({k1/max(k0,1e-9):.2f}x) | "
                f"t={time.time()-t0:.1f}s",
                flush=True,
            )

            # Save ELR data on L11 / L17; on pass 2 also fit + distill shared l{i}_elr!
            if i in (11, 17):
                elr_buf[i]["passes"].append(group_packs)
                if elr_buf[i]["cq"] is None:
                    elr_buf[i]["cq"] = [[c.clone() for c in g_c] for g_c in cq_sum]
                    elr_buf[i]["mv"] = mv_list
                else:
                    for g in range(4):
                        for sub in range(2):
                            elr_buf[i]["cq"][g][sub] += cq_sum[g][sub]
                if pass_idx == 2:
                    ekey = f"l{i}_elr"
                    ewds0, eukts0, euvs0 = [], [], []
                    for g in range(4):
                        X_p2 = torch.cat(kv_list[g], dim=0)
                        wd0, ukt0, uv0, _ = fit_single_group_qo_dct(X_p2, elr_buf[i]["cq"][g], elr_buf[i]["mv"][g], rank, reg=1e-2)
                        ewds0.append(wd0); eukts0.append(ukt0); euvs0.append(uv0)
                    init_tensors[f"{ekey}.w_down"] = torch.stack(ewds0, dim=0).contiguous()
                    init_tensors[f"{ekey}.u_k_t"] = torch.stack(eukts0, dim=0).contiguous()
                    init_tensors[f"{ekey}.u_v"] = torch.stack(euvs0, dim=0).contiguous()
                    # For ELR distillation, replace kv_stu in passes 0,1 with pass-2 kv_stu!
                    elr_packs = [[] for _ in range(4)]
                    p2_packs = elr_buf[i]["passes"][2]
                    for g in range(4):
                        for p_i in range(3):
                            for si, item in enumerate(elr_buf[i]["passes"][p_i][g]):
                                copy_item = dict(item)
                                copy_item["kv_stu"] = p2_packs[g][si]["kv_stu"]
                                elr_packs[g].append(copy_item)
                    ewds_d, eukts_d, euvs_d = [None] * 4, [None] * 4, [None] * 4
                    with torch.enable_grad():
                        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, n_gpus)) as ex:
                            futs = [
                                ex.submit(
                                    distill_one_group, g, g % n_gpus,
                                    ewds0[g], eukts0[g], euvs0[g], wo_cpu_slices[g], elr_packs[g],
                                    steps=steps, lr=lr, kl_w=kl_w, batch_seqs=6,
                                )
                                for g in range(4)
                            ]
                            for f in concurrent.futures.as_completed(futs):
                                g_id, wd_d, ukt_d, uv_d, _ = f.result()
                                ewds_d[g_id] = wd_d; eukts_d[g_id] = ukt_d; euvs_d[g_id] = uv_d
                    torch.cuda.set_device(DEVICE)
                    dist_tensors[f"{ekey}.w_down"] = torch.stack(ewds_d, dim=0).contiguous()  # type: ignore[arg-type]
                    dist_tensors[f"{ekey}.u_k_t"] = torch.stack(eukts_d, dim=0).contiguous()  # type: ignore[arg-type]
                    dist_tensors[f"{ekey}.u_v"] = torch.stack(euvs_d, dim=0).contiguous()    # type: ignore[arg-type]
                    elr_buf[i]["passes"].clear()

            # Build GPU projectors for advancing student through this global visit
            distilled_projs_g = []
            for g in range(4):
                wd_g = dist_wds[g].to(DEVICE).float()  # type: ignore[union-attr]
                ukt_g = dist_ukts[g].to(DEVICE).float()  # type: ignore[union-attr]
                uv_g = dist_uvs[g].to(DEVICE).float()  # type: ignore[union-attr]
                w_up_g = torch.cat([ukt_g[0].t(), ukt_g[1].t(), uv_g[0], uv_g[1]], dim=-1)
                distilled_projs_g.append((wd_g, w_up_g))

        # ---- Advance BOTH teacher & student through attention + MoE ----
        pre_mlp = []
        active_experts: set[int] = set()
        for role, state_list in (("tea", tea_states), ("stu", stu_states)):
            for si, st in enumerate(state_list):
                T = st["T"]
                if is_local:
                    messages, q_c, r_c, k_c, v_c, gate_a, sinks = prep_qkv_for_state(st)
                    k_q = k_c.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                    v_q = v_c.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                    o = run_attn_post(T, q_c, r_c, k_q, v_q, gate_a, sinks)
                elif role == "tea":
                    messages, o = tea_cache[si]
                else:
                    messages, q_c, r_c, k_c, v_c, gate_a, sinks = stu_cache[si]
                    k_new = torch.empty_like(k_c)
                    v_new = torch.empty_like(v_c)
                    for g in range(4):
                        wd_g, w_up_g = distilled_projs_g[g]  # type: ignore[index]
                        kv_g = torch.cat([k_c[:, 2 * g], k_c[:, 2 * g + 1], v_c[:, 2 * g], v_c[:, 2 * g + 1]], dim=-1)
                        lat_q = (kv_g @ wd_g).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
                        rec_kv = lat_q @ w_up_g
                        k_new[:, 2 * g] = rec_kv[:, 0:hd]
                        k_new[:, 2 * g + 1] = rec_kv[:, hd : 2 * hd]
                        v_new[:, 2 * g] = rec_kv[:, 2 * hd : 3 * hd]
                        v_new[:, 2 * g + 1] = rec_kv[:, 3 * hd : 4 * hd]
                    o = run_attn_post(T, q_c, r_c, k_new, v_new, gate_a, sinks)

                attn_out = static_sconv_f32(lin(o.reshape(T, n_heads * hd).half(), wo), attn_sw)
                stack = st["stack"]
                nb = st["num_blocks"]
                partial = stack[nb]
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
                    hid = lin(torch.cat([d_norm, m_norm], dim=-1), c_down[3]).half()
                    gain = torch.tanh(lin(hid, c_gain[3]))
                    fgt = torch.tanh(lin(hid, c_fgt[3]))
                    x_mlp = rms_norm_f32((1.0 - fgt) * mlp_in[0] + gain * messages[3], mn_w[0], eps).half()
                else:
                    x_mlp = mlp_in[0].half()
                residual = None if first else partial
                if residual is None:
                    nb += 1
                    st["num_blocks"] = nb
                router_logits = lin(x_mlp, gate_w)
                sel = torch.sigmoid(router_logits) + gate_b.unsqueeze(0)
                topk_idx = torch.topk(sel, k=topk, dim=-1).indices
                top_logits = router_logits.gather(1, topk_idx)
                topk_w = torch.softmax(F.logsigmoid(top_logits), dim=-1) * route_scale
                active_experts.update(topk_idx.unique().tolist())
                pre_mlp.append((st, x_mlp, topk_idx, topk_w, attn_out, residual))

        # Shared expert dequantization ONCE for both teacher & student!
        moe_outs = [torch.zeros((st["T"], H), dtype=torch.float32, device=DEVICE) for st, _, _, _, _, _ in pre_mlp]
        for eid in sorted(active_experts):
            if is_nvfp4:
                w13 = dequant_nvfp4_expert(w13_slice[eid].to(DEVICE), s13_slice[eid].to(DEVICE), float(g13_all[eid].item())).half()
                w2 = dequant_nvfp4_expert(w2_slice[eid].to(DEVICE), s2_slice[eid].to(DEVICE), float(g2_all[eid].item())).half()
            else:
                w13 = dequant_mxfp8_expert(w13_slice[eid].to(DEVICE), s13_slice[eid].to(DEVICE)).half()
                w2 = dequant_mxfp8_expert(w2_slice[eid].to(DEVICE), s2_slice[eid].to(DEVICE)).half()
            for bi, (st, x_mlp, topk_idx, topk_w, _, _) in enumerate(pre_mlp):
                tok_m, slot_m = torch.where(topk_idx == eid)
                if tok_m.numel() == 0:
                    continue
                gu = torch.mm(x_mlp[tok_m], w13.t(), out_dtype=torch.float32)
                g_v = gate_cap * torch.tanh(gu[:, 0::2] / gate_cap)
                u_v = up_cap * torch.tanh(gu[:, 1::2] / up_cap)
                h_act = (F.silu(g_v) * u_v).half()
                y_e = torch.mm(h_act, w2.t(), out_dtype=torch.float32)
                moe_outs[bi].index_add_(0, tok_m, y_e * topk_w[tok_m, slot_m].unsqueeze(-1))
            del w13, w2

        for bi, (st, _, _, _, attn_out, residual) in enumerate(pre_mlp):
            mlp_out = static_sconv_f32(moe_outs[bi], mlp_sw)
            stack = st["stack"]
            nb = st["num_blocks"]
            acc = attn_out if residual is None else (residual + attn_out)
            stack[nb].copy_(acc + mlp_out)
            st["inputs"] = attn_res_f32(stack[:nb], stack[nb], None, next_q, next_nw, eps, True)

    out_init_path.parent.mkdir(parents=True, exist_ok=True)
    out_dist_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(init_tensors, str(out_init_path))
    save_file(dist_tensors, str(out_dist_path))
    print(f"  [r={rank}] Saved init -> {out_init_path.name} and distilled -> {out_dist_path.name} ({time.time()-t0:.1f}s)", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="/data/models/Inkling-2-Mini")
    ap.add_argument("--shard-path", default="/data/dfly2-checkpoints/i2m/eval/eval_shard.pt")
    ap.add_argument("--out-dir", default="/data/1cat/work/k8v4_gla/ckpts")
    ap.add_argument("--results-out", default="/data/1cat/work/k8v4_gla/results/inkling_distill_summary.json")
    ap.add_argument("--ranks", default="352,384,320,256")
    ap.add_argument("--n-rollout-seqs", type=int, default=20)
    ap.add_argument("--rollout-len", type=int, default=1024)
    ap.add_argument("--n-needle-seqs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=320)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl-weight", type=float, default=0.20)
    args = ap.parse_args()

    t_start = time.time()
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    cfg = json.loads((model_dir / "config.json").read_text())["text_config"]
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    n_gpus = torch.cuda.device_count()
    print(f"Inkling-2-Mini GLA-g4 Light Distillation on {n_gpus}x GPUs | ranks={args.ranks}", flush=True)

    shard = torch.load(args.shard_path, map_location="cpu", weights_only=False)
    ids_all = shard["input_ids"]  # [64, 32768]
    doc_offs = shard.get("doc_offsets", None)

    def extract_clean_doc(row_idx: int, max_len: int) -> torch.Tensor:
        row = ids_all[row_idx]
        if doc_offs is not None and row_idx < len(doc_offs) and len(doc_offs[row_idx]) >= 2:
            # Pick the first document with >= 384 tokens so we never cross packed doc boundaries!
            offs = doc_offs[row_idx]
            for a, b in zip(offs[:-1], offs[1:]):
                if b - a >= 384:
                    return row[a : min(b, a + max_len)].to(dtype=torch.long, device=DEVICE)
            return row[offs[0] : min(offs[1], offs[0] + max_len)].to(dtype=torch.long, device=DEVICE)
        return row[:max_len].to(dtype=torch.long, device=DEVICE)

    # Strictly disjoint train vs held-out eval sequences!
    train_ids: list[torch.Tensor] = []
    is_needle: list[bool] = []
    for s_i in range(args.n_rollout_seqs):
        train_ids.append(extract_clean_doc(s_i, args.rollout_len))
        is_needle.append(False)
    for k in range(args.n_needle_seqs):
        txt = make_needle_prompt(seed=100 + k, n_filler=24)
        train_ids.append(torch.tensor(tok.encode(txt), dtype=torch.long, device=DEVICE))
        is_needle.append(True)

    # Held-out eval suite: 4 standard PROMPTS + 2 multi-needle prompts (seeds 0, 1) + 4 held-out rollouts [56:60]
    eval_std_ids = [torch.tensor(tok.encode(p), dtype=torch.long, device=DEVICE) for _, p in PROMPTS]
    eval_ndl_ids = [torch.tensor(tok.encode(make_needle_prompt(seed=s, n_filler=24)), dtype=torch.long, device=DEVICE) for s in (0, 1)]
    eval_onp_ids = [extract_clean_doc(s_i, 1024) for s_i in range(56, 60)]
    eval_all_ids = eval_std_ids + eval_ndl_ids + eval_onp_ids

    print(
        f"Train: {len(train_ids)} seqs ({sum(x.numel() for x in train_ids)} toks: {args.n_rollout_seqs} rollouts + {args.n_needle_seqs} needles) | "
        f"Held-out Eval: {len(eval_all_ids)} seqs ({sum(x.numel() for x in eval_all_ids)} toks)",
        flush=True,
    )

    ws_f32 = WeightStore(None, set(), torch.float32, model_dir=model_dir)
    ws_p3 = WeightStore(None, set(), torch.float16, model_dir=model_dir)

    print("\n=== Computing Exact FP32 Oracle & FP8 KV Baseline on Held-out Eval ===", flush=True)
    logits_f32_gpu, _ = run_inkling_variant(eval_all_ids, cfg, ws_f32, fp8_kv=False, fp16_compute=False)
    logits_f32 = [t.cpu() for t in logits_f32_gpu]
    del logits_f32_gpu
    torch.cuda.empty_cache()

    logits_fp8_gpu, _ = run_inkling_variant(eval_all_ids, cfg, ws_p3, fp8_kv=True, fp16_compute=True)
    logits_fp8 = [t.cpu() for t in logits_fp8_gpu]
    del logits_fp8_gpu
    torch.cuda.empty_cache()

    def eval_metrics_cpu(ref_list: list[torch.Tensor], test_list: list[torch.Tensor], ids_sub: list[torch.Tensor]) -> dict:
        cos_vals, kl_vals, dnll_vals = [], [], []
        top1_match = 0
        total_pos = 0
        for lr_c, lt_c, ids in zip(ref_list, test_list, ids_sub):
            r = lr_c[:-1].to(DEVICE, dtype=torch.float32)
            t = lt_c[:-1].to(DEVICE, dtype=torch.float32)
            tgt = ids[1:].long().to(DEVICE)
            cos_vals.append(F.cosine_similarity(r, t, dim=-1).cpu())
            log_pr = F.log_softmax(r, dim=-1)
            log_pt = F.log_softmax(t, dim=-1)
            pr = log_pr.exp()
            kl_vals.append((pr * (log_pr - log_pt)).sum(dim=-1).cpu())
            nll_r = -log_pr.gather(1, tgt.unsqueeze(1)).squeeze(1)
            nll_t = -log_pt.gather(1, tgt.unsqueeze(1)).squeeze(1)
            dnll_vals.append((nll_t - nll_r).cpu())
            top1_match += int((r.argmax(dim=-1) == t.argmax(dim=-1)).sum().item())
            total_pos += int(r.shape[0])
            del r, t, log_pr, log_pt, pr
        cos_all = torch.cat(cos_vals)
        kl_all = torch.cat(kl_vals)
        dnll_all = torch.cat(dnll_vals)
        return {
            "cos": round(float(cos_all.mean().item()), 6),
            "kl_mean": round(float(kl_all.mean().item()), 5),
            "kl_p95": round(float(torch.quantile(kl_all, 0.95).item()), 5),
            "dnll": round(float(dnll_all.mean().item()), 5),
            "top1_pct": round(100.0 * top1_match / max(total_pos, 1), 2),
            "n_pos": total_pos,
        }

    def split_eval(logits_test: list[torch.Tensor]) -> dict:
        m_std = eval_metrics_cpu(logits_f32[:4], logits_test[:4], eval_std_ids)
        m_ndl = eval_metrics_cpu(logits_f32[4:6], logits_test[4:6], eval_ndl_ids)
        m_onp = eval_metrics_cpu(logits_f32[6:], logits_test[6:], eval_onp_ids)
        m_all = eval_metrics_cpu(logits_f32, logits_test, eval_all_ids)
        m_vs_fp8 = eval_metrics_cpu(logits_fp8, logits_test, eval_all_ids)
        return {"all": m_all, "std": m_std, "needle": m_ndl, "onpolicy": m_onp, "vs_fp8": m_vs_fp8}

    results: dict = {"fp8_baseline": split_eval(logits_fp8), "ranks": {}}
    fb = results["fp8_baseline"]
    print(
        f"  FP8 Baseline (1.00x): KL_all={fb['all']['kl_mean']:.5f} | "
        f"KL_std={fb['std']['kl_mean']:.5f} | KL_needle={fb['needle']['kl_mean']:.5f} (top1={fb['needle']['top1_pct']}%) | "
        f"KL_onp={fb['onpolicy']['kl_mean']:.5f} (dNLL={fb['onpolicy']['dnll']:+.5f})",
        flush=True,
    )

    for r_str in args.ranks.split(","):
        r = int(r_str.strip())
        print(f"\n================ Distilling Inkling GLA-g4 r={r} ({512/r:.2f}x) ================", flush=True)
        init_p = out_dir / f"inkling2_gla_g4_r{r}_fixed_init.safetensors"
        dist_p = out_dir / f"inkling2_gla_g4_r{r}_distilled.safetensors"
        train_log = run_distillation_for_rank(
            r, train_ids, is_needle, cfg, ws_p3, init_p, dist_p,
            steps=args.steps, lr=args.lr, kl_w=args.kl_weight, n_gpus=n_gpus,
        )
        torch.cuda.empty_cache()

        # Evaluate BOTH init (zero-retrain fixed SVD) and distilled on held-out eval!
        st_init = load_file(str(init_p))
        logits_init_g, _ = run_inkling_variant(eval_all_ids, cfg, ws_p3, fp8_kv=True, fp16_compute=True, gla_projs=build_gla_projs_from_st(st_init, False))
        logits_init = [t.cpu() for t in logits_init_g]
        del logits_init_g
        torch.cuda.empty_cache()
        ev_init = split_eval(logits_init)
        del logits_init

        st_dist = load_file(str(dist_p))
        logits_dist_g, _ = run_inkling_variant(eval_all_ids, cfg, ws_p3, fp8_kv=True, fp16_compute=True, gla_projs=build_gla_projs_from_st(st_dist, False))
        logits_dist = [t.cpu() for t in logits_dist_g]
        del logits_dist_g
        torch.cuda.empty_cache()
        ev_dist = split_eval(logits_dist)
        del logits_dist

        results["ranks"][str(r)] = {
            "ratio_vs_fp8": round(512.0 / r, 3),
            "init_ckpt": str(init_p),
            "dist_ckpt": str(dist_p),
            "train_log": train_log,
            "eval_init": ev_init,
            "eval_dist": ev_dist,
        }
        print(
            f"  [HELD-OUT r={r} INIT ] KL_all={ev_init['all']['kl_mean']:.5f} | KL_std={ev_init['std']['kl_mean']:.5f} | "
            f"KL_ndl={ev_init['needle']['kl_mean']:.5f} ({ev_init['needle']['top1_pct']}%) | "
            f"KL_onp={ev_init['onpolicy']['kl_mean']:.5f} (dNLL={ev_init['onpolicy']['dnll']:+.5f})",
            flush=True,
        )
        print(
            f"  [HELD-OUT r={r} DIST ] KL_all={ev_dist['all']['kl_mean']:.5f} | KL_std={ev_dist['std']['kl_mean']:.5f} | "
            f"KL_ndl={ev_dist['needle']['kl_mean']:.5f} ({ev_dist['needle']['top1_pct']}%) | "
            f"KL_onp={ev_dist['onpolicy']['kl_mean']:.5f} (dNLL={ev_dist['onpolicy']['dnll']:+.5f})",
            flush=True,
        )
        Path(args.results_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.results_out).write_text(json.dumps(results, indent=2) + "\n")

    print(f"\nAll Inkling GLA-g4 distillations complete in {time.time() - t_start:.1f}s! Saved {args.results_out}", flush=True)


if __name__ == "__main__":
    main()
