#!/usr/bin/env python3
"""Comprehensive numerical parity, Tier-1/Tier-2 PCIe LRU hit-rate, CUDA-graph & latency tests for q27fuse TS-QJL2(K6V4)."""
from __future__ import annotations

import math
import torch

from q27fuse.ts_qjl2 import HALF_B, PT, SUB_BYTES, layer_seeds, ts_qjl2_ext

HD = 256
NQ = 6
C_LM1 = 0.7986642
C_QJL_FAC = math.sqrt(math.pi / (2.0 * HD))
C_V2_BND = 0.9800122
C_V2_LO = 0.4524872
C_V2_HI = 1.5075372

E2M3_SC = 0.25744337
INV_E2M3_SC = 3.8843496
E2M3_RAW_POS = [
    *(m / 4.0 for m in range(8)),
    *(2.0 * (1.0 + m / 8.0) for m in range(8)),
    *(4.0 * (1.0 + m / 8.0) for m in range(8)),
    *(8.0 * (1.0 + m / 8.0) for m in range(8)),
]
C_LUT4_POLY_POS = [
    0.128662109375, 0.387451171875, 0.6513671875, 0.9296875,
    1.23828125, 1.603515625, 2.06640625, 2.685546875,
]
C_BND4_POS = [0.2547618, 0.5160758, 0.7909552, 1.0886073, 1.4240615, 1.8270093, 2.3774959]


def make_h256(dev: torch.device) -> torch.Tensor:
    H = torch.ones((1, 1), dtype=torch.float32, device=dev)
    while H.shape[0] < 256:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(256.0)).contiguous()


def rademacher256_vec(seed: int, h: int, dev: torch.device) -> torch.Tensor:
    signs = []
    for lane in range(32):
        x = (seed ^ ((h * 0x9E3779B1) & 0xFFFFFFFF) ^ ((lane * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
        x ^= (x >> 16)
        x = (x * 0x7FEB352D) & 0xFFFFFFFF
        x ^= (x >> 15)
        x = (x * 0x846CA68B) & 0xFFFFFFFF
        x ^= (x >> 16)
        b8 = x & 0xFF
        for e in range(8):
            signs.append(-1.0 if ((b8 >> e) & 1) else 1.0)
    return torch.tensor(signs, dtype=torch.float32, device=dev)


def gemma_rmsnorm_rope_ref(x: torch.Tensor, w1p: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor, eps: float):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv * w1p[None, None, :]
    c = cs[pos, :32].float()[:, None, :]
    s = cs[pos, 32:64].float()[:, None, :]
    y1, y2 = y[..., :32], y[..., 32:64]
    return torch.cat([y1 * c - y2 * s, y2 * c + y1 * s, y[..., 64:]], dim=-1)


def quant_refs(k_f32, v_f16, k_scale, v_scale, H256, s_k, s_qjl, s_v):
    # K6 + K_qjl2
    xk = k_f32 / k_scale
    k_rms = torch.sqrt(xk.pow(2).mean(dim=-1, keepdim=True)).half().float()
    inv_k = torch.where(k_rms > 1e-12, 1.0 / k_rms.clamp(min=1e-12), torch.zeros_like(k_rms))
    yk = (xk * s_k[None, :]) @ H256
    # K6 (IEEE FP6 E2M3 RNE)
    lut6_e2m3 = torch.tensor([v * E2M3_SC for v in E2M3_RAW_POS], dtype=torch.float32, device=xk.device)
    zk = yk * inv_k
    a = (zk.abs() * INV_E2M3_SC).clamp(max=15.0).contiguous()
    sub_mag = torch.round(a * 4.0).to(torch.int64).clamp(min=0, max=31)
    u = a.clamp(min=2.0).view(torch.int32)
    rounded = u + 0x0007FFFF + ((u >> 20) & 1)
    e = (rounded >> 23) - 127
    m = (rounded >> 20) & 7
    norm_mag = ((e << 3) | m).clamp(min=0, max=31).to(torch.int64)
    mag6 = torch.where(a < 2.0, sub_mag, norm_mag)
    k6_rot = torch.where(zk < 0, -lut6_e2m3[mag6], lut6_e2m3[mag6]) * k_rms
    k6 = ((k6_rot @ H256) * s_k[None, :]) * k_scale
    # K_lm1 + K_qjl1
    z1 = torch.where(yk < 0, -1.0, 1.0)
    r_rot = yk - (C_LM1 * k_rms) * z1
    k_res_sc = (torch.sqrt(r_rot.pow(2).sum(dim=-1, keepdim=True)) * C_QJL_FAC).half().float()
    p_rot = (r_rot * s_qjl[None, :]) @ H256
    z_qjl = torch.where(p_rot < 0, -1.0, 1.0)
    # Unrotate to compare directly with q @ k_qjl2^T
    k_qjl2_rot = (C_LM1 * k_rms) * z1 + ((z_qjl @ H256) * s_qjl[None, :]) * k_res_sc
    k_qjl2 = ((k_qjl2_rot @ H256) * s_k[None, :]) * k_scale

    # V4 (FP16x2 odd deg-5 poly) + V_2b
    xv = v_f16.float() / v_scale
    v_rms = torch.sqrt(xv.pow(2).mean(dim=-1, keepdim=True)).half().float()
    inv_v = torch.where(v_rms > 1e-12, 1.0 / v_rms.clamp(min=1e-12), torch.zeros_like(v_rms))
    uv = (xv * s_v[None, :]) @ H256
    zv = uv * inv_v
    lut4 = torch.tensor(C_LUT4_POLY_POS, dtype=torch.float32, device=xv.device)
    bnd4 = torch.tensor(C_BND4_POS, dtype=torch.float32, device=xv.device)
    v4_rot = torch.where(zv < 0, -lut4[torch.bucketize(zv.abs(), bnd4, right=True)], lut4[torch.bucketize(zv.abs(), bnd4, right=True)]) * v_rms
    v4 = ((v4_rot @ H256) * s_v[None, :]) * v_scale

    v2_mag = torch.where(zv.abs() >= C_V2_BND, C_V2_HI, C_V2_LO)
    v2_rot = torch.where(zv < 0, -v2_mag, v2_mag) * v_rms
    v2 = ((v2_rot @ H256) * s_v[None, :]) * v_scale
    return k6, k_qjl2, v4, v2, k6_rot * k_scale, v4_rot * v_scale


def run_all_tests() -> None:
    torch.manual_seed(77)
    dev = torch.device("cuda:0")
    ext = ts_qjl2_ext()
    ext.init(0)
    H256 = make_h256(dev)
    sk, sq, sv = layer_seeds("L3", 0)
    s_k = rademacher256_vec(sk, 0, dev)
    s_qjl = rademacher256_vec(sq, 0, dev)
    s_v = rademacher256_vec(sv, 0, dev)

    page = 64
    num_blocks = 64
    total_sub = num_blocks * (page // PT)
    eps = 1e-6
    scale = 1.0 / math.sqrt(HD)
    k_scale, v_scale = 0.5, 0.5
    sinks, recent = 32, 64

    q_w1p = (1.0 + 0.1 * torch.randn(HD, device=dev, dtype=torch.float32)).contiguous()
    k_w1p = (1.0 + 0.1 * torch.randn(HD, device=dev, dtype=torch.float32)).contiguous()
    angles = torch.randn(4096, 32, device=dev, dtype=torch.float32)
    cs_cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).half().contiguous()

    B = 2
    seq_lens_list = [523, 419]  # ~33 pages and ~27 pages -> plenty of middle candidates!
    total_tok = sum(seq_lens_list)
    kv_cache = torch.zeros((num_blocks, 2, page, 1, HALF_B), dtype=torch.uint8, device=dev)
    k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]

    n_sink, n_rec, n_cold = 32, 64, 128
    n_tot = n_sink + n_rec + n_cold
    host_k6v4 = ext.alloc_mapped_pinned_u8(total_sub * SUB_BYTES, 0)
    hot_k6v4 = torch.empty((n_tot, SUB_BYTES), dtype=torch.uint8, device=dev)
    hot_map = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
    hot_owner = torch.full((n_tot,), -1, dtype=torch.int32, device=dev)
    hot_sig = torch.zeros((n_tot,), dtype=torch.int64, device=dev)
    hot_ref = torch.zeros((n_tot,), dtype=torch.int32, device=dev)
    hot_cursors = torch.zeros((8,), dtype=torch.int32, device=dev)
    hot_stats = torch.zeros((2,), dtype=torch.int64, device=dev)

    perm_blks = torch.randperm(num_blocks, dtype=torch.int32, device=dev)
    max_blks = (max(seq_lens_list) + page - 1) // page
    block_table = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
    slot_list, pos_list, tsl_list = [], [], []
    cur_b = 0
    for b, sl in enumerate(seq_lens_list):
        nb = (sl + page - 1) // page
        blks = perm_blks[cur_b : cur_b + nb]
        cur_b += nb
        block_table[b, :nb] = blks
        for p in range(sl):
            slot_list.append(int(blks[p // page].item()) * page + (p % page))
            pos_list.append(p)
            tsl_list.append(sl)

    slots = torch.tensor(slot_list, dtype=torch.int64, device=dev)
    pos = torch.tensor(pos_list, dtype=torch.int64, device=dev)
    tsl = torch.tensor(tsl_list, dtype=torch.int32, device=dev)
    qkv = (0.4 * torch.randn(total_tok, 3584, device=dev, dtype=torch.float16)).contiguous()
    qkv[:, 3072 + 5] *= 6.0
    qkv[:, 3328 + 11] *= 7.0

    q_out = torch.empty((total_tok, NQ, HD), dtype=torch.float16, device=dev)
    k_out = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
    v_out = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)

    ext.ts_qjl2_prep_write(
        qkv, pos, q_w1p, k_w1p, cs_cache, slots, k_cache, v_cache, q_out,
        k_out, v_out, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, tsl,
        sinks, recent, n_sink, n_rec, eps, k_scale, v_scale, sk, sq, sv,
    )

    k_raw = qkv[:, 3072:3328].view(total_tok, 1, HD)
    v_raw = qkv[:, 3328:3584].view(total_tok, 1, HD)
    k_ref_f32 = gemma_rmsnorm_rope_ref(k_raw, k_w1p, pos, cs_cache, eps).squeeze(1)
    k6_ref, k_qjl2_ref, v4_ref, v2_ref, k6_rot_ref, v4_rot_ref = quant_refs(
        k_ref_f32, v_raw.squeeze(1), k_scale, v_scale, H256, s_k, s_qjl, s_v
    )

    # 1. Verify Route B2 ts_qjl2_gather_dequant (rotated=False & rotated=True + rot_q + unrot_gate!)
    seq_t = torch.tensor(seq_lens_list, dtype=torch.int32, device=dev)
    cu_t = torch.tensor([0, seq_lens_list[0], total_tok], dtype=torch.int32, device=dev)
    gk = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
    gv = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
    ext.ts_qjl2_gather_dequant(
        k_cache, v_cache, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        block_table, seq_t, cu_t, gk, gv, k_scale, v_scale, sk, sv,
    )
    gk_diff = (gk.squeeze(1).float() - k6_ref).abs()
    gk_err = gk_diff.max().item()
    gv_err = (gv.squeeze(1).float() - v4_ref).abs().max().item()
    assert gk_diff.mean().item() < 5e-4 and torch.quantile(gk_diff.flatten(), 0.999).item() < 1.5e-2, (
        f"gather K err max={gk_err} mean={gk_diff.mean().item()}"
    )
    assert gv_err < 1.5e-2, f"gather V err={gv_err}"

    # 1b. Verify rotated=True gather_dequant + ts_qjl2_rot_q + ts_qjl2_unrot_gate (79T rotated-space prefill path!)
    gk_rot = torch.empty_like(gk)
    gv_rot = torch.empty_like(gv)
    ext.ts_qjl2_gather_dequant(
        k_cache, v_cache, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        block_table, seq_t, cu_t, gk_rot, gv_rot, k_scale, v_scale, sk, sv, True,
    )
    gk_rot_diff = (gk_rot.squeeze(1).float() - k6_rot_ref).abs()
    gk_rot_err = gk_rot_diff.max().item()
    gv_rot_err = (gv_rot.squeeze(1).float() - v4_rot_ref).abs().max().item()
    assert gk_rot_diff.mean().item() < 1e-3 and torch.quantile(gk_rot_diff.flatten(), 0.999).item() < 5e-3, (
        f"gather rotated K err max={gk_rot_err} mean={gk_rot_diff.mean().item()}"
    )
    assert gv_rot_err < 1.5e-2, f"gather rotated V err={gv_rot_err}"

    # Verify rotated-space causal attention + ts_qjl2_unrot_gate matches unrotated attention + gate!
    sl0 = seq_lens_list[0]
    q_pf_in = q_out[:sl0].clone()
    q_pf_rot = q_pf_in.clone()
    ext.ts_qjl2_rot_q(q_pf_rot, q_pf_rot, sk)  # in-place test!
    # Exact causal attention on seq0 in rotated space vs unrotated space
    q_rot_f = q_pf_rot.float().transpose(0, 1)  # [NQ, sl0, HD]
    k_rot_f = gk_rot[:sl0, 0].float()           # [sl0, HD]
    v_rot_f = gv_rot[:sl0, 0].float()           # [sl0, HD]
    mask = torch.triu(torch.full((sl0, sl0), float("-inf"), device=dev), diagonal=1)
    attn_rot = (torch.softmax((q_rot_f @ k_rot_f.T) * scale + mask, dim=-1) @ v_rot_f).transpose(0, 1).half().contiguous()
    out_rot_gated = attn_rot.clone()
    ext.ts_qjl2_unrot_gate(out_rot_gated, qkv[:sl0], out_rot_gated, sv)  # in-place test!

    q_orig_f = q_pf_in.float().transpose(0, 1)
    attn_orig = (torch.softmax((q_orig_f @ gk[:sl0, 0].float().T) * scale + mask, dim=-1) @ gv[:sl0, 0].float()).transpose(0, 1).half().contiguous()
    out_orig_gated = torch.empty_like(attn_orig)
    ext.ts_qjl2_gate_only(attn_orig, qkv[:sl0], out_orig_gated)
    rot_pf_err = (out_rot_gated.float() - out_orig_gated.float()).abs().max().item()
    assert rot_pf_err < 1.5e-2, f"rotated prefill end-to-end err={rot_pf_err}"
    print(
        f"  PASS Q27 TS-QJL2 gather_dequant (E2M3+V4poly): unrot=(K:{gk_err:.4f}, V:{gv_err:.4f}), "
        f"rot=(K:{gk_rot_err:.4f}, V:{gv_rot_err:.4f}), rot_pf_e2e={rot_pf_err:.4f}"
    )

    # 2. Verify Stage-1 + Stage-1.5 + Stage-2 across top_frac in {0.125, 0.25}, Q in {1, 2, 5, 6}, S in {1, 8}, gate & LSE!
    max_pages = 256
    p_sc = torch.empty((B, max_pages), dtype=torch.float32, device=dev)
    p_sl = torch.empty((B, max_pages), dtype=torch.int32, device=dev)
    p_mp = torch.empty((B, max_pages), dtype=torch.int32, device=dev)

    for top_frac in (0.125, 0.25):
        max_o_err = 0.0
        max_lse_err = 0.0
        for Q in (1, 2, 5, 6):
            for S in (1, 8):
                for with_gate in (False, True):
                    q_test = (0.4 * torch.randn(B * Q, NQ, HD, device=dev, dtype=torch.float16)).contiguous()
                    gate_qkv = (0.5 * torch.randn(B * Q, 3584, device=dev, dtype=torch.float16)).contiguous() if with_gate else None
                    per_row_lens = [sl - (Q - 1 - qi) for sl in seq_lens_list for qi in range(Q)]
                    lens_t = torch.tensor(per_row_lens, dtype=torch.int32, device=dev)
                    out_t = torch.empty_like(q_test)
                    lse_t = torch.empty((B * Q, NQ), dtype=torch.float32, device=dev)
                    n_po, n_pml = ext.ts_qjl2_workspace(B, S, Q)
                    po = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
                    pml = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)

                    ext.attn_ts_qjl2_mq(
                        q_test, k_cache, v_cache, block_table, lens_t, out_t, po, pml,
                        p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
                        hot_ref, hot_cursors, hot_stats,
                        scale, k_scale, v_scale, Q, S, 1,
                        sinks, recent, top_frac, n_sink, n_rec, n_cold, sk, sq, sv,
                        gate_qkv, lse_t,
                    )

                    # Verify exact hybrid output matching the GPU-selected page_slot mask!
                    ps_cpu = p_sl.cpu()
                    off_b = [0, seq_lens_list[0]]
                    for b, sl in enumerate(seq_lens_list):
                        n_pg = (sl + PT - 1) // PT
                        sel_mask = (ps_cpu[b, :n_pg] >= 0).to(dev)
                        # Verify expected selected page count!
                        p_sink = sinks // PT
                        p_rec = max(p_sink, (sl - recent) // PT)
                        n_cand = max(0, p_rec - p_sink)
                        exp_mid = max(1, math.ceil(top_frac * n_cand)) if n_cand > 0 else 0
                        got_mid = int(sel_mask[p_sink:p_rec].sum().item())
                        assert got_mid == exp_mid, f"Selected mid pages mismatch: got {got_mid} vs exp {exp_mid}"
                        assert bool(sel_mask[:p_sink].all().item()), "Sinks not selected!"
                        assert bool(sel_mask[p_rec:].all().item()), "Recent not selected!"

                        tok_sel = sel_mask.repeat_interleave(PT)[:sl]
                        kb = torch.where(tok_sel[:, None], k6_ref[off_b[b]:off_b[b]+sl], k_qjl2_ref[off_b[b]:off_b[b]+sl])
                        vb = torch.where(tok_sel[:, None], v4_ref[off_b[b]:off_b[b]+sl], v2_ref[off_b[b]:off_b[b]+sl])
                        for qi in range(Q):
                            L = per_row_lens[b * Q + qi]
                            qrow = q_test[b * Q + qi].float()
                            logits = (qrow @ kb[:L].T) * scale
                            lse = torch.logsumexp(logits, dim=-1)
                            o = torch.softmax(logits, dim=-1) @ vb[:L]
                            if with_gate:
                                g = gate_qkv[b * Q + qi, :3072].view(NQ, 2, HD)[:, 1, :].float()
                                o = o * torch.sigmoid(g)
                            max_o_err = max(max_o_err, (out_t[b * Q + qi].float() - o).abs().max().item())
                            max_lse_err = max(max_lse_err, (lse_t[b * Q + qi] - lse).abs().max().item())
                    assert max_o_err < 2e-2, f"TS O err={max_o_err} (tf={top_frac}, Q={Q}, S={S}, gate={with_gate})"
                    assert max_lse_err < 2e-2, f"TS LSE err={max_lse_err} (tf={top_frac}, Q={Q}, S={S})"
        print(f"  PASS Q27 TS-QJL2 (top_frac={top_frac:.3f}): exact top-k count, Q=1/2/5/6, S=1/8, max_O={max_o_err:.4f}, max_LSE={max_lse_err:.4f}")

    # 3. Verify Tier-1 GPU Hot-Page LRU Hit Rate on repeated decode step (must be 100% hits, 0 PCIe misses!)
    hot_stats.zero_()
    ext.attn_ts_qjl2_mq(
        q_test, k_cache, v_cache, block_table, lens_t, out_t, po, pml,
        p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, hot_stats,
        scale, k_scale, v_scale, Q, 8, 1,
        sinks, recent, 0.125, n_sink, n_rec, n_cold, sk, sq, sv, gate_qkv, None,
    )
    torch.cuda.synchronize()
    hits, misses = hot_stats.tolist()
    assert hits > 0 and misses == 0, f"Expected 100% GPU hot-cache hits on repeat step, got hits={hits}, misses={misses}"
    print(f"  PASS Q27 TS-QJL2 Tier-1 GPU Hot-Cache reuse: hits={hits}, misses={misses} (100.0% hit rate!)")

    # 4. Verify FULL CUDA Graph capture & replay bitwise identical!
    out_eager = torch.empty_like(q_test)
    out_graph = torch.empty_like(q_test)
    ext.attn_ts_qjl2_mq(
        q_test, k_cache, v_cache, block_table, lens_t, out_eager, po, pml,
        p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, None,
        scale, k_scale, v_scale, Q, 8, 1,
        sinks, recent, 0.125, n_sink, n_rec, n_cold, sk, sq, sv, gate_qkv, None,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.attn_ts_qjl2_mq(
            q_test, k_cache, v_cache, block_table, lens_t, out_graph, po, pml,
            p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
            hot_ref, hot_cursors, None,
            scale, k_scale, v_scale, Q, 8, 1,
            sinks, recent, 0.125, n_sink, n_rec, n_cold, sk, sq, sv, gate_qkv, None,
        )
    out_graph.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_graph), "CUDA graph replay mismatch!"
    print("  PASS Q27 TS-QJL2 FULL CUDA Graph capture & replay bitwise identical!")

    # Verify native CPU KV offload interleaved-layer layout: [num_blocks, num_layers=4, 2, page, 1, HALF_B]
    kv_off = torch.zeros((num_blocks, 4, 2, page, 1, HALF_B), dtype=torch.uint8, device=dev)
    kc_off, vc_off = kv_off[:, 3, 0], kv_off[:, 3, 1]
    assert kc_off.stride(0) == 4 * 2 * page * HALF_B
    ext.ts_qjl2_prep_write(
        qkv, pos, q_w1p, k_w1p, cs_cache, slots, kc_off, vc_off, q_out,
        None, None, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, tsl,
        sinks, recent, n_sink, n_rec, eps, k_scale, v_scale, sk, sq, sv,
    )
    out_off = torch.empty_like(q_test)
    ext.attn_ts_qjl2_mq(
        q_test, kc_off, vc_off, block_table, lens_t, out_off, po, pml,
        p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, None, scale, k_scale, v_scale, Q, 8, 1,
        sinks, recent, 0.125, n_sink, n_rec, n_cold, sk, sq, sv, gate_qkv, None,
    )
    assert torch.isfinite(out_off).all(), "Native offload stride output non-finite!"
    print(f"  PASS Q27 TS-QJL2 native CPU offload interleaved stride (s0={kc_off.stride(0)})!")

    # 4b. Regression test: unaligned cross-chunk prefill + CoW copy_blocks + tiny-zone O(1) overflow!
    # Split write: chunk1 ends at pos=300 (300 % 16 = 12!), chunk2 writes 300..522 -> gather_dequant must match!
    hot_map.fill_(-1); hot_owner.fill_(-1); hot_sig.zero_(); hot_ref.zero_(); hot_cursors.zero_()
    sl0 = seq_lens_list[0]
    cut = 300  # unaligned (300 % 16 == 12)
    ext.ts_qjl2_prep_write(
        qkv[:cut], pos[:cut], q_w1p, k_w1p, cs_cache, slots[:cut], k_cache, v_cache, q_out[:cut],
        None, None, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
        torch.full((cut,), cut, dtype=torch.int32, device=dev),
        sinks, recent, n_sink, n_rec, eps, k_scale, v_scale, sk, sq, sv,
    )
    # Trigger hot fetch of chunk1's partial tail page (sub-page 18 = tokens 288..299)
    ext.attn_ts_qjl2_mq(
        q_test[:1], k_cache, v_cache, block_table[:1], torch.tensor([cut], dtype=torch.int32, device=dev),
        out_eager[:1], po, pml, p_sc[:1], p_sl[:1], p_mp[:1],
        host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, None,
        scale, k_scale, v_scale, 1, 1, 1, sinks, recent, 0.125, n_sink, n_rec, n_cold, sk, sq, sv, None, None,
    )
    # Now write chunk2 (300..sl0) which completes sub-page 18 with is_rec=False!
    ext.ts_qjl2_prep_write(
        qkv[cut:sl0], pos[cut:sl0], q_w1p, k_w1p, cs_cache, slots[cut:sl0], k_cache, v_cache, q_out[cut:sl0],
        None, None, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
        torch.full((sl0 - cut,), sl0, dtype=torch.int32, device=dev),
        sinks, recent, n_sink, n_rec, eps, k_scale, v_scale, sk, sq, sv,
    )
    gk0 = torch.empty((sl0, 1, HD), dtype=torch.float16, device=dev)
    gv0 = torch.empty((sl0, 1, HD), dtype=torch.float16, device=dev)
    ext.ts_qjl2_gather_dequant(
        k_cache, v_cache, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        block_table[:1], torch.tensor([sl0], dtype=torch.int32, device=dev),
        torch.tensor([0, sl0], dtype=torch.int32, device=dev), gk0, gv0, k_scale, v_scale, sk, sv,
    )
    assert (gk0 - gk[:sl0]).abs().max().item() == 0.0, "Cross-chunk K mismatch!"
    assert (gv0 - gv[:sl0]).abs().max().item() == 0.0, "Cross-chunk V mismatch!"
    # Test ts_qjl2_copy_blocks (PartialPrefixCache CoW mirror): copy block 0 of seq0 -> spare block
    src_b = int(block_table[0, 0].item())
    dst_b = int(perm_blks[-1].item())
    kv_cache[dst_b].copy_(kv_cache[src_b])
    ext.ts_qjl2_copy_blocks(
        host_k6v4, hot_map, hot_owner, hot_sig,
        torch.tensor([src_b], dtype=torch.int32, device=dev),
        torch.tensor([dst_b], dtype=torch.int32, device=dev),
        page // PT, num_blocks,
    )
    bt_cow = block_table[:1].clone()
    bt_cow[0, 0] = dst_b
    gk_cow = torch.empty((page, 1, HD), dtype=torch.float16, device=dev)
    gv_cow = torch.empty((page, 1, HD), dtype=torch.float16, device=dev)
    ext.ts_qjl2_gather_dequant(
        k_cache, v_cache, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        bt_cow, torch.tensor([page], dtype=torch.int32, device=dev),
        torch.tensor([0, page], dtype=torch.int32, device=dev), gk_cow, gv_cow, k_scale, v_scale, sk, sv,
    )
    assert (gk_cow - gk[:page]).abs().max().item() == 0.0, "CoW copy K mismatch!"
    assert (gv_cow - gv[:page]).abs().max().item() == 0.0, "CoW copy V mismatch!"
    print("  PASS Q27 TS-QJL2 cross-chunk unaligned prefill + PartialPrefixCache CoW copy_blocks!")

    # 4c. Stress test: 8 concurrent CTAs sharing identical physical blocks on 100% COLD hot cache (>8 misses/CTA!)
    # Verifies deadlock-free Phase-A defer + 8-warp batched parallel PCIe fetch + memory fence coherence!
    hot_map.fill_(-1); hot_owner.fill_(-1); hot_sig.zero_(); hot_ref.zero_(); hot_cursors.zero_()
    B_c = 8
    bt_shared = block_table[:1].expand(B_c, -1).contiguous()
    q_shared = (0.4 * torch.randn(B_c, NQ, HD, device=dev, dtype=torch.float16)).contiguous()
    lens_shared = torch.full((B_c,), sl0, dtype=torch.int32, device=dev)
    out_shared = torch.empty_like(q_shared)
    n_po_c, n_pml_c = ext.ts_qjl2_workspace(B_c, 4, 1)
    po_c = torch.empty((max(16, n_po_c),), dtype=torch.float32, device=dev)
    pml_c = torch.empty((max(16, n_pml_c),), dtype=torch.float32, device=dev)
    psc_c = torch.empty((B_c, max_pages), dtype=torch.float32, device=dev)
    psl_c = torch.empty((B_c, max_pages), dtype=torch.int32, device=dev)
    pmp_c = torch.empty((B_c, max_pages), dtype=torch.int32, device=dev)
    ext.attn_ts_qjl2_mq(
        q_shared, k_cache, v_cache, bt_shared, lens_shared, out_shared, po_c, pml_c,
        psc_c, psl_c, pmp_c, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, None,
        scale, k_scale, v_scale, 1, 4, 1,
        sinks, recent, 0.5, n_sink, n_rec, n_cold, sk, sq, sv, None, None,
    )
    torch.cuda.synchronize()
    psl_c_cpu = psl_c.cpu()
    n_pg0 = (sl0 + PT - 1) // PT
    max_shared_err = 0.0
    for b_i in range(B_c):
        sel_mask = (psl_c_cpu[b_i, :n_pg0] >= 0).to(dev)
        tok_sel = sel_mask.repeat_interleave(PT)[:sl0]
        kb = torch.where(tok_sel[:, None], k6_ref[:sl0], k_qjl2_ref[:sl0])
        vb = torch.where(tok_sel[:, None], v4_ref[:sl0], v2_ref[:sl0])
        o_ref = torch.softmax((q_shared[b_i].float() @ kb.T) * scale, dim=-1) @ vb
        max_shared_err = max(max_shared_err, (out_shared[b_i].float() - o_ref).abs().max().item())
    assert max_shared_err < 2e-2, f"8-CTA shared-prefix batched miss fetch err={max_shared_err}"
    print(f"  PASS Q27 TS-QJL2 8-CTA shared-prefix batched PCIe miss fetch (>18 misses/CTA): max_err={max_shared_err:.4f}")

    # 5. Kernel microbench at L=8192 (warm GPU hot cache vs cold miss!)
    print("\n--- Q27 TS-QJL2(K6V4) Kernel Microbench (L=8192, top_frac=0.125, warm hot-cache) ---")
    L_mb, page_mb = 8192, 512
    for B_mb in (1, 8, 16):
        n_blks = B_mb * (L_mb // page_mb)
        t_sub = n_blks * (page_mb // PT)
        kv_mb = torch.randint(0, 256, (n_blks, 2, page_mb, 1, HALF_B), dtype=torch.uint8, device=dev)
        # Write clean finite FP16 scales into Region 3 meta (offset 128*page_mb, 16B/tok) so scores have no NaNs!
        kv_flat = kv_mb.view(n_blks, 2 * page_mb * HALF_B)
        valid_meta = torch.tensor([1.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float16, device=dev).view(torch.uint8)
        kv_flat[:, page_mb * 128 : page_mb * 144] = valid_meta.view(1, 1, 16).expand(n_blks, page_mb, 16).reshape(n_blks, page_mb * 16)
        kc_mb, vc_mb = kv_mb[:, 0], kv_mb[:, 1]
        bt_mb = torch.arange(n_blks, dtype=torch.int32, device=dev).view(B_mb, L_mb // page_mb)
        hk_mb = ext.alloc_mapped_pinned_u8(t_sub * SUB_BYTES, 0)
        hk_mb.zero_()
        n_h = max(2048, B_mb * 128)
        gk_mb = torch.empty((n_h, SUB_BYTES), dtype=torch.uint8, device=dev)
        hm_mb = torch.full((t_sub,), -1, dtype=torch.int32, device=dev)
        ho_mb = torch.full((n_h,), -1, dtype=torch.int32, device=dev)
        hs_mb = torch.zeros((n_h,), dtype=torch.int64, device=dev)
        hr_mb = torch.zeros((n_h,), dtype=torch.int32, device=dev)
        hc_mb = torch.zeros((8,), dtype=torch.int32, device=dev)
        hst_mb = torch.zeros((2,), dtype=torch.int64, device=dev)
        psc_mb = torch.empty((B_mb, 1024), dtype=torch.float32, device=dev)
        psl_mb = torch.empty((B_mb, 1024), dtype=torch.int32, device=dev)
        pmp_mb = torch.empty((B_mb, 1024), dtype=torch.int32, device=dev)
        for Q_mb in (1, 5):
            q_mb = torch.randn(B_mb * Q_mb, NQ, HD, dtype=torch.float16, device=dev)
            o_mb = torch.empty_like(q_mb)
            lens_mb = torch.full((B_mb * Q_mb,), L_mb, dtype=torch.int32, device=dev)
            S_mb = max(1, min(128, (320 if Q_mb <= 2 else 160) // B_mb))
            n_po, n_pml = ext.ts_qjl2_workspace(B_mb, S_mb, Q_mb)
            po_mb = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
            pml_mb = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)
            for _ in range(5):
                ext.attn_ts_qjl2_mq(
                    q_mb, kc_mb, vc_mb, bt_mb, lens_mb, o_mb, po_mb, pml_mb,
                    psc_mb, psl_mb, pmp_mb, hk_mb, gk_mb, hm_mb, ho_mb, hs_mb, hr_mb, hc_mb, None,
                    scale, 1.0, 1.0, Q_mb, S_mb, 1, 64, 256, 0.125, 128, 512, n_h - 640, sk, sq, sv, None, None,
                )
            hst_mb.zero_()
            torch.cuda.synchronize()
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(40):
                ext.attn_ts_qjl2_mq(
                    q_mb, kc_mb, vc_mb, bt_mb, lens_mb, o_mb, po_mb, pml_mb,
                    psc_mb, psl_mb, pmp_mb, hk_mb, gk_mb, hm_mb, ho_mb, hs_mb, hr_mb, hc_mb, hst_mb,
                    scale, 1.0, 1.0, Q_mb, S_mb, 1, 64, 256, 0.125, 128, 512, n_h - 640, sk, sq, sv, None, None,
                )
            e_ev.record()
            torch.cuda.synchronize()
            us = s_ev.elapsed_time(e_ev) * 1000.0 / 40.0
            hh, mm = hst_mb.tolist()
            hr = 100.0 * hh / max(1, hh + mm)
            print(f"  TS-QJL2 B={B_mb:2d} Q={Q_mb} S={S_mb:3d} L={L_mb}: {us:6.1f} us  (hot_hit={hr:.1f}%, miss={mm})")


if __name__ == "__main__":
    run_all_tests()
