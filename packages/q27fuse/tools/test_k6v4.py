#!/usr/bin/env python3
"""Comprehensive numerical parity, ExactVPool safety, CUDA-graph, and latency tests for q27fuse TurboQuant K6V4."""
from __future__ import annotations

import math
import time
import torch

from q27fuse.k6v4 import k6v4_ext, layer_seeds

HD = 256
NQ = 6
HALF_B = 168
TILE = 32

C_LUT6_POS = [
    0.0301347, 0.0906474, 0.1517278, 0.2134572, 0.2758356, 0.3390241, 0.4031860, 0.4683211,
    0.5345899, 0.6021561, 0.6711796, 0.7418244, 0.8142497, 0.8886201, 0.9650936, 1.0439935,
    1.1256425, 1.2103631, 1.2984774, 1.3904624, 1.4869611, 1.5887686, 1.6968458, 1.8124511,
    1.9373240, 2.0738007, 2.2251356, 2.3962951, 2.5955165, 2.8376576, 3.1553404, 3.6474008,
]
C_BND6_POS = [
    0.0603911, 0.1211876, 0.1825925, 0.2446464, 0.3074299, 0.3711051, 0.4357535, 0.5014555,
    0.5683730, 0.6366679, 0.7065020, 0.7780371, 0.8514349, 0.9268568, 1.0045435, 1.0848180,
    1.1680028, 1.2544203, 1.3444699, 1.4387117, 1.5378648, 1.6428072, 1.7546485, 1.8748876,
    2.0055624, 2.1494681, 2.3107153, 2.4959058, 2.7165870, 2.9964990, 3.4013706, 1e30,
]
C_LUT4_POS = [0.1265603, 0.3829633, 0.6491883, 0.9327221, 1.2444925, 1.6036304, 2.0503882, 2.7046037]
C_BND4_POS = [0.2547618, 0.5160758, 0.7909552, 1.0886073, 1.4240615, 1.8270093, 2.3774959, 1e30]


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


def q_k6_ref(k: torch.Tensor, k_scale: float, H256: torch.Tensor, s_k: torch.Tensor) -> torch.Tensor:
    x = k.float() / k_scale
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True)).half().float()
    inv = torch.where(rms > 1e-12, 1.0 / rms.clamp(min=1e-12), torch.zeros_like(rms))
    rot = (x * s_k[None, :]) @ H256
    z = rot * inv
    lut = torch.tensor(C_LUT6_POS, dtype=torch.float32, device=k.device)
    bnd = torch.tensor(C_BND6_POS[:-1], dtype=torch.float32, device=k.device)
    idx = torch.bucketize(z.abs(), bnd, right=True)
    mag = lut[idx]
    dq_rot = torch.where(z < 0, -mag, mag) * rms
    dq = (dq_rot @ H256) * s_k[None, :]
    return dq * k_scale


def q_v4_ref(v: torch.Tensor, v_scale: float, H256: torch.Tensor, s_v: torch.Tensor) -> torch.Tensor:
    x = v.float() / v_scale
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True)).half().float()
    inv = torch.where(rms > 1e-12, 1.0 / rms.clamp(min=1e-12), torch.zeros_like(rms))
    rot = (x * s_v[None, :]) @ H256
    z = rot * inv
    lut = torch.tensor(C_LUT4_POS, dtype=torch.float32, device=v.device)
    bnd = torch.tensor(C_BND4_POS[:-1], dtype=torch.float32, device=v.device)
    idx = torch.bucketize(z.abs(), bnd, right=True)
    mag = lut[idx]
    dq_rot = torch.where(z < 0, -mag, mag) * rms
    dq = (dq_rot @ H256) * s_v[None, :]
    return dq * v_scale


def q_v_exact_ref(v: torch.Tensor, v_scale: float, H256: torch.Tensor, s_v: torch.Tensor) -> torch.Tensor:
    x = v.float() / v_scale
    rot = (x * s_v[None, :]) @ H256
    rot_q = rot.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return ((rot_q @ H256) * s_v[None, :]) * v_scale


def gemma_rmsnorm_rope_ref(x: torch.Tensor, w1p: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor, eps: float, return_f32: bool = False):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv * w1p[None, None, :]
    c = cs[pos, :32].float()[:, None, :]
    s = cs[pos, 32:64].float()[:, None, :]
    y1, y2 = y[..., :32], y[..., 32:64]
    y_rot = torch.cat([y1 * c - y2 * s, y2 * c + y1 * s, y[..., 64:]], dim=-1)
    return y_rot if return_f32 else y_rot.half()


def run_all_tests() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    ext = k6v4_ext()
    ext.init(0)
    H256 = make_h256(dev)
    seed_k, seed_v = layer_seeds("L3", 0)
    s_k = rademacher256_vec(seed_k, 0, dev)
    s_v = rademacher256_vec(seed_v, 0, dev)

    page = 64
    num_blocks = 32
    eps = 1e-6
    scale = 1.0 / math.sqrt(HD)
    k_scale = 0.5
    v_scale = 0.5

    q_w1p = (1.0 + 0.1 * torch.randn(HD, device=dev, dtype=torch.float32)).contiguous()
    k_w1p = (1.0 + 0.1 * torch.randn(HD, device=dev, dtype=torch.float32)).contiguous()
    angles = torch.randn(4096, 32, device=dev, dtype=torch.float32)
    cs_cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).half().contiguous()

    for use_exact in (False, True):
        sinks = 32 if use_exact else 0
        recent = 64 if use_exact else 0
        B = 2
        seq_lens_list = [195, 160]
        max_len = max(seq_lens_list)
        total_tok = sum(seq_lens_list)

        kv_cache = torch.zeros((num_blocks, 2, page, 1, HALF_B), dtype=torch.uint8, device=dev)
        k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]

        total_sub = num_blocks * (page // TILE)
        n_sink_slots = 16 if use_exact else 0
        n_rec_slots = 32 if use_exact else 0
        exact_map = torch.full((total_sub,), -1, dtype=torch.int32, device=dev) if use_exact else None
        exact_owner = torch.full((n_sink_slots + n_rec_slots,), -1, dtype=torch.int32, device=dev) if use_exact else None
        exact_sig = torch.zeros((n_sink_slots + n_rec_slots,), dtype=torch.int64, device=dev) if use_exact else None
        exact_v = torch.zeros((n_sink_slots + n_rec_slots, TILE, 1, HD), dtype=torch.uint8, device=dev) if use_exact else None
        exact_cursors = torch.zeros((2,), dtype=torch.int32, device=dev) if use_exact else None

        perm_blks = torch.randperm(num_blocks, dtype=torch.int32, device=dev)
        max_blks = (max_len + page - 1) // page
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
        # Inject strong outlier channels in K and V to stress H_256 + Lloyd-Max
        qkv[:, 3072 + 13] *= 6.0
        qkv[:, 3328 + 7] *= 8.0

        q_out = torch.empty((total_tok, NQ, HD), dtype=torch.float16, device=dev)
        k_out = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
        v_out = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)

        ext.k6v4_prep_write(
            qkv, pos, q_w1p, k_w1p, cs_cache, slots, k_cache, v_cache, q_out,
            k_out, v_out, exact_map, exact_owner, exact_sig, exact_v, exact_cursors, tsl,
            sinks, recent, n_sink_slots, n_rec_slots, eps, k_scale, v_scale, seed_k, seed_v,
        )

        # Verify prep outputs
        q_raw = qkv[:, :3072].view(total_tok, NQ, 2, HD)[:, :, 0, :]
        k_raw = qkv[:, 3072:3328].view(total_tok, 1, HD)
        v_raw = qkv[:, 3328:3584].view(total_tok, 1, HD)
        q_ref = gemma_rmsnorm_rope_ref(q_raw, q_w1p, pos, cs_cache, eps)
        k_ref_f32 = gemma_rmsnorm_rope_ref(k_raw, k_w1p, pos, cs_cache, eps, return_f32=True)
        k_ref = k_ref_f32.half()
        assert (q_out.float() - q_ref.float()).abs().max().item() < 5e-3, "q_out mismatch!"
        assert (k_out.float() - k_ref.float()).abs().max().item() < 5e-3, "k_out mismatch!"
        assert (v_out - v_raw).abs().max().item() == 0.0, "v_out mismatch!"

        # Reference quantized K6 and V (ExactVPool or V4)
        k_ref_q = q_k6_ref(k_ref_f32.squeeze(1), k_scale, H256, s_k)
        v_ref_v4 = q_v4_ref(v_raw.squeeze(1), v_scale, H256, s_v)
        v_ref_ex = q_v_exact_ref(v_raw.squeeze(1), v_scale, H256, s_v)
        if use_exact:
            rec_start = ((tsl - recent) & ~31).clamp(min=0)
            is_ex = (pos < sinks) | (pos >= rec_start)
            v_ref_eff = torch.where(is_ex[:, None], v_ref_ex, v_ref_v4)
        else:
            v_ref_eff = v_ref_v4

        # Verify Route B2 k6v4_gather_dequant
        seq_t = torch.tensor(seq_lens_list, dtype=torch.int32, device=dev)
        cu_t = torch.tensor([0, seq_lens_list[0], total_tok], dtype=torch.int32, device=dev)
        gk = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
        gv = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
        ext.k6v4_gather_dequant(
            k_cache, v_cache, block_table, seq_t, cu_t, gk, gv,
            k_scale, v_scale, seed_k, seed_v, exact_map, exact_sig, exact_v,
        )
        gk_err = (gk.squeeze(1).float() - k_ref_q).abs().max().item()
        gv_err = (gv.squeeze(1).float() - v_ref_eff).abs().max().item()
        assert gk_err < 1.5e-2, f"gather K err={gk_err}"
        assert gv_err < 1.5e-2, f"gather V err={gv_err} (ex={use_exact})"

        # Verify attn_k6v4_mq across Q in {1, 2, 3, 5, 6, 8}, S in {1, 8}, gate & LSE
        max_o_err = 0.0
        max_lse_err = 0.0
        for Q in (1, 2, 3, 5, 6, 8):
            for S in (1, 8):
                for with_gate in (False, True):
                    q_test = (0.4 * torch.randn(B * Q, NQ, HD, device=dev, dtype=torch.float16)).contiguous()
                    gate_qkv = (0.5 * torch.randn(B * Q, 3584, device=dev, dtype=torch.float16)).contiguous() if with_gate else None
                    per_row_lens = []
                    for b, sl in enumerate(seq_lens_list):
                        for qi in range(Q):
                            per_row_lens.append(sl - (Q - 1 - qi))
                    lens_t = torch.tensor(per_row_lens, dtype=torch.int32, device=dev)
                    out_t = torch.empty_like(q_test)
                    lse_t = torch.empty((B * Q, NQ), dtype=torch.float32, device=dev)
                    n_po, n_pml = ext.k6v4_workspace(B, S, Q, use_exact)
                    po = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
                    pml = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)

                    ext.attn_k6v4_mq(
                        q_test, k_cache, v_cache, block_table, lens_t, out_t, po, pml,
                        scale, k_scale, v_scale, Q, S, 1, seed_k, seed_v,
                        gate_qkv, lse_t, exact_map, exact_sig, exact_v,
                    )

                    ref_o = torch.empty_like(q_test, dtype=torch.float32)
                    ref_lse = torch.empty((B * Q, NQ), dtype=torch.float32, device=dev)
                    off_b = [0, seq_lens_list[0]]
                    for b in range(B):
                        kb = k_ref_q[off_b[b] : off_b[b] + seq_lens_list[b]]
                        vb = v_ref_eff[off_b[b] : off_b[b] + seq_lens_list[b]]
                        for qi in range(Q):
                            L = per_row_lens[b * Q + qi]
                            qrow = q_test[b * Q + qi].float()
                            logits = (qrow @ kb[:L].T) * scale
                            lse = torch.logsumexp(logits, dim=-1)
                            probs = torch.softmax(logits, dim=-1)
                            o = probs @ vb[:L]
                            if with_gate:
                                g = gate_qkv[b * Q + qi, :3072].view(NQ, 2, HD)[:, 1, :].float()
                                o = o * torch.sigmoid(g)
                            ref_o[b * Q + qi] = o
                            ref_lse[b * Q + qi] = lse

                    o_err = (out_t.float() - ref_o).abs().max().item()
                    lse_err = (lse_t - ref_lse).abs().max().item()
                    max_o_err = max(max_o_err, o_err)
                    max_lse_err = max(max_lse_err, lse_err)
                    assert o_err < 2e-2, f"O err={o_err} (Q={Q}, S={S}, ex={use_exact}, gate={with_gate})"
                    assert lse_err < 2e-2, f"LSE err={lse_err} (Q={Q}, S={S}, ex={use_exact})"

        # Stale-sig fallback test
        if use_exact:
            exact_sig.fill_(0x123456789ABCDEF0)
            gk2 = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
            gv2 = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
            ext.k6v4_gather_dequant(
                k_cache, v_cache, block_table, seq_t, cu_t, gk2, gv2,
                k_scale, v_scale, seed_k, seed_v, exact_map, exact_sig, exact_v,
            )
            fb_err = (gv2.squeeze(1).float() - v_ref_v4).abs().max().item()
            assert fb_err < 1.5e-2, f"Stale-sig fallback failed: err={fb_err}"

        print(f"  PASS Q27 K6V4 (exact={str(use_exact):5s}): gk={gk_err:.4f}, gv={gv_err:.4f}, max_O={max_o_err:.4f}, max_LSE={max_lse_err:.4f}")

    # Verify FULL CUDA Graph capture & replay bitwise identical!
    q_g = torch.randn(2 * 5, NQ, HD, device=dev, dtype=torch.float16).contiguous()
    gate_g = torch.randn(2 * 5, 3584, device=dev, dtype=torch.float16).contiguous()
    out_eager = torch.empty_like(q_g)
    out_graph = torch.empty_like(q_g)
    lens_g = torch.tensor([191, 192, 193, 194, 195, 156, 157, 158, 159, 160], dtype=torch.int32, device=dev)
    n_po, n_pml = ext.k6v4_workspace(2, 8, 5, True)
    po_g = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
    pml_g = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)

    ext.attn_k6v4_mq(q_g, k_cache, v_cache, block_table, lens_g, out_eager, po_g, pml_g, scale, k_scale, v_scale, 5, 8, 1, seed_k, seed_v, gate_g, None, exact_map, exact_sig, exact_v)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.attn_k6v4_mq(q_g, k_cache, v_cache, block_table, lens_g, out_graph, po_g, pml_g, scale, k_scale, v_scale, 5, 8, 1, seed_k, seed_v, gate_g, None, exact_map, exact_sig, exact_v)
    out_graph.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_graph), "CUDA graph replay mismatch!"
    print("  PASS Q27 K6V4 FULL CUDA Graph capture & replay bitwise identical!")

    # Verify native CPU KV offload interleaved-layer layout: [num_blocks, num_layers=4, 2, page, 1, HALF_B]
    kv_off = torch.zeros((num_blocks, 4, 2, page, 1, HALF_B), dtype=torch.uint8, device=dev)
    kc_off, vc_off = kv_off[:, 1, 0], kv_off[:, 1, 1]
    assert kc_off.stride(0) == 4 * 2 * page * HALF_B
    ext.k6v4_prep_write(
        qkv, pos, q_w1p, k_w1p, cs_cache, slots, kc_off, vc_off, q_out,
        None, None, None, None, None, None, None, None, 0, 0, 0, 0, eps, k_scale, v_scale, seed_k, seed_v,
    )
    out_off = torch.empty_like(q_g)
    ext.attn_k6v4_mq(q_g, kc_off, vc_off, block_table, lens_g, out_off, po_g, pml_g, scale, k_scale, v_scale, 5, 8, 1, seed_k, seed_v, gate_g, None, None, None, None)
    assert torch.isfinite(out_off).all(), "Native offload stride output non-finite!"
    print(f"  PASS Q27 K6V4 native CPU offload interleaved stride (s0={kc_off.stride(0)})!")

    # Quick kernel latency microbench (L=8192, B=1/8/16, Q=1/5) vs K8V4 & FP8
    print("\n--- Q27 K6V4 Kernel Microbench (L=8192) ---")
    L_mb = 8192
    page_mb = 512
    for B_mb in (1, 8, 16):
        n_blks = B_mb * (L_mb // page_mb)
        kv_mb = torch.randint(0, 128, (n_blks, 2, page_mb, 1, HALF_B), dtype=torch.uint8, device=dev)
        kc_mb, vc_mb = kv_mb[:, 0], kv_mb[:, 1]
        bt_mb = torch.arange(n_blks, dtype=torch.int32, device=dev).view(B_mb, L_mb // page_mb)
        for Q_mb in (1, 5):
            q_mb = torch.randn(B_mb * Q_mb, NQ, HD, dtype=torch.float16, device=dev)
            o_mb = torch.empty_like(q_mb)
            lens_mb = torch.full((B_mb * Q_mb,), L_mb, dtype=torch.int32, device=dev)
            S_mb = max(1, min(128, (320 if Q_mb <= 2 else 160) // B_mb))
            n_po, n_pml = ext.k6v4_workspace(B_mb, S_mb, Q_mb, False)
            po_mb = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
            pml_mb = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)
            for _ in range(10):
                ext.attn_k6v4_mq(q_mb, kc_mb, vc_mb, bt_mb, lens_mb, o_mb, po_mb, pml_mb, scale, 1.0, 1.0, Q_mb, S_mb, 1, seed_k, seed_v, None, None, None, None, None)
            torch.cuda.synchronize()
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(50):
                ext.attn_k6v4_mq(q_mb, kc_mb, vc_mb, bt_mb, lens_mb, o_mb, po_mb, pml_mb, scale, 1.0, 1.0, Q_mb, S_mb, 1, seed_k, seed_v, None, None, None, None, None)
            e_ev.record()
            torch.cuda.synchronize()
            us = s_ev.elapsed_time(e_ev) * 1000.0 / 50.0
            bw = (B_mb * L_mb * 336.0) / (us * 1e3)
            print(f"  K6V4 B={B_mb:2d} Q={Q_mb} S={S_mb:3d} L={L_mb}: {us:6.1f} us  ({bw:5.1f} GB/s eff)")


if __name__ == "__main__":
    run_all_tests()
