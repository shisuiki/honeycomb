#!/usr/bin/env python3
"""Comprehensive numerical parity, ExactVPool safety, CUDA-graph, and latency tests for Inkling TurboQuant K6V4."""
from __future__ import annotations

import math
import torch

from inkling_v100.ops.attn_rel_k6v4_cuda import (
    ETILE,
    HALF_B,
    layer_seeds,
    load_attn_rel_k6v4_ext,
)

HD = 128
HQ = 6
HKV = 2
G = 3
D_REL = 16
E_REL = 1024

C_LUT6_POS = [
    0.0299725, 0.0901607, 0.1509166, 0.2123216, 0.2743755, 0.3372397, 0.4010772, 0.4658879,
    0.5318324, 0.5990744, 0.6676137, 0.7376099, 0.8093866, 0.8831084, 0.9589336, 1.0371852,
    1.1181861, 1.2022588, 1.2897254, 1.3810627, 1.4769140, 1.5779209, 1.6850275, 1.7995117,
    1.9229428, 2.0575116, 2.2064455, 2.3746119, 2.5699029, 2.8068285, 3.1164274, 3.5927253,
]
C_BND6_POS = [
    0.0600666, 0.1205387, 0.1816191, 0.2433485, 0.3058076, 0.3691584, 0.4334825, 0.4988602,
    0.5654534, 0.6333441, 0.7026117, 0.7734982, 0.8462475, 0.9210210, 0.9980594, 1.0776857,
    1.1602225, 1.2459922, 1.3353941, 1.4289885, 1.5274174, 1.6314741, 1.7422695, 1.8612272,
    1.9902272, 2.1319785, 2.2905288, 2.4722574, 2.6883657, 2.9616280, 3.3545763,
]
C_LUT4_POS = [0.1265683, 0.3829876, 0.6489254, 0.9312544, 1.2408714, 1.5970197, 2.0388503, 2.6826563]
C_BND4_POS = [0.2547779, 0.5159565, 0.7900899, 1.0860629, 1.4189456, 1.8179350, 2.3607533]


def make_h128(dev: torch.device) -> torch.Tensor:
    H = torch.ones((1, 1), dtype=torch.float32, device=dev)
    while H.shape[0] < 128:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(128.0)).contiguous()


def rademacher128_mat(seed: int, dev: torch.device) -> torch.Tensor:
    rows = []
    for h in range(HKV):
        signs = []
        for lane in range(32):
            x = (seed ^ ((h * 0x9E3779B1) & 0xFFFFFFFF) ^ ((lane * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
            x ^= (x >> 16)
            x = (x * 0x7FEB352D) & 0xFFFFFFFF
            x ^= (x >> 15)
            x = (x * 0x846CA68B) & 0xFFFFFFFF
            x ^= (x >> 16)
            b4 = x & 0xF
            for e in range(4):
                signs.append(-1.0 if ((b4 >> e) & 1) else 1.0)
        rows.append(signs)
    return torch.tensor(rows, dtype=torch.float32, device=dev)  # [2, 128]


def q_k6_ref(k: torch.Tensor, H128: torch.Tensor, s_k: torch.Tensor) -> torch.Tensor:
    x = k.float()  # [T, 2, 128]
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True)).half().float()
    inv = torch.where(rms > 1e-12, 1.0 / rms.clamp(min=1e-12), torch.zeros_like(rms))
    rot = (x * s_k[None, :, :]) @ H128
    z = rot * inv
    lut = torch.tensor(C_LUT6_POS, dtype=torch.float32, device=k.device)
    bnd = torch.tensor(C_BND6_POS, dtype=torch.float32, device=k.device)
    idx = torch.bucketize(z.abs(), bnd, right=True)
    mag = lut[idx]
    dq_rot = torch.where(z < 0, -mag, mag) * rms
    return (dq_rot @ H128) * s_k[None, :, :]


def q_v4_ref(v: torch.Tensor, H128: torch.Tensor, s_v: torch.Tensor) -> torch.Tensor:
    x = v.float()
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True)).half().float()
    inv = torch.where(rms > 1e-12, 1.0 / rms.clamp(min=1e-12), torch.zeros_like(rms))
    rot = (x * s_v[None, :, :]) @ H128
    z = rot * inv
    lut = torch.tensor(C_LUT4_POS, dtype=torch.float32, device=v.device)
    bnd = torch.tensor(C_BND4_POS, dtype=torch.float32, device=v.device)
    idx = torch.bucketize(z.abs(), bnd, right=True)
    mag = lut[idx]
    dq_rot = torch.where(z < 0, -mag, mag) * rms
    return (dq_rot @ H128) * s_v[None, :, :]


def q_v_exact_ref(v: torch.Tensor, H128: torch.Tensor, s_v: torch.Tensor) -> torch.Tensor:
    x = v.float()
    rot = (x * s_v[None, :, :]) @ H128
    rot_q = rot.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (rot_q @ H128) * s_v[None, :, :]


def build_sheared_rel(r: torch.Tensor, rel_proj: torch.Tensor, cu_q: list[int], seq_lens: list[int]) -> torch.Tensor:
    T_q = r.shape[0]
    raw = (r.float() @ rel_proj.float()).half()
    out = torch.zeros((T_q + 128, HQ, E_REL + 256), dtype=torch.float16, device=r.device)
    for b, sl in enumerate(seq_lens):
        qs, qe = cu_q[b], cu_q[b + 1]
        qlen = qe - qs
        past = sl - qlen
        for t in range(qlen):
            pos = past + t
            tile_end = min(((t // 128) + 1) * 128, qlen)
            rel_base = ((past + tile_end + 127) // 128) * 128 - (E_REL + 256)
            for d in range(min(E_REL, pos + 1)):
                k = pos - d
                idx = k - rel_base
                if 0 <= idx < E_REL + 256:
                    out[qs + t, :, idx] = raw[qs + t, :, d]
    return out


def run_all_tests() -> None:
    torch.manual_seed(123)
    dev = torch.device("cuda:0")
    ext = load_attn_rel_k6v4_ext(verbose=True)
    H128 = make_h128(dev)
    seed_k, seed_v = layer_seeds("model.layers.5.self_attn", 0, 0)
    s_k = rademacher128_mat(seed_k, dev)
    s_v = rademacher128_mat(seed_v, dev)
    scale = 1.0 / math.sqrt(HD)

    for page in (16, 32, 96):
        for use_exact in (False, True):
            sinks = 32 if use_exact else 0
            recent = 48 if use_exact else 0
            B = 2
            seq_lens_list = [147, 113]
            total_tok = sum(seq_lens_list)
            num_blocks = 32

            kv_cache = torch.zeros((num_blocks, 2, page, HKV, HALF_B), dtype=torch.uint8, device=dev)
            k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]
            total_sub = num_blocks * (page // ETILE)
            n_sink_slots = 16 if use_exact else 0
            n_rec_slots = 32 if use_exact else 0
            em = torch.full((total_sub,), -1, dtype=torch.int32, device=dev) if use_exact else None
            eo = torch.full((n_sink_slots + n_rec_slots,), -1, dtype=torch.int32, device=dev) if use_exact else None
            es = torch.zeros((n_sink_slots + n_rec_slots,), dtype=torch.int64, device=dev) if use_exact else None
            ev = torch.zeros((n_sink_slots + n_rec_slots, ETILE, HKV, HD), dtype=torch.uint8, device=dev) if use_exact else None
            ec = torch.zeros((2,), dtype=torch.int32, device=dev) if use_exact else None

            perm_blks = torch.randperm(num_blocks, dtype=torch.int32, device=dev)
            max_blks = (max(seq_lens_list) + page - 1) // page
            bt = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
            slot_list, pos_list, tsl_list = [], [], []
            cb = 0
            for b, sl in enumerate(seq_lens_list):
                nb = (sl + page - 1) // page
                blks = perm_blks[cb : cb + nb]
                cb += nb
                bt[b, :nb] = blks
                for p in range(sl):
                    slot_list.append(int(blks[p // page].item()) * page + (p % page))
                    pos_list.append(p)
                    tsl_list.append(sl)

            slots = torch.tensor(slot_list, dtype=torch.int64, device=dev)
            pos = torch.tensor(pos_list, dtype=torch.int64, device=dev)
            tsl = torch.tensor(tsl_list, dtype=torch.int32, device=dev)
            k_in = (0.5 * torch.randn(total_tok, HKV, HD, device=dev, dtype=torch.float16)).contiguous()
            v_in = (0.5 * torch.randn(total_tok, HKV, HD, device=dev, dtype=torch.float16)).contiguous()
            k_in[:, :, 11] *= 6.0
            v_in[:, :, 5] *= 7.0

            ext.k6v4_scatter_write(
                k_in, v_in, k_cache, v_cache, slots, pos, tsl,
                em, eo, es, ev, ec, sinks, recent, n_sink_slots, n_rec_slots, seed_k, seed_v,
            )

            k_ref_q = q_k6_ref(k_in, H128, s_k)
            v_ref_v4 = q_v4_ref(v_in, H128, s_v)
            v_ref_ex = q_v_exact_ref(v_in, H128, s_v)
            if use_exact:
                rec_start = ((tsl - recent) & ~15).clamp(min=0)
                is_ex = (pos < sinks) | (pos >= rec_start)
                v_ref_eff = torch.where(is_ex[:, None, None], v_ref_ex, v_ref_v4)
            else:
                v_ref_eff = v_ref_v4

            rel_proj = (0.15 * torch.randn(D_REL, E_REL, device=dev, dtype=torch.float16)).contiguous()
            off_b = [0, seq_lens_list[0]]

            # 1. WMMA Prefill
            q_pf = (0.4 * torch.randn(total_tok, HQ, HD, device=dev, dtype=torch.float16)).contiguous()
            r_pf = (0.4 * torch.randn(total_tok, HQ, D_REL, device=dev, dtype=torch.float16)).contiguous()
            gate_pf = (0.5 * torch.randn(total_tok, HQ * HD, device=dev, dtype=torch.float16)).contiguous()
            sink_pf = (0.5 * torch.randn(total_tok, HQ, device=dev, dtype=torch.float16)).contiguous()
            out_pf = torch.empty((total_tok, HQ * HD), dtype=torch.float16, device=dev)
            cu_pf = torch.tensor([0, seq_lens_list[0], total_tok], dtype=torch.int32, device=dev)
            seqlens_t = torch.tensor(seq_lens_list, dtype=torch.int32, device=dev)

            ext.attn_rel_k6v4_pf_wmma_forward(
                q_pf, r_pf, rel_proj, k_cache, v_cache, gate_pf, sink_pf, out_pf,
                bt, seqlens_t, cu_pf, max(seq_lens_list), total_tok, scale, seed_k, seed_v, em, es, ev,
            )
            rel_raw = (r_pf.float() @ rel_proj.float())
            max_pf_err = 0.0
            for b, sl in enumerate(seq_lens_list):
                kb = k_ref_q[off_b[b] : off_b[b] + sl]
                vb = v_ref_eff[off_b[b] : off_b[b] + sl]
                for ti in (0, 1, 15, 16, 31, 32, 63, sl - 2, sl - 1):
                    gt = off_b[b] + ti
                    for hq in range(HQ):
                        hkv = hq // G
                        sc = (q_pf[gt, hq].float() @ kb[: ti + 1, hkv].T) * scale
                        dists = torch.arange(ti, -1, -1, device=dev)
                        sc = sc + rel_raw[gt, hq, dists]
                        lse = torch.logsumexp(sc, dim=0)
                        p = torch.softmax(sc, dim=0)
                        o = p @ vb[: ti + 1, hkv]
                        g = gate_pf[gt, hq * HD : (hq + 1) * HD].float()
                        o = o * torch.sigmoid(g) * torch.sigmoid(lse - sink_pf[gt, hq].float())
                        err = (out_pf[gt, hq * HD : (hq + 1) * HD].float() - o).abs().max().item()
                        max_pf_err = max(max_pf_err, err)
            assert max_pf_err < 2e-2, f"WMMA prefill err={max_pf_err} (page={page}, ex={use_exact})"

            # 2. Decode / Verify (Q in {1, 4, 8}, S in {1, 4})
            max_d_err = 0.0
            for Q in (1, 4, 8):
                for S in (1, 4):
                    Tq = B * Q
                    q_dec = (0.4 * torch.randn(Tq, HQ, HD, device=dev, dtype=torch.float16)).contiguous()
                    r_dec = (0.4 * torch.randn(Tq, HQ, D_REL, device=dev, dtype=torch.float16)).contiguous()
                    gate_dec = (0.5 * torch.randn(Tq, HQ * HD, device=dev, dtype=torch.float16)).contiguous()
                    sink_dec = (0.5 * torch.randn(Tq, HQ, device=dev, dtype=torch.float16)).contiguous()
                    out_dec = torch.empty((Tq, HQ * HD), dtype=torch.float16, device=dev)
                    cu_dec = torch.tensor([0, Q, 2 * Q], dtype=torch.int32, device=dev)
                    rel_sh = build_sheared_rel(r_dec, rel_proj, [0, Q, 2 * Q], seq_lens_list)
                    o_part = torch.empty((max(16, Tq * HQ * S * HD),), dtype=torch.float32, device=dev)
                    ml_part = torch.empty((max(16, Tq * HQ * S * 2),), dtype=torch.float32, device=dev)

                    ext.attn_rel_k6v4_dec_forward(
                        q_dec, k_cache, v_cache, rel_sh, gate_dec, sink_dec, out_dec,
                        bt, seqlens_t, cu_dec, o_part, ml_part, Q, Tq, scale, S, seed_k, seed_v, em, es, ev,
                    )
                    rel_raw_d = (r_dec.float() @ rel_proj.float())
                    for b, sl in enumerate(seq_lens_list):
                        kb = k_ref_q[off_b[b] : off_b[b] + sl]
                        vb = v_ref_eff[off_b[b] : off_b[b] + sl]
                        past = sl - Q
                        for qi in range(Q):
                            gt = b * Q + qi
                            pos_q = past + qi
                            for hq in range(HQ):
                                hkv = hq // G
                                sc = (q_dec[gt, hq].float() @ kb[: pos_q + 1, hkv].T) * scale
                                dists = torch.arange(pos_q, -1, -1, device=dev)
                                sc = sc + rel_raw_d[gt, hq, dists]
                                lse = torch.logsumexp(sc, dim=0)
                                p = torch.softmax(sc, dim=0)
                                o = p @ vb[: pos_q + 1, hkv]
                                g = gate_dec[gt, hq * HD : (hq + 1) * HD].float()
                                o = o * torch.sigmoid(g) * torch.sigmoid(lse - sink_dec[gt, hq].float())
                                err = (out_dec[gt, hq * HD : (hq + 1) * HD].float() - o).abs().max().item()
                                max_d_err = max(max_d_err, err)
                    assert max_d_err < 2e-2, f"Dec err={max_d_err} (page={page}, Q={Q}, S={S}, ex={use_exact})"

            # 3. DFly2 shared-KV ctx attn (Q=1 and Q=8, S=1 and S=4)
            max_df_err = 0.0
            for Q in (1, 8):
                for S in (1, 4):
                    Tq = B * Q
                    q_df = (0.4 * torch.randn(Tq, HQ, HD, device=dev, dtype=torch.float16)).contiguous()
                    rel_df = (0.2 * torch.randn(Tq, HQ, E_REL, device=dev, dtype=torch.float16)).contiguous()
                    out_df = torch.empty((Tq, HQ, HD), dtype=torch.float16, device=dev)
                    lse_df = torch.empty((Tq, HQ), dtype=torch.float32, device=dev)
                    anc = seqlens_t.clone()
                    o_part = torch.empty((max(16, Tq * HQ * S * HD),), dtype=torch.float32, device=dev)
                    ml_part = torch.empty((max(16, Tq * HQ * S * 2),), dtype=torch.float32, device=dev)
                    ext.dfly2_k6v4_ctx_attn_forward(
                        q_df, k_cache, v_cache, rel_df, out_df, lse_df, bt, seqlens_t, anc,
                        o_part, ml_part, Q, 2 if Q == 1 else 0, scale, S, seed_k, seed_v, em, es, ev,
                    )
                    for b, sl in enumerate(seq_lens_list):
                        kb = k_ref_q[off_b[b] : off_b[b] + sl]
                        vb = v_ref_eff[off_b[b] : off_b[b] + sl]
                        for qi in range(Q):
                            gt = b * Q + qi
                            pos_q = sl + (2 if Q == 1 else qi)
                            for hq in range(HQ):
                                hkv = hq // G
                                sc = (q_df[gt, hq].float() @ kb[:sl, hkv].T) * scale
                                dists = pos_q - torch.arange(0, sl, device=dev)
                                sc = sc + rel_df[gt, hq, dists].float()
                                lse = torch.logsumexp(sc, dim=0)
                                o = torch.softmax(sc, dim=0) @ vb[:sl, hkv]
                                max_df_err = max(max_df_err, (out_df[gt, hq].float() - o).abs().max().item())
                                assert abs(lse_df[gt, hq].item() - lse.item()) < 2e-2
                    assert max_df_err < 2e-2, f"DFly2 err={max_df_err} (Q={Q}, S={S}, ex={use_exact})"

            print(f"  PASS Inkling K6V4 (page={page:2d}, exact={str(use_exact):5s}): pf={max_pf_err:.4f}, dec={max_d_err:.4f}, dfly2={max_df_err:.4f}")

    # Verify CUDA Graph capture & replay on decode!
    out_eager = torch.empty_like(out_dec)
    out_graph = torch.empty_like(out_dec)
    ext.attn_rel_k6v4_dec_forward(
        q_dec, k_cache, v_cache, rel_sh, gate_dec, sink_dec, out_eager,
        bt, seqlens_t, cu_dec, o_part, ml_part, Q, Tq, scale, 4, seed_k, seed_v, em, es, ev,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.attn_rel_k6v4_dec_forward(
            q_dec, k_cache, v_cache, rel_sh, gate_dec, sink_dec, out_graph,
            bt, seqlens_t, cu_dec, o_part, ml_part, Q, Tq, scale, 4, seed_k, seed_v, em, es, ev,
        )
    out_graph.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_graph), "CUDA graph replay mismatch!"
    print("  PASS Inkling K6V4 FULL CUDA Graph capture & replay bitwise identical!")

    # Quick kernel latency microbench (L=8192, page=96, B=1/8/16, Q=1/8)
    print("\n--- Inkling K6V4 Kernel Microbench (L=8160, page=96) ---")
    L_mb = 8160  # 85 * 96
    page_mb = 96
    for B_mb in (1, 8, 16):
        n_blks = B_mb * (L_mb // page_mb)
        kv_mb = torch.randint(0, 128, (n_blks, 2, page_mb, HKV, HALF_B), dtype=torch.uint8, device=dev)
        kc_mb, vc_mb = kv_mb[:, 0], kv_mb[:, 1]
        bt_mb = torch.arange(n_blks, dtype=torch.int32, device=dev).view(B_mb, L_mb // page_mb)
        seqlens_mb = torch.full((B_mb,), L_mb, dtype=torch.int32, device=dev)
        for Q_mb in (1, 8):
            Tq_mb = B_mb * Q_mb
            q_mb = torch.randn(Tq_mb, HQ, HD, dtype=torch.float16, device=dev)
            rel_mb = torch.zeros((Tq_mb + 128, HQ, E_REL + 256), dtype=torch.float16, device=dev)
            gate_mb = torch.randn(Tq_mb, HQ * HD, dtype=torch.float16, device=dev)
            sink_mb = torch.zeros(Tq_mb, HQ, dtype=torch.float16, device=dev)
            out_mb = torch.empty((Tq_mb, HQ * HD), dtype=torch.float16, device=dev)
            cu_mb = torch.arange(0, Tq_mb + 1, Q_mb, dtype=torch.int32, device=dev)
            S_mb = max(1, min(32, 64 // B_mb))
            op_mb = torch.empty((Tq_mb * HQ * S_mb * HD,), dtype=torch.float32, device=dev)
            ml_mb = torch.empty((Tq_mb * HQ * S_mb * 2,), dtype=torch.float32, device=dev)
            for _ in range(10):
                ext.attn_rel_k6v4_dec_forward(
                    q_mb, kc_mb, vc_mb, rel_mb, gate_mb, sink_mb, out_mb,
                    bt_mb, seqlens_mb, cu_mb, op_mb, ml_mb, Q_mb, Tq_mb, scale, S_mb, seed_k, seed_v, None, None, None,
                )
            torch.cuda.synchronize()
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(50):
                ext.attn_rel_k6v4_dec_forward(
                    q_mb, kc_mb, vc_mb, rel_mb, gate_mb, sink_mb, out_mb,
                    bt_mb, seqlens_mb, cu_mb, op_mb, ml_mb, Q_mb, Tq_mb, scale, S_mb, seed_k, seed_v, None, None, None,
                )
            e_ev.record()
            torch.cuda.synchronize()
            us = s_ev.elapsed_time(e_ev) * 1000.0 / 50.0
            bw = (B_mb * L_mb * 336.0) / (us * 1e3)
            print(f"  Ink K6V4 B={B_mb:2d} Q={Q_mb} S={S_mb:2d} L={L_mb}: {us:6.1f} us  ({bw:5.1f} GB/s eff)")


if __name__ == "__main__":
    run_all_tests()
