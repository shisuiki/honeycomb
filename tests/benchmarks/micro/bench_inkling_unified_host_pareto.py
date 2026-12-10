#!/usr/bin/env python3
"""GPU-0 unit-parity + 32K Pareto benchmark for Inkling-2-Mini unified Host-Slab TS-QJL2."""
from __future__ import annotations

import math
import time
import torch

from inkling_v100.ops.attn_rel_ts_qjl2_cuda import (
    HALF_B,
    HOST_PREC_FP16,
    HOST_PREC_INT8,
    HOST_PREC_K6V4,
    PT,
    SUB_BYTES,
    host_sub_bytes,
    load_attn_rel_ts_qjl2_ext,
    prec_name,
)

HD = 128
H_KV = 2
G = 3
H_Q = 6
E_REL = 1024
E_PAD = 1280
SCALE = 1.0 / math.sqrt(HD)
SEED_K = 0x12345678
SEED_QJL = 0x9ABCDEF0
SEED_V = 0x55AA33CC


def sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    r = ref.float()
    e = est.float()
    sig = (r * r).sum().item()
    err = ((r - e) ** 2).sum().item()
    if err <= 1e-20:
        return 99.0
    return 10.0 * math.log10(max(sig, 1e-20) / err)


def build_sheared_rel_logits(
    q_len_list: list[int],
    seqlen_list: list[int],
    rel_raw_per_tok: torch.Tensor,  # [T, H_Q, E_REL] indexed by dist=0..E_REL-1
) -> torch.Tensor:
    """Pack raw distance-indexed relative biases into Inkling's sheared rel_logits [T+128, H_Q, E_PAD]."""
    T = sum(q_len_list)
    dev = rel_raw_per_tok.device
    rel_buf = torch.zeros((T + 128, H_Q, E_PAD), dtype=torch.float16, device=dev)
    t_off = 0
    for q_len, seqlen_k in zip(q_len_list, seqlen_list):
        past = seqlen_k - q_len
        for tok in range(q_len):
            pos = past + tok
            te = min(((tok // 128) + 1) * 128, q_len)
            rel_base = ((past + te + 127) // 128) * 128 - E_PAD
            for dist in range(min(E_REL, pos + 1)):
                col = pos - dist
                idx = col - rel_base
                if 0 <= idx < E_PAD:
                    rel_buf[t_off + tok, :, idx] = rel_raw_per_tok[t_off + tok, :, dist]
        t_off += q_len
    return rel_buf


def ref_ink_global_attn_fp32(
    q: torch.Tensor,             # [T, H_Q, HD] fp16
    k_list: list[torch.Tensor],  # per-req [L_b, H_KV, HD] fp16
    v_list: list[torch.Tensor],  # per-req [L_b, H_KV, HD] fp16
    rel_raw: torch.Tensor,       # [T, H_Q, E_REL] fp16 (dist 0..E_REL-1)
    gate: torch.Tensor,          # [T, H_Q, HD] fp16
    sinks: torch.Tensor,         # [T, H_Q] fp16
    q_len_list: list[int],
    seqlen_list: list[int],
) -> torch.Tensor:
    T = q.shape[0]
    out = torch.zeros((T, H_Q, HD), dtype=torch.float32, device=q.device)
    t_off = 0
    for b, (q_len, L) in enumerate(zip(q_len_list, seqlen_list)):
        past = L - q_len
        kb = k_list[b].float()  # [L, 2, 128]
        vb = v_list[b].float()
        for tok in range(q_len):
            token = t_off + tok
            pos = past + tok
            k_lim = min(pos + 1, L)
            for head in range(H_Q):
                h_kv = head // G
                qv = q[token, head].float()
                kv = kb[:k_lim, h_kv]
                vv = vb[:k_lim, h_kv]
                scores = (kv @ qv) * SCALE
                dist = pos - torch.arange(k_lim, device=q.device)
                in_win = dist < E_REL
                if in_win.any():
                    scores[in_win] = scores[in_win] + rel_raw[token, head, dist[in_win]].float()
                lse = torch.logsumexp(scores, dim=0)
                probs = torch.softmax(scores, dim=0)
                o = probs @ vv
                sink_fac = torch.sigmoid(lse - sinks[token, head].float())
                g_fac = torch.sigmoid(gate[token, head].float())
                out[token, head] = o * sink_fac * g_fac
        t_off += q_len
    return out


def make_pool(ext, num_blocks: int, page: int, hot_slots: int, kp: int, vp: int, dev: torch.device):
    total_sub_h = num_blocks * (page // PT) * H_KV
    host_slab = ext.alloc_mapped_pinned_u8(total_sub_h * host_sub_bytes(kp, vp), dev.index or 0)
    hot_k6v4 = torch.empty((hot_slots, SUB_BYTES), dtype=torch.uint8, device=dev)
    hot_map = torch.full((total_sub_h,), -1, dtype=torch.int32, device=dev)
    hot_owner = torch.full((hot_slots,), -1, dtype=torch.int32, device=dev)
    hot_sig = torch.zeros((hot_slots,), dtype=torch.int64, device=dev)
    hot_ref = torch.zeros((hot_slots,), dtype=torch.int32, device=dev)
    hot_cursors = torch.zeros((8,), dtype=torch.int32, device=dev)
    hot_stats = torch.zeros((2,), dtype=torch.int64, device=dev)
    n_sink = hot_slots // 8
    n_rec = hot_slots // 4
    n_cold = hot_slots - n_sink - n_rec
    return (host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, hot_stats, n_sink, n_rec, n_cold, kp, vp)


def run_parity_suite(ext, dev: torch.device):
    print("=== 1. Inkling-2-Mini Unified Host-Slab Unit Parity Suite ===")
    torch.manual_seed(42)
    page = 64

    # Case A: B=2, multi-token verify (q_lens=[1, 5], seq_lens=[1024, 1536]) + needles + strong rel_logits + sinks + gate
    q_lens = [1, 5]
    seq_lens = [1024, 1536]
    B = len(q_lens)
    T = sum(q_lens)
    max_q = max(q_lens)
    max_blk = max((L + page - 1) // page for L in seq_lens)
    num_blocks = sum((L + page - 1) // page for L in seq_lens) + 4

    k_list, v_list = [], []
    for L in seq_lens:
        k_b = torch.randn((L, H_KV, HD), dtype=torch.float16, device=dev) * 0.7
        v_b = torch.randn((L, H_KV, HD), dtype=torch.float16, device=dev) * 0.7
        k_list.append(k_b)
        v_list.append(v_b)

    q = torch.randn((T, H_Q, HD), dtype=torch.float16, device=dev) * 0.7
    # Inject strong needles so softmax is realistically spiky across both distant (>E_REL) and local (<E_REL) tokens
    for b_idx, (ql, L) in enumerate(zip(q_lens, seq_lens)):
        t0 = sum(q_lens[:b_idx])
        for tok in range(ql):
            for h_kv in range(H_KV):
                q_mean = q[t0 + tok, h_kv * G:(h_kv + 1) * G].float().mean(dim=0)
                q_unit = (q_mean / (q_mean.norm() + 1e-6)).half()
                for npos in (17, 131, L - 500, L - 17):
                    if 0 <= npos < L - ql:
                        k_list[b_idx][npos, h_kv] = q_unit * 26.0

    rel_raw = torch.randn((T, H_Q, E_REL), dtype=torch.float16, device=dev) * 0.6
    rel_buf = build_sheared_rel_logits(q_lens, seq_lens, rel_raw)
    gate = torch.randn((T, H_Q, HD), dtype=torch.float16, device=dev) * 0.8
    sinks_t = torch.randn((T, H_Q), dtype=torch.float16, device=dev) * 1.5

    ref_out = ref_ink_global_attn_fp32(q, k_list, v_list, rel_raw, gate, sinks_t, q_lens, seq_lens)

    cu_q = torch.tensor([0, 1, 6], dtype=torch.int32, device=dev)
    cache_sl = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    block_table = torch.zeros((B, max_blk), dtype=torch.int32, device=dev)
    slot_list = []
    pos_list = []
    tsl_list = []
    blk_cur = 0
    for b_idx, L in enumerate(seq_lens):
        n_b = (L + page - 1) // page
        for bi in range(n_b):
            block_table[b_idx, bi] = blk_cur + bi
        for i in range(L):
            slot_list.append((blk_cur + i // page) * page + (i % page))
            pos_list.append(i)
            tsl_list.append(L)
        blk_cur += n_b

    k_all = torch.cat(k_list, dim=0)
    v_all = torch.cat(v_list, dim=0)
    slots_all = torch.tensor(slot_list, dtype=torch.int64, device=dev)
    pos_all = torch.tensor(pos_list, dtype=torch.int64, device=dev)
    tsl_all = torch.tensor(tsl_list, dtype=torch.int32, device=dev)

    max_pages = 256
    p_sc = torch.empty((B * H_KV, max_pages), dtype=torch.float32, device=dev)
    p_sl = torch.empty((B * H_KV, max_pages), dtype=torch.int32, device=dev)
    p_mp = torch.empty((B * H_KV, max_pages), dtype=torch.int32, device=dev)

    def test_cfg(name: str, kp: int, vp: int, rmode: int, tf: float, eps: float, max_k: int, splits: int, sinks_p=64, rec_p=256):
        kv_cache = torch.zeros((num_blocks, 2, page, H_KV, HALF_B), dtype=torch.uint8, device=dev)
        kc, vc = kv_cache[:, 0], kv_cache[:, 1]
        pool = make_pool(ext, num_blocks, page, 512, kp, vp, dev)
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, hot_stats, n_sink, n_rec, n_cold, _, _ = pool
        ext.ts_qjl2_scatter_write(
            k_all, v_all, kc, vc, slots_all, pos_all, tsl_all,
            host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
            sinks_p, rec_p, n_sink, n_rec, SEED_K, SEED_QJL, SEED_V, kp, vp,
        )
        out = torch.empty((T, H_Q, HD), dtype=torch.float16, device=dev)
        o_part = torch.empty((T * H_Q * splits, HD), dtype=torch.float32, device=dev) if splits > 1 else torch.empty((0,), dtype=torch.float32, device=dev)
        ml_part = torch.empty((T * H_Q * splits * 2,), dtype=torch.float32, device=dev) if splits > 1 else torch.empty((0,), dtype=torch.float32, device=dev)
        lse_buf = torch.empty((T, H_Q), dtype=torch.float32, device=dev) if rmode > 0 else None
        ref_meta = torch.empty((T * H_KV, max_k, 4), dtype=torch.int32, device=dev) if rmode > 0 else None
        ref_p = torch.empty((T * H_KV, max_k, G), dtype=torch.float32, device=dev) if rmode > 0 else None
        ref_cnt = torch.zeros((T * H_KV * 2,), dtype=torch.int32, device=dev) if rmode > 0 else None
        ref_stats = torch.zeros((2,), dtype=torch.int64, device=dev) if rmode > 0 else None

        ext.attn_rel_ts_qjl2_dec_forward(
            q, kc, vc, rel_buf, gate, sinks_t, out,
            block_table, cache_sl, cu_q, o_part, ml_part, p_sc, p_sl, p_mp,
            host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, hot_stats,
            max_q, T, SCALE, splits, sinks_p, rec_p, tf, n_sink, n_rec, n_cold,
            SEED_K, SEED_QJL, SEED_V, kp, vp, rmode, eps, max_k,
            lse_buf, ref_meta, ref_p, ref_cnt, ref_stats,
        )
        torch.cuda.synchronize()
        db = sqnr_db(ref_out, out)
        mx = (ref_out - out.float()).abs().max().item()
        rc_sum = int(ref_cnt.sum().item()) if ref_cnt is not None else 0
        rs = ref_stats.tolist() if ref_stats is not None else [0, 0]
        hs = hot_stats.tolist()
        print(f"  {name:<42s} | splits={splits:2d} | SQNR={db:6.2f} dB | max_err={mx:.5f} | hot={hs} | ref={rs} | cnt_rem={rc_sum}")
        assert rc_sum == 0, f"ref_cnt not self-reset! {rc_sum}"
        return db, out, pool, kc, vc

    db_k6, out_k6, _, _, _ = test_cfg("compact k6v4 (tf=0.125, off)", HOST_PREC_K6V4, HOST_PREC_K6V4, 0, 0.125, 1e-3, 256, 1)
    db_k6_s16, out_k6_s16, _, _, _ = test_cfg("compact k6v4 (tf=0.125, off, S=16)", HOST_PREC_K6V4, HOST_PREC_K6V4, 0, 0.125, 1e-3, 256, 16)
    db_pure2, _, _, _, _ = test_cfg("pure 2-bit (tf=0, S=0, W=0, off)", HOST_PREC_K6V4, HOST_PREC_K6V4, 0, 0.0, 1e-3, 256, 1, sinks_p=0, rec_p=0)
    db_k0, out_k0, _, _, _ = test_cfg("fp16+kv K=0 fallback (eps=2.0, S=1)", HOST_PREC_FP16, HOST_PREC_FP16, 2, 0.125, 2.0, 256, 1)
    db_k0_s16, out_k0_s16, _, _, _ = test_cfg("fp16+kv K=0 fallback (eps=2.0, S=16)", HOST_PREC_FP16, HOST_PREC_FP16, 2, 0.125, 2.0, 256, 16)
    # Check K=0 fallback matches compact k6v4 closely!
    k0_diff = (out_k6.float() - out_k0.float()).abs().max().item()
    print(f"  [CHECK] K=0 fallback vs refine=off max_diff={k0_diff:.6f} (S=1)")
    assert k0_diff < 5e-3, f"K=0 fallback diverged: {k0_diff}"

    db_f16_v, _, _, _, _ = test_cfg("fp16+v (tf=0.125, eps=1e-3)", HOST_PREC_FP16, HOST_PREC_FP16, 1, 0.125, 1e-3, 256, 16)
    db_f16_kv, _, _, _, _ = test_cfg("fp16+kv (tf=0.125, eps=1e-3)", HOST_PREC_FP16, HOST_PREC_FP16, 2, 0.125, 1e-3, 256, 16)
    db_i8_kv, _, _, _, _ = test_cfg("int8+kv (tf=0.125, eps=1e-3)", HOST_PREC_INT8, HOST_PREC_INT8, 2, 0.125, 1e-3, 256, 16)
    db_i8f16_kv, _, _, _, _ = test_cfg("i8f16+kv (tf=0.125, eps=1e-3)", HOST_PREC_INT8, HOST_PREC_FP16, 2, 0.125, 1e-3, 256, 16)
    db_full_f16_s1, _, _, _, _ = test_cfg("FULL RECOVERY fp16+kv (tf=1, eps=0, S=1)", HOST_PREC_FP16, HOST_PREC_FP16, 2, 1.0, 0.0, 4096, 1)
    db_full_f16_s16, _, _, _, _ = test_cfg("FULL RECOVERY fp16+kv (tf=1, eps=0, S=16)", HOST_PREC_FP16, HOST_PREC_FP16, 2, 1.0, 0.0, 4096, 16)
    db_full_i8, _, _, _, _ = test_cfg("FULL RECOVERY int8+kv (tf=1, eps=0, S=16)", HOST_PREC_INT8, HOST_PREC_INT8, 2, 1.0, 0.0, 4096, 16)

    assert db_full_f16_s1 > 58.0, f"Full recovery S=1 too low: {db_full_f16_s1}"
    assert db_full_f16_s16 > 58.0, f"Full recovery S=16 too low: {db_full_f16_s16}"
    assert db_full_i8 > 42.0, f"Full recovery int8 too low: {db_full_i8}"
    assert db_f16_kv > db_k6 + 10.0, f"fp16+kv didn't beat k6v4 enough: {db_f16_kv} vs {db_k6}"

    # Verify warm WMMA prefill staging parity across k6v4 vs int8 vs fp16 host slabs
    print("\n=== 2. Warm WMMA Prefill Staging Parity (k6v4 vs int8 vs fp16) ===")
    L_pf = 512
    q_pf_len = 64
    nb_pf = (L_pf + page - 1) // page
    k_pf = torch.randn((L_pf, H_KV, HD), dtype=torch.float16, device=dev) * 0.7
    v_pf = torch.randn((L_pf, H_KV, HD), dtype=torch.float16, device=dev) * 0.7
    q_pf = torch.randn((q_pf_len, H_Q, HD), dtype=torch.float16, device=dev) * 0.7
    r_pf = torch.randn((q_pf_len, H_Q, 16), dtype=torch.float16, device=dev) * 0.5
    rel_proj = torch.randn((16, E_REL), dtype=torch.float16, device=dev) * 0.3
    g_pf = torch.randn((q_pf_len, H_Q, HD), dtype=torch.float16, device=dev) * 0.7
    s_pf = torch.randn((q_pf_len, H_Q), dtype=torch.float16, device=dev) * 1.0
    bt_pf = torch.arange(nb_pf, dtype=torch.int32, device=dev).unsqueeze(0)
    sl_pf = torch.tensor([L_pf], dtype=torch.int32, device=dev)
    cu_pf = torch.tensor([0, q_pf_len], dtype=torch.int32, device=dev)
    slots_pf = torch.arange(L_pf, dtype=torch.int64, device=dev)

    pf_outs = {}
    for label, kp, vp in [("k6v4", HOST_PREC_K6V4, HOST_PREC_K6V4), ("int8", HOST_PREC_INT8, HOST_PREC_INT8), ("fp16", HOST_PREC_FP16, HOST_PREC_FP16)]:
        kv_c = torch.zeros((nb_pf, 2, page, H_KV, HALF_B), dtype=torch.uint8, device=dev)
        kc, vc = kv_c[:, 0], kv_c[:, 1]
        pool = make_pool(ext, nb_pf, page, 128, kp, vp, dev)
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, _, n_sink, n_rec, _, _, _ = pool
        ext.ts_qjl2_scatter_write(
            k_pf, v_pf, kc, vc, slots_pf, slots_pf, torch.full((L_pf,), L_pf, dtype=torch.int32, device=dev),
            host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
            64, 256, n_sink, n_rec, SEED_K, SEED_QJL, SEED_V, kp, vp,
        )
        o_pf = torch.empty((q_pf_len, H_Q, HD), dtype=torch.float16, device=dev)
        ext.attn_rel_ts_qjl2_pf_wmma_forward(
            q_pf, r_pf, rel_proj, kc, vc, host_slab, hot_k6v4, hot_map, hot_owner, hot_sig,
            g_pf, s_pf, o_pf, bt_pf, sl_pf, cu_pf, q_pf_len, q_pf_len, SCALE, SEED_K, SEED_V,
            None, None, kp, vp,
        )
        torch.cuda.synchronize()
        pf_outs[label] = o_pf
    pf_db_f16 = sqnr_db(pf_outs["k6v4"], pf_outs["fp16"])
    pf_db_i8 = sqnr_db(pf_outs["k6v4"], pf_outs["int8"])
    print(f"  WMMA prefill fp16-slab vs k6v4-slab: SQNR={pf_db_f16:.2f} dB | int8-slab vs k6v4-slab: SQNR={pf_db_i8:.2f} dB")
    assert pf_db_f16 > 55.0, f"WMMA prefill fp16 slab mismatch: {pf_db_f16}"
    assert pf_db_i8 > 25.0, f"WMMA prefill int8 slab mismatch: {pf_db_i8}"

    # Verify DFly2 ctx attn across unified host slabs
    print("\n=== 3. DFly2 Context Attention Staging Parity (k6v4 vs int8 vs fp16) ===")
    Q_df = 4
    q_df = torch.randn((1, Q_df, H_Q, HD), dtype=torch.float16, device=dev).view(Q_df, H_Q, HD)
    rel_df = torch.randn((Q_df, H_Q, E_REL), dtype=torch.float16, device=dev) * 0.5
    anc_df = torch.tensor([L_pf], dtype=torch.int32, device=dev)
    df_outs = {}
    for label, kp, vp in [("k6v4", HOST_PREC_K6V4, HOST_PREC_K6V4), ("int8", HOST_PREC_INT8, HOST_PREC_INT8), ("fp16", HOST_PREC_FP16, HOST_PREC_FP16)]:
        kv_c = torch.zeros((nb_pf, 2, page, H_KV, HALF_B), dtype=torch.uint8, device=dev)
        kc, vc = kv_c[:, 0], kv_c[:, 1]
        pool = make_pool(ext, nb_pf, page, 128, kp, vp, dev)
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, _, n_sink, n_rec, n_cold, _, _ = pool
        ext.ts_qjl2_scatter_write(
            k_pf, v_pf, kc, vc, slots_pf, slots_pf, torch.full((L_pf,), L_pf, dtype=torch.int32, device=dev),
            host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
            64, 256, n_sink, n_rec, SEED_K, SEED_QJL, SEED_V, kp, vp,
        )
        o_df = torch.empty((Q_df, H_Q, HD), dtype=torch.float16, device=dev)
        lse_df = torch.empty((Q_df, H_Q), dtype=torch.float32, device=dev)
        p_sc1 = torch.empty((H_KV, max_pages), dtype=torch.float32, device=dev)
        p_sl1 = torch.empty((H_KV, max_pages), dtype=torch.int32, device=dev)
        p_mp1 = torch.empty((H_KV, max_pages), dtype=torch.int32, device=dev)
        empty = torch.empty((0,), dtype=torch.float32, device=dev)
        ext.dfly2_ts_qjl2_ctx_attn_forward(
            q_df, kc, vc, rel_df, o_df, lse_df, bt_pf, sl_pf, anc_df, empty, empty,
            p_sc1, p_sl1, p_mp1, host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, None,
            Q_df, 0, SCALE, 1, 64, 256, 0.125, n_sink, n_rec, n_cold,
            SEED_K, SEED_QJL, SEED_V, kp, vp,
        )
        torch.cuda.synchronize()
        df_outs[label] = o_df
    df_db_f16 = sqnr_db(df_outs["k6v4"], df_outs["fp16"])
    df_db_i8 = sqnr_db(df_outs["k6v4"], df_outs["int8"])
    print(f"  DFly2 ctx attn fp16-slab vs k6v4-slab: SQNR={df_db_f16:.2f} dB | int8-slab vs k6v4-slab: SQNR={df_db_i8:.2f} dB")
    assert df_db_f16 > 55.0 and df_db_i8 > 25.0
    print("  ALL PARITY CHECKS PASSED!\n")


def run_pareto_32k(ext, dev: torch.device):
    print("=== 4. Inkling-2-Mini 32K Context Pareto Sweep (B=1, Q=1, L=32768, S=32) ===")
    torch.manual_seed(123)
    L = 32768
    page = 64
    num_blocks = L // page
    splits = 32

    k = torch.randn((L, H_KV, HD), dtype=torch.float16, device=dev) * 0.7
    v = torch.randn((L, H_KV, HD), dtype=torch.float16, device=dev) * 0.7
    q = torch.randn((1, H_Q, HD), dtype=torch.float16, device=dev) * 0.7
    # Realistic spiky attention: 6 sinks + 8 distant needles + 4 recent tokens
    for h_kv in range(H_KV):
        q_mean = q[0, h_kv * G:(h_kv + 1) * G].float().mean(dim=0)
        q_unit = (q_mean / (q_mean.norm() + 1e-6)).half()
        for npos in (0, 1, 2, 5, 19, 41, 4123, 9871, 14320, 18911, 22405, 27103, 30512, 32600, 32720, 32760):
            k[npos, h_kv] = q_unit * 28.0

    rel_raw = torch.randn((1, H_Q, E_REL), dtype=torch.float16, device=dev) * 0.5
    rel_buf = build_sheared_rel_logits([1], [L], rel_raw)
    gate = torch.randn((1, H_Q, HD), dtype=torch.float16, device=dev) * 0.8
    sinks_t = torch.randn((1, H_Q), dtype=torch.float16, device=dev) * 1.2
    ref_out = ref_ink_global_attn_fp32(q, [k], [v], rel_raw, gate, sinks_t, [1], [L])

    bt = torch.arange(num_blocks, dtype=torch.int32, device=dev).unsqueeze(0)
    sl = torch.tensor([L], dtype=torch.int32, device=dev)
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    slots = torch.arange(L, dtype=torch.int64, device=dev)
    tsl = torch.full((L,), L, dtype=torch.int32, device=dev)
    max_pages = 2048
    p_sc = torch.empty((H_KV, max_pages), dtype=torch.float32, device=dev)
    p_sl = torch.empty((H_KV, max_pages), dtype=torch.int32, device=dev)
    p_mp = torch.empty((H_KV, max_pages), dtype=torch.int32, device=dev)
    o_part = torch.empty((H_Q * splits, HD), dtype=torch.float32, device=dev)
    ml_part = torch.empty((H_Q * splits * 2,), dtype=torch.float32, device=dev)

    configs = [
        ("pure 2-bit (tf=0, S=0, W=0)", HOST_PREC_K6V4, HOST_PREC_K6V4, 0, 0.0, 1e-3, 256, 0, 0),
        ("compact k6v4 (tf=0.125, off)", HOST_PREC_K6V4, HOST_PREC_K6V4, 0, 0.125, 1e-3, 256, 64, 256),
        ("int8+v  (eps=1e-2, K<=256)",   HOST_PREC_INT8, HOST_PREC_INT8, 1, 0.125, 1e-2, 256, 64, 256),
        ("int8+kv (eps=1e-2, K<=256)",   HOST_PREC_INT8, HOST_PREC_INT8, 2, 0.125, 1e-2, 256, 64, 256),
        ("int8+kv (eps=1e-3, K<=256)",   HOST_PREC_INT8, HOST_PREC_INT8, 2, 0.125, 1e-3, 256, 64, 256),
        ("i8f16+kv(eps=1e-2, K<=256)",   HOST_PREC_INT8, HOST_PREC_FP16, 2, 0.125, 1e-2, 256, 64, 256),
        ("fp16+v  (eps=1e-2, K<=256)",   HOST_PREC_FP16, HOST_PREC_FP16, 1, 0.125, 1e-2, 256, 64, 256),
        ("fp16+kv (eps=1e-2, K<=256)",   HOST_PREC_FP16, HOST_PREC_FP16, 2, 0.125, 1e-2, 256, 64, 256),
        ("fp16+kv (eps=1e-3, K<=256)",   HOST_PREC_FP16, HOST_PREC_FP16, 2, 0.125, 1e-3, 256, 64, 256),
    ]

    print(f"  {'Config':<30s} | {'Host B/t':>8s} | {'SQNR':>8s} | {'Steady us':>9s} | {'Cold us':>8s} | {'Ref tok/h':>9s}")
    print("  " + "-" * 86)

    for name, kp, vp, rmode, tf, eps, max_k, sp, rp in configs:
        kv_c = torch.zeros((num_blocks, 2, page, H_KV, HALF_B), dtype=torch.uint8, device=dev)
        kc, vc = kv_c[:, 0], kv_c[:, 1]
        pool = make_pool(ext, num_blocks, page, 2048, kp, vp, dev)
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors, hot_stats, n_sink, n_rec, n_cold, _, _ = pool
        ext.ts_qjl2_scatter_write(
            k, v, kc, vc, slots, slots, tsl,
            host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
            sp, rp, n_sink, n_rec, SEED_K, SEED_QJL, SEED_V, kp, vp,
        )
        out = torch.empty((1, H_Q, HD), dtype=torch.float16, device=dev)
        lse_buf = torch.empty((1, H_Q), dtype=torch.float32, device=dev) if rmode > 0 else None
        ref_meta = torch.empty((H_KV, max_k, 4), dtype=torch.int32, device=dev) if rmode > 0 else None
        ref_p = torch.empty((H_KV, max_k, G), dtype=torch.float32, device=dev) if rmode > 0 else None
        ref_cnt = torch.zeros((H_KV * 2,), dtype=torch.int32, device=dev) if rmode > 0 else None
        ref_stats = torch.zeros((2,), dtype=torch.int64, device=dev) if rmode > 0 else None

        def run_once(use_stats=False):
            ext.attn_rel_ts_qjl2_dec_forward(
                q, kc, vc, rel_buf, gate, sinks_t, out,
                bt, sl, cu_q, o_part, ml_part, p_sc, p_sl, p_mp,
                host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
                hot_stats if use_stats else None,
                1, 1, SCALE, splits, sp, rp, tf, n_sink, n_rec, n_cold,
                SEED_K, SEED_QJL, SEED_V, kp, vp, rmode, eps, max_k,
                lse_buf, ref_meta, ref_p, ref_cnt, ref_stats if use_stats else None,
            )

        # Measure cold miss (1st call)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        run_once(use_stats=True)
        ev1.record()
        torch.cuda.synchronize()
        cold_us = ev0.elapsed_time(ev1) * 1000.0
        db = sqnr_db(ref_out, out)
        ref_tok_per_h = (ref_stats[0].item() / H_KV) if ref_stats is not None else 0.0

        # Capture CUDA graph for steady-state latency
        for _ in range(5):
            run_once(use_stats=False)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_once(use_stats=False)
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        iters = 100
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        steady_us = (ev0.elapsed_time(ev1) * 1000.0) / iters

        host_b_tok = (host_sub_bytes(kp, vp) * H_KV) // PT
        print(f"  {name:<30s} | {host_b_tok:8d} | {db:6.2f} dB | {steady_us:7.1f} us | {cold_us:6.1f} us | {ref_tok_per_h:9.1f}")


def main():
    dev = torch.device("cuda:0")
    ext = load_attn_rel_ts_qjl2_ext(verbose=False)
    run_parity_suite(ext, dev)
    run_pareto_32k(ext, dev)


if __name__ == "__main__":
    main()
