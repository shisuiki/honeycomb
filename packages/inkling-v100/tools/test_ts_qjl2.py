#!/usr/bin/env python3
"""Numerical parity, Tier-1/Tier-2 per-head Hot-LRU hit rate, WMMA prefill, DFly2, CUDA-graph & latency tests for Inkling TS-QJL2(K6V4)."""
from __future__ import annotations

import math
import torch

from inkling_v100.ops.attn_rel_ts_qjl2_cuda import (
    HALF_B,
    PT,
    SUB_BYTES,
    layer_seeds,
    load_attn_rel_ts_qjl2_ext,
    rel_ts_qjl2_prefill_wmma_cuda,
    ts_qjl2_hot_mb_cfg,
)

HD = 128
HKV = 2
G = 3
HQ = 6
D_REL = 16
E_REL = 1024

C_LM1 = 0.7994444
C_QJL_FAC = math.sqrt(math.pi / (2.0 * HD))
C_V2_BND = 0.9786766
C_V2_LO = 0.4523566
C_V2_HI = 1.5049965

# Exact FP6 E2M3 constants & FP16x2 0x3C40 odd deg-5 polynomial V4 values
E2M3_SC = 0.25744337
INV_E2M3_SC = 3.8843496
E2M3_DEQ_SCALE = 8435.9043
V4_POLY_POS = [0.128662109375, 0.387451171875, 0.6513671875, 0.9296875, 1.23828125, 1.603515625, 2.06640625, 2.685546875]
C_BND4_POS = [0.2547779, 0.5159565, 0.7900899, 1.0860629, 1.4189456, 1.8179350, 2.3607533]


def make_h128(dev: torch.device) -> torch.Tensor:
    H = torch.ones((1, 1), dtype=torch.float32, device=dev)
    while H.shape[0] < 128:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(128.0)).contiguous()


def rademacher128_vec(seed: int, h: int, dev: torch.device) -> torch.Tensor:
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
    return torch.tensor(signs, dtype=torch.float32, device=dev)


def quant_deq_k6_e2m3_ref(z: torch.Tensor) -> torch.Tensor:
    sgn = torch.where(z < 0, -1.0, 1.0)
    a = (z.abs() * INV_E2M3_SC).clamp(max=15.0)
    sub_c = torch.round(a * 4.0).to(torch.int32)
    u = a.contiguous().view(torch.int32)
    rounded = u + 0x0007FFFF + ((u >> 20) & 1)
    e = ((rounded >> 23) & 0xFF) - 127
    m = (rounded >> 20) & 7
    norm_c = ((e << 3) | m).clamp(max=31)
    code = torch.where(a < 2.0, sub_c, norm_c).clamp(0, 31)
    pos_h16 = (code.to(torch.int16) << 7).view(torch.float16).float()
    return sgn * pos_h16 * E2M3_DEQ_SCALE


def quant_refs(k_f16: torch.Tensor, v_f16: torch.Tensor, H128: torch.Tensor, sk: int, sq: int, sv: int):
    dev = k_f16.device
    T = k_f16.shape[0]
    lut4 = torch.tensor(V4_POLY_POS, dtype=torch.float32, device=dev)
    bnd4 = torch.tensor(C_BND4_POS, dtype=torch.float32, device=dev)

    k6 = torch.empty((T, HKV, HD), dtype=torch.float32, device=dev)
    kq = torch.empty((T, HKV, HD), dtype=torch.float32, device=dev)
    v4 = torch.empty((T, HKV, HD), dtype=torch.float32, device=dev)
    v2 = torch.empty((T, HKV, HD), dtype=torch.float32, device=dev)

    for h in range(HKV):
        s_k = rademacher128_vec(sk, h, dev)
        s_qjl = rademacher128_vec(sq, h, dev)
        s_v = rademacher128_vec(sv, h, dev)

        xk = k_f16[:, h].float()
        k_rms = torch.sqrt(xk.pow(2).mean(dim=-1, keepdim=True)).half().float()
        inv_k = torch.where(k_rms > 1e-12, 1.0 / k_rms.clamp(min=1e-12), torch.zeros_like(k_rms))
        yk = (xk * s_k[None, :]) @ H128
        zk = yk * inv_k
        k6_rot = quant_deq_k6_e2m3_ref(zk) * k_rms
        k6[:, h] = (k6_rot @ H128) * s_k[None, :]

        z1 = torch.where(yk < 0, -1.0, 1.0)
        r_rot = yk - (C_LM1 * k_rms) * z1
        k_res_sc = (torch.sqrt(r_rot.pow(2).sum(dim=-1, keepdim=True)) * C_QJL_FAC).half().float()
        p_rot = (r_rot * s_qjl[None, :]) @ H128
        z_qjl = torch.where(p_rot < 0, -1.0, 1.0)
        kq_rot = (C_LM1 * k_rms) * z1 + ((z_qjl @ H128) * s_qjl[None, :]) * k_res_sc
        kq[:, h] = (kq_rot @ H128) * s_k[None, :]

        xv = v_f16[:, h].float()
        v_rms = torch.sqrt(xv.pow(2).mean(dim=-1, keepdim=True)).half().float()
        inv_v = torch.where(v_rms > 1e-12, 1.0 / v_rms.clamp(min=1e-12), torch.zeros_like(v_rms))
        uv = (xv * s_v[None, :]) @ H128
        zv = uv * inv_v
        v4_rot = torch.where(zv < 0, -lut4[torch.bucketize(zv.abs(), bnd4, right=True)], lut4[torch.bucketize(zv.abs(), bnd4, right=True)]) * v_rms
        v4[:, h] = (v4_rot @ H128) * s_v[None, :]
        v2_mag = torch.where(zv.abs() >= C_V2_BND, C_V2_HI, C_V2_LO)
        v2_rot = torch.where(zv < 0, -v2_mag, v2_mag) * v_rms
        v2[:, h] = (v2_rot @ H128) * s_v[None, :]

    return k6, kq, v4, v2


def build_sheared_rel(rel_dense: torch.Tensor, cu_q: list[int], seqlens: list[int], E: int = E_REL) -> torch.Tensor:
    T_tot = cu_q[-1]
    E_pad = E + 256
    out = torch.zeros((T_tot + 128, HQ, E_pad), dtype=torch.float16, device=rel_dense.device)
    for b, sl in enumerate(seqlens):
        qs, qe = cu_q[b], cu_q[b + 1]
        ql = qe - qs
        past = sl - ql
        for t in range(ql):
            pos = past + t
            te = min(((t // 128) + 1) * 128, ql)
            rbase = ((past + te + 127) // 128) * 128 - E_pad
            for col in range(max(0, pos - E + 1), pos + 1):
                dist = pos - col
                out[qs + t, :, col - rbase] = rel_dense[qs + t, :, dist]
    return out


def run_all_tests() -> None:
    torch.manual_seed(99)
    dev = torch.device("cuda:0")
    ext = load_attn_rel_ts_qjl2_ext(verbose=True)
    H128 = make_h128(dev)
    sk, sq, sv = layer_seeds("model.layers.5.self_attn", 0, 0)
    scale = 1.0 / math.sqrt(HD)
    sinks_cfg, recent_cfg = 32, 64

    for page in (16, 64, 192):
        B = 2
        seqlens = [437, 371]
        total_tok = sum(seqlens)
        max_blks = max((sl + page - 1) // page for sl in seqlens)
        num_blocks = B * max_blks + 6
        total_sub_h = num_blocks * (page // PT) * HKV

        kv_cache = torch.zeros((num_blocks, 2, page, HKV, HALF_B), dtype=torch.uint8, device=dev)
        kc, vc = kv_cache[:, 0], kv_cache[:, 1]
        n_sink, n_rec, n_cold = 64, 128, 256
        n_tot = n_sink + n_rec + n_cold
        host_k6v4 = ext.alloc_mapped_pinned_u8(total_sub_h * SUB_BYTES, 0)
        hot_k6v4 = torch.empty((n_tot, SUB_BYTES), dtype=torch.uint8, device=dev)
        hot_map = torch.full((total_sub_h,), -1, dtype=torch.int32, device=dev)
        hot_owner = torch.full((n_tot,), -1, dtype=torch.int32, device=dev)
        hot_sig = torch.zeros((n_tot,), dtype=torch.int64, device=dev)
        hot_ref = torch.zeros((n_tot,), dtype=torch.int32, device=dev)
        hot_cursors = torch.zeros((8,), dtype=torch.int32, device=dev)
        hot_stats = torch.zeros((2,), dtype=torch.int64, device=dev)

        perm = torch.randperm(num_blocks, dtype=torch.int32, device=dev)
        bt = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
        slots_l, pos_l, tsl_l = [], [], []
        cb = 0
        for b, sl in enumerate(seqlens):
            nb = (sl + page - 1) // page
            blks = perm[cb : cb + nb]
            cb += nb
            bt[b, :nb] = blks
            for p in range(sl):
                slots_l.append(int(blks[p // page].item()) * page + (p % page))
                pos_l.append(p)
                tsl_l.append(sl)

        slots_t = torch.tensor(slots_l, dtype=torch.int64, device=dev)
        pos_t = torch.tensor(pos_l, dtype=torch.int64, device=dev)
        tsl_t = torch.tensor(tsl_l, dtype=torch.int32, device=dev)

        k_in = (0.45 * torch.randn(total_tok, HKV, HD, dtype=torch.float16, device=dev)).contiguous()
        v_in = (0.45 * torch.randn(total_tok, HKV, HD, dtype=torch.float16, device=dev)).contiguous()
        k_in[:, :, 3] *= 5.0
        v_in[:, :, 7] *= 5.0

        ext.ts_qjl2_scatter_write(
            k_in, v_in, kc, vc, slots_t, pos_t, tsl_t,
            host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
            sinks_cfg, recent_cfg, n_sink, n_rec, sk, sq, sv,
        )
        k6_ref, kq_ref, v4_ref, v2_ref = quant_refs(k_in, v_in, H128, sk, sq, sv)
        off_b = [0, seqlens[0]]

        # 1. WMMA Prefill test (O(L)-staged HBM2 K6V4 via Python wrapper & 21-arg C++ fallback!)
        q_pf = (0.4 * torch.randn(total_tok, HQ, HD, dtype=torch.float16, device=dev)).contiguous()
        r_pf = (0.3 * torch.randn(total_tok, HQ, D_REL, dtype=torch.float16, device=dev)).contiguous()
        rel_proj = (0.2 * torch.randn(D_REL, E_REL, dtype=torch.float16, device=dev)).contiguous()
        gate_pf = (0.5 * torch.randn(total_tok, HQ * HD, dtype=torch.float16, device=dev)).contiguous()
        sinks_pf = (0.5 * torch.randn(total_tok, HQ, dtype=torch.float16, device=dev)).contiguous()
        out_pf = torch.empty((total_tok, HQ, HD), dtype=torch.float16, device=dev)
        out_pf_py = torch.empty((total_tok, HQ, HD), dtype=torch.float16, device=dev)
        cu_pf = torch.tensor([0, seqlens[0], total_tok], dtype=torch.int32, device=dev)
        sl_t = torch.tensor(seqlens, dtype=torch.int32, device=dev)
        pool_tup = (
            host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
            hot_ref, hot_cursors, hot_stats, n_sink, n_rec, n_cold,
        )

        ext.attn_rel_ts_qjl2_pf_wmma_forward(
            q_pf, r_pf, rel_proj, kc, vc, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
            gate_pf, sinks_pf, out_pf, bt, sl_t, cu_pf, max(seqlens), total_tok, scale, sk, sv,
        )
        rel_ts_qjl2_prefill_wmma_cuda(
            q_pf, r_pf, rel_proj, kc, vc, gate_pf, sinks_pf, out_pf_py,
            block_table=bt, cache_seqlens=sl_t, cu_seqlens_q=cu_pf,
            max_query_len=max(seqlens), num_actual_tokens=total_tok,
            softmax_scale=scale, pool=pool_tup, seed_k=sk, seed_v=sv,
        )
        assert torch.equal(out_pf, out_pf_py), f"WMMA prefill C++ fallback vs Python staged mismatch (page={page})"
        pf_err = 0.0
        for b, sl in enumerate(seqlens):
            s0 = off_b[b]
            qb = q_pf[s0 : s0 + sl].float()
            rb = (r_pf[s0 : s0 + sl].float() @ rel_proj.float())  # [sl, HQ, E_REL]
            kb = k6_ref[s0 : s0 + sl].repeat_interleave(G, dim=1)  # [sl, HQ, HD]
            vb = v4_ref[s0 : s0 + sl].repeat_interleave(G, dim=1)
            scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
            idx_q = torch.arange(sl, device=dev)[:, None]
            idx_k = torch.arange(sl, device=dev)[None, :]
            dist = idx_q - idx_k
            mask = dist < 0
            rel_b = torch.zeros((HQ, sl, sl), dtype=torch.float32, device=dev)
            valid_d = (dist >= 0) & (dist < E_REL)
            qq, kk = valid_d.nonzero(as_tuple=True)
            rel_b[:, qq, kk] = rb[qq, :, dist[qq, kk]].t()
            scores = (scores + rel_b).masked_fill(mask[None, :, :], float("-inf"))
            lse = torch.logsumexp(scores, dim=-1)  # [HQ, sl]
            o = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), vb)
            ss = torch.sigmoid(lse.t() - sinks_pf[s0 : s0 + sl].float())[:, :, None]
            gg = torch.sigmoid(gate_pf[s0 : s0 + sl].view(sl, HQ, HD).float())
            o_ref = o * ss * gg
            pf_err = max(pf_err, (out_pf[s0 : s0 + sl].float() - o_ref).abs().max().item())
        assert pf_err < 3e-3, f"WMMA prefill err={pf_err} (page={page})"

        # 2. Decode / Verify across top_frac in (0.125, 0.25), Q in (1, 4, 8), S in (1, 4)
        max_pages = 256
        p_sc = torch.empty((B * HKV, max_pages), dtype=torch.float32, device=dev)
        p_sl = torch.empty((B * HKV, max_pages), dtype=torch.int32, device=dev)
        p_mp = torch.empty((B * HKV, max_pages), dtype=torch.int32, device=dev)
        dec_err = 0.0
        for tf in (0.125, 0.25):
            for Q in (1, 4, 8):
                for S in (1, 4):
                    Tq = B * Q
                    cu_q = [0, Q, 2 * Q]
                    cu_q_t = torch.tensor(cu_q, dtype=torch.int32, device=dev)
                    qd = (0.4 * torch.randn(Tq, HQ, HD, dtype=torch.float16, device=dev)).contiguous()
                    rel_d = (0.3 * torch.randn(Tq, HQ, E_REL, dtype=torch.float16, device=dev)).contiguous()
                    rel_sh = build_sheared_rel(rel_d, cu_q, seqlens)
                    gd = (0.5 * torch.randn(Tq, HQ * HD, dtype=torch.float16, device=dev)).contiguous()
                    sd = (0.5 * torch.randn(Tq, HQ, dtype=torch.float16, device=dev)).contiguous()
                    od = torch.empty_like(qd)
                    op = torch.empty((Tq * HQ * S, HD), dtype=torch.float32, device=dev)
                    mlp = torch.empty((Tq * HQ * S, 2), dtype=torch.float32, device=dev)

                    ext.attn_rel_ts_qjl2_dec_forward(
                        qd, kc, vc, rel_sh, gd, sd, od, bt, sl_t, cu_q_t, op, mlp,
                        p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
                        hot_ref, hot_cursors, hot_stats, Q, Tq, scale, S,
                        sinks_cfg, recent_cfg, tf, n_sink, n_rec, n_cold, sk, sq, sv,
                    )
                    ps_cpu = p_sl.cpu()
                    for b, sl in enumerate(seqlens):
                        n_pg = (sl + PT - 1) // PT
                        s0 = off_b[b]
                        past = sl - Q
                        for h in range(HKV):
                            sel_mask = (ps_cpu[b * HKV + h, :n_pg] >= 0).to(dev)
                            p_sink = sinks_cfg // PT
                            p_rec = max(p_sink, (sl - recent_cfg) // PT)
                            n_cand = max(0, p_rec - p_sink)
                            exp_mid = max(1, math.ceil(tf * n_cand)) if n_cand > 0 else 0
                            assert int(sel_mask[p_sink:p_rec].sum().item()) == exp_mid
                            tok_sel = sel_mask.repeat_interleave(PT)[:sl]
                            kb = torch.where(tok_sel[:, None], k6_ref[s0 : s0 + sl, h], kq_ref[s0 : s0 + sl, h])
                            vb = torch.where(tok_sel[:, None], v4_ref[s0 : s0 + sl, h], v2_ref[s0 : s0 + sl, h])
                            for qi in range(Q):
                                pos = past + qi
                                L = pos + 1
                                for g in range(G):
                                    head = h * G + g
                                    logits = (qd[b * Q + qi, head].float() @ kb[:L].T) * scale
                                    dist = pos - torch.arange(L, device=dev)
                                    m_rel = dist < E_REL
                                    logits[m_rel] += rel_d[b * Q + qi, head, dist[m_rel]].float()
                                    lse = torch.logsumexp(logits, dim=-1)
                                    o = torch.softmax(logits, dim=-1) @ vb[:L]
                                    ss = torch.sigmoid(lse - sd[b * Q + qi, head].float())
                                    gg = torch.sigmoid(gd[b * Q + qi, head * HD : (head + 1) * HD].float())
                                    o_ref = o * ss * gg
                                    dec_err = max(dec_err, (od[b * Q + qi, head].float() - o_ref).abs().max().item())
        assert dec_err < 2e-3, f"Decode err={dec_err} (page={page})"

        # 3. DFly2-KV ctx attn test (Q=1 & Q=8, S=1 & S=4)
        dfly_err = 0.0
        for Q in (1, 8):
            for S in (1, 4):
                Tq = B * Q
                qd = (0.4 * torch.randn(Tq, HQ, HD, dtype=torch.float16, device=dev)).contiguous()
                rel_all = (0.3 * torch.randn(Tq, HQ, E_REL, dtype=torch.float16, device=dev)).contiguous()
                anc = torch.tensor([sl - 1 for sl in seqlens], dtype=torch.int32, device=dev)
                od = torch.empty_like(qd)
                lse_d = torch.empty((Tq, HQ), dtype=torch.float32, device=dev)
                op = torch.empty((Tq * HQ * S, HD), dtype=torch.float32, device=dev)
                mlp = torch.empty((Tq * HQ * S, 2), dtype=torch.float32, device=dev)
                ext.dfly2_ts_qjl2_ctx_attn_forward(
                    qd, kc, vc, rel_all, od, lse_d, bt, sl_t, anc, op, mlp,
                    p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
                    hot_ref, hot_cursors, None, Q, 0, scale, S,
                    sinks_cfg, recent_cfg, 0.125, n_sink, n_rec, n_cold, sk, sq, sv,
                )
                ps_cpu = p_sl.cpu()
                for b, sl in enumerate(seqlens):
                    n_pg = (sl + PT - 1) // PT
                    s0 = off_b[b]
                    for h in range(HKV):
                        sel_mask = (ps_cpu[b * HKV + h, :n_pg] >= 0).to(dev)
                        tok_sel = sel_mask.repeat_interleave(PT)[:sl]
                        kb = torch.where(tok_sel[:, None], k6_ref[s0 : s0 + sl, h], kq_ref[s0 : s0 + sl, h])
                        vb = torch.where(tok_sel[:, None], v4_ref[s0 : s0 + sl, h], v2_ref[s0 : s0 + sl, h])
                        for qi in range(Q):
                            pos = (sl - 1) + (0 if Q == 1 else qi)
                            for g in range(G):
                                head = h * G + g
                                logits = (qd[b * Q + qi, head].float() @ kb[:sl].T) * scale
                                dist = pos - torch.arange(sl, device=dev)
                                valid = dist >= 0
                                m_rel = valid & (dist < E_REL)
                                logits[m_rel] += rel_all[b * Q + qi, head, dist[m_rel]].float()
                                logits = logits.masked_fill(~valid, float("-inf"))
                                lse = torch.logsumexp(logits, dim=-1)
                                o = torch.softmax(logits, dim=-1) @ vb[:sl]
                                dfly_err = max(dfly_err, (od[b * Q + qi, head].float() - o).abs().max().item())
                                dfly_err = max(dfly_err, abs(lse_d[b * Q + qi, head].item() - lse.item()))
        assert dfly_err < 2e-3, f"DFly2 err={dfly_err} (page={page})"

        # Re-check staged WMMA prefill with mixed hot-cache hits + host misses (after decode warmed hot_k6v4!)
        out_pf_warm = torch.empty_like(out_pf)
        rel_ts_qjl2_prefill_wmma_cuda(
            q_pf, r_pf, rel_proj, kc, vc, gate_pf, sinks_pf, out_pf_warm,
            block_table=bt, cache_seqlens=sl_t, cu_seqlens_q=cu_pf,
            max_query_len=max(seqlens), num_actual_tokens=total_tok,
            softmax_scale=scale, pool=pool_tup, seed_k=sk, seed_v=sv,
        )
        assert torch.equal(out_pf, out_pf_warm), f"Mixed hot+host staged WMMA prefill mismatch (page={page})"
        print(f"  PASS Inkling TS-QJL2(K6V4) page={page:3d}: pf_wmma={pf_err:.4f}, dec={dec_err:.4f}, dfly2={dfly_err:.4f}")

    # 4. Repeat-step 100% GPU Hot-Cache Hit Rate + FULL CUDA Graph bitwise identical!
    hot_stats.zero_()
    cu_q_t = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)
    qd = (0.4 * torch.randn(2, HQ, HD, dtype=torch.float16, device=dev)).contiguous()
    rel_d = (0.3 * torch.randn(2, HQ, E_REL, dtype=torch.float16, device=dev)).contiguous()
    rel_sh = build_sheared_rel(rel_d, [0, 1, 2], seqlens)
    gd = (0.5 * torch.randn(2, HQ * HD, dtype=torch.float16, device=dev)).contiguous()
    sd = (0.5 * torch.randn(2, HQ, dtype=torch.float16, device=dev)).contiguous()
    oe = torch.empty_like(qd)
    og = torch.empty_like(qd)
    op = torch.empty((2 * HQ * 4, HD), dtype=torch.float32, device=dev)
    mlp = torch.empty((2 * HQ * 4, 2), dtype=torch.float32, device=dev)
    # Warm once then measure repeat step
    ext.attn_rel_ts_qjl2_dec_forward(
        qd, kc, vc, rel_sh, gd, sd, oe, bt, sl_t, cu_q_t, op, mlp,
        p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, None, 1, 2, scale, 4,
        sinks_cfg, recent_cfg, 0.125, n_sink, n_rec, n_cold, sk, sq, sv,
    )
    hot_stats.zero_()
    ext.attn_rel_ts_qjl2_dec_forward(
        qd, kc, vc, rel_sh, gd, sd, oe, bt, sl_t, cu_q_t, op, mlp,
        p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, hot_stats, 1, 2, scale, 4,
        sinks_cfg, recent_cfg, 0.125, n_sink, n_rec, n_cold, sk, sq, sv,
    )
    torch.cuda.synchronize()
    hh, mm = hot_stats.tolist()
    assert hh > 0 and mm == 0, f"Expected 100% hot hit on repeat step, got hits={hh}, misses={mm}"
    print(f"  PASS Inkling TS-QJL2 Hot-Cache reuse: hits={hh}, misses={mm} (100.0% hit rate!)")

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.attn_rel_ts_qjl2_dec_forward(
            qd, kc, vc, rel_sh, gd, sd, og, bt, sl_t, cu_q_t, op, mlp,
            p_sc, p_sl, p_mp, host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig,
            hot_ref, hot_cursors, None, 1, 2, scale, 4,
            sinks_cfg, recent_cfg, 0.125, n_sink, n_rec, n_cold, sk, sq, sv,
        )
    og.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(oe, og), "CUDA graph replay mismatch!"
    print("  PASS Inkling TS-QJL2 FULL CUDA Graph capture & replay bitwise identical!")

    # 4B. Stress test deadlock-free 8-warp batched parallel PCIe miss fetch (B=4 sharing prefix blocks, >16 misses/CTA)
    import os as _os
    if "INKLING_TS_HOT_MB" not in _os.environ:
        assert ts_qjl2_hot_mb_cfg() == 384.0, f"Expected default 384 MiB, got {ts_qjl2_hot_mb_cfg()}"
    B_s, page_s = 4, 64
    shared_blks, uniq_blks = 4, 5  # 256 shared prefix tokens + 320 unique tokens = 576 tok/req (36 sub-pages)
    sl_s = (shared_blks + uniq_blks) * page_s
    n_blks_s = shared_blks + B_s * uniq_blks
    t_sub_h_s = n_blks_s * (page_s // PT) * HKV
    kv_s = torch.zeros((n_blks_s, 2, page_s, HKV, HALF_B), dtype=torch.uint8, device=dev)
    kc_s, vc_s = kv_s[:, 0], kv_s[:, 1]
    hk_s = ext.alloc_mapped_pinned_u8(t_sub_h_s * SUB_BYTES, 0)
    n_h_s = 2048
    gk_s = torch.empty((n_h_s, SUB_BYTES), dtype=torch.uint8, device=dev)
    hm_s = torch.full((t_sub_h_s,), -1, dtype=torch.int32, device=dev)
    ho_s = torch.full((n_h_s,), -1, dtype=torch.int32, device=dev)
    hs_s = torch.zeros((n_h_s,), dtype=torch.int64, device=dev)
    hr_s = torch.zeros((n_h_s,), dtype=torch.int32, device=dev)
    hc_s = torch.zeros((8,), dtype=torch.int32, device=dev)
    hst_s = torch.zeros((2,), dtype=torch.int64, device=dev)

    k_all_s = (0.45 * torch.randn(n_blks_s * page_s, HKV, HD, dtype=torch.float16, device=dev)).contiguous()
    v_all_s = (0.45 * torch.randn(n_blks_s * page_s, HKV, HD, dtype=torch.float16, device=dev)).contiguous()
    slots_s = torch.arange(n_blks_s * page_s, dtype=torch.int64, device=dev)
    pos_s = slots_s.clone()
    tsl_s = torch.full((n_blks_s * page_s,), sl_s, dtype=torch.int32, device=dev)
    ext.ts_qjl2_scatter_write(
        k_all_s, v_all_s, kc_s, vc_s, slots_s, pos_s, tsl_s,
        hk_s, gk_s, hm_s, ho_s, hs_s, hr_s, hc_s,
        64, 128, 256, 512, sk, sq, sv,
    )
    bt_s = torch.empty((B_s, shared_blks + uniq_blks), dtype=torch.int32, device=dev)
    for bi in range(B_s):
        bt_s[bi, :shared_blks] = torch.arange(shared_blks, dtype=torch.int32, device=dev)
        u0 = shared_blks + bi * uniq_blks
        bt_s[bi, shared_blks:] = torch.arange(u0, u0 + uniq_blks, dtype=torch.int32, device=dev)

    q_s = (0.4 * torch.randn(B_s, HQ, HD, dtype=torch.float16, device=dev)).contiguous()
    rel_ds = (0.3 * torch.randn(B_s, HQ, E_REL, dtype=torch.float16, device=dev)).contiguous()
    cu_s = list(range(B_s + 1))
    rel_sh_s = build_sheared_rel(rel_ds, cu_s, [sl_s] * B_s)
    g_s = (0.5 * torch.randn(B_s, HQ * HD, dtype=torch.float16, device=dev)).contiguous()
    s_s = (0.5 * torch.randn(B_s, HQ, dtype=torch.float16, device=dev)).contiguous()
    o_cold = torch.empty_like(q_s)
    o_warm = torch.empty_like(q_s)
    op_s = torch.empty((B_s * HQ * 4, HD), dtype=torch.float32, device=dev)
    mlp_s = torch.empty((B_s * HQ * 4, 2), dtype=torch.float32, device=dev)
    psc_s = torch.empty((B_s * HKV, 128), dtype=torch.float32, device=dev)
    psl_s = torch.empty((B_s * HKV, 128), dtype=torch.int32, device=dev)
    pmp_s = torch.empty((B_s * HKV, 128), dtype=torch.int32, device=dev)
    sl_ts = torch.full((B_s,), sl_s, dtype=torch.int32, device=dev)
    cu_ts = torch.tensor(cu_s, dtype=torch.int32, device=dev)

    # Step 1: 100% cold batched parallel PCIe miss fetch with shared prefix contention across B=4 CTAs!
    ext.attn_rel_ts_qjl2_dec_forward(
        q_s, kc_s, vc_s, rel_sh_s, g_s, s_s, o_cold, bt_s, sl_ts, cu_ts, op_s, mlp_s,
        psc_s, psl_s, pmp_s, hk_s, gk_s, hm_s, ho_s, hs_s, hr_s, hc_s, hst_s,
        1, B_s, scale, 4, 64, 128, 0.25, 256, 512, n_h_s - 768, sk, sq, sv,
    )
    torch.cuda.synchronize()
    hh0, mm0 = hst_s.tolist()
    assert mm0 >= B_s * HKV * 12, f"Expected substantial cold misses, got hits={hh0}, misses={mm0}"

    # Step 2: 100% warm hit repeat step -> must be bitwise identical to Step 1!
    hst_s.zero_()
    ext.attn_rel_ts_qjl2_dec_forward(
        q_s, kc_s, vc_s, rel_sh_s, g_s, s_s, o_warm, bt_s, sl_ts, cu_ts, op_s, mlp_s,
        psc_s, psl_s, pmp_s, hk_s, gk_s, hm_s, ho_s, hs_s, hr_s, hc_s, hst_s,
        1, B_s, scale, 4, 64, 128, 0.25, 256, 512, n_h_s - 768, sk, sq, sv,
    )
    torch.cuda.synchronize()
    hh1, mm1 = hst_s.tolist()
    assert hh1 > 0 and mm1 == 0, f"Expected 100% warm hit after batched fetch, got hits={hh1}, misses={mm1}"
    assert torch.equal(o_cold, o_warm), "Batched parallel PCIe fetch output mismatch vs warm hit!"
    print(f"  PASS Inkling TS-QJL2 8-warp batched shared-prefix miss fetch: cold_misses={mm0}, warm_hits={hh1} (bitwise identical!)")

    # 5. Kernel microbench at L=8064 (page=192 -> 42 blocks/seq), top_frac=0.125, warm hot-cache!
    print("\n--- Inkling TS-QJL2(K6V4) Kernel Microbench (L=8064, page=192, top_frac=0.125) ---")
    L_mb, page_mb = 8064, 192
    blks_per = L_mb // page_mb
    for B_mb in (1, 8, 16):
        n_blks = B_mb * blks_per
        t_sub_h = n_blks * (page_mb // PT) * HKV
        kv_mb = torch.randint(0, 256, (n_blks, 2, page_mb, HKV, HALF_B), dtype=torch.uint8, device=dev)
        kv_flat = kv_mb.view(n_blks, 2 * page_mb * HKV * HALF_B)
        valid_meta = torch.tensor([1.0, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float16, device=dev).view(torch.uint8)
        kv_flat[:, page_mb * 128 : page_mb * 160] = valid_meta.view(1, 1, 16).expand(n_blks, page_mb * HKV, 16).reshape(n_blks, page_mb * 32)
        kc_mb, vc_mb = kv_mb[:, 0], kv_mb[:, 1]
        bt_mb = torch.arange(n_blks, dtype=torch.int32, device=dev).view(B_mb, blks_per)
        hk_mb = ext.alloc_mapped_pinned_u8(t_sub_h * SUB_BYTES, 0)
        hk_mb.zero_()
        n_h = max(4096, B_mb * 256)
        gk_mb = torch.empty((n_h, SUB_BYTES), dtype=torch.uint8, device=dev)
        hm_mb = torch.full((t_sub_h,), -1, dtype=torch.int32, device=dev)
        ho_mb = torch.full((n_h,), -1, dtype=torch.int32, device=dev)
        hs_mb = torch.zeros((n_h,), dtype=torch.int64, device=dev)
        hr_mb = torch.zeros((n_h,), dtype=torch.int32, device=dev)
        hc_mb = torch.zeros((8,), dtype=torch.int32, device=dev)
        hst_mb = torch.zeros((2,), dtype=torch.int64, device=dev)
        psc_mb = torch.empty((B_mb * HKV, 1024), dtype=torch.float32, device=dev)
        psl_mb = torch.empty((B_mb * HKV, 1024), dtype=torch.int32, device=dev)
        pmp_mb = torch.empty((B_mb * HKV, 1024), dtype=torch.int32, device=dev)
        sl_mb = torch.full((B_mb,), L_mb, dtype=torch.int32, device=dev)

        for Q_mb in (1, 8):
            Tq = B_mb * Q_mb
            cu_mb = torch.arange(0, Tq + 1, Q_mb, dtype=torch.int32, device=dev)
            q_mb = torch.randn(Tq, HQ, HD, dtype=torch.float16, device=dev)
            rel_mb = torch.zeros((Tq + 128, HQ, E_REL + 256), dtype=torch.float16, device=dev)
            g_mb = torch.randn(Tq, HQ * HD, dtype=torch.float16, device=dev)
            s_mb = torch.randn(Tq, HQ, dtype=torch.float16, device=dev)
            o_mb = torch.empty_like(q_mb)
            S_mb = max(1, min(32, (64 if Q_mb == 1 else 32) // B_mb))
            op_mb = torch.empty((Tq * HQ * S_mb, HD), dtype=torch.float32, device=dev)
            mlp_mb = torch.empty((Tq * HQ * S_mb, 2), dtype=torch.float32, device=dev)
            for _ in range(5):
                ext.attn_rel_ts_qjl2_dec_forward(
                    q_mb, kc_mb, vc_mb, rel_mb, g_mb, s_mb, o_mb, bt_mb, sl_mb, cu_mb, op_mb, mlp_mb,
                    psc_mb, psl_mb, pmp_mb, hk_mb, gk_mb, hm_mb, ho_mb, hs_mb, hr_mb, hc_mb, None,
                    Q_mb, Tq, scale, S_mb, 64, 256, 0.125, 256, 1024, n_h - 1280, sk, sq, sv,
                )
            hst_mb.zero_()
            torch.cuda.synchronize()
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s_ev.record()
            for _ in range(40):
                ext.attn_rel_ts_qjl2_dec_forward(
                    q_mb, kc_mb, vc_mb, rel_mb, g_mb, s_mb, o_mb, bt_mb, sl_mb, cu_mb, op_mb, mlp_mb,
                    psc_mb, psl_mb, pmp_mb, hk_mb, gk_mb, hm_mb, ho_mb, hs_mb, hr_mb, hc_mb, hst_mb,
                    Q_mb, Tq, scale, S_mb, 64, 256, 0.125, 256, 1024, n_h - 1280, sk, sq, sv,
                )
            e_ev.record()
            torch.cuda.synchronize()
            us = s_ev.elapsed_time(e_ev) * 1000.0 / 40.0
            hh, mm = hst_mb.tolist()
            hr = 100.0 * hh / max(1, hh + mm)
            print(f"  Inkling TS-QJL2 B={B_mb:2d} Q={Q_mb} S={S_mb:2d} L={L_mb}: {us:6.1f} us  (hot_hit={hr:.1f}%, miss={mm})")

    # 6. O(L)-staged WMMA prefill microbench at L=8064 (cold host_k6v4 over PCIe!)
    print("\n--- Inkling TS-QJL2(K6V4) O(L)-Staged WMMA Prefill Microbench (L=8064, page=192, cold host_k6v4) ---")
    for B_pf in (1, 2):
        n_blks = B_pf * blks_per
        t_sub_h = n_blks * (page_mb // PT) * HKV
        kv_pf = torch.zeros((n_blks, 2, page_mb, HKV, HALF_B), dtype=torch.uint8, device=dev)
        kc_pf, vc_pf = kv_pf[:, 0], kv_pf[:, 1]
        bt_pf = torch.arange(n_blks, dtype=torch.int32, device=dev).view(B_pf, blks_per)
        hk_pf = ext.alloc_mapped_pinned_u8(t_sub_h * SUB_BYTES, 0)
        hk_pf.zero_()
        gk_pf = torch.empty((128, SUB_BYTES), dtype=torch.uint8, device=dev)
        hm_pf = torch.full((t_sub_h,), -1, dtype=torch.int32, device=dev)
        ho_pf = torch.full((128,), -1, dtype=torch.int32, device=dev)
        hs_pf = torch.zeros((128,), dtype=torch.int64, device=dev)
        hr_pf = torch.zeros((128,), dtype=torch.int32, device=dev)
        hc_pf = torch.zeros((8,), dtype=torch.int32, device=dev)
        hst_pf = torch.zeros((2,), dtype=torch.int64, device=dev)
        pool_pf = (hk_pf, gk_pf, hm_pf, ho_pf, hs_pf, hr_pf, hc_pf, hst_pf, 32, 32, 64)
        T_pf = B_pf * L_mb
        q_pfb = torch.randn(T_pf, HQ, HD, dtype=torch.float16, device=dev)
        r_pfb = torch.randn(T_pf, HQ, D_REL, dtype=torch.float16, device=dev)
        rp_pfb = torch.randn(D_REL, E_REL, dtype=torch.float16, device=dev)
        g_pfb = torch.randn(T_pf, HQ * HD, dtype=torch.float16, device=dev)
        s_pfb = torch.randn(T_pf, HQ, dtype=torch.float16, device=dev)
        o_pfb = torch.empty_like(q_pfb)
        sl_pfb = torch.full((B_pf,), L_mb, dtype=torch.int32, device=dev)
        cu_pfb = torch.arange(0, T_pf + 1, L_mb, dtype=torch.int32, device=dev)
        for _ in range(3):
            rel_ts_qjl2_prefill_wmma_cuda(
                q_pfb, r_pfb, rp_pfb, kc_pf, vc_pf, g_pfb, s_pfb, o_pfb,
                block_table=bt_pf, cache_seqlens=sl_pfb, cu_seqlens_q=cu_pfb,
                max_query_len=L_mb, num_actual_tokens=T_pf, softmax_scale=scale,
                pool=pool_pf, seed_k=sk, seed_v=sv,
            )
        torch.cuda.synchronize()
        s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(10):
            rel_ts_qjl2_prefill_wmma_cuda(
                q_pfb, r_pfb, rp_pfb, kc_pf, vc_pf, g_pfb, s_pfb, o_pfb,
                block_table=bt_pf, cache_seqlens=sl_pfb, cu_seqlens_q=cu_pfb,
                max_query_len=L_mb, num_actual_tokens=T_pf, softmax_scale=scale,
                pool=pool_pf, seed_k=sk, seed_v=sv,
            )
        e_ev.record()
        torch.cuda.synchronize()
        ms = s_ev.elapsed_time(e_ev) / 10.0
        print(f"  Inkling TS-QJL2 Prefill B={B_pf} L={L_mb}: {ms:6.2f} ms ({T_pf / (ms * 1e-3):,.0f} tok/s)")


if __name__ == "__main__":
    run_all_tests()
