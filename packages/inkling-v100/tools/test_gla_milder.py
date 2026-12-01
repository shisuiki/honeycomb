#!/usr/bin/env python3
"""Parity and FULL CUDA-graph unit tests for Inkling-2-Mini GLA-g4 milder ranks (r in {256, 320, 352, 384})."""
from __future__ import annotations

import math
import torch

from inkling_v100.ops.attn_rel_gla_cuda import (
    dfly2_gla_ctx_attn_cuda,
    gla_scatter_fp8_cuda,
    load_attn_rel_gla_ext,
    preallocate_gla_workspace,
    rel_gla_decode_attention_cuda,
    rel_gla_prefill_attention_cuda,
)

HQ = 6
G_SUB = 3
HD = 128


def q_e4m3_unit(x: torch.Tensor) -> torch.Tensor:
    return x.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def run_tests() -> None:
    torch.manual_seed(77)
    dev = torch.device("cuda:0")
    load_attn_rel_gla_ext(verbose=False)
    scale = HD ** -0.5
    E = 1024
    E_pad = E + 256
    page = 32
    num_blocks = 24

    for ld in (256, 320, 352, 384):
        half_b = ld // 2
        B = 2
        seq_lens = [150, 115]
        total_kv = sum(seq_lens)

        kv_cache = torch.zeros((num_blocks, 2, page, 1, half_b), dtype=torch.uint8, device=dev)
        c_lo, c_hi = kv_cache[:, 0], kv_cache[:, 1]

        perm_blks = torch.randperm(num_blocks, dtype=torch.int32, device=dev)
        max_blks = (max(seq_lens) + page - 1) // page
        bt = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
        slot_l = []
        cur = 0
        for b, sl in enumerate(seq_lens):
            nb = (sl + page - 1) // page
            blks = perm_blks[cur : cur + nb]
            cur += nb
            bt[b, :nb] = blks
            for p in range(sl):
                slot_l.append(int(blks[p // page].item()) * page + (p % page))
        slots = torch.tensor(slot_l, dtype=torch.int64, device=dev)
        c_raw = (0.3 * torch.randn(total_kv, ld, dtype=torch.float16, device=dev)).contiguous()
        gla_scatter_fp8_cuda(c_raw, c_lo, c_hi, slots)
        c_ref = q_e4m3_unit(c_raw)

        # 1. Test Prefill (full causal prefill on both sequences)
        cu_pf = torch.tensor([0, seq_lens[0], total_kv], dtype=torch.int32, device=dev)
        sl_t = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
        q_pf = (0.3 * torch.randn(2, total_kv, G_SUB, ld, dtype=torch.float16, device=dev)).contiguous()
        rel_pf = (0.1 * torch.randn(total_kv + 128, HQ, E_pad, dtype=torch.float16, device=dev)).contiguous()
        sinks_pf = (0.2 * torch.randn(total_kv, HQ, dtype=torch.float16, device=dev)).contiguous()
        o_pf = torch.empty_like(q_pf)

        rel_gla_prefill_attention_cuda(
            q_pf, c_lo, c_hi, rel_pf, sinks_pf, o_pf,
            block_table=bt, cache_seqlens=sl_t, cu_seqlens_q=cu_pf,
            max_query_len=max(seq_lens), num_actual_tokens=total_kv, softmax_scale=scale,
        )

        # FP32 reference for prefill
        ref_pf = torch.empty_like(q_pf, dtype=torch.float32)
        off_b = [0, seq_lens[0]]
        for b, sl in enumerate(seq_lens):
            cb = c_ref[off_b[b] : off_b[b] + sl]
            q0 = off_b[b]
            for qi in range(sl):
                pos = qi
                tile_end = min(((qi // 128) + 1) * 128, sl)
                rel_base = ((tile_end + 127) // 128) * 128 - E_pad
                for h in range(HQ):
                    g, sub = h // 3, h % 3
                    qrow = q_pf[g, q0 + qi, sub].float()
                    sc = (cb[: pos + 1] @ qrow) * scale
                    cols = torch.arange(pos + 1, device=dev)
                    dist = pos - cols
                    in_r = dist < E
                    rb = torch.where(in_r, rel_pf[q0 + qi, h, (cols - rel_base).clamp(0, E_pad - 1)].float(), torch.zeros_like(sc))
                    sc = sc + rb
                    lse = torch.logsumexp(sc, dim=0)
                    p = torch.softmax(sc, dim=0)
                    sg = torch.sigmoid(lse - sinks_pf[q0 + qi, h].float())
                    ref_pf[g, q0 + qi, sub] = (p @ cb[: pos + 1]) * sg
        pf_err = (o_pf.float() - ref_pf).abs().max().item()
        assert pf_err < 2e-2, f"Inkling GLA ld={ld} prefill err={pf_err}"

        # 2. Test Decode across Q in {1, 4, 8} and S in {1, 4}
        for Q in (1, 4, 8):
            for S in (1, 4):
                T_tot = B * Q
                cu_d = torch.tensor([0, Q, 2 * Q], dtype=torch.int32, device=dev)
                q_d = (0.3 * torch.randn(2, T_tot, G_SUB, ld, dtype=torch.float16, device=dev)).contiguous()
                rel_d = (0.1 * torch.randn(T_tot + 128, HQ, E_pad, dtype=torch.float16, device=dev)).contiguous()
                sinks_d = (0.2 * torch.randn(T_tot, HQ, dtype=torch.float16, device=dev)).contiguous()
                o_d = torch.empty_like(q_d)
                rel_gla_decode_attention_cuda(
                    q_d, c_lo, c_hi, rel_d, sinks_d, o_d,
                    block_table=bt, cache_seqlens=sl_t, cu_seqlens_q=cu_d,
                    max_query_len=Q, num_actual_tokens=T_tot, softmax_scale=scale, num_splits=S,
                )
                ref_d = torch.empty_like(q_d, dtype=torch.float32)
                for b, sl in enumerate(seq_lens):
                    cb = c_ref[off_b[b] : off_b[b] + sl]
                    past = sl - Q
                    q0 = b * Q
                    for qi in range(Q):
                        pos = past + qi
                        tile_end = min(((qi // 128) + 1) * 128, Q)
                        rel_base = ((past + tile_end + 127) // 128) * 128 - E_pad
                        for h in range(HQ):
                            g, sub = h // 3, h % 3
                            qrow = q_d[g, q0 + qi, sub].float()
                            sc = (cb[: pos + 1] @ qrow) * scale
                            cols = torch.arange(pos + 1, device=dev)
                            dist = pos - cols
                            in_r = dist < E
                            rb = torch.where(in_r, rel_d[q0 + qi, h, (cols - rel_base).clamp(0, E_pad - 1)].float(), torch.zeros_like(sc))
                            sc = sc + rb
                            lse = torch.logsumexp(sc, dim=0)
                            p = torch.softmax(sc, dim=0)
                            sg = torch.sigmoid(lse - sinks_d[q0 + qi, h].float())
                            ref_d[g, q0 + qi, sub] = (p @ cb[: pos + 1]) * sg
                d_err = (o_d.float() - ref_d).abs().max().item()
                assert d_err < 2e-2, f"Inkling GLA ld={ld} Q={Q} S={S} dec err={d_err}"

        # 3. Test DFly2 ctx attn for ld in (320, 352, 384)
        if ld > 256:
            BLK = 8
            T_df = B * BLK
            q_df = (0.3 * torch.randn(2, T_df, G_SUB, ld, dtype=torch.float16, device=dev)).contiguous()
            rel_df = (0.1 * torch.randn(T_df, HQ, E, dtype=torch.float16, device=dev)).contiguous()
            anc = sl_t.clone()
            for S in (1, 4):
                o_df = torch.empty_like(q_df)
                lse_df = torch.empty((T_df, HQ), dtype=torch.float32, device=dev)
                op, mlp = preallocate_gla_workspace(slots=T_df * HQ * S, device=dev, lat_dim=ld)
                dfly2_gla_ctx_attn_cuda(q_df, c_lo, c_hi, rel_df, o_df, lse_df, bt, sl_t, anc, op, mlp, scale, S)
                ref_df = torch.empty_like(q_df, dtype=torch.float32)
                ref_lse = torch.empty_like(lse_df)
                for b, sl in enumerate(seq_lens):
                    cb = c_ref[off_b[b] : off_b[b] + sl]
                    for qi in range(BLK):
                        pos = sl + qi
                        cols = torch.arange(sl, device=dev)
                        dist = pos - cols
                        in_r = (dist >= 0) & (dist < E)
                        for h in range(HQ):
                            g, sub = h // 3, h % 3
                            qrow = q_df[g, b * BLK + qi, sub].float()
                            sc = (cb @ qrow) * scale
                            rb = torch.where(in_r, rel_df[b * BLK + qi, h, dist.clamp(0, E - 1)].float(), torch.zeros_like(sc))
                            sc = sc + rb
                            lse = torch.logsumexp(sc, dim=0)
                            ref_lse[b * BLK + qi, h] = lse
                            ref_df[g, b * BLK + qi, sub] = torch.softmax(sc, dim=0) @ cb
                assert (o_df.float() - ref_df).abs().max().item() < 2e-2, f"dfly2 ld={ld} S={S} O mismatch"
                assert (lse_df - ref_lse).abs().max().item() < 2e-2, f"dfly2 ld={ld} S={S} LSE mismatch"

        print(f"  PASS Inkling GLA ld={ld} ({512/ld:.2f}x): scatter, prefill, dec Q=1/4/8 S=1/4, dfly2 OK!")

    # 4. FULL CUDA Graph capture & replay on ld=352!
    ld = 352
    half_b = ld // 2
    kv_g = torch.zeros((num_blocks, 2, page, 1, half_b), dtype=torch.uint8, device=dev)
    c_lo_g, c_hi_g = kv_g[:, 0], kv_g[:, 1]
    gla_scatter_fp8_cuda(torch.randn(total_kv, ld, dtype=torch.float16, device=dev), c_lo_g, c_hi_g, slots)
    q_g = torch.randn(2, 8, G_SUB, ld, dtype=torch.float16, device=dev).contiguous()
    rel_g = torch.randn(8 + 128, HQ, E_pad, dtype=torch.float16, device=dev).contiguous()
    sinks_g = torch.randn(8, HQ, dtype=torch.float16, device=dev).contiguous()
    cu_g = torch.tensor([0, 4, 8], dtype=torch.int32, device=dev)
    preallocate_gla_workspace(slots=8 * HQ * 4, device=dev, lat_dim=ld)
    o_ea = torch.empty_like(q_g)
    o_gr = torch.empty_like(q_g)
    rel_gla_decode_attention_cuda(q_g, c_lo_g, c_hi_g, rel_g, sinks_g, o_ea, block_table=bt, cache_seqlens=sl_t, cu_seqlens_q=cu_g, max_query_len=4, num_actual_tokens=8, softmax_scale=scale, num_splits=4)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        rel_gla_decode_attention_cuda(q_g, c_lo_g, c_hi_g, rel_g, sinks_g, o_gr, block_table=bt, cache_seqlens=sl_t, cu_seqlens_q=cu_g, max_query_len=4, num_actual_tokens=8, softmax_scale=scale, num_splits=4)
    o_gr.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(o_ea, o_gr), "Inkling GLA ld=352 CUDA graph mismatch!"
    print("  PASS Inkling GLA ld=352 FULL CUDA Graph capture & replay bitwise identical!")


if __name__ == "__main__":
    run_tests()
