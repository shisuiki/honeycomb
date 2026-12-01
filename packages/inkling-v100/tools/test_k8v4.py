#!/usr/bin/env python3
"""Comprehensive numerical parity, ExactVPool safety, and CUDA-graph unit tests for Inkling K8V4."""
from __future__ import annotations

import math
import torch

from inkling_v100.ops.attn_rel_k8v4_cuda import (
    ETILE,
    HALF_B,
    load_attn_rel_k8v4_ext,
)

HD = 128
HQ = 6
HKV = 2
G = 3
D_REL = 16
E_REL = 1024


def make_h32(dev: torch.device) -> torch.Tensor:
    H = torch.ones((1, 1), dtype=torch.float32, device=dev)
    while H.shape[0] < 32:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(32.0)).contiguous()


def q_e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def q_v4_ref(v: torch.Tensor, use_h32: bool, H32: torch.Tensor) -> torch.Tensor:
    # v: [T, 2, 128]
    x = v.float()
    if use_h32:
        x = (x.view(-1, 4, 32) @ H32.T).view(v.shape)
    xg = x.view(-1, 4, 32)
    sc = (xg.abs().amax(dim=-1, keepdim=True) / 7.0).half().float()
    inv = torch.where(sc > 0, 1.0 / sc.clamp(min=1e-12), torch.zeros_like(sc))
    dq = (xg * inv).round().clamp(-7.0, 7.0) * sc
    out = dq.view(v.shape)
    if use_h32:
        out = (out.view(-1, 4, 32) @ H32).view(v.shape)
    return out


def q_v_exact_ref(v: torch.Tensor, use_h32: bool, H32: torch.Tensor) -> torch.Tensor:
    x = v.float()
    if use_h32:
        x = (x.view(-1, 4, 32) @ H32.T).view(v.shape)
    x = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    if use_h32:
        x = (x.view(-1, 4, 32) @ H32).view(v.shape)
    return x


def build_sheared_rel(r: torch.Tensor, rel_proj: torch.Tensor, cu_q: list[int], seq_lens: list[int]) -> torch.Tensor:
    # r: [T_q, 6, 16], rel_proj: [16, 1024] -> sheared rel_logits [T_q + 128, 6, 1024 + 256]
    T_q = r.shape[0]
    raw = (r.float() @ rel_proj.float()).half()  # [T_q, 6, 1024]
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
    ext = load_attn_rel_k8v4_ext()
    H32 = make_h32(dev)
    scale = 1.0 / math.sqrt(HD)

    for page in (16, 32):
        for use_h32 in (False, True):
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
                v_in[:, :, 5] *= 7.0

                ext.k8v4_scatter_write(
                    k_in, v_in, k_cache, v_cache, slots, pos, tsl,
                    em, eo, es, ev, ec, sinks, recent, n_sink_slots, n_rec_slots, use_h32,
                )

                k_ref_q = q_e4m3(k_in)
                v_ref_v4 = q_v4_ref(v_in, use_h32, H32)
                v_ref_ex = q_v_exact_ref(v_in, use_h32, H32)
                if use_exact:
                    rec_start = ((tsl - recent) & ~15).clamp(min=0)
                    is_ex = (pos < sinks) | (pos >= rec_start)
                    v_ref_eff = torch.where(is_ex[:, None, None], v_ref_ex, v_ref_v4)
                else:
                    v_ref_eff = v_ref_v4

                rel_proj = (0.15 * torch.randn(D_REL, E_REL, device=dev, dtype=torch.float16)).contiguous()
                off_b = [0, seq_lens_list[0]]

                # 1. Test WMMA Prefill (full sequence!)
                q_pf = (0.4 * torch.randn(total_tok, HQ, HD, device=dev, dtype=torch.float16)).contiguous()
                r_pf = (0.4 * torch.randn(total_tok, HQ, D_REL, device=dev, dtype=torch.float16)).contiguous()
                gate_pf = (0.5 * torch.randn(total_tok, HQ * HD, device=dev, dtype=torch.float16)).contiguous()
                sink_pf = (0.5 * torch.randn(total_tok, HQ, device=dev, dtype=torch.float16)).contiguous()
                out_pf = torch.empty((total_tok, HQ * HD), dtype=torch.float16, device=dev)
                cu_pf = torch.tensor([0, seq_lens_list[0], total_tok], dtype=torch.int32, device=dev)
                seqlens_t = torch.tensor(seq_lens_list, dtype=torch.int32, device=dev)

                ext.attn_rel_k8v4_pf_wmma_forward(
                    q_pf, r_pf, rel_proj, k_cache, v_cache, gate_pf, sink_pf, out_pf,
                    bt, seqlens_t, cu_pf, max(seq_lens_list), total_tok, scale, use_h32, em, es, ev,
                )
                # Reference check on 10 sample positions per batch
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
                assert max_pf_err < 2e-2, f"WMMA prefill err={max_pf_err} (page={page}, h32={use_h32}, ex={use_exact})"

                # 2. Test Decode / Verify (Q in {1, 4, 8}, S in {1, 4})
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

                        ext.attn_rel_k8v4_dec_forward(
                            q_dec, k_cache, v_cache, rel_sh, gate_dec, sink_dec, out_dec,
                            bt, seqlens_t, cu_dec, o_part, ml_part, Q, Tq, scale, S, use_h32, em, es, ev,
                        )
                        rel_raw_d = (r_dec.float() @ rel_proj.float())
                        max_d_err = 0.0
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
                        assert max_d_err < 2e-2, f"Dec err={max_d_err} (page={page}, Q={Q}, S={S}, h32={use_h32}, ex={use_exact})"

                # 3. Test DFly2 shared-KV ctx attn (Q=1 and Q=8, S=1 and S=4)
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
                        ext.dfly2_k8v4_ctx_attn_forward(
                            q_df, k_cache, v_cache, rel_df, out_df, lse_df, bt, seqlens_t, anc,
                            o_part, ml_part, Q, 2 if Q == 1 else 0, scale, S, use_h32, em, es, ev,
                        )
                        max_df_err = 0.0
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
                        assert max_df_err < 2e-2, f"DFly2 err={max_df_err} (Q={Q}, S={S}, h32={use_h32}, ex={use_exact})"

                print(f"  PASS Inkling K8V4 (page={page:2d}, h32={str(use_h32):5s}, exact={str(use_exact):5s}): scatter, WMMA pf, dec Q=1/4/8 S=1/4, dfly2 OK!")

    # Verify CUDA Graph capture & replay on decode!
    out_eager = torch.empty_like(out_dec)
    out_graph = torch.empty_like(out_dec)
    ext.attn_rel_k8v4_dec_forward(
        q_dec, k_cache, v_cache, rel_sh, gate_dec, sink_dec, out_eager,
        bt, seqlens_t, cu_dec, o_part, ml_part, Q, Tq, scale, 4, True, em, es, ev,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.attn_rel_k8v4_dec_forward(
            q_dec, k_cache, v_cache, rel_sh, gate_dec, sink_dec, out_graph,
            bt, seqlens_t, cu_dec, o_part, ml_part, Q, Tq, scale, 4, True, em, es, ev,
        )
    out_graph.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_graph), "CUDA graph replay mismatch!"
    print("  PASS Inkling K8V4 FULL CUDA Graph capture & replay bitwise identical!")


if __name__ == "__main__":
    run_all_tests()
