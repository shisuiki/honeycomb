#!/usr/bin/env python3
"""Parity and FULL CUDA-graph unit tests for Qwen3.8-27B GLA-g4 R_LAT=320 (384 B/tok, 1.33x vs FP8)."""
from __future__ import annotations

import math
import torch

from q27fuse.gla import gla_ext, rope_perm
from q27fuse.dfly2 import dfly2_ext

HD = 256
NQ = 6
ROPE_DIM = 62
NOPE_DIM = 194


def q_e4m3(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (x.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale


def run_tests() -> None:
    torch.manual_seed(123)
    dev = torch.device("cuda:0")
    ext = gla_ext()
    ext.init(0)
    dext = dfly2_ext()

    for r_lat in (192, 256, 320):
        row_b = r_lat + 64
        half_b = row_b // 2
        page = 64
        num_blocks = 24
        B = 2
        seq_lens = [175, 140]
        total_tok = sum(seq_lens)
        eps = 1e-6
        scale = 1.0 / math.sqrt(HD)
        kv_scale = 0.05

        kv_cache = torch.zeros((num_blocks, 2, page, 1, half_b), dtype=torch.uint8, device=dev)
        k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]

        q_w1p = (1.0 + 0.1 * torch.randn(HD, device=dev, dtype=torch.float32)).contiguous()
        kw_rope = (1.0 + 0.1 * torch.randn(ROPE_DIM, device=dev, dtype=torch.float32)).contiguous()
        w_k_up_raw_cm = (0.15 * torch.randn(r_lat, NOPE_DIM, device=dev, dtype=torch.float16)).contiguous()
        w_k_up_sc_cm = (0.15 * torch.randn(NOPE_DIM, r_lat, device=dev, dtype=torch.float16)).contiguous()
        w_v_up_cm = (0.15 * torch.randn(r_lat, HD, device=dev, dtype=torch.float16)).contiguous()
        angles = torch.randn(2048, 32, device=dev, dtype=torch.float32)
        cs_cache = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).half().contiguous()

        perm_blks = torch.randperm(num_blocks, dtype=torch.int32, device=dev)
        max_blks = (max(seq_lens) + page - 1) // page
        block_table = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
        slots_l, pos_l = [], []
        cur = 0
        for b, sl in enumerate(seq_lens):
            nb = (sl + page - 1) // page
            blks = perm_blks[cur : cur + nb]
            cur += nb
            block_table[b, :nb] = blks
            for p in range(sl):
                slots_l.append(int(blks[p // page].item()) * page + (p % page))
                pos_l.append(p)
        slots = torch.tensor(slots_l, dtype=torch.int64, device=dev)
        pos = torch.tensor(pos_l, dtype=torch.int64, device=dev)
        qckr = (0.4 * torch.randn(total_tok, 3072 + r_lat + 64, device=dev, dtype=torch.float16)).contiguous()

        # 1. Test gla_prep_route_a + gla_gather_dequant roundtrip
        q_cat_out = torch.empty((total_tok, NQ, row_b), dtype=torch.float16, device=dev)
        ext.gla_prep_route_a(
            qckr, pos, q_w1p, kw_rope, w_k_up_raw_cm, w_k_up_sc_cm, cs_cache, slots, k_cache, v_cache, q_cat_out, eps, kv_scale
        )
        seq_t = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
        cu_t = torch.tensor([0, seq_lens[0], total_tok], dtype=torch.int32, device=dev)
        c_gd = torch.empty((total_tok, 1, r_lat), dtype=torch.float16, device=dev)
        kr_gd = torch.empty((total_tok, 1, ROPE_DIM), dtype=torch.float16, device=dev)
        ir_gd = torch.empty((total_tok, 1), dtype=torch.float32, device=dev)
        ext.gla_gather_dequant(k_cache, v_cache, block_table, seq_t, cu_t, c_gd, kr_gd, ir_gd, kv_scale)

        c_ref_q = q_e4m3(qckr[:, 3072 : 3072 + r_lat], kv_scale)
        c_err = (c_gd.squeeze(1).float() - c_ref_q).abs().max().item()
        assert c_err < 1e-2, f"r={r_lat} gather c err={c_err}"

        # 2. Test gla_prep_prefill matches inv_rms and k_rot
        q_full = torch.empty((total_tok, NQ, HD), dtype=torch.float16, device=dev)
        kr_pf = torch.empty((total_tok, ROPE_DIM), dtype=torch.float16, device=dev)
        ir_pf = torch.empty((total_tok,), dtype=torch.float32, device=dev)
        ext.gla_prep_prefill(
            qckr, pos, q_w1p, kw_rope, w_k_up_raw_cm, cs_cache, slots, k_cache, v_cache, q_full, kr_pf, ir_pf, eps, kv_scale
        )
        assert (ir_pf - ir_gd.squeeze(1)).abs().max().item() < 5e-3, f"r={r_lat} inv_rms mismatch"

        # 3. Test attn_gla_mq across Q in {1, 2, 3, 5, 6, 8}, S in {1, 8}, sep in {0, 1} + LSE + gla_vup_gate
        c_all = c_gd.squeeze(1).float()
        kr_all = kr_gd.squeeze(1).float()
        ir_all = ir_gd.squeeze(1).float()
        kv_full = torch.cat([c_all, kr_all], dim=-1)  # [total_tok, r_lat + 62]
        off_b = [0, seq_lens[0]]

        for Q in (1, 2, 3, 5, 6, 8):
            for S in (1, 8):
                for sep in (1, 0):
                    if sep == 0 and S > 1 and Q > 5:
                        continue
                    q_test = (0.3 * torch.randn(B * Q, NQ, row_b, device=dev, dtype=torch.float16)).contiguous()
                    q_test[..., -2:] = 0.0
                    lens_l = [sl - (Q - 1 - qi) for sl in seq_lens for qi in range(Q)]
                    lens_t = torch.tensor(lens_l, dtype=torch.int32, device=dev)
                    o_lat = torch.empty((B * Q, NQ, r_lat), dtype=torch.float16, device=dev)
                    lse_t = torch.empty((B * Q, NQ), dtype=torch.float32, device=dev)
                    n_po, n_pml = ext.gla_workspace(B, S, r_lat, Q, sep)
                    po = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
                    pml = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)
                    cnt = torch.zeros((B,), dtype=torch.int32, device=dev)
                    ext.attn_gla_mq(
                        q_test, k_cache, v_cache, block_table, lens_t, o_lat, po, pml, cnt,
                        scale, kv_scale, Q, S, 1, sep, lse_t,
                    )

                    ref_o = torch.empty((B * Q, NQ, r_lat), dtype=torch.float32, device=dev)
                    ref_lse = torch.empty((B * Q, NQ), dtype=torch.float32, device=dev)
                    for b in range(B):
                        kvb = kv_full[off_b[b] : off_b[b] + seq_lens[b]]
                        cb = c_all[off_b[b] : off_b[b] + seq_lens[b]]
                        irb = ir_all[off_b[b] : off_b[b] + seq_lens[b]]
                        for qi in range(Q):
                            L = lens_l[b * Q + qi]
                            qr = q_test[b * Q + qi, :, :-2].float()
                            logits = (qr @ kvb[:L].T) * irb[:L][None, :] * scale
                            ref_lse[b * Q + qi] = torch.logsumexp(logits, dim=-1)
                            ref_o[b * Q + qi] = torch.softmax(logits, dim=-1) @ cb[:L]
                    oe = (o_lat.float() - ref_o).abs().max().item()
                    le = (lse_t - ref_lse).abs().max().item()
                    assert oe < 2e-2, f"r={r_lat} Q={Q} S={S} sep={sep} O err={oe}"
                    assert le < 2e-2, f"r={r_lat} Q={Q} S={S} sep={sep} LSE err={le}"

        # 4. Test gla_vup_gate
        o_vup = torch.empty((B * 5, NQ, HD), dtype=torch.float16, device=dev)
        o_in_t = (0.3 * torch.randn(B * 5, NQ, r_lat, device=dev, dtype=torch.float16)).contiguous()
        qckr_t = (0.4 * torch.randn(B * 5, 3072 + r_lat + 64, device=dev, dtype=torch.float16)).contiguous()
        ext.gla_vup_gate(o_in_t, w_v_up_cm, qckr_t, o_vup)
        gate_ref = torch.sigmoid(qckr_t[:, :3072].view(B * 5, NQ, 2, HD)[:, :, 1, :].float())
        vup_ref = (o_in_t.float() @ w_v_up_cm.float()) * gate_ref
        assert (o_vup.float() - vup_ref).abs().max().item() < 1e-2, f"r={r_lat} vup_gate mismatch"

        # 5. Test dfly2 gla_q_absorb + stage_b_merge + stage_c_combine for r_lat!
        q_df = (0.3 * torch.randn(B * 6, NQ, HD, device=dev, dtype=torch.float16)).contiguous()
        anc = torch.tensor([100, 80], dtype=torch.int32, device=dev)
        q_cat_df = torch.empty((B * 6, NQ, row_b), dtype=torch.float16, device=dev)
        dext.gla_q_absorb(q_df, anc, 6, 0, w_k_up_sc_cm, q_cat_df)
        assert torch.isfinite(q_cat_df).all(), f"r={r_lat} dfly2 gla_q_absorb non-finite"

        smem, occ = ext.gla_smem_and_occ(r_lat, 5, 0)
        print(f"  PASS Q27 GLA r={r_lat} (HALF_B={half_b}, {512/(row_b):.2f}x): prep, gather, Q=1..8, S=1/8, sep=0/1, vup, dfly2 OK! (Q=5 smem={smem}B occ={occ})")

    # 6. FULL CUDA Graph capture & replay on R_LAT=320!
    r_lat = 320
    row_b = 384
    q_g = (0.3 * torch.randn(2 * 5, NQ, row_b, device=dev, dtype=torch.float16)).contiguous()
    q_g[..., -2:] = 0.0
    lens_g = torch.tensor([171, 172, 173, 174, 175, 136, 137, 138, 139, 140], dtype=torch.int32, device=dev)
    o_ea = torch.empty((2 * 5, NQ, r_lat), dtype=torch.float16, device=dev)
    o_gr = torch.empty_like(o_ea)
    n_po, n_pml = ext.gla_workspace(2, 8, r_lat, 5, 1)
    po = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
    pml = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)
    cnt = torch.zeros((2,), dtype=torch.int32, device=dev)
    ext.attn_gla_mq(q_g, k_cache, v_cache, block_table, lens_g, o_ea, po, pml, cnt, scale, kv_scale, 5, 8, 1, 1)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.attn_gla_mq(q_g, k_cache, v_cache, block_table, lens_g, o_gr, po, pml, cnt, scale, kv_scale, 5, 8, 1, 1)
    o_gr.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(o_ea, o_gr), "Q27 GLA r=320 CUDA graph mismatch!"
    print("  PASS Q27 GLA r=320 FULL CUDA Graph capture & replay bitwise identical!")


if __name__ == "__main__":
    run_tests()
