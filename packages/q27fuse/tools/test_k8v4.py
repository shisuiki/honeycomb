#!/usr/bin/env python3
"""Comprehensive numerical parity, ExactVPool safety, and CUDA-graph unit tests for q27fuse K8V4."""
from __future__ import annotations

import math
import torch

from q27fuse.k8v4 import k8v4_ext

HD = 256
NQ = 6
HALF_B = 200
TILE = 32


def make_h32(dev: torch.device) -> torch.Tensor:
    H = torch.ones((1, 1), dtype=torch.float32, device=dev)
    while H.shape[0] < 32:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(32.0)).contiguous()


def q_e4m3(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (x.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale


def q_v4_ref(v: torch.Tensor, v_scale: float, use_h32: bool, H32: torch.Tensor) -> torch.Tensor:
    # v: [N, 256] fp16
    x = v.float() / v_scale
    if use_h32:
        x = (x.view(-1, 8, 32) @ H32.T).view(-1, 256)
    xg = x.view(-1, 8, 32)
    sc = (xg.abs().amax(dim=-1, keepdim=True) / 7.0).half().float()
    inv = torch.where(sc > 0, 1.0 / sc.clamp(min=1e-12), torch.zeros_like(sc))
    dq = (xg * inv).round().clamp(-7.0, 7.0) * sc
    out = dq.view(-1, 256)
    if use_h32:
        out = (out.view(-1, 8, 32) @ H32).view(-1, 256)
    return out * v_scale


def q_v_exact_ref(v: torch.Tensor, v_scale: float, use_h32: bool, H32: torch.Tensor) -> torch.Tensor:
    x = v.float() / v_scale
    if use_h32:
        x = (x.view(-1, 8, 32) @ H32.T).view(-1, 256)
    x = x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    if use_h32:
        x = (x.view(-1, 8, 32) @ H32).view(-1, 256)
    return x * v_scale


def gemma_rmsnorm_rope_ref(x: torch.Tensor, w1p: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor, eps: float):
    # x: [N, H, 256] fp16 -> returns fp16
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv * w1p[None, None, :]
    c = cs[pos, :32].float()[:, None, :]
    s = cs[pos, 32:64].float()[:, None, :]
    y1, y2 = y[..., :32], y[..., 32:64]
    y_rot = torch.cat([y1 * c - y2 * s, y2 * c + y1 * s, y[..., 64:]], dim=-1)
    return y_rot.half()


def run_all_tests() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    ext = k8v4_ext()
    ext.init(0)
    H32 = make_h32(dev)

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

    for use_h32 in (False, True):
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

            # Assign non-trivial physical block table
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
            # Inject an outlier channel in V to stress H_32 and scales
            qkv[:, 3328 + 7] *= 8.0

            q_out = torch.empty((total_tok, NQ, HD), dtype=torch.float16, device=dev)
            k_out = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
            v_out = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)

            ext.k8v4_prep_write(
                qkv, pos, q_w1p, k_w1p, cs_cache, slots, k_cache, v_cache, q_out,
                k_out, v_out, exact_map, exact_owner, exact_sig, exact_v, exact_cursors, tsl,
                sinks, recent, n_sink_slots, n_rec_slots, eps, k_scale, v_scale, use_h32,
            )

            # Verify k8v4_prep_write Q/K/V exact outputs
            q_raw = qkv[:, :3072].view(total_tok, NQ, 2, HD)[:, :, 0, :]
            k_raw = qkv[:, 3072:3328].view(total_tok, 1, HD)
            v_raw = qkv[:, 3328:3584].view(total_tok, 1, HD)
            q_ref = gemma_rmsnorm_rope_ref(q_raw, q_w1p, pos, cs_cache, eps)
            k_ref = gemma_rmsnorm_rope_ref(k_raw, k_w1p, pos, cs_cache, eps)
            assert (q_out.float() - q_ref.float()).abs().max().item() < 5e-3, "q_out mismatch!"
            assert (k_out.float() - k_ref.float()).abs().max().item() < 5e-3, "k_out mismatch!"
            assert (v_out - v_raw).abs().max().item() == 0.0, "v_out mismatch!"

            # Build exact reference K and V tensors for all tokens
            k_ref_q = q_e4m3(k_ref.squeeze(1), k_scale)
            v_ref_v4 = q_v4_ref(v_raw.squeeze(1), v_scale, use_h32, H32)
            v_ref_ex = q_v_exact_ref(v_raw.squeeze(1), v_scale, use_h32, H32)
            if use_exact:
                rec_start = ((tsl - recent) & ~31).clamp(min=0)
                is_ex = (pos < sinks) | (pos >= rec_start)
                v_ref_eff = torch.where(is_ex[:, None], v_ref_ex, v_ref_v4)
            else:
                v_ref_eff = v_ref_v4

            # Verify k8v4_gather_dequant (Route B2)
            seq_t = torch.tensor(seq_lens_list, dtype=torch.int32, device=dev)
            cu_t = torch.tensor([0, seq_lens_list[0], total_tok], dtype=torch.int32, device=dev)
            gk = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
            gv = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
            ext.k8v4_gather_dequant(
                k_cache, v_cache, block_table, seq_t, cu_t, gk, gv,
                k_scale, v_scale, use_h32, exact_map, exact_sig, exact_v,
            )
            gk_err = (gk.squeeze(1).float() - k_ref_q).abs().max().item()
            gv_err = (gv.squeeze(1).float() - v_ref_eff).abs().max().item()
            assert gk_err < 1e-2, f"gather K err={gk_err}"
            assert gv_err < 1.5e-2, f"gather V err={gv_err} (h32={use_h32}, ex={use_exact})"

            # Verify attn_k8v4_mq across Q in {1, 2, 3, 5, 6, 8} and S in {1, 8} + gate + lse!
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
                        n_po, n_pml = ext.k8v4_workspace(B, S, Q, use_h32, use_exact)
                        po = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
                        pml = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)

                        ext.attn_k8v4_mq(
                            q_test, k_cache, v_cache, block_table, lens_t, out_t, po, pml,
                            scale, k_scale, v_scale, Q, S, 1, use_h32,
                            gate_qkv, lse_t, exact_map, exact_sig, exact_v,
                        )

                        # FP32 reference
                        ref_o = torch.empty_like(q_test, dtype=torch.float32)
                        ref_lse = torch.empty((B * Q, NQ), dtype=torch.float32, device=dev)
                        off_b = [0, seq_lens_list[0]]
                        for b in range(B):
                            kb = k_ref_q[off_b[b] : off_b[b] + seq_lens_list[b]]
                            vb = v_ref_eff[off_b[b] : off_b[b] + seq_lens_list[b]]
                            for qi in range(Q):
                                L = per_row_lens[b * Q + qi]
                                qrow = q_test[b * Q + qi].float()  # [6, 256]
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
                        assert o_err < 2e-2, f"O err={o_err} (Q={Q}, S={S}, h32={use_h32}, ex={use_exact}, gate={with_gate})"
                        assert lse_err < 2e-2, f"LSE err={lse_err} (Q={Q}, S={S}, h32={use_h32}, ex={use_exact})"

            # Verify stale-signature fallback (simulates CPU KV offload reload into a physical block!)
            if use_exact:
                # Corrupt exact_sig so EVERY slot fails signature verification -> must fall back cleanly to V4!
                exact_sig.fill_(0x123456789ABCDEF0)
                gk2 = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
                gv2 = torch.empty((total_tok, 1, HD), dtype=torch.float16, device=dev)
                ext.k8v4_gather_dequant(
                    k_cache, v_cache, block_table, seq_t, cu_t, gk2, gv2,
                    k_scale, v_scale, use_h32, exact_map, exact_sig, exact_v,
                )
                fb_err = (gv2.squeeze(1).float() - v_ref_v4).abs().max().item()
                assert fb_err < 1.5e-2, f"Stale-sig fallback failed: err={fb_err}"

            print(f"  PASS Q27 K8V4 (h32={str(use_h32):5s}, exact={str(use_exact):5s}): prep, gather, Q=1..8, S=1/8, gate, LSE, fallback OK!")

    # Verify FULL CUDA graph capture & replay!
    q_g = torch.randn(2 * 5, NQ, HD, device=dev, dtype=torch.float16).contiguous()
    gate_g = torch.randn(2 * 5, 3584, device=dev, dtype=torch.float16).contiguous()
    out_eager = torch.empty_like(q_g)
    out_graph = torch.empty_like(q_g)
    lens_g = torch.tensor([191, 192, 193, 194, 195, 156, 157, 158, 159, 160], dtype=torch.int32, device=dev)
    n_po, n_pml = ext.k8v4_workspace(2, 8, 5, True, True)
    po_g = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
    pml_g = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)

    ext.attn_k8v4_mq(q_g, k_cache, v_cache, block_table, lens_g, out_eager, po_g, pml_g, scale, k_scale, v_scale, 5, 8, 1, True, gate_g, None, exact_map, exact_sig, exact_v)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.attn_k8v4_mq(q_g, k_cache, v_cache, block_table, lens_g, out_graph, po_g, pml_g, scale, k_scale, v_scale, 5, 8, 1, True, gate_g, None, exact_map, exact_sig, exact_v)
    out_graph.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_eager, out_graph), "CUDA graph replay mismatch!"
    print("  PASS Q27 K8V4 FULL CUDA Graph capture & replay bitwise identical!")

    # Verify native CPU KV offload interleaved-layer layout: [num_blocks, num_layers=4, 2, page, 1, HALF_B]
    kv_off = torch.zeros((num_blocks, 4, 2, page, 1, HALF_B), dtype=torch.uint8, device=dev)
    kc_off, vc_off = kv_off[:, 2, 0], kv_off[:, 2, 1]
    assert kc_off.stride(0) == 4 * 2 * page * HALF_B
    ext.k8v4_prep_write(
        qkv, pos, q_w1p, k_w1p, cs_cache, slots, kc_off, vc_off, q_out,
        None, None, None, None, None, None, None, None, 0, 0, 0, 0, eps, k_scale, v_scale, False,
    )
    out_off = torch.empty_like(q_g)
    ext.attn_k8v4_mq(q_g, kc_off, vc_off, block_table, lens_g, out_off, po_g, pml_g, scale, k_scale, v_scale, 5, 8, 1, False, gate_g, None, None, None, None)
    assert torch.isfinite(out_off).all(), "Native offload stride output non-finite!"
    print(f"  PASS Q27 K8V4 native CPU offload interleaved stride (s0={kc_off.stride(0)})!")


if __name__ == "__main__":
    run_all_tests()
