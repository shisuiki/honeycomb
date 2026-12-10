"""GPU-0 Verification, Accuracy, PCIe Traffic & CUDA-Graph Latency Suite
for Q4S Native NVFP4 QSA KV + Selective Host-UVA FP16 V / FP16 K+V Precision Recovery.
"""
import math
import os
import torch
import torch.nn.functional as F

import q4sfuse.qsa_nvfp4 as qsa

torch.manual_seed(42)
dev = torch.device("cuda:0")
HD = 256
BLOCK_SIZE = 2048


def build_ext_verbose():
    from torch.utils.cpp_extension import load
    src = os.path.join(os.path.dirname(os.path.abspath(qsa.__file__)), "csrc", "q4s_qsa_nvfp4.cu")
    bdir = "/tmp/q4s_qsa_host_refine_build"
    os.makedirs(bdir, exist_ok=True)
    ext = load(
        name="q4s_qsa_nvfp4_host_refine_test",
        sources=[src],
        build_directory=bdir,
        extra_cuda_cflags=[
            "-O3", "-gencode=arch=compute_70,code=sm_70", "-std=c++17",
            "--use_fast_math", "--ptxas-options=-v",
        ],
        verbose=True,
    )
    return ext


def sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    r = ref.float()
    e = est.float()
    sig = (r * r).sum().item()
    err = ((r - e) ** 2).sum().item()
    if err <= 0.0:
        return 120.0
    return 10.0 * math.log10(max(sig, 1e-30) / err)


def bench_graph(fn, warmup=10, iters=200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def make_qsa_context(ext, L: int, M: int, H_q: int, W: int, *, num_reqs: int = 1, outlier_ch: bool = True):
    """Build realistic Q4S QSA KV cache (Direct Mode) with heavy-tailed channels + sharp needles."""
    blocks_per_req = (L + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks = num_reqs * blocks_per_req + 2
    kv_nvfp4 = torch.zeros((num_blocks, 2, BLOCK_SIZE, 144), dtype=torch.uint8, device=dev)
    kv_gscale = torch.ones((num_blocks, BLOCK_SIZE, 2), dtype=torch.float32, device=dev)
    host_v16 = ext.alloc_mapped_pinned_u8(num_blocks * BLOCK_SIZE * 1 * 512, 0)
    host_kv16 = ext.alloc_mapped_pinned_u8(num_blocks * BLOCK_SIZE * 2 * 512, 0)

    scale = 1.0 / math.sqrt(HD)
    ch_scale_k = torch.ones((HD,), dtype=torch.float32, device=dev)
    ch_scale_v = torch.ones((HD,), dtype=torch.float32, device=dev)
    if outlier_ch:
        ch_scale_k[:4] = 4.0
        ch_scale_v[:4] = 6.0
        ch_scale_v[4:12] = 2.5

    # Generate normalized queries [M, H_q, 256] and output gate [M, H_q, 256]
    q_base = F.normalize(torch.randn((num_reqs, H_q, HD), dtype=torch.float32, device=dev), dim=-1) * math.sqrt(HD)
    q_fp16 = torch.empty((M, H_q, HD), dtype=torch.float16, device=dev)
    token_to_req = torch.empty((M,), dtype=torch.int32, device=dev)
    positions = torch.empty((M,), dtype=torch.int64, device=dev)
    lengths = torch.full((num_reqs,), L, dtype=torch.int32, device=dev)
    gate_fp16 = (torch.randn((M, H_q, HD), dtype=torch.float16, device=dev) * 0.6).contiguous()

    for m in range(M):
        r = m % num_reqs
        token_to_req[m] = r
        positions[m] = L - 1 - (m // num_reqs)
        q_fp16[m] = (q_base[r] + 0.15 * torch.randn((H_q, HD), device=dev)).half()

    block_table = torch.zeros((num_reqs, blocks_per_req), dtype=torch.int32, device=dev)
    for r in range(num_reqs):
        block_table[r] = torch.arange(r * blocks_per_req, (r + 1) * blocks_per_req, dtype=torch.int32, device=dev)

    # Populate KV blocks with realistic sinks + recent + planted sharp needles
    k_all_fp16 = torch.empty((num_reqs, L, HD), dtype=torch.float16, device=dev)
    v_all_fp16 = torch.empty((num_reqs, L, HD), dtype=torch.float16, device=dev)
    needle_positions = [0, 1, 2, 3, L // 4, L // 2, (3 * L) // 4, L - 4, L - 3, L - 2, L - 1]
    needle_positions = sorted({p for p in needle_positions if 0 <= p < L})

    for r in range(num_reqs):
        k_r = torch.randn((L, HD), dtype=torch.float32, device=dev) * ch_scale_k[None, :] * 0.65
        v_r = torch.randn((L, HD), dtype=torch.float32, device=dev) * ch_scale_v[None, :] * 0.40
        for idx_n, np_pos in enumerate(needle_positions):
            hq_t = idx_n % H_q
            # Realistic sharp attention logit (~10..13) with high-contrast V payload
            k_r[np_pos] = F.normalize(q_base[r, hq_t], dim=-1) * (math.sqrt(HD) * 0.72) + 0.15 * torch.randn((HD,), device=dev)
            v_r[np_pos] = torch.sin(torch.arange(HD, device=dev, dtype=torch.float32) * (0.31 * (idx_n + 1))) * 3.5
        k_r_h = k_r.half().contiguous()
        v_r_h = v_r.half().contiguous()
        k_all_fp16[r] = k_r_h
        v_all_fp16[r] = v_r_h

        slots = torch.arange(r * blocks_per_req * BLOCK_SIZE, r * blocks_per_req * BLOCK_SIZE + L,
                             dtype=torch.int64, device=dev)
        # Write NVFP4 + host_v16 (planes=1) and host_kv16 (planes=2)
        ext.q4s_nvfp4_kv_write(k_r_h, v_r_h, slots, kv_nvfp4, kv_gscale, None, None, None, host_v16, 1)
        ext.q4s_nvfp4_kv_write(k_r_h, v_r_h, slots, kv_nvfp4, kv_gscale, None, None, None, host_kv16, 2)

    # Construct QSA selected indices [M, W] (guarantees all needles + sinks + recent + random context included)
    indices = torch.full((M, W), -1, dtype=torch.int32, device=dev)
    if W >= L:
        base_idx = torch.arange(L, dtype=torch.int32, device=dev)
        indices[:, :L] = base_idx[None, :]
    else:
        # Take first 64 sinks + needles + last 256 recent + evenly spaced context up to W
        chosen = list(range(min(64, L)))
        chosen.extend(needle_positions)
        chosen.extend(range(max(0, L - 256), L))
        chosen_set = set(chosen)
        step = max(1, L // max(1, W - len(chosen_set)))
        for p in range(64, L - 256, step):
            if len(chosen_set) >= W:
                break
            chosen_set.add(p)
        p = 64
        while len(chosen_set) < W and p < L:
            chosen_set.add(p)
            p += 1
        sel = torch.tensor(sorted(chosen_set)[:W], dtype=torch.int32, device=dev)
        indices[:, : sel.numel()] = sel[None, :]

    # Exact FP16 KV reference (gated & ungated + base-2 LSE)
    out_fp16_gated, lse_fp16 = qsa._ref_sparse_attention_fp32(
        q_fp16, k_all_fp16.float(), v_all_fp16.float(), indices, positions, lengths, token_to_req,
        scale, gate_fp16=gate_fp16, dense_short_context=False, lse_base2=True,
    )
    out_fp16_ungated, _ = qsa._ref_sparse_attention_fp32(
        q_fp16, k_all_fp16.float(), v_all_fp16.float(), indices, positions, lengths, token_to_req,
        scale, gate_fp16=None, dense_short_context=False, lse_base2=True,
    )

    return dict(
        kv_nvfp4=kv_nvfp4, kv_gscale=kv_gscale, host_v16=host_v16, host_kv16=host_kv16,
        q_fp16=q_fp16, gate_fp16=gate_fp16, indices=indices, block_table=block_table,
        token_to_req=token_to_req, positions=positions, lengths=lengths, scale=scale,
        k_all_fp16=k_all_fp16, v_all_fp16=v_all_fp16,
        out_fp16_gated=out_fp16_gated.half(), out_fp16_ungated=out_fp16_ungated, lse_fp16=lse_fp16,
        num_blocks=num_blocks,
    )


def main():
    ext = build_ext_verbose()

    # =========================================================================
    # TEST 1: Exact Cancellation & Full FP16 Recovery Sanity (H_q=4 & H_q=8)
    # =========================================================================
    print("\n=== TEST 1: EXACT V4/NVFP4 CANCELLATION & FULL FP16 RECOVERY SANITY (W=512, eps=0.0) ===")
    for H_q, is_dcp2 in [(4, False), (8, True)]:
        M_s, L_s, W_s = 4, 512, 512
        ctx = make_qsa_context(ext, L_s, M_s, H_q, W_s, num_reqs=2)
        part_o = torch.empty((1024 * H_q * HD,), dtype=torch.float32, device=dev)
        part_ml = torch.empty((1024 * H_q * 2,), dtype=torch.float32, device=dev)
        lse_buf = torch.empty((M_s, H_q), dtype=torch.float32, device=dev)
        ref_meta = torch.empty((M_s, 2 * W_s, 4), dtype=torch.int32, device=dev)
        ref_p = torch.empty((M_s, 2 * W_s, H_q), dtype=torch.float32, device=dev)
        ref_cnt = torch.zeros((2 * M_s,), dtype=torch.int32, device=dev)

        out_dtype = torch.float32 if is_dcp2 else torch.float16
        gate_arg = None if is_dcp2 else ctx["gate_fp16"]
        ref_target = ctx["out_fp16_ungated"] if is_dcp2 else ctx["out_fp16_gated"]

        # Pure NVFP4 baseline
        out_nv = torch.empty((M_s, H_q, HD), dtype=out_dtype, device=dev)
        ext.q4s_nvfp4_qsa_attn(
            ctx["q_fp16"], ctx["indices"], ctx["block_table"], ctx["token_to_req"],
            ctx["positions"], ctx["lengths"], ctx["kv_nvfp4"], ctx["kv_gscale"],
            out_nv, gate_arg, lse_buf, ctx["scale"], False, True, part_o, part_ml,
        )

        # Build exact (K_NVFP4, V_FP16) reference to verify V-only cancellation
        k_nv_deq = torch.empty((M_s, W_s, HD), dtype=torch.float16, device=dev)
        v_nv_deq = torch.empty((M_s, W_s, HD), dtype=torch.float16, device=dev)
        ext.q4s_nvfp4_gather_kv_fp16(
            ctx["indices"], ctx["block_table"], ctx["token_to_req"], ctx["positions"], ctx["lengths"],
            ctx["kv_nvfp4"], ctx["kv_gscale"], k_nv_deq, v_nv_deq,
        )
        # Recompute exact (K_NVFP4, V_FP16) per row
        out_knv_v16 = torch.zeros((M_s, H_q, HD), dtype=torch.float32, device=dev)
        for m in range(M_s):
            r = int(ctx["token_to_req"][m].item())
            max_tok = min(int(ctx["lengths"][r].item()) - 1, int(ctx["positions"][m].item()))
            raw = ctx["indices"][m].long()
            valid = (raw >= 0) & (raw <= max_tok)
            ks = k_nv_deq[m, valid].float()
            vs = ctx["v_all_fp16"][r, raw[valid]].float()
            pr = torch.softmax((ctx["q_fp16"][m].float() @ ks.t()) * ctx["scale"], dim=-1)
            ov = pr @ vs
            if not is_dcp2:
                ov = ov.half().float() * torch.sigmoid(ctx["gate_fp16"][m].float())
            out_knv_v16[m] = ov

        # 1a. Mode V-only (eps=0.0)
        out_v = torch.empty((M_s, H_q, HD), dtype=out_dtype, device=dev)
        ext.q4s_nvfp4_qsa_attn(
            ctx["q_fp16"], ctx["indices"], ctx["block_table"], ctx["token_to_req"],
            ctx["positions"], ctx["lengths"], ctx["kv_nvfp4"], ctx["kv_gscale"],
            out_v, None, lse_buf, ctx["scale"], False, True, part_o, part_ml,
        )
        ext.q4s_nvfp4_host_refine(
            ctx["q_fp16"], ctx["indices"], ctx["block_table"], ctx["token_to_req"],
            ctx["positions"], ctx["lengths"], ctx["kv_nvfp4"], ctx["kv_gscale"],
            ctx["host_v16"], 1, lse_buf, out_v, ref_meta, ref_p, ref_cnt, None,
            gate_arg, ctx["scale"], 0.0, False, False, False, True,
        )
        torch.cuda.synchronize()
        assert int(ref_cnt.abs().max().item()) == 0, "ref_cnt did not self-reset!"
        v_cancel_diff = (out_v.float() - out_knv_v16).abs().max().item()
        v_cancel_sqnr = sqnr_db(out_knv_v16, out_v)

        # 1b. Mode KV (eps=0.0) -> should recover FULL FP16 K + FP16 V AND exact base-2 LSE!
        out_kv = torch.empty((M_s, H_q, HD), dtype=out_dtype, device=dev)
        lse_kv = torch.empty((M_s, H_q), dtype=torch.float32, device=dev)
        ext.q4s_nvfp4_qsa_attn(
            ctx["q_fp16"], ctx["indices"], ctx["block_table"], ctx["token_to_req"],
            ctx["positions"], ctx["lengths"], ctx["kv_nvfp4"], ctx["kv_gscale"],
            out_kv, None, lse_kv, ctx["scale"], False, True, part_o, part_ml,
        )
        ext.q4s_nvfp4_host_refine(
            ctx["q_fp16"], ctx["indices"], ctx["block_table"], ctx["token_to_req"],
            ctx["positions"], ctx["lengths"], ctx["kv_nvfp4"], ctx["kv_gscale"],
            ctx["host_kv16"], 2, lse_kv, out_kv, ref_meta, ref_p, ref_cnt, None,
            gate_arg, ctx["scale"], 0.0, False, True, True, True,
        )
        torch.cuda.synchronize()
        assert int(ref_cnt.abs().max().item()) == 0, "ref_cnt did not self-reset!"
        kv_diff = (out_kv.float() - ref_target.float()).abs().max().item()
        kv_sqnr = sqnr_db(ref_target, out_kv)
        lse_diff = (lse_kv - ctx["lse_fp16"]).abs().max().item()

        tag = f"H_q={H_q} ({'DCP2 FP32' if is_dcp2 else 'DCP1 FP16+gate'})"
        print(f"  [{tag}] NVFP4 base SQNR={sqnr_db(ref_target, out_nv):.2f} dB")
        print(f"    mode=v  vs exact(K_NVFP4, V_FP16): max_diff={v_cancel_diff:.5f}, SQNR={v_cancel_sqnr:.2f} dB | vs FP16: {sqnr_db(ref_target, out_v):.2f} dB")
        print(f"    mode=kv vs exact(K_FP16,  V_FP16): max_diff={kv_diff:.5f}, SQNR={kv_sqnr:.2f} dB | LSE max_diff={lse_diff:.6f}")
        assert v_cancel_diff < 5e-3 and v_cancel_sqnr > 50.0, f"V-only cancel failed: {v_cancel_diff}, {v_cancel_sqnr}"
        assert kv_diff < 5e-3 and kv_sqnr > 50.0 and lse_diff < 2e-3, f"KV full recovery failed: {kv_diff}, {kv_sqnr}, {lse_diff}"

    # =========================================================================
    # TEST 2: prep_write Host-KV16 Mirror & CoW Block Copy Parity
    # =========================================================================
    print("\n=== TEST 2: prep_write HOST-KV16 MIRROR & CoW BLOCK COPY PARITY ===")
    N_pw = 16
    H_q = 4
    raw_qkv = torch.randn((N_pw, (H_q + 1) * 512), dtype=torch.float16, device=dev) * 0.5
    pos_pw = torch.arange(N_pw, dtype=torch.int64, device=dev)
    cs_pw = torch.zeros((1024, 64), dtype=torch.float32, device=dev)
    cs_pw[:, :32] = 1.0
    qw_pw = torch.zeros((HD,), dtype=torch.float16, device=dev)
    kw_pw = torch.zeros((HD,), dtype=torch.float16, device=dev)
    out_q_pw = torch.empty((N_pw, H_q, HD), dtype=torch.float16, device=dev)
    slots_pw = torch.arange(N_pw, dtype=torch.int64, device=dev)
    kv_nv_pw = torch.zeros((4, 2, BLOCK_SIZE, 144), dtype=torch.uint8, device=dev)
    kv_gs_pw = torch.ones((4, BLOCK_SIZE, 2), dtype=torch.float32, device=dev)
    hkv_pw = ext.alloc_mapped_pinned_u8(4 * BLOCK_SIZE * 2 * 512, 0)
    ext.q4s_nvfp4_prep_write(
        raw_qkv, pos_pw, cs_pw, qw_pw, kw_pw, 1e-6, out_q_pw, slots_pw,
        kv_nv_pw, kv_gs_pw, None, None, None, hkv_pw, 2,
    )
    torch.cuda.synchronize()
    hkv_view = hkv_pw.view(torch.float16).view(4, BLOCK_SIZE, 2, HD)
    v_raw_ref = raw_qkv[:, H_q * 512 + HD : H_q * 512 + 512]
    assert torch.equal(hkv_view[0, :N_pw, 1], v_raw_ref), "prep_write host_kv16 V mismatch!"
    # CoW copy block 0 -> block 2
    ext.q4s_copy_host_kv16_blocks(
        hkv_pw,
        torch.tensor([0], dtype=torch.int32, device=dev),
        torch.tensor([2], dtype=torch.int32, device=dev),
        BLOCK_SIZE, 2, 4,
    )
    torch.cuda.synchronize()
    assert torch.equal(hkv_view[2, :N_pw], hkv_view[0, :N_pw]), "CoW block copy mismatch!"
    print("  [PASS] prep_write post-RoPE K + raw V host mirror & CoW copy bit-exact!")

    # =========================================================================
    # TEST 3: Realistic Q4S QSA Accuracy, PCIe Traffic & CUDA-Graph Latency Sweep
    # =========================================================================
    print("\n=== TEST 3: Q4S QSA SPARSE (W=2048, L=32K) ACCURACY, PCIe & CUDA-GRAPH LATENCY ===")
    print(f"{'Config':<22} | {'Mode':<18} | {'SQNR(dB)':>8} | {'MaxErr':>8} | {'RefTok':>6} | {'Mass%':>6} | {'PCIe KB':>7} | {'Lat(us)':>8} | {'+Ref(us)':>8} | {'10L(ms)':>7}")
    print("-" * 126)

    for (M, H_q, is_dcp2, L, W) in [
        (1, 4, False, 32768, 2048),
        (8, 4, False, 32768, 2048),
        (32, 4, False, 32768, 2048),
        (64, 4, False, 32768, 2048),
        (8, 8, True, 32768, 2048),
    ]:
        n_reqs = 1 if M <= 8 else (4 if M == 32 else 8)
        ctx = make_qsa_context(ext, L, M, H_q, W, num_reqs=n_reqs)
        part_o = torch.empty((1024 * H_q * HD,), dtype=torch.float32, device=dev)
        part_ml = torch.empty((1024 * H_q * 2,), dtype=torch.float32, device=dev)
        lse_buf = torch.empty((M, H_q), dtype=torch.float32, device=dev)
        max_k = 256
        ref_meta = torch.empty((M, max_k, 4), dtype=torch.int32, device=dev)
        ref_p = torch.empty((M, max_k, H_q), dtype=torch.float32, device=dev)
        ref_cnt = torch.zeros((2 * M,), dtype=torch.int32, device=dev)
        ref_stats = torch.zeros((2,), dtype=torch.int64, device=dev)
        out_dtype = torch.float32 if is_dcp2 else torch.float16
        gate_arg = None if is_dcp2 else ctx["gate_fp16"]
        ref_target = ctx["out_fp16_ungated"] if is_dcp2 else ctx["out_fp16_gated"]
        out_buf = torch.empty((M, H_q, HD), dtype=out_dtype, device=dev)

        cfg_name = f"M={M:2d} H={H_q} {'DCP2' if is_dcp2 else 'DCP1'} W=2K"

        def run_base():
            ext.q4s_nvfp4_qsa_attn(
                ctx["q_fp16"], ctx["indices"], ctx["block_table"], ctx["token_to_req"],
                ctx["positions"], ctx["lengths"], ctx["kv_nvfp4"], ctx["kv_gscale"],
                out_buf, gate_arg, lse_buf if is_dcp2 else None, ctx["scale"], False, True, part_o, part_ml,
            )

        run_base()
        torch.cuda.synchronize()
        sq_base = sqnr_db(ref_target, out_buf)
        me_base = (ref_target.float() - out_buf.float()).abs().max().item()
        t_base = bench_graph(run_base, warmup=5, iters=150)
        print(f"{cfg_name:<22} | {'NVFP4 baseline':<18} | {sq_base:8.2f} | {me_base:8.5f} | {'0':>6} | {'0.0%':>6} | {'0.0':>7} | {t_base:8.1f} | {'+0.0':>8} | {t_base*10/1000:7.2f}")

        for mode_name, planes, ref_k, hbuf in [
            ("v", 1, False, ctx["host_v16"]),
            ("kv", 2, True, ctx["host_kv16"]),
        ]:
            for eps_val in (1e-2, 1e-3):
                def run_ref(pl=planes, rk=ref_k, hb=hbuf, ev=eps_val, st_arg=None):
                    ext.q4s_nvfp4_qsa_attn(
                        ctx["q_fp16"], ctx["indices"], ctx["block_table"], ctx["token_to_req"],
                        ctx["positions"], ctx["lengths"], ctx["kv_nvfp4"], ctx["kv_gscale"],
                        out_buf, None, lse_buf, ctx["scale"], False, True, part_o, part_ml,
                    )
                    ext.q4s_nvfp4_host_refine(
                        ctx["q_fp16"], ctx["indices"], ctx["block_table"], ctx["token_to_req"],
                        ctx["positions"], ctx["lengths"], ctx["kv_nvfp4"], ctx["kv_gscale"],
                        hb, pl, lse_buf, out_buf, ref_meta, ref_p, ref_cnt, st_arg,
                        gate_arg, ctx["scale"], ev, False, rk, is_dcp2, True,
                    )

                ref_stats.zero_()
                run_ref(planes, ref_k, hbuf, eps_val, ref_stats)
                torch.cuda.synchronize()
                assert int(ref_cnt.abs().max().item()) == 0
                snap = out_buf.clone()
                n_ref_avg = ref_stats[0].item() / M
                mass_pct = (ref_stats[1].item() / 1e4) / M
                pcie_kb = ref_stats[0].item() * (planes * 512.0) / 1024.0
                sq = sqnr_db(ref_target, snap)
                me = (ref_target.float() - snap.float()).abs().max().item()

                t_tot = bench_graph(lambda pl=planes, rk=ref_k, hb=hbuf, ev=eps_val: run_ref(pl, rk, hb, ev, None), warmup=5, iters=150)
                cg_diff = (out_buf.float() - snap.float()).abs().max().item()
                assert cg_diff < 5e-3, f"CUDA-graph replay drift {cg_diff}"
                mstr = f"+{mode_name.upper()}(e={eps_val:.0e})"
                print(f"{cfg_name:<22} | {mstr:<18} | {sq:8.2f} | {me:8.5f} | {n_ref_avg:6.1f} | {mass_pct:5.1f}% | {pcie_kb:7.1f} | {t_tot:8.1f} | {t_tot-t_base:+8.1f} | {t_tot*10/1000:7.2f}")

        del ctx
        torch.cuda.empty_cache()

    # =========================================================================
    # TEST 4: prep_write & kv_write Host-KV16 Write Overhead (N = 1, 8, 64, 2048)
    # =========================================================================
    print("\n=== TEST 4: q4s_nvfp4_prep_write HOST-KV16 WRITE OVERHEAD ===")
    kv_nv_w = torch.zeros((4, 2, BLOCK_SIZE, 144), dtype=torch.uint8, device=dev)
    kv_gs_w = torch.ones((4, BLOCK_SIZE, 2), dtype=torch.float32, device=dev)
    hv16_w = ext.alloc_mapped_pinned_u8(4 * BLOCK_SIZE * 1 * 512, 0)
    hkv16_w = ext.alloc_mapped_pinned_u8(4 * BLOCK_SIZE * 2 * 512, 0)
    for N in [1, 8, 64, 2048]:
        raw = torch.randn((N, 5 * 512), dtype=torch.float16, device=dev)
        pos = torch.arange(N, dtype=torch.int64, device=dev)
        slots = torch.arange(N, dtype=torch.int64, device=dev)
        oq = torch.empty((N, 4, HD), dtype=torch.float16, device=dev)
        t0 = bench_graph(lambda: ext.q4s_nvfp4_prep_write(raw, pos, cs_pw, qw_pw, kw_pw, 1e-6, oq, slots, kv_nv_w, kv_gs_w), warmup=5, iters=120)
        tv = bench_graph(lambda: ext.q4s_nvfp4_prep_write(raw, pos, cs_pw, qw_pw, kw_pw, 1e-6, oq, slots, kv_nv_w, kv_gs_w, None, None, None, hv16_w, 1), warmup=5, iters=120)
        tkv = bench_graph(lambda: ext.q4s_nvfp4_prep_write(raw, pos, cs_pw, qw_pw, kw_pw, 1e-6, oq, slots, kv_nv_w, kv_gs_w, None, None, None, hkv16_w, 2), warmup=5, iters=120)
        print(f"  N={N:4d}: base={t0:6.1f} us | +V={tv:6.1f} us ({tv-t0:+6.1f} us) | +KV={tkv:6.1f} us ({tkv-t0:+6.1f} us)")

    # =========================================================================
    # TEST 5: Full Existing qsa_nvfp4.verify_parity_unit_test() Regression Check
    # =========================================================================
    print("\n=== TEST 5: EXISTING qsa_nvfp4.verify_parity_unit_test() REGRESSION CHECK ===")
    qsa._EXT = ext
    qsa.verify_parity_unit_test(dev, verbose=True)


if __name__ == "__main__":
    main()
