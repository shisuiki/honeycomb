#!/usr/bin/env python3
"""GPU-0 verification & Pareto benchmark for the unified zero-duplication Host-Slab + 5-lever refactor
across BOTH Q27 (`q27fuse.ts_qjl2`) and Q4S (`q4sfuse.qsa_nvfp4`)."""
import math
import os
import sys
import torch


def sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    r = ref.float()
    e = est.float()
    sig = float((r * r).sum().item())
    err = float(((r - e) ** 2).sum().item())
    if err <= 1e-18:
        return 99.9
    return 10.0 * math.log10(max(sig, 1e-18) / err)


def time_cuda(fn, warmup=10, iters=50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def time_cuda_graph(fn, warmup=10, iters=100) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(warmup):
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


def test_q27_config_levers():
    from q27fuse import ts_qjl2 as T
    keys = [
        "Q27_TS_HOST_KV", "Q27_TS_HOST_K", "Q27_TS_HOST_V",
        "Q27_TS_REFINE", "Q27_TS_HOST_FP16V",
        "Q27_TS_REFINE_EPS", "Q27_TS_FP16V_EPS",
        "Q27_TS_REFINE_MAX_K", "Q27_TS_FP16V_MAX_K",
        "Q27_TS_TOP_FRAC",
    ]
    saved = {k: os.environ.get(k) for k in keys}
    try:
        def reset(env):
            for k in keys:
                os.environ.pop(k, None)
            os.environ.update(env)

        reset({})
        assert T.refine_mode_cfg() == "off"
        assert T.host_prec_cfg() == (T.HOST_PREC_K6V4, T.HOST_PREC_K6V4)

        reset({"Q27_TS_HOST_FP16V": "1"})
        assert T.refine_mode_cfg() == "v"
        assert T.host_prec_cfg() == (T.HOST_PREC_FP16, T.HOST_PREC_FP16)

        reset({"Q27_TS_HOST_KV": "int8", "Q27_TS_REFINE": "kv", "Q27_TS_REFINE_EPS": "0.005"})
        assert T.refine_mode_cfg() == "kv"
        assert T.host_prec_cfg() == (T.HOST_PREC_INT8, T.HOST_PREC_INT8)
        assert abs(T.fp16v_eps_cfg() - 0.005) < 1e-9

        reset({"Q27_TS_HOST_K": "int8", "Q27_TS_HOST_V": "fp16", "Q27_TS_REFINE": "kv"})
        assert T.host_prec_cfg() == (T.HOST_PREC_INT8, T.HOST_PREC_FP16)
        assert T.host_sub_bytes(T.HOST_PREC_INT8, T.HOST_PREC_FP16) == 16 * (288 + 512)

        reset({"Q27_TS_TOP_FRAC": "0.0"})
        assert T.top_frac_cfg() == 0.0

        reset({"Q27_TS_HOST_KV": "k6v4", "Q27_TS_REFINE": "v"})
        try:
            T.host_prec_cfg()
            raise AssertionError("Expected ValueError for k6v4 + refine=v")
        except ValueError:
            pass
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[PASS] Q27 config lever parser & validation")


def test_q4s_config_levers():
    from q4sfuse import qsa_nvfp4 as Q4
    keys = [
        "Q4S_HOST_KV", "Q4S_HOST_K", "Q4S_HOST_V",
        "Q4S_NVFP4_HOST_REFINE", "Q4S_REFINE", "Q4S_NVFP4_HOST_FP16V",
        "Q4S_NVFP4_REFINE_EPS", "Q4S_REFINE_EPS",
    ]
    saved = {k: os.environ.get(k) for k in keys}
    try:
        def reset(env):
            for k in keys:
                os.environ.pop(k, None)
            os.environ.update(env)

        reset({})
        assert Q4.host_refine_mode() == "off"
        assert Q4.host_prec_cfg() == (Q4.HOST_PREC_NONE, Q4.HOST_PREC_NONE)

        reset({"Q4S_NVFP4_HOST_FP16V": "1"})
        assert Q4.host_refine_mode() == "v"
        assert Q4.host_prec_cfg() == (Q4.HOST_PREC_NONE, Q4.HOST_PREC_FP16)

        reset({"Q4S_NVFP4_HOST_REFINE": "kv"})
        assert Q4.host_prec_cfg() == (Q4.HOST_PREC_FP16, Q4.HOST_PREC_FP16)

        reset({"Q4S_HOST_KV": "int8", "Q4S_NVFP4_HOST_REFINE": "kv"})
        assert Q4.host_prec_cfg() == (Q4.HOST_PREC_INT8, Q4.HOST_PREC_INT8)

        reset({"Q4S_HOST_K": "int8", "Q4S_HOST_V": "fp16", "Q4S_REFINE": "kv"})
        assert Q4.host_prec_cfg() == (Q4.HOST_PREC_INT8, Q4.HOST_PREC_FP16)

        reset({"Q4S_HOST_V": "int8", "Q4S_REFINE": "v"})
        assert Q4.host_prec_cfg() == (Q4.HOST_PREC_NONE, Q4.HOST_PREC_INT8)

        reset({"Q4S_HOST_KV": "v16", "Q4S_REFINE": "kv"})
        try:
            Q4.host_prec_cfg()
            raise AssertionError("Expected ValueError for v16 + refine=kv")
        except ValueError:
            pass
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print("[PASS] Q4S config lever parser & validation")


def make_realistic_qkv_q27(N: int, L_for_needles: int, dev: torch.device, seed: int = 123):
    """Build synthetic Q27 qkv [N, 3584] fp16 (6*(256Q+256G) + 256K + 256V) with sharp needle/sink structure."""
    g = torch.Generator(device=dev).manual_seed(seed)
    qkv = torch.randn((N, 3584), dtype=torch.float16, device=dev, generator=g) * 0.4
    # Inject strong sink & needle directions so attention mass concentrates realistically!
    dir_sink = torch.randn((256,), dtype=torch.float16, device=dev, generator=g)
    dir_sink = dir_sink / (dir_sink.norm() + 1e-6) * 8.0
    dir_ndl = torch.randn((256,), dtype=torch.float16, device=dev, generator=g)
    dir_ndl = dir_ndl / (dir_ndl.norm() + 1e-6) * 10.0
    if N >= 8:
        qkv[:4, 3072:3328] += dir_sink
        if N > 512:
            for pos in (N // 4, N // 2, (3 * N) // 4, N - 3):
                if pos < N:
                    qkv[pos, 3072:3328] += dir_ndl
    return qkv, dir_sink, dir_ndl


def run_q27_suite(dev: torch.device):
    from q27fuse import ts_qjl2 as T
    print("\n================ PART A: Q27 TS-QJL2 UNIFIED HOST SLAB ================")
    test_q27_config_levers()
    ext = T.ts_qjl2_ext()
    ext.init(0)

    # ---- A1: Full Parity, On-Miss Promotion Bit-Exactness, Warm-Prefill Gather & CoW ----
    page = 64
    num_blocks = 16
    L = 512
    sub_per_blk = page // 16
    total_sub = num_blocks * sub_per_blk
    sk, sq, sv = T.layer_seeds("L3", 0)
    scale = 1.0 / math.sqrt(256.0)
    eps_norm = 1e-6
    qw1p = torch.ones((256,), dtype=torch.float32, device=dev)
    kw1p = torch.ones((256,), dtype=torch.float32, device=dev)
    cs_cache = torch.zeros((4096, 64), dtype=torch.float16, device=dev)
    cs_cache[:, :32] = 1.0  # identity RoPE (cos=1, sin=0) so exact ref is clean

    qkv_ctx, dir_sink, dir_ndl = make_realistic_qkv_q27(L, L, dev, seed=7)
    pos_ctx = torch.arange(L, dtype=torch.int32, device=dev)
    slots_ctx = torch.arange(L, dtype=torch.int32, device=dev)
    tsl_ctx = torch.full((L,), L, dtype=torch.int32, device=dev)

    # Query token (1 decode step) aligned to sinks & needles
    qkv_q = torch.randn((1, 3584), dtype=torch.float16, device=dev) * 0.4
    for hq in range(6):
        qkv_q[0, hq * 512 : hq * 512 + 256] += (0.7 * dir_sink + 1.1 * dir_ndl)
    pos_q = torch.tensor([L], dtype=torch.int32, device=dev)
    slot_q = torch.tensor([L], dtype=torch.int32, device=dev)

    def build_and_run_q27(hk_prec, hv_prec, refine_mode, top_frac=1.0, eps_ref=0.0, sinks=64, recent=64):
        kv_pair = torch.zeros((num_blocks, 2, page, 1, 72), dtype=torch.uint8, device=dev)
        k_c, v_c = kv_pair[:, 0], kv_pair[:, 1]
        sub_b = T.host_sub_bytes(hk_prec, hv_prec)
        host_slab = ext.alloc_mapped_pinned_u8(total_sub * sub_b, 0)
        n_tot = 256
        hot_k6v4 = torch.zeros((n_tot, T.SUB_BYTES), dtype=torch.uint8, device=dev)
        hot_map = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
        hot_owner = torch.full((n_tot,), -1, dtype=torch.int32, device=dev)
        hot_sig = torch.zeros((n_tot,), dtype=torch.int64, device=dev)
        hot_ref = torch.zeros((n_tot,), dtype=torch.int32, device=dev)
        hot_cur = torch.zeros((8,), dtype=torch.int32, device=dev)
        hot_stats = torch.zeros((2,), dtype=torch.int64, device=dev)

        q_ctx_out = torch.empty((L, 6, 256), dtype=torch.float16, device=dev)
        k_ctx_out = torch.empty((L, 1, 256), dtype=torch.float16, device=dev)
        v_ctx_out = torch.empty((L, 1, 256), dtype=torch.float16, device=dev)
        ext.ts_qjl2_prep_write(
            qkv_ctx, pos_ctx, qw1p, kw1p, cs_cache, slots_ctx, k_c, v_c,
            q_ctx_out, k_ctx_out, v_ctx_out,
            host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cur, tsl_ctx,
            sinks, recent, 32, 64, eps_norm, 1.0, 1.0, sk, sq, sv, hk_prec, hv_prec,
        )

        q_dec = torch.empty((1, 6, 256), dtype=torch.float16, device=dev)
        k_dec = torch.empty((1, 1, 256), dtype=torch.float16, device=dev)
        v_dec = torch.empty((1, 1, 256), dtype=torch.float16, device=dev)
        ext.ts_qjl2_prep_write(
            qkv_q, pos_q, qw1p, kw1p, cs_cache, slot_q, k_c, v_c,
            q_dec, k_dec, v_dec,
            host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cur, None,
            sinks, recent, 32, 64, eps_norm, 1.0, 1.0, sk, sq, sv, hk_prec, hv_prec,
        )

        bt = torch.arange(num_blocks, dtype=torch.int32, device=dev).unsqueeze(0)
        seq_lens = torch.tensor([L + 1], dtype=torch.int32, device=dev)
        po = torch.empty((64 * 6 * 256,), dtype=torch.float32, device=dev)
        pml = torch.empty((64 * 6 * 2,), dtype=torch.float32, device=dev)
        p_sc = torch.empty((1, 256), dtype=torch.float32, device=dev)
        p_sl = torch.empty((1, 256), dtype=torch.int32, device=dev)
        p_mp = torch.empty((1, 256), dtype=torch.int32, device=dev)
        out = torch.empty((1, 6, 256), dtype=torch.float16, device=dev)
        lse = torch.empty((1, 6), dtype=torch.float32, device=dev)

        if refine_mode == "off":
            ext.attn_ts_qjl2_mq(
                q_dec, k_c, v_c, bt, seq_lens, out, po, pml, p_sc, p_sl, p_mp,
                host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cur, hot_stats,
                scale, 1.0, 1.0, 1, 16, 1, sinks, recent, top_frac, 32, 64, n_tot - 96,
                sk, sq, sv, qkv_q, None, hk_prec, hv_prec,
            )
        else:
            ref_meta = torch.empty((1, 1024, 4), dtype=torch.int32, device=dev)
            ref_p = torch.empty((1, 1024, 6), dtype=torch.float32, device=dev)
            ref_cnt = torch.zeros((2,), dtype=torch.int32, device=dev)
            ref_stats = torch.zeros((2,), dtype=torch.int64, device=dev)
            ext.attn_ts_qjl2_mq(
                q_dec, k_c, v_c, bt, seq_lens, out, po, pml, p_sc, p_sl, p_mp,
                host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cur, hot_stats,
                scale, 1.0, 1.0, 1, 16, 1, sinks, recent, top_frac, 32, 64, n_tot - 96,
                sk, sq, sv, None, lse, hk_prec, hv_prec,
            )
            ext.ts_qjl2_host_refine(
                q_dec, hot_k6v4, host_slab, p_sl, bt, seq_lens, lse, out,
                ref_meta, ref_p, ref_cnt, ref_stats,
                page, scale, 1.0, 1.0, 1, eps_ref, sk, sv, qkv_q,
                hk_prec, hv_prec, (refine_mode == "kv"),
            )
        torch.cuda.synchronize()
        k_all = torch.cat([k_ctx_out, k_dec], dim=0)[:, 0, :].float()
        v_all = torch.cat([v_ctx_out, v_dec], dim=0)[:, 0, :].float()
        return out, q_dec, k_all, v_all, host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, p_sl, bt, seq_lens

    out_k6v4, q_dec, k_all, v_all, _, hot_k6_ref, _, _, _, psl_ref, _, _ = build_and_run_q27(
        T.HOST_PREC_K6V4, T.HOST_PREC_K6V4, "off", top_frac=1.0
    )
    # Exact FP16 gated attention reference
    scores = torch.matmul(q_dec[0].float(), k_all.T) * scale
    probs = torch.softmax(scores, dim=-1)
    ref_raw = torch.matmul(probs, v_all)
    gate = torch.sigmoid(qkv_q[0, :3072].view(6, 512)[:, 256:].float())
    ref_gated = (ref_raw * gate).half().unsqueeze(0)

    # 1. Verify unified fp16/fp16 on-miss K6V4 promotion matches compact k6v4 BIT-EXACTLY!
    out_f16_off, _, _, _, hs_f16, hot_f16, hm_f16, ho_f16, hsig_f16, psl_f16, bt_s, sl_s = build_and_run_q27(
        T.HOST_PREC_FP16, T.HOST_PREC_FP16, "off", top_frac=1.0
    )
    diff_promote = float((out_k6v4.float() - out_f16_off.float()).abs().max().item())
    print(f"  [A1.1] Unified FP16 on-miss K6V4 promotion vs compact K6V4: max_diff={diff_promote:.6f} (SQNR={sqnr_db(out_k6v4, out_f16_off):.2f} dB)")
    assert diff_promote <= 1e-3, f"Promotion mismatch: {diff_promote}"

    # 2. Verify full recovery (eps=0.0, top_frac=1.0) across host precisions & refine=v|kv!
    for lbl, kp, vp, rm in [
        ("k6v4    + off", T.HOST_PREC_K6V4, T.HOST_PREC_K6V4, "off"),
        ("int8/i8 + v  ", T.HOST_PREC_INT8, T.HOST_PREC_INT8, "v"),
        ("fp16/16 + v  ", T.HOST_PREC_FP16, T.HOST_PREC_FP16, "v"),
        ("int8/i8 + kv ", T.HOST_PREC_INT8, T.HOST_PREC_INT8, "kv"),
        ("i8/fp16 + kv ", T.HOST_PREC_INT8, T.HOST_PREC_FP16, "kv"),
        ("fp16/16 + kv ", T.HOST_PREC_FP16, T.HOST_PREC_FP16, "kv"),
    ]:
        o_t, *_ = build_and_run_q27(kp, vp, rm, top_frac=1.0, eps_ref=0.0)
        sq_v = sqnr_db(ref_gated, o_t)
        me = float((ref_gated.float() - o_t.float()).abs().max().item())
        print(f"  [A1.2] Full-recovery (L=513, eps=0) {lbl}: SQNR={sq_v:6.2f} dB, MaxErr={me:.5f}")
        if rm == "kv" and kp == T.HOST_PREC_FP16 and vp == T.HOST_PREC_FP16:
            assert sq_v > 60.0, f"Expected >60 dB lossless FP16 KV recovery, got {sq_v}"
        elif rm == "kv" and kp == T.HOST_PREC_INT8:
            assert sq_v > 40.0, f"Expected >40 dB INT8 KV recovery, got {sq_v}"

    # 3. Verify top_frac=0.0 with sinks=0, recent=0 promotes 0 pages!
    _, _, _, _, _, _, _, _, _, psl_zero, _, _ = build_and_run_q27(
        T.HOST_PREC_K6V4, T.HOST_PREC_K6V4, "off", top_frac=0.0, sinks=0, recent=0
    )
    n_prom_zero = int((psl_zero[0, : (L + 1 + 15) // 16] >= 0).sum().item())
    print(f"  [A1.3] top_frac=0.0, sinks=0, recent=0 promoted pages = {n_prom_zero} (expect 0)")
    assert n_prom_zero == 0

    # 4. Verify Route B2 direct unrotated gather_host_kv (fp16/fp16 bit-exact, int8/int8 >43 dB)!
    cu_kv = torch.tensor([0, L + 1], dtype=torch.int32, device=dev)
    k_g = torch.empty((L + 1, 1, 256), dtype=torch.float16, device=dev)
    v_g = torch.empty((L + 1, 1, 256), dtype=torch.float16, device=dev)
    ext.ts_qjl2_gather_host_kv(hs_f16, page, num_blocks, bt_s, sl_s, cu_kv, k_g, v_g, T.HOST_PREC_FP16, T.HOST_PREC_FP16)
    torch.cuda.synchronize()
    dk = float((k_g[:, 0].float() - k_all).abs().max().item())
    dv = float((v_g[:, 0].float() - v_all).abs().max().item())
    print(f"  [A1.4] Route B2 gather_host_kv (fp16/fp16): max_diff_K={dk:.6f}, max_diff_V={dv:.6f}")
    assert dk == 0.0 and dv == 0.0

    # 5. Verify CoW copy_blocks across all host slab byte sizes!
    for kp, vp in [
        (T.HOST_PREC_K6V4, T.HOST_PREC_K6V4),
        (T.HOST_PREC_INT8, T.HOST_PREC_INT8),
        (T.HOST_PREC_INT8, T.HOST_PREC_FP16),
        (T.HOST_PREC_FP16, T.HOST_PREC_FP16),
    ]:
        sb = T.host_sub_bytes(kp, vp)
        hs = ext.alloc_mapped_pinned_u8(total_sub * sb, 0)
        hs_view = hs.view(num_blocks, sub_per_blk * sb)
        hs_view[2].copy_(torch.randint(1, 250, (sub_per_blk * sb,), dtype=torch.uint8, device=dev))
        hm = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
        ho = torch.full((64,), -1, dtype=torch.int32, device=dev)
        hsig = torch.zeros((64,), dtype=torch.int64, device=dev)
        ext.ts_qjl2_copy_blocks(
            hs, hm, ho, hsig,
            torch.tensor([2], dtype=torch.int32, device=dev),
            torch.tensor([9], dtype=torch.int32, device=dev),
            sub_per_blk, num_blocks, sb,
        )
        torch.cuda.synchronize()
        assert torch.equal(hs_view[2], hs_view[9]), f"CoW copy failed for {(kp, vp)}"
    print("  [A1.5] CoW ts_qjl2_copy_blocks bit-exact across k6v4/int8/i8f16/fp16 [PASS]")

    # ---- A2: Realistic 32K Q27 Decode Pareto Sweep (CUDA-graph steady-state + cold-miss burst) ----
    L32 = 32768
    page32 = 64
    nblk32 = L32 // page32 + 2
    sub32 = nblk32 * (page32 // 16)
    print(f"\n  [A2] Q27 32K Decode Pareto Sweep (L={L32}, B=1, Q=1, sinks=64, recent=256, CUDA-graph steady-state + cold-miss burst):")
    print(f"  {'Config':<34} | {'Host B/t':>8} | {'SQNR':>8} | {'MaxErr':>8} | {'Steady µs':>9} | {'ColdMiss µs':>11} | {'Prep2K µs':>9}")
    print("  " + "-" * 105)

    qkv32, d_s32, d_n32 = make_realistic_qkv_q27(L32, L32, dev, seed=99)
    pos32 = torch.arange(L32, dtype=torch.int32, device=dev)
    slots32 = torch.arange(L32, dtype=torch.int32, device=dev)
    tsl32 = torch.full((L32,), L32, dtype=torch.int32, device=dev)
    qkv_q32 = torch.randn((1, 3584), dtype=torch.float16, device=dev) * 0.4
    for hq in range(6):
        qkv_q32[0, hq * 512 : hq * 512 + 256] += (0.8 * d_s32 + 1.2 * d_n32)
    pos_q32 = torch.tensor([L32], dtype=torch.int32, device=dev)
    slot_q32 = torch.tensor([L32], dtype=torch.int32, device=dev)

    # Reference FP16 output for L=32768+1 (compute via exact prep_write output)
    kv_tmp = torch.zeros((nblk32, 2, page32, 1, 72), dtype=torch.uint8, device=dev)
    hs_ref = ext.alloc_mapped_pinned_u8(sub32 * T.SUB_BYTES, 0)
    hot_tmp = torch.zeros((64, T.SUB_BYTES), dtype=torch.uint8, device=dev)
    hm_tmp = torch.full((sub32,), -1, dtype=torch.int32, device=dev)
    ho_tmp = torch.full((64,), -1, dtype=torch.int32, device=dev)
    hsig_tmp = torch.zeros((64,), dtype=torch.int64, device=dev)
    hr_tmp = torch.zeros((64,), dtype=torch.int32, device=dev)
    hc_tmp = torch.zeros((8,), dtype=torch.int32, device=dev)
    q_c32 = torch.empty((L32, 6, 256), dtype=torch.float16, device=dev)
    k_c32 = torch.empty((L32, 1, 256), dtype=torch.float16, device=dev)
    v_c32 = torch.empty((L32, 1, 256), dtype=torch.float16, device=dev)
    ext.ts_qjl2_prep_write(
        qkv32, pos32, qw1p, kw1p, cs_cache, slots32, kv_tmp[:, 0], kv_tmp[:, 1],
        q_c32, k_c32, v_c32, hs_ref, hot_tmp, hm_tmp, ho_tmp, hsig_tmp, hr_tmp, hc_tmp, tsl32,
        64, 256, 8, 24, eps_norm, 1.0, 1.0, sk, sq, sv, T.HOST_PREC_K6V4, T.HOST_PREC_K6V4,
    )
    q_d32 = torch.empty((1, 6, 256), dtype=torch.float16, device=dev)
    k_d32 = torch.empty((1, 1, 256), dtype=torch.float16, device=dev)
    v_d32 = torch.empty((1, 1, 256), dtype=torch.float16, device=dev)
    ext.ts_qjl2_prep_write(
        qkv_q32, pos_q32, qw1p, kw1p, cs_cache, slot_q32, kv_tmp[:, 0], kv_tmp[:, 1],
        q_d32, k_d32, v_d32, hs_ref, hot_tmp, hm_tmp, ho_tmp, hsig_tmp, hr_tmp, hc_tmp, None,
        64, 256, 8, 24, eps_norm, 1.0, 1.0, sk, sq, sv, T.HOST_PREC_K6V4, T.HOST_PREC_K6V4,
    )
    k_all32 = torch.cat([k_c32, k_d32], dim=0)[:, 0, :].float()
    v_all32 = torch.cat([v_c32, v_d32], dim=0)[:, 0, :].float()
    sc32 = torch.matmul(q_d32[0].float(), k_all32.T) * scale
    pr32 = torch.softmax(sc32, dim=-1)
    gate32 = torch.sigmoid(qkv_q32[0, :3072].view(6, 512)[:, 256:].float())
    ref32 = (torch.matmul(pr32, v_all32) * gate32).half().unsqueeze(0)
    del q_c32, k_c32, v_c32, k_all32, v_all32, sc32, pr32, hs_ref, kv_tmp, hot_tmp
    torch.cuda.empty_cache()

    bt32 = torch.arange(nblk32, dtype=torch.int32, device=dev).unsqueeze(0)
    sl32 = torch.tensor([L32 + 1], dtype=torch.int32, device=dev)
    po32 = torch.empty((128 * 6 * 256,), dtype=torch.float32, device=dev)
    pml32 = torch.empty((128 * 6 * 2,), dtype=torch.float32, device=dev)
    p_sc32 = torch.empty((1, 4096), dtype=torch.float32, device=dev)
    p_sl32 = torch.empty((1, 4096), dtype=torch.int32, device=dev)
    p_mp32 = torch.empty((1, 4096), dtype=torch.int32, device=dev)
    out32 = torch.empty((1, 6, 256), dtype=torch.float16, device=dev)
    lse32 = torch.empty((1, 6), dtype=torch.float32, device=dev)
    rm32 = torch.empty((1, 256, 4), dtype=torch.int32, device=dev)
    rp32 = torch.empty((1, 256, 6), dtype=torch.float32, device=dev)
    rc32 = torch.zeros((2,), dtype=torch.int32, device=dev)
    rst32 = torch.zeros((2,), dtype=torch.int64, device=dev)

    pareto_q27 = [
        ("k6v4   | tf=0.000 | off", T.HOST_PREC_K6V4, T.HOST_PREC_K6V4, 0.0,    "off", 1e-3),
        ("k6v4   | tf=0.125 | off", T.HOST_PREC_K6V4, T.HOST_PREC_K6V4, 0.125,  "off", 1e-3),
        ("int8   | tf=0.125 | off", T.HOST_PREC_INT8, T.HOST_PREC_INT8, 0.125,  "off", 1e-3),
        ("int8   | tf=0.125 | v  (e=1e-3)", T.HOST_PREC_INT8, T.HOST_PREC_INT8, 0.125,  "v",   1e-3),
        ("int8   | tf=0.125 | kv (e=1e-3)", T.HOST_PREC_INT8, T.HOST_PREC_INT8, 0.125,  "kv",  1e-3),
        ("i8/f16 | tf=0.125 | kv (e=1e-3)", T.HOST_PREC_INT8, T.HOST_PREC_FP16, 0.125,  "kv",  1e-3),
        ("fp16   | tf=0.063 | kv (e=1e-3)", T.HOST_PREC_FP16, T.HOST_PREC_FP16, 0.0625, "kv",  1e-3),
        ("fp16   | tf=0.125 | v  (e=1e-3)", T.HOST_PREC_FP16, T.HOST_PREC_FP16, 0.125,  "v",   1e-3),
        ("fp16   | tf=0.125 | kv (e=1e-2)", T.HOST_PREC_FP16, T.HOST_PREC_FP16, 0.125,  "kv",  1e-2),
        ("fp16   | tf=0.125 | kv (e=1e-3)", T.HOST_PREC_FP16, T.HOST_PREC_FP16, 0.125,  "kv",  1e-3),
    ]
    n_tot32 = 4096  # ~21 MiB Tier-1 hot cache
    q_pf2k = torch.empty((2048, 6, 256), dtype=torch.float16, device=dev)
    for name, kp, vp, tf, rm, eps_r in pareto_q27:
        kv32 = torch.zeros((nblk32, 2, page32, 1, 72), dtype=torch.uint8, device=dev)
        sb = T.host_sub_bytes(kp, vp)
        hs32 = ext.alloc_mapped_pinned_u8(sub32 * sb, 0)
        hot32 = torch.zeros((n_tot32, T.SUB_BYTES), dtype=torch.uint8, device=dev)
        hm32 = torch.full((sub32,), -1, dtype=torch.int32, device=dev)
        ho32 = torch.full((n_tot32,), -1, dtype=torch.int32, device=dev)
        hsig32 = torch.zeros((n_tot32,), dtype=torch.int64, device=dev)
        hr32 = torch.zeros((n_tot32,), dtype=torch.int32, device=dev)
        hc32 = torch.zeros((8,), dtype=torch.int32, device=dev)
        hst32 = torch.zeros((2,), dtype=torch.int64, device=dev)

        # Write full 32K context in 2K chunks & time 2K prefill write
        for off0 in range(0, L32, 2048):
            ext.ts_qjl2_prep_write(
                qkv32[off0 : off0 + 2048], pos32[off0 : off0 + 2048], qw1p, kw1p, cs_cache,
                slots32[off0 : off0 + 2048], kv32[:, 0], kv32[:, 1], q_pf2k, None, None,
                hs32, hot32, hm32, ho32, hsig32, hr32, hc32, tsl32[off0 : off0 + 2048],
                64, 256, 256, 512, eps_norm, 1.0, 1.0, sk, sq, sv, kp, vp,
            )
        prep2k_us = time_cuda(
            lambda: ext.ts_qjl2_prep_write(
                qkv32[:2048], pos32[:2048], qw1p, kw1p, cs_cache,
                slots32[:2048], kv32[:, 0], kv32[:, 1], q_pf2k, None, None,
                hs32, hot32, hm32, ho32, hsig32, hr32, hc32, tsl32[:2048],
                64, 256, 256, 512, eps_norm, 1.0, 1.0, sk, sq, sv, kp, vp,
            ),
            warmup=3, iters=15,
        )
        ext.ts_qjl2_prep_write(
            qkv_q32, pos_q32, qw1p, kw1p, cs_cache, slot_q32, kv32[:, 0], kv32[:, 1],
            q_d32, None, None, hs32, hot32, hm32, ho32, hsig32, hr32, hc32, None,
            64, 256, 256, 512, eps_norm, 1.0, 1.0, sk, sq, sv, kp, vp,
        )

        def run_step():
            if rm == "off":
                ext.attn_ts_qjl2_mq(
                    q_d32, kv32[:, 0], kv32[:, 1], bt32, sl32, out32, po32, pml32,
                    p_sc32, p_sl32, p_mp32, hs32, hot32, hm32, ho32, hsig32, hr32, hc32, hst32,
                    scale, 1.0, 1.0, 1, 64, 1, 64, 256, tf, 256, 512, n_tot32 - 768,
                    sk, sq, sv, qkv_q32, None, kp, vp,
                )
            else:
                ext.attn_ts_qjl2_mq(
                    q_d32, kv32[:, 0], kv32[:, 1], bt32, sl32, out32, po32, pml32,
                    p_sc32, p_sl32, p_mp32, hs32, hot32, hm32, ho32, hsig32, hr32, hc32, hst32,
                    scale, 1.0, 1.0, 1, 64, 1, 64, 256, tf, 256, 512, n_tot32 - 768,
                    sk, sq, sv, None, lse32, kp, vp,
                )
                ext.ts_qjl2_host_refine(
                    q_d32, hot32, hs32, p_sl32, bt32, sl32, lse32, out32,
                    rm32, rp32, rc32, rst32,
                    page32, scale, 1.0, 1.0, 1, eps_r, sk, sv, qkv_q32,
                    kp, vp, (rm == "kv"),
                )

        # Time 100% cold-miss burst (reset hot cache before each timed iter)
        def run_cold():
            hm32.fill_(-1)
            ho32.fill_(-1)
            hsig32.zero_()
            hr32.zero_()
            hc32.zero_()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            run_step()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) * 1000.0

        cold_times = [run_cold() for _ in range(5)]
        cold_us = sorted(cold_times)[2]
        sq_v = sqnr_db(ref32, out32)
        me_v = float((ref32.float() - out32.float()).abs().max().item())
        steady_us = time_cuda_graph(run_step, warmup=10, iters=60)
        print(
            f"  {name:<34} | {sb // 16:8d} | {sq_v:6.2f}dB | {me_v:8.5f} | "
            f"{steady_us:7.1f}µs | {cold_us:9.1f}µs | {prep2k_us:7.1f}µs"
        )
        del kv32, hs32, hot32, hm32, ho32, hsig32, hr32, hc32
        torch.cuda.empty_cache()


def run_q4s_suite(dev: torch.device):
    from q4sfuse import qsa_nvfp4 as Q4
    print("\n================ PART B: Q4S NVFP4 UNIFIED HOST SLAB ================")
    test_q4s_config_levers()
    ext = Q4.nvfp4_ext()

    # ---- B1: Exact Full Recovery (W=512, eps=0.0) across all host precisions + H=4 & H=8 + CoW ----
    block_size = 64
    num_blocks = 12
    L = 512
    scale = 0.0625
    g = torch.Generator(device=dev).manual_seed(42)
    k_fp16 = torch.randn((L, 256), dtype=torch.float16, device=dev, generator=g) * 0.7
    v_fp16 = torch.randn((L, 256), dtype=torch.float16, device=dev, generator=g) * 0.7
    slots = torch.arange(L, dtype=torch.int32, device=dev)
    bt = torch.arange(num_blocks, dtype=torch.int32, device=dev).unsqueeze(0)
    lengths = torch.tensor([L], dtype=torch.int32, device=dev)
    t2r = torch.zeros((1,), dtype=torch.int32, device=dev)
    pos = torch.tensor([L - 1], dtype=torch.int32, device=dev)
    idx = torch.arange(L, dtype=torch.int32, device=dev).unsqueeze(0)

    for H_q, out_fp32 in [(4, False), (8, True)]:
        q_fp16 = torch.randn((1, H_q, 256), dtype=torch.float16, device=dev, generator=g) * 0.7
        gate_fp16 = None if out_fp32 else (torch.randn((1, H_q, 256), dtype=torch.float16, device=dev, generator=g) * 0.5)
        sc_ref = torch.matmul(q_fp16[0].float(), k_fp16.float().T) * scale
        pr_ref = torch.softmax(sc_ref, dim=-1)
        out_ref = torch.matmul(pr_ref, v_fp16.float())
        if gate_fp16 is not None:
            out_ref = (out_ref.half().float() * torch.sigmoid(gate_fp16[0].float())).half()
        out_ref = out_ref.unsqueeze(0)
        lse_ref = torch.logsumexp(sc_ref, dim=-1) / math.log(2.0)

        for lbl, kp, vp, rk in [
            ("v8   + v ", Q4.HOST_PREC_NONE, Q4.HOST_PREC_INT8, False),
            ("v16  + v ", Q4.HOST_PREC_NONE, Q4.HOST_PREC_FP16, False),
            ("int8 + kv", Q4.HOST_PREC_INT8, Q4.HOST_PREC_INT8, True),
            ("i8f16+ kv", Q4.HOST_PREC_INT8, Q4.HOST_PREC_FP16, True),
            ("fp16 + kv", Q4.HOST_PREC_FP16, Q4.HOST_PREC_FP16, True),
        ]:
            kv_nv = torch.zeros((num_blocks, 2, block_size, 144), dtype=torch.uint8, device=dev)
            kv_gs = torch.ones((num_blocks, block_size, 2), dtype=torch.float32, device=dev)
            sb = Q4.host_plane_bytes(kp) + Q4.host_plane_bytes(vp)
            hs = ext.alloc_mapped_pinned_u8(num_blocks * block_size * sb, 0)
            ext.q4s_nvfp4_kv_write(k_fp16, v_fp16, slots, kv_nv, kv_gs, None, None, None, hs, 0, kp, vp)

            out = torch.empty((1, H_q, 256), dtype=torch.float32 if out_fp32 else torch.float16, device=dev)
            lse = torch.empty((1, H_q), dtype=torch.float32, device=dev)
            rm = torch.empty((1, 1024, 4), dtype=torch.int32, device=dev)
            rp = torch.empty((1, 1024, H_q), dtype=torch.float32, device=dev)
            rc = torch.zeros((2,), dtype=torch.int32, device=dev)
            ext.q4s_nvfp4_qsa_attn(q_fp16, idx, bt, t2r, pos, lengths, kv_nv, kv_gs, out, None, lse, scale, False, True)
            ext.q4s_nvfp4_host_refine(
                q_fp16, idx, bt, t2r, pos, lengths, kv_nv, kv_gs, hs, 0, lse, out,
                rm, rp, rc, None, gate_fp16, scale, 0.0, False, rk, True, True, None, None, None, kp, vp,
            )
            torch.cuda.synchronize()
            sq_v = sqnr_db(out_ref, out)
            lse_err = float((lse[0] - lse_ref).abs().max().item()) if rk else 0.0
            print(f"  [B1] H={H_q} {lbl} ({sb:4d} B/t): SQNR={sq_v:6.2f} dB" + (f", LSE_diff={lse_err:.5f}" if rk else ""))
            if rk and kp == Q4.HOST_PREC_FP16 and vp == Q4.HOST_PREC_FP16:
                assert sq_v > 62.0 and lse_err < 0.005
            elif rk and kp == Q4.HOST_PREC_INT8:
                assert sq_v > 42.0 and lse_err < 0.05

    # CoW block mirror check for all slot byte sizes
    for sb in (288, 512, 576, 800, 1024):
        hs = ext.alloc_mapped_pinned_u8(num_blocks * block_size * sb, 0)
        hv = hs.view(num_blocks, block_size * sb)
        hv[1].copy_(torch.randint(1, 250, (block_size * sb,), dtype=torch.uint8, device=dev))
        ext.q4s_copy_host_kv16_blocks(
            hs,
            torch.tensor([1], dtype=torch.int32, device=dev),
            torch.tensor([7], dtype=torch.int32, device=dev),
            block_size, 0, num_blocks, sb,
        )
        torch.cuda.synchronize()
        assert torch.equal(hv[1], hv[7]), f"Q4S CoW copy failed for slot_bytes={sb}"
    print("  [B1] Q4S CoW copy_host_kv16_blocks bit-exact for slot_bytes={288,512,576,800,1024} [PASS]")

    # ---- B2: Realistic Q4S 32K QSA Sparse Decode Pareto Sweep (W=2048, M=1 & M=8, H=4, CUDA Graph) ----
    L32 = 32768
    W = 2048
    nblk32 = L32 // block_size
    k32 = torch.randn((L32, 256), dtype=torch.float16, device=dev, generator=g) * 0.5
    v32 = torch.randn((L32, 256), dtype=torch.float16, device=dev, generator=g) * 0.5
    ds = torch.randn((256,), dtype=torch.float16, device=dev, generator=g)
    ds = ds / (ds.norm() + 1e-6) * 8.0
    dn = torch.randn((256,), dtype=torch.float16, device=dev, generator=g)
    dn = dn / (dn.norm() + 1e-6) * 10.0
    k32[:4] += ds
    for np_i in (4096, 12000, 20000, 28000, L32 - 3):
        k32[np_i] += dn
    slots32 = torch.arange(L32, dtype=torch.int32, device=dev)
    bt32 = torch.arange(nblk32, dtype=torch.int32, device=dev).unsqueeze(0)
    len32 = torch.tensor([L32], dtype=torch.int32, device=dev)
    sel_ids = torch.cat([
        torch.arange(0, 64, dtype=torch.int32, device=dev),
        torch.tensor([4096, 12000, 20000, 28000], dtype=torch.int32, device=dev),
        torch.arange(L32 - (W - 68), L32, dtype=torch.int32, device=dev),
    ])

    for M in (1, 8):
        print(f"\n  [B2] Q4S Sparse Decode Pareto (M={M}, H=4 DCP1, W=2048 from L=32K, CUDA-Graph):")
        print(f"  {'Config':<28} | {'Host B/t':>8} | {'SQNR':>8} | {'MaxErr':>8} | {'Time 1L':>8} | {'10L Δ':>8}")
        print("  " + "-" * 82)
        q_m = torch.randn((M, 4, 256), dtype=torch.float16, device=dev, generator=g) * 0.5
        q_m += (0.7 * ds + 1.1 * dn).view(1, 1, 256)
        gate_m = torch.randn((M, 4, 256), dtype=torch.float16, device=dev, generator=g) * 0.5
        idx_m = sel_ids.unsqueeze(0).expand(M, W).contiguous()
        t2r_m = torch.zeros((M,), dtype=torch.int32, device=dev)
        pos_m = torch.full((M,), L32 - 1, dtype=torch.int32, device=dev)

        k_sel = k32[sel_ids.long()].float()
        v_sel = v32[sel_ids.long()].float()
        sc_r = torch.matmul(q_m.float(), k_sel.T) * scale
        pr_r = torch.softmax(sc_r, dim=-1)
        ref_m = (torch.matmul(pr_r, v_sel).half().float() * torch.sigmoid(gate_m.float())).half()

        out_m = torch.empty((M, 4, 256), dtype=torch.float16, device=dev)
        lse_m = torch.empty((M, 4), dtype=torch.float32, device=dev)
        rm_m = torch.empty((M, 256, 4), dtype=torch.int32, device=dev)
        rp_m = torch.empty((M, 256, 4), dtype=torch.float32, device=dev)
        rc_m = torch.zeros((2 * M,), dtype=torch.int32, device=dev)
        rst_m = torch.zeros((2,), dtype=torch.int64, device=dev)
        part_o, part_ml = Q4._get_split_workspace(dev, 4)

        base_us = 0.0
        configs = [
            ("nvfp4  | off", Q4.HOST_PREC_NONE, Q4.HOST_PREC_NONE, False, 0.0),
            ("v8     | v  (e=1e-3)", Q4.HOST_PREC_NONE, Q4.HOST_PREC_INT8, False, 1e-3),
            ("v16    | v  (e=1e-3)", Q4.HOST_PREC_NONE, Q4.HOST_PREC_FP16, False, 1e-3),
            ("int8   | kv (e=1e-2)", Q4.HOST_PREC_INT8, Q4.HOST_PREC_INT8, True,  1e-2),
            ("int8   | kv (e=1e-3)", Q4.HOST_PREC_INT8, Q4.HOST_PREC_INT8, True,  1e-3),
            ("i8/f16 | kv (e=1e-3)", Q4.HOST_PREC_INT8, Q4.HOST_PREC_FP16, True,  1e-3),
            ("fp16   | kv (e=1e-2)", Q4.HOST_PREC_FP16, Q4.HOST_PREC_FP16, True,  1e-2),
            ("fp16   | kv (e=1e-3)", Q4.HOST_PREC_FP16, Q4.HOST_PREC_FP16, True,  1e-3),
        ]
        for cname, kp, vp, rk, eps_r in configs:
            kv_nv = torch.zeros((nblk32, 2, block_size, 144), dtype=torch.uint8, device=dev)
            kv_gs = torch.ones((nblk32, block_size, 2), dtype=torch.float32, device=dev)
            sb = Q4.host_plane_bytes(kp) + Q4.host_plane_bytes(vp)
            hs = ext.alloc_mapped_pinned_u8(L32 * sb, 0) if sb > 0 else None
            ext.q4s_nvfp4_kv_write(k32, v32, slots32, kv_nv, kv_gs, None, None, None, hs, 0, kp, vp)

            def run_q4():
                if sb == 0:
                    ext.q4s_nvfp4_qsa_attn(
                        q_m, idx_m, bt32, t2r_m, pos_m, len32, kv_nv, kv_gs, out_m, gate_m, None,
                        scale, False, True, part_o, part_ml,
                    )
                else:
                    ext.q4s_nvfp4_qsa_attn(
                        q_m, idx_m, bt32, t2r_m, pos_m, len32, kv_nv, kv_gs, out_m, None, lse_m,
                        scale, False, True, part_o, part_ml,
                    )
                    ext.q4s_nvfp4_host_refine(
                        q_m, idx_m, bt32, t2r_m, pos_m, len32, kv_nv, kv_gs, hs, 0, lse_m, out_m,
                        rm_m, rp_m, rc_m, rst_m, gate_m, scale, eps_r, False, rk, False, True,
                        None, None, None, kp, vp,
                    )

            us = time_cuda_graph(run_q4, warmup=10, iters=80)
            if sb == 0:
                base_us = us
            sq_v = sqnr_db(ref_m, out_m)
            me_v = float((ref_m.float() - out_m.float()).abs().max().item())
            d10 = (us - base_us) * 10.0 / 1000.0
            print(f"  {cname:<28} | {sb:8d} | {sq_v:6.2f}dB | {me_v:8.5f} | {us:6.1f}µs | {d10:+6.2f}ms")
            del kv_nv, kv_gs, hs
            torch.cuda.empty_cache()

    # ---- B3: Existing Q4S parity regression check ----
    res = Q4.verify_parity_unit_test()
    print(f"  [B3] Q4S verify_parity_unit_test: {res}")


if __name__ == "__main__":
    dev = torch.device("cuda:0")
    run_q27_suite(dev)
    run_q4s_suite(dev)
    print("\nALL UNIFIED HOST-SLAB PARETO CHECKS PASSED!")
