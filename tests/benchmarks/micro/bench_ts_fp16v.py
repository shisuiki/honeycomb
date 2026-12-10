"""GPU-0 Verification, Accuracy, PCIe Traffic, and CUDA-Graph Latency Benchmark
for TS-QJL2 + Selective Host-UVA FP16 V Precision-Recovery Offloading Prototype.
"""
import math
import os
import torch
import torch.nn.functional as F

import q27fuse.ts_qjl2 as ts

torch.manual_seed(42)
dev = torch.device("cuda:0")
HD = 256
NQ = 6
PT = 16
PAGE = 32
SUB_BYTES = 5376


def build_ext():
    from torch.utils.cpp_extension import load
    bdir = "/tmp/q27_ts_fp16v_build"
    os.makedirs(bdir, exist_ok=True)
    ext = load(
        name="q27_attn_ts_qjl2_mq_fp16v_test",
        sources=[ts._ts_csrc()],
        build_directory=bdir,
        extra_cuda_cflags=["-O3", "-arch=sm_70", "-std=c++17", "--use_fast_math", "--ptxas-options=-v"],
        verbose=True,
    )
    ext.init(0)
    return ext


def sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    r = ref.float()
    e = est.float()
    sig = (r * r).sum().item()
    err = ((r - e) ** 2).sum().item()
    if err <= 0.0:
        return 120.0
    return 10.0 * math.log10(max(sig, 1e-30) / err)


def bench_graph(fn, warmup=10, iters=150):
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


def make_synthetic_context(ext, L: int, B: int, Q: int, *, top_frac: float, sinks: int, recent: int,
                           hot_slots: int, needle_boost: float = 5.5, outlier_ch: bool = True):
    """Populate realistic KV cache (with channel outliers + planted needle) via ts_qjl2_prep_write."""
    blocks_per_seq = (L + PAGE - 1) // PAGE
    num_blocks = B * blocks_per_seq + 4
    total_sub = num_blocks * (PAGE // PT)

    kv_cache = torch.zeros((num_blocks, 2, PAGE, 1, 72), dtype=torch.uint8, device=dev)
    k_cache, v_cache = kv_cache[:, 0], kv_cache[:, 1]

    host_k6v4 = ext.alloc_mapped_pinned_u8(total_sub * SUB_BYTES, 0)
    host_v16 = ext.alloc_mapped_pinned_u8(total_sub * PT * HD * 2, 0)
    hot_k6v4 = torch.empty((hot_slots, SUB_BYTES), dtype=torch.uint8, device=dev)
    hot_map = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
    hot_owner = torch.full((hot_slots,), -1, dtype=torch.int32, device=dev)
    hot_sig = torch.zeros((hot_slots,), dtype=torch.int64, device=dev)
    hot_ref = torch.zeros((hot_slots,), dtype=torch.int32, device=dev)
    hot_cursors = torch.zeros((8,), dtype=torch.int32, device=dev)
    hot_stats = torch.zeros((2,), dtype=torch.int64, device=dev)

    q_norm_w1p = torch.ones((HD,), dtype=torch.float32, device=dev)
    k_norm_w1p = torch.ones((HD,), dtype=torch.float32, device=dev)
    # Identity cos/sin cache so Q/K orientations are controlled cleanly in synthetic needle tests
    cos_sin = torch.zeros((max(L + 64, 4096), 64), dtype=torch.float16, device=dev)
    cos_sin[:, :32] = 1.0

    seed_k, seed_qjl, seed_v = ts.layer_seeds("L3", 0)
    scale = 1.0 / math.sqrt(HD)

    # Channel scale pattern simulating heavy-tailed LLM V channels (e.g., Qwen3.8 outliers)
    v_ch_scale = torch.ones((HD,), dtype=torch.float32, device=dev)
    if outlier_ch:
        v_ch_scale[:4] = 6.0
        v_ch_scale[4:12] = 2.5

    # Generate Q vectors [B*Q, 6, 256] and a shared base key direction per sequence
    q_dir = F.normalize(torch.randn((B, NQ, HD), dtype=torch.float32, device=dev), dim=-1)
    qkv_dec = torch.randn((B * Q, 3584), dtype=torch.float16, device=dev) * 0.5
    # Put clean unit-ish queries in Q slots (h_q * 512 .. +256) and realistic gate in (+256..+512)
    for b in range(B):
        for qi in range(Q):
            row = b * Q + qi
            for hq in range(NQ):
                q_vec = q_dir[b, hq] * (1.0 + 0.05 * qi) + 0.08 * torch.randn((HD,), device=dev)
                qkv_dec[row, hq * 512 : hq * 512 + HD] = q_vec.half()
                qkv_dec[row, hq * 512 + HD : hq * 512 + 512] = (0.5 * torch.randn((HD,), device=dev)).half()

    # Populate KV in chunks of 2048 tokens to keep memory low even at L=131072
    k_ref_all = torch.empty((B, L, HD), dtype=torch.float16, device=dev)
    v_ref_all = torch.empty((B, L, HD), dtype=torch.float16, device=dev)
    block_table = torch.zeros((B, blocks_per_seq), dtype=torch.int32, device=dev)
    for b in range(B):
        block_table[b] = torch.arange(b * blocks_per_seq, (b + 1) * blocks_per_seq, dtype=torch.int32, device=dev)

    needle_pos = L // 2
    sink_dir = F.normalize(q_dir.mean(dim=1), dim=-1)  # [B, HD]
    # Plant realistic spiky attention targets for ALL 6 GQA heads (matching real LLM entropy:
    # each head puts ~85-98% softmax mass on sinks + recent + 2-3 sharp semantic anchors/needles!)
    anchor_offsets = [
        needle_pos,
        needle_pos + 1,
        max(sinks + 32, L // 4),
        max(sinks + 64, L // 3),
        min(L - recent - 32, (2 * L) // 3),
        min(L - recent - 64, (3 * L) // 4),
    ]

    chunk = 2048
    n_sink_slots = min(hot_slots // 8, max(16, B) * (sinks // PT)) if sinks > 0 else 0
    n_rec_slots = min(hot_slots // 4, max(16, B) * (recent // PT + 2)) if recent > 0 else 0
    n_cold_slots = max(64, hot_slots - n_sink_slots - n_rec_slots)

    for b in range(B):
        for t0 in range(0, L, chunk):
            t1 = min(L, t0 + chunk)
            nc = t1 - t0
            qkv_c = torch.zeros((nc, 3584), dtype=torch.float16, device=dev)
            k_c = torch.randn((nc, HD), dtype=torch.float32, device=dev) * 0.6
            v_c = torch.randn((nc, HD), dtype=torch.float32, device=dev) * v_ch_scale[None, :] * 0.4

            # Sinks: sharp attention anchors across heads (typical LLM attention sink behavior)
            if t0 < sinks:
                s_end = min(nc, sinks - t0)
                for si in range(s_end):
                    if si < NQ:
                        k_c[si] = q_dir[b, si] * 4.0 + 0.15 * torch.randn((HD,), device=dev)
                    else:
                        k_c[si] += sink_dir[b] * 2.5
            # Recent window: moderate recency bias
            rec_lo = max(0, L - recent)
            if t1 > rec_lo:
                r0 = max(0, rec_lo - t0)
                k_c[r0:] += sink_dir[b][None, :] * 2.0
                if t1 == L:
                    # Last 6 tokens moderately aligned per head
                    for ri in range(min(NQ, nc - r0)):
                        k_c[nc - 1 - ri] = q_dir[b, ri] * 3.6 + 0.2 * torch.randn((HD,), device=dev)
            # Planted needles/anchors in cold middle (each head gets a distinct high-signal cold needle!)
            for idx_a, ap in enumerate(anchor_offsets):
                if t0 <= ap < t1:
                    hq_target = idx_a % NQ
                    k_c[ap - t0] = q_dir[b, hq_target] * needle_boost + 0.08 * torch.randn((HD,), device=dev)
                    # High-contrast needle FP16 V payload across all 256 dims (tests FP16 V recovery!)
                    phase = 0.37 * (idx_a + 1)
                    v_c[ap - t0] = (torch.sin(torch.arange(HD, device=dev, dtype=torch.float32) * phase) * 3.5)

            qkv_c[:, 3072:3328] = k_c.half()
            qkv_c[:, 3328:3584] = v_c.half()
            pos_c = torch.arange(t0, t1, dtype=torch.int32, device=dev)
            slots_c = torch.arange(b * blocks_per_seq * PAGE + t0, b * blocks_per_seq * PAGE + t1,
                                   dtype=torch.int32, device=dev)
            q_dummy = torch.empty((nc, NQ, HD), dtype=torch.float16, device=dev)
            k_out = torch.empty((nc, 1, HD), dtype=torch.float16, device=dev)
            v_out = torch.empty((nc, 1, HD), dtype=torch.float16, device=dev)
            ext.ts_qjl2_prep_write(
                qkv_c, pos_c, q_norm_w1p, k_norm_w1p, cos_sin, slots_c,
                k_cache, v_cache, q_dummy, k_out, v_out,
                host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
                None, sinks, recent, n_sink_slots, n_rec_slots,
                1e-6, 1.0, 1.0, seed_k, seed_qjl, seed_v, host_v16,
            )
            k_ref_all[b, t0:t1] = k_out[:, 0]
            v_ref_all[b, t0:t1] = v_out[:, 0]

    # Prepare normalized/roped Q via prep_write with slot=-1 (no KV write)
    q_full = torch.empty((B * Q, NQ, HD), dtype=torch.float16, device=dev)
    neg_slots = torch.full((B * Q,), -1, dtype=torch.int32, device=dev)
    dec_pos = torch.zeros((B * Q,), dtype=torch.int32, device=dev)
    ext.ts_qjl2_prep_write(
        qkv_dec, dec_pos, q_norm_w1p, k_norm_w1p, cos_sin, neg_slots,
        k_cache, v_cache, q_full, None, None,
        host_k6v4, hot_k6v4, hot_map, hot_owner, hot_sig, hot_ref, hot_cursors,
        None, sinks, recent, n_sink_slots, n_rec_slots,
        1e-6, 1.0, 1.0, seed_k, seed_qjl, seed_v, host_v16,
    )

    # Exact FP16 attention reference (computed in FP32, chunked over L for low VRAM)
    out_fp16_ungated = torch.empty((B * Q, NQ, HD), dtype=torch.float32, device=dev)
    seq_lens = torch.empty((B * Q,), dtype=torch.int32, device=dev)
    for b in range(B):
        for qi in range(Q):
            L_bq = L - (Q - 1 - qi)
            seq_lens[b * Q + qi] = L_bq
            qf = q_full[b * Q + qi].float()  # [6, 256]
            kf = k_ref_all[b, :L_bq].float()  # [L_bq, 256]
            vf = v_ref_all[b, :L_bq].float()  # [L_bq, 256]
            scores = (qf @ kf.t()) * scale    # [6, L_bq]
            probs = torch.softmax(scores, dim=-1)
            out_fp16_ungated[b * Q + qi] = probs @ vf
            del scores, probs

    out_fp16_gated = torch.empty((B * Q, NQ, HD), dtype=torch.float16, device=dev)
    ext.ts_qjl2_gate_only(out_fp16_ungated.half(), qkv_dec, out_fp16_gated)

    return dict(
        k_cache=k_cache, v_cache=v_cache, host_k6v4=host_k6v4, host_v16=host_v16,
        hot_k6v4=hot_k6v4, hot_map=hot_map, hot_owner=hot_owner, hot_sig=hot_sig,
        hot_ref=hot_ref, hot_cursors=hot_cursors, hot_stats=hot_stats,
        block_table=block_table, seq_lens=seq_lens, q_full=q_full, qkv_dec=qkv_dec,
        n_sink=n_sink_slots, n_rec=n_rec_slots, n_cold=n_cold_slots,
        seed_k=seed_k, seed_qjl=seed_qjl, seed_v=seed_v, scale=scale,
        out_fp16_ungated=out_fp16_ungated.half(), out_fp16_gated=out_fp16_gated,
        k_ref_all=k_ref_all, v_ref_all=v_ref_all,
    )


def main():
    ext = build_ext()

    # =========================================================================
    # TEST 1: Exact V4 Cancellation Sanity Check (L=1024, top_frac=1.0, eps=0.0)
    # =========================================================================
    print("\n=== TEST 1: EXACT V4 CANCELLATION SANITY CHECK (L=1024, top_frac=1.0, eps=0.0) ===")
    L_s, B_s, Q_s = 1024, 2, 4
    ctx = make_synthetic_context(ext, L_s, B_s, Q_s, top_frac=1.0, sinks=64, recent=256, hot_slots=512)
    max_pages = 8192
    S_req = ts._pick_splits(B_s, Q_s)
    n_po, n_pml = ext.ts_qjl2_workspace(B_s, S_req, Q_s)
    po = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
    pml = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)
    p_sc = torch.empty((B_s, max_pages), dtype=torch.float32, device=dev)
    p_sl = torch.empty((B_s, max_pages), dtype=torch.int32, device=dev)
    p_mp = torch.empty((B_s, max_pages), dtype=torch.int32, device=dev)
    lse = torch.empty((B_s * Q_s * NQ,), dtype=torch.float32, device=dev)
    ref_meta = torch.empty((B_s * Q_s, 2 * L_s, 4), dtype=torch.int32, device=dev)
    ref_p = torch.empty((B_s * Q_s, 2 * L_s, NQ), dtype=torch.float32, device=dev)
    ref_cnt = torch.zeros((2 * B_s * Q_s,), dtype=torch.int32, device=dev)
    ref_stats = torch.zeros((2,), dtype=torch.int64, device=dev)

    # Baseline K6V4 (gated)
    out_k6v4 = torch.empty((B_s * Q_s, NQ, HD), dtype=torch.float16, device=dev)
    ext.attn_ts_qjl2_mq(
        ctx["q_full"], ctx["k_cache"], ctx["v_cache"], ctx["block_table"], ctx["seq_lens"],
        out_k6v4, po, pml, p_sc, p_sl, p_mp,
        ctx["host_k6v4"], ctx["hot_k6v4"], ctx["hot_map"], ctx["hot_owner"], ctx["hot_sig"],
        ctx["hot_ref"], ctx["hot_cursors"], ctx["hot_stats"],
        ctx["scale"], 1.0, 1.0, Q_s, S_req, 1, 64, 256, 1.0,
        ctx["n_sink"], ctx["n_rec"], ctx["n_cold"],
        ctx["seed_k"], ctx["seed_qjl"], ctx["seed_v"], ctx["qkv_dec"], None,
    )

    # Refined K6 + Host-UVA FP16 V (eps=0.0 -> all tokens refined!)
    out_ref = torch.empty((B_s * Q_s, NQ, HD), dtype=torch.float16, device=dev)
    ext.attn_ts_qjl2_mq(
        ctx["q_full"], ctx["k_cache"], ctx["v_cache"], ctx["block_table"], ctx["seq_lens"],
        out_ref, po, pml, p_sc, p_sl, p_mp,
        ctx["host_k6v4"], ctx["hot_k6v4"], ctx["hot_map"], ctx["hot_owner"], ctx["hot_sig"],
        ctx["hot_ref"], ctx["hot_cursors"], ctx["hot_stats"],
        ctx["scale"], 1.0, 1.0, Q_s, S_req, 1, 64, 256, 1.0,
        ctx["n_sink"], ctx["n_rec"], ctx["n_cold"],
        ctx["seed_k"], ctx["seed_qjl"], ctx["seed_v"], None, lse,
    )
    ext.ts_qjl2_fp16v_refine(
        ctx["q_full"], ctx["hot_k6v4"], ctx["host_v16"], p_sl, ctx["block_table"],
        ctx["seq_lens"], lse, out_ref, ref_meta, ref_p, ref_cnt, ref_stats,
        PAGE, ctx["scale"], 1.0, 1.0, Q_s, 0.0, ctx["seed_k"], ctx["seed_v"], ctx["qkv_dec"],
    )
    torch.cuda.synchronize()
    assert int(ref_cnt.abs().max().item()) == 0, "ref_cnt did not self-reset!"

    # Also build exact K6 + FP16 V reference using gather_dequant(K6) + exact FP16 V!
    cu_kv = torch.tensor([0, L_s, 2 * L_s], dtype=torch.int32, device=dev)
    sl_b = torch.tensor([L_s, L_s], dtype=torch.int32, device=dev)
    k6_deq = torch.empty((2 * L_s, 1, HD), dtype=torch.float16, device=dev)
    v4_deq = torch.empty((2 * L_s, 1, HD), dtype=torch.float16, device=dev)
    ext.ts_qjl2_gather_dequant(
        ctx["k_cache"], ctx["v_cache"], ctx["host_k6v4"], ctx["hot_k6v4"],
        ctx["hot_map"], ctx["hot_owner"], ctx["hot_sig"],
        ctx["block_table"], sl_b, cu_kv, k6_deq, v4_deq,
        1.0, 1.0, ctx["seed_k"], ctx["seed_v"], False,
    )
    out_k6_fp16v_ref = torch.empty((B_s * Q_s, NQ, HD), dtype=torch.float32, device=dev)
    for b in range(B_s):
        for qi in range(Q_s):
            L_bq = int(ctx["seq_lens"][b * Q_s + qi].item())
            qf = ctx["q_full"][b * Q_s + qi].float()
            kf = k6_deq[b * L_s : b * L_s + L_bq, 0].float()
            vf = ctx["v_ref_all"][b, :L_bq].float()
            probs = torch.softmax((qf @ kf.t()) * ctx["scale"], dim=-1)
            out_k6_fp16v_ref[b * Q_s + qi] = probs @ vf
    out_k6_fp16v_gated = torch.empty_like(out_ref)
    ext.ts_qjl2_gate_only(out_k6_fp16v_ref.half(), ctx["qkv_dec"], out_k6_fp16v_gated)

    diff_cancel = (out_ref.float() - out_k6_fp16v_gated.float()).abs().max().item()
    sqnr_cancel = sqnr_db(out_k6_fp16v_gated, out_ref)
    sqnr_k6v4_vs_fp16 = sqnr_db(ctx["out_fp16_gated"], out_k6v4)
    sqnr_ref_vs_fp16 = sqnr_db(ctx["out_fp16_gated"], out_ref)
    max_err_k6v4 = (ctx["out_fp16_gated"].float() - out_k6v4.float()).abs().max().item()
    max_err_ref = (ctx["out_fp16_gated"].float() - out_ref.float()).abs().max().item()
    print(f"  vs Exact K6+FP16V ref: max_diff={diff_cancel:.5f}, SQNR={sqnr_cancel:.2f} dB (proves exact V4 cancellation!)")
    print(f"  vs Exact FP16 KV ref : K6V4 SQNR={sqnr_k6v4_vs_fp16:.2f} dB (max_err={max_err_k6v4:.5f}) -> Host-FP16V SQNR={sqnr_ref_vs_fp16:.2f} dB (max_err={max_err_ref:.5f}, gain={sqnr_ref_vs_fp16 - sqnr_k6v4_vs_fp16:+.2f} dB)")
    assert diff_cancel < 5e-3 and sqnr_cancel > 50.0, f"V4 cancellation mismatch: {diff_cancel}, {sqnr_cancel}"
    del ctx
    torch.cuda.empty_cache()

    # =========================================================================
    # TEST 2 & 3: Long-Context Sweep (L = 8K, 32K, 128K; Q = 1 & Q = 6)
    # =========================================================================
    print("\n=== TEST 2 & 3: ACCURACY, PCIe TRAFFIC & CUDA-GRAPH LATENCY SWEEP ===")
    print(f"{'Config':<22} | {'Mode':<16} | {'SQNR(dB)':>8} | {'MaxErr':>8} | {'RefTok':>6} | {'Mass%':>6} | {'PCIe KB':>7} | {'Lat(us)':>8} | {'+Ref(us)':>8} | {'16L(ms)':>7}")
    print("-" * 124)

    for (L, B, Q) in [(8192, 1, 1), (32768, 1, 1), (32768, 1, 6), (32768, 8, 1), (131072, 1, 1)]:
        top_frac = 0.125
        sinks, recent = 64, 256
        # Ensure Tier-1 hot cache comfortably holds top_frac * L + sinks + recent for B seqs (warm LRU!)
        hot_needed = max(512, int(B * ((L * top_frac + sinks + recent) / PT) * 1.6) + 256)
        ctx = make_synthetic_context(ext, L, B, Q, top_frac=top_frac, sinks=sinks, recent=recent, hot_slots=hot_needed)
        max_pages = 8192
        S_req = ts._pick_splits(B, Q)
        n_po, n_pml = ext.ts_qjl2_workspace(B, S_req, Q)
        po = torch.empty((max(16, n_po),), dtype=torch.float32, device=dev)
        pml = torch.empty((max(16, n_pml),), dtype=torch.float32, device=dev)
        p_sc = torch.empty((B, max_pages), dtype=torch.float32, device=dev)
        p_sl = torch.empty((B, max_pages), dtype=torch.int32, device=dev)
        p_mp = torch.empty((B, max_pages), dtype=torch.int32, device=dev)
        lse = torch.empty((B * Q * NQ,), dtype=torch.float32, device=dev)
        max_k = 512
        ref_meta = torch.empty((B * Q, max_k, 4), dtype=torch.int32, device=dev)
        ref_p = torch.empty((B * Q, max_k, NQ), dtype=torch.float32, device=dev)
        ref_cnt = torch.zeros((2 * B * Q,), dtype=torch.int32, device=dev)
        ref_stats = torch.zeros((2,), dtype=torch.int64, device=dev)
        out_buf = torch.empty((B * Q, NQ, HD), dtype=torch.float16, device=dev)

        cfg_name = f"L={L//1024}K B={B} Q={Q}"

        def run_base():
            ext.attn_ts_qjl2_mq(
                ctx["q_full"], ctx["k_cache"], ctx["v_cache"], ctx["block_table"], ctx["seq_lens"],
                out_buf, po, pml, p_sc, p_sl, p_mp,
                ctx["host_k6v4"], ctx["hot_k6v4"], ctx["hot_map"], ctx["hot_owner"], ctx["hot_sig"],
                ctx["hot_ref"], ctx["hot_cursors"], ctx["hot_stats"],
                ctx["scale"], 1.0, 1.0, Q, S_req, 1, sinks, recent, top_frac,
                ctx["n_sink"], ctx["n_rec"], ctx["n_cold"],
                ctx["seed_k"], ctx["seed_qjl"], ctx["seed_v"], ctx["qkv_dec"], None,
            )

        # Warm LRU once, then accuracy + CUDA-graph timing
        run_base()
        run_base()
        torch.cuda.synchronize()
        sq_base = sqnr_db(ctx["out_fp16_gated"], out_buf)
        me_base = (ctx["out_fp16_gated"].float() - out_buf.float()).abs().max().item()
        t_base = bench_graph(run_base, warmup=5, iters=120)
        print(f"{cfg_name:<22} | {'TS-QJL2(K6V4)':<16} | {sq_base:8.2f} | {me_base:8.5f} | {'0':>6} | {'0.0%':>6} | {'0.0':>7} | {t_base:8.1f} | {'+0.0':>8} | {t_base*16/1000:7.2f}")

        for eps_val in (1e-2, 1e-3, 1e-4):
            def run_fp16v(ev=eps_val, st_arg=None):
                ext.attn_ts_qjl2_mq(
                    ctx["q_full"], ctx["k_cache"], ctx["v_cache"], ctx["block_table"], ctx["seq_lens"],
                    out_buf, po, pml, p_sc, p_sl, p_mp,
                    ctx["host_k6v4"], ctx["hot_k6v4"], ctx["hot_map"], ctx["hot_owner"], ctx["hot_sig"],
                    ctx["hot_ref"], ctx["hot_cursors"], ctx["hot_stats"],
                    ctx["scale"], 1.0, 1.0, Q, S_req, 1, sinks, recent, top_frac,
                    ctx["n_sink"], ctx["n_rec"], ctx["n_cold"],
                    ctx["seed_k"], ctx["seed_qjl"], ctx["seed_v"], None, lse,
                )
                ext.ts_qjl2_fp16v_refine(
                    ctx["q_full"], ctx["hot_k6v4"], ctx["host_v16"], p_sl, ctx["block_table"],
                    ctx["seq_lens"], lse, out_buf, ref_meta, ref_p, ref_cnt, st_arg,
                    PAGE, ctx["scale"], 1.0, 1.0, Q, ev, ctx["seed_k"], ctx["seed_v"], ctx["qkv_dec"],
                )

            ref_stats.zero_()
            run_fp16v(eps_val, ref_stats)
            torch.cuda.synchronize()
            assert int(ref_cnt.abs().max().item()) == 0
            out_snap = out_buf.clone()
            n_ref_avg = ref_stats[0].item() / (B * Q)
            mass_pct = (ref_stats[1].item() / 1e4) / (B * Q)
            pcie_kb = ref_stats[0].item() * 512.0 / 1024.0
            sq_v16 = sqnr_db(ctx["out_fp16_gated"], out_snap)
            me_v16 = (ctx["out_fp16_gated"].float() - out_snap.float()).abs().max().item()

            # CUDA-graph capture & replay verification + latency!
            t_v16 = bench_graph(lambda ev=eps_val: run_fp16v(ev, None), warmup=5, iters=120)
            # Confirm CUDA-graph replay matches eager run within FP32 atomic reduction order
            cg_diff = (out_buf.float() - out_snap.float()).abs().max().item()
            if n_ref_avg < max_k * 0.45:
                assert cg_diff < 5e-3, f"CUDA-graph replay drift {cg_diff}"
            # Also isolate pure refine kernel time (sieve + UVA gather_apply)
            t_ref_only = bench_graph(
                lambda ev=eps_val: ext.ts_qjl2_fp16v_refine(
                    ctx["q_full"], ctx["hot_k6v4"], ctx["host_v16"], p_sl, ctx["block_table"],
                    ctx["seq_lens"], lse, out_buf, ref_meta, ref_p, ref_cnt, None,
                    PAGE, ctx["scale"], 1.0, 1.0, Q, ev, ctx["seed_k"], ctx["seed_v"], ctx["qkv_dec"],
                ),
                warmup=5, iters=120,
            )
            mode_s = f"+FP16V(e={eps_val:.0e})"
            print(f"{cfg_name:<22} | {mode_s:<16} | {sq_v16:8.2f} | {me_v16:8.5f} | {n_ref_avg:6.1f} | {mass_pct:5.1f}% | {pcie_kb:7.1f} | {t_v16:8.1f} | {t_ref_only:+8.1f} | {t_v16*16/1000:7.2f}")

        del ctx, po, pml, p_sc, p_sl, p_mp, lse, ref_meta, ref_p, ref_cnt, out_buf
        torch.cuda.empty_cache()

    # =========================================================================
    # TEST 4: prep_write Overhead of Host FP16 V Mirror (N = 1, 8, 512, 2048)
    # =========================================================================
    print("\n=== TEST 4: ts_qjl2_prep_write HOST-FP16V WRITE OVERHEAD ===")
    num_blocks = 256
    total_sub = num_blocks * (PAGE // PT)
    kv_cache = torch.zeros((num_blocks, 2, PAGE, 1, 72), dtype=torch.uint8, device=dev)
    kc, vc = kv_cache[:, 0], kv_cache[:, 1]
    hk = ext.alloc_mapped_pinned_u8(total_sub * SUB_BYTES, 0)
    hv16 = ext.alloc_mapped_pinned_u8(total_sub * PT * HD * 2, 0)
    gk = torch.empty((256, SUB_BYTES), dtype=torch.uint8, device=dev)
    hm = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
    ho = torch.full((256,), -1, dtype=torch.int32, device=dev)
    hs = torch.zeros((256,), dtype=torch.int64, device=dev)
    hr = torch.zeros((256,), dtype=torch.int32, device=dev)
    hc = torch.zeros((8,), dtype=torch.int32, device=dev)
    qn = torch.ones((HD,), dtype=torch.float32, device=dev)
    kn = torch.ones((HD,), dtype=torch.float32, device=dev)
    cs = torch.ones((4096, 64), dtype=torch.float16, device=dev)
    sk, sq, sv = ts.layer_seeds("L3", 0)
    for N in [1, 8, 512, 2048]:
        qkv = torch.randn((N, 3584), dtype=torch.float16, device=dev)
        pos = torch.arange(N, dtype=torch.int32, device=dev)
        slots = torch.arange(N, dtype=torch.int32, device=dev)
        qf = torch.empty((N, NQ, HD), dtype=torch.float16, device=dev)
        t_no = bench_graph(lambda: ext.ts_qjl2_prep_write(
            qkv, pos, qn, kn, cs, slots, kc, vc, qf, None, None,
            hk, gk, hm, ho, hs, hr, hc, None, 64, 256, 32, 64, 1e-6, 1.0, 1.0, sk, sq, sv, None,
        ), warmup=5, iters=100)
        t_v16 = bench_graph(lambda: ext.ts_qjl2_prep_write(
            qkv, pos, qn, kn, cs, slots, kc, vc, qf, None, None,
            hk, gk, hm, ho, hs, hr, hc, None, 64, 256, 32, 64, 1e-6, 1.0, 1.0, sk, sq, sv, hv16,
        ), warmup=5, iters=100)
        print(f"  N={N:4d}: prep_write base={t_no:6.1f} us -> +host_v16={t_v16:6.1f} us (delta={t_v16-t_no:+6.1f} us, {N*512/1024:.1f} KB)")


if __name__ == "__main__":
    main()
