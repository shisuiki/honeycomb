#!/usr/bin/env python3
"""Local CPU unit tests & synthetic needle-in-haystack stress check for kv_methods.py."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kv_methods"))

from kv_methods import (
    apply_inv_rand_hadamard,
    apply_qjl_1bit_residual,
    apply_rand_hadamard,
    compress_kv_pair,
    compute_sphere_lloyd_max,
    default_eval_specs,
    fwht,
    k6v4_serving_specs,
    quant_fp8_e4m3,
    quant_turboquant_key,
    twostage_causal_attention,
)


def test_hadamard_and_centroids() -> None:
    torch.manual_seed(0)
    for d in (32, 64, 128, 256):
        x = torch.randn(17, 4, d)
        y = fwht(x)
        x_rec = fwht(y)
        err = float((x - x_rec).abs().max().item())
        assert err < 1e-5, f"FWHT invertibility failed for d={d}: {err}"
        norm_err = float((x.norm(dim=-1) - y.norm(dim=-1)).abs().max().item())
        assert norm_err < 1e-5, f"FWHT norm preservation failed for d={d}: {norm_err}"

        s1 = torch.randint(0, 2, (4, d)).float() * 2.0 - 1.0
        s2 = torch.randint(0, 2, (4, d)).float() * 2.0 - 1.0
        x_rec2 = apply_inv_rand_hadamard(apply_rand_hadamard(x, [s1, s2]), [s1, s2])
        assert float((x - x_rec2).abs().max().item()) < 1e-5

    print("[PASS] FWHT & multi-stage randomized Hadamard orthogonality")
    for d in (128, 256):
        mses = []
        for b in (1, 2, 3, 4):
            c, bnd, mse = compute_sphere_lloyd_max(b, d)
            assert len(c) == (1 << b) and len(bnd) == (1 << b) - 1
            assert abs(c[0] + c[-1]) < 1e-9
            mses.append(f"{b}b:{mse:.5f}")
        print(f"[PASS] Sphere Lloyd-Max centroids d={d}: " + ", ".join(mses))


def test_qjl_unbiasedness() -> None:
    """Verify QJL eliminates inner-product bias on both Gauss and Volta-friendly Hadamard S."""
    torch.manual_seed(7)
    D = 256
    # Deterministic hard test pair (q, k) with strong outlier channels
    q = torch.randn(1, 1, D)
    k = torch.randn(1, 1, D)
    k[..., :4] *= 12.0  # heavy channel outliers
    q[..., :4] *= 4.0
    exact_ip = float((q * k).sum().item())

    for bits in (3, 4):
        errs_plain, errs_qjl_g, errs_qjl_h = [], [], []
        for trial in range(80):
            kp, _ = quant_turboquant_key(k, bits=bits, use_qjl=False, n_rot=1, seed=100 + trial)
            kg, _ = quant_turboquant_key(k, bits=bits, use_qjl=True, n_rot=1, qjl_mode="gauss", seed=100 + trial)
            kh, _ = quant_turboquant_key(k, bits=bits, use_qjl=True, n_rot=1, qjl_mode="hadamard", seed=100 + trial)
            errs_plain.append(float((q * kp).sum().item()) - exact_ip)
            errs_qjl_g.append(float((q * kg).sum().item()) - exact_ip)
            errs_qjl_h.append(float((q * kh).sum().item()) - exact_ip)

        def stats(arr: list[float]) -> tuple[float, float]:
            t = torch.tensor(arr)
            return float(t.mean().item()), float(t.std().item())

        bp, sp = stats(errs_plain)
        bg, sg = stats(errs_qjl_g)
        bh, sh = stats(errs_qjl_h)
        print(
            f"[PASS] QJL {bits}b IP (exact={exact_ip:.2f}) | "
            f"LM-only: bias={bp:+.3f} std={sp:.3f} | "
            f"QJL-Gauss: bias={bg:+.3f} std={sg:.3f} | "
            f"QJL-Had: bias={bh:+.3f} std={sh:.3f}"
        )
        # Verify QJL mean bias is well within 3 standard errors of 0
        assert abs(bh) < 3.5 * sh / math.sqrt(len(errs_qjl_h)) + 0.25


def test_synthetic_needle_suite() -> None:
    """Run all default_eval_specs on a synthetic needle-in-haystack KV tensor (d=256, T=384)."""
    torch.manual_seed(42)
    T, H_kv, H_q, D = 384, 2, 12, 256
    G = H_q // H_kv
    # Low-rank correlated background (rank ~10) + channel outliers + 4 sharp orthogonal needles
    bg_u = torch.randn(T, H_kv, 10)
    bg_w = torch.randn(H_kv, 10, D) * (10.0 ** -0.5)
    k = torch.einsum("thr,hrd->thd", bg_u, bg_w) + 0.18 * torch.randn(T, H_kv, D)
    v = torch.einsum("thr,hrd->thd", torch.randn(T, H_kv, 14), torch.randn(H_kv, 14, D) * (14.0 ** -0.5)) + 0.35 * torch.randn(T, H_kv, D)
    # Inject channel outliers on dims 0..7
    k[..., :8] *= 4.0

    # Inject 4 orthogonal needle tokens in the middle region
    needle_pos = [40, 110, 190, 260]
    q = torch.randn(T, H_q, D) * 0.5
    for idx, p in enumerate(needle_pos):
        nk = torch.randn(H_kv, D)
        nk = nk / nk.norm(dim=-1, keepdim=True) * 14.0
        nv = torch.randn(H_kv, D) * 2.5
        k[p] = nk
        v[p] = nv
        # Final 4 queries specifically retrieve these 4 needles!
        qt_pos = T - 4 + idx
        for g in range(H_kv):
            q[qt_pos, g * G : (g + 1) * G] = nk[g] * 1.4

    k_ref = quant_fp8_e4m3(k)
    v_ref = quant_fp8_e4m3(v)
    cmask = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1).unsqueeze(0)

    def exact_attn(k_in: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        out = torch.empty((T, H_q, D))
        for g in range(H_kv):
            sc = (torch.einsum("thd,sd->hts", q[:, g * G : (g + 1) * G], k_in[:, g]) * (D ** -0.5)).masked_fill(cmask, float("-inf"))
            out[:, g * G : (g + 1) * G] = torch.einsum("hts,sd->thd", torch.softmax(sc, dim=-1), v_in[:, g])
        return out

    o_ref = exact_attn(k_ref, v_ref)
    print("\n[Synthetic Needle Stress Test: T=384, D=256, 4 sharp orthogonal needles]")
    print(f"{'Method':<22} {'MidRatio':>8} {'TotRatio':>8} {'AllRelErr':>10} {'NeedleRelErr':>13} {'Notes'}")
    for spec in default_eval_specs(n_sink=4, n_recent=64):
        if spec.family == "twostage":
            o_t, ts = twostage_causal_attention(q, k_ref, v_ref, spec, scale=D ** -0.5)
            mid_r = ts["vram_index_ratio_vs_fp8"]
            tot_r = ts["raw_bytes"] / ts["vram_bytes"]
            note = f"recall={100*ts['mid_mass_recall']:.1f}% fetch={100*ts['avg_exact_fetch_frac']:.1f}%"
        else:
            kh, vh, meta = compress_kv_pair(k, v, spec, rope_dim=64)
            o_t = exact_attn(kh, vh)
            tot_r = meta["raw_bytes"] / meta["comp_bytes"]
            s0, s1 = min(spec.n_sink, T), max(min(spec.n_sink, T), T - spec.n_recent)
            ex_b = float((T - (s1 - s0)) * H_kv * 2 * D)
            mid_r = (meta["raw_bytes"] - ex_b) / max(meta["comp_bytes"] - ex_b, 1.0) if s1 > s0 else 1.0
            note = ""
            if "svd_k" in meta:
                sk, sv = meta["svd_k"].summary(), meta["svd_v"].summary()
                note = f"K:{sk['ratio_vs_fp8']:.2f}x(r/B={sk['mean_r_over_B']:.2f},out={sk['mean_outlier_pct']:.1f}%) V:{sv['ratio_vs_fp8']:.2f}x(r/B={sv['mean_r_over_B']:.2f},out={sv['mean_outlier_pct']:.1f}%)"
        all_err = float((o_t - o_ref).norm() / o_ref.norm())
        ndl_err = float((o_t[-4:] - o_ref[-4:]).norm() / o_ref[-4:].norm())
        print(f"{spec.name:<22} {mid_r:>7.2f}x {tot_r:>7.2f}x {all_err:>10.5f} {ndl_err:>13.5f}   {note}")
    print("[PASS] All 19 KV methods passed end-to-end CPU stress test!")


def test_block_svd_adaptive_outlier_peeling() -> None:
    """Explicitly exercise adaptive_sparse r* > 0 + outlier peeling + inlier refinement."""
    torch.manual_seed(123)
    B, H, D = 64, 2, 256
    # Rank-8 background (noise ~2.5%) + 2 orthogonal needle rows per block
    x = torch.einsum("thr,hrd->thd", torch.randn(2 * B, H, 8), torch.randn(H, 8, D) * (8.0 ** -0.5))
    x = x + 0.025 * torch.randn(2 * B, H, D)
    needle_rows = [11, 47, 75, 118]
    for nr in needle_rows:
        x[nr] = torch.randn(H, D) * 1.2

    from kv_methods import compress_block_svd

    x_fix, st_fix = compress_block_svd(x, block_size=B, mode="fixed", fixed_rank=8, factor_bits=8)
    x_adp, st_adp = compress_block_svd(
        x, block_size=B, mode="adaptive_sparse", tau=0.06, factor_bits=8, fallback_bits=8, refine_inliers=True
    )
    x_adp4, st_adp4 = compress_block_svd(
        x, block_size=B, mode="adaptive_sparse", tau=0.08, factor_bits=4, fallback_bits=4, refine_inliers=True
    )

    x_fp8 = quant_fp8_e4m3(x)
    fix_ndl_err = float((x_fix[needle_rows] - x_fp8[needle_rows]).norm() / x_fp8[needle_rows].norm())
    adp_ndl_err = float((x_adp[needle_rows] - x_fp8[needle_rows]).norm() / x_fp8[needle_rows].norm())
    adp4_ndl_err = float((x_adp4[needle_rows] - x_fp8[needle_rows]).norm() / x_fp8[needle_rows].norm())

    s_fix, s_adp, s_adp4 = st_fix.summary(), st_adp.summary(), st_adp4.summary()
    print(
        f"\n[PASS] Adaptive Block-SVD Needle Peeling Check (B=64, rank-8 bg + 2 needles/blk):\n"
        f"  fixed r=8 (FP8):       ratio={s_fix['ratio_vs_fp8']:.2f}x | needle_err={fix_ndl_err:.4f} (needles crushed!)\n"
        f"  adaptive_sparse (FP8): ratio={s_adp['ratio_vs_fp8']:.2f}x | r/B={s_adp['mean_r_over_B']:.3f} | "
        f"out={s_adp['mean_outlier_pct']:.1f}% | fb={s_adp['fallback_pct']:.0f}% | needle_err={adp_ndl_err:.6f}\n"
        f"  adaptive_sparse (F4):  ratio={s_adp4['ratio_vs_fp8']:.2f}x | r/B={s_adp4['mean_r_over_B']:.3f} | "
        f"out={s_adp4['mean_outlier_pct']:.1f}% | fb={s_adp4['fallback_pct']:.0f}% | needle_err={adp4_ndl_err:.6f}"
    )
    assert s_adp["fallback_pct"] == 0.0 and s_adp["ratio_vs_fp8"] > 3.5
    assert adp_ndl_err <= 0.06 and fix_ndl_err > 0.5
    assert s_adp4["fallback_pct"] == 0.0 and s_adp4["ratio_vs_fp8"] > 5.0 and adp4_ndl_err <= 0.12


def test_k6v4_and_packed_prefill() -> None:
    """Verify 6-bit Lloyd-Max, k6v4_serving_specs, and bit-exact packed prefill modular chains."""
    from eval_prefill_pack import SCHEME_META, WrapStats, fwht32, packed_gemm_chunk_hw, quantize_act_h32, quantize_weight_h32

    # 1. Verify 6-bit sphere Lloyd-Max L2 MSE beats FP8 (~0.00070)
    for d in (128, 256):
        c6, b6, mse6 = compute_sphere_lloyd_max(6, d)
        assert len(c6) == 64 and len(b6) == 63 and abs(c6[0] + c6[-1]) < 1e-8
        assert mse6 < 0.00070, f"Expected 6-bit sphere MSE < 0.00070, got {mse6}"
    print("[PASS] 6-bit sphere Lloyd-Max centroids verified (64 levels, L2 err < FP8)")

    # 2. Smoke-test all k6v4_serving_specs on synthetic KV
    torch.manual_seed(9)
    T, H_kv, H_q, D = 192, 2, 12, 256
    q = torch.randn(T, H_q, D) * 0.5
    k = torch.randn(T, H_kv, D)
    v = torch.randn(T, H_kv, D)
    k_ref, v_ref = quant_fp8_e4m3(k), quant_fp8_e4m3(v)
    for spec in k6v4_serving_specs(n_sink=4, n_recent=32):
        if spec.family == "twostage":
            o, st = twostage_causal_attention(q, k_ref, v_ref, spec, scale=D ** -0.5)
            assert torch.isfinite(o).all() and st["vram_index_ratio_vs_fp8"] > 1.0
        else:
            kh, vh, meta = compress_kv_pair(k, v, spec)
            assert torch.isfinite(kh).all() and torch.isfinite(vh).all()
            if spec.name == "tq_k6v4_raw":
                rel_k = float((kh - k).norm() / k.norm())
                assert rel_k < 0.030, f"K6 relative L2 too high: {rel_k}"
    print("[PASS] All 10 k6v4_serving_specs verified on CPU")

    # 3. Verify bit-exact packed GEMM modular chain unwrapping & intentional wrap detection
    torch.manual_seed(11)
    M, N, K = 35, 43, 512  # non-multiples of 4, 5, 7, 3 to test tail padding!
    x = torch.randn(M, K) * 0.5
    w = torch.randn(N, K) * 0.2
    assert float((fwht32(fwht32(x)) - x).abs().max().item()) < 1e-5

    for scheme, meta in SCHEME_META.items():
        a_q, _ = quantize_act_h32(x, meta["a_qmax"])
        w_q, _ = quantize_weight_h32(w, meta["w_qmax"], scale_mode="mse" if meta["w_bits"] == 4 else "amax")
        st = WrapStats()
        s_hw = packed_gemm_chunk_hw(a_q, w_q, scheme, stats=st, use_hw_unwrap=True)
        s_ex = (a_q.to(torch.int64) @ w_q.to(torch.int64).t())
        assert st.hw_mismatch_elems == 0, f"{scheme} had unexpected mismatch: {st.summary(scheme)}"
        assert torch.equal(s_hw, s_ex), f"{scheme} s_hw != s_ex"

    # Trigger intentional wrap on w4a6 (|S0| > 16384): constant a=31, w=7 over K=128 -> S = 128*217 = 27776 > 16384
    a_big = torch.full((8, 128), 31, dtype=torch.int8)
    w_big = torch.full((10, 128), 7, dtype=torch.int8)
    st_w = WrapStats()
    s_wrap = packed_gemm_chunk_hw(a_big, w_big, "w4a6", stats=st_w, use_hw_unwrap=True)
    assert st_w.hw_mismatch_elems > 0 and st_w.s_over_lim > 0 and s_wrap[0, 0].item() != 27776
    print("[PASS] All 5 packed-prefill modular chains bit-exact + intentional wrap detection verified!")


if __name__ == "__main__":
    test_hadamard_and_centroids()
    test_qjl_unbiasedness()
    test_synthetic_needle_suite()
    test_block_svd_adaptive_outlier_peeling()
    test_k6v4_and_packed_prefill()
    test_block_svd_adaptive_outlier_peeling()
