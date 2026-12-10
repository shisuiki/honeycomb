#!/usr/bin/env python3
"""Exact mathematical simulators & byte-accounting for post-hoc KV compression methods.

Implements apples-to-apples, zero-handwaving simulators for:
  1. Baselines:
     - `fp8_kv`: Exact FP8 E4M3FN KV cache (reference, 1.00x).
     - `k8v4_h32`: Deployed K=FP8, V=H_32 + symmetric INT4-g32 (+ exact sinks/recent).
  2. TurboQuant Family (full-rank orthogonal preconditioning + Beta/Gaussian Lloyd-Max + QJL):
     - `tq_k4v4`: Full-dim H_d + 16-level optimal Lloyd-Max for both K and V (~1.95x).
     - `tq_k3qjl_v4`: K = 8-level Lloyd-Max + 1-bit QJL unbiased residual, V = 16-level (~1.94x).
     - `tq_k3v3`: Full-dim H_d + 8-level Lloyd-Max for both K and V (~2.58x).
     - `tq_k2qjl_v3`: K = 4-level Lloyd-Max + 1-bit QJL unbiased residual, V = 8-level (~2.54x).
  3. Variant 3 (Sequence-Axis Block Concatenation B x d + Outer-Product / SVD Factorization):
     - `block_svd_fixed`: Fixed rank r per B-token block (with RoPE-split option on Q27).
     - `block_svd_adaptive`: Adaptive rank r_b + sparse exact outlier rows meeting a
       needle-safe per-token max-relative-error bound tau (with graceful fallback to FP8/K4V4).
     - Records full per-block singular-value spectra, mean r_b/B, outlier %, and exact bytes.
  4. Two-Stage Routing (VRAM-compact Stage-1 index + sparse exact FP8 Stage-2 fetch):
     - `twostage_qjl1`: 1-bit QJL key index (~16x smaller VRAM index vs FP8 KV).
     - `twostage_qjl2`: 1-bit Lloyd-Max + 1-bit QJL key index (~8x smaller VRAM index).
     - `twostage_quest`: Per-page [min_k, max_k] bounding-box index (~16x smaller VRAM index).
     - Tracks exact Stage-1 attention-mass recall alongside full-model NLL/KL.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform & Optimal Hypersphere Lloyd-Max Centroids
# ---------------------------------------------------------------------------

def fwht(x: torch.Tensor, block_size: int | None = None) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard transform along the last dimension.

    Satisfies fwht(fwht(x, b), b) == x up to float precision.
    """
    d = x.shape[-1]
    b = d if block_size is None else block_size
    assert b > 0 and (b & (b - 1)) == 0, f"block_size={b} must be a power of 2"
    assert d % b == 0, f"last dim {d} must be divisible by block_size {b}"
    orig_shape = x.shape
    y = x.float().reshape(-1, d // b, b)
    h = 1
    while h < b:
        y = y.reshape(-1, d // b, b // (2 * h), 2, h)
        a = y[..., 0, :]
        c = y[..., 1, :]
        y = torch.stack((a + c, a - c), dim=-2)
        h *= 2
    y = y.reshape(orig_shape) * (b ** -0.5)
    return y


@functools.lru_cache(maxsize=64)
def compute_sphere_lloyd_max(bits: int, dim: int, n_grid: int = 20001, n_iter: int = 250) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    """Exact 1D Lloyd-Max centroids & boundaries for sqrt(d)*u_i on S^{d-1}.

    Marginal density of z = sqrt(d) * u_i on [-sqrt(d), sqrt(d)]:
      g_d(z) proportional to (1 - z^2 / d)^((d - 3) / 2), Var(z) = 1.
    Returns (centroids_tuple, boundaries_tuple, mse_float).
    """
    assert 1 <= bits <= 6
    n_levels = 1 << bits
    if bits >= 5:
        n_grid = max(n_grid, 40001)
        n_iter = max(n_iter, 3000)
    z_max = min(math.sqrt(dim) * (1.0 - 1e-7), 6.5)
    z = torch.linspace(-z_max, z_max, n_grid, dtype=torch.float64)
    dz = float(z[1] - z[0])
    if dim > 3:
        log_p = 0.5 * (dim - 3) * torch.log((1.0 - (z * z) / float(dim)).clamp_min(1e-30))
    else:
        log_p = torch.zeros_like(z)
    log_p = log_p - log_p.max()
    p = torch.exp(log_p)
    p = p / (p.sum() * dz)
    w = p * dz  # discrete probability masses summing to 1
    wz = w * z

    # Symmetric quantile initialization
    cdf = torch.cumsum(w, dim=0)
    qs = torch.linspace(0.5 / n_levels, 1.0 - 0.5 / n_levels, n_levels, dtype=torch.float64)
    idx = torch.searchsorted(cdf, qs).clamp(0, n_grid - 1)
    c = z[idx].clone()
    c = 0.5 * (c - c.flip(0))

    for _ in range(n_iter):
        bounds = 0.5 * (c[:-1] + c[1:])
        assign = torch.searchsorted(bounds, z)
        mass = torch.zeros(n_levels, dtype=torch.float64).scatter_add_(0, assign, w)
        num = torch.zeros(n_levels, dtype=torch.float64).scatter_add_(0, assign, wz)
        c_new = torch.where(mass > 1e-15, num / mass.clamp_min(1e-30), c)
        c_new = 0.5 * (c_new - c_new.flip(0))
        if float((c_new - c).abs().max().item()) < 1e-11:
            c = c_new
            break
        c = c_new

    bounds = 0.5 * (c[:-1] + c[1:])
    assign = torch.searchsorted(bounds, z)
    mse = float((w * (z - c[assign]).square()).sum().item())
    return tuple(float(v) for v in c.tolist()), tuple(float(v) for v in bounds.tolist()), mse


def _rademacher_signs(shape: tuple[int, ...], seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    s = torch.randint(0, 2, shape, generator=g, dtype=torch.int8).float() * 2.0 - 1.0
    return s.to(device)


def _gauss_matrix(n_heads: int, d: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return torch.randn((n_heads, d, d), generator=g, dtype=torch.float32).to(device)


def apply_rand_hadamard(x: torch.Tensor, signs_list: list[torch.Tensor]) -> torch.Tensor:
    """Apply multi-stage randomized Walsh-Hadamard transform Pi(x).

    x: [T, H, D], signs_list: list of [H, D] in {-1, +1}.
    """
    y = x.float()
    for s in signs_list:
        y = fwht(y * s.unsqueeze(0))
    return y


def apply_inv_rand_hadamard(y: torch.Tensor, signs_list: list[torch.Tensor]) -> torch.Tensor:
    """Exact inverse Pi^T(y) of apply_rand_hadamard."""
    x = y.float()
    for s in reversed(signs_list):
        x = fwht(x) * s.unsqueeze(0)
    return x


# ---------------------------------------------------------------------------
# Quantization Helpers
# ---------------------------------------------------------------------------

def quant_fp8_e4m3(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    if scale != 1.0:
        return (x.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return x.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def quant_h32_int4_g32(x: torch.Tensor) -> torch.Tensor:
    """Exact replica of our deployed V100 K8V4 H_32 + symmetric INT4-g32 value path."""
    T, H, D = x.shape
    assert D % 32 == 0
    y = fwht(x.float(), block_size=32).reshape(T, H, D // 32, 32)
    am = y.abs().amax(dim=-1, keepdim=True)
    sc = (am / 7.0).half().float().clamp_min(1e-8)  # FP16 scale per 32-elem group
    q = torch.round(y / sc).clamp(-7.0, 7.0)
    y_hat = (q * sc).reshape(T, H, D)
    return fwht(y_hat, block_size=32)


def quant_lloyd_max_rotated(
    x: torch.Tensor,
    bits: int,
    signs_list: list[torch.Tensor],
    group_size: int | None = None,
) -> tuple[torch.Tensor, float]:
    """TurboQuant scalar Lloyd-Max quantization after randomized Walsh-Hadamard rotation.

    Returns (x_hat, bytes_per_tok_per_head).
    """
    T, H, D = x.shape
    gs = D if group_size is None else group_size
    assert D % gs == 0
    centroids_t, bounds_t, _ = compute_sphere_lloyd_max(bits, gs)
    centroids = torch.tensor(centroids_t, dtype=torch.float32, device=x.device)
    bounds = torch.tensor(bounds_t, dtype=torch.float32, device=x.device)

    y = apply_rand_hadamard(x, signs_list)  # [T, H, D]
    y_g = y.reshape(T, H, D // gs, gs)
    # Per-group (or per-token when gs == D) RMS norm stored in FP16 (2 bytes)
    norm = y_g.square().sum(dim=-1, keepdim=True).sqrt()  # [T, H, G, 1]
    norm_fp16 = norm.half().float().clamp_min(1e-8)
    z = (y_g / norm_fp16) * math.sqrt(gs)  # Var(z) ~= 1.0
    idx = torch.searchsorted(bounds, z)
    z_hat = centroids[idx]
    y_hat = (z_hat * (norm_fp16 / math.sqrt(gs))).reshape(T, H, D)
    x_hat = apply_inv_rand_hadamard(y_hat, signs_list)

    # Exact storage: (bits * D / 8) packed codes + 2 bytes FP16 norm per group
    bytes_per_th = (bits * D) / 8.0 + 2.0 * (D / gs)
    return x_hat, bytes_per_th


def apply_qjl_1bit_residual(
    r: torch.Tensor,
    *,
    qjl_mode: str = "hadamard",
    seed: int = 1337,
) -> tuple[torch.Tensor, float]:
    """1-bit QJL unbiased inner-product residual estimator r_hat for r = k - k_base.

    Satisfies E[<q, r_hat>] = <q, r> for every query q.
      - qjl_mode == 'gauss': S ~ N(0, 1)^{D x D} (exact TurboQuant paper)
      - qjl_mode == 'hadamard': S = sqrt(D) * H_d D_2 H_d D_1 (O(D log D), Volta-friendly)
    Returns (r_hat, extra_bytes_per_tok_per_head).
    """
    T, H, D = r.shape
    rf = r.float()
    gamma = rf.square().sum(dim=-1, keepdim=True).sqrt()  # [T, H, 1]
    gamma_fp16 = gamma.half().float()
    c_scale = math.sqrt(math.pi / 2.0) / float(D)

    if qjl_mode == "gauss":
        S = _gauss_matrix(H, D, seed=seed, device=r.device)  # [H, D, D]
        proj = torch.einsum("thd,hmd->thm", rf, S)  # [T, H, D]
        z = torch.where(proj >= 0.0, 1.0, -1.0)
        # r_hat = sqrt(pi/2) * (gamma / D) * S^T z
        r_hat = torch.einsum("thm,hmd->thd", z, S) * (gamma_fp16 * c_scale)
    elif qjl_mode == "hadamard":
        s1 = _rademacher_signs((H, D), seed=seed, device=r.device)
        s2 = _rademacher_signs((H, D), seed=seed + 10007, device=r.device)
        # S = sqrt(D) * Pi_qjl, so S^T z = sqrt(D) * Pi_qjl^T z
        proj = apply_rand_hadamard(rf, [s1, s2])  # sign is invariant to +sqrt(D)
        z = torch.where(proj >= 0.0, 1.0, -1.0)
        r_hat = apply_inv_rand_hadamard(z, [s1, s2]) * (gamma_fp16 * math.sqrt(math.pi / (2.0 * D)))
    else:
        raise ValueError(f"Unknown qjl_mode={qjl_mode}")

    # Storage: D/8 bytes (1-bit signs) + 2 bytes FP16 residual norm gamma
    return r_hat, (D / 8.0) + 2.0


def quant_turboquant_key(
    k: torch.Tensor,
    *,
    bits: int,
    use_qjl: bool,
    n_rot: int = 1,
    qjl_mode: str = "hadamard",
    group_size: int | None = None,
    seed: int = 42,
) -> tuple[torch.Tensor, float]:
    """TurboQuant key encoder: either pure b-bit Lloyd-Max or (b-1)-bit Lloyd-Max + 1-bit QJL."""
    _, H, D = k.shape
    signs = [_rademacher_signs((H, D), seed=seed + 7919 * s, device=k.device) for s in range(n_rot)]
    if not use_qjl:
        return quant_lloyd_max_rotated(k, bits=bits, signs_list=signs, group_size=group_size)
    assert bits >= 2, "use_qjl requires total bits >= 2 (at least 1-bit base + 1-bit QJL)"
    k_base, b_base = quant_lloyd_max_rotated(k, bits=bits - 1, signs_list=signs, group_size=group_size)
    r_hat, b_qjl = apply_qjl_1bit_residual(k.float() - k_base, qjl_mode=qjl_mode, seed=seed + 99991)
    return k_base + r_hat, b_base + b_qjl


def quant_turboquant_value(
    v: torch.Tensor,
    *,
    bits: int,
    n_rot: int = 1,
    group_size: int | None = None,
    seed: int = 142,
) -> tuple[torch.Tensor, float]:
    """TurboQuant value encoder: b-bit Lloyd-Max after randomized Walsh-Hadamard rotation."""
    _, H, D = v.shape
    signs = [_rademacher_signs((H, D), seed=seed + 7919 * s, device=v.device) for s in range(n_rot)]
    return quant_lloyd_max_rotated(v, bits=bits, signs_list=signs, group_size=group_size)


# ---------------------------------------------------------------------------
# Variant 3: Sequence-Axis Block Concatenation (B x d) + SVD + Sparse Outliers
# ---------------------------------------------------------------------------

def _quantize_1d_tq(x: torch.Tensor, bits: int, seed: int = 0) -> torch.Tensor:
    """Blockwise randomized Walsh-Hadamard + optimal sphere Lloyd-Max along the last dim."""
    d_dim = x.shape[-1]
    if bits >= 16:
        return x.half().float()
    if bits == 8:
        am = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        return ((x / am) * 448.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * (am / 448.0)
    assert bits in (2, 3, 4), f"Unsupported bits={bits}"
    # Largest power of 2 dividing d_dim (capped at 512); e.g., 256->256, 192->64, 512->512
    hb = 1
    while (hb * 2) <= min(d_dim, 512) and (d_dim % (hb * 2)) == 0:
        hb *= 2
    if hb < 8:
        # Non-divisible length (e.g. arbitrary inlier count): symmetric uniform fallback
        qmax = float((1 << (bits - 1)) - 1)
        sc = (x.abs().amax(dim=-1, keepdim=True) / max(qmax, 1.0)).half().float().clamp_min(1e-8)
        return torch.round(x / sc).clamp(-qmax, qmax) * sc
    s = _rademacher_signs((d_dim,), seed=seed, device=x.device)
    cents_t, bounds_t, _ = compute_sphere_lloyd_max(bits, hb)
    cents = torch.tensor(cents_t, dtype=torch.float32, device=x.device)
    bnds = torch.tensor(bounds_t, dtype=torch.float32, device=x.device)
    orig = x.shape
    y = fwht(x.float() * s, block_size=hb).reshape(-1, d_dim // hb, hb)
    n = y.square().sum(dim=-1, keepdim=True).sqrt().half().float().clamp_min(1e-8)
    z = (y / n) * math.sqrt(hb)
    y_hat = (cents[torch.searchsorted(bnds, z)] * (n / math.sqrt(hb))).reshape(orig)
    return fwht(y_hat, block_size=hb) * s


def _tq_vec_bytes(dim: int, bits: int) -> float:
    if bits >= 16:
        return float(dim * 2)
    if bits == 8:
        return float(dim) + 2.0  # FP8 + FP16 absmax
    hb = 1
    while (hb * 2) <= min(dim, 512) and (dim % (hb * 2)) == 0:
        hb *= 2
    n_groups = (dim / hb) if hb >= 8 else 1.0
    return (dim * bits) / 8.0 + 2.0 * n_groups


def _quantize_svd_factors(
    U: torch.Tensor,   # [B, r]
    S: torch.Tensor,   # [r]
    Vh: torch.Tensor,  # [r, d]
    factor_bits: int,
    u_bits: int | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Reconstruct U @ diag(S) @ Vh with TurboQuant-quantized U (u_bits) and Vh (factor_bits)."""
    if U.shape[1] == 0:
        return torch.zeros((U.shape[0], Vh.shape[1]), dtype=torch.float32, device=U.device)
    ub = 8 if u_bits is None else u_bits
    S_fp16 = S.half().float()
    if factor_bits >= 16 and ub >= 16:
        return (U.half().float() * S_fp16.unsqueeze(0)) @ Vh.half().float()
    # Quantize columns of U ([r, B]) and rows of Vh ([r, d]) via TurboQuant H + Lloyd-Max
    U_q = _quantize_1d_tq(U.t(), ub, seed=seed + 13).t()
    Vh_q = _quantize_1d_tq(Vh, factor_bits, seed=seed + 29)
    return (U_q * S_fp16.unsqueeze(0)) @ Vh_q


@dataclass
class BlockSVDStats:
    n_blocks: int = 0
    total_raw_bytes: float = 0.0
    total_comp_bytes: float = 0.0
    rank_ratios: list[float] = field(default_factory=list)
    outlier_fracs: list[float] = field(default_factory=list)
    fallback_blocks: int = 0
    # Cumulative energy captured at 25%, 37.5%, 50% of block rank
    energy_25: list[float] = field(default_factory=list)
    energy_375: list[float] = field(default_factory=list)
    energy_50: list[float] = field(default_factory=list)
    max_tok_err: list[float] = field(default_factory=list)

    def merge(self, other: "BlockSVDStats") -> None:
        self.n_blocks += other.n_blocks
        self.total_raw_bytes += other.total_raw_bytes
        self.total_comp_bytes += other.total_comp_bytes
        self.rank_ratios.extend(other.rank_ratios)
        self.outlier_fracs.extend(other.outlier_fracs)
        self.fallback_blocks += other.fallback_blocks
        self.energy_25.extend(other.energy_25)
        self.energy_375.extend(other.energy_375)
        self.energy_50.extend(other.energy_50)
        self.max_tok_err.extend(other.max_tok_err)

    def summary(self) -> dict:
        if self.n_blocks == 0:
            return {"n_blocks": 0, "ratio_vs_fp8": 1.0}
        rr = torch.tensor(self.rank_ratios, dtype=torch.float32)
        of = torch.tensor(self.outlier_fracs, dtype=torch.float32)
        me = torch.tensor(self.max_tok_err, dtype=torch.float32)
        return {
            "n_blocks": self.n_blocks,
            "ratio_vs_fp8": round(self.total_raw_bytes / max(self.total_comp_bytes, 1.0), 3),
            "mean_r_over_B": round(float(rr.mean().item()), 3),
            "p90_r_over_B": round(float(torch.quantile(rr, 0.90).item()), 3),
            "mean_outlier_pct": round(100.0 * float(of.mean().item()), 2),
            "fallback_pct": round(100.0 * self.fallback_blocks / self.n_blocks, 1),
            "e25_pct": round(100.0 * sum(self.energy_25) / len(self.energy_25), 2),
            "e375_pct": round(100.0 * sum(self.energy_375) / len(self.energy_375), 2),
            "e50_pct": round(100.0 * sum(self.energy_50) / len(self.energy_50), 2),
            "p95_max_tok_rel_err": round(float(torch.quantile(me, 0.95).item()), 4),
        }


def compress_block_svd(
    x: torch.Tensor,
    *,
    block_size: int = 64,
    mode: str = "adaptive_sparse",  # 'fixed', 'adaptive_pure', 'adaptive_sparse'
    fixed_rank: int | None = None,
    target_ratio: float | None = None,  # for mode=='fixed': auto-pick r hitting target_ratio vs FP8
    tau: float = 0.08,
    factor_bits: int = 8,
    u_bits: int | None = None,      # None -> 8 (legacy FP8 U); 4 or 3 -> TurboQuant H_B + Lloyd-Max U
    fallback_bits: int = 8,         # 8 = exact FP8, 4/3/2 = TurboQuant fallback
    outlier_bits: int = 8,          # 8 = exact FP8 outlier row, 4/3 = TurboQuant outlier row
    rope_unfactored_dim: int = 0,   # e.g., 64 on Q27 keys; 0 on Q27 values and Inkling
    rope_bits: int = 8,             # 8 = FP8 RoPE slice, 4/3/2 = TurboQuant RoPE slice
    refine_inliers: bool = True,
    fp8_scale: float = 1.0,
    seed: int = 777,
) -> tuple[torch.Tensor, BlockSVDStats]:
    """Compress a middle slice x [T_mid, H, D] via Sequence-Axis Block Concatenation SVD x TurboQuant.

    Returns (x_hat, BlockSVDStats). Any trailing partial block (< block_size) stays exact FP8.
    """
    T, H, D = x.shape
    stats = BlockSVDStats()
    if T == 0:
        return x.clone(), stats

    x_out = quant_fp8_e4m3(x, fp8_scale)
    n_full = T // block_size
    if n_full == 0:
        stats.total_raw_bytes = float(T * H * D)
        stats.total_comp_bytes = float(T * H * D)
        return x_out, stats

    # Handle RoPE slice separately if requested (e.g., Q27 first 64 dims of K)
    d_rope = rope_unfactored_dim
    d_eff = D - d_rope
    if d_rope > 0:
        x_rope = x[: n_full * block_size, :, :d_rope]
        if rope_bits < 8:
            signs_r = [_rademacher_signs((H, d_rope), seed=seed + 31, device=x.device)]
            rope_hat, rope_b_th = quant_lloyd_max_rotated(x_rope, bits=rope_bits, signs_list=signs_r)
        else:
            rope_hat = quant_fp8_e4m3(x_rope, fp8_scale)
            rope_b_th = float(d_rope)
        x_out[: n_full * block_size, :, :d_rope] = rope_hat
    else:
        rope_b_th = 0.0

    # Precompute fallback quantization (FP8 or TurboQuant 4/3/2-bit) for body [n_full*B, H, d_eff]
    x_body = x[: n_full * block_size, :, d_rope:]
    if fallback_bits < 8:
        hb = d_eff if (d_eff & (d_eff - 1)) == 0 else 64
        s_fb = _rademacher_signs((H, d_eff), seed=seed + 97, device=x.device)
        y_fb = fwht(x_body.float() * s_fb.unsqueeze(0), block_size=hb)
        cents_t, bounds_t, _ = compute_sphere_lloyd_max(fallback_bits, hb)
        cents = torch.tensor(cents_t, dtype=torch.float32, device=x.device)
        bnds = torch.tensor(bounds_t, dtype=torch.float32, device=x.device)
        yg = y_fb.reshape(n_full * block_size, H, d_eff // hb, hb)
        ng = yg.square().sum(dim=-1, keepdim=True).sqrt().half().float().clamp_min(1e-8)
        zg = (yg / ng) * math.sqrt(hb)
        fb_hat_all = fwht((cents[torch.searchsorted(bnds, zg)] * (ng / math.sqrt(hb))).reshape(n_full * block_size, H, d_eff), block_size=hb) * s_fb.unsqueeze(0)
        fb_bytes_block = block_size * _tq_vec_bytes(d_eff, fallback_bits)
    else:
        fb_hat_all = quant_fp8_e4m3(x_body, fp8_scale)
        fb_bytes_block = float(block_size * d_eff)

    # Precompute outlier quantization (exact FP8 or 4-bit TurboQuant)
    if outlier_bits < 8:
        hb_o = d_eff if (d_eff & (d_eff - 1)) == 0 else 64
        s_ob = _rademacher_signs((H, d_eff), seed=seed + 193, device=x.device)
        y_ob = fwht(x_body.float() * s_ob.unsqueeze(0), block_size=hb_o)
        cents_o, bounds_o, _ = compute_sphere_lloyd_max(outlier_bits, hb_o)
        co = torch.tensor(cents_o, dtype=torch.float32, device=x.device)
        bo = torch.tensor(bounds_o, dtype=torch.float32, device=x.device)
        yo = y_ob.reshape(n_full * block_size, H, d_eff // hb_o, hb_o)
        no = yo.square().sum(dim=-1, keepdim=True).sqrt().half().float().clamp_min(1e-8)
        zo = (yo / no) * math.sqrt(hb_o)
        out_hat_all = fwht((co[torch.searchsorted(bo, zo)] * (no / math.sqrt(hb_o))).reshape(n_full * block_size, H, d_eff), block_size=hb_o) * s_ob.unsqueeze(0)
        bytes_per_outlier = _tq_vec_bytes(d_eff, outlier_bits) + 2.0  # + uint16 token idx
    else:
        out_hat_all = quant_fp8_e4m3(x_body, fp8_scale)
        bytes_per_outlier = float(d_eff) + 2.0

    # Batch SVD over [n_full * H, B, d_eff] on GPU/CPU
    N_blk = n_full * H
    M_all = x_body.reshape(n_full, block_size, H, d_eff).permute(0, 2, 1, 3).reshape(N_blk, block_size, d_eff).float()
    U_all, S_all, Vh_all = torch.linalg.svd(M_all, full_matrices=False)
    max_r = min(block_size, d_eff)

    idx_25 = max(1, int(round(0.25 * max_r)))
    idx_375 = max(1, int(round(0.375 * max_r)))
    idx_50 = max(1, int(round(0.50 * max_r)))

    rec_blocks = torch.empty_like(M_all)
    fb_blocks = fb_hat_all.reshape(n_full, block_size, H, d_eff).permute(0, 2, 1, 3).reshape(N_blk, block_size, d_eff).float()
    out_blocks = out_hat_all.reshape(n_full, block_size, H, d_eff).permute(0, 2, 1, 3).reshape(N_blk, block_size, d_eff).float()

    ub = 8 if u_bits is None else u_bits

    def factor_bytes(r_val: int, n_rows: int) -> float:
        if r_val == 0:
            return 0.0
        # Per rank: U column (n_rows at ub) + Vh row (d_eff at factor_bits) + 2B FP16 sigma
        return float(r_val) * (_tq_vec_bytes(n_rows, ub) + _tq_vec_bytes(d_eff, factor_bits) + 2.0)

    bytes_per_rank_full = _tq_vec_bytes(block_size, ub) + _tq_vec_bytes(d_eff, factor_bits) + 2.0

    # Exact vectorized energy stats across all N_blk blocks at once
    s2_all = S_all.square()  # [N_blk, max_r]
    tot_e_all = s2_all.sum(dim=-1).clamp_min(1e-12)
    stats.energy_25.extend((s2_all[:, :idx_25].sum(dim=-1) / tot_e_all).cpu().tolist())
    stats.energy_375.extend((s2_all[:, :idx_375].sum(dim=-1) / tot_e_all).cpu().tolist())
    stats.energy_50.extend((s2_all[:, :idx_50].sum(dim=-1) / tot_e_all).cpu().tolist())

    row_norms_all = M_all.square().sum(dim=-1).sqrt().clamp_min(1e-6)  # [N_blk, B]

    if mode == "fixed":
        if target_ratio is not None:
            # Auto-select integer rank r hitting target_ratio vs full FP8 block (accounting for RoPE slice)
            target_total_b = float(block_size * D) / target_ratio
            target_body_b = max(bytes_per_rank_full, target_total_b - block_size * rope_b_th)
            r = max(1, min(max_r, int(round(target_body_b / bytes_per_rank_full))))
        else:
            assert fixed_rank is not None
            r = min(fixed_rank, max_r)
        comp_b = factor_bytes(r, block_size)
        for bi in range(N_blk):
            rec_blocks[bi] = _quantize_svd_factors(
                U_all[bi, :, :r], S_all[bi, :r], Vh_all[bi, :r, :], factor_bits, u_bits=ub, seed=seed + bi * 17
            )
        me_all = ((M_all - rec_blocks).square().sum(dim=-1).sqrt() / row_norms_all).amax(dim=-1).cpu().tolist()
        stats.rank_ratios.extend([r / float(block_size)] * N_blk)
        stats.outlier_fracs.extend([0.0] * N_blk)
        stats.max_tok_err.extend(me_all)
        stats.total_comp_bytes += N_blk * (comp_b + block_size * rope_b_th)
        stats.n_blocks += N_blk
        stats.total_raw_bytes += float(N_blk * block_size * D)
    else:
        # Exact Pythagoras identity: ||M[t] - M_r[t]||_2^2 == sum_{j >= r} (U[t, j] * S[j])^2
        us2 = (U_all * S_all.unsqueeze(1)).square()  # [N_blk, B, max_r]
        rem_err2 = us2.flip(-1).cumsum(dim=-1).flip(-1)
        zeros_last = torch.zeros((N_blk, block_size, 1), dtype=torch.float32, device=x.device)
        rem_err2_full = torch.cat([rem_err2, zeros_last], dim=-1)  # [N_blk, B, max_r + 1]
        rel_err_full = rem_err2_full.clamp_min(0.0).sqrt() / row_norms_all.unsqueeze(-1)

        r_vec = torch.arange(max_r + 1, dtype=torch.float32, device=x.device)
        base_b_vec = r_vec * bytes_per_rank_full

        if mode == "adaptive_pure":
            max_err_r = rel_err_full.amax(dim=1)
            tot_b_mat = base_b_vec.unsqueeze(0).expand(N_blk, -1).clone()
            tot_b_mat[:, 0] = fb_bytes_block
            invalid = max_err_r > tau
            invalid[:, 0] = False
            tot_b_mat = tot_b_mat.masked_fill(invalid, float("inf"))
            best_r_all = tot_b_mat.argmin(dim=-1).cpu().tolist()
            best_b_all = tot_b_mat.amin(dim=-1).cpu().tolist()
            out_masks_all = None
        elif mode == "adaptive_sparse":
            out_masks_full = rel_err_full > tau
            n_out_mat = out_masks_full.sum(dim=1).float()
            mask_oh = torch.where(n_out_mat > 0.0, float(block_size) / 8.0, 0.0)
            tot_b_mat = base_b_vec.unsqueeze(0) + n_out_mat * bytes_per_outlier + mask_oh
            tot_b_mat[:, 0] = fb_bytes_block
            best_r_t = tot_b_mat.argmin(dim=-1)
            best_b_all = tot_b_mat.gather(1, best_r_t.unsqueeze(1)).squeeze(1).cpu().tolist()
            best_r_all = best_r_t.cpu().tolist()
            idx_gather = best_r_t.view(N_blk, 1, 1).expand(N_blk, block_size, 1)
            out_masks_all = out_masks_full.gather(2, idx_gather).squeeze(2)
        else:
            raise ValueError(f"Unknown block SVD mode={mode}")

        for bi in range(N_blk):
            best_r = best_r_all[bi]
            best_b = best_b_all[bi]
            if best_r == 0:
                rec_blocks[bi] = fb_blocks[bi]
                stats.fallback_blocks += 1
                n_out_final = 0
            else:
                best_hat = _quantize_svd_factors(
                    U_all[bi, :, :best_r], S_all[bi, :best_r], Vh_all[bi, :best_r, :],
                    factor_bits, u_bits=ub, seed=seed + bi * 17,
                )
                if out_masks_all is not None:
                    best_out_mask = out_masks_all[bi]
                    n_out_cur = int(best_out_mask.sum().item())
                    if refine_inliers and 0 < n_out_cur < block_size - best_r:
                        inlier_mask = ~best_out_mask
                        M_in = M_all[bi][inlier_mask]
                        Ui, Si, Vhi = torch.linalg.svd(M_in, full_matrices=False)
                        ri = min(best_r, Si.numel())
                        M_in_exact = (Ui[:, :ri] * Si[:ri].unsqueeze(0)) @ Vhi[:ri, :]
                        rel_in = (M_in - M_in_exact).square().sum(dim=-1).sqrt() / row_norms_all[bi][inlier_mask]
                        new_out_local = rel_in > tau
                        n_out_ref = n_out_cur + int(new_out_local.sum().item())
                        ref_b = (
                            factor_bytes(ri, block_size - n_out_cur)
                            + n_out_ref * bytes_per_outlier
                            + (block_size / 8.0)
                        )
                        if ref_b < best_b:
                            M_in_hat = _quantize_svd_factors(
                                Ui[:, :ri], Si[:ri], Vhi[:ri, :], factor_bits, u_bits=ub, seed=seed + bi * 17 + 5
                            )
                            cand_hat = best_hat.clone()
                            cand_hat[inlier_mask] = M_in_hat
                            comb_out = best_out_mask.clone()
                            inlier_idx = torch.nonzero(inlier_mask, as_tuple=False).squeeze(-1)
                            comb_out[inlier_idx[new_out_local]] = True
                            best_hat = cand_hat
                            best_out_mask = comb_out
                            best_b = ref_b
                            n_out_cur = n_out_ref
                    if n_out_cur > 0:
                        best_hat = torch.where(best_out_mask.unsqueeze(-1), out_blocks[bi], best_hat)
                    n_out_final = n_out_cur
                else:
                    n_out_final = 0
                rec_blocks[bi] = best_hat

            stats.rank_ratios.append(best_r / float(block_size))
            stats.outlier_fracs.append(n_out_final / float(block_size))
            stats.total_comp_bytes += best_b + block_size * rope_b_th

        me_all = ((M_all - rec_blocks).square().sum(dim=-1).sqrt() / row_norms_all).amax(dim=-1).cpu().tolist()
        stats.max_tok_err.extend(me_all)
        stats.n_blocks += N_blk
        stats.total_raw_bytes += float(N_blk * block_size * D)

    # Scatter reconstructed full blocks back into x_out
    x_out[: n_full * block_size, :, d_rope:] = (
        rec_blocks.reshape(n_full, H, block_size, d_eff).permute(0, 2, 1, 3).reshape(n_full * block_size, H, d_eff)
    )
    # Account for exact trailing partial block (< block_size)
    rem = T - n_full * block_size
    if rem > 0:
        stats.total_raw_bytes += float(rem * H * D)
        stats.total_comp_bytes += float(rem * H * D)
    return x_out, stats


# ---------------------------------------------------------------------------
# Unified Sequence KV Compressor (with Exact-FP8 Sinks + Recent Window)
# ---------------------------------------------------------------------------

@dataclass
class KVMethodSpec:
    name: str
    family: str  # 'fp8', 'k8v4', 'turboquant', 'block_svd', 'twostage'
    n_sink: int = 4
    n_recent: int = 64
    # TurboQuant options
    k_bits: int = 4
    v_bits: int = 4
    k_qjl: bool = False
    n_rot: int = 1
    qjl_mode: str = "hadamard"
    group_size: int | None = None
    # Block-SVD options
    block_size: int = 64
    svd_mode: str = "adaptive_sparse"
    fixed_rank: int | None = None
    target_ratio: float | None = None
    tau: float = 0.08
    factor_bits: int = 8
    u_bits: int | None = None
    fallback_bits: int = 8
    outlier_bits: int = 8
    rope_bits: int = 8
    k_only_svd: bool = False
    v_fallback_tq_bits: int = 4
    # Two-Stage options
    stage1_type: str = "qjl1"       # 'qjl1', 'qjl2', 'quest'
    page_size: int = 16
    top_frac: float = 0.25          # fraction of middle pages fetched exact FP8 (or K6V4)
    twostage_hybrid: bool = False   # False = drop unselected pages, True = coarse Stage-1 fallback
    stage2_k_bits: int = 8          # 8 = exact FP8 Stage-2 entries; 6 = TurboQuant K6V4 Stage-2 entries
    stage2_v_bits: int = 8          # 8 = exact FP8 Stage-2 entries; 4 = TurboQuant K6V4 Stage-2 entries


def compress_kv_pair(
    k: torch.Tensor,          # [T, H_kv, D] float32/fp16
    v: torch.Tensor,          # [T, H_kv, D]
    spec: KVMethodSpec,
    *,
    k_fp8_scale: float = 1.0,
    v_fp8_scale: float = 1.0,
    rope_dim: int = 0,
    layer_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Compress full sequence (K, V) according to `spec` (for non-twostage methods).

    Returns (k_hat, v_hat, meta_dict_with_exact_bytes).
    """
    T, H, D = k.shape
    k_fp8 = quant_fp8_e4m3(k, k_fp8_scale)
    v_fp8 = quant_fp8_e4m3(v, v_fp8_scale)

    raw_bytes = float(T * H * 2 * D)
    if spec.family == "fp8":
        return k_fp8, v_fp8, {"raw_bytes": raw_bytes, "comp_bytes": raw_bytes}

    s0 = min(spec.n_sink, T)
    s1 = max(s0, T - spec.n_recent)
    n_mid = s1 - s0
    exact_bytes = float((T - n_mid) * H * 2 * D)

    if n_mid <= 0:
        return k_fp8, v_fp8, {"raw_bytes": raw_bytes, "comp_bytes": raw_bytes}

    k_out = k_fp8.clone()
    v_out = v_fp8.clone()
    km = k[s0:s1]
    vm = v[s0:s1]

    meta: dict = {"raw_bytes": raw_bytes}

    if spec.family == "k8v4":
        v_out[s0:s1] = quant_h32_int4_g32(vm)
        k_b = float(D)
        v_b = float(D // 2 + 2 * (D // 32))
        meta["comp_bytes"] = exact_bytes + n_mid * H * (k_b + v_b)
        return k_out, v_out, meta

    if spec.family == "turboquant":
        k_hat_m, k_b = quant_turboquant_key(
            km,
            bits=spec.k_bits,
            use_qjl=spec.k_qjl,
            n_rot=spec.n_rot,
            qjl_mode=spec.qjl_mode,
            group_size=spec.group_size,
            seed=1009 + layer_seed * 97,
        )
        v_hat_m, v_b = quant_turboquant_value(
            vm,
            bits=spec.v_bits,
            n_rot=spec.n_rot,
            group_size=spec.group_size,
            seed=2009 + layer_seed * 97,
        )
        k_out[s0:s1] = k_hat_m
        v_out[s0:s1] = v_hat_m
        meta["comp_bytes"] = exact_bytes + n_mid * H * (k_b + v_b)
        meta["k_bytes_per_th"] = k_b
        meta["v_bytes_per_th"] = v_b
        return k_out, v_out, meta

    if spec.family == "block_svd":
        k_hat_m, st_k = compress_block_svd(
            km,
            block_size=spec.block_size,
            mode=spec.svd_mode,
            fixed_rank=spec.fixed_rank,
            target_ratio=spec.target_ratio,
            tau=spec.tau,
            factor_bits=spec.factor_bits,
            u_bits=spec.u_bits,
            fallback_bits=spec.fallback_bits,
            outlier_bits=spec.outlier_bits,
            rope_unfactored_dim=rope_dim,
            rope_bits=spec.rope_bits,
            fp8_scale=k_fp8_scale,
            seed=3009 + layer_seed * 97,
        )
        k_out[s0:s1] = k_hat_m
        if spec.k_only_svd:
            v_hat_m, v_b = quant_turboquant_value(vm, bits=spec.v_fallback_tq_bits, n_rot=1, seed=4009 + layer_seed * 97)
            v_out[s0:s1] = v_hat_m
            st_v = BlockSVDStats(
                n_blocks=1,
                total_raw_bytes=float(n_mid * H * D),
                total_comp_bytes=float(n_mid * H * v_b),
                rank_ratios=[0.0],
                outlier_fracs=[0.0],
                fallback_blocks=1,
                energy_25=[0.0],
                energy_375=[0.0],
                energy_50=[0.0],
                max_tok_err=[0.0],
            )
        else:
            v_hat_m, st_v = compress_block_svd(
                vm,
                block_size=spec.block_size,
                mode=spec.svd_mode,
                fixed_rank=spec.fixed_rank,
                target_ratio=spec.target_ratio,
                tau=spec.tau,
                factor_bits=spec.factor_bits,
                u_bits=spec.u_bits,
                fallback_bits=spec.fallback_bits,
                outlier_bits=spec.outlier_bits,
                rope_unfactored_dim=0,
                fp8_scale=v_fp8_scale,
                seed=4009 + layer_seed * 97,
            )
            v_out[s0:s1] = v_hat_m
        meta["comp_bytes"] = exact_bytes + st_k.total_comp_bytes + st_v.total_comp_bytes
        meta["svd_k"] = st_k
        meta["svd_v"] = st_v
        return k_out, v_out, meta

    raise ValueError(f"Unsupported spec.family={spec.family} in compress_kv_pair")


# ---------------------------------------------------------------------------
# Two-Stage QJL / Quest Routing Attention Simulator
# ---------------------------------------------------------------------------

def twostage_causal_attention(
    q: torch.Tensor,          # [T, H_q, D] float32
    k_fp8: torch.Tensor,      # [T, H_kv, D] float32 (exact FP8 dequantized)
    v_fp8: torch.Tensor,      # [T, H_kv, D] float32
    spec: KVMethodSpec,
    *,
    scale: float,
    rel_bias: torch.Tensor | None = None,  # optional [H_q, T, T] additive bias (Inkling)
    sinks: torch.Tensor | None = None,     # optional [T, H_q] learned sink logit (Inkling)
    layer_seed: int = 0,
) -> tuple[torch.Tensor, dict]:
    """Exact causal Two-Stage attention simulation with Stage-1 VRAM sketch + Stage-2 top-k pages.

    Returns (attn_out [T, H_q, D], stats_dict with VRAM index compression & attention-mass recall).
    """
    T, H_q, D = q.shape
    H_kv = k_fp8.shape[1]
    G = H_q // H_kv
    P = spec.page_size
    n_sink = min(spec.n_sink, T)
    n_recent = spec.n_recent

    # Build Stage-1 compact key sketch on VRAM
    if spec.stage1_type == "qjl1":
        # Pure 1-bit QJL on k (no base bits): D/8 + 2 bytes per token/head
        k_s1, s1_bytes_th = apply_qjl_1bit_residual(k_fp8, qjl_mode=spec.qjl_mode, seed=5009 + layer_seed * 97)
        quest_bounds = None
    elif spec.stage1_type == "qjl2":
        # 1-bit Lloyd-Max + 1-bit QJL: D/4 + 4 bytes per token/head
        k_s1, s1_bytes_th = quant_turboquant_key(
            k_fp8, bits=2, use_qjl=True, n_rot=1, qjl_mode=spec.qjl_mode, seed=5009 + layer_seed * 97
        )
        quest_bounds = None
    elif spec.stage1_type == "quest":
        # Per-page [min_k, max_k] bounding box: 2*D bytes per P tokens = 2*D/P bytes/tok/head
        n_pages_all = (T + P - 1) // P
        pad = n_pages_all * P - T
        k_pad = F.pad(k_fp8, (0, 0, 0, 0, 0, pad)) if pad > 0 else k_fp8
        k_pg = k_pad.view(n_pages_all, P, H_kv, D)
        k_min = k_pg.amin(dim=1)  # [N_p, H_kv, D]
        k_max = k_pg.amax(dim=1)  # [N_p, H_kv, D]
        quest_bounds = (k_min, k_max)
        k_s1 = None
        s1_bytes_th = (2.0 * D) / float(P)
    else:
        raise ValueError(f"Unknown stage1_type={spec.stage1_type}")

    # Optional Stage-2 quantization (e.g., indexed entries stored in TurboQuant K6V4 instead of FP8!)
    if spec.stage2_k_bits < 8:
        k_s2, s2_k_b = quant_turboquant_key(
            k_fp8, bits=spec.stage2_k_bits, use_qjl=False, n_rot=spec.n_rot, seed=7009 + layer_seed * 97
        )
        # Keep sinks exact FP8
        k_s2[:n_sink] = k_fp8[:n_sink]
    else:
        k_s2, s2_k_b = k_fp8, float(D)
    if spec.stage2_v_bits < 8:
        v_s2, s2_v_b = quant_turboquant_value(
            v_fp8, bits=spec.stage2_v_bits, n_rot=spec.n_rot, seed=8009 + layer_seed * 97
        )
        v_s2[:n_sink] = v_fp8[:n_sink]
    else:
        v_s2, s2_v_b = v_fp8, float(D)

    # Optional coarse V for hybrid mode (2-bit TurboQuant V)
    v_s1 = None
    if spec.twostage_hybrid:
        v_s1, v_s1_b = quant_turboquant_value(v_fp8, bits=2, n_rot=1, seed=6009 + layer_seed * 97)
        s1_bytes_th += v_s1_b

    causal_mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=q.device), diagonal=1)
    out = torch.empty((T, H_q, D), dtype=torch.float32, device=q.device)

    recall_sum = 0.0
    recall_cnt = 0
    fetched_frac_sum = 0.0
    fetched_cnt = 0

    for g in range(H_kv):
        qg = q[:, g * G : (g + 1) * G, :]   # [T, G, D]
        kg_ref = k_fp8[:, g, :]              # [T, D] exact FP8 reference for recall check
        kg = k_s2[:, g, :]                   # [T, D] Stage-2 indexed key (FP8 or K6V4)
        vg = v_s2[:, g, :]                   # [T, D] Stage-2 indexed value (FP8 or K6V4)

        # Exact FP8 reference logits for recall diagnostic
        logits_ref = torch.einsum("tgd,sd->gts", qg, kg_ref) * scale
        if rel_bias is not None:
            logits_ref = logits_ref + rel_bias[g * G : (g + 1) * G]
        logits_ref_masked = logits_ref.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        if sinks is not None:
            sk_g = sinks[:, g * G : (g + 1) * G].t().unsqueeze(-1)  # [G, T, 1]
            p_ref = torch.softmax(torch.cat([logits_ref_masked, sk_g], dim=-1), dim=-1)[..., :-1]
        else:
            p_ref = torch.softmax(logits_ref_masked, dim=-1)

        # Stage-2 logits (exact FP8 or K6V4 indexed entries!)
        if spec.stage2_k_bits < 8:
            logits_exact = torch.einsum("tgd,sd->gts", qg, kg) * scale
            if rel_bias is not None:
                logits_exact = logits_exact + rel_bias[g * G : (g + 1) * G]
        else:
            logits_exact = logits_ref

        # Stage-1 page scores [T, N_pages] (shared across G query heads in KV group)
        n_pages = (T + P - 1) // P
        if quest_bounds is not None:
            k_min_g = quest_bounds[0][:, g, :]  # [N_p, D]
            k_max_g = quest_bounds[1][:, g, :]  # [N_p, D]
            # Quest upper bound: sum_d max(q_d * k_min_d, q_d * k_max_d)
            q_pos = qg.clamp_min(0.0)
            q_neg = qg.clamp_max(0.0)
            pg_sc = (torch.einsum("tgd,pd->gtp", q_pos, k_max_g) + torch.einsum("tgd,pd->gtp", q_neg, k_min_g)) * scale
            if rel_bias is not None:
                pad = n_pages * P - T
                rb_g = rel_bias[g * G : (g + 1) * G]
                rb_pad = F.pad(rb_g, (0, pad), value=float("-inf")) if pad > 0 else rb_g
                pg_sc = pg_sc + rb_pad.view(G, T, n_pages, P).amax(dim=3)
            # Max across G query heads in group -> [T, N_p]
            page_scores = pg_sc.amax(dim=0)
            logits_s1 = None
        else:
            assert k_s1 is not None
            logits_s1 = torch.einsum("tgd,sd->gts", qg, k_s1[:, g, :]) * scale
            if rel_bias is not None:
                logits_s1 = logits_s1 + rel_bias[g * G : (g + 1) * G]
            # Aggregate per-page max score across tokens in page and across G query heads
            pad = n_pages * P - T
            ls1_pad = F.pad(logits_s1, (0, pad), value=float("-inf")) if pad > 0 else logits_s1
            page_scores = ls1_pad.view(G, T, n_pages, P).amax(dim=(0, 3))  # [T, N_p]

        # Vectorized exact causal page selection across all T queries (zero Python loops!)
        t_idx = torch.arange(T, device=q.device)          # [T]
        s_idx = torch.arange(T, device=q.device)          # [T]
        p_idx = torch.arange(n_pages, device=q.device)    # [N_p]
        rec_start = (t_idx - n_recent + 1).clamp_min(0)   # [T]
        p_start = n_sink // P

        is_cand = (p_idx.unsqueeze(0) >= p_start) & ((p_idx.unsqueeze(0) * P) < rec_start.unsqueeze(1))  # [T, N_p]
        n_cand = is_cand.sum(dim=-1)  # [T]
        k_keep = torch.where(n_cand > 0, torch.ceil(spec.top_frac * n_cand.float()).long().clamp_min(1), torch.zeros_like(n_cand))

        cand_scores = page_scores.masked_fill(~is_cand, float("-inf"))
        order = torch.argsort(cand_scores, dim=-1, descending=True)  # [T, N_p]
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, p_idx.unsqueeze(0).expand(T, n_pages))
        sel_pages = is_cand & (ranks < k_keep.unsqueeze(1))  # [T, N_p]

        keep_mid_pages = sel_pages.repeat_interleave(P, dim=1)[:, :T]  # [T, T]
        is_causal = s_idx.unsqueeze(0) <= t_idx.unsqueeze(1)
        is_sink_or_rec = is_causal & ((s_idx.unsqueeze(0) < n_sink) | (s_idx.unsqueeze(0) >= rec_start.unsqueeze(1)))
        mid_region = (s_idx.unsqueeze(0) >= n_sink) & (s_idx.unsqueeze(0) < rec_start.unsqueeze(1))
        keep_exact = is_sink_or_rec | (keep_mid_pages & mid_region)

        # Vectorized middle-region attention-mass recall & exact fetch fraction diagnostics
        has_mid = n_cand > 0  # [T]
        if bool(has_mid.any().item()):
            mid_mass = (p_ref * mid_region.unsqueeze(0).float()).sum(dim=-1)  # [G, T]
            kept_mass = (p_ref * (mid_region & keep_exact).unsqueeze(0).float()).sum(dim=-1)  # [G, T]
            valid_m = (mid_mass > 1e-4) & has_mid.unsqueeze(0)
            if bool(valid_m.any().item()):
                recall_sum += float((kept_mass[valid_m] / mid_mass[valid_m]).sum().item())
                recall_cnt += int(valid_m.sum().item())
            tok_fetch = (keep_exact & is_causal).sum(dim=-1).float() / (t_idx.float() + 1.0)  # [T]
            fetched_frac_sum += float(tok_fetch[has_mid].sum().item())
            fetched_cnt += int(has_mid.sum().item())

        # Compute Stage-2 attention output
        if spec.twostage_hybrid and logits_s1 is not None and v_s1 is not None:
            logits_comb = torch.where(keep_exact.unsqueeze(0), logits_exact, logits_s1)
            logits_comb = logits_comb.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
            if sinks is not None:
                sk_g = sinks[:, g * G : (g + 1) * G].t().unsqueeze(-1)
                probs = torch.softmax(torch.cat([logits_comb, sk_g], dim=-1), dim=-1)[..., :-1]
            else:
                probs = torch.softmax(logits_comb, dim=-1)
            p_ex = probs * keep_exact.unsqueeze(0).float()
            p_bg = probs * (~keep_exact).unsqueeze(0).float()
            og = torch.einsum("gts,sd->tgd", p_ex, vg) + torch.einsum("gts,sd->tgd", p_bg, v_s1[:, g, :])
        else:
            logits_sp = logits_exact.masked_fill((causal_mask | (~keep_exact)).unsqueeze(0), float("-inf"))
            if sinks is not None:
                sk_g = sinks[:, g * G : (g + 1) * G].t().unsqueeze(-1)
                probs = torch.softmax(torch.cat([logits_sp, sk_g], dim=-1), dim=-1)[..., :-1]
            else:
                probs = torch.softmax(logits_sp, dim=-1)
            og = torch.einsum("gts,sd->tgd", probs, vg)

        out[:, g * G : (g + 1) * G, :] = og

    # VRAM footprint = Stage-1 index for cold tokens + Stage-2 format for recent + exact FP8 sinks
    n_rec_vram = min(max(0, T - n_sink), n_recent)
    n_cold_vram = max(0, T - n_sink - n_rec_vram)
    vram_bytes = (
        float(n_sink * H_kv * 2 * D)
        + float(n_rec_vram * H_kv * (s2_k_b + s2_v_b))
        + float(n_cold_vram * H_kv * s1_bytes_th)
    )
    raw_bytes = float(T * H_kv * 2 * D)
    return out, {
        "raw_bytes": raw_bytes,
        "vram_bytes": vram_bytes,
        "vram_index_ratio_vs_fp8": (2.0 * D) / max(s1_bytes_th, 1e-6),
        "stage2_ratio_vs_fp8": (2.0 * D) / max(s2_k_b + s2_v_b, 1e-6),
        "mid_mass_recall": (recall_sum / recall_cnt) if recall_cnt > 0 else 1.0,
        "avg_exact_fetch_frac": (fetched_frac_sum / fetched_cnt) if fetched_cnt > 0 else 1.0,
    }


# ---------------------------------------------------------------------------
# Default Benchmark Suite Definitions
# ---------------------------------------------------------------------------

def default_eval_specs(n_sink: int = 4, n_recent: int = 64) -> list[KVMethodSpec]:
    """Curated apples-to-apples suite covering TurboQuant, Variant 3 Block-SVD, and Two-Stage QJL."""
    return [
        KVMethodSpec(name="fp8_kv", family="fp8", n_sink=0, n_recent=0),
        KVMethodSpec(name="k8v4_h32", family="k8v4", n_sink=n_sink, n_recent=n_recent),
        # --- TurboQuant family (full H_d + optimal sphere Lloyd-Max +/- 1-bit QJL) ---
        KVMethodSpec(name="tq_k4v4_raw", family="turboquant", n_sink=0, n_recent=0, k_bits=4, v_bits=4, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k4v4_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=4, v_bits=4, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k4v4_2rot_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=4, v_bits=4, k_qjl=False, n_rot=2),
        KVMethodSpec(name="tq_k3qjl_v4_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=4, v_bits=4, k_qjl=True, n_rot=1, qjl_mode="hadamard"),
        KVMethodSpec(name="tq_k3qjlG_v4_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=4, v_bits=4, k_qjl=True, n_rot=1, qjl_mode="gauss"),
        KVMethodSpec(name="tq_k3v3_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=3, v_bits=3, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k2qjl_v3_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=3, v_bits=3, k_qjl=True, n_rot=1, qjl_mode="hadamard"),
        # --- Variant 3: Sequence-axis Block Concatenation SVD + Adaptive Sparse Outliers ---
        KVMethodSpec(name="bsvd64_fix24_fp8", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=64, svd_mode="fixed", fixed_rank=24, factor_bits=8),
        KVMethodSpec(name="bsvd64_adp_t08_fp8", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=64, svd_mode="adaptive_sparse", tau=0.08, factor_bits=8, fallback_bits=8),
        KVMethodSpec(name="bsvd64_adp_t08_f4", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=64, svd_mode="adaptive_sparse", tau=0.08, factor_bits=4, fallback_bits=4, rope_bits=4),
        KVMethodSpec(name="bsvd128_adp_t08_f4", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=128, svd_mode="adaptive_sparse", tau=0.08, factor_bits=4, fallback_bits=4, rope_bits=4),
        KVMethodSpec(name="bsvd64_adp_t12_f4", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=64, svd_mode="adaptive_sparse", tau=0.12, factor_bits=4, fallback_bits=4, rope_bits=4),
        # --- Two-Stage QJL & Quest Routing (VRAM index + exact sparse FP8 Stage-2 fetch) ---
        KVMethodSpec(name="ts_qjl1_p16_25pct", family="twostage", n_sink=n_sink, n_recent=n_recent, stage1_type="qjl1", page_size=16, top_frac=0.25, twostage_hybrid=False),
        KVMethodSpec(name="ts_qjl2_p16_25pct", family="twostage", n_sink=n_sink, n_recent=n_recent, stage1_type="qjl2", page_size=16, top_frac=0.25, twostage_hybrid=False),
        KVMethodSpec(name="ts_qjl2_p16_12pct", family="twostage", n_sink=n_sink, n_recent=n_recent, stage1_type="qjl2", page_size=16, top_frac=0.125, twostage_hybrid=False),
        KVMethodSpec(name="ts_qjl2_p16_12hyb", family="twostage", n_sink=n_sink, n_recent=n_recent, stage1_type="qjl2", page_size=16, top_frac=0.125, twostage_hybrid=True),
        KVMethodSpec(name="ts_quest_p16_25pct", family="twostage", n_sink=n_sink, n_recent=n_recent, stage1_type="quest", page_size=16, top_frac=0.25, twostage_hybrid=False),
    ]


def extreme_crossover_specs(n_sink: int = 4, n_recent: int = 64) -> list[KVMethodSpec]:
    """Extreme VRAM-only 2.6x-4.5x crossover sweep: Pure TurboQuant (3b->2b) vs Stacked Block-SVD x TurboQuant."""
    return [
        # --- Pure TurboQuant 4b -> 3b -> 3b/2b -> 2b/2b frontier ---
        KVMethodSpec(name="fp8_kv", family="fp8", n_sink=0, n_recent=0),
        KVMethodSpec(name="tq_k4v4_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=4, v_bits=4, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k3v3_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=3, v_bits=3, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k3v2_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=3, v_bits=2, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k2v3_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=2, v_bits=3, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k2qjl_v2_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=3, v_bits=2, k_qjl=True, n_rot=1, qjl_mode="hadamard"),
        KVMethodSpec(name="tq_k2v2_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=2, v_bits=2, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k1qjl_v2_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=2, v_bits=2, k_qjl=True, n_rot=1, qjl_mode="hadamard"),
        # --- Stacked Block-SVD x TurboQuant (BOTH U and Vh in H + 4b/3b Lloyd-Max) sweeping B & target ratio ---
        KVMethodSpec(name="bsvd128_tq4_3x", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=128, svd_mode="fixed", target_ratio=3.0, factor_bits=4, u_bits=4, rope_bits=3),
        KVMethodSpec(name="bsvd256_tq4_3x", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=256, svd_mode="fixed", target_ratio=3.0, factor_bits=4, u_bits=4, rope_bits=3),
        KVMethodSpec(name="bsvd512_tq4_3x", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=512, svd_mode="fixed", target_ratio=3.0, factor_bits=4, u_bits=4, rope_bits=3),
        KVMethodSpec(name="bsvd256_tq4_38x", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=256, svd_mode="fixed", target_ratio=3.8, factor_bits=4, u_bits=4, rope_bits=2),
        KVMethodSpec(name="bsvd512_tq4_38x", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=512, svd_mode="fixed", target_ratio=3.8, factor_bits=4, u_bits=4, rope_bits=2),
        KVMethodSpec(name="bsvd512_tq3_45x", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=512, svd_mode="fixed", target_ratio=4.5, factor_bits=3, u_bits=4, rope_bits=2),
        # --- Adaptive Block-SVD + Sparse Outliers stacked on TurboQuant-4b (competing directly vs 3b / 2b fallback!) ---
        KVMethodSpec(name="bsvd256_adp_t22_tq4", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=256, svd_mode="adaptive_sparse", tau=0.22, factor_bits=4, u_bits=4, outlier_bits=4, fallback_bits=3, rope_bits=3),
        KVMethodSpec(name="bsvd256_adp_t30_tq4", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=256, svd_mode="adaptive_sparse", tau=0.30, factor_bits=4, u_bits=4, outlier_bits=4, fallback_bits=2, rope_bits=2),
        KVMethodSpec(name="bsvd512_adp_t30_tq4", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=512, svd_mode="adaptive_sparse", tau=0.30, factor_bits=4, u_bits=4, outlier_bits=4, fallback_bits=2, rope_bits=2),
        KVMethodSpec(name="bsvd512_ksvd_t28_v3", family="block_svd", n_sink=n_sink, n_recent=n_recent, block_size=512, svd_mode="adaptive_sparse", tau=0.28, factor_bits=4, u_bits=4, outlier_bits=4, fallback_bits=2, rope_bits=3, k_only_svd=True, v_fallback_tq_bits=3),
    ]


def k6v4_serving_specs(n_sink: int = 4, n_recent: int = 64) -> list[KVMethodSpec]:
    """Focused verification suite for selectable TurboQuant K6V4 and K6V4-indexed Two-Stage QJL Hybrid."""
    return [
        KVMethodSpec(name="fp8_kv", family="fp8", n_sink=0, n_recent=0),
        KVMethodSpec(name="k8v4_h32", family="k8v4", n_sink=n_sink, n_recent=n_recent),
        KVMethodSpec(name="tq_k4v4_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=4, v_bits=4, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k6v4_raw", family="turboquant", n_sink=0, n_recent=0, k_bits=6, v_bits=4, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k6v4_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=6, v_bits=4, k_qjl=False, n_rot=1),
        KVMethodSpec(name="tq_k6v4_2rot_sr", family="turboquant", n_sink=n_sink, n_recent=n_recent, k_bits=6, v_bits=4, k_qjl=False, n_rot=2),
        KVMethodSpec(name="ts_qjl2_12hyb_fp8", family="twostage", n_sink=n_sink, n_recent=n_recent, stage1_type="qjl2", page_size=16, top_frac=0.125, twostage_hybrid=True, stage2_k_bits=8, stage2_v_bits=8),
        KVMethodSpec(name="ts_qjl2_12hyb_k6v4", family="twostage", n_sink=n_sink, n_recent=n_recent, stage1_type="qjl2", page_size=16, top_frac=0.125, twostage_hybrid=True, stage2_k_bits=6, stage2_v_bits=4, n_rot=1),
        KVMethodSpec(name="ts_qjl2_25hyb_k6v4", family="twostage", n_sink=n_sink, n_recent=n_recent, stage1_type="qjl2", page_size=16, top_frac=0.25, twostage_hybrid=True, stage2_k_bits=6, stage2_v_bits=4, n_rot=1),
        KVMethodSpec(name="ts_qjl2_25pct_k6v4", family="twostage", n_sink=n_sink, n_recent=n_recent, stage1_type="qjl2", page_size=16, top_frac=0.25, twostage_hybrid=False, stage2_k_bits=6, stage2_v_bits=4, n_rot=1),
    ]


# ---------------------------------------------------------------------------
# Shared Logit Evaluation Metrics (Overall + Needle-Answer Suffix)
# ---------------------------------------------------------------------------

class LogitMetricsAccumulator:
    """Memory-safe streaming next-token ΔNLL / KL / Top-1 / Needle-suffix accumulator."""

    def __init__(self) -> None:
        self.kl_chunks: list[torch.Tensor] = []
        self.dnll_chunks: list[torch.Tensor] = []
        self.needle_dnll_chunks: list[torch.Tensor] = []
        self.top1_ok = 0
        self.total_pos = 0
        self.needle_top1_ok = 0
        self.needle_pos = 0

    def update(
        self,
        logits_ref: torch.Tensor,   # [T_chunk, V] float32 (already sliced to predicting positions)
        logits_test: torch.Tensor,  # [T_chunk, V] float32
        targets: torch.Tensor,      # [T_chunk] long
        needle_mask: torch.Tensor | None = None,  # [T_chunk] bool
    ) -> None:
        r = logits_ref.float()
        t = logits_test.float()
        tgt = targets.long().to(r.device)
        log_pr = F.log_softmax(r, dim=-1)
        log_pt = F.log_softmax(t, dim=-1)
        pr = log_pr.exp()
        kl = (pr * (log_pr - log_pt)).sum(dim=-1)
        nll_r = -log_pr.gather(1, tgt.unsqueeze(1)).squeeze(1)
        nll_t = -log_pt.gather(1, tgt.unsqueeze(1)).squeeze(1)
        dnll = nll_t - nll_r
        t1 = r.argmax(dim=-1) == t.argmax(dim=-1)

        self.kl_chunks.append(kl.detach().cpu())
        self.dnll_chunks.append(dnll.detach().cpu())
        self.top1_ok += int(t1.sum().item())
        self.total_pos += int(r.shape[0])

        if needle_mask is not None and bool(needle_mask.any().item()):
            nm = needle_mask.to(r.device)
            self.needle_dnll_chunks.append(dnll[nm].detach().cpu())
            self.needle_top1_ok += int(t1[nm].sum().item())
            self.needle_pos += int(nm.sum().item())

    def summary(self) -> dict:
        if self.total_pos == 0:
            return {"dnll": 0.0, "kl_mean": 0.0, "kl_p95": 0.0, "top1_pct": 100.0, "n_pos": 0}
        kl_cat = torch.cat(self.kl_chunks)
        dnll_cat = torch.cat(self.dnll_chunks)
        res = {
            "dnll": round(float(dnll_cat.mean().item()), 6),
            "kl_mean": round(float(kl_cat.mean().item()), 6),
            "kl_p95": round(float(torch.quantile(kl_cat, 0.95).item()), 5),
            "top1_pct": round(100.0 * self.top1_ok / self.total_pos, 2),
            "n_pos": self.total_pos,
        }
        if self.needle_pos > 0:
            nd = torch.cat(self.needle_dnll_chunks)
            res["needle_dnll"] = round(float(nd.mean().item()), 6)
            res["needle_top1_pct"] = round(100.0 * self.needle_top1_ok / self.needle_pos, 2)
            res["needle_pos"] = self.needle_pos
        return res


def compute_logit_metrics(
    logits_ref: list[torch.Tensor],
    logits_test: list[torch.Tensor],
    ids_list: list[torch.Tensor],
    needle_tail_lens: list[int],
) -> dict:
    """Compute exact next-token ΔNLL, KL, Top-1 match, and Needle-Answer Suffix ΔNLL."""
    acc = LogitMetricsAccumulator()
    for lr, lt, ids, ntail in zip(logits_ref, logits_test, ids_list, needle_tail_lens):
        n_pos = lr.shape[0] - 1
        nm = None
        if ntail > 0:
            nm = torch.zeros((n_pos,), dtype=torch.bool)
            nm[-min(ntail, n_pos) :] = True
        acc.update(lr[:-1], lt[:-1], ids[1:], nm)
    return acc.summary()
