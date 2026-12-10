#!/usr/bin/env python3
"""Bit-exact offline quality & modular-chain wrap-margin profiler for Volta sm_70 packed prefill kernels.

Models every packed GEMM scheme in `bench/proto_pack_v100.cu` with bit-exact:
  - Online 5-stage `H_32` Walsh-Hadamard rotation (`fwht32`) on activations and weights
  - Exact TP=4 row-parallel K-sharding (`down_proj`: 4x4352, `gdn/attn out`: 4x1536, `ink_wo`: 4x768)
  - Exact per-token activation quantization (`A6 [-31,31]`, `A7 [-63,63]`, `A8 [-127,127]`)
  - Exact per-channel weight quantization (`W4 [-7,7]` via MSE `h32_alpha` or `amax/7`; `W8 [-120,120]` via `amax/120`)
  - Exact packed FP16 Tensor-Core accumulation (`HMMA.884` FP16xFP16 -> FP32) + exact bitshift modular chain unwrapping:
      * `w4a6` (`K(4/3, 5/4)`, R=(32, 32)): |S0| < 16,384, |T0| < 524,288, |n| <= 2^24
      * `w8a7` / `w8a6` (`K(7/6, 7/6)`, R=(8, 16)): |S0| < 131,072, |T0| < 8,388,608, |n| <= 2^24
      * `w8a8` (1-sided 7-in-6, R=16): |S0| < 8,388,608, |n| <= 2^24
      * `w4a7` (1-sided 3-in-2, R=256): |S0| < 32,768, |n| <= 2^24
  - Exact in-CTA `NC` split-K chunking (`NC=1, 2, 4`) with FP16 chunk accumulation (matching `k_gemm_w8a7<NC>`).

Streams either `Qwen3.8-27B-NVFP4` (64 layers) or `Inkling-2-Mini` (48 visits) ONCE on 1x V100-16GB,
measuring full-model `ΔNLL`, `KL`, `Top-1`, `Needle ΔNLL / Top-1`, AND exact per-layer-group wrap margins!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
try:
    from safetensors import safe_open
except ImportError:
    safe_open = None  # type: ignore[assignment]
try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kv_methods import LogitMetricsAccumulator, quant_fp8_e4m3  # noqa: E402

INV_SQRT32 = float(torch.tensor(1.0 / math.sqrt(32.0), dtype=torch.float32).item())

# Exact hardware modular-chain limits per scheme
SCHEME_META = {
    "w4a6": {"w_bits": 4, "w_qmax": 7, "a_bits": 6, "a_qmax": 31, "s_lim": 16384, "t_lim": 524288, "n_lim": 16777216},
    "w4a7": {"w_bits": 4, "w_qmax": 7, "a_bits": 7, "a_qmax": 63, "s_lim": 32768, "t_lim": 16777216, "n_lim": 16777216},
    "w8a6": {"w_bits": 8, "w_qmax": 120, "a_bits": 6, "a_qmax": 31, "s_lim": 131072, "t_lim": 8388608, "n_lim": 16777216},
    "w8a7": {"w_bits": 8, "w_qmax": 120, "a_bits": 7, "a_qmax": 63, "s_lim": 131072, "t_lim": 8388608, "n_lim": 16777216},
    "w8a8": {"w_bits": 8, "w_qmax": 120, "a_bits": 8, "a_qmax": 127, "s_lim": 8388608, "t_lim": 16777216, "n_lim": 16777216},
}


# ---------------------------------------------------------------------------
# Bit-Exact H_32 Rotation & Quantization
# ---------------------------------------------------------------------------

def fwht32(x: torch.Tensor) -> torch.Tensor:
    """Exact normalized 5-stage FP32 H_32 butterfly matching `proto_pack_v100.cu`."""
    orig_shape = x.shape
    assert orig_shape[-1] % 32 == 0, f"K={orig_shape[-1]} must be multiple of 32"
    y = x.float().reshape(-1, 32)
    for stride in (1, 2, 4, 8, 16):
        y = y.view(-1, 32 // (2 * stride), 2, stride)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, 32)
    return (y * INV_SQRT32).reshape(orig_shape)


def h32_alpha_i4(w_rot: torch.Tensor) -> torch.Tensor:
    """Exact MSE-optimal per-channel INT4 [-7, 7] scale (matches `q27fuse/pk_h32.py:h32_alpha`)."""
    N = w_rot.shape[0]
    out = torch.empty((N,), dtype=torch.float32, device=w_rot.device)
    chunk = 2048
    for r0 in range(0, N, chunk):
        r1 = min(r0 + chunk, N)
        R = w_rot[r0:r1]
        raw_amax = R.abs().amax(dim=1)
        amax = raw_amax.clamp_min(1e-30)
        best_err = None
        best_s = None
        for i in range(17):
            s = amax * (0.60 + 0.025 * i) / 7.0
            q = torch.round(R / s[:, None]).clamp(-7.0, 7.0)
            err = ((q * s[:, None] - R) ** 2).sum(dim=1)
            if best_err is None:
                best_err, best_s = err, s
            else:
                m = err < best_err
                best_err = torch.where(m, err, best_err)
                best_s = torch.where(m, s, best_s)
        out[r0:r1] = torch.where(raw_amax > 0, best_s, torch.zeros_like(best_s))
    return out


def quantize_weight_h32(
    w: torch.Tensor,          # [N, K_local] fp16/fp32
    w_qmax: int,
    scale_mode: str = "mse",  # "mse" (INT4) or "amax"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate weight rows by H_32 and quantize to integer codes in [-w_qmax, w_qmax].

    Returns (w_q [N, K_local] int8, sw [N] fp32).
    """
    w_rot = fwht32(w)
    if w_qmax == 7 and scale_mode == "mse":
        sw = h32_alpha_i4(w_rot)
    else:
        raw_amax = w_rot.abs().amax(dim=1)
        sw = torch.where(raw_amax > 0, raw_amax / float(w_qmax), torch.zeros_like(raw_amax))
    inv_sw = torch.where(sw > 0, 1.0 / sw.clamp_min(1e-30), torch.zeros_like(sw))
    w_q = torch.round(w_rot * inv_sw[:, None]).clamp(-float(w_qmax), float(w_qmax)).to(torch.int8)
    return w_q, sw


def quantize_act_h32(
    x: torch.Tensor,          # [M, K_local] fp16/fp32
    a_qmax: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Online H_32 + FP16 clamp/round + per-token symmetric quantization (matches `k_quant_h32_*`)."""
    # Exact replica of proto_pack_v100.cu lines 131-155: H_32 -> clamp fp16 -> cast fp16 -> amax -> rint
    x_rot = fwht32(x).clamp(-65504.0, 65504.0).half().float()
    am = x_rot.abs().amax(dim=1)
    inv = torch.where(am > 0, float(a_qmax) / am.clamp_min(1e-30), torch.zeros_like(am))
    sx = am / float(a_qmax)
    a_q = torch.round(x_rot * inv[:, None]).clamp(-float(a_qmax), float(a_qmax)).to(torch.int8)
    return a_q, sx


# ---------------------------------------------------------------------------
# Bit-Exact Hardware Accumulator & Modular-Chain Unwrap Simulator
# ---------------------------------------------------------------------------

def _mm_f16_to_f32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute a @ b.T with exact Volta HMMA FP16->FP32 on CUDA, FP32 fallback on CPU."""
    if a.is_cuda:
        return torch.mm(a.half(), b.half().t(), out_dtype=torch.float32)
    return torch.mm(a.half().float(), b.half().float().t())


def _exact_int_mm(a_q: torch.Tensor, w_q: torch.Tensor, max_prod: int) -> torch.Tensor:
    """Compute 100% bit-exact int64 matrix product A_q @ W_q.T via exact sub-2^24 HMMA chunks."""
    K = a_q.shape[1]
    # Keep worst-case partial sum K_sub * max_prod < 2^24 - margin
    k_sub = max(32, (15000000 // max(1, max_prod)) & ~31)
    if K <= k_sub:
        return torch.round(_mm_f16_to_f32(a_q, w_q)).to(torch.int64)
    out = torch.zeros((a_q.shape[0], w_q.shape[0]), dtype=torch.int64, device=a_q.device)
    for k0 in range(0, K, k_sub):
        k1 = min(k0 + k_sub, K)
        out += torch.round(_mm_f16_to_f32(a_q[:, k0:k1], w_q[:, k0:k1])).to(torch.int64)
    return out


def _sign_extend(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Exact 2's-complement signed modulo `bits` (equivalent to `(x << (32-bits)) >> (32-bits)`)."""
    half_r = 1 << (bits - 1)
    mask = (1 << bits) - 1
    return ((x + half_r) & mask) - half_r


@dataclass
class WrapStats:
    calls: int = 0
    total_elems: int = 0
    total_rows: int = 0
    max_abs_s: int = 0
    max_abs_s0: int = 0
    max_abs_t: int = 0
    max_abs_t0: int = 0
    max_abs_n: int = 0
    s_over_lim: int = 0
    t_over_lim: int = 0
    n_over_lim: int = 0
    hw_mismatch_elems: int = 0
    hw_mismatch_rows: int = 0
    hw_mismatch_calls: int = 0
    max_hw_int_err: int = 0

    def merge(self, other: "WrapStats") -> None:
        self.calls += other.calls
        self.total_elems += other.total_elems
        self.total_rows += other.total_rows
        self.max_abs_s = max(self.max_abs_s, other.max_abs_s)
        self.max_abs_s0 = max(self.max_abs_s0, other.max_abs_s0)
        self.max_abs_t = max(self.max_abs_t, other.max_abs_t)
        self.max_abs_t0 = max(self.max_abs_t0, other.max_abs_t0)
        self.max_abs_n = max(self.max_abs_n, other.max_abs_n)
        self.s_over_lim += other.s_over_lim
        self.t_over_lim += other.t_over_lim
        self.n_over_lim += other.n_over_lim
        self.hw_mismatch_elems += other.hw_mismatch_elems
        self.hw_mismatch_rows += other.hw_mismatch_rows
        self.hw_mismatch_calls += other.hw_mismatch_calls
        self.max_hw_int_err = max(self.max_hw_int_err, other.max_hw_int_err)

    def summary(self, scheme: str) -> dict:
        meta = SCHEME_META[scheme]
        return {
            "calls": self.calls,
            "max_S": self.max_abs_s,
            "max_S0": self.max_abs_s0,
            "S_lim": meta["s_lim"],
            "S_headroom": round(meta["s_lim"] / max(self.max_abs_s0, 1), 2),
            "max_T0": self.max_abs_t0,
            "T_lim": meta["t_lim"],
            "max_n": self.max_abs_n,
            "n_lim": meta["n_lim"],
            "n_headroom": round(meta["n_lim"] / max(self.max_abs_n, 1), 2),
            "mismatch_elems": self.hw_mismatch_elems,
            "mismatch_elem_ppm": round(1e6 * self.hw_mismatch_elems / max(self.total_elems, 1), 2),
            "mismatch_row_pct": round(100.0 * self.hw_mismatch_rows / max(self.total_rows, 1), 3),
            "mismatch_calls": self.hw_mismatch_calls,
            "max_hw_int_err": self.max_hw_int_err,
        }


def packed_gemm_chunk_hw(
    a_q: torch.Tensor,        # [M, K_chunk] int8
    w_q: torch.Tensor,        # [N, K_chunk] int8
    scheme: str,
    stats: WrapStats | None = None,
    use_hw_unwrap: bool = True,
) -> torch.Tensor:
    """Execute one K-chunk of `proto_pack_v100.cu` packed GEMM + exact modular unwrap + wrap audit.

    Returns integer dot-product matrix [M, N] int64 (either `S_hw` if `use_hw_unwrap` else `S_exact`).
    """
    M, K = a_q.shape
    N = w_q.shape[0]
    meta = SCHEME_META[scheme]
    max_prod = meta["a_qmax"] * meta["w_qmax"]
    s_exact = _exact_int_mm(a_q, w_q, max_prod)

    if scheme == "w4a6":
        # 4->3 A (R_A=32), 5->4 B (R_B=32); S0 mod 2^15, T0 mod 2^20
        pm = (-M) % 4
        pn = (-N) % 5
        a_p = F.pad(a_q, (0, 0, 0, pm)) if pm else a_q
        w_p = F.pad(w_q, (0, 0, 0, pn)) if pn else w_q
        gm, gn = a_p.shape[0] // 4, w_p.shape[0] // 5
        a_v = a_p.view(gm, 4, K).to(torch.float32)
        w_v = w_p.view(gn, 5, K).to(torch.float32)
        ap = (a_v[:, 0:3, :] + 32.0 * a_v[:, 1:4, :]).reshape(gm * 3, K)
        bp = (w_v[:, 0:4, :] + 32.0 * w_v[:, 1:5, :]).reshape(gn * 4, K)
        n_hw_f = _mm_f16_to_f32(ap, bp).view(gm, 3, gn, 4)
        n_hw = torch.round(n_hw_f).to(torch.int64)

        zb = n_hw[:, :, :, 0] - (n_hw[:, :, :, 1] << 5) + (n_hw[:, :, :, 2] << 10) - (n_hw[:, :, :, 3] << 15)
        t0 = _sign_extend(zb, 20)
        t1 = (n_hw[:, :, :, 0] - t0) >> 5
        t2 = (n_hw[:, :, :, 1] - t1) >> 5
        t3 = (n_hw[:, :, :, 2] - t2) >> 5
        t4 = (n_hw[:, :, :, 3] - t3) >> 5
        t_hw = torch.stack([t0, t1, t2, t3, t4], dim=-1)  # [gm, 3, gn, 5]

        za = t_hw[:, 0] - (t_hw[:, 1] << 5) + (t_hw[:, 2] << 10)
        s0 = _sign_extend(za, 15)
        s1 = (t_hw[:, 0] - s0) >> 5
        s2 = (t_hw[:, 1] - s1) >> 5
        s3 = (t_hw[:, 2] - s2) >> 5
        s_hw = torch.stack([s0, s1, s2, s3], dim=1).reshape(gm * 4, gn * 5)[:M, :N]

        if stats is not None:
            se_p = F.pad(s_exact, (0, pn, 0, pm)).view(gm, 4, gn, 5)
            t_ex = se_p[:, 0:3] + 32 * se_p[:, 1:4]
            n_ex = t_ex[:, :, :, 0:4] + 32 * t_ex[:, :, :, 1:5]
            _record_wrap_stats(stats, s_exact, s_hw, se_p[:, 0].abs(), t_ex.abs(), t_ex[:, :, :, 0].abs(), n_ex.abs(), meta)

    elif scheme in ("w8a7", "w8a6"):
        # 7->6 A (R_A=8), 7->6 B (R_B=16); S0 mod 2^18, T0 mod 2^24
        pm = (-M) % 7
        pn = (-N) % 7
        a_p = F.pad(a_q, (0, 0, 0, pm)) if pm else a_q
        w_p = F.pad(w_q, (0, 0, 0, pn)) if pn else w_q
        gm, gn = a_p.shape[0] // 7, w_p.shape[0] // 7
        a_v = a_p.view(gm, 7, K).to(torch.float32)
        w_v = w_p.view(gn, 7, K).to(torch.float32)
        ap = (a_v[:, 0:6, :] + 8.0 * a_v[:, 1:7, :]).reshape(gm * 6, K)
        bp = (w_v[:, 0:6, :] + 16.0 * w_v[:, 1:7, :]).reshape(gn * 6, K)
        n_hw_f = _mm_f16_to_f32(ap, bp).view(gm, 6, gn, 6)
        n_hw = torch.round(n_hw_f).to(torch.int64)

        zb = (
            n_hw[:, :, :, 0]
            - (n_hw[:, :, :, 1] << 4)
            + (n_hw[:, :, :, 2] << 8)
            - (n_hw[:, :, :, 3] << 12)
            + (n_hw[:, :, :, 4] << 16)
            - (n_hw[:, :, :, 5] << 20)
        )
        t_list = [_sign_extend(zb, 24)]
        for u in range(6):
            t_list.append((n_hw[:, :, :, u] - t_list[-1]) >> 4)
        t_hw = torch.stack(t_list, dim=-1)  # [gm, 6, gn, 7]

        za = (
            t_hw[:, 0]
            - (t_hw[:, 1] << 3)
            + (t_hw[:, 2] << 6)
            - (t_hw[:, 3] << 9)
            + (t_hw[:, 4] << 12)
            - (t_hw[:, 5] << 15)
        )
        s_list = [_sign_extend(za, 18)]
        for u in range(6):
            s_list.append((t_hw[:, u] - s_list[-1]) >> 3)
        s_hw = torch.stack(s_list, dim=1).reshape(gm * 7, gn * 7)[:M, :N]

        if stats is not None:
            se_p = F.pad(s_exact, (0, pn, 0, pm)).view(gm, 7, gn, 7)
            t_ex = se_p[:, 0:6] + 8 * se_p[:, 1:7]
            n_ex = t_ex[:, :, :, 0:6] + 16 * t_ex[:, :, :, 1:7]
            _record_wrap_stats(stats, s_exact, s_hw, se_p[:, 0].abs(), t_ex.abs(), t_ex[:, :, :, 0].abs(), n_ex.abs(), meta)

    elif scheme == "w8a8":
        # 1-sided 7->6 B (R_B=16); S0 mod 2^24
        pn = (-N) % 7
        w_p = F.pad(w_q, (0, 0, 0, pn)) if pn else w_q
        gn = w_p.shape[0] // 7
        w_v = w_p.view(gn, 7, K).to(torch.float32)
        bp = (w_v[:, 0:6, :] + 16.0 * w_v[:, 1:7, :]).reshape(gn * 6, K)
        n_hw = torch.round(_mm_f16_to_f32(a_q, bp)).to(torch.int64).view(M, gn, 6)

        zb = (
            n_hw[:, :, 0]
            - (n_hw[:, :, 1] << 4)
            + (n_hw[:, :, 2] << 8)
            - (n_hw[:, :, 3] << 12)
            + (n_hw[:, :, 4] << 16)
            - (n_hw[:, :, 5] << 20)
        )
        s_list = [_sign_extend(zb, 24)]
        for u in range(6):
            s_list.append((n_hw[:, :, u] - s_list[-1]) >> 4)
        s_hw = torch.stack(s_list, dim=-1).reshape(M, gn * 7)[:, :N]

        if stats is not None:
            se_p = F.pad(s_exact, (0, pn)).view(M, gn, 7)
            n_ex = se_p[:, :, 0:6] + 16 * se_p[:, :, 1:7]
            _record_wrap_stats(stats, s_exact, s_hw, se_p[:, :, 0].abs(), s_exact.abs(), se_p[:, :, 0].abs(), n_ex.abs(), meta)

    elif scheme == "w4a7":
        # 1-sided 3->2 B (R_B=256); S0 mod 2^16
        pn = (-N) % 3
        w_p = F.pad(w_q, (0, 0, 0, pn)) if pn else w_q
        gn = w_p.shape[0] // 3
        w_v = w_p.view(gn, 3, K).to(torch.float32)
        bp = (w_v[:, 0:2, :] + 256.0 * w_v[:, 1:3, :]).reshape(gn * 2, K)
        n_hw = torch.round(_mm_f16_to_f32(a_q, bp)).to(torch.int64).view(M, gn, 2)

        s0 = _sign_extend(n_hw[:, :, 0] - (n_hw[:, :, 1] << 8), 16)
        s1 = (n_hw[:, :, 0] - s0) >> 8
        s2 = (n_hw[:, :, 1] - s1) >> 8
        s_hw = torch.stack([s0, s1, s2], dim=-1).reshape(M, gn * 3)[:, :N]

        if stats is not None:
            se_p = F.pad(s_exact, (0, pn)).view(M, gn, 3)
            n_ex = se_p[:, :, 0:2] + 256 * se_p[:, :, 1:3]
            _record_wrap_stats(stats, s_exact, s_hw, se_p[:, :, 0].abs(), s_exact.abs(), se_p[:, :, 0].abs(), n_ex.abs(), meta)
    else:
        raise ValueError(f"Unknown scheme={scheme}")

    return s_hw if use_hw_unwrap else s_exact


def _record_wrap_stats(
    st: WrapStats,
    s_ex: torch.Tensor,
    s_hw: torch.Tensor,
    s0_abs: torch.Tensor,
    t_abs: torch.Tensor,
    t0_abs: torch.Tensor,
    n_abs: torch.Tensor,
    meta: dict,
) -> None:
    st.calls += 1
    st.total_elems += int(s_ex.numel())
    st.total_rows += int(s_ex.shape[0])
    st.max_abs_s = max(st.max_abs_s, int(s_ex.abs().max().item()))
    st.max_abs_s0 = max(st.max_abs_s0, int(s0_abs.max().item()))
    st.max_abs_t = max(st.max_abs_t, int(t_abs.max().item()))
    st.max_abs_t0 = max(st.max_abs_t0, int(t0_abs.max().item()))
    st.max_abs_n = max(st.max_abs_n, int(n_abs.max().item()))
    st.s_over_lim += int((s0_abs >= meta["s_lim"]).sum().item())
    st.t_over_lim += int((t0_abs >= meta["t_lim"]).sum().item())
    st.n_over_lim += int((n_abs > meta["n_lim"]).sum().item())
    diff = (s_hw - s_ex).abs()
    bad = diff > 0
    nbad = int(bad.sum().item())
    if nbad > 0:
        st.hw_mismatch_elems += nbad
        st.hw_mismatch_rows += int(bad.any(dim=1).sum().item())
        st.hw_mismatch_calls += 1
        st.max_hw_int_err = max(st.max_hw_int_err, int(diff.max().item()))


@dataclass(frozen=True)
class LayerRule:
    scheme: str               # "w4a6", "w4a7", "w8a8", "w8a7", "w8a6"
    nc_large: int = 1         # NC when K_local > 2560
    nc_small: int = 1         # NC when K_local <= 2560
    w_scale: str = "mse"      # "mse" (INT4) or "amax"
    use_hw_unwrap: bool = True  # True = raw hardware unwrap; False = guarded/exact int64


@dataclass
class PrefillConfig:
    name: str
    desc: str
    rules: dict[str, LayerRule] = field(default_factory=dict)  # group_name -> LayerRule


class QuantizedWeightCache:
    """Caches TP-sharded H_32-quantized weights per layer across configs & sequences."""

    def __init__(self) -> None:
        self._cache: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}

    def get(
        self,
        key: str,
        w: torch.Tensor,       # [N, K_full]
        tp_k_shards: int,
        w_qmax: int,
        scale_mode: str,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        ck = (key, tp_k_shards, w_qmax, scale_mode)
        res = self._cache.get(ck)
        if res is None:
            K_full = w.shape[1]
            assert K_full % tp_k_shards == 0
            k_loc = K_full // tp_k_shards
            res = []
            for s in range(tp_k_shards):
                ws = w[:, s * k_loc : (s + 1) * k_loc]
                res.append(quantize_weight_h32(ws, w_qmax, scale_mode))
            self._cache[ck] = res
        return res


def run_linear_packed(
    x: torch.Tensor,          # [M, K_full] fp16/fp32
    w: torch.Tensor,          # [N, K_full] fp16
    w_key: str,
    rule: LayerRule | None,
    w_cache: QuantizedWeightCache,
    tp_k_shards: int = 1,
    stats: WrapStats | None = None,
) -> torch.Tensor:
    """Run exact FP16 linear (rule=None) or bit-exact TP-sharded packed H_32 linear (returns FP32)."""
    if rule is None:
        return _mm_f16_to_f32(x, w)

    meta = SCHEME_META[rule.scheme]
    M, K_full = x.shape
    N = w.shape[0]
    k_loc = K_full // tp_k_shards
    nc = rule.nc_large if k_loc > 2560 else rule.nc_small
    assert k_loc % nc == 0 and (k_loc // nc) % 32 == 0, f"k_loc={k_loc} not divisible by nc={nc}*32"
    k_chunk = k_loc // nc

    w_shards = w_cache.get(w_key, w, tp_k_shards, meta["w_qmax"], rule.w_scale)
    total_out = torch.zeros((M, N), dtype=torch.float32, device=x.device)
    # Chunk M in multiples of lcm(4, 7) = 28 to preserve exact 4-row/7-row chain alignment at low peak VRAM
    m_blk = 560 if (M * N > 12_000_000) else M

    for s in range(tp_k_shards):
        xs = x[:, s * k_loc : (s + 1) * k_loc]
        w_q, sw = w_shards[s]
        for m0 in range(0, M, m_blk):
            m1 = min(m0 + m_blk, M)
            a_q, sx = quantize_act_h32(xs[m0:m1], meta["a_qmax"])

            # Match k_gemm_w8a7<NC>: each chunk scales to FP16 and adds into FP16 output
            shard_out_f16 = torch.zeros((m1 - m0, N), dtype=torch.float16, device=x.device)
            for ck in range(nc):
                c0 = ck * k_chunk
                c1 = c0 + k_chunk
                s_int = packed_gemm_chunk_hw(
                    a_q[:, c0:c1], w_q[:, c0:c1], rule.scheme, stats=stats, use_hw_unwrap=rule.use_hw_unwrap
                )
                part_f16 = (s_int.float() * sx[:, None] * sw[None, :]).half()
                if ck == 0:
                    shard_out_f16 = part_f16
                else:
                    shard_out_f16 = (shard_out_f16.float() + part_f16.float()).half()
            total_out[m0:m1] += shard_out_f16.float()

    return total_out


# ---------------------------------------------------------------------------
# Qwen3.8-27B-NVFP4 Packed Prefill Suite
# ---------------------------------------------------------------------------

def q27_prefill_configs() -> list[PrefillConfig]:
    w4a7_g = LayerRule("w4a7", nc_large=1, nc_small=1, w_scale="mse", use_hw_unwrap=False)
    w4a6_1 = LayerRule("w4a6", nc_large=1, nc_small=1, w_scale="mse", use_hw_unwrap=True)
    w4a6_2 = LayerRule("w4a6", nc_large=2, nc_small=2, w_scale="mse", use_hw_unwrap=True)
    w4a6_2g = LayerRule("w4a6", nc_large=2, nc_small=2, w_scale="mse", use_hw_unwrap=False)
    w4a6_a1 = LayerRule("w4a6", nc_large=1, nc_small=1, w_scale="amax", use_hw_unwrap=True)
    w4a6_4 = LayerRule("w4a6", nc_large=4, nc_small=2, w_scale="mse", use_hw_unwrap=True)
    w8a8_1 = LayerRule("w8a8", nc_large=1, nc_small=1, w_scale="amax", use_hw_unwrap=True)
    w8a7_2 = LayerRule("w8a7", nc_large=2, nc_small=1, w_scale="amax", use_hw_unwrap=True)
    w8a7_1 = LayerRule("w8a7", nc_large=1, nc_small=1, w_scale="amax", use_hw_unwrap=True)
    w8a6_1 = LayerRule("w8a6", nc_large=1, nc_small=1, w_scale="amax", use_hw_unwrap=True)
    w8a6_2 = LayerRule("w8a6", nc_large=2, nc_small=1, w_scale="amax", use_hw_unwrap=True)

    qpn8_all = lambda r: {"mlp_fp8": r, "gdn_in": r, "gdn_out": r, "attn_qkv": r, "attn_o": r}
    qpn8_big = lambda r: {"mlp_fp8": r, "gdn_in": r, "attn_qkv": r}  # K=5120 / 4352 projections with speedup > 1.15x

    return [
        PrefillConfig("ref_exact", "Exact NVFP4/FP8 FP16 GEMM baseline", {}),
        # --- NVFP4 MLP W4A7 / W4A6 sweep ---
        PrefillConfig("mlp_w4a7_g", "Anchor: NVFP4 MLP W4A7 (h32_nv, guarded)", {"mlp_nv": w4a7_g}),
        PrefillConfig("mlp_w4a6_nc1_hw", "NVFP4 MLP W4A6 (mse, NC=1 raw hw)", {"mlp_nv": w4a6_1}),
        PrefillConfig("mlp_w4a6_amax_nc1", "NVFP4 MLP W4A6 (amax/7, NC=1 raw hw)", {"mlp_nv": w4a6_a1}),
        PrefillConfig("mlp_w4a6_nc2_hw", "NVFP4 MLP W4A6 (mse, NC=2 raw hw)", {"mlp_nv": w4a6_2}),
        PrefillConfig("mlp_w4a6_nc4_hw", "NVFP4 MLP W4A6 (mse, NC=4/2 raw hw)", {"mlp_nv": w4a6_4}),
        PrefillConfig("mlp_w4a6_exact", "NVFP4 MLP W4A6 (mse, guarded/exact)", {"mlp_nv": w4a6_2g}),
        # --- QPN8 FP8 layers (L56-63 MLP + 48 GDN + 16 Attn) W8A8 / W8A7 / W8A6 / W4A6 sweep ---
        PrefillConfig("qpn8_w8a8_nc1", "All QPN8 layers W8A8 (7-in-6 NC=1 raw hw)", qpn8_all(w8a8_1)),
        PrefillConfig("qpn8_w8a7_nc2", "All QPN8 layers W8A7 (NC=2/1 raw hw)", qpn8_all(w8a7_2)),
        PrefillConfig("qpn8_w8a7_nc1_hw", "All QPN8 layers W8A7 (NC=1 raw hw)", qpn8_all(w8a7_1)),
        PrefillConfig("qpn8_w8a6_nc1_hw", "All QPN8 layers W8A6 (NC=1 decode-once raw hw)", qpn8_all(w8a6_1)),
        PrefillConfig("qpn8_w8a6_nc2_hw", "All QPN8 layers W8A6 (NC=2/1 raw hw)", qpn8_all(w8a6_2)),
        PrefillConfig("qpn8_w4a6_nc2_hw", "All QPN8 layers W4A6 (mse NC=2 raw hw)", qpn8_all(w4a6_2)),
        # --- Combined end-to-end prefill stacks ---
        PrefillConfig("comb_w4a6_w8a6_big", "NVFP4 MLP W4A6(NC2) + K>=4K QPN8 W8A6(NC1)", {"mlp_nv": w4a6_2g, **qpn8_big(w8a6_1)}),
        PrefillConfig("comb_w4a6_w8a7_all", "NVFP4 MLP W4A6(NC2) + All QPN8 W8A7(NC2/1)", {"mlp_nv": w4a6_2g, **qpn8_all(w8a7_2)}),
        PrefillConfig("comb_w4a7_w8a6_all", "NVFP4 MLP W4A7(g) + All QPN8 W8A6(NC1)", {"mlp_nv": w4a7_g, **qpn8_all(w8a6_1)}),
    ]


@torch.no_grad()
def run_q27(args) -> dict:
    q27_tools = str(REPO_ROOT / "packages/q27fuse/tools")
    if q27_tools not in sys.path:
        sys.path.insert(0, q27_tools)
    from distill_gla_g4 import (
        FULL_SET,
        HD,
        NVFP4Loader,
        apply_partial_rope_64,
        build_cos_sin,
        extract_clean_docs,
        gemma_rmsnorm,
        plain_rmsnorm,
    )
    from eval_q27_kv import extract_assistant_docs, make_chat_needle_prompt
    from vllm.model_executor.layers.fla.ops import chunk_gated_delta_rule

    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cfgs = q27_prefill_configs()
    if args.configs.strip():
        want = {c.strip() for c in args.configs.split(",") if c.strip()}
        want.add("ref_exact")
        cfgs = [c for c in cfgs if c.name in want]
    assert cfgs[0].name == "ref_exact"

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    seqs: list[torch.Tensor] = []
    eval_starts: list[int] = []
    needle_tails: list[int] = []
    for d, estart, ntail in extract_assistant_docs(tok, args.eval_shard, args.n_docs, args.doc_len):
        seqs.append(d)
        eval_starts.append(estart)
        needle_tails.append(ntail)
    haystack_docs = extract_clean_docs(args.eval_shard, max(args.n_needles, 1), args.needle_haystack_toks + 160, start_row=10)
    for k in range(args.n_needles):
        htxt = tok.decode(haystack_docs[k % len(haystack_docs)][80 : 80 + args.needle_haystack_toks].tolist(), skip_special_tokens=True)
        ids, estart, n_ans = make_chat_needle_prompt(tok, htxt, seed=500 + k)
        seqs.append(ids)
        eval_starts.append(estart)
        needle_tails.append(n_ans)

    n_cfgs = len(cfgs)
    n_seqs = len(seqs)
    max_T = max(s.numel() for s in seqs)
    total_scored = sum(max(0, s.numel() - 1 - max(0, es - 1)) for s, es in zip(seqs, eval_starts))
    print(
        f"[Q27 Prefill Pack Bench] {n_cfgs} configs | {n_seqs} seqs "
        f"({sum(s.numel() for s in seqs)} toks, max_T={max_T}, scored_asst={total_scored}, needle_ans={sum(needle_tails)}) | dev={dev}",
        flush=True,
    )

    loader = NVFP4Loader(args.model_dir, dev)
    cos_all, sin_all = build_cos_sin(max_T, dev)
    causal_full = torch.triu(torch.ones((max_T, max_T), dtype=torch.bool, device=dev), diagonal=1)

    emb_w = loader.get_raw("model.language_model.embed_tokens.weight", torch.float16, to_dev=False)
    h_init = [F.embedding(ids, emb_w).contiguous() for ids in seqs]
    del emb_w

    h_states: list[list[torch.Tensor]] = [[h.clone() for h in h_init] for _ in range(n_cfgs)]
    # wrap_stats[ci][tag] -> (scheme, WrapStats), splitting gate_up vs down cleanly!
    wrap_stats: list[dict[str, tuple[str, WrapStats]]] = [{} for _ in cfgs]

    def get_st(ci: int, tag: str, rule: LayerRule | None) -> WrapStats | None:
        if rule is None:
            return None
        entry = wrap_stats[ci].get(tag)
        if entry is None:
            entry = (rule.scheme, WrapStats())
            wrap_stats[ci][tag] = entry
        return entry[1]

    for li in range(64):
        tl = time.time()
        pfx = f"model.language_model.layers.{li}"
        in_ln = loader.get_raw(f"{pfx}.input_layernorm.weight", torch.float32)
        post_ln = loader.get_raw(f"{pfx}.post_attention_layernorm.weight", torch.float32)
        is_nv_mlp = f"{pfx}.mlp.gate_proj.weight_packed" in loader.idx
        mlp_grp = "mlp_nv" if is_nv_mlp else "mlp_fp8"

        w_gate = loader.dequant_nvfp4_linear(f"{pfx}.mlp.gate_proj")
        w_up = loader.dequant_nvfp4_linear(f"{pfx}.mlp.up_proj")
        w_down = loader.dequant_nvfp4_linear(f"{pfx}.mlp.down_proj")
        w_cache = QuantizedWeightCache()

        if li in FULL_SET:
            qn_w = loader.get_raw(f"{pfx}.self_attn.q_norm.weight", torch.float32)
            kn_w = loader.get_raw(f"{pfx}.self_attn.k_norm.weight", torch.float32)
            wq = loader.get_fp8_linear(f"{pfx}.self_attn.q_proj")
            wk = loader.get_fp8_linear(f"{pfx}.self_attn.k_proj")
            wv = loader.get_fp8_linear(f"{pfx}.self_attn.v_proj")
            wo = loader.get_fp8_linear(f"{pfx}.self_attn.o_proj")
            w_qkv_cat = torch.cat([wq, wk, wv], dim=0)
            k_sc_fp8 = float(loader.get_raw(f"{pfx}.self_attn.k_scale", torch.float32, to_dev=False).max().item()) if f"{pfx}.self_attn.k_scale" in loader.idx else 1.0
            v_sc_fp8 = float(loader.get_raw(f"{pfx}.self_attn.v_scale", torch.float32, to_dev=False).max().item()) if f"{pfx}.self_attn.v_scale" in loader.idx else 1.0

            for ci, cfg in enumerate(cfgs):
                r_qkv = cfg.rules.get("attn_qkv")
                r_o = cfg.rules.get("attn_o")
                r_mlp = cfg.rules.get(mlp_grp)
                st_qkv = get_st(ci, "attn_qkv", r_qkv)
                st_o = get_st(ci, "attn_o", r_o)
                st_gu = get_st(ci, f"{mlp_grp}_gu", r_mlp)
                st_dn = get_st(ci, f"{mlp_grp}_dn", r_mlp)

                for si in range(n_seqs):
                    h = h_states[ci][si].to(dev)
                    T = h.shape[0]
                    cos_t, sin_t = cos_all[:T], sin_all[:T]
                    cmask = causal_full[:T, :T].unsqueeze(0)

                    hn = gemma_rmsnorm(h, in_ln).half()
                    qkv_out = run_linear_packed(hn, w_qkv_cat, "attn_qkv", r_qkv, w_cache, tp_k_shards=1, stats=st_qkv)
                    qg, k_raw, v_raw = torch.split(qkv_out, [wq.shape[0], wk.shape[0], wv.shape[0]], dim=-1)
                    qg = qg.view(T, 24, 2, HD)
                    q = apply_partial_rope_64(gemma_rmsnorm(qg[:, :, 0, :], qn_w), cos_t, sin_t)
                    gate = qg[:, :, 1, :].float()
                    k = apply_partial_rope_64(gemma_rmsnorm(k_raw.view(T, 4, HD), kn_w), cos_t, sin_t)
                    v = v_raw.view(T, 4, HD).float()
                    k_fp8 = quant_fp8_e4m3(k, k_sc_fp8)
                    v_fp8 = quant_fp8_e4m3(v, v_sc_fp8)

                    o_all = torch.empty((T, 24, HD), dtype=torch.float32, device=dev)
                    for g in range(4):
                        sc = (torch.einsum("thd,sd->hts", q[:, g * 6 : (g + 1) * 6], k_fp8[:, g]) * (HD ** -0.5)).masked_fill(cmask, float("-inf"))
                        p = torch.softmax(sc, dim=-1)
                        o_all[:, g * 6 : (g + 1) * 6] = torch.einsum("hts,sd->thd", p, v_fp8[:, g]) * torch.sigmoid(gate[:, g * 6 : (g + 1) * 6])

                    o_proj = run_linear_packed(o_all.reshape(T, 6144).half(), wo, "attn_o", r_o, w_cache, tp_k_shards=4, stats=st_o)
                    h = (h.float() + o_proj).half()

                    hn2 = gemma_rmsnorm(h, post_ln).half()
                    g_out = run_linear_packed(hn2, w_gate, "mlp_g", r_mlp, w_cache, tp_k_shards=1, stats=st_gu)
                    u_out = run_linear_packed(hn2, w_up, "mlp_u", r_mlp, w_cache, tp_k_shards=1, stats=st_gu)
                    act = (F.silu(g_out) * u_out).half()
                    dn_out = run_linear_packed(act, w_down, "mlp_d", r_mlp, w_cache, tp_k_shards=4, stats=st_dn)
                    h = (h.float() + dn_out).half()
                    h_states[ci][si] = h.cpu()

            del wq, wk, wv, wo, w_qkv_cat
        else:
            w_qkv = loader.get_fp8_linear(f"{pfx}.linear_attn.in_proj_qkv")
            w_z = loader.get_fp8_linear(f"{pfx}.linear_attn.in_proj_z")
            w_qkvz = torch.cat([w_qkv, w_z], dim=0)
            w_a = loader.get_raw(f"{pfx}.linear_attn.in_proj_a.weight", torch.float16)
            w_b = loader.get_raw(f"{pfx}.linear_attn.in_proj_b.weight", torch.float16)
            w_out = loader.get_fp8_linear(f"{pfx}.linear_attn.out_proj")
            conv_w = loader.get_raw(f"{pfx}.linear_attn.conv1d.weight", torch.float32)
            a_log = loader.get_raw(f"{pfx}.linear_attn.A_log", torch.float32)
            dt_bias = loader.get_raw(f"{pfx}.linear_attn.dt_bias", torch.float32)
            gdn_norm_w = loader.get_raw(f"{pfx}.linear_attn.norm.weight", torch.float32)

            for ci, cfg in enumerate(cfgs):
                r_in = cfg.rules.get("gdn_in")
                r_out = cfg.rules.get("gdn_out")
                r_mlp = cfg.rules.get(mlp_grp)
                st_in = get_st(ci, "gdn_in", r_in)
                st_out = get_st(ci, "gdn_out", r_out)
                st_gu = get_st(ci, f"{mlp_grp}_gu", r_mlp)
                st_dn = get_st(ci, f"{mlp_grp}_dn", r_mlp)

                for si in range(n_seqs):
                    h = h_states[ci][si].to(dev)
                    T = h.shape[0]
                    hn = gemma_rmsnorm(h, in_ln).half()
                    qkvz = run_linear_packed(hn, w_qkvz, "gdn_in", r_in, w_cache, tp_k_shards=1, stats=st_in)
                    qkv, z = torch.split(qkvz, [w_qkv.shape[0], w_z.shape[0]], dim=-1)
                    a = F.linear(hn, w_a).float()
                    b = F.linear(hn, w_b).float()

                    qkv_c = F.conv1d(qkv.t().unsqueeze(0), conv_w, padding=3, groups=10240)[0, :, :T].t()
                    qkv_c = F.silu(qkv_c)
                    q, k, v = torch.split(qkv_c, [2048, 2048, 6144], dim=-1)
                    q = q.view(1, T, 16, 128).repeat_interleave(3, dim=2).half().contiguous()
                    k = k.view(1, T, 16, 128).repeat_interleave(3, dim=2).half().contiguous()
                    v = v.view(1, T, 48, 128).half().contiguous()
                    g_val = (-torch.exp(a_log) * F.softplus(a + dt_bias)).unsqueeze(0).contiguous()
                    beta = torch.sigmoid(b).unsqueeze(0).contiguous()

                    core_out, _ = chunk_gated_delta_rule(
                        q, k, v, g=g_val, beta=beta, use_qk_l2norm_in_kernel=True, output_final_state=False
                    )
                    normed = (plain_rmsnorm(core_out[0], gdn_norm_w) * F.silu(z.view(T, 48, 128))).reshape(T, 6144).half()
                    gdn_o = run_linear_packed(normed, w_out, "gdn_out", r_out, w_cache, tp_k_shards=4, stats=st_out)
                    h = (h.float() + gdn_o).half()

                    hn2 = gemma_rmsnorm(h, post_ln).half()
                    g_out = run_linear_packed(hn2, w_gate, "mlp_g", r_mlp, w_cache, tp_k_shards=1, stats=st_gu)
                    u_out = run_linear_packed(hn2, w_up, "mlp_u", r_mlp, w_cache, tp_k_shards=1, stats=st_gu)
                    act = (F.silu(g_out) * u_out).half()
                    dn_out = run_linear_packed(act, w_down, "mlp_d", r_mlp, w_cache, tp_k_shards=4, stats=st_dn)
                    h = (h.float() + dn_out).half()
                    h_states[ci][si] = h.cpu()

            del w_qkv, w_z, w_qkvz, w_a, w_b, w_out

        del w_gate, w_up, w_down, w_cache
        if (li + 1) % 8 == 0 or li == 0:
            torch.cuda.empty_cache()
            print(f"  [Q27 L{li:2d} {'FULL' if li in FULL_SET else 'GDN ':4s} {'NV4' if is_nv_mlp else 'FP8'}] done ({time.time() - tl:.1f}s | elapsed {time.time() - t0:.0f}s)", flush=True)

    # Final assistant-only logit scoring
    final_ln = loader.get_raw("model.language_model.norm.weight", torch.float32)
    lm_w = loader.get_fp8_linear("lm_head") if "lm_head.weight" in loader.idx else loader.get_raw("model.language_model.embed_tokens.weight", torch.float16)

    accs = [LogitMetricsAccumulator() for _ in range(n_cfgs)]
    ref_nll_sum, ref_nll_cnt = 0.0, 0
    for si in range(n_seqs):
        ids = seqs[si]
        T = ids.numel()
        estart = max(1, eval_starts[si])
        ntail = needle_tails[si]
        p0, p1 = estart - 1, T - 1
        n_scored = p1 - p0
        if n_scored <= 0:
            continue
        nm_full = None
        if ntail > 0:
            nm_full = torch.zeros((n_scored,), dtype=torch.bool)
            nm_full[-min(ntail, n_scored) :] = True
        h_ref = gemma_rmsnorm(h_states[0][si][p0:p1].to(dev), final_ln).half()
        for c0 in range(0, n_scored, 256):
            c1 = min(c0 + 256, n_scored)
            lr = F.linear(h_ref[c0:c1], lm_w).float()
            tgt = ids[estart + c0 : estart + c1]
            ref_nll_sum += float(F.cross_entropy(lr, tgt.to(dev), reduction="sum").item())
            ref_nll_cnt += int(tgt.numel())
            nm = nm_full[c0:c1] if nm_full is not None else None
            accs[0].update(lr, lr, tgt, nm)
            for ci in range(1, n_cfgs):
                hm = gemma_rmsnorm(h_states[ci][si][p0 + c0 : p0 + c1].to(dev), final_ln).half()
                lt = F.linear(hm, lm_w).float()
                accs[ci].update(lr, lt, tgt, nm)
    print(f"  [Ref exact] assistant-only mean NLL = {ref_nll_sum / max(ref_nll_cnt, 1):.4f} over {ref_nll_cnt} tokens", flush=True)

    rows = []
    for ci, cfg in enumerate(cfgs):
        r = {"name": cfg.name, "desc": cfg.desc}
        r.update(accs[ci].summary())
        r["wraps"] = {tag: st.summary(sch) for tag, (sch, st) in wrap_stats[ci].items()}
        rows.append(r)

    print(f"\n=== Qwen3.8-27B Packed Prefill Quality & Wrap-Margin Audit ({time.time() - t0:.1f}s) ===\n")
    print(format_prefill_table(rows))
    return {"model": "Qwen3.8-27B-NVFP4", "elapsed_s": round(time.time() - t0, 1), "results": rows}


# ---------------------------------------------------------------------------
# Inkling-2-Mini Packed Prefill Suite (48 visits, QPN8 Dense Attention)
# ---------------------------------------------------------------------------

def inkling_prefill_configs() -> list[PrefillConfig]:
    w8a8_1 = LayerRule("w8a8", nc_large=1, nc_small=1, w_scale="amax", use_hw_unwrap=True)
    w8a7_1 = LayerRule("w8a7", nc_large=1, nc_small=1, w_scale="amax", use_hw_unwrap=True)
    w8a7_2 = LayerRule("w8a7", nc_large=2, nc_small=2, w_scale="amax", use_hw_unwrap=True)
    w8a6_1 = LayerRule("w8a6", nc_large=1, nc_small=1, w_scale="amax", use_hw_unwrap=True)
    w4a6_m1 = LayerRule("w4a6", nc_large=1, nc_small=1, w_scale="mse", use_hw_unwrap=True)
    w4a6_m2 = LayerRule("w4a6", nc_large=2, nc_small=2, w_scale="mse", use_hw_unwrap=True)
    w4a6_mg = LayerRule("w4a6", nc_large=1, nc_small=1, w_scale="mse", use_hw_unwrap=False)
    w4a6_a1 = LayerRule("w4a6", nc_large=1, nc_small=1, w_scale="amax", use_hw_unwrap=True)
    w4a7_m1 = LayerRule("w4a7", nc_large=1, nc_small=1, w_scale="mse", use_hw_unwrap=True)

    return [
        PrefillConfig("ref_exact", "Exact QPN8 FP8 dense baseline (48 visits)", {}),
        PrefillConfig("ink_w8a8_nc1", "qkvr+wo W8A8 (7-in-6 NC=1 raw hw)", {"ink_qkvr": w8a8_1, "ink_wo": w8a8_1}),
        PrefillConfig("ink_w8a7_nc1", "qkvr+wo W8A7 (NC=1 decode-once raw hw)", {"ink_qkvr": w8a7_1, "ink_wo": w8a7_1}),
        PrefillConfig("ink_w8a7_nc2", "qkvr+wo W8A7 (NC=2 raw hw)", {"ink_qkvr": w8a7_2, "ink_wo": w8a7_1}),
        PrefillConfig("ink_w8a6_nc1", "qkvr+wo W8A6 (NC=1 decode-once raw hw)", {"ink_qkvr": w8a6_1, "ink_wo": w8a6_1}),
        PrefillConfig("ink_w4a7_nc1", "qkvr+wo W4A7 (mse NC=1 raw hw)", {"ink_qkvr": w4a7_m1, "ink_wo": w4a7_m1}),
        PrefillConfig("ink_w4a6_mse_nc1", "qkvr+wo W4A6 (mse NC=1 raw hw)", {"ink_qkvr": w4a6_m1, "ink_wo": w4a6_m1}),
        PrefillConfig("ink_w4a6_amax_nc1", "qkvr+wo W4A6 (amax/7 NC=1 raw hw)", {"ink_qkvr": w4a6_a1, "ink_wo": w4a6_a1}),
        PrefillConfig("ink_w4a6_mse_nc2", "qkvr+wo W4A6 (mse NC=2/1 raw hw)", {"ink_qkvr": w4a6_m2, "ink_wo": w4a6_m1}),
        PrefillConfig("ink_w4a6_exact", "qkvr+wo W4A6 (mse guarded/exact)", {"ink_qkvr": w4a6_mg, "ink_wo": w4a6_mg}),
        PrefillConfig("ink_qkvr_w4a6_wo_w8a6", "qkvr W4A6(NC2) + wo W8A6(NC1)", {"ink_qkvr": w4a6_m2, "ink_wo": w8a6_1}),
    ]


def _load_fp8_dense_weight(fp8_sf, ws, key: str, dev: torch.device) -> torch.Tensor:
    """Load per-channel FP8-quantized dense weight (matching live `inkling2_fp8_dense_absmax.safetensors`)."""
    if fp8_sf is not None and key in fp8_sf.keys():
        wq = fp8_sf.get_tensor(key).to(dev)
        sc = fp8_sf.get_tensor(key + "_scale").to(dev, dtype=torch.float32)
        return (wq.float() * sc[:, None]).half()
    w = ws.get(key)
    wf = w.float()
    sc = (wf.abs().amax(dim=1).clamp_min(1e-12) / 448.0)
    q = (wf / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * sc[:, None]).half()


@torch.no_grad()
def run_inkling(args) -> dict:
    ink_tools = str(REPO_ROOT / "packages/inkling-v100/tools")
    if ink_tools not in sys.path:
        sys.path.insert(0, ink_tools)
    from eval_fp8_oracle import (
        WeightStore,
        attn_res_f32,
        dequant_mxfp8_expert,
        dequant_nvfp4_expert,
        dynamic_sconv_f32,
        l2_clip_f32,
        rms_norm_f32,
        static_sconv_f32,
    )
    from eval_inkling_kv import make_long_needle_prompt, make_long_prose_prompts

    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir)
    cfg_all = json.loads((model_dir / "config.json").read_text())
    mcfg = cfg_all.get("text_config", cfg_all)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    cfgs = inkling_prefill_configs()
    if args.configs.strip():
        want = {c.strip() for c in args.configs.split(",") if c.strip()}
        want.add("ref_exact")
        cfgs = [c for c in cfgs if c.name in want]
    assert cfgs[0].name == "ref_exact"

    seq_pairs = make_long_prose_prompts(tok, target_len=args.prose_len)
    for k in range(args.n_needles):
        seq_pairs.append(make_long_needle_prompt(tok, seed=700 + k, n_filler=args.needle_filler))
    seqs = [p[0] for p in seq_pairs]
    needle_tails = [p[1] for p in seq_pairs]

    n_cfgs = len(cfgs)
    n_seqs = len(seqs)
    print(
        f"[Inkling Prefill Pack Bench] {n_cfgs} configs | {n_seqs} seqs "
        f"({sum(s.numel() for s in seqs)} toks, needle_ans={sum(needle_tails)}) | dev={dev}",
        flush=True,
    )

    fp8_path = Path(args.fp8_dense_path) if args.fp8_dense_path else (REPO_ROOT / "weights/inkling2-mini/inkling2_fp8_dense_absmax.safetensors")
    fp8_sf = safe_open(str(fp8_path), framework="pt", device="cpu") if fp8_path.is_file() else None
    print(f"  QPN8 dense weights: {'loaded ' + str(fp8_path) if fp8_sf else 'on-the-fly absmax E4M3FN'}", flush=True)

    ws = WeightStore(None, set(), torch.float16, model_dir=model_dir)
    H = mcfg["hidden_size"]
    num_layers = mcfg["num_hidden_layers"]
    local_ids = set(mcfg["local_layer_ids"])
    core_start = mcfg["loop_config"]["core_start"]
    core_end = mcfg["loop_config"]["core_end"]
    num_passes = mcfg["loop_config"]["num_passes"]
    block_size = mcfg["n_layers_per_attn_res_block"]
    eps = mcfg["rms_norm_eps"]
    n_heads = mcfg["num_attention_heads"]
    n_kv = mcfg["num_key_value_heads"]
    hd = mcfg["head_dim"]
    d_rel = mcfg["d_rel"]
    rel_extent = mcfg["rel_extent"]
    sw = mcfg["sliding_window_size"]
    qk_clip = mcfg["qk_l2_clip_threshold"]
    rel_clip = mcfg["rel_l2_clip_threshold"]
    gate_cap = mcfg["mlp_gate_softcap"]
    up_cap = mcfg["mlp_up_softcap"]
    route_scale = mcfg["route_scale"]
    topk = mcfg["num_experts_per_tok"]
    softcap = mcfg["final_logit_softcapping"]
    unpadded_vocab = mcfg["unpadded_vocab_size"]
    rep = n_heads // n_kv

    inv_sqrt_h = H ** -0.5
    attn_queries = [ws.get(f"model.llm.attn_res.attn_queries.{i}", torch.float32).view(-1, H) * inv_sqrt_h for i in range(num_layers - 1)]
    mlp_queries = [ws.get(f"model.llm.attn_res.mlp_queries.{i}", torch.float32).view(1, H) * inv_sqrt_h for i in range(num_layers)]
    output_query = ws.get("model.llm.attn_res.output_query", torch.float32).view(1, H) * inv_sqrt_h
    q_cp = ws.get("model.llm.middle_cycle_cross_pass_queries", torch.float32).view(-1, 2, H)
    kv_cp = ws.get("model.llm.middle_cycle_cross_pass_kv_queries", torch.float32).view(-1, 2, H)
    msg_queries = torch.stack((q_cp[:, 0], kv_cp[:, 0], kv_cp[:, 1], q_cp[:, 1]), dim=1) * inv_sqrt_h

    embed_w = ws.get("model.llm.embed.weight")
    embed_norm_w = ws.get("model.llm.embed_norm.weight")
    final_norm_w = ws.get("model.llm.norm.weight")

    tau_list, init_s0 = [], []
    for ids in seqs:
        T = ids.numel()
        pos = torch.arange(T, device=dev, dtype=torch.float32)
        tau_list.append(1.0 + mcfg["log_scaling_alpha"] * torch.log(((pos + 1.0) / mcfg["log_scaling_n_floor"]).clamp_min(1.0)))
        emb = F.embedding(ids.to(dev), embed_w)
        init_s0.append(rms_norm_f32(emb, embed_norm_w, eps).half().cpu())
    del embed_w

    def make_state(ci: int, si: int) -> dict:
        T = seqs[si].numel()
        stack = torch.zeros((6, T, H), dtype=torch.float16)
        stack[0].copy_(init_s0[si])
        return {
            "ci": ci, "si": si, "T": T, "stack": stack, "num_blocks": 0,
            "inputs": None, "bank": None, "prelude_blocks": None, "prelude_partial": None, "prelude_dests": None,
        }

    states = [make_state(ci, si) for ci in range(n_cfgs) for si in range(n_seqs)]
    wrap_stats: list[dict[str, WrapStats]] = [{g: WrapStats() for g in c.rules} for c in cfgs]

    visits = [(i, 0) for i in range(core_start)]
    visits += [(i, p) for p in range(num_passes) for i in range(core_start, core_end)]
    visits += [(i, 0) for i in range(core_end, num_layers)]

    def lin(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return _mm_f16_to_f32(x, w)

    for visit, (i, pass_idx) in enumerate(visits):
        tv = time.time()
        is_local = i in local_ids
        looped = pass_idx > 0
        pfx = f"model.llm.layers.{i}"

        if is_local:
            an_w = ws.get(f"{pfx}.attn_norm.weight").view(1, H)
        else:
            an_w = torch.stack([
                ws.get(f"{pfx}.q_input_norm.weight"),
                ws.get(f"{pfx}.k_input_norm.weight"),
                ws.get(f"{pfx}.v_input_norm.weight"),
            ], dim=0)
        mn_w = ws.get(f"{pfx}.mlp_norm.weight").view(1, H)

        wq = _load_fp8_dense_weight(fp8_sf, ws, f"{pfx}.attn.wq_du.weight", dev)
        wr = _load_fp8_dense_weight(fp8_sf, ws, f"{pfx}.attn.wr_du.weight", dev)
        wg = _load_fp8_dense_weight(fp8_sf, ws, f"{pfx}.attn.gate_attn.weight", dev)
        wsink = _load_fp8_dense_weight(fp8_sf, ws, f"{pfx}.attn.attn_sink_proj.weight", dev)
        wk = _load_fp8_dense_weight(fp8_sf, ws, f"{pfx}.attn.wk_dv.weight", dev)
        wv = _load_fp8_dense_weight(fp8_sf, ws, f"{pfx}.attn.wv_dv.weight", dev)
        wo = _load_fp8_dense_weight(fp8_sf, ws, f"{pfx}.attn.wo_ud.weight", dev)
        w_qrg = torch.cat([wq, wr, wg], dim=0)
        w_qrgkv = torch.cat([wq, wr, wg, wk, wv], dim=0) if is_local else None
        w_cache = QuantizedWeightCache()

        q_scale = ws.get(f"{pfx}.attn.q_l2_clip.scale").view(n_heads, hd)
        r_scale = ws.get(f"{pfx}.attn.rel_l2_clip.scale").view(n_heads, d_rel)
        rel_proj = ws.get(f"{pfx}.attn.rel_logits_proj.proj")
        if is_local:
            k_sw, v_sw = ws.get(f"{pfx}.attn.k_sconv.weight"), ws.get(f"{pfx}.attn.v_sconv.weight")
            k_wp = v_wp = None
        else:
            k_sw, v_sw = ws.get(f"{pfx}.attn.k_sconv.static_w"), ws.get(f"{pfx}.attn.v_sconv.static_w")
            k_wp, v_wp = ws.get(f"{pfx}.attn.k_sconv.weight_proj"), ws.get(f"{pfx}.attn.v_sconv.weight_proj")
        attn_sw = ws.get(f"{pfx}.attn_sconv.weight")
        mlp_sw = ws.get(f"{pfx}.mlp_sconv.weight")

        if looped:
            c_down = torch.stack([ws.get(f"{pfx}.controllers.{s}.down_weight") for s in ("attn", "k", "v", "mlp")], 0)
            c_gain = torch.stack([ws.get(f"{pfx}.controllers.{s}.gain_weight") for s in ("attn", "k", "v", "mlp")], 0)
            c_fgt = torch.stack([ws.get(f"{pfx}.controllers.{s}.forget_weight") for s in ("attn", "k", "v", "mlp")], 0)
        else:
            c_down = c_gain = c_fgt = None

        gate_w = ws.get(f"{pfx}.mlp.gate.weight")
        gate_b = ws.get(f"{pfx}.mlp.gate.bias", torch.float32)

        is_nvfp4 = i < 20
        sf = ws.sf
        w13_slice = sf.get_slice(f"{pfx}.mlp.experts.w13_weight")
        s13_slice = sf.get_slice(f"{pfx}.mlp.experts.w13_weight_scale")
        w2_slice = sf.get_slice(f"{pfx}.mlp.experts.w2_weight")
        s2_slice = sf.get_slice(f"{pfx}.mlp.experts.w2_weight_scale")
        if is_nvfp4:
            g13_all = sf.get_tensor(f"{pfx}.mlp.experts.w13_weight_amax").float() / sf.get_tensor(f"{pfx}.mlp.experts.w13_weight_outer_scale_denominator").float()
            g2_all = sf.get_tensor(f"{pfx}.mlp.experts.w2_weight_amax").float() / sf.get_tensor(f"{pfx}.mlp.experts.w2_weight_outer_scale_denominator").float()

        if visit + 1 == len(visits):
            next_q, next_nw = output_query, final_norm_w.view(1, H)
        else:
            ni, npass = visits[visit + 1]
            next_q = attn_queries[ni - 1]
            if npass:
                next_nw = None
            elif ni in local_ids:
                next_nw = ws.get(f"model.llm.layers.{ni}.attn_norm.weight").view(1, H)
            else:
                next_nw = torch.stack([
                    ws.get(f"model.llm.layers.{ni}.q_input_norm.weight"),
                    ws.get(f"model.llm.layers.{ni}.k_input_norm.weight"),
                    ws.get(f"model.llm.layers.{ni}.v_input_norm.weight"),
                ], dim=0)

        pre_mlp = []
        active_experts: set[int] = set()

        for st in states:
            ci, si, T = st["ci"], st["si"], st["T"]
            cfg = cfgs[ci]
            r_qkvr = cfg.rules.get("ink_qkvr")
            r_wo = cfg.rules.get("ink_wo")
            st_qkvr = wrap_stats[ci].get("ink_qkvr")
            st_wo = wrap_stats[ci].get("ink_wo")

            stack = st["stack"].to(dev, dtype=torch.float32)
            nb = st["num_blocks"]
            inputs = st["inputs"].to(dev, dtype=torch.float32) if st["inputs"] is not None else None
            bank = st["bank"].to(dev, dtype=torch.float32) if st["bank"] is not None else None

            if i == core_start and not looped:
                st["prelude_blocks"] = nb
                st["prelude_partial"] = stack[nb].half().cpu().clone()
            elif i == core_start:
                bank = stack[st["prelude_blocks"] + 1 : nb + 1].clone()
                st["bank"] = bank.half().cpu()
                nb = st["prelude_blocks"]
                st["num_blocks"] = nb
                stack[nb].copy_(st["prelude_partial"].to(dev, dtype=torch.float32))
                if st["prelude_dests"] is None:
                    pd = attn_res_f32(stack[:nb], stack[nb], None, attn_queries[i - 1], None, 0.0, True)
                    st["prelude_dests"] = pd.half().cpu()
                    inputs = pd
                else:
                    inputs = st["prelude_dests"].to(dev, dtype=torch.float32)

            partial = stack[nb]
            messages = None
            if looped:
                assert bank is not None and inputs is not None
                messages = attn_res_f32(bank[:1], bank[1], None, msg_queries[i - core_start], None, 0.0, True)
                dests = inputs.expand(3, -1, -1) if is_local else inputs
                nw = an_w.expand(3, -1) if is_local else an_w
                attn_in = []
                for s_idx in range(3):
                    d_norm = rms_norm_f32(dests[s_idx], None, 1e-6)
                    m_norm = rms_norm_f32(messages[s_idx], None, 1e-6)
                    pair = torch.cat([d_norm, m_norm], dim=-1)
                    hid = lin(pair, c_down[s_idx]).half()
                    gain = torch.tanh(lin(hid, c_gain[s_idx]))
                    fgt = torch.tanh(lin(hid, c_fgt[s_idx]))
                    blended = (1.0 - fgt) * dests[s_idx] + gain * messages[s_idx]
                    attn_in.append(rms_norm_f32(blended, nw[s_idx], eps))
                x_q, x_k, x_v = attn_in[0], attn_in[1], attn_in[2]
            elif inputs is None:
                x_q = rms_norm_f32(partial, an_w[0], eps)
                x_k = x_v = x_q
            else:
                x_q = inputs[0]
                x_k = inputs[0] if is_local else inputs[1]
                x_v = inputs[0] if is_local else inputs[2]

            if is_local and not looped:
                assert w_qrgkv is not None
                out_all = run_linear_packed(x_q.half(), w_qrgkv, "ink_qrgkv", r_qkvr, w_cache, tp_k_shards=1, stats=st_qkvr)
                q, r, gate_a, k, v = torch.split(out_all, [wq.shape[0], wr.shape[0], wg.shape[0], wk.shape[0], wv.shape[0]], dim=-1)
                q = q.view(T, n_heads, hd)
                r = r.view(T, n_heads, d_rel)
            else:
                out_qrg = run_linear_packed(x_q.half(), w_qrg, "ink_qrg", r_qkvr, w_cache, tp_k_shards=1, stats=st_qkvr)
                q, r, gate_a = torch.split(out_qrg, [wq.shape[0], wr.shape[0], wg.shape[0]], dim=-1)
                q = q.view(T, n_heads, hd)
                r = r.view(T, n_heads, d_rel)
                k = run_linear_packed(x_k.half(), wk, "ink_k", r_qkvr, w_cache, tp_k_shards=1, stats=st_qkvr)
                v = run_linear_packed(x_v.half(), wv, "ink_v", r_qkvr, w_cache, tp_k_shards=1, stats=st_qkvr)
            sinks = lin(x_q, wsink)

            if is_local:
                k = static_sconv_f32(k, k_sw)
                v = static_sconv_f32(v, v_sw)
            else:
                k = dynamic_sconv_f32(k, k_sw, lin(x_k, k_wp), hd)
                v = dynamic_sconv_f32(v, v_sw, lin(x_v, v_wp), hd)

            q_c = l2_clip_f32(q * q_scale.float().unsqueeze(0), qk_clip, eps).half().float()
            r_c = l2_clip_f32(r * r_scale.float().unsqueeze(0), rel_clip, eps).half().float()
            if not is_local:
                q_c = q_c * tau_list[si][:, None, None]
                r_c = r_c * tau_list[si][:, None, None]
            k_c = quant_fp8_e4m3(l2_clip_f32(k.view(T, n_kv, hd), qk_clip, eps))
            v_c = quant_fp8_e4m3(rms_norm_f32(v.view(T, n_kv, hd), None, eps))

            idx = torch.arange(T, device=dev)
            rel_all = torch.einsum("thd,de->the", r_c, rel_proj.float())
            dist = idx[:, None] - idx[None, :]
            in_rel = (dist >= 0) & (dist < rel_extent)
            safe_dist = dist.clamp(0, rel_extent - 1)
            rel_b = rel_all.permute(1, 0, 2).gather(2, safe_dist.unsqueeze(0).expand(n_heads, T, T))
            rel_b = torch.where(in_rel.unsqueeze(0), rel_b, torch.zeros_like(rel_b))

            k_exp = k_c.repeat_interleave(rep, dim=1)
            v_exp = v_c.repeat_interleave(rep, dim=1)
            scores = torch.einsum("thd,shd->hts", q_c, k_exp) * (hd ** -0.5) + rel_b
            causal_mask = dist >= 0
            if is_local:
                causal_mask = causal_mask & (dist < sw)
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
            lse = torch.logsumexp(scores, dim=-1)
            probs = torch.softmax(scores, dim=-1)
            o = torch.einsum("hts,shd->thd", probs, v_exp)
            o = o * torch.sigmoid(gate_a.view(T, n_heads, hd))
            o = o * torch.sigmoid(lse.t() - sinks).unsqueeze(-1)

            wo_out = run_linear_packed(o.reshape(T, n_heads * hd).half(), wo, "ink_wo", r_wo, w_cache, tp_k_shards=4, stats=st_wo)
            attn_out = static_sconv_f32(wo_out, attn_sw)

            first = (i % block_size == 0)
            mlp_q = mlp_queries[i]
            mlp_nw = None if messages is not None else mn_w
            if first:
                mlp_in = attn_res_f32(stack[: nb + 1], attn_out, None, mlp_q, mlp_nw, eps, True)
            else:
                mlp_in = attn_res_f32(stack[:nb], partial, attn_out, mlp_q, mlp_nw, eps, True)
            if messages is not None:
                d_norm = rms_norm_f32(mlp_in[0], None, 1e-6)
                m_norm = rms_norm_f32(messages[3], None, 1e-6)
                pair = torch.cat([d_norm, m_norm], dim=-1)
                hid = lin(pair, c_down[3]).half()
                gain = torch.tanh(lin(hid, c_gain[3]))
                fgt = torch.tanh(lin(hid, c_fgt[3]))
                blended = (1.0 - fgt) * mlp_in[0] + gain * messages[3]
                mlp_x = rms_norm_f32(blended, mn_w[0], eps).half()
            else:
                mlp_x = mlp_in[0].half()

            residual = None if first else partial
            if residual is None:
                nb += 1
                st["num_blocks"] = nb

            r_logits = torch.mm(mlp_x, gate_w.half().t(), out_dtype=torch.float32)
            sel = torch.sigmoid(r_logits) + gate_b.unsqueeze(0)
            top_idx = torch.topk(sel, k=topk, dim=-1).indices
            r_w = torch.softmax(F.logsigmoid(r_logits.gather(1, top_idx)), dim=-1) * route_scale
            active_experts.update(top_idx.unique().tolist())

            pre_mlp.append((
                st,
                mlp_x.cpu(),
                top_idx.cpu(),
                r_w.cpu(),
                attn_out.half().cpu(),
                residual.half().cpu() if residual is not None else None,
            ))
            st["stack"].copy_(stack.half().cpu())

        # Single-pass BATCHED MoE dispatch (bit-identical to eval_inkling_kv.py)
        seq_lens = [st["T"] for st in states]
        mlp_x_all = torch.cat([item[1] for item in pre_mlp], dim=0)
        top_idx_all = torch.cat([item[2] for item in pre_mlp], dim=0)
        r_w_all = torch.cat([item[3] for item in pre_mlp], dim=0)
        N_tot = mlp_x_all.shape[0]
        moe_all = torch.zeros((N_tot, H), dtype=torch.float32)

        flat_e = top_idx_all.reshape(-1)
        flat_tok = torch.arange(N_tot, dtype=torch.long).repeat_interleave(topk)
        flat_w = r_w_all.reshape(-1)
        perm = torch.argsort(flat_e, stable=False)
        sorted_e = flat_e[perm]
        sorted_tok = flat_tok[perm]
        sorted_w = flat_w[perm]
        n_exp_total = int(gate_w.shape[0])
        counts = torch.bincount(sorted_e, minlength=n_exp_total).tolist()
        offs = 0
        for e in range(n_exp_total):
            cnt = counts[e]
            if cnt == 0:
                continue
            tok_e = sorted_tok[offs : offs + cnt]
            w_e = sorted_w[offs : offs + cnt]
            offs += cnt
            if is_nvfp4:
                we13 = dequant_nvfp4_expert(w13_slice[e].to(dev), s13_slice[e].to(dev), float(g13_all[e].item())).half()
                we2 = dequant_nvfp4_expert(w2_slice[e].to(dev), s2_slice[e].to(dev), float(g2_all[e].item())).half()
            else:
                we13 = dequant_mxfp8_expert(w13_slice[e].to(dev), s13_slice[e].to(dev)).half()
                we2 = dequant_mxfp8_expert(w2_slice[e].to(dev), s2_slice[e].to(dev)).half()
            for c0 in range(0, cnt, 8192):
                c1 = min(c0 + 8192, cnt)
                tc = tok_e[c0:c1]
                xin = mlp_x_all[tc].to(dev)
                gu = torch.mm(xin, we13.t(), out_dtype=torch.float32)
                g_val = gate_cap * torch.tanh(gu[:, 0::2] / gate_cap)
                u_val = up_cap * torch.tanh(gu[:, 1::2] / up_cap)
                dn = torch.mm((F.silu(g_val) * u_val).half(), we2.t(), out_dtype=torch.float32)
                moe_all.index_add_(0, tc, (dn * w_e[c0:c1].to(dev).unsqueeze(-1)).cpu())
            del we13, we2
        moe_outs = list(torch.split(moe_all, seq_lens, dim=0))
        del w_cache

        for bi, (st, _, _, _, attn_out_c, residual_c) in enumerate(pre_mlp):
            nb = st["num_blocks"]
            stack = st["stack"].to(dev, dtype=torch.float32)
            m_conv = static_sconv_f32(moe_outs[bi].to(dev), mlp_sw)
            acc = attn_out_c.to(dev, dtype=torch.float32)
            if residual_c is not None:
                acc = acc + residual_c.to(dev, dtype=torch.float32)
            stack[nb].copy_(acc + m_conv)
            st["inputs"] = attn_res_f32(stack[:nb], stack[nb], None, next_q, next_nw, eps, True).half().cpu()
            st["stack"].copy_(stack.half().cpu())

        if (visit + 1) % 6 == 0 or visit == 0 or visit + 1 == len(visits):
            torch.cuda.empty_cache()
            print(f"  [Inkling V{visit:2d} L{i:2d}p{pass_idx}] done ({time.time() - tv:.1f}s | elapsed {time.time() - t0:.0f}s)", flush=True)

    # Final lm_head evaluation
    unembed_w = _load_fp8_dense_weight(fp8_sf, ws, "model.llm.unembed.weight", dev)
    accs = [LogitMetricsAccumulator() for _ in range(n_cfgs)]
    ref_nll_sum, ref_nll_cnt = 0.0, 0
    for si in range(n_seqs):
        ids = seqs[si]
        T = ids.numel()
        ntail = needle_tails[si]
        n_pos = T - 1
        nm_full = None
        if ntail > 0:
            nm_full = torch.zeros((n_pos,), dtype=torch.bool)
            nm_full[-min(ntail, n_pos) :] = True
        h_ref = states[0 * n_seqs + si]["inputs"][0, :-1].to(dev)
        for c0 in range(0, n_pos, 256):
            c1 = min(c0 + 256, n_pos)
            lr = lin(h_ref[c0:c1], unembed_w)[:, :unpadded_vocab]
            lr = softcap * torch.tanh(lr / softcap)
            tgt = ids[1 + c0 : 1 + c1]
            ref_nll_sum += float(F.cross_entropy(lr, tgt.to(dev), reduction="sum").item())
            ref_nll_cnt += int(tgt.numel())
            nm = nm_full[c0:c1] if nm_full is not None else None
            accs[0].update(lr, lr, tgt, nm)
            for ci in range(1, n_cfgs):
                hm = states[ci * n_seqs + si]["inputs"][0, c0:c1].to(dev)
                lt = lin(hm, unembed_w)[:, :unpadded_vocab]
                lt = softcap * torch.tanh(lt / softcap)
                accs[ci].update(lr, lt, tgt, nm)
    print(f"  [Ref QPN8 exact] mean NLL = {ref_nll_sum / max(ref_nll_cnt, 1):.4f} over {ref_nll_cnt} tokens", flush=True)

    rows = []
    for ci, cfg in enumerate(cfgs):
        r = {"name": cfg.name, "desc": cfg.desc}
        r.update(accs[ci].summary())
        r["wraps"] = {g: wrap_stats[ci][g].summary(cfg.rules[g].scheme) for g in cfg.rules}
        rows.append(r)

    print(f"\n=== Inkling-2-Mini Packed Prefill Quality & Wrap-Margin Audit ({time.time() - t0:.1f}s) ===\n")
    print(format_prefill_table(rows))
    return {"model": "Inkling-2-Mini", "elapsed_s": round(time.time() - t0, 1), "results": rows}


def format_prefill_table(rows: list[dict]) -> str:
    lines = [
        "| Config | ΔNLL | KL mean | Top-1 % | Needle ΔNLL | Needle Top-1 % | Hardware Wrap Margin Audit (per layer group) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        wparts = []
        for g, ws in r.get("wraps", {}).items():
            tag = "OK" if ws["mismatch_elems"] == 0 else f"WRAP({ws['mismatch_elems']}e/{ws['mismatch_row_pct']:.1f}%r)"
            wparts.append(f"{g}:{tag} max|S0|={ws['max_S0']}/{ws['S_lim']}({ws['S_headroom']:.2f}x) max|n|={ws['max_n']/1e6:.2f}M")
        lines.append(
            f"| `{r['name']}` | {r['dnll']:+.6f} | {r['kl_mean']:.6f} | {r['top1_pct']:.2f}% | "
            f"{r.get('needle_dnll', 0.0):+.6f} | {r.get('needle_top1_pct', 100.0):.2f}% | {' ; '.join(wparts)} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["q27", "inkling"], required=True)
    ap.add_argument("--model-dir", default="")
    ap.add_argument("--eval-shard", default="/data/dfly2-checkpoints/q27/eval/eval_shard.pt")
    ap.add_argument("--fp8-dense-path", default="")
    ap.add_argument("--n-docs", type=int, default=6)
    ap.add_argument("--doc-len", type=int, default=1536)
    ap.add_argument("--n-needles", type=int, default=4)
    ap.add_argument("--needle-haystack-toks", type=int, default=900)
    ap.add_argument("--prose-len", type=int, default=0)
    ap.add_argument("--needle-filler", type=int, default=38)
    ap.add_argument("--configs", default="", help="Optional comma-separated config names")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if not args.model_dir:
        args.model_dir = "/data/models/Qwen3.8-27B-NVFP4" if args.model == "q27" else os.environ.get("INKLING_MODEL_DIR", "/data/models/Inkling-2-Mini")

    res = run_q27(args) if args.model == "q27" else run_inkling(args)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
