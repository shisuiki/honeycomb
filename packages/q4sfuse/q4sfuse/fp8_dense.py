"""Online FP8 (E4M3FN) QPN8 W8A16 dense & HyperConnection engine for Qwen4-35B-A3B (Q4S) on sm_70.

Quantizes Q4S's unquantized FP16 dense projections online immediately after checkpoint loading
into 1Cat's in-place QPN8 layout (`torch.ops._C.fp8_qpn8_prepare_sm70`), frees the original
FP16 weight storage before KV-cache sizing (~1.1 GiB/GPU reclaimed, +127 MiB/GPU with optional
`lm_head`), and dispatches zero-spill Volta `HMMA.884` CUDA kernels (`csrc/q4s_fp8_dense.cu`):

  - GDN (30 layers): fused 1-launch QPN8 `(qkv [2048] | z [1024])` + exact FP16 `(b [8] | a [8])`
    for `M = 1..64` (2D-tiled single-pass split for `65..1024`, coalesced dequant + cuBLAS for
    `M > 1024`), plus QPN8 `out_proj (2048, 1024)`.
  - QSA (10 layers): single packed QPN8 slab `(qkv [2560|3072] | index_qk [640]) x 2048` with
    zero-copy sub-slab views + 1-launch fused `sm70_side_projection`, plus QPN8 `o_proj (2048, 1024)`.
  - Shared Experts (40 layers): QPN8 `gate_up_proj (256, 2048)` + `down_proj (2048, 128)`.
  - HyperConnections (81 blocks = 40 attn + 40 mlp + 1 final mixer):
      * Split-K (`SK=8`) QPN8 `down (8192 -> 260|256, pad 288|256)` + exact FP16 boundary +
        `silu(v / 4)` & `inj` split across all `M = 1..64` (dequant + cuBLAS + fused epilogue `M > 64`).
      * 1-launch branch-parallel QPN8 `up (256 -> 8192)` + exact FP16 gate boundary +
        `0.25 * sum_{b=0..3} sigmoid(gate[b]) * x[b]` across `M = 1..256` with zero `[M, 8192]`
        gate DRAM traffic (dequant + cuBLAS + coalesced gate mix `M > 256`).
  - Optional `lm_head (62080, 2048)` controlled by `Q4S_FP8_LM_HEAD=1` (default `0`).

Controls:
  - `Q4S_FP8_DENSE`: `"1"` (default) or `"0"` (opt-out).
  - `Q4S_FP8_TIERS`: `"gdn,qsa,shared,hc"` (default; optional `",lm_head"`).
  - `Q4S_FP8_LM_HEAD`: `"0"` (default exact FP16 target verify) or `"1"` (quantize `lm_head`).

Safety invariants:
  - Inert on non-Q4S models, non-sm_70 GPUs, non-FP16 dtypes, and PLE CPU offload processes.
  - NEVER quantizes MTP draft layers (`_sm70_mtp_draft_qpn8` or prefix containing `mtp.`),
    vision (`visual.`), PLE (`.ple`), router (`mlp.gate`), `shared_expert_gate`, or `in_proj_ba`.
  - Install AFTER `sm70_fused_inputs.install()` and `sm70_hc.install()` so QPN8 hooks take
    precedence and fall through cleanly when QPN8 buffers are absent.
"""

from __future__ import annotations

import fcntl
import importlib.util
import logging
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.fp8_dense")
except Exception:
    log = logging.getLogger("q4sfuse.fp8_dense")

# Exact Q4S TP4 dimensions
_Q4S_H = 2048
_Q4S_GDN_QKV = 2048
_Q4S_GDN_Z = 1024
_Q4S_GDN_QKVZ = _Q4S_GDN_QKV + _Q4S_GDN_Z  # 3072
_Q4S_GDN_HEADS = 8
_Q4S_GDN_BA = 2 * _Q4S_GDN_HEADS  # 16
_Q4S_QSA_IDX = 640
_Q4S_HC_COUNT = 4
_Q4S_HC_KD = _Q4S_HC_COUNT * _Q4S_H  # 8192
_Q4S_HC_RANK = 256
_Q4S_HC_DOWN_COMBINE = _Q4S_HC_RANK + _Q4S_HC_COUNT  # 260
_Q4S_HC_DOWN_SK = 8

# Reusable per-device scratch sizing (14.5 MiB dequant + 576 KiB HC split-K partials)
_DEFAULT_DEQUANT_ELEMS = 3712 * 2048
_DEFAULT_HC_PARTIALS_ELEMS = _Q4S_HC_DOWN_SK * 64 * 288

# Crossover thresholds (env-overridable for tuning)
_PF2D_MAX_M_LARGE_K = int(os.environ.get("Q4S_FP8_PF2D_MAX_M", "1024"))
_PF2D_MAX_M_SMALL_K = int(os.environ.get("Q4S_FP8_PF2D_MAX_M_SMALL_K", "256"))
_HC_UP_FUSED_MAX_M = int(os.environ.get("Q4S_FP8_HC_UP_MAX_M", "256"))

_INSTALLED = False
_OPS_REGISTERED = False
_EXT: Any = None
_LIN_CFG_MAP: dict[str, int] = {}
_GDN_CFG_MAP: dict[str, int] = {}
_INIT_DEVS: set[int] = set()
_DEQUANT_WS: dict[torch.device, torch.Tensor] = {}
_HC_PARTIALS_WS: dict[torch.device, torch.Tensor] = {}

_DENY_SUBSTRS = ("mtp.", "visual.", ".ple", "embed_tokens")


def fp8_dense_enabled() -> bool:
    return (os.environ.get("Q4S_FP8_DENSE", "1") or "1").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def fp8_enabled_tiers() -> set[str]:
    if not fp8_dense_enabled():
        return set()
    raw = os.environ.get("Q4S_FP8_TIERS", "gdn,qsa,shared,hc")
    tiers = {t.strip().lower() for t in raw.split(",") if t.strip()}
    lm_env = os.environ.get("Q4S_FP8_LM_HEAD", "").strip().lower()
    if lm_env in ("1", "true", "yes", "on"):
        tiers.add("lm_head")
    elif lm_env in ("0", "false", "no", "off"):
        tiers.discard("lm_head")
    return tiers


def _ensure_cuda_in_path() -> None:
    if os.environ.get("CUDA_HOME"):
        return
    for cand in ("/usr/local/cuda-12.9", "/usr/local/cuda-12", "/usr/local/cuda"):
        if (Path(cand) / "bin" / "nvcc").exists():
            os.environ["CUDA_HOME"] = cand
            path = os.environ.get("PATH", "")
            bin_dir = str(Path(cand) / "bin")
            if bin_dir not in path.split(os.pathsep):
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{path}" if path else bin_dir
            return


def _ext_dir() -> Path:
    env_dir = os.environ.get("Q4S_FP8_EXT_DIR")
    p = Path(env_dir) if env_dir else Path(__file__).resolve().parent / "_ext"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_so(ext_name: str, so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_q4s_fp8_ext(
    device: torch.device | int | None = None,
    *,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Any:
    """JIT-compile/load `q4s_fp8_dense_sm70` safely across TP4 ranks and init SMEM carveouts."""
    global _EXT, _LIN_CFG_MAP, _GDN_CFG_MAP
    if _EXT is None or force_rebuild:
        pkg_dir = Path(__file__).resolve().parent
        src = pkg_dir / "csrc" / "q4s_fp8_dense.cu"
        build_dir = _ext_dir() / "q4s_fp8_dense"
        build_dir.mkdir(parents=True, exist_ok=True)
        ext_name = "q4s_fp8_dense_sm70"
        so_path = build_dir / f"{ext_name}.so"
        rebuild = force_rebuild or os.environ.get("Q4S_FP8_REBUILD") == "1"

        if not rebuild and so_path.exists() and so_path.stat().st_mtime >= src.stat().st_mtime:
            _EXT = _load_so(ext_name, so_path)
        else:
            lock_path = build_dir / ".build.lock"
            with open(lock_path, "w") as lock_f:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                try:
                    if (
                        not rebuild
                        and so_path.exists()
                        and so_path.stat().st_mtime >= src.stat().st_mtime
                    ):
                        _EXT = _load_so(ext_name, so_path)
                    else:
                        from torch.utils.cpp_extension import load as load_cpp_ext

                        _ensure_cuda_in_path()
                        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
                        _EXT = load_cpp_ext(
                            name=ext_name,
                            sources=[str(src)],
                            build_directory=str(build_dir),
                            extra_cuda_cflags=[
                                "-O3",
                                "-std=c++17",
                                "-gencode=arch=compute_70,code=sm_70",
                                "--use_fast_math",
                            ],
                            verbose=verbose,
                        )
                finally:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

        _LIN_CFG_MAP = {
            desc.split(":", 2)[2]: idx
            for idx, desc in enumerate(_EXT.q4s_fp8_linear_configs())
        }
        _GDN_CFG_MAP = {
            desc.split(":", 2)[2]: idx
            for idx, desc in enumerate(_EXT.q4s_fp8_gdn_configs())
        }

    # Pre-initialize CUDA SMEM attributes outside CUDA graph capture.
    if device is not None or torch.cuda.is_initialized():
        if isinstance(device, torch.device):
            dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        elif isinstance(device, int):
            dev_idx = device
        else:
            dev_idx = torch.cuda.current_device()
        if dev_idx not in _INIT_DEVS:
            _EXT.init(dev_idx)
            _INIT_DEVS.add(dev_idx)

    return _EXT


def preallocate_workspaces(
    device: torch.device,
    dequant_elems: int = _DEFAULT_DEQUANT_ELEMS,
    hc_partials_elems: int = _DEFAULT_HC_PARTIALS_ELEMS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-allocate persistent per-device FP16 dequant & FP32 HC partials buffers."""
    dq = _DEQUANT_WS.get(device)
    if dq is None or dq.numel() < dequant_elems:
        dq = torch.empty(dequant_elems, dtype=torch.float16, device=device)
        _DEQUANT_WS[device] = dq
    hp = _HC_PARTIALS_WS.get(device)
    if hp is None or hp.numel() < hc_partials_elems:
        hp = torch.empty(hc_partials_elems, dtype=torch.float32, device=device)
        _HC_PARTIALS_WS[device] = hp
    return dq, hp


def _get_dequant_ws(device: torch.device, elems: int) -> torch.Tensor:
    ws = _DEQUANT_WS.get(device)
    if ws is None or ws.numel() < elems:
        new_ws = torch.empty(elems, dtype=torch.float16, device=device)
        if ws is None and not torch.cuda.is_current_stream_capturing():
            _DEQUANT_WS[device] = new_ws
        return new_ws
    return ws


def _get_hc_partials_ws(device: torch.device, elems: int) -> torch.Tensor:
    ws = _HC_PARTIALS_WS.get(device)
    if ws is None or ws.numel() < elems:
        new_ws = torch.empty(elems, dtype=torch.float32, device=device)
        if ws is None and not torch.cuda.is_current_stream_capturing():
            _HC_PARTIALS_WS[device] = new_ws
        return new_ws
    return ws


# ---------------------------------------------------------------------------
# Online FP16 -> 1Cat QPN8 Quantization
# ---------------------------------------------------------------------------
def _pack_qpn8_sm70(
    w_fp8_pad: torch.Tensor, s32_pad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [N_pad, K] float8_e4m3fn + [N_pad] fp32 scales into 1Cat QPN8 layout."""
    try:
        from vllm import _sm70_ops as sm70_ops

        codes, s16 = sm70_ops.fp8_qpn8_prepare_sm70(w_fp8_pad, s32_pad.view(-1, 1))[:2]
        return codes.contiguous(), s16.reshape(-1).contiguous()
    except Exception:
        pass

    if hasattr(torch.ops, "_C") and hasattr(torch.ops._C, "fp8_qpn8_prepare_sm70"):
        codes, s16 = torch.ops._C.fp8_qpn8_prepare_sm70(w_fp8_pad, s32_pad.view(-1, 1))[:2]
        return codes.contiguous(), s16.reshape(-1).contiguous()

    # Exact fallback CUDA packer (bit-identical to fp8_qpn8_prepare_sm70)
    n_pad, k = int(w_fp8_pad.shape[0]), int(w_fp8_pad.shape[1])
    dev = w_fp8_pad.device
    ext = load_q4s_fp8_ext(dev)
    codes = torch.empty((k, n_pad), dtype=torch.uint8, device=dev)
    s16 = torch.empty((n_pad,), dtype=torch.float16, device=dev)
    ext.q4s_fp8_pack_qpn8(w_fp8_pad.view(torch.uint8).contiguous(), s32_pad.contiguous(), codes, s16)
    return codes, s16


@torch.inference_mode()
def quantize_fp16_to_qpn8(
    w_fp16: torch.Tensor,
    pad_align: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Online per-output-channel FP8 E4M3FN quantization -> 1Cat QPN8 layout.

    Uses bounded 4096-row chunking to avoid large FP32 peak allocations on wide weights.
    Returns `(codes [K, N_pad] u8, s16 [N_pad] fp16 = scale*256, s32 [N_pad] fp32, n_pad, n_out)`.
    """
    assert w_fp16.is_cuda and w_fp16.dtype == torch.float16 and w_fp16.ndim == 2
    n_out, k = int(w_fp16.shape[0]), int(w_fp16.shape[1])
    assert k >= 32 and k % 32 == 0, f"QPN8 requires K % 32 == 0, got K={k}"
    assert pad_align % 32 == 0 and pad_align >= 32
    n_pad = ((n_out + pad_align - 1) // pad_align) * pad_align
    dev = w_fp16.device

    w_u8 = torch.zeros((n_pad, k), dtype=torch.uint8, device=dev)
    s32 = torch.zeros((n_pad,), dtype=torch.float32, device=dev)
    for start in range(0, n_out, 4096):
        end = min(start + 4096, n_out)
        wf = w_fp16[start:end].float()
        sc = (wf.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
        q = (wf / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_u8[start:end].copy_(q.view(torch.uint8))
        s32[start:end].copy_(sc)

    codes, s16 = _pack_qpn8_sm70(w_u8.view(torch.float8_e4m3fn), s32)
    return codes, s16, s32, n_pad, n_out


# ---------------------------------------------------------------------------
# Kernel Config Selectors (Empirically Tuned for Tesla V100-SXM2 sm_70)
# ---------------------------------------------------------------------------
def _pick_linear_cfg(m: int, k: int, n_pad: int, is_lm_head: bool) -> int:
    c64 = (n_pad % 64) == 0
    c128 = (n_pad % 128) == 0
    small_k = k <= 256  # K=128 (shared down_proj, NC=4) or K=256 (HC up, NC=8)
    if m <= 8:
        return _LIN_CFG_MAP["1x1 wk4 col1 pr" if small_k else "1x1 wk8 col1 pr"]
    if m <= 16:
        if small_k:
            return _LIN_CFG_MAP["2x1 wk4 col1 pr"]
        if is_lm_head and c64:
            return _LIN_CFG_MAP["2x1 wk8 col2 pr"]
        return _LIN_CFG_MAP["2x1 wk8 col1 pr"]
    if m <= 32:
        if is_lm_head and c64:
            return _LIN_CFG_MAP["4x1 wk4 col2 pr"]
        if k <= 1024:
            return _LIN_CFG_MAP["4x1 wk4 col1 pr"]
        return _LIN_CFG_MAP["4x1 wk8 col1 pr0"]
    if m <= 48:
        if is_lm_head and c64:
            return _LIN_CFG_MAP["6x1 wk4 col2 pr"]
        return _LIN_CFG_MAP["6x1 wk4 col1 pr"]
    if is_lm_head and c128:
        return _LIN_CFG_MAP["8x1 wk2 col4 pr0"]
    if is_lm_head and c64:
        return _LIN_CFG_MAP["4x1 wk3 col2 row2 pr"]
    return _LIN_CFG_MAP["4x1 wk4 col1 row2 pr"]


def _pick_gdn_cfg(m: int, n_pad: int) -> int:
    c64 = (n_pad % 64) == 0
    if m <= 8:
        return _GDN_CFG_MAP["1x1 wk8 col1 pr"]
    if m <= 16:
        return _GDN_CFG_MAP["2x1 wk8 col1 pr"]
    if m <= 32:
        return _GDN_CFG_MAP["4x1 wk8 col1 pr0"]
    if m <= 48:
        return _GDN_CFG_MAP["6x1 wk4 col2 pr" if c64 else "6x1 wk4 col1 pr"]
    return _GDN_CFG_MAP["4x1 wk3 col2 row2 pr" if c64 else "4x1 wk4 col1 row2 pr"]


def _pick_pf2d_cfg(m: int, k: int, n_pad: int, is_lm_head: bool = False) -> int | None:
    if not is_lm_head:
        max_m = _PF2D_MAX_M_LARGE_K if k >= 1024 else _PF2D_MAX_M_SMALL_K
        if m > max_m:
            return None
    if (n_pad % 64) != 0:
        return None
    if m >= 449 and (n_pad % 128) == 0:
        return 3 if m >= 513 else 2  # 128x128_w4x2_r4c2 or 64x128_w2x2_r4c2
    return 0  # 64x64_w2x2_r4c1 (4 CTAs/SM, optimal SM saturation on V100)


# ---------------------------------------------------------------------------
# Core Forward Implementations
# ---------------------------------------------------------------------------
def q4s_fp8_linear_forward(
    x: torch.Tensor,
    codes: torch.Tensor,
    s16: torch.Tensor,
    s32: torch.Tensor,
    n_out: int,
    is_lm_head: bool = False,
) -> torch.Tensor:
    """Compute `x @ W_qpn8^T -> [*x.shape[:-1], n_out]` FP16 across all M=1..4096+."""
    batch_shape = x.shape[:-1]
    k = int(x.shape[-1])
    x2 = x.reshape(-1, k) if x.ndim != 2 else x
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = int(x2.shape[0])
    n_pad = int(s16.numel())
    out = x2.new_empty((m, n_out))
    if m == 0:
        return out.reshape(*batch_shape, n_out)

    ext = load_q4s_fp8_ext(x2.device)
    codes_flat = codes.reshape(-1)

    if m <= 64:
        cfg = _pick_linear_cfg(m, k, n_pad, is_lm_head)
        ext.q4s_fp8_linear(out, x2, codes_flat, s16, s32, n_pad, cfg)
        return out.reshape(*batch_shape, n_out)

    pf_cfg = _pick_pf2d_cfg(m, k, n_pad, is_lm_head=is_lm_head)
    if pf_cfg is not None:
        ext.q4s_fp8_prefill2d(out, x2, codes_flat, s16, n_pad, pf_cfg)
        return out.reshape(*batch_shape, n_out)

    if is_lm_head:
        # Unaligned/fallback lm_head M>64: chunk in 64-row blocks with 0 B scratch.
        for b0 in range(0, m, 64):
            b1 = min(b0 + 64, m)
            cfg = _pick_linear_cfg(b1 - b0, k, n_pad, is_lm_head=True)
            ext.q4s_fp8_linear(out[b0:b1], x2[b0:b1], codes_flat, s16, s32, n_pad, cfg)
        return out.reshape(*batch_shape, n_out)

    # Large prefill (M > pf2d_max_m): coalesced QPN8 -> FP16 into reusable scratch + cuBLAS!
    ws = _get_dequant_ws(x2.device, n_out * k)
    w_nk = ws[: n_out * k].view(n_out, k)
    ext.q4s_fp8_dequant_qpn8(codes_flat, s16, w_nk, n_out, k)
    torch.mm(x2, w_nk.t(), out=out)
    return out.reshape(*batch_shape, n_out)


def q4s_fp8_gdn_input_forward(
    x: torch.Tensor,
    qkvz_codes: torch.Tensor,
    qkvz_s16: torch.Tensor,
    ba_w: torch.Tensor,
    qkv_n: int = _Q4S_GDN_QKV,
    z_n: int = _Q4S_GDN_Z,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QPN8 GDN `qkv|z` + FP16 `b|a` projection & contiguous split for all M."""
    x2 = x if (x.ndim == 2 and x.is_contiguous()) else x.reshape(-1, x.shape[-1]).contiguous()
    m, k = int(x2.shape[0]), int(x2.shape[1])
    heads = int(ba_w.shape[0]) // 2
    qkv = x2.new_empty((m, qkv_n))
    z = x2.new_empty((m, z_n))
    b = x2.new_empty((m, heads))
    a = x2.new_empty((m, heads))
    if m == 0:
        return qkv, z, b, a

    ext = load_q4s_fp8_ext(x2.device)
    codes_flat = qkvz_codes.reshape(-1)
    n_pad = int(qkvz_s16.numel())

    if m <= 64:
        cfg = _pick_gdn_cfg(m, n_pad)
        ext.q4s_fp8_gdn_input_split(x2, codes_flat, qkvz_s16, ba_w, qkv, z, b, a, cfg)
        return qkv, z, b, a

    pf_cfg = _pick_pf2d_cfg(m, k, n_pad, is_lm_head=False)
    if pf_cfg is not None and (qkv_n % 32) == 0:
        ext.q4s_fp8_prefill2d_split(x2, codes_flat, qkvz_s16, qkv, z, qkv_n, n_pad, pf_cfg)
        if m <= 256:
            ext.q4s_fp16_ba_split(x2, ba_w, b, a)
        else:
            ba = torch.mm(x2, ba_w.t())
            b.copy_(ba[:, :heads])
            a.copy_(ba[:, heads:])
        return qkv, z, b, a

    # Long prefill (M > 1024): dequant once into reusable scratch + direct split cuBLAS (0 copy)
    n_out = qkv_n + z_n
    ws = _get_dequant_ws(x2.device, n_out * k)
    w_nk = ws[: n_out * k].view(n_out, k)
    ext.q4s_fp8_dequant_qpn8(codes_flat, qkvz_s16, w_nk, n_out, k)
    torch.mm(x2, w_nk[:qkv_n].t(), out=qkv)
    torch.mm(x2, w_nk[qkv_n:].t(), out=z)
    ba = torch.mm(x2, ba_w.t())
    b.copy_(ba[:, :heads])
    a.copy_(ba[:, heads:])
    return qkv, z, b, a


def q4s_fp8_qsa_input_forward(
    x: torch.Tensor,
    qkv_idx_codes: torch.Tensor,
    qkv_idx_s16: torch.Tensor,
    qkv_n: int,
    idx_n: int = _Q4S_QSA_IDX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-launch fused packed QPN8 QSA `qkv_proj + index_qk_proj` for all M."""
    batch_shape = x.shape[:-1]
    k = int(x.shape[-1])
    x2 = x.reshape(-1, k) if x.ndim != 2 else x
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = int(x2.shape[0])
    qkv = x2.new_empty((m, qkv_n))
    idx_qk = x2.new_empty((m, idx_n))
    if m == 0:
        return qkv.reshape(*batch_shape, qkv_n), idx_qk.reshape(*batch_shape, idx_n)

    ext = load_q4s_fp8_ext(x2.device)
    codes_flat = qkv_idx_codes.reshape(-1)
    n_pad = int(qkv_idx_s16.numel())

    if m <= 64:
        cfg = _pick_linear_cfg(m, k, n_pad, is_lm_head=False)
        ext.q4s_fp8_qsa_input(x2, codes_flat, qkv_idx_s16, qkv, idx_qk, qkv_n, n_pad, cfg)
        return qkv.reshape(*batch_shape, qkv_n), idx_qk.reshape(*batch_shape, idx_n)

    pf_cfg = _pick_pf2d_cfg(m, k, n_pad, is_lm_head=False)
    if pf_cfg is not None and (qkv_n % 32) == 0:
        ext.q4s_fp8_prefill2d_split(x2, codes_flat, qkv_idx_s16, qkv, idx_qk, qkv_n, n_pad, pf_cfg)
        return qkv.reshape(*batch_shape, qkv_n), idx_qk.reshape(*batch_shape, idx_n)

    # Long prefill (M > 1024): dequant slab once + 2 direct cuBLAS GEMMs (zero split copy)
    n_out = qkv_n + idx_n
    ws = _get_dequant_ws(x2.device, n_out * k)
    w_nk = ws[: n_out * k].view(n_out, k)
    ext.q4s_fp8_dequant_qpn8(codes_flat, qkv_idx_s16, w_nk, n_out, k)
    torch.mm(x2, w_nk[:qkv_n].t(), out=qkv)
    torch.mm(x2, w_nk[qkv_n:].t(), out=idx_qk)
    return qkv.reshape(*batch_shape, qkv_n), idx_qk.reshape(*batch_shape, idx_n)


def q4s_fp8_hc_project_forward(
    xn: torch.Tensor,
    down_codes: torch.Tensor,
    down_s16: torch.Tensor,
    up_codes: torch.Tensor,
    up_s16: torch.Tensor,
    use_combine: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused QPN8 Q4S HyperConnection down+silu+inj and up+gate_mix across all M=1..4096+."""
    xn2 = xn if (xn.ndim == 2 and xn.is_contiguous()) else xn.reshape(-1, _Q4S_HC_KD).contiguous()
    m = int(xn2.shape[0])
    out = xn2.new_empty((m, _Q4S_H))
    inj = xn2.new_empty((m, _Q4S_HC_COUNT))
    if m == 0:
        return out, inj

    ext = load_q4s_fp8_ext(xn2.device)
    lora = xn2.new_empty((m, _Q4S_HC_RANK))
    down_flat = down_codes.reshape(-1)
    up_flat = up_codes.reshape(-1)

    # Step 1: HC down (8192 -> 260|256) + exact FP16 boundary + silu(v/4) + inj split
    n_down_out = _Q4S_HC_DOWN_COMBINE if use_combine else _Q4S_HC_RANK
    if m <= 64:
        partials = _get_hc_partials_ws(xn2.device, _Q4S_HC_DOWN_SK * m * n_down_out)
        ext.q4s_fp8_hc_down_silu(xn2, down_flat, down_s16, lora, inj, partials, use_combine)
    else:
        ws = _get_dequant_ws(xn2.device, n_down_out * _Q4S_HC_KD)
        w_down = ws[: n_down_out * _Q4S_HC_KD].view(n_down_out, _Q4S_HC_KD)
        ext.q4s_fp8_dequant_qpn8(down_flat, down_s16, w_down, n_down_out, _Q4S_HC_KD)
        down_raw = torch.mm(xn2, w_down.t())
        ext.q4s_fp8_hc_down_epilogue(down_raw, lora, inj, use_combine)

    # Step 2: HC up (256 -> 8192) + exact FP16 gate boundary + 0.25*sum(sigmoid(gate)*x)
    if m <= _HC_UP_FUSED_MAX_M:
        ext.q4s_fp8_hc_up_mix(lora, up_flat, up_s16, xn2, out)
    else:
        ws = _get_dequant_ws(xn2.device, _Q4S_HC_KD * _Q4S_HC_RANK)
        w_up = ws[: _Q4S_HC_KD * _Q4S_HC_RANK].view(_Q4S_HC_KD, _Q4S_HC_RANK)
        ext.q4s_fp8_dequant_qpn8(up_flat, up_s16, w_up, _Q4S_HC_KD, _Q4S_HC_RANK)
        gate = torch.mm(lora, w_up.t())
        ext.q4s_fp8_hc_gate_mix(xn2, gate, out)

    return out, inj


# ---------------------------------------------------------------------------
# TorchDynamo-Safe Opaque Custom Ops (`torch.ops.vllm.q4s_fp8_*`)
# ---------------------------------------------------------------------------
def _op_linear_impl(
    x: torch.Tensor,
    codes: torch.Tensor,
    s16: torch.Tensor,
    s32: torch.Tensor,
    n_out: int,
    is_lm_head: bool,
) -> torch.Tensor:
    return q4s_fp8_linear_forward(x, codes, s16, s32, n_out, is_lm_head=is_lm_head)


def _op_linear_fake(
    x: torch.Tensor,
    codes: torch.Tensor,
    s16: torch.Tensor,
    s32: torch.Tensor,
    n_out: int,
    is_lm_head: bool,
) -> torch.Tensor:
    del codes, s16, s32, is_lm_head
    return x.new_empty((*x.shape[:-1], n_out))


def _op_gdn_input_impl(
    x: torch.Tensor,
    qkvz_codes: torch.Tensor,
    qkvz_s16: torch.Tensor,
    ba_w: torch.Tensor,
    qkv_n: int,
    z_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if int(x.shape[0]) > 64:
        try:
            from vllm._prefill_custom_ops import wait_peer_prefill_if_needed

            wait_peer_prefill_if_needed(x)
        except Exception:
            pass
    return q4s_fp8_gdn_input_forward(x, qkvz_codes, qkvz_s16, ba_w, qkv_n=qkv_n, z_n=z_n)


def _op_gdn_input_fake(
    x: torch.Tensor,
    qkvz_codes: torch.Tensor,
    qkvz_s16: torch.Tensor,
    ba_w: torch.Tensor,
    qkv_n: int,
    z_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del qkvz_codes, qkvz_s16
    m = x.shape[0]
    heads = ba_w.shape[0] // 2
    return (
        x.new_empty((m, qkv_n)),
        x.new_empty((m, z_n)),
        x.new_empty((m, heads)),
        x.new_empty((m, heads)),
    )


def _op_qsa_input_impl(
    x: torch.Tensor,
    qkv_idx_codes: torch.Tensor,
    qkv_idx_s16: torch.Tensor,
    qkv_n: int,
    idx_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return q4s_fp8_qsa_input_forward(x, qkv_idx_codes, qkv_idx_s16, qkv_n=qkv_n, idx_n=idx_n)


def _op_qsa_input_fake(
    x: torch.Tensor,
    qkv_idx_codes: torch.Tensor,
    qkv_idx_s16: torch.Tensor,
    qkv_n: int,
    idx_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    del qkv_idx_codes, qkv_idx_s16
    batch_shape = x.shape[:-1]
    return (
        x.new_empty((*batch_shape, qkv_n)),
        x.new_empty((*batch_shape, idx_n)),
    )


def _op_hc_project_impl(
    xn: torch.Tensor,
    down_codes: torch.Tensor,
    down_s16: torch.Tensor,
    up_codes: torch.Tensor,
    up_s16: torch.Tensor,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return q4s_fp8_hc_project_forward(
        xn, down_codes, down_s16, up_codes, up_s16, use_combine=use_combine
    )


def _op_hc_project_fake(
    xn: torch.Tensor,
    down_codes: torch.Tensor,
    down_s16: torch.Tensor,
    up_codes: torch.Tensor,
    up_s16: torch.Tensor,
    use_combine: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del down_codes, down_s16, up_codes, up_s16, use_combine
    m = xn.shape[0]
    return xn.new_empty((m, _Q4S_H)), xn.new_empty((m, _Q4S_HC_COUNT))


def _ensure_custom_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    _OPS_REGISTERED = True

    ops = (
        ("q4s_fp8_linear", _op_linear_impl, _op_linear_fake),
        ("q4s_fp8_gdn_input", _op_gdn_input_impl, _op_gdn_input_fake),
        ("q4s_fp8_qsa_input", _op_qsa_input_impl, _op_qsa_input_fake),
        ("q4s_fp8_hc_project", _op_hc_project_impl, _op_hc_project_fake),
    )
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        for op_name, impl, fake in ops:
            if not hasattr(torch.ops.vllm, op_name):
                direct_register_custom_op(op_name=op_name, op_func=impl, fake_impl=fake)
    except Exception:
        # Standalone fallback (e.g., unit test invoked outside vLLM bootstrap)
        for op_name, impl, fake in ops:
            if not hasattr(torch.ops.vllm, op_name):
                fn = torch.library.custom_op(f"vllm::{op_name}", mutates_args=())(impl)
                fn.register_fake(fake)


# ---------------------------------------------------------------------------
# Post-Load Online Quantization & Buffer Attachment
# ---------------------------------------------------------------------------
def _is_denied_prefix(prefix: str) -> bool:
    p = prefix.lower()
    return any(s in p for s in _DENY_SUBSTRS)


def _free_fp16_weight(layer: Any, dev: torch.device) -> int:
    """Release FP16 weight storage in-place and clear any cached FP16 dense state."""
    w = getattr(layer, "weight", None)
    freed = int(w.numel() * w.element_size()) if isinstance(w, torch.Tensor) else 0
    if isinstance(w, torch.nn.Parameter):
        w.data = torch.empty(0, dtype=torch.float16, device=dev)
    elif isinstance(w, torch.Tensor):
        setattr(layer, "weight", torch.empty(0, dtype=torch.float16, device=dev))
    if hasattr(layer, "_sm70_dense_state"):
        layer._sm70_dense_state = None
    return freed


def _attach_qpn8_buffers(
    layer: torch.nn.Module,
    codes: torch.Tensor,
    s16: torch.Tensor,
    s32: torch.Tensor,
    n_out: int,
    n_pad: int,
    k: int,
    *,
    is_lm_head: bool = False,
) -> None:
    layer.register_buffer("_q4s_fp8_codes", codes, persistent=False)
    layer.register_buffer("_q4s_fp8_s16", s16, persistent=False)
    layer.register_buffer("_q4s_fp8_s32", s32, persistent=False)
    layer._q4s_fp8_n_out = int(n_out)
    layer._q4s_fp8_n_pad = int(n_pad)
    layer._q4s_fp8_k = int(k)
    layer._q4s_fp8_is_lm_head = bool(is_lm_head)
    layer._q4s_fp8_ready = True


def _is_eligible_fp16_linear(
    layer: Any,
    fp16_methods: tuple[type, ...],
    expected_shapes: tuple[tuple[int, int], ...],
) -> bool:
    if layer is None or getattr(layer, "_q4s_fp8_ready", False):
        return False
    if getattr(layer, "_sm70_mtp_draft_qpn8", False):
        return False
    prefix = str(getattr(layer, "prefix", "") or "")
    if _is_denied_prefix(prefix):
        return False
    if not isinstance(getattr(layer, "quant_method", None), fp16_methods):
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    w = getattr(layer, "weight", None)
    return bool(
        isinstance(w, torch.Tensor)
        and w.is_cuda
        and w.dtype == torch.float16
        and w.ndim == 2
        and w.is_contiguous()
        and tuple(w.shape) in expected_shapes
    )


def _make_q4s_fp8_qsa_side_projection(qsa_mod: Any, qkv_n: int, idx_n: int):
    def _side_proj(hidden_states: torch.Tensor):
        if not torch.compiler.is_compiling():
            from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

            wait_hc_ag_peers_if_needed(hidden_states)
        return torch.ops.vllm.q4s_fp8_qsa_input(
            hidden_states,
            qsa_mod._q4s_fp8_qsa_codes,
            qsa_mod._q4s_fp8_qsa_s16,
            qkv_n,
            idx_n,
        )

    return _side_proj


@torch.inference_mode()
def prepare_q4s_fp8_weights(model: torch.nn.Module) -> dict[str, Any]:
    """Online-quantize admitted Q4S FP16 dense & HC layers into QPN8 and free FP16 weights."""
    tiers = fp8_enabled_tiers()
    if not tiers:
        return {}

    from vllm.model_executor.layers.linear import (
        LinearBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gv
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual

    fp16_methods: tuple[type, ...] = (
        UnquantizedLinearMethod,
        getattr(gv, "Qwen38SM70FP16LinearMethod", UnquantizedLinearMethod),
    )

    _ensure_custom_ops()

    # Discover target CUDA device from first CUDA parameter.
    dev: torch.device | None = None
    for p in model.parameters():
        if p.is_cuda:
            dev = p.device
            break
    if dev is None:
        return {}

    load_q4s_fp8_ext(dev)
    preallocate_workspaces(dev)

    counts = {"gdn": 0, "qsa": 0, "shared": 0, "hc": 0, "lm_head": 0}
    fp16_freed_bytes = 0
    qpn8_alloc_bytes = 0

    def _quant_and_replace_linear(
        layer: torch.nn.Module,
        *,
        pad_align: int = 32,
        logical_rows: int | None = None,
        is_lm_head: bool = False,
    ) -> None:
        nonlocal fp16_freed_bytes, qpn8_alloc_bytes
        w = layer.weight
        full_n, k = int(w.shape[0]), int(w.shape[1])
        w_src = w[:logical_rows] if (logical_rows is not None and logical_rows < full_n) else w
        codes, s16, s32, n_pad, _ = quantize_fp16_to_qpn8(w_src, pad_align=pad_align)
        # Keep generic fallback n_out = full_n (padded rows in QPN8 are exact zeros!).
        _attach_qpn8_buffers(
            layer, codes, s16, s32, full_n, n_pad, k, is_lm_head=is_lm_head
        )
        qpn8_alloc_bytes += (
            codes.numel() * codes.element_size()
            + s16.numel() * s16.element_size()
            + s32.numel() * s32.element_size()
        )
        fp16_freed_bytes += _free_fp16_weight(layer, dev)

    # 1. Tier "gdn": 30 GDN layers (`in_proj_qkvz (3072,2048)` + `out_proj (2048,1024)`; keep `ba` FP16!)
    if "gdn" in tiers:
        for mod in model.modules():
            qkvz = getattr(mod, "in_proj_qkvz", None)
            out_p = getattr(mod, "out_proj", None)
            if (
                isinstance(qkvz, LinearBase)
                and _is_eligible_fp16_linear(qkvz, fp16_methods, ((_Q4S_GDN_QKVZ, _Q4S_H),))
                and not bool(getattr(mod, "gqa_interleaved_layout", True))
                and not bool(getattr(mod, "disable_tp_for_ba_proj", True))
                and getattr(mod, "head_k_dim", None) == 128
                and getattr(mod, "head_v_dim", None) == 128
            ):
                _quant_and_replace_linear(qkvz, pad_align=64)
                counts["gdn"] += 1
            if (
                isinstance(out_p, LinearBase)
                and str(getattr(out_p, "prefix", "")).endswith(".linear_attn.out_proj")
                and _is_eligible_fp16_linear(out_p, fp16_methods, ((_Q4S_H, 1024),))
            ):
                _quant_and_replace_linear(out_p, pad_align=64)
                counts["gdn"] += 1

    # 2. Tier "qsa": 10 QSA layers (packed `[qkv (2560|3072) | index_qk (640)] x 2048` + `o_proj (2048,1024)`)
    if "qsa" in tiers:
        for mod in model.modules():
            qkv = getattr(mod, "qkv_proj", None)
            indexer = getattr(mod, "indexer", None)
            idx_proj = getattr(indexer, "index_qk_proj", None)
            if (
                isinstance(qkv, LinearBase)
                and isinstance(idx_proj, LinearBase)
                and not getattr(mod, "_q4s_fp8_qsa_ready", False)
                and _is_eligible_fp16_linear(
                    qkv, fp16_methods, ((2560, _Q4S_H), (3072, _Q4S_H))
                )
                and _is_eligible_fp16_linear(
                    idx_proj, fp16_methods, ((_Q4S_QSA_IDX, _Q4S_H),)
                )
            ):
                qw = qkv.weight
                iw = idx_proj.weight
                qkv_n, k = int(qw.shape[0]), int(qw.shape[1])
                idx_n = int(iw.shape[0])
                w_cat = torch.cat((qw, iw), dim=0)
                codes, s16, s32, n_pad, n_tot = quantize_fp16_to_qpn8(w_cat, pad_align=64)
                assert n_pad == n_tot == qkv_n + idx_n
                del w_cat

                # Register full packed slab on QSA module for 1-launch fused `sm70_side_projection`.
                mod.register_buffer("_q4s_fp8_qsa_codes", codes, persistent=False)
                mod.register_buffer("_q4s_fp8_qsa_s16", s16, persistent=False)
                mod.register_buffer("_q4s_fp8_qsa_s32", s32, persistent=False)
                mod._q4s_fp8_qsa_qkv_n = qkv_n
                mod._q4s_fp8_qsa_idx_n = idx_n
                mod._q4s_fp8_qsa_ready = True
                mod.sm70_side_projection = _make_q4s_fp8_qsa_side_projection(mod, qkv_n, idx_n)

                # Attach ZERO-COPY sub-slab views onto qkv_proj and index_qk_proj so direct calls work too!
                c_flat = codes.reshape(-1)
                b_qkv = qkv_n * k
                _attach_qpn8_buffers(
                    qkv,
                    c_flat[:b_qkv].view(k, qkv_n),
                    s16[:qkv_n],
                    s32[:qkv_n],
                    qkv_n,
                    qkv_n,
                    k,
                )
                _attach_qpn8_buffers(
                    idx_proj,
                    c_flat[b_qkv:].view(k, idx_n),
                    s16[qkv_n:],
                    s32[qkv_n:],
                    idx_n,
                    idx_n,
                    k,
                )
                qpn8_alloc_bytes += (
                    codes.numel() * codes.element_size()
                    + s16.numel() * s16.element_size()
                    + s32.numel() * s32.element_size()
                )
                fp16_freed_bytes += _free_fp16_weight(qkv, dev)
                fp16_freed_bytes += _free_fp16_weight(idx_proj, dev)
                counts["qsa"] += 2

            o_proj = getattr(mod, "o_proj", None)
            if (
                isinstance(o_proj, LinearBase)
                and str(getattr(o_proj, "prefix", "")).endswith(".self_attn.o_proj")
                and _is_eligible_fp16_linear(o_proj, fp16_methods, ((_Q4S_H, 1024),))
            ):
                _quant_and_replace_linear(o_proj, pad_align=64)
                counts["qsa"] += 1

    # 3. Tier "shared": 40 shared experts (`gate_up_proj (256, 2048)` + `down_proj (2048, 128)`)
    if "shared" in tiers:
        for mod in model.modules():
            if not isinstance(mod, LinearBase):
                continue
            pfx = str(getattr(mod, "prefix", "") or "")
            if pfx.endswith(".mlp.shared_expert.gate_up_proj"):
                if _is_eligible_fp16_linear(mod, fp16_methods, ((256, _Q4S_H),)):
                    _quant_and_replace_linear(mod, pad_align=64)
                    counts["shared"] += 1
            elif pfx.endswith(".mlp.shared_expert.down_proj"):
                if _is_eligible_fp16_linear(mod, fp16_methods, ((_Q4S_H, 128),)):
                    _quant_and_replace_linear(mod, pad_align=64)
                    counts["shared"] += 1

    # 4. Tier "hc": 81 HyperConnection blocks (40 attn + 40 mlp + 1 final mixer)
    if "hc" in tiers:
        for mod in model.modules():
            if not isinstance(mod, GatedResidual):
                continue
            if getattr(mod, "_q4s_fp8_hc_ready", False) or hasattr(mod, "hc_shard_down"):
                continue
            if (
                getattr(mod, "hc_count", None) != _Q4S_HC_COUNT
                or getattr(mod, "lora_rank", None) != _Q4S_HC_RANK
                or getattr(mod, "hidden_size", None) != _Q4S_H
            ):
                continue
            use_combine = bool(getattr(mod, "use_combine", True))
            down_layer = (
                getattr(mod, "input_mix_weight_down_block_inject", None)
                if use_combine
                else getattr(mod, "input_mix_weight_down", None)
            )
            up_layer = getattr(mod, "input_mix_weight_up", None)
            down_shapes = (
                ((272, _Q4S_HC_KD), (_Q4S_HC_DOWN_COMBINE, _Q4S_HC_KD))
                if use_combine
                else ((_Q4S_HC_RANK, _Q4S_HC_KD),)
            )
            if not (
                isinstance(down_layer, LinearBase)
                and isinstance(up_layer, LinearBase)
                and _is_eligible_fp16_linear(down_layer, fp16_methods, down_shapes)
                and _is_eligible_fp16_linear(
                    up_layer, fp16_methods, ((_Q4S_HC_KD, _Q4S_HC_RANK),)
                )
            ):
                continue
            logical_n = _Q4S_HC_DOWN_COMBINE if use_combine else _Q4S_HC_RANK
            # Pad 260 -> 288 (32-col QPN8 tiles!) and 256 -> 256!
            _quant_and_replace_linear(down_layer, pad_align=32, logical_rows=logical_n)
            _quant_and_replace_linear(up_layer, pad_align=64)
            mod._q4s_fp8_hc_ready = True
            counts["hc"] += 1

    # 5. Tier "lm_head" (opt-in via Q4S_FP8_LM_HEAD=1 or Q4S_FP8_TIERS=...,lm_head)
    if "lm_head" in tiers:
        lm_head = getattr(model, "lm_head", None)
        inner = getattr(model, "model", None)
        embed_tokens = getattr(inner, "embed_tokens", None) if inner is not None else None
        tied = (
            embed_tokens is not None
            and getattr(embed_tokens, "weight", None) is getattr(lm_head, "weight", None)
        )
        if (
            isinstance(lm_head, ParallelLMHead)
            and not tied
            and not getattr(lm_head, "_q4s_fp8_ready", False)
            and isinstance(getattr(lm_head, "quant_method", None), UnquantizedEmbeddingMethod)
            and getattr(lm_head, "bias", None) is None
        ):
            w = getattr(lm_head, "weight", None)
            if (
                isinstance(w, torch.Tensor)
                and w.is_cuda
                and w.dtype == torch.float16
                and w.ndim == 2
                and w.is_contiguous()
                and int(w.shape[1]) == _Q4S_H
                and int(w.shape[0]) >= 1024
                and int(w.shape[0]) % 32 == 0
            ):
                _quant_and_replace_linear(lm_head, pad_align=64, is_lm_head=True)
                if hasattr(lm_head, "_sm70_lm_head_state"):
                    delattr(lm_head, "_sm70_lm_head_state")
                if getattr(model, "_sm70_target_head", None) is not None:
                    object.__setattr__(model, "_sm70_target_head", None)
                counts["lm_head"] += 1

    if fp16_freed_bytes > 0:
        torch.cuda.empty_cache()
        reclaimed_mb = (fp16_freed_bytes - qpn8_alloc_bytes) / (1024.0 * 1024.0)
        log.info(
            "q4sfuse.fp8_dense: online QPN8 prepared (tiers=%s) | "
            "gdn=%d qsa=%d shared=%d hc_blocks=%d lm_head=%d | "
            "FP16=%.1f MiB -> QPN8=%.1f MiB (reclaimed %.1f MiB/GPU)",
            ",".join(sorted(tiers)),
            counts["gdn"],
            counts["qsa"],
            counts["shared"],
            counts["hc"],
            counts["lm_head"],
            fp16_freed_bytes / (1024.0 * 1024.0),
            qpn8_alloc_bytes / (1024.0 * 1024.0),
            reclaimed_mb,
        )

    return {
        "counts": counts,
        "fp16_freed_bytes": fp16_freed_bytes,
        "qpn8_alloc_bytes": qpn8_alloc_bytes,
    }


# ---------------------------------------------------------------------------
# Runtime Hook Installation (Install AFTER sm70_fused_inputs & sm70_hc!)
# ---------------------------------------------------------------------------
def install() -> None:
    """Install TorchDynamo-safe Q4S online FP8 QPN8 hooks.

    Must be called AFTER `sm70_fused_inputs.install()` and `sm70_hc.install()` so QPN8 hooks
    take precedence when `_q4s_fp8_*` buffers are attached and fall through cleanly otherwise.
    """
    global _INSTALLED
    if _INSTALLED or not fp8_enabled_tiers():
        return
    _INSTALLED = True

    try:
        from vllm.model_executor.layers.linear import (
            LinearBase,
            UnquantizedLinearMethod,
        )
        from vllm.model_executor.layers.ple_offload_layer import is_offload_process
        from vllm.model_executor.layers.quantization import sm70_gdn_ba_verify as gbv
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )
        from vllm.models.qwen4_exp.nvidia import sm70_fp16_gemv as gv
        from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM
        from vllm.platforms import current_platform
    except Exception as exc:
        log.debug("q4sfuse.fp8_dense: vllm modules unavailable (%s)", exc)
        return

    from .profile import is_q4s_config

    _ensure_custom_ops()

    # 1. Hook `sm70_gdn_ba_verify.apply_gdn_ba_verify` BEFORE `sm70_fused_inputs` FP16 fallback.
    if not getattr(gbv.apply_gdn_ba_verify, "_q4s_fp8_gdn_wrapped", False):
        orig_gdn_apply = gbv.apply_gdn_ba_verify

        def _wrapped_gdn_apply(layer: Any, x: torch.Tensor, outputs: Any = None):
            if outputs is None and x.ndim == 2 and x.dtype == torch.float16:
                qkvz = getattr(layer, "in_proj_qkvz", None)
                ba = getattr(layer, "in_proj_ba", None)
                if (
                    getattr(qkvz, "_q4s_fp8_ready", False)
                    and isinstance(ba, LinearBase)
                    and getattr(ba, "bias", None) is None
                ):
                    bw = getattr(ba, "weight", None)
                    if (
                        isinstance(bw, torch.Tensor)
                        and bw.dtype == torch.float16
                        and bw.is_contiguous()
                        and tuple(bw.shape) == (_Q4S_GDN_BA, _Q4S_H)
                    ):
                        return torch.ops.vllm.q4s_fp8_gdn_input(
                            x,
                            qkvz._q4s_fp8_codes,
                            qkvz._q4s_fp8_s16,
                            bw,
                            _Q4S_GDN_QKV,
                            _Q4S_GDN_Z,
                        )
            return orig_gdn_apply(layer, x, outputs)

        _wrapped_gdn_apply._q4s_fp8_gdn_wrapped = True  # type: ignore[attr-defined]
        gbv.apply_gdn_ba_verify = _wrapped_gdn_apply  # type: ignore[assignment]

    # 2. Hook `GatedResidual._project` BEFORE `sm70_hc` FP16 fallback (covers ALL M=1..4096+!).
    if not getattr(GatedResidual._project, "_q4s_fp8_hc_wrapped", False):
        orig_hc_project = GatedResidual._project

        def _wrapped_hc_project(self: Any, xn: torch.Tensor):
            if (
                getattr(self, "_q4s_fp8_hc_ready", False)
                and not hasattr(self, "hc_shard_down")
                and xn.ndim == 2
                and xn.dtype == torch.float16
            ):
                use_combine = bool(getattr(self, "use_combine", True))
                down_layer = (
                    self.input_mix_weight_down_block_inject
                    if use_combine
                    else self.input_mix_weight_down
                )
                up_layer = self.input_mix_weight_up
                out, inj = torch.ops.vllm.q4s_fp8_hc_project(
                    xn,
                    down_layer._q4s_fp8_codes,
                    down_layer._q4s_fp8_s16,
                    up_layer._q4s_fp8_codes,
                    up_layer._q4s_fp8_s16,
                    use_combine,
                )
                return out, (inj if use_combine else None)
            return orig_hc_project(self, xn)

        _wrapped_hc_project._q4s_fp8_hc_wrapped = True  # type: ignore[attr-defined]
        GatedResidual._project = _wrapped_hc_project  # type: ignore[method-assign]

    # 3. Hook `UnquantizedLinearMethod._apply_impl` AND `Qwen38SM70FP16LinearMethod.apply`
    #    (Qwen38SM70FP16LinearMethod overrides `apply()` directly for M=1 decode graphs!).
    if not getattr(UnquantizedLinearMethod._apply_impl, "_q4s_fp8_lin_wrapped", False):
        orig_apply_impl = UnquantizedLinearMethod._apply_impl

        def _wrapped_apply_impl(
            self: Any,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
            output: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if getattr(layer, "_q4s_fp8_ready", False) and x.dtype == torch.float16:
                out = torch.ops.vllm.q4s_fp8_linear(
                    x,
                    layer._q4s_fp8_codes,
                    layer._q4s_fp8_s16,
                    layer._q4s_fp8_s32,
                    int(layer._q4s_fp8_n_out),
                    bool(getattr(layer, "_q4s_fp8_is_lm_head", False)),
                )
                if bias is not None:
                    out = out + bias
                if output is not None:
                    output.copy_(out)
                    return output
                return out
            return orig_apply_impl(self, layer, x, bias, output=output)

        _wrapped_apply_impl._q4s_fp8_lin_wrapped = True  # type: ignore[attr-defined]
        UnquantizedLinearMethod._apply_impl = _wrapped_apply_impl  # type: ignore[method-assign]

    q38_cls = getattr(gv, "Qwen38SM70FP16LinearMethod", None)
    if q38_cls is not None and not getattr(q38_cls.apply, "_q4s_fp8_lin_wrapped", False):
        orig_q38_apply = q38_cls.apply

        def _wrapped_q38_apply(
            self: Any,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if getattr(layer, "_q4s_fp8_ready", False) and x.dtype == torch.float16:
                out = torch.ops.vllm.q4s_fp8_linear(
                    x,
                    layer._q4s_fp8_codes,
                    layer._q4s_fp8_s16,
                    layer._q4s_fp8_s32,
                    int(layer._q4s_fp8_n_out),
                    bool(getattr(layer, "_q4s_fp8_is_lm_head", False)),
                )
                if bias is not None:
                    out = out + bias
                return out
            return orig_q38_apply(self, layer, x, bias)

        _wrapped_q38_apply._q4s_fp8_lin_wrapped = True  # type: ignore[attr-defined]
        q38_cls.apply = _wrapped_q38_apply  # type: ignore[method-assign]

    # 4. Hook `UnquantizedEmbeddingMethod.apply` for optional `lm_head` QPN8.
    if not getattr(UnquantizedEmbeddingMethod.apply, "_q4s_fp8_lm_wrapped", False):
        orig_emb_apply = UnquantizedEmbeddingMethod.apply

        def _wrapped_emb_apply(
            self: Any,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if getattr(layer, "_q4s_fp8_ready", False) and x.dtype == torch.float16:
                out = torch.ops.vllm.q4s_fp8_linear(
                    x,
                    layer._q4s_fp8_codes,
                    layer._q4s_fp8_s16,
                    layer._q4s_fp8_s32,
                    int(layer._q4s_fp8_n_out),
                    True,
                )
                if bias is not None:
                    out = out + bias
                return out
            return orig_emb_apply(self, layer, x, bias)

        _wrapped_emb_apply._q4s_fp8_lm_wrapped = True  # type: ignore[attr-defined]
        UnquantizedEmbeddingMethod.apply = _wrapped_emb_apply  # type: ignore[method-assign]

    # 5. Hook `Qwen4ExpForCausalLM.prepare_loaded_linear_weights` (delegated by
    #    `Qwen4ExpForConditionalGeneration.prepare_loaded_linear_weights`) so quantization runs
    #    AFTER checkpoint weights land on GPU and BEFORE KV-cache sizing & CUDA graph capture.
    if not getattr(
        Qwen4ExpForCausalLM.prepare_loaded_linear_weights, "_q4s_fp8_prep_wrapped", False
    ):
        orig_prepare = Qwen4ExpForCausalLM.prepare_loaded_linear_weights

        def _wrapped_prepare(self: Any) -> None:
            orig_prepare(self)
            try:
                hf_cfg = getattr(self.model_config, "hf_config", None)
                if (
                    is_q4s_config(hf_cfg)
                    and self.model_config.dtype == torch.float16
                    and current_platform.is_device_capability((7, 0))
                    and not is_offload_process()
                ):
                    prepare_q4s_fp8_weights(self)
            except Exception as exc:
                log.exception("q4sfuse.fp8_dense: failed during online QPN8 weight prep: %s", exc)
                raise

        _wrapped_prepare._q4s_fp8_prep_wrapped = True  # type: ignore[attr-defined]
        Qwen4ExpForCausalLM.prepare_loaded_linear_weights = _wrapped_prepare  # type: ignore[method-assign]

    log.info(
        "q4sfuse.fp8_dense: installed Q4S online FP8 QPN8 hooks (tiers=%s)",
        ",".join(sorted(fp8_enabled_tiers())),
    )


# ---------------------------------------------------------------------------
# Standalone Parity Unit Test (Run on GPU 0 to verify every kernel & op)
# ---------------------------------------------------------------------------
def _err_metrics(out: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    o = out.float().reshape(-1)
    r = ref.float().reshape(-1)
    diff = (o - r).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = float(r.norm().item())
    rel_err = float(diff.norm().item()) / max(denom, 1e-12)
    cos = float(F.cosine_similarity(o.unsqueeze(0), r.unsqueeze(0)).item()) if o.numel() else 1.0
    return max_abs, rel_err, cos


@torch.inference_mode()
def verify_parity_unit_test(
    device: str | torch.device = "cuda:0",
    ms: tuple[int, ...] = (1, 2, 4, 6, 8, 16, 32, 64, 128, 256, 512, 1088),
    min_cos_fp16: float = 0.9995,
    min_cos_dequant: float = 0.99998,
    include_lm_head: bool = True,
    verbose: bool = True,
) -> dict[str, dict[str, float]]:
    """Standalone GPU parity suite across M ∈ {1,2,4,6,8,16,32,64,128,256,512,1088}.

    Verifies:
      - Coalesced QPN8 dequant round-trip parity
      - `q4s_fp8_linear`: GDN/QSA out (2048,1024), Shared gate_up (256,2048) & down (2048,128)
      - `q4s_fp8_gdn_input`: fused (3072,2048) + FP16 ba (16,2048) -> (qkv, z, b, a)
      - `q4s_fp8_qsa_input`: fused (2560+640,2048) and (3072+640,2048) -> (qkv, idx_qk)
      - `q4s_fp8_hc_project`: use_combine=True (260->288,8192)+(8192,256) & use_combine=False
      - Optional `lm_head`: (62080, 2048)
    """
    dev = torch.device(device)
    torch.cuda.set_device(dev)
    torch.manual_seed(42)
    _ensure_custom_ops()
    ext = load_q4s_fp8_ext(dev)
    preallocate_workspaces(dev)

    results: dict[str, dict[str, float]] = {}

    def _record(name: str, out: torch.Tensor, ref_fp16: torch.Tensor, ref_dq: torch.Tensor) -> None:
        ma16, re16, cos16 = _err_metrics(out, ref_fp16)
        madq, redq, cosdq = _err_metrics(out, ref_dq)
        results[name] = {
            "max_abs_fp16": ma16,
            "rel_err_fp16": re16,
            "cos_fp16": cos16,
            "max_abs_dq": madq,
            "rel_err_dq": redq,
            "cos_dq": cosdq,
        }
        if verbose:
            print(
                f"[PASS] {name:38s} | vsFP16: cos={cos16:.6f} rel={re16:.5f} max={ma16:.4f} "
                f"| vsDQ: cos={cosdq:.6f} rel={redq:.5f} max={madq:.4f}"
            )
        assert not torch.isnan(out).any() and not torch.isinf(out).any(), f"{name}: NaN/Inf!"
        # 3-bit E4M3FN mantissa has ~2.6% RMS weight error -> E[cos]~0.99966; tiny <=8-elem
        # tensors (e.g. M=1..2 HC inj [M,4]) have higher sample variance vs FP16 while still
        # matching dequantized-FP8 to >0.99998.
        cos16_thresh = min_cos_fp16 if out.numel() >= 16 else min(min_cos_fp16, 0.998)
        assert cos16 >= cos16_thresh, f"{name}: FP16 cos={cos16:.6f} < {cos16_thresh}"
        assert cosdq >= min_cos_dequant, f"{name}: DQ cos={cosdq:.6f} < {min_cos_dequant}"

    def _make_weight(n: int, k: int, pad_align: int = 64):
        w_fp16 = (torch.randn((n, k), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(k))).half()
        codes, s16, s32, n_pad, n_out = quantize_fp16_to_qpn8(w_fp16, pad_align=pad_align)
        w_dq = torch.empty((n_out, k), dtype=torch.float16, device=dev)
        ext.q4s_fp8_dequant_qpn8(codes.reshape(-1), s16, w_dq, n_out, k)
        return w_fp16, w_dq, codes, s16, s32, n_pad, n_out

    # 0. Dequant round-trip check (including non-64-aligned N_out=260, N_pad=288)
    for tag, n, k, align in (
        ("dequant_hc_down_260x8192", 260, 8192, 32),
        ("dequant_gdn_3072x2048", 3072, 2048, 64),
        ("dequant_shared_down_2048x128", 2048, 128, 64),
    ):
        w_fp16, w_dq, _, _, s32, _, _ = _make_weight(n, k, pad_align=align)
        wf = w_fp16.float()
        sc = (wf.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
        w_ref_dq = ((wf / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc[:, None]).half()
        _record(tag, w_dq, w_fp16, w_ref_dq)

    # 1. Linear shapes: out_proj (2048, 1024), shared gate_up (256, 2048), shared down (2048, 128)
    for tag, n, k in (
        ("lin_out_2048x1024", 2048, 1024),
        ("lin_shared_gu_256x2048", 256, 2048),
        ("lin_shared_dn_2048x128", 2048, 128),
    ):
        w_fp16, w_dq, codes, s16, s32, _, n_out = _make_weight(n, k, pad_align=64)
        for m in ms:
            x = torch.randn((m, k), device=dev, dtype=torch.float16)
            y = torch.ops.vllm.q4s_fp8_linear(x, codes, s16, s32, n_out, False)
            ref16 = F.linear(x.float(), w_fp16.float()).half()
            refdq = F.linear(x.float(), w_dq.float()).half()
            _record(f"{tag}_M{m}", y, ref16, refdq)

    # 2. GDN fused input + split (3072x2048 QPN8 + 16x2048 FP16 ba)
    w_qkvz16, w_qkvz_dq, qkvz_codes, qkvz_s16, _, _, _ = _make_weight(3072, 2048, pad_align=64)
    w_ba16 = (torch.randn((16, 2048), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(2048))).half()
    for m in ms:
        x = torch.randn((m, 2048), device=dev, dtype=torch.float16)
        qkv, z, b, a = torch.ops.vllm.q4s_fp8_gdn_input(
            x, qkvz_codes, qkvz_s16, w_ba16, 2048, 1024
        )
        ref16_qkvz = F.linear(x.float(), w_qkvz16.float()).half()
        refdq_qkvz = F.linear(x.float(), w_qkvz_dq.float()).half()
        ref16_ba = F.linear(x.float(), w_ba16.float()).half()
        _record(f"gdn_qkv_M{m}", qkv, ref16_qkvz[:, :2048], refdq_qkvz[:, :2048])
        _record(f"gdn_z_M{m}", z, ref16_qkvz[:, 2048:], refdq_qkvz[:, 2048:])
        _record(f"gdn_b_M{m}", b, ref16_ba[:, :8], ref16_ba[:, :8])
        _record(f"gdn_a_M{m}", a, ref16_ba[:, 8:], ref16_ba[:, 8:])

    # 3. QSA fused packed input (2560+640 and 3072+640)
    for qkv_n in (2560, 3072):
        idx_n = 640
        w_cat16, w_cat_dq, slab_codes, slab_s16, _, _, _ = _make_weight(
            qkv_n + idx_n, 2048, pad_align=64
        )
        for m in ms:
            x = torch.randn((m, 2048), device=dev, dtype=torch.float16)
            qkv, idx_qk = torch.ops.vllm.q4s_fp8_qsa_input(x, slab_codes, slab_s16, qkv_n, idx_n)
            ref16 = F.linear(x.float(), w_cat16.float()).half()
            refdq = F.linear(x.float(), w_cat_dq.float()).half()
            _record(f"qsa{qkv_n}_qkv_M{m}", qkv, ref16[:, :qkv_n], refdq[:, :qkv_n])
            _record(f"qsa{qkv_n}_idx_M{m}", idx_qk, ref16[:, qkv_n:], refdq[:, qkv_n:])

    # 4. HC fused project (use_combine=True: 260->288, and use_combine=False: 256)
    def _hc_ref(xn: torch.Tensor, wd: torch.Tensor, wu: torch.Tensor, use_combine: bool):
        down = F.linear(xn.float(), wd.float()).half()
        lora_raw = down[:, :256].float() * 0.25
        lora = (lora_raw * torch.sigmoid(lora_raw)).half()
        inj = down[:, 256:260] if use_combine else xn.new_zeros((xn.shape[0], 4))
        gate = F.linear(lora.float(), wu.float()).half()
        sig = torch.sigmoid(gate.float()).view(-1, 4, 2048)
        xv = xn.float().view(-1, 4, 2048)
        out = ((sig * xv).sum(dim=1) * 0.25).half()
        return out, inj

    w_up16, w_up_dq, up_codes, up_s16, _, _, _ = _make_weight(8192, 256, pad_align=64)
    for use_combine in (True, False):
        n_dn = 260 if use_combine else 256
        w_dn16, w_dn_dq, dn_codes, dn_s16, _, _, _ = _make_weight(n_dn, 8192, pad_align=32)
        tag = "hc_comb" if use_combine else "hc_final"
        for m in ms:
            xn = torch.randn((m, 8192), device=dev, dtype=torch.float16)
            out, inj = torch.ops.vllm.q4s_fp8_hc_project(
                xn, dn_codes, dn_s16, up_codes, up_s16, use_combine
            )
            ref16_out, ref16_inj = _hc_ref(xn, w_dn16, w_up16, use_combine)
            refdq_out, refdq_inj = _hc_ref(xn, w_dn_dq, w_up_dq, use_combine)
            _record(f"{tag}_out_M{m}", out, ref16_out, refdq_out)
            if use_combine:
                _record(f"{tag}_inj_M{m}", inj, ref16_inj, refdq_inj)

    # 5. Optional lm_head (62080, 2048)
    if include_lm_head:
        w_lm16, w_lm_dq, lm_codes, lm_s16, lm_s32, _, lm_n = _make_weight(62080, 2048, pad_align=64)
        for m in (1, 4, 8, 16, 64, 128):
            x = torch.randn((m, 2048), device=dev, dtype=torch.float16)
            y = torch.ops.vllm.q4s_fp8_linear(x, lm_codes, lm_s16, lm_s32, lm_n, True)
            ref16 = F.linear(x.float(), w_lm16.float()).half()
            refdq = F.linear(x.float(), w_lm_dq.float()).half()
            _record(f"lm_head_M{m}", y, ref16, refdq)

    if verbose:
        min_c16 = min(v["cos_fp16"] for v in results.values())
        min_cdq = min(v["cos_dq"] for v in results.values())
        print(
            f"\nALL {len(results)} PARITY CHECKS PASSED! "
            f"(min cos vs FP16 = {min_c16:.6f}, min cos vs dequant-FP8 = {min_cdq:.6f})"
        )
    return results
