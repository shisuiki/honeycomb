# SPDX-License-Identifier: Apache-2.0
"""Volta (sm_70) Hybrid TP4-Attention + EP4-MoE GGUF engine for Unsloth Qwen4-35B-A3B-GGUF (Q4S).

Replaces 1Cat-vLLM's default TP4 skinny (`I_local=128`, 256 replicated experts) GGUF MoE on
Q4S layers 0..39 (`UD-Q6_K_XL` = `Q6_K`, `UD-Q8_K_XL` & `Q8_0` = `Q8_0`) with exact native EP4
(`E_local=64` local experts per TP rank at FULL width `I=512`, `H=2048`, `top_k=8`, stacked
`[gate_0..511, up_0..511]`) and ZERO extra VRAM vs raw GGUF:

  - **M <= 8** (`csrc/q4s_ep4_gguf_fused.cu`): 1-launch persistent 80-CTA x 1024-thread kernel
    fusing router GEMV + exact FP32 softmax top-8 renormalize + EP4 local filter + stacked
    W13/SwiGLU + W2 + slot-order token sum + optional fused `shared_expert` (supporting BOTH
    FP16 `shared_expert` on `UD-Q8_K_XL` AND `Q8_0` `shared_expert` on `UD-Q6_K_XL` / `Q8_0`).
    Zero host sync, zero memset, zero register spills, 100% CUDA-graph safe.
  - **M = 9..4096** (`csrc/q4s_ep4_route.cu` + `csrc/q4s_ep4_gguf_prefill.cu`):
    cuBLAS FP32 router logits -> fused zero-sync softmax top-8 EP4 bucket sort -> native Volta
    `HMMA.884` GGUF (`Q8_0` & `Q6_K`) MoE (`BM=8/16/32/64`, stacked `[gate, up]` fused FP32
    SwiGLU, zero `y13` HBM buffer, zero register spills) + optional direct-to-RS-IPC fused
    combine epilogue (`+ shared_out [* sigmoid(gate)]`, `scale_0125`) + automatic large-M
    dequant+cuBLAS crossover when faster.
  - **Zero-copy streaming GPU repack**: `Q4SEp4GgufExperts.load_weights` skips non-local experts
    with zero disk page fault and repacks each local expert on GPU straight into 16-byte-aligned
    split-plane parameters using a transient `< 4 MiB` staging buffer.
  - **Clean chaining**: chains cleanly with `ep4_moe.install()` (never touches NVFP4 or MTP).

Opt out with `Q4S_EP4_GGUF=0` (default ON when `tp_size == 4` on SM70 with GGUF quantization).
"""

from __future__ import annotations

import fcntl
import importlib.util
import logging
import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.ep4_moe_gguf")
except Exception:
    log = logging.getLogger("q4sfuse.ep4_moe_gguf")

# ---------------------------------------------------------------------------
# Constants & global state
# ---------------------------------------------------------------------------

QTYPE_Q8_0 = 8
QTYPE_Q6_K = 14
_SUPPORTED_QTYPES = (QTYPE_Q8_0, QTYPE_Q6_K)

SH_MODE_NONE = 0
SH_MODE_FP16 = 1
SH_MODE_Q8_0 = 2

_Q4S_E = 256
_Q4S_E_LOCAL = 64
_Q4S_TOPK = 8
_Q4S_H = 2048
_Q4S_I = 512
_Q4S_N13 = 2 * _Q4S_I  # 1024
_Q4S_TP = 4
_Q4S_SH_I = 128        # TP4-sharded shared_expert intermediate width
MAX_FUSED_TOKENS = 8
_MIN_FUSED_SMS = 80

_EXT_FUSED_NAME = "q4s_ep4_gguf_fused"
_EXT_ROUTE_NAME = "q4s_ep4_route"
_EXT_PREFILL_NAME = "q4s_ep4_gguf_prefill"

_EXT_CACHE: dict[str, ModuleType] = {}
_DEVICE_SM70: dict[int, bool] = {}
_DEVICE_FUSED_OK: dict[int, bool] = {}

# Per-device persistent scratch buffers (zero allocs during CUDA graph capture):
_FUSED_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ROUTE_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_PREFILL_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_REPACK_STAGE: dict[int, torch.Tensor] = {}

_EP4_GGUF_EXPERTS: dict[str, Q4SEp4GgufExperts] = {}
_EP4_GGUF_BLOCKS: dict[str, Any] = {}

_INSTALLED = False
_CUSTOM_OP_REGISTERED = False


def is_ep4_gguf_enabled() -> bool:
    return (os.environ.get("Q4S_EP4_GGUF", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def is_ep4_gguf_fused_enabled() -> bool:
    return (os.environ.get("Q4S_EP4_GGUF_FUSED", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def is_ep4_gguf_fuse_shared_enabled() -> bool:
    return (os.environ.get("Q4S_EP4_GGUF_FUSE_SHARED", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _prealloc_tokens() -> int:
    return max(64, int(os.environ.get("Q4S_EP4_GGUF_PREALLOC_TOKENS", "512")))


def _chunk_cap() -> int:
    return max(256, int(os.environ.get("Q4S_EP4_GGUF_CHUNK_CAP", "2048")))


def _cublas_crossover_min_m(w13_type: int, w2_type: int) -> int:
    """Minimum M for automatic dequant+cuBLAS (mode=5) crossover outside CUDA graph capture.

    Returns 0 to keep pure HMMA.884 for all M, or a positive M threshold tuned on Tesla V100.
    Override with `Q4S_EP4_GGUF_CUBLAS_MIN_M` (0 disables mode-5 auto-crossover).
    """
    env = os.environ.get("Q4S_EP4_GGUF_CUBLAS_MIN_M")
    if env is not None:
        return int(env)
    # Default tuned on Tesla V100-SXM2 (1053 MHz): updated after microbenchmarking HMMA vs mode=5.
    del w13_type, w2_type
    return 0


# ---------------------------------------------------------------------------
# CUDA extension compilation & atomic multi-rank caching (sm_70, zero spill)
# ---------------------------------------------------------------------------


def _pkg_dir() -> Path:
    return Path(__file__).resolve().parent


def _default_ext_dir() -> Path:
    env = os.environ.get("Q4S_EXT_DIR")
    return Path(env) if env else (_pkg_dir() / "_ext")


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


def _load_so(ext_name: str, so_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_cuda_ext(
    ext_name: str,
    cu_filename: str,
    *,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> ModuleType:
    """Compile once (without --use_fast_math, exact sm_70 zero-spill launch bounds) and import."""
    cached = _EXT_CACHE.get(ext_name)
    if cached is not None and not force_rebuild:
        return cached

    csrc = _pkg_dir() / "csrc" / cu_filename
    if not csrc.exists():
        raise FileNotFoundError(f"q4sfuse.ep4_moe_gguf: CUDA source not found: {csrc}")

    ext_dir = _default_ext_dir()
    ext_dir.mkdir(parents=True, exist_ok=True)
    so_path = ext_dir / f"{ext_name}.so"

    rebuild = force_rebuild or os.environ.get("Q4S_REBUILD_EXT") == "1"
    if not rebuild and so_path.exists() and so_path.stat().st_mtime >= csrc.stat().st_mtime:
        mod = _load_so(ext_name, so_path)
        _EXT_CACHE[ext_name] = mod
        return mod

    lock_path = ext_dir / f".{ext_name}.lock"
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if (
                not rebuild
                and so_path.exists()
                and so_path.stat().st_mtime >= csrc.stat().st_mtime
            ):
                mod = _load_so(ext_name, so_path)
                _EXT_CACHE[ext_name] = mod
                return mod

            _ensure_cuda_in_path()
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
            from torch.utils.cpp_extension import load

            build_dir = ext_dir / f"_build_{ext_name}"
            build_dir.mkdir(parents=True, exist_ok=True)
            built_so = build_dir / f"{ext_name}.so"
            if rebuild:
                for p in (*build_dir.glob("*.o"), built_so, so_path):
                    if p.exists():
                        p.unlink()

            load(
                name=ext_name,
                sources=[str(csrc)],
                build_directory=str(build_dir),
                extra_cuda_cflags=[
                    "-O3",
                    "-gencode=arch=compute_70,code=sm_70",
                    "-std=c++17",
                    "--ptxas-options=-v",
                ],
                extra_cflags=["-O3", "-std=c++17"],
                verbose=verbose,
            )
            tmp_so = ext_dir / f".{ext_name}.{os.getpid()}.tmp.so"
            shutil.copy2(built_so, tmp_so)
            os.replace(tmp_so, so_path)
            mod = _load_so(ext_name, so_path)
            _EXT_CACHE[ext_name] = mod
            return mod
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


def load_ep4_gguf_fused_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return _load_cuda_ext(
        _EXT_FUSED_NAME, "q4s_ep4_gguf_fused.cu", verbose=verbose, force_rebuild=force_rebuild
    )


def load_ep4_route_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return _load_cuda_ext(
        _EXT_ROUTE_NAME, "q4s_ep4_route.cu", verbose=verbose, force_rebuild=force_rebuild
    )


def load_ep4_gguf_prefill_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return _load_cuda_ext(
        _EXT_PREFILL_NAME, "q4s_ep4_gguf_prefill.cu", verbose=verbose, force_rebuild=force_rebuild
    )


# ---------------------------------------------------------------------------
# Device helpers & scratch management (CUDA-graph safe after preallocation)
# ---------------------------------------------------------------------------


def _device_index(device: torch.device | str | int | None) -> tuple[torch.device, int]:
    dev = torch.device("cuda") if device is None else torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    assert dev.type == "cuda" and dev.index is not None, f"Expected CUDA device, got {dev}"
    return dev, int(dev.index)


def _is_sm70_device(device: torch.device | int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        idx = torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _DEVICE_SM70.get(idx)
    if ok is None:
        props = torch.cuda.get_device_properties(idx)
        ok = props.major == 7 and props.minor == 0
        _DEVICE_SM70[idx] = ok
    return ok


def _is_fused_device_supported(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ok = _DEVICE_FUSED_OK.get(idx)
    if ok is None:
        props = torch.cuda.get_device_properties(idx)
        ok = (
            props.major == 7
            and props.minor == 0
            and props.multi_processor_count >= _MIN_FUSED_SMS
        )
        _DEVICE_FUSED_OK[idx] = ok
    return ok


def _get_repack_stage(device: torch.device, nbytes: int) -> torch.Tensor:
    dev, idx = _device_index(device)
    buf = _REPACK_STAGE.get(idx)
    if buf is None or buf.numel() < nbytes:
        buf = torch.empty((max(nbytes, 2 * 1024 * 1024),), dtype=torch.uint8, device=dev)
        _REPACK_STAGE[idx] = buf
    return buf[:nbytes]


def _free_repack_stage(device: torch.device | None = None) -> None:
    if device is None:
        _REPACK_STAGE.clear()
        return
    _, idx = _device_index(device)
    _REPACK_STAGE.pop(idx, None)


def _get_fused_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, idx = _device_index(device)
    buf = _FUSED_SCRATCH.get(idx)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "q4s_ep4_gguf_fused scratch buffer was not pre-allocated before CUDA graph capture; "
                "call preallocate_ep4_gguf_fused_scratch(device) first."
            )
        logits = torch.empty((MAX_FUSED_TOKENS * (_Q4S_E + 1),), dtype=torch.float32, device=dev)
        act = torch.empty(
            (MAX_FUSED_TOKENS * _Q4S_TOPK * _Q4S_I + MAX_FUSED_TOKENS * _Q4S_SH_I,),
            dtype=torch.float16,
            device=dev,
        )
        counters = torch.zeros((2,), dtype=torch.int32, device=dev)
        buf = (logits, act, counters)
        _FUSED_SCRATCH[idx] = buf
    return buf


def preallocate_ep4_gguf_fused_scratch(device: torch.device | str | int | None = None) -> None:
    dev, idx = _device_index(device)
    _get_fused_scratch(dev)
    if _is_fused_device_supported(dev):
        ext = load_ep4_gguf_fused_ext()
        ext.init_q4s_ep4_gguf_fused(idx)


def _get_route_scratch(
    device: torch.device, min_slots: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, idx = _device_index(device)
    entry = _ROUTE_SCRATCH.get(idx)
    if entry is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "q4s_ep4_route scratch buffer was not pre-allocated before CUDA graph capture; "
                "call preallocate_ep4_route_scratch(device) first."
            )
        init_slots = max(min_slots, _prealloc_tokens() * _Q4S_TOPK)
        entry = {
            "counts": torch.zeros((_Q4S_E_LOCAL,), dtype=torch.int32, device=dev),
            "base": torch.empty((_Q4S_E_LOCAL,), dtype=torch.int32, device=dev),
            "meta": torch.empty((2,), dtype=torch.int32, device=dev),
            "rank": torch.empty((init_slots,), dtype=torch.int32, device=dev),
        }
        _ROUTE_SCRATCH[idx] = entry
    elif entry["rank"].numel() < min_slots:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"q4s_ep4_route rank scratch ({entry['rank'].numel()}) < {min_slots} during "
                "CUDA graph capture; increase Q4S_EP4_GGUF_PREALLOC_TOKENS."
            )
        # Never overwrite/free the persistent graph-captured buffer; return a transient eager buffer.
        rank = torch.empty((min_slots,), dtype=torch.int32, device=dev)
        return entry["counts"], entry["base"], entry["meta"], rank
    return entry["counts"], entry["base"], entry["meta"], entry["rank"]


def preallocate_ep4_route_scratch(
    device: torch.device | str | int | None = None,
    max_tokens: int | None = None,
) -> None:
    dev, _ = _device_index(device)
    toks = _prealloc_tokens() if max_tokens is None else max_tokens
    _get_route_scratch(dev, toks * _Q4S_TOPK)


def _get_prefill_scratch(
    device: torch.device,
    n13: int,
    h: int,
    inter: int,
    e_local: int,
    num_slots: int,
    mode: int,
    combine: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    dev, idx = _device_index(device)
    entry = _PREFILL_SCRATCH.get(idx)
    if entry is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "q4s_ep4_gguf_prefill scratch was not pre-allocated before CUDA graph capture; "
                "call preallocate_ep4_gguf_prefill_scratch(device) first."
            )
        entry = {}
        _PREFILL_SCRATCH[idx] = entry

    def _ensure(key: str, need: int, dtype: torch.dtype, zero: bool = False) -> torch.Tensor:
        buf = entry.get(key)
        if buf is None or buf.numel() < need:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"q4s_ep4_gguf_prefill scratch {key!r} too small "
                    f"({0 if buf is None else buf.numel()} < {need}) during CUDA graph capture; "
                    "increase Q4S_EP4_GGUF_PREALLOC_TOKENS."
                )
            new_buf = (
                torch.zeros((need,), dtype=dtype, device=dev)
                if zero
                else torch.empty((need,), dtype=dtype, device=dev)
            )
            # Only cache on first allocation; never overwrite/free a preallocated CUDA-graph buffer!
            if buf is None:
                entry[key] = new_buf
            return new_buf
        return buf

    need_wb = (n13 * h) if mode == 5 else 1
    wb0 = _ensure("w_buf0", need_wb, torch.float16)
    need_tiles = max((num_slots // 8 + 2 * e_local + 4) * 4, 2048)
    tile_desc = _ensure("tile_desc", need_tiles, torch.int32)
    tile_count = _ensure("tile_count", 4, torch.int32)
    need_inter = (num_slots * inter) if mode != 5 else 1
    inter_buf = _ensure("inter_buf", need_inter, torch.float16)
    need_y2 = (num_slots * h) if (mode != 5 and combine) else 1
    y2_buf = _ensure("y2_buf", need_y2, torch.float16)
    need_inv = num_slots if combine else 1
    inv_perm = _ensure("inv_perm", need_inv, torch.int32)
    need_e = max(e_local, _Q4S_E_LOCAL)
    counts = _ensure("counts", need_e, torch.int32, zero=True)
    base = _ensure("base", need_e, torch.int32)
    return wb0, tile_desc, tile_count, inter_buf, y2_buf, inv_perm, counts, base


def preallocate_ep4_gguf_prefill_scratch(
    device: torch.device | str | int | None = None,
    *,
    h: int = _Q4S_H,
    inter: int = _Q4S_I,
    e_local: int = _Q4S_E_LOCAL,
    max_tokens: int | None = None,
    topk: int = _Q4S_TOPK,
) -> None:
    dev, _ = _device_index(device)
    toks = _prealloc_tokens() if max_tokens is None else max_tokens
    _get_prefill_scratch(dev, 2 * inter, h, inter, e_local, toks * topk, 0, True)


# ---------------------------------------------------------------------------
# Low-level CUDA kernel Python wrappers
# ---------------------------------------------------------------------------


def repack_q8_0_raw_to_split(
    raw_u8: torch.Tensor,
    out_q: torch.Tensor | None = None,
    out_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack raw GGUF Q8_0 `[N, (K/32)*34]` uint8 -> linear split `(q [N,K] i8, d [N,K/32] f16)`."""
    raw_u8 = raw_u8.contiguous()
    assert raw_u8.is_cuda and raw_u8.dtype == torch.uint8 and raw_u8.ndim == 2
    n, row_bytes = int(raw_u8.shape[0]), int(raw_u8.shape[1])
    assert row_bytes % 34 == 0, f"Invalid Q8_0 row_bytes={row_bytes}"
    nblocks = row_bytes // 34
    k = nblocks * 32
    if out_q is None:
        out_q = torch.empty((n, k), dtype=torch.int8, device=raw_u8.device)
    if out_d is None:
        out_d = torch.empty((n, nblocks), dtype=torch.float16, device=raw_u8.device)
    ext = load_ep4_gguf_fused_ext()
    ext.repack_q8_0_raw_to_split(raw_u8, out_q, out_d)
    return out_q, out_d


def repack_q8_0_raw_to_tiled(
    raw_u8: torch.Tensor,
    out_q: torch.Tensor | None = None,
    out_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack raw GGUF Q8_0 `[N, (K/32)*34]` uint8 -> 32-col HMMA-tiled split `(q, d)` on GPU."""
    raw_u8 = raw_u8.contiguous()
    assert raw_u8.is_cuda and raw_u8.dtype == torch.uint8 and raw_u8.ndim == 2
    n, row_bytes = int(raw_u8.shape[0]), int(raw_u8.shape[1])
    assert n % 32 == 0 and row_bytes % 34 == 0, f"Invalid Q8_0 shape ({n}, {row_bytes})"
    nblocks = row_bytes // 34
    k = nblocks * 32
    if out_q is None:
        out_q = torch.empty((n, k), dtype=torch.int8, device=raw_u8.device)
    if out_d is None:
        out_d = torch.empty((n, nblocks), dtype=torch.float16, device=raw_u8.device)
    ext = load_ep4_gguf_fused_ext()
    ext.repack_q8_0_raw_to_tiled(raw_u8, out_q, out_d)
    return out_q, out_d


def repack_q6_k_raw_to_split(
    raw_u8: torch.Tensor,
    out_ql: torch.Tensor | None = None,
    out_qh: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    out_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack raw GGUF Q6_K `[N, (K/256)*210]` uint8 -> linear split `(ql, qh, sc, d)` on GPU."""
    raw_u8 = raw_u8.contiguous()
    assert raw_u8.is_cuda and raw_u8.dtype == torch.uint8 and raw_u8.ndim == 2
    n, row_bytes = int(raw_u8.shape[0]), int(raw_u8.shape[1])
    assert row_bytes % 210 == 0, f"Invalid Q6_K row_bytes={row_bytes}"
    nsb = row_bytes // 210
    k = nsb * 256
    if out_ql is None:
        out_ql = torch.empty((n, k // 2), dtype=torch.uint8, device=raw_u8.device)
    if out_qh is None:
        out_qh = torch.empty((n, k // 4), dtype=torch.uint8, device=raw_u8.device)
    if out_sc is None:
        out_sc = torch.empty((n, k // 16), dtype=torch.int8, device=raw_u8.device)
    if out_d is None:
        out_d = torch.empty((n, nsb), dtype=torch.float16, device=raw_u8.device)
    ext = load_ep4_gguf_fused_ext()
    ext.repack_q6_k_raw_to_split(raw_u8, out_ql, out_qh, out_sc, out_d)
    return out_ql, out_qh, out_sc, out_d


def repack_q6_k_raw_to_tiled(
    raw_u8: torch.Tensor,
    out_ql: torch.Tensor | None = None,
    out_qh: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    out_d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Repack raw GGUF Q6_K `[N, (K/256)*210]` uint8 -> 32-col HMMA-tiled split `(ql, qh, sc, d)`."""
    raw_u8 = raw_u8.contiguous()
    assert raw_u8.is_cuda and raw_u8.dtype == torch.uint8 and raw_u8.ndim == 2
    n, row_bytes = int(raw_u8.shape[0]), int(raw_u8.shape[1])
    assert n % 32 == 0 and row_bytes % 210 == 0, f"Invalid Q6_K shape ({n}, {row_bytes})"
    nsb = row_bytes // 210
    k = nsb * 256
    if out_ql is None:
        out_ql = torch.empty((n, k // 2), dtype=torch.uint8, device=raw_u8.device)
    if out_qh is None:
        out_qh = torch.empty((n, k // 4), dtype=torch.uint8, device=raw_u8.device)
    if out_sc is None:
        out_sc = torch.empty((n, k // 16), dtype=torch.int8, device=raw_u8.device)
    if out_d is None:
        out_d = torch.empty((n, nsb), dtype=torch.float16, device=raw_u8.device)
    ext = load_ep4_gguf_fused_ext()
    ext.repack_q6_k_raw_to_tiled(raw_u8, out_ql, out_qh, out_sc, out_d)
    return out_ql, out_qh, out_sc, out_d


def ep4_gguf_moe_fused_kernel_info(
    device: torch.device | str | int | None = None,
    w13_type: int = QTYPE_Q8_0,
    w2_type: int = QTYPE_Q8_0,
    sh_mode: int = SH_MODE_Q8_0,
) -> dict[str, int]:
    """Return kernel register count, static/dynamic SMEM bytes, local spill bytes, and occupancy."""
    _, idx = _device_index(device)
    ext = load_ep4_gguf_fused_ext()
    regs, static_smem, local_bytes, max_dyn, occ, req_dyn, max_routes = (
        ext.q4s_ep4_gguf_fused_kernel_info(idx, int(w13_type), int(w2_type), int(sh_mode))
    )
    return {
        "num_regs": int(regs),
        "static_smem_bytes": int(static_smem),
        "local_bytes": int(local_bytes),
        "max_dyn_smem_bytes": int(max_dyn),
        "occupancy": int(occ),
        "req_dyn_smem_bytes": int(req_dyn),
        "max_stage_routes": int(max_routes),
    }


def ep4_gguf_prefill_kernel_info(
    device: torch.device | str | int | None = None,
) -> dict[str, dict[str, int]]:
    """Return register count, static SMEM, and local spill bytes for every prefill kernel."""
    _, idx = _device_index(device)
    ext = load_ep4_gguf_prefill_ext()
    return {
        name: {
            "num_regs": int(regs),
            "static_smem_bytes": int(smem),
            "local_bytes": int(loc),
        }
        for name, regs, smem, loc in ext.q4s_ep4_gguf_prefill_kernel_info(idx)
    }


def gguf_dequant_expert(
    qtype: int,
    p0: torch.Tensor,
    p1: torch.Tensor | None,
    p2: torch.Tensor | None,
    d: torch.Tensor,
    expert_idx: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact GPU dequantization of one split-plane GGUF expert (`Q8_0` or `Q6_K`) -> FP16."""
    ext = load_ep4_gguf_prefill_ext()
    n = int(d.shape[1])
    k = int(d.shape[2]) * (32 if qtype == QTYPE_Q8_0 else 256)
    if out is None:
        out = torch.empty((n, k), dtype=torch.float16, device=d.device)
    ext.q4s_gguf_dequant_expert(
        int(qtype),
        p0.contiguous(),
        p1.contiguous() if p1 is not None else None,
        p2.contiguous() if p2 is not None else None,
        d.contiguous(),
        int(expert_idx),
        out,
    )
    return out


def select_and_route_ep4_cuda(
    logits: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    topk: int = _Q4S_TOPK,
    is_padding: torch.Tensor | None = None,
    *,
    return_local_counts: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Fused FP32 softmax + top-k + renormalize + zero-sync EP=4 bucket sort (`q4s_ep4_route.cu`)."""
    ext = load_ep4_route_ext()
    if logits.dtype != torch.float32:
        logits = logits.float()
    logits = logits.contiguous()

    tokens = int(logits.shape[0])
    e_local = int(expert_hi - expert_lo)
    s_total = tokens * int(topk)
    g_cap = min(s_total, e_local) if tokens > 0 else 0
    dev = logits.device

    ids = torch.empty((tokens, topk), dtype=torch.int32, device=dev)
    weights = torch.empty((s_total,), dtype=torch.float32, device=dev)
    src2dst = torch.empty((s_total,), dtype=torch.int32, device=dev)
    perm = torch.empty((s_total,), dtype=torch.int32, device=dev)
    gids = torch.empty((max(g_cap, 1),), dtype=torch.int32, device=dev)
    goff = torch.empty((max(g_cap, 1) + 1,), dtype=torch.int32, device=dev)
    local_counts = (
        torch.zeros((e_local,), dtype=torch.int32, device=dev) if return_local_counts else None
    )
    if tokens == 0:
        goff.zero_()
        return ids, weights, src2dst, perm, gids[:0], goff[:1], local_counts

    need_rank = not (tokens <= 32 and topk == 8)
    counts, base, meta, rank_buf = _get_route_scratch(dev, s_total if need_rank else 1)
    pad = is_padding.contiguous() if is_padding is not None else None

    ext.q4s_ep4_select_and_route(
        logits,
        pad,
        ids,
        weights,
        src2dst,
        perm,
        gids,
        goff,
        local_counts,
        counts,
        base,
        meta,
        rank_buf,
        int(topk),
        int(expert_lo),
        int(expert_hi),
    )
    return ids, weights, src2dst, perm, gids, goff, local_counts


def is_ep4_gguf_fused_eligible(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_type: int,
    w2_type: int,
    expert_lo: int,
    expert_hi: int,
) -> bool:
    if not is_ep4_gguf_fused_enabled():
        return False
    if not (
        x.is_cuda
        and x.dtype == torch.float16
        and x.ndim == 2
        and 1 <= x.shape[0] <= MAX_FUSED_TOKENS
        and x.shape[1] == _Q4S_H
    ):
        return False
    if not _is_fused_device_supported(x.device):
        return False
    return (
        gate_weight.dtype == torch.float16
        and tuple(gate_weight.shape) == (_Q4S_E, _Q4S_H)
        and w13_type in _SUPPORTED_QTYPES
        and w2_type in _SUPPORTED_QTYPES
        and expert_lo >= 0
        and expert_hi <= _Q4S_E
        and (expert_hi - expert_lo) == _Q4S_E_LOCAL
    )


def ep4_gguf_moe_fused_cuda(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_type: int,
    w13_p0: torch.Tensor,
    w13_p1: torch.Tensor | None,
    w13_p2: torch.Tensor | None,
    w13_d: torch.Tensor,
    w2_type: int,
    w2_p0: torch.Tensor,
    w2_p1: torch.Tensor | None,
    w2_p2: torch.Tensor | None,
    w2_d: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    is_padding: torch.Tensor | None = None,
    *,
    sh_mode: int = SH_MODE_NONE,
    sh_gu_w: torch.Tensor | None = None,
    sh_gu_d: torch.Tensor | None = None,
    sh_dn_w: torch.Tensor | None = None,
    sh_dn_d: torch.Tensor | None = None,
    sh_gt_w: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run 1-launch persistent Volta sm_70 Q4S EP=4 GGUF MoE (+ optional FP16/Q8_0 shared_expert) for `M <= 8`."""
    m = int(x.shape[0])
    if out is None:
        out = torch.empty((m, _Q4S_H), dtype=torch.float16, device=x.device)
    if m == 0:
        return out

    ext = load_ep4_gguf_fused_ext()
    logits, act, counters = _get_fused_scratch(x.device)
    pad = is_padding.contiguous() if is_padding is not None else None

    ext.ep4_gguf_moe_fused_sm70(
        x.contiguous(),
        gate_weight.contiguous(),
        pad,
        int(w13_type),
        w13_p0.contiguous(),
        w13_p1.contiguous() if w13_p1 is not None else None,
        w13_p2.contiguous() if w13_p2 is not None else None,
        w13_d.contiguous(),
        int(w2_type),
        w2_p0.contiguous(),
        w2_p1.contiguous() if w2_p1 is not None else None,
        w2_p2.contiguous() if w2_p2 is not None else None,
        w2_d.contiguous(),
        int(sh_mode),
        sh_gu_w.contiguous() if sh_gu_w is not None else None,
        sh_gu_d.contiguous() if sh_gu_d is not None else None,
        sh_dn_w.contiguous() if sh_dn_w is not None else None,
        sh_dn_d.contiguous() if sh_dn_d is not None else None,
        sh_gt_w.contiguous() if sh_gt_w is not None else None,
        logits,
        act,
        counters,
        out,
        int(expert_lo),
        int(expert_hi),
    )
    return out


def run_gguf_experts_prefill_cuda(
    x: torch.Tensor,
    w13_type: int,
    w13_p0: torch.Tensor,
    w13_p1: torch.Tensor | None,
    w13_p2: torch.Tensor | None,
    w13_d: torch.Tensor,
    w2_type: int,
    w2_p0: torch.Tensor,
    w2_p1: torch.Tensor | None,
    w2_p2: torch.Tensor | None,
    w2_d: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    precomputed_route: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    combine: bool = True,
    mode: int | None = None,
    shared_out: torch.Tensor | None = None,
    shared_gate_logits: torch.Tensor | None = None,
    scale_0125: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native Volta sm_70 HMMA.884 (or mode=5 cuBLAS) Q4S EP=4 GGUF MoE for `M = 1..4096`."""
    ext = load_ep4_gguf_prefill_ext()
    num_tokens, hidden = int(x.shape[0]), int(x.shape[1])
    topk = int(ids.shape[1])
    num_local = int(w2_d.shape[0])
    n13 = int(w13_d.shape[1])
    inter = n13 // 2

    if out is None:
        out_shape = (num_tokens, hidden) if combine else (num_tokens * topk, hidden)
        out = torch.empty(out_shape, dtype=torch.float16, device=x.device)
    if num_tokens == 0:
        return out

    if mode is None:
        cb_min = _cublas_crossover_min_m(w13_type, w2_type)
        if cb_min > 0 and num_tokens >= cb_min and not torch.cuda.is_current_stream_capturing():
            exec_mode = 5
        else:
            exec_mode = 0
    else:
        exec_mode = int(mode)

    s_total = num_tokens * topk
    wb0, tile_desc, tile_count, inter_buf, y2_buf, inv_perm, counts, base = _get_prefill_scratch(
        x.device, n13, hidden, inter, num_local, s_total, exec_mode, combine
    )

    if precomputed_route is not None:
        perm, gids, goff = precomputed_route
        perm = perm.contiguous()
        gids = gids.contiguous()
        goff = goff.contiguous()
    else:
        max_g = min(s_total, num_local)
        perm = torch.empty((s_total,), dtype=torch.int32, device=x.device)
        gids = torch.empty((max_g,), dtype=torch.int32, device=x.device)
        goff = torch.empty((max_g + 1,), dtype=torch.int32, device=x.device)
        rank_buf = torch.empty((s_total,), dtype=torch.int32, device=x.device)
        ext.q4s_gguf_route_from_ids(
            ids.contiguous(), perm, gids, goff, counts, base, rank_buf, num_local
        )

    ext.q4s_ep4_gguf_prefill_moe_forward(
        x.contiguous(),
        int(w13_type),
        w13_p0.contiguous(),
        w13_p1.contiguous() if w13_p1 is not None else None,
        w13_p2.contiguous() if w13_p2 is not None else None,
        w13_d.contiguous(),
        int(w2_type),
        w2_p0.contiguous(),
        w2_p1.contiguous() if w2_p1 is not None else None,
        w2_p2.contiguous() if w2_p2 is not None else None,
        w2_d.contiguous(),
        perm,
        gids,
        goff,
        weights.reshape(-1).contiguous(),
        wb0,
        tile_desc,
        tile_count,
        inter_buf,
        y2_buf,
        inv_perm,
        out,
        shared_out.contiguous() if shared_out is not None else None,
        shared_gate_logits.contiguous() if shared_gate_logits is not None else None,
        topk,
        bool(combine),
        bool(scale_0125),
        exec_mode,
    )
    return out


# ---------------------------------------------------------------------------
# Internal execution helpers & TorchDynamo-safe custom ops
# ---------------------------------------------------------------------------


def _current_is_padding() -> torch.Tensor | None:
    try:
        import vllm.envs as envs
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if getattr(envs, "VLLM_MOE_SKIP_PADDING", False) and is_forward_context_available():
            return getattr(get_forward_context(), "is_padding", None)
    except Exception:
        pass
    return None


def _run_q4s_ep4_gguf_chunk(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    experts: Q4SEp4GgufExperts,
    is_padding: torch.Tensor | None,
    *,
    shared_out: torch.Tensor | None = None,
    shared_gate_logits: torch.Tensor | None = None,
    scale_0125: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        shared_out is None
        and not scale_0125
        and out is None
        and is_ep4_gguf_fused_eligible(
            x,
            gate_weight,
            experts.w13_qtype,
            experts.w2_qtype,
            experts.expert_lo,
            experts.expert_hi,
        )
    ):
        return ep4_gguf_moe_fused_cuda(
            x,
            gate_weight,
            experts.w13_qtype,
            experts.w13_p0,
            experts.w13_p1,
            experts.w13_p2,
            experts.w13_d,
            experts.w2_qtype,
            experts.w2_p0,
            experts.w2_p1,
            experts.w2_p2,
            experts.w2_d,
            experts.expert_lo,
            experts.expert_hi,
            is_padding=is_padding,
        )

    if x.dtype == gate_weight.dtype == torch.float16:
        logits = torch.mm(x, gate_weight.t(), out_dtype=torch.float32)
    else:
        logits = torch.mm(x.float(), gate_weight.float().t())
    ids, route_weights, _s2d, perm, gids, goff, _lc = select_and_route_ep4_cuda(
        logits,
        experts.expert_lo,
        experts.expert_hi,
        topk=_Q4S_TOPK,
        is_padding=is_padding,
        return_local_counts=False,
    )
    return run_gguf_experts_prefill_cuda(
        x,
        experts.w13_qtype,
        experts.w13_p0,
        experts.w13_p1,
        experts.w13_p2,
        experts.w13_d,
        experts.w2_qtype,
        experts.w2_p0,
        experts.w2_p1,
        experts.w2_p2,
        experts.w2_d,
        ids,
        route_weights,
        precomputed_route=(perm, gids, goff),
        combine=True,
        shared_out=shared_out,
        shared_gate_logits=shared_gate_logits,
        scale_0125=scale_0125,
        out=out,
    )


def _extract_fused_shared_weights(
    block: Any,
) -> tuple[
    int,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
] | None:
    """Return `(sh_mode, sh_gu_w, sh_gu_d, sh_dn_w, sh_dn_d, sh_gt_w)` if FP16 or Q8_0 fusable."""
    if not is_ep4_gguf_fuse_shared_enabled():
        return None
    sh = getattr(block, "shared_expert", None)
    gt = getattr(block, "shared_expert_gate", None)
    if sh is None or gt is None:
        return None
    gu_proj = getattr(sh, "gate_up_proj", None)
    dn_proj = getattr(sh, "down_proj", None)
    if (
        gu_proj is None
        or dn_proj is None
        or getattr(gu_proj, "bias", None) is not None
        or getattr(dn_proj, "bias", None) is not None
        or getattr(gt, "bias", None) is not None
    ):
        return None
    gt_w = getattr(gt, "weight", None)
    if not (
        isinstance(gt_w, torch.Tensor)
        and gt_w.is_cuda
        and gt_w.dtype == torch.float16
        and tuple(gt_w.shape) == (1, _Q4S_H)
    ):
        return None

    # Case 1: FP16 shared_expert (UD-Q8_K_XL).
    gu_w = getattr(gu_proj, "weight", None)
    dn_w = getattr(dn_proj, "weight", None)
    if (
        isinstance(gu_w, torch.Tensor)
        and isinstance(dn_w, torch.Tensor)
        and gu_w.is_cuda
        and dn_w.is_cuda
        and gu_w.dtype == dn_w.dtype == torch.float16
        and tuple(gu_w.shape) == (2 * _Q4S_SH_I, _Q4S_H)
        and tuple(dn_w.shape) == (_Q4S_H, _Q4S_SH_I)
    ):
        return SH_MODE_FP16, gu_w, None, dn_w, None, gt_w

    # Case 2: Split-plane Q8_0 shared_expert (zero-copy from q4sfuse.gguf_dense when active,
    # or captured before GGUFLinearMethod postprocessing when Q4S_GGUF_DENSE=0).
    gu_q = getattr(gu_proj, "_q4s_q8_0_q", None)
    gu_d = getattr(gu_proj, "_q4s_q8_0_d", None)
    dn_q = getattr(dn_proj, "_q4s_q8_0_q", None)
    dn_d = getattr(dn_proj, "_q4s_q8_0_d", None)
    if gu_q is None:
        gu_q = getattr(block, "_q4s_sh_gu_q", None)
        gu_d = getattr(block, "_q4s_sh_gu_d", None)
    if dn_q is None:
        dn_q = getattr(block, "_q4s_sh_dn_q", None)
        dn_d = getattr(block, "_q4s_sh_dn_d", None)
    if (
        isinstance(gu_q, torch.Tensor)
        and isinstance(gu_d, torch.Tensor)
        and isinstance(dn_q, torch.Tensor)
        and isinstance(dn_d, torch.Tensor)
        and gu_q.is_cuda
        and gu_q.dtype == dn_q.dtype == torch.int8
        and gu_d.dtype == dn_d.dtype == torch.float16
        and tuple(gu_q.shape) == (2 * _Q4S_SH_I, _Q4S_H)
        and tuple(gu_d.shape) == (2 * _Q4S_SH_I, _Q4S_H // 32)
        and tuple(dn_q.shape) == (_Q4S_H, _Q4S_SH_I)
        and tuple(dn_d.shape) == (_Q4S_H, _Q4S_SH_I // 32)
    ):
        return SH_MODE_Q8_0, gu_q, gu_d, dn_q, dn_d, gt_w

    return None


def _q4s_ep4_gguf_moe_impl(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    experts_key: str,
) -> torch.Tensor:
    experts = _EP4_GGUF_EXPERTS[experts_key]
    x_c = x if x.is_contiguous() else x.contiguous()
    num_tokens = int(x_c.shape[0])
    if num_tokens == 0:
        return x_c.new_empty(x_c.shape)

    is_padding = _current_is_padding()
    cap = _chunk_cap()
    if num_tokens <= cap:
        return _run_q4s_ep4_gguf_chunk(x_c, gate_weight, experts, is_padding)

    out = torch.empty_like(x_c)
    for t0 in range(0, num_tokens, cap):
        t1 = min(t0 + cap, num_tokens)
        pad_c = None if is_padding is None else is_padding[t0:t1]
        out[t0:t1] = _run_q4s_ep4_gguf_chunk(
            x_c[t0:t1].contiguous(), gate_weight, experts, pad_c
        )
    return out


def _q4s_ep4_gguf_moe_fake(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    experts_key: str,
) -> torch.Tensor:
    del gate_weight, experts_key
    return x.new_empty(x.shape)


def _q4s_ep4_gguf_moe_block_fused_impl(
    x: torch.Tensor,
    block_key: str,
) -> torch.Tensor:
    """Dynamo-opaque decode EP4 GGUF MoE + fused FP16/Q8_0 shared_expert partial for LL HCX.

    Contract with 1Cat-vLLM `hyperconnection.py` (matching `sm70_hcx._fused_moe_decode`):
      - `0 < m <= HCX_BATCH_M` (8), `can_defer_ll_allreduce(m)` (`9..64` with `hc_ll_comm`),
        or `hc_prefill_sequence_parallel_active()`: return unreduced local partial so HCX /
        LL `allreduce_combine_norm` fuses the TP4 AllReduce.
      - Otherwise (notably FULL decode CUDA graphs with `m > 64`, e.g. `m = 96, 128, 256`
        when `B = 9..16` with `K=7` DFly2-KV): `hyperconnection.py` assumes single-tensor
        MoE outputs are already reduced, so we MUST run `tensor_model_parallel_all_reduce` here.
    """
    block = _EP4_GGUF_BLOCKS[block_key]
    x_c = x if x.is_contiguous() else x.contiguous()
    m = int(x_c.shape[0])
    if m == 0:
        return x_c.new_empty(x_c.shape)

    experts: Q4SEp4GgufExperts = block.experts
    sh_info = _extract_fused_shared_weights(block)
    if sh_info is not None and is_ep4_gguf_fused_eligible(
        x_c,
        block.gate.weight,
        experts.w13_qtype,
        experts.w2_qtype,
        experts.expert_lo,
        experts.expert_hi,
    ):
        sh_mode, sh_gu_w, sh_gu_d, sh_dn_w, sh_dn_d, sh_gt_w = sh_info
        return ep4_gguf_moe_fused_cuda(
            x_c,
            block.gate.weight,
            experts.w13_qtype,
            experts.w13_p0,
            experts.w13_p1,
            experts.w13_p2,
            experts.w13_d,
            experts.w2_qtype,
            experts.w2_p0,
            experts.w2_p1,
            experts.w2_p2,
            experts.w2_d,
            experts.expert_lo,
            experts.expert_hi,
            is_padding=_current_is_padding(),
            sh_mode=sh_mode,
            sh_gu_w=sh_gu_w,
            sh_gu_d=sh_gu_d,
            sh_dn_w=sh_dn_w,
            sh_dn_d=sh_dn_d,
            sh_gt_w=sh_gt_w,
        )

    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.models.qwen4_exp.nvidia.sm70_hcx import (
        HCX_BATCH_M,
        can_defer_ll_allreduce,
        hc_prefill_sequence_parallel_active,
    )

    if block.shared_expert is not None and MAX_FUSED_TOKENS < m <= _chunk_cap():
        sh = block.shared_expert(x_c)
        if not sh.is_contiguous():
            sh = sh.contiguous()
        combined = _run_q4s_ep4_gguf_chunk(
            x_c,
            block.gate.weight,
            experts,
            _current_is_padding(),
            shared_out=sh,
        )
    else:
        routed_partial = experts(x_c, block.gate.weight)
        combined = (
            routed_partial + block.shared_expert(x_c)
            if block.shared_expert is not None
            else routed_partial
        )

    if (
        0 < m <= HCX_BATCH_M
        or hc_prefill_sequence_parallel_active()
        or can_defer_ll_allreduce(m)
    ):
        return combined
    return tensor_model_parallel_all_reduce(combined)


def _q4s_ep4_gguf_moe_block_fused_fake(x: torch.Tensor, block_key: str) -> torch.Tensor:
    del block_key
    return torch.empty_like(x)


def _q4s_ep4_gguf_moe_block_pair_impl(
    x: torch.Tensor,
    block_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    block = _EP4_GGUF_BLOCKS[block_key]
    routed_partial = block.experts(x, block.gate.weight)
    shared_partial = block.shared_expert(x)
    return routed_partial, shared_partial


def _q4s_ep4_gguf_moe_block_pair_fake(
    x: torch.Tensor,
    block_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_key
    return torch.empty_like(x), torch.empty_like(x)


def _q4s_ep4_gguf_moe_block_prefill_impl(
    x: torch.Tensor,
    block_key: str,
) -> torch.Tensor:
    """Dynamo-opaque prefill/general EP4 GGUF MoE + shared_expert partial (with HC RS-IPC)."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.models.qwen4_exp.nvidia.sm70_hcx import (
        HCX_BATCH_M,
        can_defer_ll_allreduce,
        hc_prefill_sequence_parallel_active,
    )

    block = _EP4_GGUF_BLOCKS[block_key]
    experts: Q4SEp4GgufExperts = block.experts
    x_c = x if x.is_contiguous() else x.contiguous()
    rows = int(x_c.shape[0])
    if rows == 0:
        return x_c.new_empty(x_c.shape)

    # 1. Synchronize async HC AllGather peers BEFORE running shared_expert unless shared_expert
    #    takes an AG-overlap-aware path (FP16 `qwen38_fn_shared_expert_prefill` or our `q4s_q8_0`
    #    dense engine which overlaps weight dequant and syncs right before reading `x_c`).
    sh: torch.Tensor | None = None
    pending_gl: torch.Tensor | None = None
    shared_mlp = block.shared_expert
    shared_handles_ag = False
    if shared_mlp is not None and rows > 64:
        gu_proj = getattr(shared_mlp, "gate_up_proj", None)
        dn_proj = getattr(shared_mlp, "down_proj", None)
        if getattr(gu_proj, "_q4s_q8_0_ready", False):
            shared_handles_ag = True
        else:
            try:
                from vllm.model_executor.layers.linear import UnquantizedLinearMethod

                shared_handles_ag = (
                    type(getattr(dn_proj, "quant_method", None)) is UnquantizedLinearMethod
                    and type(getattr(gu_proj, "quant_method", None)) is UnquantizedLinearMethod
                )
            except Exception:
                shared_handles_ag = False
    if not shared_handles_ag:
        try:
            from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

            wait_hc_ag_peers_if_needed(x_c)
        except Exception:
            pass

    if shared_mlp is not None:
        prev_defer = bool(getattr(shared_mlp, "_fn_defer_gate_to_moe", False))
        shared_mlp._fn_defer_gate_to_moe = True
        try:
            sh = shared_mlp(x_c)
        finally:
            shared_mlp._fn_defer_gate_to_moe = prev_defer
        if isinstance(sh, torch.Tensor):
            if not sh.is_contiguous():
                sh = sh.contiguous()
            down_w = getattr(getattr(shared_mlp, "down_proj", None), "weight", None)
            if isinstance(down_w, torch.Tensor):
                try:
                    from vllm._sm70_flashnext_prefill_ops import (
                        pop_pending_shared_gate_logits,
                    )

                    pending_gl = pop_pending_shared_gate_logits(
                        x_c.device.index or 0, int(down_w.data_ptr())
                    )
                    if pending_gl is not None and not pending_gl.is_contiguous():
                        pending_gl = pending_gl.contiguous()
                except Exception:
                    pending_gl = None

    try:
        from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

        wait_hc_ag_peers_if_needed(x_c)
    except Exception:
        pass

    is_padding = _current_is_padding()
    cap = _chunk_cap()

    def _run_prefill_chunks(dst: torch.Tensor, padded_end: int, scale_0125: bool) -> None:
        for t0 in range(0, rows, cap):
            t1 = min(t0 + cap, rows)
            out_end = padded_end if t1 == rows else t1
            pad_c = None if is_padding is None else is_padding[t0:t1]
            _run_q4s_ep4_gguf_chunk(
                x_c[t0:t1].contiguous(),
                block.gate.weight,
                experts,
                pad_c,
                shared_out=sh[t0:t1] if sh is not None else None,
                shared_gate_logits=pending_gl[t0:t1] if pending_gl is not None else None,
                scale_0125=scale_0125,
                out=dst[t0:out_end],
            )

    # 2. Zero-copy direct-to-RS-IPC prestaging when HC sequence-parallel prefill is active!
    if (
        rows >= 320
        and not torch.cuda.is_current_stream_capturing()
        and getattr(experts, "_hc_prefill_peer_consumer", False)
    ):
        try:
            from vllm.runtime_resources import current_runtime_resources

            if hc_prefill_sequence_parallel_active():
                resources = current_runtime_resources()
                owner = resources.get("hc_prefill_peer") if resources is not None else None
                if owner is not None and getattr(owner, "p2p_enabled", False):
                    padded_rows = ((rows + 3) // 4) * 4
                    ipc_view = owner.get_next_rs_view(padded_rows)
                    if ipc_view is not None:
                        _run_prefill_chunks(ipc_view, padded_rows, scale_0125=True)
                        out = ipc_view[:rows]
                        owner.mark_rs_prestaged(
                            int(out.data_ptr()),
                            0,
                            True,
                            int(ipc_view.data_ptr()),
                            False,
                        )
                        log.info_once(
                            "q4sfuse.ep4_moe_gguf: SM70 EP4 GGUF prefill MoE direct-to-RS-IPC "
                            "(E_local=64, I=512, fused shared+routed*0.125f) enabled."
                        )
                        return out
        except Exception as exc:
            log.debug("q4sfuse.ep4_moe_gguf: RS-IPC prefill path skipped (%s)", exc)

    # 3. Standard prefill path with fused combine (+ shared_out).
    if rows <= MAX_FUSED_TOKENS and sh is None:
        combined = _run_q4s_ep4_gguf_chunk(x_c, block.gate.weight, experts, is_padding)
    else:
        combined = torch.empty((rows, _Q4S_H), dtype=torch.float16, device=x_c.device)
        _run_prefill_chunks(combined, rows, scale_0125=False)

    if (
        0 < rows <= HCX_BATCH_M
        or hc_prefill_sequence_parallel_active()
        or can_defer_ll_allreduce(rows)
    ):
        return combined
    return tensor_model_parallel_all_reduce(combined)


def _q4s_ep4_gguf_moe_block_prefill_fake(x: torch.Tensor, block_key: str) -> torch.Tensor:
    del block_key
    return torch.empty_like(x)


def _ensure_custom_op() -> None:
    global _CUSTOM_OP_REGISTERED
    if _CUSTOM_OP_REGISTERED:
        return
    _CUSTOM_OP_REGISTERED = True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_gguf_moe")):
            direct_register_custom_op(
                op_name="q4s_ep4_gguf_moe",
                op_func=_q4s_ep4_gguf_moe_impl,
                fake_impl=_q4s_ep4_gguf_moe_fake,
            )
        if not (
            hasattr(torch.ops, "vllm")
            and hasattr(torch.ops.vllm, "q4s_ep4_gguf_moe_block_fused")
        ):
            direct_register_custom_op(
                op_name="q4s_ep4_gguf_moe_block_fused",
                op_func=_q4s_ep4_gguf_moe_block_fused_impl,
                fake_impl=_q4s_ep4_gguf_moe_block_fused_fake,
            )
        if not (
            hasattr(torch.ops, "vllm")
            and hasattr(torch.ops.vllm, "q4s_ep4_gguf_moe_block_pair")
        ):
            direct_register_custom_op(
                op_name="q4s_ep4_gguf_moe_block_pair",
                op_func=_q4s_ep4_gguf_moe_block_pair_impl,
                fake_impl=_q4s_ep4_gguf_moe_block_pair_fake,
            )
        if not (
            hasattr(torch.ops, "vllm")
            and hasattr(torch.ops.vllm, "q4s_ep4_gguf_moe_block_prefill")
        ):
            direct_register_custom_op(
                op_name="q4s_ep4_gguf_moe_block_prefill",
                op_func=_q4s_ep4_gguf_moe_block_prefill_impl,
                fake_impl=_q4s_ep4_gguf_moe_block_prefill_fake,
            )
    except Exception:
        lib = torch.library.Library("vllm", "FRAGMENT")
        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_gguf_moe")):
            lib.define("q4s_ep4_gguf_moe(Tensor x, Tensor gate_weight, str experts_key) -> Tensor")
            lib.impl("q4s_ep4_gguf_moe", _q4s_ep4_gguf_moe_impl, "CUDA")
            lib.impl("q4s_ep4_gguf_moe", _q4s_ep4_gguf_moe_fake, "Meta")
        if not (
            hasattr(torch.ops, "vllm")
            and hasattr(torch.ops.vllm, "q4s_ep4_gguf_moe_block_fused")
        ):
            lib.define("q4s_ep4_gguf_moe_block_fused(Tensor x, str block_key) -> Tensor")
            lib.impl("q4s_ep4_gguf_moe_block_fused", _q4s_ep4_gguf_moe_block_fused_impl, "CUDA")
            lib.impl("q4s_ep4_gguf_moe_block_fused", _q4s_ep4_gguf_moe_block_fused_fake, "Meta")
        if not (
            hasattr(torch.ops, "vllm")
            and hasattr(torch.ops.vllm, "q4s_ep4_gguf_moe_block_pair")
        ):
            lib.define("q4s_ep4_gguf_moe_block_pair(Tensor x, str block_key) -> (Tensor, Tensor)")
            lib.impl("q4s_ep4_gguf_moe_block_pair", _q4s_ep4_gguf_moe_block_pair_impl, "CUDA")
            lib.impl("q4s_ep4_gguf_moe_block_pair", _q4s_ep4_gguf_moe_block_pair_fake, "Meta")
        if not (
            hasattr(torch.ops, "vllm")
            and hasattr(torch.ops.vllm, "q4s_ep4_gguf_moe_block_prefill")
        ):
            lib.define("q4s_ep4_gguf_moe_block_prefill(Tensor x, str block_key) -> Tensor")
            lib.impl(
                "q4s_ep4_gguf_moe_block_prefill", _q4s_ep4_gguf_moe_block_prefill_impl, "CUDA"
            )
            lib.impl(
                "q4s_ep4_gguf_moe_block_prefill", _q4s_ep4_gguf_moe_block_prefill_fake, "Meta"
            )


class _Ep4RunnerStub:
    """Minimal runner shim so 1Cat-vLLM v1.6.0 `enable_sm70_ll_partial_hc` wires all HC4 modules."""

    def __init__(self) -> None:
        self.output_transform: Any = None
        self._fused_output_is_reduced: bool = False


try:
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizeMethodBase as _QuantizeMethodBase,
    )
except Exception:

    class _QuantizeMethodBase:  # type: ignore[no-redef]
        uses_meta_device: bool = False


class _Q4SEp4GgufQuantMethod(_QuantizeMethodBase):
    """Bridges Q4SEp4GgufExperts into vLLM's `process_weights_after_loading` lifecycle."""

    uses_meta_device: bool = False

    def create_weights(self, layer: nn.Module, *weight_args: Any, **extra_weight_attrs: Any) -> None:
        return

    def apply(self, layer: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
        return layer(*args, **kwargs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if isinstance(layer, Q4SEp4GgufExperts):
            layer.process_weights_after_loading()


# ---------------------------------------------------------------------------
# Q4SEp4GgufExperts module
# ---------------------------------------------------------------------------


class Q4SEp4GgufExperts(nn.Module):
    """EP=4 GGUF (`Q8_0` type=8 & `Q6_K` type=14) routed experts on Volta sm_70.

    Holds `E_local = 64` full-width (`I = 512`) experts per TP rank (`[ep_rank*64 .. +64)`) in
    16-byte-aligned split-plane GPU storage (0 extra bytes vs raw GGUF):
      - Q8_0: `p0 = q [64, N, K] i8`, `d [64, N, K/32] f16`
      - Q6_K: `p0 = ql [64, N, K/2] u8`, `p1 = qh [64, N, K/4] u8`,
              `p2 = sc [64, N, K/16] i8`, `d [64, N, K/256] f16`

    Dynamically detects `w13_qtype` and `w2_qtype` during `load_weights`, skips non-local experts
    with zero disk page fault, and repacks each local expert directly on GPU via a transient
    `< 4 MiB` staging buffer.
    """

    def __init__(
        self,
        num_experts: int = _Q4S_E,
        top_k: int = _Q4S_TOPK,
        hidden_size: int = _Q4S_H,
        intermediate_size: int = _Q4S_I,
        *,
        ep_rank: int | None = None,
        ep_size: int | None = None,
        prefix: str = "",
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if ep_rank is None or ep_size is None:
            from vllm.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            ep_rank = get_tensor_model_parallel_rank() if ep_rank is None else ep_rank
            ep_size = get_tensor_model_parallel_world_size() if ep_size is None else ep_size

        assert num_experts % ep_size == 0, f"num_experts={num_experts} % ep_size={ep_size} != 0"
        self.ep_rank = int(ep_rank)
        self.ep_size = int(ep_size)
        self.global_num_experts = int(num_experts)
        self.num_experts = int(num_experts // ep_size)
        self.local_num_experts = self.num_experts
        self.top_k = int(top_k)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.expert_lo = self.ep_rank * self.num_experts
        self.expert_hi = self.expert_lo + self.num_experts
        self.layer_name = prefix

        if device is not None:
            self._target_device = torch.device(device)
        else:
            # Capture the active torch device context (set by `with target_device:` in GGUFModelLoader).
            self._target_device = torch.empty(0).device

        # Compatibility attributes inspected by Qwen4ExpModel / enable_sm70_ll_partial_hc.
        self.is_internal_router = False
        self.runner = _Ep4RunnerStub()
        self.expert_mapping: list[tuple[str, str, int, str]] = []
        self.quant_method = _Q4SEp4GgufQuantMethod()
        self._hc_prefill_peer_consumer = True

        self.w13_qtype: int = 0
        self.w2_qtype: int = 0
        self._proj_types: dict[str, int] = {}

        # Split-plane parameters allocated lazily once qweight_type is observed (zero wasted VRAM).
        self.w13_p0: nn.Parameter | None = None
        self.w13_p1: nn.Parameter | None = None
        self.w13_p2: nn.Parameter | None = None
        self.w13_d: nn.Parameter | None = None
        self.w2_p0: nn.Parameter | None = None
        self.w2_p1: nn.Parameter | None = None
        self.w2_p2: nn.Parameter | None = None
        self.w2_d: nn.Parameter | None = None

        self._postprocessed: bool = False
        self._experts_key = prefix or f"ep4_gguf_experts_{id(self)}"
        _EP4_GGUF_EXPERTS[self._experts_key] = self
        _ensure_custom_op()

    def update_expert_map(self) -> None:
        return

    def _alloc_w13_planes(self, qtype: int) -> None:
        if self.w13_p0 is not None:
            if self.w13_qtype != qtype:
                raise ValueError(
                    f"Q4SEp4GgufExperts ({self.layer_name}): mixed gate/up qtypes "
                    f"{self.w13_qtype} vs {qtype} are not supported"
                )
            return
        if qtype not in _SUPPORTED_QTYPES:
            raise ValueError(f"Q4SEp4GgufExperts ({self.layer_name}): unsupported w13 qtype {qtype}")
        self.w13_qtype = qtype
        dev = self._target_device
        e_loc, n13, h = self.num_experts, 2 * self.intermediate_size, self.hidden_size
        if qtype == QTYPE_Q8_0:
            self.w13_p0 = nn.Parameter(
                torch.empty((e_loc, n13, h), dtype=torch.int8, device=dev), requires_grad=False
            )
            self.w13_d = nn.Parameter(
                torch.empty((e_loc, n13, h // 32), dtype=torch.float16, device=dev),
                requires_grad=False,
            )
        else:
            self.w13_p0 = nn.Parameter(
                torch.empty((e_loc, n13, h // 2), dtype=torch.uint8, device=dev),
                requires_grad=False,
            )
            self.w13_p1 = nn.Parameter(
                torch.empty((e_loc, n13, h // 4), dtype=torch.uint8, device=dev),
                requires_grad=False,
            )
            self.w13_p2 = nn.Parameter(
                torch.empty((e_loc, n13, h // 16), dtype=torch.int8, device=dev),
                requires_grad=False,
            )
            self.w13_d = nn.Parameter(
                torch.empty((e_loc, n13, h // 256), dtype=torch.float16, device=dev),
                requires_grad=False,
            )

    def _alloc_w2_planes(self, qtype: int) -> None:
        if self.w2_p0 is not None:
            if self.w2_qtype != qtype:
                raise ValueError(
                    f"Q4SEp4GgufExperts ({self.layer_name}): mixed w2 qtypes "
                    f"{self.w2_qtype} vs {qtype}"
                )
            return
        if qtype not in _SUPPORTED_QTYPES:
            raise ValueError(f"Q4SEp4GgufExperts ({self.layer_name}): unsupported w2 qtype {qtype}")
        self.w2_qtype = qtype
        dev = self._target_device
        e_loc, h, inter = self.num_experts, self.hidden_size, self.intermediate_size
        if qtype == QTYPE_Q8_0:
            self.w2_p0 = nn.Parameter(
                torch.empty((e_loc, h, inter), dtype=torch.int8, device=dev), requires_grad=False
            )
            self.w2_d = nn.Parameter(
                torch.empty((e_loc, h, inter // 32), dtype=torch.float16, device=dev),
                requires_grad=False,
            )
        else:
            self.w2_p0 = nn.Parameter(
                torch.empty((e_loc, h, inter // 2), dtype=torch.uint8, device=dev),
                requires_grad=False,
            )
            self.w2_p1 = nn.Parameter(
                torch.empty((e_loc, h, inter // 4), dtype=torch.uint8, device=dev),
                requires_grad=False,
            )
            self.w2_p2 = nn.Parameter(
                torch.empty((e_loc, h, inter // 16), dtype=torch.int8, device=dev),
                requires_grad=False,
            )
            self.w2_d = nn.Parameter(
                torch.empty((e_loc, h, inter // 256), dtype=torch.float16, device=dev),
                requires_grad=False,
            )

    def _infer_qtype_from_shape(self, row_bytes: int, k_dim: int) -> int:
        if row_bytes == (k_dim // 32) * 34:
            return QTYPE_Q8_0
        if row_bytes == (k_dim // 256) * 210:
            return QTYPE_Q6_K
        raise ValueError(
            f"Q4SEp4GgufExperts ({self.layer_name}): cannot infer GGUF qtype for "
            f"K={k_dim}, row_bytes={row_bytes}"
        )

    def _stage_to_gpu(self, tensor: torch.Tensor) -> torch.Tensor:
        t_u8 = tensor.view(torch.uint8) if tensor.dtype != torch.uint8 else tensor
        if t_u8.is_cuda and t_u8.device == self._target_device and t_u8.is_contiguous():
            return t_u8
        t_c = t_u8 if t_u8.is_contiguous() else t_u8.contiguous()
        stage = _get_repack_stage(self._target_device, t_c.numel()).view(t_c.shape)
        stage.copy_(t_c, non_blocking=False)
        return stage

    def _repack_expert_slice(
        self,
        proj: str,
        le: int,
        raw_tensor: torch.Tensor,
        qtype: int,
    ) -> set[str]:
        inter = self.intermediate_size
        raw_gpu = self._stage_to_gpu(raw_tensor)
        if proj in ("gate_proj", "w1", "up_proj", "w3"):
            self._alloc_w13_planes(qtype)
            r0, r1 = (0, inter) if proj in ("gate_proj", "w1") else (inter, 2 * inter)
            assert self.w13_p0 is not None and self.w13_d is not None
            if qtype == QTYPE_Q8_0:
                repack_q8_0_raw_to_tiled(
                    raw_gpu, self.w13_p0.data[le, r0:r1], self.w13_d.data[le, r0:r1]
                )
                return {"w13_p0", "w13_d"}
            assert self.w13_p1 is not None and self.w13_p2 is not None
            repack_q6_k_raw_to_tiled(
                raw_gpu,
                self.w13_p0.data[le, r0:r1],
                self.w13_p1.data[le, r0:r1],
                self.w13_p2.data[le, r0:r1],
                self.w13_d.data[le, r0:r1],
            )
            return {"w13_p0", "w13_p1", "w13_p2", "w13_d"}

        self._alloc_w2_planes(qtype)
        assert self.w2_p0 is not None and self.w2_d is not None
        if qtype == QTYPE_Q8_0:
            repack_q8_0_raw_to_tiled(raw_gpu, self.w2_p0.data[le], self.w2_d.data[le])
            return {"w2_p0", "w2_d"}
        assert self.w2_p1 is not None and self.w2_p2 is not None
        repack_q6_k_raw_to_tiled(
            raw_gpu,
            self.w2_p0.data[le],
            self.w2_p1.data[le],
            self.w2_p2.data[le],
            self.w2_d.data[le],
        )
        return {"w2_p0", "w2_p1", "w2_p2", "w2_d"}

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Consume all GGUF checkpoint tensors under `...mlp.experts.*` from `AutoWeightsLoader`.

        Skips non-local experts `e not in [expert_lo, expert_hi)` without reading their mmap
        pages, detects `qweight_type` dynamically (`8` = Q8_0, `14` = Q6_K), and repacks each
        local expert directly on GPU into split-plane storage (`< 4 MiB` peak transient VRAM).
        """
        loaded: set[str] = set()
        lo, hi = self.expert_lo, self.expert_hi

        for weight_name, tensor in weights:
            parts = weight_name.split(".")
            if len(parts) == 3 and parts[0].isdigit():
                e = int(parts[0])
                proj, suffix = parts[1], parts[2]
                if suffix == "qweight_type":
                    # Record type from any expert (e.g. expert 0 in whole-bank or local experts),
                    # tiny scalar tensor with zero mmap cost.
                    if proj not in self._proj_types:
                        self._proj_types[proj] = int(tensor.reshape(()).item())
                    continue
                if not (lo <= e < hi):
                    # Critical: do NOT touch `tensor` for non-local experts (zero disk page fault).
                    continue
                if suffix != "qweight":
                    raise ValueError(
                        f"Q4SEp4GgufExperts ({self.layer_name}): unexpected suffix {weight_name!r}"
                    )
                if proj in ("gate_proj", "w1", "up_proj", "w3"):
                    k_dim = self.hidden_size
                elif proj in ("down_proj", "w2"):
                    k_dim = self.intermediate_size
                else:
                    raise ValueError(
                        f"Q4SEp4GgufExperts ({self.layer_name}): unexpected projection {weight_name!r}"
                    )
                qtype = self._proj_types.get(proj)
                if qtype is None:
                    qtype = self._infer_qtype_from_shape(int(tensor.shape[1]), k_dim)
                    self._proj_types[proj] = qtype
                le = e - lo
                loaded.update(self._repack_expert_slice(proj, le, tensor, qtype))
            else:
                raise ValueError(
                    f"Q4SEp4GgufExperts ({self.layer_name}): unexpected weight key {weight_name!r}"
                )

        return loaded

    def process_weights_after_loading(self) -> None:
        """Finalize split-plane weights, release repack staging, and preallocate CUDA-graph scratch."""
        if self._postprocessed:
            return
        self._postprocessed = True

        # Dummy-loader safety: if load_weights wasn't run, allocate finite Q8_0 defaults.
        if self.w13_p0 is None:
            self._alloc_w13_planes(QTYPE_Q8_0)
            assert self.w13_p0 is not None and self.w13_d is not None
            self.w13_p0.data.zero_()
            self.w13_d.data.fill_(1e-3)
        if self.w2_p0 is None:
            self._alloc_w2_planes(QTYPE_Q8_0)
            assert self.w2_p0 is not None and self.w2_d is not None
            self.w2_p0.data.zero_()
            self.w2_d.data.fill_(1e-3)

        dev = self.w13_d.device
        _free_repack_stage(dev)

        if dev.type == "cuda":
            load_ep4_route_ext()
            preallocate_ep4_route_scratch(dev)
            load_ep4_gguf_prefill_ext()
            preallocate_ep4_gguf_prefill_scratch(
                dev,
                h=self.hidden_size,
                inter=self.intermediate_size,
                e_local=self.num_experts,
                topk=self.top_k,
            )
            if is_ep4_gguf_fused_enabled() and _is_fused_device_supported(dev):
                load_ep4_gguf_fused_ext()
                preallocate_ep4_gguf_fused_scratch(dev)

    def forward(self, hidden_states: torch.Tensor, gate_weight: torch.Tensor) -> torch.Tensor:
        return torch.ops.vllm.q4s_ep4_gguf_moe(
            hidden_states,
            gate_weight,
            self._experts_key,
        )


# ---------------------------------------------------------------------------
# Q8_0 shared_expert capture hook (instance-level, zero edits to vLLM)
# ---------------------------------------------------------------------------


def _capture_shared_q8_0(block: Any, proj: nn.Module, is_gate_up: bool) -> None:
    """Repack Q8_0 shared_expert weights onto `block` before GGUFLinearMethod discards `qweight`."""
    qweight = getattr(proj, "qweight", None)
    qweight_type = getattr(proj, "qweight_type", None)
    if qweight is None or qweight_type is None:
        return
    try:
        dc = getattr(qweight, "data_container", None)
        if dc:
            shard_ids = sorted(qweight.shard_id)
            types = [int(qweight_type.shard_weight_type[i]) for i in shard_ids]
            if not types or any(t != QTYPE_Q8_0 for t in types):
                return
            dev = qweight.device
            parts = [dc[qweight.shard_id_map[i]].to(device=dev) for i in shard_ids]
            raw = torch.cat(parts, dim=0).contiguous()
        else:
            if int(getattr(qweight_type, "weight_type", -1)) != QTYPE_Q8_0:
                return
            raw = qweight.data.contiguous()
        if not (raw.is_cuda and raw.dtype == torch.uint8 and raw.ndim == 2):
            return
        if is_gate_up:
            if tuple(raw.shape) != (2 * _Q4S_SH_I, (_Q4S_H // 32) * 34):
                return
            gu_q, gu_d = repack_q8_0_raw_to_split(raw)
            block._q4s_sh_gu_q = gu_q
            block._q4s_sh_gu_d = gu_d
        else:
            if tuple(raw.shape) != (_Q4S_H, (_Q4S_SH_I // 32) * 34):
                return
            dn_q, dn_d = repack_q8_0_raw_to_split(raw)
            block._q4s_sh_dn_q = dn_q
            block._q4s_sh_dn_d = dn_d
    except Exception as exc:
        log.debug("q4sfuse.ep4_moe_gguf: Q8_0 shared_expert capture skipped (%s)", exc)


def _attach_shared_q8_capture_hook(block: Any, proj: nn.Module | None, is_gate_up: bool) -> None:
    if proj is None:
        return
    qm = getattr(proj, "quant_method", None)
    if qm is None or not hasattr(qm, "process_weights_after_loading"):
        return
    orig_proc = qm.process_weights_after_loading

    def _wrapped_proc(layer: nn.Module) -> Any:
        # When q4sfuse.gguf_dense is active, orig_proc will populate layer._q4s_q8_0_{q,d}
        # directly, which _extract_fused_shared_weights zero-copy shares (0 duplicate VRAM).
        try:
            from . import gguf_dense as _gd

            gd_on = _gd.gguf_dense_enabled()
        except Exception:
            gd_on = False
        if layer is proj and is_ep4_gguf_fuse_shared_enabled() and not gd_on:
            _capture_shared_q8_0(block, layer, is_gate_up)
        return orig_proc(layer)

    qm.process_weights_after_loading = _wrapped_proc


# ---------------------------------------------------------------------------
# Eligibility predicate & Qwen4ExpSparseMoeBlock hook
# ---------------------------------------------------------------------------


def _is_gguf_quant_config(quant_config: Any) -> bool:
    if quant_config is None:
        return False
    get_name = getattr(quant_config, "get_name", None)
    qname = str(get_name() if callable(get_name) else "").lower()
    return qname == "gguf"


def _should_activate_q4s_ep4_gguf(vllm_config: Any, prefix: str) -> bool:
    if not is_ep4_gguf_enabled():
        return False
    if prefix.startswith("mtp.") or ".mtp." in prefix:
        return False

    try:
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.distributed import get_tensor_model_parallel_world_size

        if rocm_aiter_ops.is_fusion_moe_shared_experts_enabled():
            return False
        tp_size = get_tensor_model_parallel_world_size()
    except Exception:
        return False

    if tp_size != _Q4S_TP:
        return False
    if not _is_sm70_device():
        return False

    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    quant_config = getattr(vllm_config, "quant_config", None)
    config = getattr(model_config, "hf_text_config", None)
    if config is None or parallel_config is None:
        return False

    if getattr(parallel_config, "enable_expert_parallel", False):
        return False
    if getattr(model_config, "dtype", None) != torch.float16:
        return False
    if getattr(parallel_config, "use_sequence_parallel_moe", False):
        return False
    if getattr(parallel_config, "enable_eplb", False):
        return False
    eplb_cfg = getattr(parallel_config, "eplb_config", None)
    if int(getattr(eplb_cfg, "num_redundant_experts", 0) or 0) != 0:
        return False

    if not (
        int(getattr(config, "num_experts", 0) or 0) == _Q4S_E
        and int(getattr(config, "num_experts_per_tok", 0) or 0) == _Q4S_TOPK
        and int(getattr(config, "hidden_size", 0) or 0) == _Q4S_H
        and int(getattr(config, "moe_intermediate_size", 0) or 0) == _Q4S_I
        and str(getattr(config, "hidden_act", "silu") or "silu").lower() == "silu"
        and getattr(config, "norm_topk_prob", None) is not False
    ):
        return False

    return _is_gguf_quant_config(quant_config)


def install() -> None:
    """Install Q4S EP=4 GGUF MoE hook on `Qwen4ExpSparseMoeBlock` (idempotent, chains cleanly)."""
    global _INSTALLED
    if _INSTALLED or not is_ep4_gguf_enabled():
        return
    _INSTALLED = True

    try:
        from vllm.config.execution_policy import layer_policy
        from vllm.distributed import (
            get_ep_group,
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            tensor_model_parallel_all_reduce,
        )
        from vllm.model_executor.layers.linear import ReplicatedLinear
        from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP as Qwen3NextMLP
        from vllm.model_executor.models.utils import extract_layer_index
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock
    except Exception as exc:
        log.debug("q4sfuse.ep4_moe_gguf: vllm Qwen4ExpSparseMoeBlock unavailable (%s)", exc)
        return

    if getattr(Qwen4ExpSparseMoeBlock.__init__, "_q4s_ep4_gguf_wrapped", False):
        return

    _ensure_custom_op()

    orig_init = Qwen4ExpSparseMoeBlock.__init__
    orig_forward = Qwen4ExpSparseMoeBlock.forward
    orig_forward_partials = getattr(Qwen4ExpSparseMoeBlock, "forward_partials", None)
    activated_layers = [0]

    def _wrapped_init(self: Any, vllm_config: Any, prefix: str = "") -> None:
        if not _should_activate_q4s_ep4_gguf(vllm_config, prefix):
            self._q4s_ep4_gguf_active = False
            orig_init(self, vllm_config=vllm_config, prefix=prefix)
            return

        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config

        self.layer_idx = extract_layer_index(prefix)
        self.tp_size = get_tensor_model_parallel_world_size()
        self.ep_group = get_ep_group().device_group
        self.ep_rank = get_ep_group().rank_in_group
        self.ep_size = self.ep_group.size()
        self.n_routed_experts = config.num_experts
        self.is_sequence_parallel = False
        self.enable_eplb = False

        self.n_logical_experts = self.n_routed_experts
        self.n_redundant_experts = 0
        self.n_physical_experts = self.n_logical_experts
        self.n_local_physical_experts = self.n_physical_experts // self.tp_size
        tp_rank = get_tensor_model_parallel_rank()
        self.physical_expert_start = tp_rank * self.n_local_physical_experts
        self.physical_expert_end = self.physical_expert_start + self.n_local_physical_experts
        self.n_shared_experts = int(config.shared_expert_intermediate_size > 0)

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        self.shared_expert_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.shared_expert_gate",
        )

        self._q4s_sh_gu_q = None
        self._q4s_sh_gu_d = None
        self._q4s_sh_dn_q = None
        self._q4s_sh_dn_d = None

        if config.shared_expert_intermediate_size <= 0:
            self.shared_expert = None
        else:
            self.shared_expert = Qwen3NextMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                expert_gate=self.shared_expert_gate,
                is_sequence_parallel=False,
                prefix=f"{prefix}.shared_expert",
            )
            if (
                layer_policy().value("disable_shared_moe_overlap")
                or not layer_policy().shared_moe_overlap
            ):
                self.shared_expert._vllm_disable_shared_experts_stream = True
            _attach_shared_q8_capture_hook(
                self, getattr(self.shared_expert, "gate_up_proj", None), is_gate_up=True
            )
            _attach_shared_q8_capture_hook(
                self, getattr(self.shared_expert, "down_proj", None), is_gate_up=False
            )

        self.experts = Q4SEp4GgufExperts(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            ep_rank=tp_rank,
            ep_size=self.tp_size,
            prefix=f"{prefix}.experts",
        )
        self._q4s_ep4_active = False
        self._q4s_ep4_gguf_active = True
        self._ep4_gguf_block_key = prefix or f"gguf_layer{self.layer_idx}"
        _EP4_GGUF_BLOCKS[self._ep4_gguf_block_key] = self
        activated_layers[0] += 1
        if activated_layers[0] == 1:
            log.info(
                "q4sfuse.ep4_moe_gguf: activated Hybrid TP4-Attn + EP4-MoE GGUF (Q8_0/Q6_K) on Q4S "
                "(E=256->64/rank, H=2048, I=512 full-width, top_k=8, fused_m8=%s, fuse_shared=%s)",
                is_ep4_gguf_fused_enabled(),
                is_ep4_gguf_fuse_shared_enabled(),
            )

    def _wrapped_forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_q4s_ep4_gguf_active", False):
            return orig_forward(self, hidden_states)

        orig_shape = hidden_states.shape
        x = hidden_states.view(-1, orig_shape[-1])
        if not torch.compiler.is_compiling():
            try:
                from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

                wait_hc_ag_peers_if_needed(x)
            except Exception:
                pass
        routed_partial = self.experts(x, self.gate.weight)
        if self.shared_expert is not None:
            combined_partial = routed_partial + self.shared_expert(x)
        else:
            combined_partial = routed_partial
        final_hidden_states = tensor_model_parallel_all_reduce(combined_partial)
        return final_hidden_states.view(orig_shape)

    def _wrapped_forward_partials(
        self: Any,
        hidden_states: torch.Tensor,
        *,
        hc_sequence_parallel: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not getattr(self, "_q4s_ep4_gguf_active", False):
            assert orig_forward_partials is not None
            if hc_sequence_parallel:
                return orig_forward_partials(self, hidden_states, hc_sequence_parallel=True)
            return orig_forward_partials(self, hidden_states)
        x = hidden_states.view(-1, hidden_states.shape[-1])
        if not hc_sequence_parallel:
            try:
                from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics

                if use_sm70_decode_graph_semantics():
                    if self.shared_expert is not None and _extract_fused_shared_weights(self) is None:
                        return torch.ops.vllm.q4s_ep4_gguf_moe_block_pair(
                            x, self._ep4_gguf_block_key
                        )
                    return (
                        torch.ops.vllm.q4s_ep4_gguf_moe_block_fused(
                            x, self._ep4_gguf_block_key
                        ),
                        None,
                    )
            except Exception:
                pass
        return (
            torch.ops.vllm.q4s_ep4_gguf_moe_block_prefill(x, self._ep4_gguf_block_key),
            None,
        )

    _wrapped_init._q4s_ep4_gguf_wrapped = True  # type: ignore[attr-defined]
    Qwen4ExpSparseMoeBlock.__init__ = _wrapped_init  # type: ignore[method-assign]
    Qwen4ExpSparseMoeBlock.forward = _wrapped_forward  # type: ignore[method-assign]
    if orig_forward_partials is not None:
        Qwen4ExpSparseMoeBlock.forward_partials = _wrapped_forward_partials  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Standalone GPU Parity, Spill, CUDA-Graph & V100 Microbenchmark Suite
# ---------------------------------------------------------------------------


def _make_raw_q8_0(n: int, k: int, rng: Any) -> Any:
    """Generate realistic raw GGUF Q8_0 byte matrix `[n, (k/32)*34]` (uint8 numpy)."""
    import numpy as np

    nb = k // 32
    raw = np.empty((n, nb, 34), dtype=np.uint8)
    d = (rng.uniform(5e-4, 4e-3, size=(n, nb))).astype(np.float16)
    q = rng.integers(-127, 128, size=(n, nb, 32), dtype=np.int8)
    raw[:, :, :2] = d.view(np.uint8).reshape(n, nb, 2)
    raw[:, :, 2:] = q.view(np.uint8)
    return raw.reshape(n, nb * 34)


def _make_raw_q6_k(n: int, k: int, rng: Any) -> Any:
    """Generate realistic raw GGUF Q6_K byte matrix `[n, (k/256)*210]` (uint8 numpy)."""
    import numpy as np

    nsb = k // 256
    raw = np.empty((n, nsb, 210), dtype=np.uint8)
    raw[:, :, :128] = rng.integers(0, 256, size=(n, nsb, 128), dtype=np.uint8)  # ql
    raw[:, :, 128:192] = rng.integers(0, 256, size=(n, nsb, 64), dtype=np.uint8)  # qh
    sc = rng.integers(-32, 33, size=(n, nsb, 16), dtype=np.int8)
    raw[:, :, 192:208] = sc.view(np.uint8)
    d = (rng.uniform(2e-4, 1.5e-3, size=(n, nsb))).astype(np.float16)
    raw[:, :, 208:210] = d.view(np.uint8).reshape(n, nsb, 2)
    return raw.reshape(n, nsb * 210)


def _reference_gguf_moe_fp32(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    w13_f32: torch.Tensor,  # [E, 1024, 2048] float32 or dequantized per-expert callable
    w2_f32: torch.Tensor,   # [E, 2048, 512]
    *,
    expert_lo: int = 0,
    expert_hi: int = _Q4S_E,
    is_padding: torch.Tensor | None = None,
    shared_gu_f32: torch.Tensor | None = None,
    shared_dn_f32: torch.Tensor | None = None,
    shared_gt_f32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch FP32 reference for Q4S softmax top-8 EP4 MoE + optional shared_expert."""
    m = x.shape[0]
    xf = x.float()
    logits = torch.mm(xf, gate_w.float().t())
    probs = F.softmax(logits, dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=_Q4S_TOPK, dim=-1, largest=True, sorted=True)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    out = torch.zeros((m, _Q4S_H), dtype=torch.float32, device=x.device)
    for e in range(expert_lo, expert_hi):
        mask = topk_ids == e
        if is_padding is not None:
            mask = mask & (~is_padding.unsqueeze(1))
        if not mask.any():
            continue
        tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
        y13 = xf[tok_idx] @ w13_f32[e].t()
        g_part, u_part = y13[:, :_Q4S_I], y13[:, _Q4S_I:]
        act = (F.silu(g_part) * u_part) * topk_w[tok_idx, slot_idx].unsqueeze(-1)
        y2 = act.half().float() @ w2_f32[e].t()
        out.index_add_(0, tok_idx, y2.half().float())

    if shared_gu_f32 is not None and shared_dn_f32 is not None and shared_gt_f32 is not None:
        y_gu = xf @ shared_gu_f32.t()
        sh_act = (F.silu(y_gu[:, :_Q4S_SH_I]) * y_gu[:, _Q4S_SH_I:]).half().float()
        sh_gate = torch.sigmoid(xf @ shared_gt_f32.t())
        out = out + (sh_act @ shared_dn_f32.t()) * sh_gate
    return out.half()


def verify_parity_and_benchmark(
    device: torch.device | str | int = "cuda:0",
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 32, 64, 256, 512, 2048),
    seed: int = 2026,
    run_bench: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Comprehensive GPU test suite: spill check, bit-exact repack/dequant vs gguf.quants,
    4-rank EP4 parity (Q8_0 & Q6_K), fused FP16/Q8_0 shared_expert, is_padding, CUDA graphs,
    and V100 latency/BW/TFLOPS microbenchmarks.
    """
    import gguf
    import numpy as np

    dev, dev_idx = _device_index(device)
    assert _is_sm70_device(dev), f"Expected sm_70 device, got {dev}"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    _ensure_custom_op()
    load_ep4_gguf_fused_ext(verbose=verbose)
    load_ep4_route_ext(verbose=verbose)
    load_ep4_gguf_prefill_ext(verbose=verbose)
    preallocate_ep4_gguf_fused_scratch(dev)
    preallocate_ep4_route_scratch(dev, max_tokens=max(batch_sizes))
    preallocate_ep4_gguf_prefill_scratch(dev, max_tokens=max(batch_sizes))

    # 1. Verify ZERO register spills across EVERY fused & prefill kernel.
    fused_infos: dict[str, dict[str, int]] = {}
    for w13_t in (QTYPE_Q8_0, QTYPE_Q6_K):
        for w2_t in (QTYPE_Q8_0, QTYPE_Q6_K):
            for shm in (SH_MODE_NONE, SH_MODE_FP16, SH_MODE_Q8_0):
                kname = f"w13={w13_t}_w2={w2_t}_sh={shm}"
                info = ep4_gguf_moe_fused_kernel_info(dev, w13_t, w2_t, shm)
                fused_infos[kname] = info
                assert info["local_bytes"] == 0, f"Fused kernel {kname} spilled: {info}"
                assert info["occupancy"] >= 1, f"Fused kernel {kname} occ < 1: {info}"
    prefill_infos = ep4_gguf_prefill_kernel_info(dev)
    for kname, info in prefill_infos.items():
        assert info["local_bytes"] == 0, f"Prefill kernel {kname} spilled: {info}"
    if verbose:
        print("[PASS] Zero register spills (local_bytes == 0) across all 12 fused + 19 prefill kernels:")
        for k in ("w13=8_w2=8_sh=0", "w13=8_w2=8_sh=1", "w13=8_w2=8_sh=2", "w13=14_w2=14_sh=0", "w13=14_w2=14_sh=2"):
            v = fused_infos[k]
            print(f"  fused[{k:16s}]: regs={v['num_regs']:2d}, smem={v['static_smem_bytes']}B+{v['req_dyn_smem_bytes']}B, local={v['local_bytes']}B, occ={v['occupancy']}")
        for k, v in prefill_infos.items():
            print(f"  prefill[{k:12s}]: regs={v['num_regs']:2d}, smem={v['static_smem_bytes']:5d}B, local={v['local_bytes']}B")

    # 2. Bit-exact repack + GPU dequant parity against `gguf.quants.dequantize` (Q8_0 & Q6_K).
    for qtype, qname, mk_fn in (
        (QTYPE_Q8_0, "Q8_0", _make_raw_q8_0),
        (QTYPE_Q6_K, "Q6_K", _make_raw_q6_k),
    ):
        for n_t, k_t in ((_Q4S_N13, _Q4S_H), (_Q4S_H, _Q4S_I)):
            raw_np = mk_fn(n_t, k_t, rng)
            ref_f32 = gguf.quants.dequantize(raw_np, gguf.GGMLQuantizationType(qtype))
            ref_f16 = torch.from_numpy(ref_f32).to(device=dev, dtype=torch.float16)
            raw_gpu = torch.from_numpy(raw_np).to(dev)
            if qtype == QTYPE_Q8_0:
                q, d = repack_q8_0_raw_to_tiled(raw_gpu)
                dq = gguf_dequant_expert(qtype, q.unsqueeze(0), None, None, d.unsqueeze(0), 0)
            else:
                ql, qh, sc, d = repack_q6_k_raw_to_tiled(raw_gpu)
                dq = gguf_dequant_expert(
                    qtype, ql.unsqueeze(0), qh.unsqueeze(0), sc.unsqueeze(0), d.unsqueeze(0), 0
                )
            assert torch.equal(dq, ref_f16), (
                f"{qname} [{n_t},{k_t}] dequant mismatch: "
                f"max_err={(dq.float() - ref_f16.float()).abs().max().item()}"
            )
    if verbose:
        print("[PASS] Bit-exact GPU repack + dequant parity vs gguf.quants.dequantize (Q8_0 & Q6_K, W13 & W2)")

    gate_w = (torch.randn((_Q4S_E, _Q4S_H), dtype=torch.float16, device=dev) * 0.04).contiguous()

    # Build FP16 & Q8_0 shared_expert weights for fused tests.
    sh_gt_w = (torch.randn((1, _Q4S_H), dtype=torch.float16, device=dev) * 0.05).contiguous()
    sh_gu_fp16 = (torch.randn((2 * _Q4S_SH_I, _Q4S_H), dtype=torch.float16, device=dev) * 0.03).contiguous()
    sh_dn_fp16 = (torch.randn((_Q4S_H, _Q4S_SH_I), dtype=torch.float16, device=dev) * 0.03).contiguous()
    sh_gu_q8_raw = _make_raw_q8_0(2 * _Q4S_SH_I, _Q4S_H, rng)
    sh_dn_q8_raw = _make_raw_q8_0(_Q4S_H, _Q4S_SH_I, rng)
    sh_gu_q8_q, sh_gu_q8_d = repack_q8_0_raw_to_split(torch.from_numpy(sh_gu_q8_raw).to(dev))
    sh_dn_q8_q, sh_dn_q8_d = repack_q8_0_raw_to_split(torch.from_numpy(sh_dn_q8_raw).to(dev))
    sh_gu_q8_f32 = torch.from_numpy(
        gguf.quants.dequantize(sh_gu_q8_raw, gguf.GGMLQuantizationType.Q8_0)
    ).to(dev, dtype=torch.float32)
    sh_dn_q8_f32 = torch.from_numpy(
        gguf.quants.dequantize(sh_dn_q8_raw, gguf.GGMLQuantizationType.Q8_0)
    ).to(dev, dtype=torch.float32)

    all_metrics: dict[str, Any] = {}
    all_bench: dict[str, Any] = {}

    for qtype, qname, mk_fn in (
        (QTYPE_Q8_0, "Q8_0", _make_raw_q8_0),
        (QTYPE_Q6_K, "Q6_K", _make_raw_q6_k),
    ):
        if verbose:
            print(f"\n=== Testing {qname} (type={qtype}) Full 4-Rank Simulated EP4 ===")

        # Build 4 simulated EP4 ranks + full 256-expert FP32 dequantized reference.
        # Keep memory modest on 16 GiB V100: build 64 unique raw experts, replicate across 4 ranks
        # with distinct permutations so every rank has unique experts while fitting in VRAM!
        ranks: list[Q4SEp4GgufExperts] = []
        w13_ref_f32 = torch.empty((_Q4S_E, _Q4S_N13, _Q4S_H), dtype=torch.float16, device=dev)
        w2_ref_f32 = torch.empty((_Q4S_E, _Q4S_H, _Q4S_I), dtype=torch.float16, device=dev)

        for r in range(_Q4S_TP):
            mod = Q4SEp4GgufExperts(
                num_experts=_Q4S_E,
                top_k=_Q4S_TOPK,
                hidden_size=_Q4S_H,
                intermediate_size=_Q4S_I,
                ep_rank=r,
                ep_size=_Q4S_TP,
                prefix=f"test.{qname}.rank{r}",
                device=dev,
            )
            lo, hi = mod.expert_lo, mod.expert_hi
            ckpt_items: list[tuple[str, torch.Tensor]] = []
            # Feed full 256-expert stream for rank 0 (testing non-local skip), local only for ranks 1..3.
            qtype_t = torch.tensor(qtype, dtype=torch.int64)
            e_iter = range(_Q4S_E) if r == 0 else range(lo, hi)
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for e in e_iter:
                    ckpt_items.append((f"{e}.{proj}.qweight_type", qtype_t))
            for e in e_iter:
                if lo <= e < hi:
                    raw_g = mk_fn(_Q4S_I, _Q4S_H, rng)
                    raw_u = mk_fn(_Q4S_I, _Q4S_H, rng)
                    raw_d = mk_fn(_Q4S_H, _Q4S_I, rng)
                    ckpt_items.append((f"{e}.gate_proj.qweight", torch.from_numpy(raw_g)))
                    ckpt_items.append((f"{e}.up_proj.qweight", torch.from_numpy(raw_u)))
                    ckpt_items.append((f"{e}.down_proj.qweight", torch.from_numpy(raw_d)))
                else:
                    # Dummy sentinel tensor for non-local expert (never read!).
                    ckpt_items.append((f"{e}.gate_proj.qweight", torch.empty((0,), dtype=torch.uint8)))
                    ckpt_items.append((f"{e}.up_proj.qweight", torch.empty((0,), dtype=torch.uint8)))
                    ckpt_items.append((f"{e}.down_proj.qweight", torch.empty((0,), dtype=torch.uint8)))
            loaded = mod.load_weights(iter(ckpt_items))
            expected_keys = (
                {"w13_p0", "w13_d", "w2_p0", "w2_d"}
                if qtype == QTYPE_Q8_0
                else {"w13_p0", "w13_p1", "w13_p2", "w13_d", "w2_p0", "w2_p1", "w2_p2", "w2_d"}
            )
            assert loaded == expected_keys, f"{qname} load_weights mismatch: {loaded} != {expected_keys}"
            mod.process_weights_after_loading()
            ranks.append(mod)

            # Dequantize local experts into FP16 reference table (already proved bit-exact vs gguf.quants).
            for le in range(_Q4S_E_LOCAL):
                gguf_dequant_expert(
                    qtype, mod.w13_p0, mod.w13_p1, mod.w13_p2, mod.w13_d, le, out=w13_ref_f32[lo + le]
                )
                gguf_dequant_expert(
                    qtype, mod.w2_p0, mod.w2_p1, mod.w2_p2, mod.w2_d, le, out=w2_ref_f32[lo + le]
                )

        # 3a. End-to-end 4-rank EP4 parity across all batch sizes.
        q_metrics: dict[int, dict[str, float]] = {}
        for m in batch_sizes:
            x = (torch.randn((m, _Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
            ref_full = _reference_gguf_moe_fp32(
                x, gate_w, w13_ref_f32.float(), w2_ref_f32.float()
            )
            ep4_sum = torch.zeros((m, _Q4S_H), dtype=torch.float32, device=dev)
            for r in range(_Q4S_TP):
                ep4_sum += ranks[r](x, gate_w).float()
            ep4_out = ep4_sum.half()

            diff = (ep4_out.float() - ref_full.float()).abs()
            max_abs = float(diff.max().item())
            cos = float(
                F.cosine_similarity(ep4_out.float().reshape(-1), ref_full.float().reshape(-1), dim=0).item()
            )
            rel_l2 = float(diff.norm().item() / max(ref_full.float().norm().item(), 1e-6))
            q_metrics[m] = {"max_abs": max_abs, "rel_l2": rel_l2, "cos": cos}
            assert cos > 0.9999 and rel_l2 < 5e-3, (
                f"{qname} EP4 parity failed at M={m}: max_abs={max_abs:.5f}, rel_l2={rel_l2:.5f}, cos={cos:.6f}"
            )
            if verbose:
                path = "fused-persistent" if m <= MAX_FUSED_TOKENS else "route+hmma-prefill"
                print(
                    f"  [PASS] {qname} M={m:4d} ({path:18s}): "
                    f"max_abs={max_abs:.5f}, rel_l2={rel_l2:.6f}, cos={cos:.7f}"
                )

        # 3b. Verify fused FP16 shared_expert AND fused Q8_0 shared_expert for M in (1, 4, 8).
        for shm, sh_tag, gu_w, gu_d, dn_w, dn_d, gu_ref, dn_ref in (
            (SH_MODE_FP16, "FP16_shared", sh_gu_fp16, None, sh_dn_fp16, None, sh_gu_fp16.float(), sh_dn_fp16.float()),
            (SH_MODE_Q8_0, "Q8_0_shared", sh_gu_q8_q, sh_gu_q8_d, sh_dn_q8_q, sh_dn_q8_d, sh_gu_q8_f32, sh_dn_q8_f32),
        ):
            for m in (1, 4, 8):
                x = (torch.randn((m, _Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
                ref_r0 = _reference_gguf_moe_fp32(
                    x, gate_w, w13_ref_f32.float(), w2_ref_f32.float(),
                    expert_lo=0, expert_hi=_Q4S_E_LOCAL,
                    shared_gu_f32=gu_ref, shared_dn_f32=dn_ref, shared_gt_f32=sh_gt_w.float(),
                )
                out_sh = ep4_gguf_moe_fused_cuda(
                    x, gate_w,
                    ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
                    ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
                    0, _Q4S_E_LOCAL,
                    sh_mode=shm, sh_gu_w=gu_w, sh_gu_d=gu_d, sh_dn_w=dn_w, sh_dn_d=dn_d, sh_gt_w=sh_gt_w,
                )
                diff = (out_sh.float() - ref_r0.float()).abs()
                cos = float(F.cosine_similarity(out_sh.float().reshape(-1), ref_r0.float().reshape(-1), dim=0).item())
                rel_l2 = float(diff.norm().item() / max(ref_r0.float().norm().item(), 1e-6))
                assert cos > 0.9999 and rel_l2 < 5e-3, (
                    f"{qname} {sh_tag} M={m} failed: cos={cos:.6f}, rel_l2={rel_l2:.5f}"
                )
        if verbose:
            print(f"  [PASS] {qname} fused FP16 shared_expert & Q8_0 shared_expert parity (M=1,4,8)")

        # 3c. Verify all 7 prefill modes (1=BM16, 2=BM32, 3=BM64, 4=3-bucket, 5=cuBLAS, 6=BM8, 7=2-bucket)
        #     + fused combine epilogue with shared_out + deferred shared_gate_logits + scale_0125.
        x_m = (torch.randn((96, _Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
        lg_m = torch.mm(x_m, gate_w.t(), out_dtype=torch.float32)
        ids_m, rw_m, _, perm_m, gids_m, goff_m, _ = select_and_route_ep4_cuda(lg_m, 0, _Q4S_E_LOCAL)
        ref_r0 = _reference_gguf_moe_fp32(
            x_m, gate_w, w13_ref_f32.float(), w2_ref_f32.float(),
            expert_lo=0, expert_hi=_Q4S_E_LOCAL,
        )
        for md in (1, 2, 3, 4, 5, 6, 7):
            out_md = run_gguf_experts_prefill_cuda(
                x_m,
                ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
                ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
                ids_m, rw_m, precomputed_route=(perm_m, gids_m, goff_m), combine=True, mode=md,
            )
            cos_md = float(F.cosine_similarity(out_md.float().reshape(-1), ref_r0.float().reshape(-1), dim=0).item())
            assert cos_md > 0.9999, f"{qname} prefill mode={md} failed: cos={cos_md:.6f}"

        # Test fused RS-IPC combine epilogue (`shared_out`, `shared_gate_logits`, `scale_0125=True`, padded tail).
        x_epi = (torch.randn((37, _Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
        sh_unscaled = (torch.randn((37, _Q4S_H), dtype=torch.float16, device=dev) * 0.3).contiguous()
        sh_gl = (torch.randn((37, 1), dtype=torch.float16, device=dev) * 0.5).contiguous()
        lg_epi = torch.mm(x_epi, gate_w.t(), out_dtype=torch.float32)
        ids_e, rw_e, _, perm_e, gids_e, goff_e, _ = select_and_route_ep4_cuda(lg_epi, 0, _Q4S_E_LOCAL)
        out_ipc = torch.full((40, _Q4S_H), 99.0, dtype=torch.float16, device=dev)
        run_gguf_experts_prefill_cuda(
            x_epi,
            ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
            ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
            ids_e, rw_e, precomputed_route=(perm_e, gids_e, goff_e), combine=True,
            shared_out=sh_unscaled, shared_gate_logits=sh_gl, scale_0125=True, out=out_ipc,
        )
        ref_epi_routed = _reference_gguf_moe_fp32(
            x_epi, gate_w, w13_ref_f32.float(), w2_ref_f32.float(), expert_lo=0, expert_hi=_Q4S_E_LOCAL
        )
        ref_epi = ((ref_epi_routed.float() + sh_unscaled.float() * torch.sigmoid(sh_gl.float())) * 0.125).half()
        cos_epi = float(F.cosine_similarity(out_ipc[:37].float().reshape(-1), ref_epi.float().reshape(-1), dim=0).item())
        assert cos_epi > 0.9999 and float(out_ipc[37:].abs().max().item()) == 0.0, (
            f"{qname} RS-IPC epilogue failed: cos={cos_epi:.6f}, tail_max={out_ipc[37:].abs().max().item()}"
        )
        if verbose:
            print(f"  [PASS] {qname} all 7 prefill modes + RS-IPC fused combine epilogue verified")

        # 3d. D_local == 0 / all-padded exact-zero fast exit (with and without shared_expert).
        for m_pad in (1, 8, 16):
            x_p = torch.randn((m_pad, _Q4S_H), dtype=torch.float16, device=dev).contiguous()
            pad_all = torch.ones((m_pad,), dtype=torch.bool, device=dev)
            if m_pad <= MAX_FUSED_TOKENS:
                out_p = ep4_gguf_moe_fused_cuda(
                    x_p, gate_w,
                    ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
                    ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
                    0, _Q4S_E_LOCAL, is_padding=pad_all,
                )
            else:
                lg_p = torch.mm(x_p, gate_w.t(), out_dtype=torch.float32)
                ids_p, rw_p, _, perm_p, gids_p, goff_p, _ = select_and_route_ep4_cuda(
                    lg_p, 0, _Q4S_E_LOCAL, is_padding=pad_all
                )
                out_p = run_gguf_experts_prefill_cuda(
                    x_p,
                    ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
                    ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
                    ids_p, rw_p, precomputed_route=(perm_p, gids_p, goff_p), combine=True,
                )
            assert float(out_p.abs().max().item()) == 0.0, f"{qname} non-zero on all-padded M={m_pad}"
        if verbose:
            print(f"  [PASS] {qname} D_local == 0 / all-padded exact-zero fast exit verified")

        # 3e. CUDA graph capture + replay bit-exactness for M in (1, 8, 16, 64).
        for m_cg in (1, 8, 16, 64):
            x_cg = (torch.randn((m_cg, _Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
            eager_out = ranks[0](x_cg, gate_w).clone()
            torch.cuda.synchronize(dev)

            g = torch.cuda.CUDAGraph()
            static_x = x_cg.clone()
            with torch.cuda.graph(g):
                static_out = ranks[0](static_x, gate_w)
            static_out.zero_()
            g.replay()
            torch.cuda.synchronize(dev)
            assert torch.equal(static_out, eager_out), (
                f"{qname} CUDA graph replay mismatch at M={m_cg}: "
                f"max_err={(static_out.float() - eager_out.float()).abs().max().item()}"
            )
        if verbose:
            print(f"  [PASS] {qname} CUDA graph capture & replay bit-exact for M in (1, 8, 16, 64)")

        all_metrics[qname] = q_metrics

        # 4. V100 Microbenchmarks (HMMA vs Mode 5 cuBLAS + fused M<=8 with/without shared_expert).
        if run_bench:
            bench_rows: dict[int, dict[str, float]] = {}
            bytes_per_exp = (
                (_Q4S_N13 * _Q4S_H + _Q4S_H * _Q4S_I) * (34.0 / 32.0)
                if qtype == QTYPE_Q8_0
                else (_Q4S_N13 * _Q4S_H + _Q4S_H * _Q4S_I) * (210.0 / 256.0)
            )
            flops_per_route = 2.0 * (_Q4S_N13 * _Q4S_H + _Q4S_H * _Q4S_I)  # 6.291M FLOPs/route

            def _time_us(fn: Any, warmup: int = 10, iters: int = 40) -> float:
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize(dev)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(iters):
                    fn()
                ev1.record()
                torch.cuda.synchronize(dev)
                return float(ev0.elapsed_time(ev1)) * 1000.0 / iters

            if verbose:
                print(f"  --- {qname} V100 Microbenchmarks (rank 0, E_local=64, H=2048, I=512) ---")
            for m_b in (1, 2, 4, 8, 16, 64, 256, 512, 2048):
                x_b = (torch.randn((m_b, _Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
                lg_b = torch.mm(x_b, gate_w.t(), out_dtype=torch.float32)
                ids_b, rw_b, _, perm_b, gids_b, goff_b, lc_b = select_and_route_ep4_cuda(
                    lg_b, 0, _Q4S_E_LOCAL
                )
                n_active_e = int((lc_b > 0).sum().item())
                n_routes_loc = int(lc_b.sum().item())
                total_bytes = n_active_e * bytes_per_exp + _Q4S_E * _Q4S_H * 2.0
                total_flops = n_routes_loc * flops_per_route

                if m_b <= MAX_FUSED_TOKENS:
                    us_routed = _time_us(
                        lambda: ep4_gguf_moe_fused_cuda(
                            x_b, gate_w,
                            ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
                            ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
                            0, _Q4S_E_LOCAL,
                        )
                    )
                    us_sh_q8 = _time_us(
                        lambda: ep4_gguf_moe_fused_cuda(
                            x_b, gate_w,
                            ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
                            ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
                            0, _Q4S_E_LOCAL,
                            sh_mode=SH_MODE_Q8_0, sh_gu_w=sh_gu_q8_q, sh_gu_d=sh_gu_q8_d,
                            sh_dn_w=sh_dn_q8_q, sh_dn_d=sh_dn_q8_d, sh_gt_w=sh_gt_w,
                        )
                    )
                    us_sh_fp16 = _time_us(
                        lambda: ep4_gguf_moe_fused_cuda(
                            x_b, gate_w,
                            ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
                            ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
                            0, _Q4S_E_LOCAL,
                            sh_mode=SH_MODE_FP16, sh_gu_w=sh_gu_fp16, sh_dn_w=sh_dn_fp16, sh_gt_w=sh_gt_w,
                        )
                    )
                    gbs = total_bytes / (us_routed * 1e-6) / 1e9
                    bench_rows[m_b] = {
                        "us": us_routed,
                        "us_sh_q8": us_sh_q8,
                        "us_sh_fp16": us_sh_fp16,
                        "gbs": gbs,
                        "d_local": float(n_active_e),
                        "routes": float(n_routes_loc),
                    }
                    if verbose:
                        print(
                            f"    M={m_b:4d} (D={n_active_e:2d}, R={n_routes_loc:2d}): "
                            f"routed={us_routed:7.1f} us ({gbs:5.1f} GB/s) | "
                            f"+sh_q8={us_sh_q8:7.1f} us | +sh_fp16={us_sh_fp16:7.1f} us"
                        )
                else:
                    iters = 25 if m_b <= 512 else 10
                    us_hmma = _time_us(
                        lambda: run_gguf_experts_prefill_cuda(
                            x_b,
                            ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
                            ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
                            ids_b, rw_b, precomputed_route=(perm_b, gids_b, goff_b), combine=True, mode=0,
                        ),
                        warmup=5, iters=iters,
                    )
                    us_e2e = _time_us(lambda: ranks[0](x_b, gate_w), warmup=5, iters=iters)
                    us_m5 = _time_us(
                        lambda: run_gguf_experts_prefill_cuda(
                            x_b,
                            ranks[0].w13_qtype, ranks[0].w13_p0, ranks[0].w13_p1, ranks[0].w13_p2, ranks[0].w13_d,
                            ranks[0].w2_qtype, ranks[0].w2_p0, ranks[0].w2_p1, ranks[0].w2_p2, ranks[0].w2_d,
                            ids_b, rw_b, precomputed_route=(perm_b, gids_b, goff_b), combine=True, mode=5,
                        ),
                        warmup=3, iters=max(5, iters // 2),
                    )
                    gbs = total_bytes / (us_hmma * 1e-6) / 1e9
                    tflops = total_flops / (us_hmma * 1e-6) / 1e12
                    tflops_m5 = total_flops / (us_m5 * 1e-6) / 1e12
                    bench_rows[m_b] = {
                        "us_e2e": us_e2e,
                        "us_hmma": us_hmma,
                        "us_mode5": us_m5,
                        "gbs": gbs,
                        "tflops_hmma": tflops,
                        "tflops_mode5": tflops_m5,
                    }
                    if verbose:
                        print(
                            f"    M={m_b:4d} (D={n_active_e:2d}, R={n_routes_loc:4d}): "
                            f"e2e={us_e2e:7.1f} us | hmma={us_hmma:7.1f} us "
                            f"({gbs:5.1f} GB/s, {tflops:5.2f} TF) | "
                            f"mode5_cublas={us_m5:7.1f} us ({tflops_m5:5.2f} TF)"
                        )
            all_bench[qname] = bench_rows

        # Free per-qtype allocations before next qtype.
        del ranks, w13_ref_f32, w2_ref_f32
        torch.cuda.empty_cache()

    return {
        "fused_kernel_info": fused_infos,
        "prefill_kernel_info": prefill_infos,
        "parity": all_metrics,
        "bench": all_bench,
    }
