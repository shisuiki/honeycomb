# SPDX-License-Identifier: Apache-2.0
"""Volta (sm_70) Hybrid TP4-Attention + EP4-MoE NVFP4 engine for Qwen4-35B-A3B-NVFP4 (Q4S).

Replaces 1Cat-vLLM's default TP4 skinny (`I_local=128`, 256 replicated experts) NVFP4 MoE on
Q4S layers 0..39 with exact native EP4 (`E_local=64` local experts per TP rank at FULL width
`I=512`, `H=2048`, `top_k=8`, stacked `[gate_0..511, up_0..511]`):

  - **M <= 8** (`csrc/q4s_ep4_moe_fused.cu`): 1-launch persistent 80-CTA x 1024-thread kernel
    fusing router GEMV + exact FP32 softmax top-8 renormalize + EP4 local filter + stacked
    W13/SwiGLU + W2 + slot-order token sum (zero host sync, zero memset, zero register spills,
    100% CUDA-graph safe).
  - **M = 9..64 & prefill M = 65..4096** (`csrc/q4s_ep4_route.cu` + `csrc/q4s_ep4_prefill.cu`):
    cuBLAS FP32 router logits -> fused zero-sync softmax top-8 EP4 bucket sort -> exact native
    Volta HMMA.884 NVFP4 MoE (`BM=8/16/32/64`, stacked `[gate, up]` fused FP32 SwiGLU, zero
    `y13` HBM buffer, zero host sync, 100% CUDA-graph safe).
  - **Single AllReduce composition**: computes `local_routed + shared_expert(x)` (where
    `Qwen3NextMLP` with `reduce_results=False` and `expert_gate=self.shared_expert_gate`
    already applies `sigmoid(shared_expert_gate(x))` and respects any quant method on
    `shared_expert`) followed by ONE `tensor_model_parallel_all_reduce` (zero extra All-to-Alls).
  - **MTP isolation**: strictly activates only on NVFP4 MoE layers (`layers.0..39.mlp` with
    `E=256, H=2048, I=512, top_k=8, tp_size=4`); leaves layer 40 / MTP BF16 MoE untouched.

Opt out with `Q4S_EP4=0` (default ON when `tp_size == 4` on SM70).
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

    log = init_logger("vllm.q4sfuse.ep4_moe")
except Exception:
    log = logging.getLogger("q4sfuse.ep4_moe")

# ---------------------------------------------------------------------------
# Constants & global state
# ---------------------------------------------------------------------------

_Q4S_E = 256
_Q4S_E_LOCAL = 64
_Q4S_TOPK = 8
_Q4S_H = 2048
_Q4S_I = 512
_Q4S_N13 = 2 * _Q4S_I  # 1024 (stacked [gate_0..511, up_0..511])
_Q4S_TP = 4
_Q4S_GROUP_SIZE = 16
MAX_FUSED_TOKENS = 8
_MIN_FUSED_SMS = 80

_EXT_FUSED_NAME = "q4s_ep4_moe_fused"
_EXT_ROUTE_NAME = "q4s_ep4_route"
_EXT_PREFILL_NAME = "q4s_ep4_prefill"

_EXT_CACHE: dict[str, ModuleType] = {}
_DEVICE_SM70: dict[int, bool] = {}
_DEVICE_FUSED_OK: dict[int, bool] = {}

# Per-device persistent scratch buffers (zero allocs during CUDA graph capture):
#   fused:   (logits [8, 256] fp32, act [64, 512] fp16, counters [2] int32)
#   route:   {"counts": [64], "base": [64], "meta": [2], "rank": [S]}
#   prefill: {"w_buf0", "tile_desc", "tile_count", "inter_buf", "y2_buf", "inv_perm", "counts", "base"}
_FUSED_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ROUTE_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}
_PREFILL_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}

_INSTALLED = False
_CUSTOM_OP_REGISTERED = False


def is_ep4_enabled() -> bool:
    return (os.environ.get("Q4S_EP4", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def is_ep4_moe_fused_enabled() -> bool:
    return (os.environ.get("Q4S_EP4_FUSED", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def is_ep4_skinny_prefill_enabled() -> bool:
    return (os.environ.get("Q4S_EP4_SKINNY_PREFILL", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _prealloc_tokens() -> int:
    return max(64, int(os.environ.get("Q4S_EP4_PREALLOC_TOKENS", "512")))


def _chunk_cap() -> int:
    return max(256, int(os.environ.get("Q4S_EP4_CHUNK_CAP", "2048")))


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
        raise FileNotFoundError(f"q4sfuse.ep4_moe: CUDA source not found: {csrc}")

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
            # Re-check under lock so concurrent TP4/EP4 spawn ranks compile at most once.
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


def load_ep4_moe_fused_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return _load_cuda_ext(
        _EXT_FUSED_NAME, "q4s_ep4_moe_fused.cu", verbose=verbose, force_rebuild=force_rebuild
    )


def load_ep4_route_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return _load_cuda_ext(
        _EXT_ROUTE_NAME, "q4s_ep4_route.cu", verbose=verbose, force_rebuild=force_rebuild
    )


def load_ep4_prefill_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    return _load_cuda_ext(
        _EXT_PREFILL_NAME, "q4s_ep4_prefill.cu", verbose=verbose, force_rebuild=force_rebuild
    )


# ---------------------------------------------------------------------------
# Device helpers & QPN prepacking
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


def _as_u8(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.uint8:
        t = t.view(torch.uint8)
    return t.contiguous()


def _qpn_prepack(
    codes: torch.Tensor, scales: torch.Tensor, scale_group: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute one weight matrix into Volta mma.m8n8k4 QPN fragment order.

    Uses 1Cat-vLLM's `skinny_sm70_moe.qpn_prepack` when available, with a bit-identical
    fallback for standalone testing.
    """
    try:
        from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import qpn_prepack

        return qpn_prepack(codes, scales, scale_group)
    except Exception:
        pass

    n, k2 = codes.shape
    k = k2 * 2
    if n % 32 or k % 64 or k % scale_group:
        raise ValueError(f"QPN prepack needs N % 32 == 0 and K % 64 == 0, got N={n} K={k}")
    dev = codes.device
    tiles, groups = n // 32, k // scale_group
    lane = torch.arange(32, device=dev)
    col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) > 0).long() * 4
    korder = torch.tensor(
        [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15], device=dev
    )
    nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).view(n, k)
    cgroups = k // 16
    g = torch.arange(groups, device=dev)
    cg = torch.arange(cgroups, device=dev)
    kidx = cg.view(cgroups, 1) * 16 + korder.view(1, 16)
    qc = torch.empty(tiles, cgroups, 32, 8, dtype=torch.uint8, device=dev)
    qs = torch.empty(tiles, groups, 32, dtype=torch.uint8, device=dev)
    chunk = max(1, 36864 // max(groups, cgroups))
    for t0 in range(0, tiles, chunk):
        t1 = min(t0 + chunk, tiles)
        tt = t1 - t0
        ncol = torch.arange(t0, t1, device=dev).view(tt, 1) * 32 + col.view(1, 32)
        nb = nib[
            ncol.view(tt, 1, 32, 1).expand(tt, cgroups, 32, 16),
            kidx.view(1, cgroups, 1, 16).expand(tt, cgroups, 32, 16),
        ]
        qc[t0:t1] = nb[..., 0::2] | (nb[..., 1::2] << 4)
        qs[t0:t1] = scales[
            ncol.view(tt, 1, 32).expand(tt, groups, 32),
            g.view(1, groups, 1).expand(tt, groups, 32),
        ]
    return qc.view(-1).contiguous(), qs.view(-1).contiguous()


# ---------------------------------------------------------------------------
# Per-device scratch management (CUDA-graph safe after preallocation)
# ---------------------------------------------------------------------------


def _get_fused_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, idx = _device_index(device)
    buf = _FUSED_SCRATCH.get(idx)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "q4s_ep4_moe_fused scratch buffer was not pre-allocated before CUDA graph capture; "
                "call preallocate_ep4_moe_fused_scratch(device) first."
            )
        logits = torch.empty((MAX_FUSED_TOKENS * (_Q4S_E + 1),), dtype=torch.float32, device=dev)
        act = torch.empty(
            (MAX_FUSED_TOKENS * _Q4S_TOPK * _Q4S_I + MAX_FUSED_TOKENS * 128,),
            dtype=torch.float16,
            device=dev,
        )
        counters = torch.zeros((2,), dtype=torch.int32, device=dev)
        buf = (logits, act, counters)
        _FUSED_SCRATCH[idx] = buf
    return buf


def preallocate_ep4_moe_fused_scratch(device: torch.device | str | int | None = None) -> None:
    dev, idx = _device_index(device)
    _get_fused_scratch(dev)
    if _is_fused_device_supported(dev):
        ext = load_ep4_moe_fused_ext()
        ext.init_q4s_ep4_moe_fused(idx)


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
                "CUDA graph capture; increase Q4S_EP4_PREALLOC_TOKENS."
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
                "q4s_ep4_prefill scratch was not pre-allocated before CUDA graph capture; "
                "call preallocate_ep4_prefill_scratch(device) first."
            )
        entry = {}
        _PREFILL_SCRATCH[idx] = entry

    def _ensure(key: str, need: int, dtype: torch.dtype, zero: bool = False) -> torch.Tensor:
        buf = entry.get(key)
        if buf is None or buf.numel() < need:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"q4s_ep4_prefill scratch {key!r} too small ({0 if buf is None else buf.numel()} < {need}) "
                    "during CUDA graph capture; increase Q4S_EP4_PREALLOC_TOKENS."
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
    need_inv = num_slots if (mode != 5 and combine) else 1
    inv_perm = _ensure("inv_perm", need_inv, torch.int32)
    need_e = max(e_local, _Q4S_E_LOCAL)
    counts = _ensure("counts", need_e, torch.int32, zero=True)
    base = _ensure("base", need_e, torch.int32)
    return wb0, tile_desc, tile_count, inter_buf, y2_buf, inv_perm, counts, base


def preallocate_ep4_prefill_scratch(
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


def ep4_moe_fused_kernel_info(device: torch.device | str | int | None = None) -> dict[str, int]:
    """Return kernel register count, static/dynamic SMEM bytes, local spill bytes, and occupancy."""
    _, idx = _device_index(device)
    ext = load_ep4_moe_fused_ext()
    regs, static_smem, local_bytes, max_dyn, occ, req_dyn, max_routes = (
        ext.q4s_ep4_moe_fused_kernel_info(idx)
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


def is_ep4_moe_fused_eligible(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    w2_qpn: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
) -> bool:
    if not is_ep4_moe_fused_enabled():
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
        and tuple(w13_qpn.shape) == (_Q4S_E_LOCAL, _Q4S_N13, _Q4S_H // 2)
        and tuple(w2_qpn.shape) == (_Q4S_E_LOCAL, _Q4S_H, _Q4S_I // 2)
        and expert_lo >= 0
        and expert_hi <= _Q4S_E
        and (expert_hi - expert_lo) == _Q4S_E_LOCAL
    )


def ep4_nvfp4_moe_fused_cuda(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    is_padding: torch.Tensor | None = None,
    *,
    sh_gu_w: torch.Tensor | None = None,
    sh_dn_w: torch.Tensor | None = None,
    sh_gt_w: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run 1-launch persistent Volta sm_70 Q4S EP=4 NVFP4 MoE (+ optional fused shared_expert) for `M <= 8`."""
    m = int(x.shape[0])
    if out is None:
        out = torch.empty((m, _Q4S_H), dtype=torch.float16, device=x.device)
    if m == 0:
        return out

    ext = load_ep4_moe_fused_ext()
    logits, act, counters = _get_fused_scratch(x.device)
    pad = is_padding.contiguous() if is_padding is not None else None

    ext.ep4_nvfp4_moe_fused_sm70(
        x.contiguous(),
        gate_weight.contiguous(),
        pad,
        _as_u8(w13_qpn),
        _as_u8(s13_qpn),
        g13_t.contiguous(),
        _as_u8(w2_qpn),
        _as_u8(s2_qpn),
        g2_t.contiguous(),
        sh_gu_w.contiguous() if sh_gu_w is not None else None,
        sh_dn_w.contiguous() if sh_dn_w is not None else None,
        sh_gt_w.contiguous() if sh_gt_w is not None else None,
        logits,
        act,
        counters,
        out,
        int(expert_lo),
        int(expert_hi),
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
    """Fused FP32 softmax + top-k + renormalize + zero-sync EP=4 bucket sort.

    Returns `(ids [T, topk], route_weights [S], src2dst [S], perm [S], gids [max_g],
    goff [max_g + 1], local_counts [E_local] or None)`.
    """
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

    need_rank = not (tokens <= 16 and topk == 8)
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


def nvfp4_qpn_dequant_expert(
    w_qpn: torch.Tensor,
    s_qpn: torch.Tensor,
    g_t: torch.Tensor,
    expert_idx: int,
    out: torch.Tensor | None = None,
    *,
    use_direct: bool = False,
) -> torch.Tensor:
    """Bit-exact dequantization of one QPN-prepacked NVFP4 expert -> `[N, K]` FP16."""
    ext = load_ep4_prefill_ext()
    n, k = int(w_qpn.shape[1]), int(w_qpn.shape[2]) * 2
    if out is None:
        out = torch.empty((n, k), dtype=torch.float16, device=w_qpn.device)
    ext.q4s_nvfp4_qpn_dequant_expert(
        _as_u8(w_qpn),
        _as_u8(s_qpn),
        g_t.contiguous(),
        int(expert_idx),
        out,
        bool(use_direct),
    )
    return out


def run_nvfp4_experts_prefill_cuda(
    x: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    precomputed_route: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    combine: bool = True,
    mode: int | None = None,
    use_direct_dequant: bool = False,
    shared_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact native Volta sm_70 HMMA.884 Q4S EP=4 NVFP4 MoE for `M = 1..4096`."""
    ext = load_ep4_prefill_ext()
    num_tokens, hidden = int(x.shape[0]), int(x.shape[1])
    topk = int(ids.shape[1])
    num_local = int(g2_t.numel())
    n13 = int(w13_qpn.shape[1])
    inter = n13 // 2

    out_shape = (num_tokens, hidden) if combine else (num_tokens * topk, hidden)
    out = torch.empty(out_shape, dtype=torch.float16, device=x.device)
    if num_tokens == 0:
        return out

    exec_mode = 0 if mode is None else int(mode)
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
        ext.q4s_nvfp4_route_from_ids(
            ids.contiguous(), perm, gids, goff, counts, base, rank_buf, num_local
        )

    sh_c = (
        (shared_out if shared_out.is_contiguous() else shared_out.contiguous())
        if (combine and shared_out is not None)
        else None
    )
    ext.q4s_ep4_prefill_moe_forward(
        x.contiguous(),
        _as_u8(w13_qpn),
        _as_u8(s13_qpn),
        g13_t.contiguous(),
        _as_u8(w2_qpn),
        _as_u8(s2_qpn),
        g2_t.contiguous(),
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
        topk,
        bool(combine),
        exec_mode,
        bool(use_direct_dequant),
        sh_c,
    )
    return out


# ---------------------------------------------------------------------------
# TorchDynamo-safe custom op: torch.ops.vllm.q4s_ep4_nvfp4_moe
# ---------------------------------------------------------------------------


def _run_q4s_ep4_chunk(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
    is_padding: torch.Tensor | None,
    shared_out: torch.Tensor | None = None,
) -> torch.Tensor:
    if shared_out is None and is_ep4_moe_fused_eligible(x, gate_weight, w13_qpn, w2_qpn, expert_lo, expert_hi):
        return ep4_nvfp4_moe_fused_cuda(
            x,
            gate_weight,
            w13_qpn,
            s13_qpn,
            g13_t,
            w2_qpn,
            s2_qpn,
            g2_t,
            expert_lo,
            expert_hi,
            is_padding=is_padding,
        )
    if x.dtype == gate_weight.dtype == torch.float16:
        logits = torch.mm(x, gate_weight.t(), out_dtype=torch.float32)
    else:
        logits = torch.mm(x.float(), gate_weight.float().t())
    ids, route_weights, _src2dst, perm, gids, goff, _lc = select_and_route_ep4_cuda(
        logits,
        expert_lo,
        expert_hi,
        topk=_Q4S_TOPK,
        is_padding=is_padding,
        return_local_counts=False,
    )
    return run_nvfp4_experts_prefill_cuda(
        x,
        w13_qpn,
        s13_qpn,
        g13_t,
        w2_qpn,
        s2_qpn,
        g2_t,
        ids,
        route_weights,
        precomputed_route=(perm, gids, goff),
        combine=True,
        shared_out=shared_out,
    )


def _q4s_ep4_nvfp4_moe_impl(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
) -> torch.Tensor:
    x = x.contiguous()
    num_tokens = int(x.shape[0])
    if num_tokens == 0:
        return x.new_empty(x.shape)

    is_padding: torch.Tensor | None = None
    try:
        import vllm.envs as envs
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if getattr(envs, "VLLM_MOE_SKIP_PADDING", False) and is_forward_context_available():
            is_padding = getattr(get_forward_context(), "is_padding", None)
    except Exception:
        pass

    cap = _chunk_cap()
    if num_tokens <= cap:
        return _run_q4s_ep4_chunk(
            x,
            gate_weight,
            w13_qpn,
            s13_qpn,
            g13_t,
            w2_qpn,
            s2_qpn,
            g2_t,
            expert_lo,
            expert_hi,
            is_padding,
        )

    out = torch.empty_like(x)
    for t0 in range(0, num_tokens, cap):
        t1 = min(t0 + cap, num_tokens)
        pad_c = None if is_padding is None else is_padding[t0:t1]
        out[t0:t1] = _run_q4s_ep4_chunk(
            x[t0:t1].contiguous(),
            gate_weight,
            w13_qpn,
            s13_qpn,
            g13_t,
            w2_qpn,
            s2_qpn,
            g2_t,
            expert_lo,
            expert_hi,
            pad_c,
        )
    return out


def _q4s_ep4_nvfp4_moe_fake(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    w13_qpn: torch.Tensor,
    s13_qpn: torch.Tensor,
    g13_t: torch.Tensor,
    w2_qpn: torch.Tensor,
    s2_qpn: torch.Tensor,
    g2_t: torch.Tensor,
    expert_lo: int,
    expert_hi: int,
) -> torch.Tensor:
    del gate_weight, w13_qpn, s13_qpn, g13_t, w2_qpn, s2_qpn, g2_t, expert_lo, expert_hi
    return x.new_empty(x.shape)


_EP4_BLOCKS: dict[str, Any] = {}


def _extract_fused_shared_weights(
    block: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return `(sh_gu_w [256, 2048], sh_dn_w [2048, 128], sh_gt_w [1, 2048])` if FP16 fusable."""
    if (os.environ.get("Q4S_EP4_FUSE_SHARED", "1") or "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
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
    gu_w = getattr(gu_proj, "weight", None)
    dn_w = getattr(dn_proj, "weight", None)
    gt_w = getattr(gt, "weight", None)
    if not (
        isinstance(gu_w, torch.Tensor)
        and isinstance(dn_w, torch.Tensor)
        and isinstance(gt_w, torch.Tensor)
        and gu_w.is_cuda
        and gu_w.dtype == dn_w.dtype == gt_w.dtype == torch.float16
        and tuple(gu_w.shape) == (256, _Q4S_H)
        and tuple(dn_w.shape) == (_Q4S_H, 128)
        and tuple(gt_w.shape) == (1, _Q4S_H)
    ):
        return None
    return gu_w, dn_w, gt_w


def _q4s_ep4_moe_block_fused_impl(
    x: torch.Tensor,
    block_key: str,
) -> torch.Tensor:
    """Dynamo-opaque decode EP4 MoE + shared_expert single-tensor partial for v1.6.0 LL HCX combine.

    For `M <= 8`, fuses router + top-8 + EP4 NVFP4 W13/SwiGLU/W2 + FP16 shared_expert
    (`gate_up` + `SwiGLU` + `down_proj` * `sigmoid(shared_gate)`) into ONE persistent 80-CTA launch,
    returning a single `[M, 2048]` partial so `allreduce_combine_norm` reads half the HBM traffic.
    """
    block = _EP4_BLOCKS[block_key]
    x_c = x if x.is_contiguous() else x.contiguous()
    m = int(x_c.shape[0])
    if m == 0:
        return x_c.new_empty(x_c.shape)

    experts = block.experts
    sh_weights = _extract_fused_shared_weights(block)
    if (
        sh_weights is not None
        and is_ep4_moe_fused_eligible(
            x_c,
            block.gate.weight,
            experts.w13_weight,
            experts.w2_weight,
            experts.expert_lo,
            experts.expert_hi,
        )
    ):
        is_padding: torch.Tensor | None = None
        try:
            import vllm.envs as envs
            from vllm.forward_context import get_forward_context, is_forward_context_available

            if getattr(envs, "VLLM_MOE_SKIP_PADDING", False) and is_forward_context_available():
                is_padding = getattr(get_forward_context(), "is_padding", None)
        except Exception:
            pass
        sh_gu_w, sh_dn_w, sh_gt_w = sh_weights
        return ep4_nvfp4_moe_fused_cuda(
            x_c,
            block.gate.weight,
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w13_weight_scale_2,
            experts.w2_weight,
            experts.w2_weight_scale,
            experts.w2_weight_scale_2,
            experts.expert_lo,
            experts.expert_hi,
            is_padding=is_padding,
            sh_gu_w=sh_gu_w,
            sh_dn_w=sh_dn_w,
            sh_gt_w=sh_gt_w,
        )

    # Fuse `+ shared_out` straight inside k_combine_from_sorted for M >= 9 (eliminates 40 add launches + HBM passes!).
    if block.shared_expert is not None and m > MAX_FUSED_TOKENS and m <= _chunk_cap() and x_c.dtype == torch.float16:
        sh_out = block.shared_expert(x_c)
        is_pad: torch.Tensor | None = None
        try:
            import vllm.envs as envs
            from vllm.forward_context import get_forward_context, is_forward_context_available

            if getattr(envs, "VLLM_MOE_SKIP_PADDING", False) and is_forward_context_available():
                is_pad = getattr(get_forward_context(), "is_padding", None)
        except Exception:
            pass
        combined = _run_q4s_ep4_chunk(
            x_c,
            block.gate.weight,
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w13_weight_scale_2,
            experts.w2_weight,
            experts.w2_weight_scale,
            experts.w2_weight_scale_2,
            experts.expert_lo,
            experts.expert_hi,
            is_pad,
            shared_out=sh_out,
        )
    else:
        routed_partial = experts(x_c, block.gate.weight)
        combined = (
            routed_partial + block.shared_expert(x_c)
            if block.shared_expert is not None
            else routed_partial
        )
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.models.qwen4_exp.nvidia.sm70_hcx import (
        HCX_BATCH_M,
        can_defer_ll_allreduce,
        hc_prefill_sequence_parallel_active,
    )

    if (
        0 < m <= HCX_BATCH_M
        or hc_prefill_sequence_parallel_active()
        or can_defer_ll_allreduce(m)
    ):
        return combined
    return tensor_model_parallel_all_reduce(combined)


def _q4s_ep4_moe_block_fused_fake(
    x: torch.Tensor,
    block_key: str,
) -> torch.Tensor:
    del block_key
    return torch.empty_like(x)


def _q4s_ep4_moe_block_pair_impl(
    x: torch.Tensor,
    block_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamo-opaque decode EP4 MoE + shared_expert partial pair for v1.6.0 LL HCX combine."""
    block = _EP4_BLOCKS[block_key]
    routed_partial = block.experts(x, block.gate.weight)
    shared_partial = block.shared_expert(x)
    return routed_partial, shared_partial


def _q4s_ep4_moe_block_pair_fake(
    x: torch.Tensor,
    block_key: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_key
    return torch.empty_like(x), torch.empty_like(x)


def _run_ep4_skinny_prefill_block(
    x: torch.Tensor,
    block: Any,
    *,
    allow_rs_ipc: bool,
) -> tuple[torch.Tensor, bool] | None:
    """Fast SM70 prefill EP4 MoE via v1.6.0 `skinny_moe_qpn_prefill_sm70` + direct-to-RS-IPC.

    Reuses `Q4SEp4Sm70Experts`'s bit-identical QPN-prepacked local expert weights (`E_local=64`,
    `I=512`), overlaps `shared_expert` with deferred HC AllGather, fuses `shared*sigmoid(gate) +
    routed` in the W2 epilogue, and writes directly into `hc_prefill_peer`'s RS IPC buffer with
    `scale_0125=True` when HC sequence-parallel prefill is active.
    """
    rows = int(x.shape[0])
    # Microbenchmarked crossover on Volta sm_70 (E_local=64, I=512):
    #   M = 9..447:   q4s_ep4_prefill.cu (BM=8/16) is faster than skinny_EP4 (BM=64).
    #   M >= 448:     skinny_moe_qpn_prefill_sm70 + fused shared + direct-to-RS-IPC wins up to 1.48x.
    min_rows = int(os.environ.get("Q4S_EP4_SKINNY_PREFILL_MIN_M", "448"))
    if (
        not is_ep4_skinny_prefill_enabled()
        or rows < min_rows
        or x.dtype != torch.float16
        or x.ndim != 2
        or int(x.shape[1]) != _Q4S_H
        or not hasattr(torch.ops._C, "skinny_moe_qpn_prefill_sm70")
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
        _SKINNY_PREFILL_MAX_CHUNK,
        _get_skinny_prefill_ws,
    )

    x_c = x if x.is_contiguous() else x.contiguous()
    dev = x_c.device
    dev_idx = dev.index or 0

    # 1. Run shared_expert FIRST without waiting for HC AG peers so v1.6.0's
    #    `_fn_shared_expert_prefill` overlaps its local-row GEMM with NVLink AG and defers
    #    the sigmoid gate multiply into skinny_moe_qpn_prefill_sm70's W2 epilogue.
    sh: torch.Tensor | None = None
    pending_gl: torch.Tensor | None = None
    shared_mlp = block.shared_expert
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

                    pending_gl = pop_pending_shared_gate_logits(dev_idx, int(down_w.data_ptr()))
                    if pending_gl is not None and not pending_gl.is_contiguous():
                        pending_gl = pending_gl.contiguous()
                except Exception:
                    pending_gl = None

    # 2. Ensure HC AG peers are ready (instant no-op if shared_expert already waited), then
    #    compute FP32 softmax + top-8 + renormalize + EP4 local ID mask (-1 for remote experts).
    try:
        from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

        wait_hc_ag_peers_if_needed(x_c)
    except Exception:
        pass

    logits = F.linear(x_c, block.gate.weight)
    tw = torch.empty((rows, _Q4S_TOPK), dtype=torch.float32, device=dev)
    tids = torch.empty((rows, _Q4S_TOPK), dtype=torch.int32, device=dev)
    tei = torch.empty((rows, _Q4S_TOPK), dtype=torch.int32, device=dev)
    ops.topk_softmax(tw, tids, tei, logits, renormalize=True)

    experts = block.experts
    lo = int(experts.expert_lo)
    hi = int(experts.expert_hi)
    local_ids = torch.where((tids >= lo) & (tids < hi), tids - lo, -1).to(torch.int32)

    try:
        import vllm.envs as envs
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if getattr(envs, "VLLM_MOE_SKIP_PADDING", False) and is_forward_context_available():
            is_padding = getattr(get_forward_context(), "is_padding", None)
            if is_padding is not None and int(is_padding.shape[0]) >= rows:
                local_ids = torch.where(is_padding[:rows].unsqueeze(1), -1, local_ids)
    except Exception:
        pass

    w1_u8 = _as_u8(experts.w13_weight)
    s1_u8 = _as_u8(experts.w13_weight_scale)
    g1_t = experts.w13_weight_scale_2.contiguous()
    w2_u8 = _as_u8(experts.w2_weight)
    s2_u8 = _as_u8(experts.w2_weight_scale)
    g2_t = experts.w2_weight_scale_2.contiguous()
    e_local = int(experts.num_experts)

    def _run_chunks(dst: torch.Tensor, padded_end: int, scale_0125: bool) -> None:
        chunk_max = int(_SKINNY_PREFILL_MAX_CHUNK)
        for start in range(0, rows, chunk_max):
            end = min(start + chunk_max, rows)
            n_c = end - start
            out_end = padded_end if end == rows else end
            ws = _get_skinny_prefill_ws(dev, n_c, n_c * _Q4S_TOPK, e_local, _Q4S_I, _Q4S_H)
            ws_act = ws["act_flat"][: n_c * _Q4S_TOPK * _Q4S_I].view(n_c * _Q4S_TOPK, _Q4S_I)
            torch.ops._C.skinny_moe_qpn_prefill_sm70(
                dst[start:out_end],
                x_c[start:end],
                local_ids[start:end].contiguous(),
                tw[start:end].contiguous(),
                w1_u8,
                s1_u8,
                g1_t,
                w2_u8,
                s2_u8,
                g2_t,
                ws["counts"],
                ws["offsets"],
                ws["cursors"],
                ws["sorted_tok"],
                ws["sorted_wt"],
                ws["tile_exp"],
                ws["tile_start"],
                ws["tile_count"],
                ws["num_tiles"],
                ws_act,
                ws["accum_f32"],
                0,
                sh[start:end] if sh is not None else None,
                pending_gl[start:end] if pending_gl is not None else None,
                bool(scale_0125),
            )

    # 3. Case A: TP4 HC sequence-parallel direct-to-RS-IPC zero-copy prestaging!
    if allow_rs_ipc and rows >= 320 and getattr(experts, "_hc_prefill_peer_consumer", False):
        try:
            from vllm.models.qwen4_exp.nvidia.sm70_hcx import hc_prefill_sequence_parallel_active
            from vllm.runtime_resources import current_runtime_resources

            if hc_prefill_sequence_parallel_active():
                resources = current_runtime_resources()
                owner = resources.get("hc_prefill_peer") if resources is not None else None
                if owner is not None and getattr(owner, "p2p_enabled", False):
                    padded_rows = ((rows + 3) // 4) * 4
                    ipc_view = owner.get_next_rs_view(padded_rows)
                    if ipc_view is not None:
                        _run_chunks(ipc_view, padded_rows, scale_0125=True)
                        out = ipc_view[:rows]
                        owner.mark_rs_prestaged(
                            int(out.data_ptr()),
                            0,
                            True,
                            int(ipc_view.data_ptr()),
                            False,
                        )
                        log.info_once(
                            "q4sfuse.ep4_moe: SM70 EP4 skinny prefill MoE direct-to-RS-IPC "
                            "(E_local=64, I=512, fused shared*sigmoid(gate)+routed*0.125f) enabled."
                        )
                        return out, True
        except Exception as exc:
            log.debug("q4sfuse.ep4_moe: RS-IPC prefill path skipped (%s)", exc)

    # 4. Case B: Standard prefill buffer with fused shared*sigmoid(gate)+routed in W2 epilogue.
    out = torch.empty((rows, _Q4S_H), dtype=torch.float16, device=dev)
    _run_chunks(out, rows, scale_0125=False)
    return out, False


def _q4s_ep4_moe_block_prefill_impl(
    x: torch.Tensor,
    block_key: str,
) -> torch.Tensor:
    """Dynamo-opaque prefill/general EP4 MoE + shared_expert partial for v1.6.0 HCX/SP lanes."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.models.qwen4_exp.nvidia.sm70_hcx import (
        HCX_BATCH_M,
        can_defer_ll_allreduce,
        hc_prefill_sequence_parallel_active,
    )

    block = _EP4_BLOCKS[block_key]
    fast = _run_ep4_skinny_prefill_block(x, block, allow_rs_ipc=True)
    if fast is not None:
        out, prestaged = fast
        rows = int(out.shape[0])
        if (
            prestaged
            or 0 < rows <= HCX_BATCH_M
            or hc_prefill_sequence_parallel_active()
            or can_defer_ll_allreduce(rows)
        ):
            return out
        return tensor_model_parallel_all_reduce(out)

    try:
        from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

        wait_hc_ag_peers_if_needed(x)
    except Exception:
        pass
    x_c = x if x.is_contiguous() else x.contiguous()
    rows = int(x_c.shape[0])
    experts = block.experts
    if block.shared_expert is not None and rows > MAX_FUSED_TOKENS and rows <= _chunk_cap() and x_c.dtype == torch.float16:
        shared_partial = block.shared_expert(x_c)
        is_pad_pf: torch.Tensor | None = None
        try:
            import vllm.envs as envs
            from vllm.forward_context import get_forward_context, is_forward_context_available

            if getattr(envs, "VLLM_MOE_SKIP_PADDING", False) and is_forward_context_available():
                is_pad_pf = getattr(get_forward_context(), "is_padding", None)
        except Exception:
            pass
        combined = _run_q4s_ep4_chunk(
            x_c,
            block.gate.weight,
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w13_weight_scale_2,
            experts.w2_weight,
            experts.w2_weight_scale,
            experts.w2_weight_scale_2,
            experts.expert_lo,
            experts.expert_hi,
            is_pad_pf,
            shared_out=shared_partial,
        )
    else:
        routed_partial = experts(x_c, block.gate.weight)
        shared_partial = block.shared_expert(x_c) if block.shared_expert is not None else None
        combined = routed_partial if shared_partial is None else (routed_partial + shared_partial)
    if (
        0 < rows <= HCX_BATCH_M
        or hc_prefill_sequence_parallel_active()
        or can_defer_ll_allreduce(rows)
    ):
        return combined
    return tensor_model_parallel_all_reduce(combined)


def _q4s_ep4_moe_block_prefill_fake(
    x: torch.Tensor,
    block_key: str,
) -> torch.Tensor:
    del block_key
    return torch.empty_like(x)


def _ensure_custom_op() -> None:
    global _CUSTOM_OP_REGISTERED
    if _CUSTOM_OP_REGISTERED:
        return
    _CUSTOM_OP_REGISTERED = True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_nvfp4_moe")):
            direct_register_custom_op(
                op_name="q4s_ep4_nvfp4_moe",
                op_func=_q4s_ep4_nvfp4_moe_impl,
                fake_impl=_q4s_ep4_nvfp4_moe_fake,
            )
        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_moe_block_fused")):
            direct_register_custom_op(
                op_name="q4s_ep4_moe_block_fused",
                op_func=_q4s_ep4_moe_block_fused_impl,
                fake_impl=_q4s_ep4_moe_block_fused_fake,
            )
        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_moe_block_pair")):
            direct_register_custom_op(
                op_name="q4s_ep4_moe_block_pair",
                op_func=_q4s_ep4_moe_block_pair_impl,
                fake_impl=_q4s_ep4_moe_block_pair_fake,
            )
        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_moe_block_prefill")):
            direct_register_custom_op(
                op_name="q4s_ep4_moe_block_prefill",
                op_func=_q4s_ep4_moe_block_prefill_impl,
                fake_impl=_q4s_ep4_moe_block_prefill_fake,
            )
    except Exception:
        lib = torch.library.Library("vllm", "FRAGMENT")
        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_nvfp4_moe")):
            lib.define(
                "q4s_ep4_nvfp4_moe(Tensor x, Tensor gate_weight, Tensor w13_qpn, Tensor s13_qpn, "
                "Tensor g13_t, Tensor w2_qpn, Tensor s2_qpn, Tensor g2_t, "
                "int expert_lo, int expert_hi) -> Tensor"
            )
            lib.impl("q4s_ep4_nvfp4_moe", _q4s_ep4_nvfp4_moe_impl, "CUDA")
            lib.impl("q4s_ep4_nvfp4_moe", _q4s_ep4_nvfp4_moe_fake, "Meta")
        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_moe_block_fused")):
            lib.define("q4s_ep4_moe_block_fused(Tensor x, str block_key) -> Tensor")
            lib.impl("q4s_ep4_moe_block_fused", _q4s_ep4_moe_block_fused_impl, "CUDA")
            lib.impl("q4s_ep4_moe_block_fused", _q4s_ep4_moe_block_fused_fake, "Meta")
        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_moe_block_pair")):
            lib.define("q4s_ep4_moe_block_pair(Tensor x, str block_key) -> (Tensor, Tensor)")
            lib.impl("q4s_ep4_moe_block_pair", _q4s_ep4_moe_block_pair_impl, "CUDA")
            lib.impl("q4s_ep4_moe_block_pair", _q4s_ep4_moe_block_pair_fake, "Meta")
        if not (hasattr(torch.ops, "vllm") and hasattr(torch.ops.vllm, "q4s_ep4_moe_block_prefill")):
            lib.define("q4s_ep4_moe_block_prefill(Tensor x, str block_key) -> Tensor")
            lib.impl("q4s_ep4_moe_block_prefill", _q4s_ep4_moe_block_prefill_impl, "CUDA")
            lib.impl("q4s_ep4_moe_block_prefill", _q4s_ep4_moe_block_prefill_fake, "Meta")


class _Ep4RunnerStub:
    """Minimal runner shim so 1Cat-vLLM v1.6.0 `enable_sm70_ll_partial_hc` wires all 80 HC4 modules."""

    def __init__(self) -> None:
        self.output_transform: Any = None
        self._fused_output_is_reduced: bool = False


# ---------------------------------------------------------------------------
# Q4SEp4Sm70Experts module + QuantizeMethodBase hook for vLLM model_loader
# ---------------------------------------------------------------------------

try:
    from vllm.model_executor.layers.quantization.base_config import (
        QuantizeMethodBase as _QuantizeMethodBase,
    )
except Exception:

    class _QuantizeMethodBase:  # type: ignore[no-redef]
        uses_meta_device: bool = False


class _Q4SEp4QuantMethod(_QuantizeMethodBase):
    """Bridges Q4SEp4Sm70Experts into vLLM's `process_weights_after_loading` lifecycle."""

    uses_meta_device: bool = False

    def create_weights(self, layer: nn.Module, *weight_args: Any, **extra_weight_attrs: Any) -> None:
        return

    def apply(self, layer: nn.Module, *args: Any, **kwargs: Any) -> torch.Tensor:
        return layer(*args, **kwargs)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if isinstance(layer, Q4SEp4Sm70Experts):
            layer.process_weights_after_loading()


class Q4SEp4Sm70Experts(nn.Module):
    """EP=4 NVFP4 routed experts on Volta sm_70 for Qwen4-35B-A3B-NVFP4.

    Holds `E_local = 64` full-width (`I = 512`) experts per TP rank (`[ep_rank*64 .. +64)`),
    loads per-expert ModelOpt NVFP4 weights via `AutoWeightsLoader` (`load_weights`), repacks
    codes and E4M3FN scales in-place into Volta `mma.m8n8k4` QPN fragment order during
    `process_weights_after_loading`, and executes via `torch.ops.vllm.q4s_ep4_nvfp4_moe`.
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

        # Compatibility attributes inspected by Qwen4ExpModel / Qwen4ExpDecoderLayer / enable_sm70_ll_partial_hc.
        self.is_internal_router = False
        self.runner = _Ep4RunnerStub()
        self.expert_mapping: list[tuple[str, str, int, str]] = []
        self.quant_method = _Q4SEp4QuantMethod()

        n13 = 2 * self.intermediate_size
        kw: dict[str, Any] = {} if device is None else {"device": device}

        # Exact raw ModelOpt NVFP4 shapes (108 MiB/layer/rank; in-place QPN repacked at load).
        self.w13_weight = nn.Parameter(
            torch.empty((self.num_experts, n13, self.hidden_size // 2), dtype=torch.uint8, **kw),
            requires_grad=False,
        )
        self.w13_weight_scale = nn.Parameter(
            torch.empty(
                (self.num_experts, n13, self.hidden_size // _Q4S_GROUP_SIZE),
                dtype=torch.float8_e4m3fn,
                **kw,
            ),
            requires_grad=False,
        )
        # Initialize scales with finite positive defaults so dummy_loader never sees NaN/Inf.
        self.w13_weight_scale_2 = nn.Parameter(
            torch.full((self.num_experts, 2), 1e-4, dtype=torch.float32, **kw),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty(
                (self.num_experts, self.hidden_size, self.intermediate_size // 2),
                dtype=torch.uint8,
                **kw,
            ),
            requires_grad=False,
        )
        self.w2_weight_scale = nn.Parameter(
            torch.empty(
                (self.num_experts, self.hidden_size, self.intermediate_size // _Q4S_GROUP_SIZE),
                dtype=torch.float8_e4m3fn,
                **kw,
            ),
            requires_grad=False,
        )
        self.w2_weight_scale_2 = nn.Parameter(
            torch.full((self.num_experts,), 1e-4, dtype=torch.float32, **kw),
            requires_grad=False,
        )

        self._postprocessed: bool = False
        _ensure_custom_op()

    def update_expert_map(self) -> None:
        return

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Consume all checkpoint tensors under `...mlp.experts.*` from `AutoWeightsLoader`.

        Loads only `[expert_lo, expert_hi)` into local EP=4 parameters and cleanly ignores
        non-local experts and unused W4A16 `input_scale` tensors.
        """
        loaded: set[str] = set()
        inter = self.intermediate_size
        lo, hi = self.expert_lo, self.expert_hi

        for weight_name, tensor in weights:
            parts = weight_name.split(".")
            if len(parts) == 3 and parts[0].isdigit():
                e = int(parts[0])
                proj, suffix = parts[1], parts[2]
                if not (lo <= e < hi):
                    continue
                le = e - lo

                if suffix == "input_scale":
                    # W4A16 keeps activations in FP16; input_scale is unused.
                    continue

                if proj in ("gate_proj", "w1"):
                    if suffix == "weight":
                        self.w13_weight.data[le, :inter].copy_(tensor)
                        loaded.add("w13_weight")
                    elif suffix == "weight_scale":
                        self.w13_weight_scale.data[le, :inter].copy_(
                            tensor.view(self.w13_weight_scale.dtype)
                        )
                        loaded.add("w13_weight_scale")
                    elif suffix == "weight_scale_2":
                        self.w13_weight_scale_2.data[le, 0].copy_(
                            tensor.reshape(()).to(torch.float32)
                        )
                        loaded.add("w13_weight_scale_2")
                    else:
                        raise ValueError(f"Q4SEp4Sm70Experts: unexpected tensor {weight_name!r}")
                elif proj in ("up_proj", "w3"):
                    if suffix == "weight":
                        self.w13_weight.data[le, inter:].copy_(tensor)
                        loaded.add("w13_weight")
                    elif suffix == "weight_scale":
                        self.w13_weight_scale.data[le, inter:].copy_(
                            tensor.view(self.w13_weight_scale.dtype)
                        )
                        loaded.add("w13_weight_scale")
                    elif suffix == "weight_scale_2":
                        self.w13_weight_scale_2.data[le, 1].copy_(
                            tensor.reshape(()).to(torch.float32)
                        )
                        loaded.add("w13_weight_scale_2")
                    else:
                        raise ValueError(f"Q4SEp4Sm70Experts: unexpected tensor {weight_name!r}")
                elif proj in ("down_proj", "w2"):
                    if suffix == "weight":
                        self.w2_weight.data[le].copy_(tensor)
                        loaded.add("w2_weight")
                    elif suffix == "weight_scale":
                        self.w2_weight_scale.data[le].copy_(
                            tensor.view(self.w2_weight_scale.dtype)
                        )
                        loaded.add("w2_weight_scale")
                    elif suffix == "weight_scale_2":
                        self.w2_weight_scale_2.data[le].copy_(
                            tensor.reshape(()).to(torch.float32)
                        )
                        loaded.add("w2_weight_scale_2")
                    else:
                        raise ValueError(f"Q4SEp4Sm70Experts: unexpected tensor {weight_name!r}")
                else:
                    raise ValueError(f"Q4SEp4Sm70Experts: unexpected projection {weight_name!r}")
            elif weight_name in ("gate_up_proj", "gate_up_proj.weight") and tensor.dim() == 3:
                self.w13_weight.data.copy_(tensor[lo:hi])
                loaded.add("w13_weight")
            elif weight_name in ("down_proj", "down_proj.weight") and tensor.dim() == 3:
                self.w2_weight.data.copy_(tensor[lo:hi])
                loaded.add("w2_weight")
            elif weight_name.endswith(".input_scale"):
                continue
            else:
                raise ValueError(f"Q4SEp4Sm70Experts: unexpected weight key {weight_name!r}")

        return loaded

    def process_weights_after_loading(self) -> None:
        """In-place QPN fragment prepack + extension load + scratch preallocation."""
        if self._postprocessed:
            return
        self._postprocessed = True

        dev = self.w13_weight.device
        g13 = self.w13_weight_scale_2.data.to(torch.float32).contiguous()
        g2 = self.w2_weight_scale_2.data.to(torch.float32).contiguous()
        if not (torch.isfinite(g13).all() and torch.isfinite(g2).all()):
            raise RuntimeError(
                f"Q4SEp4Sm70Experts ({self.layer_name}): non-finite NVFP4 weight_scale_2"
            )
        self.w13_weight_scale_2 = nn.Parameter(g13, requires_grad=False)
        self.w2_weight_scale_2 = nn.Parameter(g2, requires_grad=False)

        # In-place byte-equal permutation into Volta mma.m8n8k4 QPN fragment order (0 extra VRAM).
        w13 = self.w13_weight.data
        s13_u8 = self.w13_weight_scale.data.view(torch.uint8)
        w2 = self.w2_weight.data
        s2_u8 = self.w2_weight_scale.data.view(torch.uint8)
        for e in range(self.num_experts):
            qc, qs = _qpn_prepack(w13[e], s13_u8[e], _Q4S_GROUP_SIZE)
            w13[e].view(-1).copy_(qc)
            s13_u8[e].view(-1).copy_(qs)
            qc, qs = _qpn_prepack(w2[e], s2_u8[e], _Q4S_GROUP_SIZE)
            w2[e].view(-1).copy_(qc)
            s2_u8[e].view(-1).copy_(qs)

        # Expose QPN scales as uint8 Parameters sharing the exact same storage (Dynamo-clean).
        self.w13_weight_scale = nn.Parameter(s13_u8.contiguous(), requires_grad=False)
        self.w2_weight_scale = nn.Parameter(s2_u8.contiguous(), requires_grad=False)

        if dev.type == "cuda":
            load_ep4_route_ext()
            preallocate_ep4_route_scratch(dev)
            load_ep4_prefill_ext()
            preallocate_ep4_prefill_scratch(
                dev,
                h=self.hidden_size,
                inter=self.intermediate_size,
                e_local=self.num_experts,
                topk=self.top_k,
            )
            if is_ep4_moe_fused_enabled() and _is_fused_device_supported(dev):
                load_ep4_moe_fused_ext()
                preallocate_ep4_moe_fused_scratch(dev)

    def forward(self, hidden_states: torch.Tensor, gate_weight: torch.Tensor) -> torch.Tensor:
        return torch.ops.vllm.q4s_ep4_nvfp4_moe(
            hidden_states,
            gate_weight,
            self.w13_weight,
            self.w13_weight_scale,
            self.w13_weight_scale_2,
            self.w2_weight,
            self.w2_weight_scale,
            self.w2_weight_scale_2,
            self.expert_lo,
            self.expert_hi,
        )


# ---------------------------------------------------------------------------
# Eligibility predicate & Qwen4ExpSparseMoeBlock hook
# ---------------------------------------------------------------------------


def _is_nvfp4_experts_layer(quant_config: Any, prefix: str) -> bool:
    """Return True iff `f"{prefix}.experts"` is quantized as NVFP4 (excludes BF16 MTP)."""
    if quant_config is None:
        return False
    if prefix.startswith("mtp.") or ".mtp." in prefix:
        return False
    experts_prefix = f"{prefix}.experts" if prefix else "experts"

    candidates = [experts_prefix]
    if experts_prefix.startswith("language_model.model."):
        candidates.append(
            "model.language_model." + experts_prefix[len("language_model.model.") :]
        )
    elif experts_prefix.startswith("model.layers."):
        candidates.append("model.language_model." + experts_prefix[len("model.") :])

    is_excluded = getattr(quant_config, "is_layer_excluded", None)
    if callable(is_excluded):
        try:
            if is_excluded(experts_prefix):
                return False
        except Exception:
            pass

    resolve_algo = getattr(quant_config, "_resolve_quant_algo", None)
    if callable(resolve_algo):
        for cand in candidates:
            try:
                algo = resolve_algo(cand)
                if algo in ("NVFP4", "W4A16_NVFP4"):
                    return True
            except Exception:
                continue
        # Also check quantized_layers dict directly as fallback.
        qlayers = getattr(quant_config, "quantized_layers", None)
        if isinstance(qlayers, dict):
            for cand in candidates:
                entry = qlayers.get(cand)
                if isinstance(entry, dict) and str(entry.get("quant_algo", "")).upper() in (
                    "NVFP4",
                    "W4A16_NVFP4",
                ):
                    return True
        return False

    get_name = getattr(quant_config, "get_name", None)
    qname = str(get_name() if callable(get_name) else "").lower()
    return qname in ("modelopt_fp4", "nvfp4")


def _should_activate_q4s_ep4(vllm_config: Any, prefix: str) -> bool:
    if not is_ep4_enabled():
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

    return _is_nvfp4_experts_layer(quant_config, prefix)


def install() -> None:
    """Install Q4S EP=4 NVFP4 MoE hook on `Qwen4ExpSparseMoeBlock` (idempotent)."""
    global _INSTALLED
    if _INSTALLED or not is_ep4_enabled():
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
        log.debug("q4sfuse.ep4_moe: vllm Qwen4ExpSparseMoeBlock unavailable (%s)", exc)
        return

    if getattr(Qwen4ExpSparseMoeBlock.__init__, "_q4s_ep4_wrapped", False):
        return

    _ensure_custom_op()

    orig_init = Qwen4ExpSparseMoeBlock.__init__
    orig_forward = Qwen4ExpSparseMoeBlock.forward
    orig_forward_partials = getattr(Qwen4ExpSparseMoeBlock, "forward_partials", None)
    activated_layers = [0]

    def _wrapped_init(self: Any, vllm_config: Any, prefix: str = "") -> None:
        if not _should_activate_q4s_ep4(vllm_config, prefix):
            self._q4s_ep4_active = False
            orig_init(self, vllm_config=vllm_config, prefix=prefix)
            return

        # Construct Q4S EP4 MoE directly without instantiating/leaking a FusedMoE or
        # static_forward_context entry. Mirrors Qwen3NextSparseMoeBlock + Qwen4ExpSparseMoeBlock.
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

        self.experts = Q4SEp4Sm70Experts(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            ep_rank=tp_rank,
            ep_size=self.tp_size,
            prefix=f"{prefix}.experts",
        )
        self._q4s_ep4_active = True
        self._ep4_block_key = prefix or f"layer{self.layer_idx}"
        _EP4_BLOCKS[self._ep4_block_key] = self
        activated_layers[0] += 1
        if activated_layers[0] == 1:
            log.info(
                "q4sfuse.ep4_moe: activated Hybrid TP4-Attn + EP4-MoE NVFP4 on Q4S "
                "(E=256->64/rank, H=2048, I=512 full-width, top_k=8, fused_m8=%s, prealloc=%d)",
                is_ep4_moe_fused_enabled(),
                _prealloc_tokens(),
            )

    def _wrapped_forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_q4s_ep4_active", False):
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
        if not getattr(self, "_q4s_ep4_active", False):
            assert orig_forward_partials is not None
            if hc_sequence_parallel:
                return orig_forward_partials(self, hidden_states, hc_sequence_parallel=True)
            return orig_forward_partials(self, hidden_states)
        x = hidden_states.view(-1, hidden_states.shape[-1])
        # Decode compile lane (M <= 64, enable_sm70_ll_partial_hc active): run EP4 routed +
        # shared_expert inside a single Dynamo-opaque custom op and return both local partials
        # so HyperConnection's comm.allreduce_combine_norm(first, second, ...) sums both across
        # all 4 GPUs + combines HC4 + RMSNorm in 1 NVLink LL kernel!
        if not hc_sequence_parallel:
            try:
                from vllm.compilation.sm70_decode_graph import use_sm70_decode_graph_semantics

                if use_sm70_decode_graph_semantics():
                    if self.shared_expert is not None and _extract_fused_shared_weights(self) is None:
                        return torch.ops.vllm.q4s_ep4_moe_block_pair(x, self._ep4_block_key)
                    return torch.ops.vllm.q4s_ep4_moe_block_fused(x, self._ep4_block_key), None
            except Exception:
                pass
        # Prefill / general lane: Dynamo-opaque op handles wait_hc_ag_peers, EP4 + shared, and
        # conditional reduction when outside HCX/LL/SP deferral bounds.
        return torch.ops.vllm.q4s_ep4_moe_block_prefill(x, self._ep4_block_key), None

    _wrapped_init._q4s_ep4_wrapped = True  # type: ignore[attr-defined]
    Qwen4ExpSparseMoeBlock.__init__ = _wrapped_init  # type: ignore[method-assign]
    Qwen4ExpSparseMoeBlock.forward = _wrapped_forward  # type: ignore[method-assign]
    if orig_forward_partials is not None:
        Qwen4ExpSparseMoeBlock.forward_partials = _wrapped_forward_partials  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# Standalone GPU Parity & CUDA-Graph Unit Test (callable on GPU 0)
# ---------------------------------------------------------------------------


def _dequant_nvfp4_ref(
    codes: torch.Tensor,
    scales_fp8: torch.Tensor,
    g_scale: torch.Tensor,
    *,
    stacked_g2: bool = False,
) -> torch.Tensor:
    """Reference PyTorch FP32 dequantization of raw checkpoint NVFP4 `[N, K/2]` -> `[N, K]`."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=codes.device,
    )
    n, k2 = codes.shape
    k = k2 * 2
    lo = lut[(codes & 0xF).long()]
    hi = lut[((codes >> 4) & 0xF).long()]
    vals = torch.stack([lo, hi], dim=-1).view(n, k // _Q4S_GROUP_SIZE, _Q4S_GROUP_SIZE)
    sf = scales_fp8.to(torch.float32).unsqueeze(-1)
    if stacked_g2:
        half_n = n // 2
        out = torch.empty_like(vals)
        out[:half_n] = vals[:half_n] * sf[:half_n] * g_scale[0].float()
        out[half_n:] = vals[half_n:] * sf[half_n:] * g_scale[1].float()
        return out.view(n, k)
    return (vals * sf * g_scale.float()).view(n, k)


def _reference_q4s_moe_fp32(
    x: torch.Tensor,
    gate_w: torch.Tensor,
    w13_raw: torch.Tensor,
    s13_raw: torch.Tensor,
    g13_raw: torch.Tensor,
    w2_raw: torch.Tensor,
    s2_raw: torch.Tensor,
    g2_raw: torch.Tensor,
    *,
    expert_lo: int = 0,
    expert_hi: int = _Q4S_E,
    is_padding: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for Qwen3Next/Q4S routing + stacked SwiGLU NVFP4 MoE."""
    m = x.shape[0]
    logits = torch.mm(x.float(), gate_w.float().t())
    probs = F.softmax(logits, dim=-1)
    topk_w, topk_ids = torch.topk(probs, k=_Q4S_TOPK, dim=-1, largest=True, sorted=True)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    out = torch.zeros((m, _Q4S_H), dtype=torch.float32, device=x.device)
    xf = x.float()
    for e in range(expert_lo, expert_hi):
        mask = topk_ids == e
        if is_padding is not None:
            mask = mask & (~is_padding.unsqueeze(1))
        if not mask.any():
            continue
        tok_idx, slot_idx = torch.nonzero(mask, as_tuple=True)
        w13_f = _dequant_nvfp4_ref(w13_raw[e], s13_raw[e], g13_raw[e], stacked_g2=True)
        w2_f = _dequant_nvfp4_ref(w2_raw[e], s2_raw[e], g2_raw[e], stacked_g2=False)
        y13 = xf[tok_idx] @ w13_f.t()
        gate_part, up_part = y13[:, :_Q4S_I], y13[:, _Q4S_I:]
        act = (F.silu(gate_part) * up_part) * topk_w[tok_idx, slot_idx].unsqueeze(-1)
        y2 = act.half().float() @ w2_f.t()
        out.index_add_(0, tok_idx, y2.half().float())
    return out.half()


def verify_parity_unit_test(
    device: torch.device | str | int = "cuda:0",
    batch_sizes: tuple[int, ...] = (1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 512, 2048),
    seed: int = 2026,
    verbose: bool = True,
) -> dict[str, Any]:
    """Comprehensive single-GPU parity, spill, load_weights, and CUDA-graph test suite.

    Simulates all 4 EP4 ranks (`64` experts each, summed across ranks 0..3) against the full
    256-expert PyTorch dequantized NVFP4 MoE + exact `Qwen3Next` softmax top-8 reference across
    `M in {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 512, 2048}`.
    """
    dev, dev_idx = _device_index(device)
    assert _is_sm70_device(dev), f"verify_parity_unit_test requires sm_70 GPU, got {dev}"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    _ensure_custom_op()
    load_ep4_moe_fused_ext()
    load_ep4_route_ext()
    load_ep4_prefill_ext()
    preallocate_ep4_moe_fused_scratch(dev)
    preallocate_ep4_route_scratch(dev, max_tokens=max(batch_sizes))
    preallocate_ep4_prefill_scratch(dev, max_tokens=max(batch_sizes))

    # 1. Verify zero register spills & occupancy >= 1 for persistent M<=8 kernel.
    info = ep4_moe_fused_kernel_info(dev)
    assert info["local_bytes"] == 0, f"q4s_ep4_moe_fused spilled registers: {info}"
    assert info["occupancy"] >= 1, f"q4s_ep4_moe_fused occupancy < 1: {info}"
    if verbose:
        print(
            f"[PASS] q4s_ep4_moe_fused kernel info: regs={info['num_regs']}, "
            f"static_smem={info['static_smem_bytes']}B, local_bytes={info['local_bytes']}, "
            f"occ={info['occupancy']}, max_stage_routes={info['max_stage_routes']}"
        )

    # 2. Generate realistic Q4S NVFP4 weights (256 experts, ~432 MiB raw) with distinct gate/up s2.
    # Avoid E4M3FN NaN (0x7F/0xFF) by sampling valid positive E4M3FN codes in [0x18, 0x58] (~0.06..12.0).
    w13_raw = torch.randint(0, 256, (_Q4S_E, _Q4S_N13, _Q4S_H // 2), dtype=torch.uint8, device=dev)
    s13_raw = torch.randint(
        0x18, 0x58, (_Q4S_E, _Q4S_N13, _Q4S_H // _Q4S_GROUP_SIZE), dtype=torch.uint8, device=dev
    ).view(torch.float8_e4m3fn)
    g13_raw = (1e-4 + 4e-4 * torch.rand((_Q4S_E, 2), dtype=torch.float32, device=dev)).contiguous()
    w2_raw = torch.randint(0, 256, (_Q4S_E, _Q4S_H, _Q4S_I // 2), dtype=torch.uint8, device=dev)
    s2_raw = torch.randint(
        0x18, 0x58, (_Q4S_E, _Q4S_H, _Q4S_I // _Q4S_GROUP_SIZE), dtype=torch.uint8, device=dev
    ).view(torch.float8_e4m3fn)
    g2_raw = (1e-4 + 4e-4 * torch.rand((_Q4S_E,), dtype=torch.float32, device=dev)).contiguous()
    gate_w = (torch.randn((_Q4S_E, _Q4S_H), dtype=torch.float16, device=dev) * 0.04).contiguous()

    # Build 4 simulated EP4 ranks via Q4SEp4Sm70Experts.load_weights() to verify weight loading too.
    ranks: list[Q4SEp4Sm70Experts] = []
    for r in range(_Q4S_TP):
        mod = Q4SEp4Sm70Experts(
            num_experts=_Q4S_E,
            top_k=_Q4S_TOPK,
            hidden_size=_Q4S_H,
            intermediate_size=_Q4S_I,
            ep_rank=r,
            ep_size=_Q4S_TP,
            prefix=f"test.layers.0.mlp.experts.rank{r}",
            device=dev,
        )
        # Feed realistic per-expert checkpoint stream for rank 0 (full 256-expert stream check),
        # direct slice copy for ranks 1..3 to keep unit test startup fast.
        if r == 0:
            ckpt_items: list[tuple[str, torch.Tensor]] = []
            for e in range(_Q4S_E):
                ckpt_items.append((f"{e}.gate_proj.weight", w13_raw[e, :_Q4S_I]))
                ckpt_items.append((f"{e}.gate_proj.weight_scale", s13_raw[e, :_Q4S_I]))
                ckpt_items.append((f"{e}.gate_proj.weight_scale_2", g13_raw[e, 0]))
                ckpt_items.append(
                    (f"{e}.gate_proj.input_scale", torch.tensor(0.002, dtype=torch.float32))
                )
                ckpt_items.append((f"{e}.up_proj.weight", w13_raw[e, _Q4S_I:]))
                ckpt_items.append((f"{e}.up_proj.weight_scale", s13_raw[e, _Q4S_I:]))
                ckpt_items.append((f"{e}.up_proj.weight_scale_2", g13_raw[e, 1]))
                ckpt_items.append(
                    (f"{e}.up_proj.input_scale", torch.tensor(0.002, dtype=torch.float32))
                )
                ckpt_items.append((f"{e}.down_proj.weight", w2_raw[e]))
                ckpt_items.append((f"{e}.down_proj.weight_scale", s2_raw[e]))
                ckpt_items.append((f"{e}.down_proj.weight_scale_2", g2_raw[e]))
                ckpt_items.append(
                    (f"{e}.down_proj.input_scale", torch.tensor(0.005, dtype=torch.float32))
                )
            loaded = mod.load_weights(iter(ckpt_items))
            expected_params = {
                "w13_weight",
                "w13_weight_scale",
                "w13_weight_scale_2",
                "w2_weight",
                "w2_weight_scale",
                "w2_weight_scale_2",
            }
            assert loaded == expected_params, f"load_weights mismatch: {loaded} != {expected_params}"
        else:
            lo, hi = mod.expert_lo, mod.expert_hi
            mod.w13_weight.data.copy_(w13_raw[lo:hi])
            mod.w13_weight_scale.data.copy_(s13_raw[lo:hi])
            mod.w13_weight_scale_2.data.copy_(g13_raw[lo:hi])
            mod.w2_weight.data.copy_(w2_raw[lo:hi])
            mod.w2_weight_scale.data.copy_(s2_raw[lo:hi])
            mod.w2_weight_scale_2.data.copy_(g2_raw[lo:hi])
        mod.process_weights_after_loading()
        ranks.append(mod)

    # 3. Verify QPN dequant bit-exactness on expert 0 (both W13 stacked g2 and W2).
    dq_w13 = nvfp4_qpn_dequant_expert(
        ranks[0].w13_weight, ranks[0].w13_weight_scale, ranks[0].w13_weight_scale_2, 0
    )
    ref_w13 = _dequant_nvfp4_ref(w13_raw[0], s13_raw[0], g13_raw[0], stacked_g2=True).half()
    assert torch.equal(dq_w13, ref_w13), (
        f"W13 QPN dequant mismatch: max_err={(dq_w13.float() - ref_w13.float()).abs().max().item()}"
    )
    dq_w2 = nvfp4_qpn_dequant_expert(
        ranks[0].w2_weight, ranks[0].w2_weight_scale, ranks[0].w2_weight_scale_2, 0
    )
    ref_w2 = _dequant_nvfp4_ref(w2_raw[0], s2_raw[0], g2_raw[0], stacked_g2=False).half()
    assert torch.equal(dq_w2, ref_w2), (
        f"W2 QPN dequant mismatch: max_err={(dq_w2.float() - ref_w2.float()).abs().max().item()}"
    )
    if verbose:
        print("[PASS] QPN prepack + dequant bit-exact parity (W13 stacked & W2)")

    # 4. Verify router exact parity across small (1), medium (16, 64), and large (512, 2048).
    for m_rt in (1, 8, 16, 64, 512):
        x_rt = (torch.randn((m_rt, _Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
        lg_rt = torch.mm(x_rt, gate_w.t(), out_dtype=torch.float32)
        probs = F.softmax(lg_rt, dim=-1)
        ref_w, ref_ids = torch.topk(probs, k=_Q4S_TOPK, dim=-1, largest=True, sorted=True)
        ref_w = ref_w / ref_w.sum(dim=-1, keepdim=True)
        for r in range(_Q4S_TP):
            lo, hi = r * _Q4S_E_LOCAL, (r + 1) * _Q4S_E_LOCAL
            ids, rw, _s2d, perm, gids, goff, lc = select_and_route_ep4_cuda(lg_rt, lo, hi)
            ref_local = torch.where(
                (ref_ids >= lo) & (ref_ids < hi), ref_ids - lo, torch.full_like(ref_ids, -1)
            ).int()
            assert torch.equal(ids, ref_local), f"Router ids mismatch at M={m_rt} rank={r}"
            w_err = (rw.view(m_rt, _Q4S_TOPK) - ref_w).abs().max().item()
            assert w_err < 1e-6, f"Router weights mismatch at M={m_rt} rank={r}: err={w_err}"
            ref_lc = torch.bincount(ref_local[ref_local >= 0], minlength=_Q4S_E_LOCAL).int()
            assert torch.equal(lc, ref_lc), f"Router local_counts mismatch at M={m_rt} rank={r}"
            n_loc = int(goff[min(m_rt * _Q4S_TOPK, _Q4S_E_LOCAL)].item())
            assert n_loc == int(ref_lc.sum().item()), f"Router n_local mismatch at M={m_rt}"
    if verbose:
        print("[PASS] q4s_ep4_route exact softmax top-8 + EP4 bucket-sort parity")

    # 5. End-to-end EP4 parity across all requested batch sizes (sum of 4 ranks vs full 256-expert ref).
    results: dict[int, dict[str, float]] = {}
    for m in batch_sizes:
        x = (torch.randn((m, _Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
        ref_full = _reference_q4s_moe_fp32(
            x, gate_w, w13_raw, s13_raw, g13_raw, w2_raw, s2_raw, g2_raw
        )

        # Sum partials from all 4 EP4 ranks via the TorchDynamo custom op.
        ep4_sum = torch.zeros((m, _Q4S_H), dtype=torch.float32, device=dev)
        for r in range(_Q4S_TP):
            ep4_sum += ranks[r](x, gate_w).float()
        ep4_out = ep4_sum.half()

        diff = (ep4_out.float() - ref_full.float()).abs()
        max_abs = float(diff.max().item())
        cos = float(F.cosine_similarity(ep4_out.float().reshape(-1), ref_full.float().reshape(-1), dim=0).item())
        rel_l2 = float(diff.norm().item() / max(ref_full.float().norm().item(), 1e-6))
        results[m] = {"max_abs": max_abs, "rel_l2": rel_l2, "cos": cos}
        assert cos > 0.9999 and rel_l2 < 5e-3, (
            f"EP4 parity failed at M={m}: max_abs={max_abs:.5f}, rel_l2={rel_l2:.5f}, cos={cos:.6f}"
        )

        # Cross-check fused M<=8 against prefill BM=8 & mode 5 reference on rank 0.
        if m <= MAX_FUSED_TOKENS:
            lg = torch.mm(x, gate_w.t(), out_dtype=torch.float32)
            ids, rw, _, perm, gids, goff, _ = select_and_route_ep4_cuda(lg, 0, _Q4S_E_LOCAL)
            out_fused = ranks[0](x, gate_w)
            out_pf = run_nvfp4_experts_prefill_cuda(
                x,
                ranks[0].w13_weight,
                ranks[0].w13_weight_scale,
                ranks[0].w13_weight_scale_2,
                ranks[0].w2_weight,
                ranks[0].w2_weight_scale,
                ranks[0].w2_weight_scale_2,
                ids,
                rw,
                precomputed_route=(perm, gids, goff),
                combine=True,
                mode=6,
            )
            f_err = (out_fused.float() - out_pf.float()).abs().max().item()
            assert f_err < 5e-3, f"Fused vs BM=8 mismatch at M={m}: err={f_err}"

        if verbose:
            path = "fused-persistent" if m <= MAX_FUSED_TOKENS else "route+hmma-prefill"
            print(
                f"[PASS] M={m:4d} ({path:18s}): max_abs={max_abs:.5f}, "
                f"rel_l2={rel_l2:.6f}, cos={cos:.7f}"
            )

    # 6. Verify all prefill modes (1=BM16, 2=BM32, 3=BM64, 4=3-bucket, 5=dequant+cuBLAS, 6=BM8, 7=2-bucket).
    x_m = (torch.randn((96, _Q4S_H), dtype=torch.float16, device=dev) * 0.5).contiguous()
    lg_m = torch.mm(x_m, gate_w.t(), out_dtype=torch.float32)
    ids_m, rw_m, _, perm_m, gids_m, goff_m, _ = select_and_route_ep4_cuda(lg_m, 0, _Q4S_E_LOCAL)
    ref_r0 = _reference_q4s_moe_fp32(
        x_m, gate_w, w13_raw, s13_raw, g13_raw, w2_raw, s2_raw, g2_raw, expert_lo=0, expert_hi=_Q4S_E_LOCAL
    )
    for md in (1, 2, 3, 4, 5, 6, 7):
        out_md = run_nvfp4_experts_prefill_cuda(
            x_m,
            ranks[0].w13_weight,
            ranks[0].w13_weight_scale,
            ranks[0].w13_weight_scale_2,
            ranks[0].w2_weight,
            ranks[0].w2_weight_scale,
            ranks[0].w2_weight_scale_2,
            ids_m,
            rw_m,
            precomputed_route=(perm_m, gids_m, goff_m),
            combine=True,
            mode=md,
        )
        cos_md = float(F.cosine_similarity(out_md.float().reshape(-1), ref_r0.float().reshape(-1), dim=0).item())
        assert cos_md > 0.9999, f"Prefill mode={md} parity failed: cos={cos_md:.6f}"
    if verbose:
        print("[PASS] All 7 prefill modes (BM=8/16/32/64, 2-bucket, 3-bucket, cuBLAS ref) verified")

    # 7. Verify D_local == 0 fast exit (all tokens padded -> exact zeros) on fused and prefill.
    for m_pad in (1, 8, 16):
        x_p = torch.randn((m_pad, _Q4S_H), dtype=torch.float16, device=dev).contiguous()
        pad_all = torch.ones((m_pad,), dtype=torch.bool, device=dev)
        if m_pad <= MAX_FUSED_TOKENS:
            out_p = ep4_nvfp4_moe_fused_cuda(
                x_p,
                gate_w,
                ranks[0].w13_weight,
                ranks[0].w13_weight_scale,
                ranks[0].w13_weight_scale_2,
                ranks[0].w2_weight,
                ranks[0].w2_weight_scale,
                ranks[0].w2_weight_scale_2,
                0,
                _Q4S_E_LOCAL,
                is_padding=pad_all,
            )
        else:
            lg_p = torch.mm(x_p, gate_w.t(), out_dtype=torch.float32)
            ids_p, rw_p, _, perm_p, gids_p, goff_p, _ = select_and_route_ep4_cuda(
                lg_p, 0, _Q4S_E_LOCAL, is_padding=pad_all
            )
            out_p = run_nvfp4_experts_prefill_cuda(
                x_p,
                ranks[0].w13_weight,
                ranks[0].w13_weight_scale,
                ranks[0].w13_weight_scale_2,
                ranks[0].w2_weight,
                ranks[0].w2_weight_scale,
                ranks[0].w2_weight_scale_2,
                ids_p,
                rw_p,
                precomputed_route=(perm_p, gids_p, goff_p),
                combine=True,
            )
        assert float(out_p.abs().max().item()) == 0.0, f"Non-zero output on all-padded M={m_pad}"
    if verbose:
        print("[PASS] D_local == 0 / all-padded exact-zero fast-exit verified")

    # 8. Verify CUDA graph capture + replay bit-exactness for M in {1, 8, 16, 64}.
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
            f"CUDA graph replay mismatch at M={m_cg}: "
            f"max_err={(static_out.float() - eager_out.float()).abs().max().item()}"
        )
    if verbose:
        print("[PASS] CUDA graph capture & replay bit-exact for M in {1, 8, 16, 64}")

    return {"kernel_info": info, "batch_metrics": results}
