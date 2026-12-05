# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 TP4 Sentinel DirectPush IPC mailbox for Inkling-2-Mini DFly2-KV V2."""

from __future__ import annotations

import importlib.util
import logging
import os
import pathlib
from typing import Any

import torch
import torch.distributed as dist

log = logging.getLogger(__name__)

_EXT: Any = None
_INIT_ATTEMPTED: bool = False
_INIT_OK: bool = False
_HANDLES: tuple[int, int, int, int, int, int] | None = None
_LOCAL_PTR: int = 0


def _ensure_cuda_in_path() -> None:
    if os.environ.get("CUDA_HOME"):
        return
    for cand in ("/usr/local/cuda-12.9", "/usr/local/cuda-12.8", "/usr/local/cuda-12", "/usr/local/cuda"):
        if (pathlib.Path(cand) / "bin" / "nvcc").exists():
            os.environ["CUDA_HOME"] = cand
            path = os.environ.get("PATH", "")
            bin_dir = str(pathlib.Path(cand) / "bin")
            if bin_dir not in path.split(os.pathsep):
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{path}" if path else bin_dir
            return


def _ext_dir() -> pathlib.Path:
    env_dir = os.environ.get("INKLING_V100_EXT_DIR")
    p = pathlib.Path(env_dir) if env_dir else (pathlib.Path(__file__).resolve().parents[1] / "_ext")
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_tp4_dp_ext(verbose: bool = False) -> Any:
    global _EXT
    if _EXT is not None:
        return _EXT
    csrc_dir = pathlib.Path(__file__).resolve().parents[1] / "csrc"
    csrc_path = csrc_dir / "tp4_dp.cu"
    hdr_path = csrc_dir / "tp4_dp.cuh"
    build_dir = _ext_dir() / "tp4_dp"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "inkling_tp4_dp.so"

    rebuild = os.environ.get("INKLING_REBUILD_EXT") == "1"
    latest_src = max(csrc_path.stat().st_mtime, hdr_path.stat().st_mtime)
    if not rebuild and so_path.exists() and so_path.stat().st_mtime >= latest_src:
        spec = importlib.util.spec_from_file_location("inkling_tp4_dp", str(so_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT

    _ensure_cuda_in_path()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
    from torch.utils.cpp_extension import load

    _EXT = load(
        name="inkling_tp4_dp",
        sources=[str(csrc_path)],
        build_directory=str(build_dir),
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_70,code=sm_70",
            "-std=c++17",
            "--use_fast_math",
        ],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=verbose,
    )
    return _EXT


def init_tp4_dp(group: dist.ProcessGroup | None = None) -> bool:
    """Initialize TP4 NVLink sentinel DirectPush mailbox once across TP4 ranks (idempotent)."""
    global _INIT_ATTEMPTED, _INIT_OK, _HANDLES, _LOCAL_PTR
    if _INIT_ATTEMPTED:
        return _INIT_OK
    _INIT_ATTEMPTED = True
    if os.environ.get("INKLING_DFLY2_DP", "1").strip() == "0":
        return False
    if not dist.is_available() or not dist.is_initialized():
        return False
    if group is None:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        group = tp.cpu_group
        world_size = tp.world_size
        rank = tp.rank_in_group
    else:
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
    if world_size != 4:
        return False

    ext = load_tp4_dp_ext()
    local_ptr = ext.alloc_buf()
    _LOCAL_PTR = local_ptr
    my_h = ext.ipc_handle(local_ptr)
    hs: list[bytes | None] = [None] * world_size
    dist.all_gather_object(hs, my_h, group=group)
    ptrs = [local_ptr if q == rank else ext.ipc_open(hs[q]) for q in range(world_size)]
    h = ext.init(ptrs, rank)
    dist.barrier(group=group)
    _HANDLES = (int(h[0]), int(h[1]), int(h[2]), int(h[3]), int(h[4]), int(h[5]))
    _INIT_OK = True
    if rank == 0:
        log.info(
            "inkling_v100.tp4_dp: TP4 sentinel DirectPush mailbox ready (max_rows=%d, %.1f MiB/rank)",
            ext.max_rows(),
            ext.buf_bytes() / (1 << 20),
        )
    return True


def dp_ready() -> bool:
    return _INIT_OK and _HANDLES is not None


def dp_handles() -> tuple[int, int, int, int, int, int]:
    assert _HANDLES is not None, "inkling_v100.tp4_dp not initialized"
    return _HANDLES
