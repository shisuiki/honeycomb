# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 symmetric INT4-g32 HMMA.884 GEMM/GEMV loader for Inkling-2-Mini DFly2-KV V2."""

from __future__ import annotations

import importlib.util
import os
import pathlib
from typing import Any

_EXT: Any = None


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


def load_dfly2_w4_ext(verbose: bool = False) -> Any:
    global _EXT
    if _EXT is not None:
        return _EXT
    csrc_dir = pathlib.Path(__file__).resolve().parents[1] / "csrc"
    csrc_path = csrc_dir / "dfly2_w4.cu"
    hdrs = [csrc_dir / "w4_g32_gemm.cuh", csrc_dir / "tp4_dp.cuh"]
    build_dir = _ext_dir() / "dfly2_w4"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "inkling_dfly2_w4.so"

    rebuild = os.environ.get("INKLING_REBUILD_EXT") == "1"
    latest_src = max([csrc_path.stat().st_mtime] + [h.stat().st_mtime for h in hdrs])
    if not rebuild and so_path.exists() and so_path.stat().st_mtime >= latest_src:
        spec = importlib.util.spec_from_file_location("inkling_dfly2_w4", str(so_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT

    _ensure_cuda_in_path()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
    from torch.utils.cpp_extension import load

    _EXT = load(
        name="inkling_dfly2_w4",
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
