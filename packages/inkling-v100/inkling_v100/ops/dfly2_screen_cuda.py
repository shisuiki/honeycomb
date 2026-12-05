# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 rotated 1-bit Hadamard screen (9 x H_256) + exact W4-g32 top-64 rerank for Inkling-2-Mini."""

from __future__ import annotations

import importlib.util
import os
import pathlib
from typing import Any, Callable

import torch

HD = 2304
NG = 9
BLK_H = 256
SEED = 1234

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


def load_dfly2_screen_ext(verbose: bool = False) -> Any:
    global _EXT
    if _EXT is not None:
        return _EXT
    csrc_path = pathlib.Path(__file__).resolve().parents[1] / "csrc" / "dfly2_screen.cu"
    build_dir = _ext_dir() / "dfly2_screen"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "inkling_dfly2_screen.so"

    rebuild = os.environ.get("INKLING_REBUILD_EXT") == "1"
    if not rebuild and so_path.exists() and so_path.stat().st_mtime >= csrc_path.stat().st_mtime:
        spec = importlib.util.spec_from_file_location("inkling_dfly2_screen", str(so_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT

    _ensure_cuda_in_path()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
    from torch.utils.cpp_extension import load

    _EXT = load(
        name="inkling_dfly2_screen",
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


def rotation_signs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(D [9, 256] f32 +-1, dbits [72] int32)` matching `fwht_256`."""
    g = torch.Generator().manual_seed(SEED)
    d = (torch.randint(0, 2, (NG, BLK_H), generator=g) * 2 - 1).float().to(device)
    neg = (d < 0).view(NG * 8, 32).to(torch.int64)
    sh = torch.arange(32, device=device, dtype=torch.int64).view(1, 32)
    w = (neg << sh).sum(dim=1)
    dbits = torch.where(w >= (1 << 31), w - (1 << 32), w).to(torch.int32).contiguous()
    return d, dbits


def hadamard_256(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < BLK_H:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * (1.0 / 16.0)


def pack_codes_256(neg: torch.Tensor) -> torch.Tensor:
    """Pack `[V_pad, 2304]` bool (`r < 0`) -> `[V_pad/8, 9, 32, 2]` int32 for `dfly2_screen.cu`."""
    v = neg.shape[0]
    assert v % 8 == 0 and neg.shape[1] == HD
    # [V, g=9, t=2, ip=8, q=4, m0=2, hi=2]
    b = neg.view(v, NG, 2, 8, 4, 2, 2).to(torch.int64)
    sh = (
        16 * torch.arange(2, device=neg.device).view(1, 2)
        + 2 * torch.arange(8, device=neg.device).view(8, 1, 1)
        + torch.arange(2, device=neg.device).view(1, 2, 1)
    ).view(8, 1, 2, 2)
    words = (b << sh).sum(dim=(3, 5, 6))  # [V, g=9, t=2, q=4]
    words = torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int32)
    u = v // 8
    words = words.view(u, 2, 4, NG, 2, 4)  # [u, jh=2, jl=4, g=9, t=2, q=4]
    # lane = (jh << 4) | (q << 2) | jl
    return words.permute(0, 3, 1, 5, 2, 4).reshape(u, NG, 32, 2).contiguous()


@torch.no_grad()
def build_screen_codes(
    rows_fn: Callable[[int, int], torch.Tensor],
    v_valid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(dbits [72], codes [V_pad/8, 9, 32, 2], rowf [V_pad], rowpb [V_pad])` in ~0.15s on V100."""
    v_pad = ((v_valid + 7) // 8) * 8
    d, dbits = rotation_signs(device)
    h256 = hadamard_256(device)
    codes = torch.zeros((v_pad // 8, NG, 32, 2), dtype=torch.int32, device=device)
    rowf = torch.zeros((v_pad,), dtype=torch.float32, device=device)
    rowpb = torch.zeros((v_pad,), dtype=torch.float32, device=device)

    step = 4096
    for s0 in range(0, v_valid, step):
        s1 = min(s0 + step, v_valid)
        wf = rows_fn(s0, s1).float()  # [n, 2304]
        n = s1 - s0
        n_pad = ((n + 7) // 8) * 8
        if n_pad != n:
            wf_pad = torch.zeros((n_pad, HD), dtype=torch.float32, device=device)
            wf_pad[:n].copy_(wf)
            wf = wf_pad
        rot = torch.matmul(wf.view(n_pad, NG, BLK_H) * d.unsqueeze(0), h256.t()).reshape(n_pad, HD)
        rf = rot.pow(2).sum(dim=1) / rot.abs().sum(dim=1).clamp_min(1e-30)
        neg = rot < 0
        pb = neg.sum(dim=1).float()
        rowf[s0:s1].copy_(rf[:n])
        rowpb[s0:s1].copy_(pb[:n])
        codes[s0 // 8 : (s0 + n_pad) // 8].copy_(pack_codes_256(neg))
    return dbits, codes, rowf, rowpb
