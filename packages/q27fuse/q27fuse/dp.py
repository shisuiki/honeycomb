"""q27fuse.dp - Unified TP4 Sentinel DirectPush IPC mailbox (csrc/tp4_dp.cu).

Shared across both Q27 target verify (mlp_fp4.cu down_proj layers 0..55, optional fp8_lin.cu
out_proj/o_proj/down_proj) AND Q27 DFly2-KV V2 (Stage A/B/C projections + 1x-payload embed
exchange), using ONE 15.0 MiB/GPU cudaMalloc IPC pool and device-side monotonic u64 epoch.
"""
from __future__ import annotations

import logging
import os
import torch

log = logging.getLogger("q27fuse.dp")

DP_ON = (os.environ.get("Q27_DP", "1") or "1").strip() != "0"
DP_MLP = (os.environ.get("Q27_DP_MLP", "0") or "0").strip() != "0"
DP_FP8_MIN = int((os.environ.get("Q27_DP_FP8_MIN", "1") or "1").strip())
DP_FP8 = (os.environ.get("Q27_DP_FP8", "0") or "0").strip() != "0"

_EXT = None
_HANDLES: tuple[int, int, int, int, int, int] | None = None
_READY = False
_PENDING_PTR: int = 0
_PENDING_ROWS: int = 0
_SEEN: set[str] = set()


def dp_ext():
    global _EXT
    if _EXT is None:
        from .ops import _load
        _EXT = _load("q27fuse_dp", "tp4_dp.cu", "_dp")
    return _EXT


def setup(comm) -> None:
    """Initialize 2-slot sentinel IPC mailbox across TP4 group (called once from CudaCommunicator.__init__)."""
    global _HANDLES, _READY
    if not DP_ON or _READY:
        return
    import torch.distributed as dist

    X = dp_ext()
    with torch.cuda.device(comm.device):
        mine = X.alloc_buf()
        hs = [None] * comm.world_size
        dist.all_gather_object(hs, X.ipc_handle(mine), group=comm.cpu_group)
        r = comm.rank_in_group
        ptrs = [mine if q == r else X.ipc_open(hs[q]) for q in range(4)]
        h = X.init(ptrs, r)
    _HANDLES = (int(h[0]), int(h[1]), int(h[2]), int(h[3]), int(h[4]), int(h[5]))
    _READY = True
    if r == 0:
        log.warning(
            "q27fuse dp: TP4 sentinel DirectPush mailbox ready (max_rows=%d, %.1f MiB/rank, mlp=%s, fp8=%s>=%d)",
            X.max_rows(), X.buf_bytes() / (1 << 20), DP_MLP, DP_FP8, DP_FP8_MIN,
        )


def ready() -> bool:
    return _READY and _HANDLES is not None


def handles() -> tuple[int, int, int, int, int, int]:
    assert _HANDLES is not None, "q27fuse.dp not initialized"
    return _HANDLES


def mark_pending(ptr: int, rows: int) -> None:
    global _PENDING_PTR, _PENDING_ROWS
    assert _PENDING_PTR == 0, f"q27fuse.dp: previous DirectPush (ptr={_PENDING_PTR:#x}, rows={_PENDING_ROWS}) was not consumed!"
    _PENDING_PTR = int(ptr)
    _PENDING_ROWS = int(rows)


def has_pending() -> bool:
    return _PENDING_PTR != 0


def consume_if_pending(ptr: int, rows: int) -> bool:
    global _PENDING_PTR, _PENDING_ROWS
    if _PENDING_PTR != 0 and int(ptr) == _PENDING_PTR and int(rows) == _PENDING_ROWS:
        _PENDING_PTR = 0
        _PENDING_ROWS = 0
        return True
    return False


def recv_gemma_rmsnorm_res(
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
    res_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if "arn" not in _SEEN and _HANDLES is not None and _HANDLES[5] == 0:
        _SEEN.add("arn")
        log.warning("q27fuse dp: first DirectPush recv_gemma_rmsnorm_res (%d rows, res=%s)",
                    residual.shape[0], residual.dtype)
    return dp_ext().recv_gemma_rmsnorm_res(residual, weight, float(eps), out, res_out)


def recv_ar(out: torch.Tensor) -> torch.Tensor:
    if "ar" not in _SEEN and _HANDLES is not None and _HANDLES[5] == 0:
        _SEEN.add("ar")
        log.warning("q27fuse dp: first DirectPush recv_ar (%d rows)", out.shape[0])
    return dp_ext().recv_ar(out)
