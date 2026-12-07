"""q4sfuse.hc_ll_chunk64 - Chunked-64 SM70 HC LL collectives (M=65..256) & multi-agent PartialPrefixCache fixes.

Zero edits to 1Cat-vLLM site-packages.

1. **Chunked-64 `Sm70HcLLCommunicator` (`Q4S_HC_LL_CHUNK64=1`, opt-out `0`)**:
   In 1Cat-vLLM v1.6.0, `Sm70HcLLCommunicator.apply`, `allreduce_combine_norm`,
   `allreduce_combine`, and `sm70_hcx.can_defer_ll_allreduce` cap at `M <= 64`.
   At `B = 9..16` with `K = 7` DFly2-KV (`M = 96, 128`), all 80 HC blocks/step
   fall off that cliff into:
     - 80x `_unpack_hc_storage` + 160x NCCL `all_gather` + 160x cuBLAS GEMM
     - 80x separate `custom_all_reduce` + 80x separate `hc_combine_norm`
   Slicing `64 < M <= 256` into 64-row chunks (`[0:64]`, `[64:min(128, M)]`, ...)
   directly into pre-allocated contiguous outputs (zero `torch.cat`, 16B-aligned,
   100% CUDA-graph safe) keeps all 80 layers on the native NVLink LL fused kernels.

2. **Multi-Agent `PartialPrefixCache` Fix (`Q4S_PARTIAL_PREFIX_FIX=1`, opt-out `0`)**:
   - Disables `coalesce_gen_tail` skipping of the prompt-end boundary in
     `KVCacheManager.partial_prefix_stops` so short tool-calling turns (`gen < 64`
     tokens, where `enable_decode_ckpt` cannot promote `(valid_len // 64) * 64`)
     still cache the full turn prompt instead of falling back to the system prompt
     or last 2048-token block boundary.
   - Raises `PartialPrefixCache.max_blocks` from 25% to 40% of GPU blocks (when
     unpartitioned and `num_gpu_blocks >= 256`) so 12+ concurrent agents at
     10K-20K context do not LRU-evict each other's partial snapshots while
     `PartialPrefixCache` continues yielding automatically on pool pressure.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.hc_ll_chunk64")
except Exception:
    log = logging.getLogger("q4sfuse.hc_ll_chunk64")

_INSTALLED = False
_CHUNK_ROWS = 64
_DEFAULT_MAX_M = 256


def hc_ll_chunk64_enabled() -> bool:
    return (os.environ.get("Q4S_HC_LL_CHUNK64", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def hc_ll_chunk64_max_m() -> int:
    raw = (os.environ.get("Q4S_HC_LL_MAX_M", str(_DEFAULT_MAX_M)) or str(_DEFAULT_MAX_M)).strip()
    try:
        val = int(raw)
    except ValueError:
        return _DEFAULT_MAX_M
    return max(_CHUNK_ROWS, min(val, 512))


def partial_prefix_fix_enabled() -> bool:
    return (os.environ.get("Q4S_PARTIAL_PREFIX_FIX", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _install_hc_ll_chunk64() -> bool:
    if not hc_ll_chunk64_enabled():
        return False
    try:
        from vllm.distributed.device_communicators import sm70_hc_ll as _ll_mod
        from vllm.models.qwen4_exp.nvidia import hyperconnection as _hc_mod
        from vllm.models.qwen4_exp.nvidia import sm70_hcx as _hcx_mod
    except Exception as exc:
        log.debug("q4sfuse.hc_ll_chunk64: 1Cat SM70 HC LL modules unavailable (%s)", exc)
        return False

    Comm = getattr(_ll_mod, "Sm70HcLLCommunicator", None)
    if Comm is None or getattr(Comm, "_q4s_chunk64_patched", False):
        return False

    max_m = hc_ll_chunk64_max_m()
    orig_apply = Comm.apply
    orig_ar_cn = Comm.allreduce_combine_norm
    orig_ar_c = Comm.allreduce_combine
    orig_can_defer = _hcx_mod.can_defer_ll_allreduce

    def _chunked_apply(self: Any, x: torch.Tensor, down: torch.Tensor, up: torch.Tensor):
        m = int(x.shape[0])
        if m <= _CHUNK_ROWS:
            return orig_apply(self, x, down, up)
        if not self.status.get("enabled", False) or m > max_m:
            return None
        kd = int(x.shape[1]) if x.ndim == 2 else 0
        if kd not in (8192, 10240) or not x.is_contiguous():
            return None
        if not ((self.optimized_loads or kd == 8192) and hasattr(torch.ops._C, "sm70_hc_ll_fused_down_up_out")):
            return None
        hd = kd // 4
        output = x.new_empty((m, hd))
        injection = x.new_empty((m, 4))
        op = torch.ops._C.sm70_hc_ll_fused_down_up_out
        for s in range(0, m, _CHUNK_ROWS):
            e = min(s + _CHUNK_ROWS, m)
            op(
                x[s:e],
                down,
                up,
                self.partial,
                self.down_counter,
                self.up_counter,
                self.down_pointers,
                self.up_pointers,
                self.down_seq,
                self.up_seq,
                self.logical_rank,
                output[s:e],
                self._empty_lora,
                injection[s:e],
            )
        return output, injection

    def _chunked_allreduce_combine_norm(
        self: Any,
        p0: torch.Tensor,
        p1: torch.Tensor | None,
        res: torch.Tensor,
        inj: torch.Tensor,
        nw: torch.Tensor,
        eps: float,
    ):
        m = int(p0.shape[0])
        if m <= _CHUNK_ROWS:
            return orig_ar_cn(self, p0, p1, res, inj, nw, eps)
        hd = int(p0.shape[1]) if p0.ndim == 2 else 0
        kd = 4 * hd
        if (
            not self.can_allreduce
            or m > max_m
            or hd not in (2048, 2560)
            or p0.shape != (m, hd)
            or res.shape != (m, kd)
            or inj.shape != (m, 4)
            or not p0.is_contiguous()
            or not res.is_contiguous()
            or not inj.is_contiguous()
            or p0.data_ptr() % 16 != 0
            or res.data_ptr() % 16 != 0
            or (
                p1 is not None
                and (
                    p1.shape != (m, hd)
                    or not p1.is_contiguous()
                    or p1.data_ptr() % 16 != 0
                )
            )
        ):
            return None
        res_out = res.new_empty((m, kd))
        norm_out = res.new_empty((m, kd))
        op = torch.ops._C.sm70_hc_ll_allreduce_combine_norm_out
        eps_f = float(eps)
        for s in range(0, m, _CHUNK_ROWS):
            e = min(s + _CHUNK_ROWS, m)
            op(
                res_out[s:e],
                norm_out[s:e],
                p0[s:e],
                p1[s:e] if p1 is not None else self._empty_lora,
                res[s:e],
                inj[s:e],
                nw,
                eps_f,
                self.ar_counter,
                self.ar_dirty_m,
                self.ar_seq,
                self.ar_pointers,
                self.logical_rank,
            )
        return res_out, norm_out

    def _chunked_allreduce_combine(
        self: Any,
        p0: torch.Tensor,
        p1: torch.Tensor | None,
        res: torch.Tensor,
        inj: torch.Tensor,
    ):
        m = int(p0.shape[0])
        if m <= _CHUNK_ROWS:
            return orig_ar_c(self, p0, p1, res, inj)
        hd = int(p0.shape[1]) if p0.ndim == 2 else 0
        kd = 4 * hd
        if (
            not self.can_allreduce
            or m > max_m
            or hd not in (2048, 2560)
            or p0.shape != (m, hd)
            or res.shape != (m, kd)
            or inj.shape != (m, 4)
            or not p0.is_contiguous()
            or not res.is_contiguous()
            or not inj.is_contiguous()
            or p0.data_ptr() % 16 != 0
            or res.data_ptr() % 16 != 0
            or (
                p1 is not None
                and (
                    p1.shape != (m, hd)
                    or not p1.is_contiguous()
                    or p1.data_ptr() % 16 != 0
                )
            )
        ):
            return None
        res_out = res.new_empty((m, kd))
        op = torch.ops._C.sm70_hc_ll_allreduce_combine_norm_out
        for s in range(0, m, _CHUNK_ROWS):
            e = min(s + _CHUNK_ROWS, m)
            op(
                res_out[s:e],
                self._empty_lora,
                p0[s:e],
                p1[s:e] if p1 is not None else self._empty_lora,
                res[s:e],
                inj[s:e],
                self._empty_lora,
                1e-6,
                self.ar_counter,
                self.ar_dirty_m,
                self.ar_seq,
                self.ar_pointers,
                self.logical_rank,
            )
        return res_out

    def _chunked_can_defer_ll_allreduce(rows: int) -> bool:
        if rows <= _CHUNK_ROWS:
            return orig_can_defer(rows)
        return (
            _hcx_mod.HCX_BATCH_M < rows <= max_m
            and not _hcx_mod.hc_prefill_sequence_parallel_active()
            and _hcx_mod.get_ll_allreduce_comm() is not None
        )

    Comm.apply = _chunked_apply  # type: ignore[method-assign]
    Comm.allreduce_combine_norm = _chunked_allreduce_combine_norm  # type: ignore[method-assign]
    Comm.allreduce_combine = _chunked_allreduce_combine  # type: ignore[method-assign]
    Comm._q4s_chunk64_patched = True

    _hcx_mod.can_defer_ll_allreduce = _chunked_can_defer_ll_allreduce  # type: ignore[assignment]
    _hc_mod.can_defer_ll_allreduce = _chunked_can_defer_ll_allreduce  # type: ignore[assignment]

    log.info(
        "q4sfuse.hc_ll_chunk64: enabled chunked-64 SM70 HC LL collectives (M=65..%d, zero-copy slices)",
        max_m,
    )
    return True


def _install_partial_prefix_fix() -> bool:
    if not partial_prefix_fix_enabled():
        return False
    try:
        from vllm.v1.core import kv_cache_manager as _kcm_mod
    except Exception as exc:
        log.debug("q4sfuse.hc_ll_chunk64: kv_cache_manager unavailable (%s)", exc)
        return False

    KCM = getattr(_kcm_mod, "KVCacheManager", None)
    if KCM is None or getattr(KCM, "_q4s_partial_prefix_patched", False):
        return False

    orig_init_partial = KCM._init_partial_prefix_cache
    orig_stops = KCM.partial_prefix_stops

    def _wrapped_init_partial(self: Any, hash_block_size: int) -> None:
        orig_init_partial(self, hash_block_size)
        cache = getattr(self, "partial_cache", None)
        if cache is None:
            return
        pool = getattr(self, "block_pool", None)
        if pool is None:
            return
        num_gpu_blocks = int(getattr(pool, "num_gpu_blocks", 0) or 0)
        state_blocks = int(getattr(pool, "_device_state_blocks", 0) or 0)
        if state_blocks == 0 and num_gpu_blocks >= 256:
            new_cap = max(cache.max_blocks, (num_gpu_blocks * 2) // 5)
            if new_cap > cache.max_blocks:
                old_cap = cache.max_blocks
                cache.max_blocks = new_cap
                log.info(
                    "q4sfuse.hc_ll_chunk64: raised PartialPrefixCache max_blocks %d -> %d (40%% of %d GPU blocks)",
                    old_cap,
                    new_cap,
                    num_gpu_blocks,
                )

    def _wrapped_partial_prefix_stops(self: Any, request: Any, start: int, end: int) -> tuple[int, ...]:
        if self.partial_cache is None or not request.prefix_cache_boundaries:
            return ()
        hashed = len(request.block_hashes) * self.hash_block_size
        # Keep the prompt-end boundary even when decode_ckpt is enabled: short tool-calling
        # turns (< 64 generated tokens) cannot promote a 64-aligned decode checkpoint, so
        # skipping the prompt-end snapshot forces the next turn back to the system prompt or
        # last 2048-token block boundary.
        return tuple(
            b
            for b in request.prefix_cache_boundaries
            if start < b < end
            and b % self.partial_block_size
            and b // self.partial_block_size * self.partial_block_size <= hashed
            and not self.partial_cache.contains(self._partial_key(request, b))
        )

    KCM._init_partial_prefix_cache = _wrapped_init_partial  # type: ignore[method-assign]
    KCM.partial_prefix_stops = _wrapped_partial_prefix_stops  # type: ignore[method-assign]
    KCM._q4s_partial_prefix_patched = True
    log.info(
        "q4sfuse.hc_ll_chunk64: enabled PartialPrefixCache short-turn boundary retention + 40%% cap"
    )
    return True


def install() -> None:
    """Install chunked-64 HC LL collectives and PartialPrefixCache multi-agent fixes (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    _install_hc_ll_chunk64()
    _install_partial_prefix_fix()
