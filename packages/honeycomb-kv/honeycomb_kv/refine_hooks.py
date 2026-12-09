"""Unified Host-UVA refinement slab discovery and transfer helpers.

Honeycomb's V100 kernels (Q4S NVFP4 QSA, Q27 TS-QJL2, Inkling TS-QJL2) keep a
live 1:1 Host-UVA refinement slab indexed by GPU KV block ID outside vLLM's
standard GPU KV cache tensors.  When a KV block is evicted from VRAM to Tier 1
Host DRAM (and optionally cascaded to the Tier 2 NVMe Flash Ring), its exact
refinement slab slice MUST travel atomically alongside the GPU KV block so
restored sessions retain full INT8/FP16 refinement accuracy.

This module works in two phases:
  1. ``discover_refine_plan(...)`` runs identically in Scheduler and Worker
     processes during ``OffloadingSpec.__init__`` (pure metadata + env config,
     no GPU allocation) to compute exact deterministic byte budgets and
     canonical layer ordering.
  2. ``resolve_refine_group(...)`` runs lazily inside Worker processes on the
     first transfer after model warmup has allocated the live Host-UVA slabs,
     returning 2-D int8 views ``(num_gpu_blocks, layer_gpu_block_bytes)`` plus
     optional TS-QJL2 ``hot_map`` views to invalidate on CPU->GPU reload.
"""

from __future__ import annotations

import ctypes
import logging
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:
    logger = logging.getLogger(__name__)

# Copy mode for Host-UVA (mapped pinned host) <-> SharedOffloadRegion (registered pinned host):
#   - "auto": try ops.swap_blocks_batch once; if CUDA rejects H2H batch copy, fall back to
#             cudaMemcpyAsync(..., cudaMemcpyDefault, stream).
#   - "batch": always use ops.swap_blocks_batch.
#   - "async_loop": always use cudart.cudaMemcpyAsync on the transfer stream.
_CUDA_MEMCPY_DEFAULT = 4
_UVA_BATCH_PROBED: bool | None = None
_CUDART_LIB: ctypes.CDLL | None = None
_CUDART_MEMCPY_ASYNC: Any = None


@dataclass(frozen=True)
class RefineGroupSpec:
    group_idx: int
    layer_names: tuple[str, ...]
    per_layer_gpu_block_bytes: int
    vllm_block_size: int
    extra_cpu_bytes_per_block: int  # len(layer_names) * per_layer_gpu_block_bytes * block_size_factor


@dataclass(frozen=True)
class RefinePlan:
    backend: str = "none"  # "none" | "q4s" | "q27" | "inkling"
    groups: dict[int, RefineGroupSpec] = field(default_factory=dict)
    signature: str = "refine=none"

    @property
    def has_refine(self) -> bool:
        return bool(self.groups)

    @property
    def group_extra_bytes(self) -> dict[int, int]:
        return {gid: gs.extra_cpu_bytes_per_block for gid, gs in self.groups.items()}


@dataclass
class ResolvedRefineGroup:
    group_idx: int
    backend: str
    layer_names: tuple[str, ...]
    slab_views: list[torch.Tensor]  # each int8 shape (num_gpu_blocks, per_layer_gpu_block_bytes)
    per_layer_gpu_block_bytes: int
    hot_map_views: list[torch.Tensor]  # optional int32 shape (num_gpu_blocks, subs_per_block)


def _env_truthy(name: str, default: str = "0") -> bool:
    raw = (os.environ.get(name, default) or default).strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def _model_hints(vllm_config: Any) -> tuple[str, str]:
    mc = getattr(vllm_config, "model_config", None)
    archs = " ".join(str(a) for a in (getattr(mc, "architectures", None) or ()))
    hf_cfg = getattr(mc, "hf_config", None)
    model_type = str(getattr(hf_cfg, "model_type", "") or "")
    text_cfg = getattr(hf_cfg, "text_config", None)
    if text_cfg is not None:
        sub_mt = str(getattr(text_cfg, "model_type", "") or "")
        if sub_mt:
            model_type = f"{model_type} {sub_mt}".strip()
    return archs.lower(), model_type.lower()


def _unwrap_group_spec(spec: Any) -> Any:
    try:
        from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    except Exception:
        return spec
    if isinstance(spec, UniformTypeKVCacheSpecs) and spec.kv_cache_specs:
        return next(iter(spec.kv_cache_specs.values()))
    return spec


def _is_mamba_or_sliding_spec(spec: Any) -> bool:
    cls_name = type(spec).__name__
    if cls_name in ("MambaSpec", "SlidingWindowSpec", "CircularBufferSpec"):
        return True
    try:
        from vllm.v1.kv_cache_interface import (
            CircularBufferSpec,
            MambaSpec,
            SlidingWindowSpec,
        )

        return isinstance(spec, (MambaSpec, SlidingWindowSpec, CircularBufferSpec))
    except Exception:
        return False


def _q4s_host_slot_bytes() -> tuple[int, str]:
    """Return (host_slot_bytes_per_token, desc) for Q4S NVFP4 Host-UVA slab."""
    if not _env_truthy("Q4S_FUSE", "1") or not _env_truthy("Q4S_NVFP4_KV", "1"):
        return 0, "off"
    try:
        from q4sfuse import qsa_nvfp4 as _qsa

        if not _qsa.enabled():
            return 0, "off"
        rmode = _qsa.host_refine_mode()
        kp, vp = _qsa.host_prec_cfg()
        slot_b = int(_qsa.host_plane_bytes(kp)) + int(_qsa.host_plane_bytes(vp))
        return slot_b, f"mode={rmode}:kp={kp}:vp={vp}:sb={slot_b}"
    except Exception:
        # Pure-env fallback if q4sfuse isn't imported yet
        raw = (
            os.environ.get("Q4S_NVFP4_HOST_REFINE", "")
            or os.environ.get("Q4S_REFINE", "")
            or ""
        ).strip().lower()
        if raw in ("", "0", "false", "no", "off", "none"):
            v_alias = (os.environ.get("Q4S_NVFP4_HOST_FP16V", "") or "").strip().lower()
            if v_alias in ("1", "true", "yes", "on", "v", "fp16v"):
                raw = "v"
            elif v_alias in ("kv", "fp16kv", "both"):
                raw = "kv"
            else:
                return 0, "off"
        kv_raw = (os.environ.get("Q4S_HOST_KV", "") or "").strip().lower()
        table = {
            "v8": 288,
            "v_int8": 288,
            "none_int8": 288,
            "v16": 512,
            "v_fp16": 512,
            "none_fp16": 512,
            "int8": 576,
            "i8": 576,
            "i8i8": 576,
            "q8": 576,
            "i8f16": 800,
            "k8v16": 800,
            "int8_fp16": 800,
            "f16i8": 800,
            "k16v8": 800,
            "fp16_int8": 800,
            "fp16": 1024,
            "f16": 1024,
            "f16f16": 1024,
            "half": 1024,
        }
        if kv_raw in table:
            sb = table[kv_raw]
        elif raw == "v":
            sb = 512
        else:
            sb = 1024
        return sb, f"mode={raw}:kv={kv_raw or 'default'}:sb={sb}"


def _q27_host_sub_bytes() -> tuple[int, bool, str]:
    """Return (host_sub_bytes_per_16tok, mtp_on, desc) for Q27 TS-QJL2."""
    if not _env_truthy("Q27_TS_QJL2", "0"):
        return 0, False, "off"
    try:
        from q27fuse import ts_qjl2 as _ts

        if not _ts.enabled():
            return 0, False, "off"
        kp, vp = _ts.host_prec_cfg()
        sub_b = int(_ts.host_sub_bytes(kp, vp))
        mtp_on = bool(_ts.mtp_enabled())
        return sub_b, mtp_on, f"kp={kp}:vp={vp}:sub={sub_b}:mtp={int(mtp_on)}"
    except Exception:
        kv_raw = (os.environ.get("Q27_TS_HOST_KV", "") or "").strip().lower()
        table = {
            "": 5376,
            "k6v4": 5376,
            "int8": 9216,
            "i8": 9216,
            "i8i8": 9216,
            "i8f16": 12800,
            "f16i8": 12800,
            "fp16": 16384,
            "f16": 16384,
        }
        sub_b = table.get(kv_raw, 5376)
        mtp_on = _env_truthy("Q27_TS_MTP", "1")
        return sub_b, mtp_on, f"kv={kv_raw or 'k6v4'}:sub={sub_b}:mtp={int(mtp_on)}"


def _inkling_host_sub_bytes() -> tuple[int, str]:
    """Return (host_sub_bytes_per_16tok_per_head, desc) for Inkling TS-QJL2."""
    if not _env_truthy("INKLING_TS_QJL2", "0"):
        return 0, "off"
    try:
        from inkling_v100.ops import attn_rel_ts_qjl2_cuda as _ink

        if not _ink.ts_qjl2_enabled():
            return 0, "off"
        kp, vp = _ink.ts_host_prec_cfg()
        sub_b = int(_ink.host_sub_bytes(kp, vp))
        return sub_b, f"kp={kp}:vp={vp}:sub={sub_b}"
    except Exception:
        kv_raw = (os.environ.get("INKLING_TS_HOST_KV", "") or "").strip().lower()
        table = {
            "": 5376,
            "k6v4": 5376,
            "int8": 9216,
            "i8": 9216,
            "i8i8": 9216,
            "i8f16": 12800,
            "f16i8": 12800,
            "fp16": 16384,
            "f16": 16384,
        }
        sub_b = table.get(kv_raw, 5376)
        return sub_b, f"kv={kv_raw or 'k6v4'}:sub={sub_b}"


def _extract_layer_idx(name: str) -> int:
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return 10**9


def discover_refine_plan(
    vllm_config: Any,
    kv_cache_config: Any,
    block_size_factor: int = 1,
    include_host_refine: bool = True,
) -> RefinePlan:
    """Deterministically compute Host-UVA refinement layout on Scheduler & Workers."""
    if not include_host_refine or not _env_truthy("HONEYCOMB_KV_REFINE", "1"):
        return RefinePlan(backend="none", groups={}, signature="refine=disabled")

    archs, model_type = _model_hints(vllm_config)
    is_q4s = ("qwen4" in archs) or ("qwen4" in model_type) or ("qwen38_flash" in model_type)
    is_q27 = (
        ("qwen3next" in archs)
        or ("qwen3_next" in model_type)
        or ("qwen3_5" in model_type)
        or ("qwen35" in archs)
    )
    is_inkling = ("inkling" in archs) or ("inkling" in model_type)

    # 1. Q4S NVFP4 QSA Host-UVA refinement slab
    if is_q4s or (
        not is_q27
        and not is_inkling
        and any("indexer.compressed_key_cache" in ln for g in kv_cache_config.kv_cache_groups for ln in g.layer_names)
    ):
        slot_b, desc = _q4s_host_slot_bytes()
        if slot_b > 0:
            groups: dict[int, RefineGroupSpec] = {}
            for gid, group in enumerate(kv_cache_config.kv_cache_groups):
                if not group.kv_cache_spec.prefix_cacheable:
                    continue
                inner = _unwrap_group_spec(group.kv_cache_spec)
                if _is_mamba_or_sliding_spec(inner):
                    continue
                qsa_layers = tuple(
                    ln
                    for ln in group.layer_names
                    if "indexer" not in ln
                    and "compressed_key_cache" not in ln
                    and "raw_key_cache" not in ln
                )
                if not qsa_layers:
                    continue
                bs = int(group.kv_cache_spec.block_size)
                per_layer_gpu = bs * slot_b
                extra_cpu = len(qsa_layers) * per_layer_gpu * int(block_size_factor)
                groups[gid] = RefineGroupSpec(
                    group_idx=gid,
                    layer_names=qsa_layers,
                    per_layer_gpu_block_bytes=per_layer_gpu,
                    vllm_block_size=bs,
                    extra_cpu_bytes_per_block=extra_cpu,
                )
            if groups:
                sig = (
                    f"q4s:{desc}:"
                    + ",".join(
                        f"g{g}:n={len(s.layer_names)}:bpb={s.per_layer_gpu_block_bytes}"
                        for g, s in sorted(groups.items())
                    )
                )
                return RefinePlan(backend="q4s", groups=groups, signature=sig)

    # 2. Q27 TS-QJL2 Host-UVA slab
    if is_q27 or _env_truthy("Q27_TS_QJL2", "0"):
        sub_b, mtp_on, desc = _q27_host_sub_bytes()
        if sub_b > 0:
            groups = {}
            for gid, group in enumerate(kv_cache_config.kv_cache_groups):
                if not group.kv_cache_spec.prefix_cacheable:
                    continue
                inner = _unwrap_group_spec(group.kv_cache_spec)
                if _is_mamba_or_sliding_spec(inner):
                    continue
                bs = int(group.kv_cache_spec.block_size)
                if bs <= 0 or (bs % 16) != 0:
                    continue
                attn_layers = tuple(
                    ln
                    for ln in group.layer_names
                    if ("mtp" not in ln.lower()) or mtp_on
                )
                if not attn_layers:
                    continue
                per_layer_gpu = (bs // 16) * sub_b
                extra_cpu = len(attn_layers) * per_layer_gpu * int(block_size_factor)
                groups[gid] = RefineGroupSpec(
                    group_idx=gid,
                    layer_names=attn_layers,
                    per_layer_gpu_block_bytes=per_layer_gpu,
                    vllm_block_size=bs,
                    extra_cpu_bytes_per_block=extra_cpu,
                )
            if groups:
                sig = (
                    f"q27:{desc}:"
                    + ",".join(
                        f"g{g}:n={len(s.layer_names)}:bpb={s.per_layer_gpu_block_bytes}"
                        for g, s in sorted(groups.items())
                    )
                )
                return RefinePlan(backend="q27", groups=groups, signature=sig)

    # 3. Inkling TS-QJL2 Host-UVA slab (2 local KV heads per FullAttention layer)
    if is_inkling or _env_truthy("INKLING_TS_QJL2", "0"):
        sub_b, desc = _inkling_host_sub_bytes()
        if sub_b > 0:
            groups = {}
            for gid, group in enumerate(kv_cache_config.kv_cache_groups):
                if not group.kv_cache_spec.prefix_cacheable:
                    continue
                inner = _unwrap_group_spec(group.kv_cache_spec)
                if _is_mamba_or_sliding_spec(inner):
                    continue
                bs = int(group.kv_cache_spec.block_size)
                if bs <= 0 or (bs % 16) != 0:
                    continue
                attn_layers = tuple(group.layer_names)
                if not attn_layers:
                    continue
                # Inkling allocates total_sub_h = num_blocks * (block_size // 16) * 2
                per_layer_gpu = (bs // 16) * 2 * sub_b
                extra_cpu = len(attn_layers) * per_layer_gpu * int(block_size_factor)
                groups[gid] = RefineGroupSpec(
                    group_idx=gid,
                    layer_names=attn_layers,
                    per_layer_gpu_block_bytes=per_layer_gpu,
                    vllm_block_size=bs,
                    extra_cpu_bytes_per_block=extra_cpu,
                )
            if groups:
                sig = (
                    f"inkling:{desc}:"
                    + ",".join(
                        f"g{g}:n={len(s.layer_names)}:bpb={s.per_layer_gpu_block_bytes}"
                        for g, s in sorted(groups.items())
                    )
                )
                return RefinePlan(backend="inkling", groups=groups, signature=sig)

    return RefinePlan(backend="none", groups={}, signature="refine=none")


def resolve_refine_group(
    plan: RefinePlan,
    group_idx: int,
    num_gpu_blocks: int,
    gpu_group_sample_tensor: torch.Tensor | None = None,
) -> ResolvedRefineGroup:
    """Lazily resolve live Host-UVA slab tensors for ``group_idx`` on a Worker."""
    gs = plan.groups[group_idx]
    per_layer_b = gs.per_layer_gpu_block_bytes
    expected_total_bytes = num_gpu_blocks * per_layer_b

    slab_views: list[torch.Tensor] = []
    hot_map_views: list[torch.Tensor] = []

    if plan.backend == "q4s":
        from q4sfuse import qsa_nvfp4 as _qsa

        reg = _qsa.Q4S_NVFP4_REGISTRY
        by_name = {st.layer_name: st for st in reg.values()}
        by_lid = {int(st.layer_id): st for st in reg.values()}

        for lname in gs.layer_names:
            st = by_name.get(lname)
            if st is None:
                st = by_lid.get(_extract_layer_idx(lname))
            if st is None or st.host_kv16 is None:
                raise RuntimeError(
                    f"honeycomb_kv: Q4S Host-UVA slab for {lname!r} not initialized yet "
                    f"(registry keys={sorted(reg.keys())})"
                )
            raw = st.host_kv16
            nbytes = int(raw.numel()) * int(raw.element_size())
            if nbytes != expected_total_bytes:
                raise RuntimeError(
                    f"honeycomb_kv: Q4S Host-UVA byte mismatch on {lname}: "
                    f"slab={nbytes} B != expected={expected_total_bytes} B "
                    f"(num_gpu_blocks={num_gpu_blocks}, per_layer_b={per_layer_b})"
                )
            slab_views.append(
                raw.view(torch.int8).view(num_gpu_blocks, per_layer_b)
            )

    elif plan.backend == "q27":
        from q27fuse import ts_qjl2 as _ts

        owners = list(_ts._ACTIVE_OWNERS)
        by_name: dict[str, Any] = {}
        by_tag: dict[str, Any] = {}
        for owner in owners:
            attn_mod = getattr(owner, "attn", None)
            ln = getattr(attn_mod, "layer_name", None)
            if ln:
                by_name[str(ln)] = owner
            tag = getattr(owner, "_ts_tag", None)
            if tag:
                by_tag[str(tag)] = owner

        for lname in gs.layer_names:
            owner = by_name.get(lname)
            if owner is None:
                tag = "mtp0" if "mtp" in lname.lower() else f"L{_extract_layer_idx(lname)}"
                owner = by_tag.get(tag)
            if owner is None:
                raise RuntimeError(
                    f"honeycomb_kv: Q27 TS-QJL2 owner not found for {lname!r} "
                    f"(known={sorted(by_name.keys()) or sorted(by_tag.keys())})"
                )
            if owner._ts_host_slab is None:
                # Eager fallback if no CUDA graph capture ran before a warm-ring load
                if gpu_group_sample_tensor is not None:
                    dummy_k = torch.empty(
                        (num_gpu_blocks, gs.vllm_block_size),
                        dtype=torch.uint8,
                        device=gpu_group_sample_tensor.device,
                    )
                    _ts._ensure_tiered_pool(owner, dummy_k)
                if owner._ts_host_slab is None:
                    raise RuntimeError(
                        f"honeycomb_kv: Q27 Host-UVA slab for {lname!r} is still None"
                    )
            raw = owner._ts_host_slab
            nbytes = int(raw.numel()) * int(raw.element_size())
            if nbytes != expected_total_bytes:
                raise RuntimeError(
                    f"honeycomb_kv: Q27 Host-UVA byte mismatch on {lname}: "
                    f"slab={nbytes} B != expected={expected_total_bytes} B "
                    f"(num_gpu_blocks={num_gpu_blocks}, per_layer_b={per_layer_b})"
                )
            slab_views.append(
                raw.view(torch.int8).view(num_gpu_blocks, per_layer_b)
            )
            hm = getattr(owner, "_ts_hot_map", None)
            if hm is not None and int(hm.numel()) % num_gpu_blocks == 0:
                hot_map_views.append(hm.view(num_gpu_blocks, -1))

    elif plan.backend == "inkling":
        from inkling_v100.ops import attn_rel_ts_qjl2_cuda as _ink

        owners = list(_ink._ACTIVE_OWNERS)
        by_idx = {int(getattr(o, "layer_idx", -1)): o for o in owners}
        by_name = {}
        for o in owners:
            ln = getattr(getattr(o, "attn", None), "layer_name", None) or getattr(
                o, "layer_name", None
            )
            if ln:
                by_name[str(ln)] = o

        for lname in gs.layer_names:
            owner = by_name.get(lname) or by_idx.get(_extract_layer_idx(lname))
            if owner is None:
                raise RuntimeError(
                    f"honeycomb_kv: Inkling TS-QJL2 owner not found for {lname!r}"
                )
            pools = getattr(owner, "_ts_pools", None) or {}
            pool = pools.get(0) or (next(iter(pools.values())) if pools else None)
            if pool is None:
                raise RuntimeError(
                    f"honeycomb_kv: Inkling TS-QJL2 pool not initialized for {lname!r}"
                )
            raw = pool[0]
            nbytes = int(raw.numel()) * int(raw.element_size())
            if nbytes != expected_total_bytes:
                raise RuntimeError(
                    f"honeycomb_kv: Inkling Host-UVA byte mismatch on {lname}: "
                    f"slab={nbytes} B != expected={expected_total_bytes} B"
                )
            slab_views.append(
                raw.view(torch.int8).view(num_gpu_blocks, per_layer_b)
            )
            hm = pool[2]
            if hm is not None and int(hm.numel()) % num_gpu_blocks == 0:
                hot_map_views.append(hm.view(num_gpu_blocks, -1))
    else:
        raise RuntimeError(f"honeycomb_kv: unknown refine backend {plan.backend!r}")

    logger.info(
        "honeycomb_kv: resolved %s Host-UVA slabs for group=%d (%d layers, %.2f MiB/block, hot_maps=%d)",
        plan.backend,
        group_idx,
        len(slab_views),
        (len(slab_views) * per_layer_b) / (1024.0 * 1024.0),
        len(hot_map_views),
    )
    return ResolvedRefineGroup(
        group_idx=group_idx,
        backend=plan.backend,
        layer_names=gs.layer_names,
        slab_views=slab_views,
        per_layer_gpu_block_bytes=per_layer_b,
        hot_map_views=hot_map_views,
    )


def _get_cudart_memcpy_async():
    global _CUDART_LIB, _CUDART_MEMCPY_ASYNC
    if _CUDART_MEMCPY_ASYNC is not None:
        return _CUDART_MEMCPY_ASYNC
    lib = None
    for cand in ("libcudart.so", "libcudart.so.12", "libcudart.so.12.8", "libcudart.so.12.9"):
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError:
            continue
    if lib is None:
        # Fallback: torch's linked libcudart via PyTorch cudart wrapper
        rt = torch.cuda.cudart()
        _CUDART_MEMCPY_ASYNC = ("torch_cudart", rt)
        return _CUDART_MEMCPY_ASYNC
    fn = lib.cudaMemcpyAsync
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    _CUDART_LIB = lib
    _CUDART_MEMCPY_ASYNC = ("ctypes", fn)
    return _CUDART_MEMCPY_ASYNC


def _dispatch_memcpy_async_loop(
    src_ptrs: np.ndarray,
    dst_ptrs: np.ndarray,
    sizes: np.ndarray,
    stream: torch.cuda.Stream,
) -> None:
    kind, handle = _get_cudart_memcpy_async()
    stream_ptr = int(stream.cuda_stream)
    if kind == "ctypes":
        for s, d, n in zip(src_ptrs.tolist(), dst_ptrs.tolist(), sizes.tolist()):
            if n <= 0:
                continue
            rc = handle(d, s, n, _CUDA_MEMCPY_DEFAULT, stream_ptr)
            if rc != 0:
                raise RuntimeError(
                    f"honeycomb_kv: cudaMemcpyAsync(H2H) failed with error code {rc}"
                )
    else:
        for s, d, n in zip(src_ptrs.tolist(), dst_ptrs.tolist(), sizes.tolist()):
            if n <= 0:
                continue
            rc = handle.cudaMemcpyAsync(d, s, n, _CUDA_MEMCPY_DEFAULT, stream_ptr)
            val = getattr(rc, "value", rc)
            if val != 0:
                raise RuntimeError(
                    f"honeycomb_kv: torch.cuda.cudart().cudaMemcpyAsync failed (code={val})"
                )


def dispatch_refine_copies(
    src_ptrs: np.ndarray,
    dst_ptrs: np.ndarray,
    sizes: np.ndarray,
    stream: torch.cuda.Stream,
    is_src_access_order_any: bool,
) -> None:
    """Execute batched Host-UVA <-> SharedOffloadRegion copies on ``stream``.

    Must be called inside ``with torch.cuda.stream(stream):``.

    Defaults to ``async_loop`` (``cudaMemcpyAsync(..., cudaMemcpyDefault, stream)``)
    because on V100 + CUDA 12.8/12.9 both Host-UVA (``cudaHostAllocMapped``) and
    ``SharedOffloadRegion`` (``cudaHostRegister``) live in pinned Host RAM:
    ``cudaMemcpyAsync`` performs direct Host-RAM H2H copies at ~12.7 GiB/s per
    rank with ZERO PCIe traffic, whereas ``cuMemcpyBatchAsync`` round-trips over
    PCIe at ~5.2 GiB/s.  Override via ``HONEYCOMB_KV_REFINE_COPY_MODE=batch|auto``.
    """
    global _UVA_BATCH_PROBED
    if len(src_ptrs) == 0:
        return

    mode = (
        os.environ.get("HONEYCOMB_KV_REFINE_COPY_MODE", "async_loop") or "async_loop"
    ).strip().lower()
    if mode == "async_loop":
        _dispatch_memcpy_async_loop(src_ptrs, dst_ptrs, sizes, stream)
        return

    from vllm import _custom_ops as ops

    if mode == "batch" or _UVA_BATCH_PROBED is True:
        ops.swap_blocks_batch(
            torch.from_numpy(src_ptrs),
            torch.from_numpy(dst_ptrs),
            torch.from_numpy(sizes),
            is_src_access_order_any=is_src_access_order_any,
        )
        return

    if _UVA_BATCH_PROBED is False:
        _dispatch_memcpy_async_loop(src_ptrs, dst_ptrs, sizes, stream)
        return

    # "auto" mode: try ops.swap_blocks_batch and fall back cleanly if rejected.
    try:
        ops.swap_blocks_batch(
            torch.from_numpy(src_ptrs),
            torch.from_numpy(dst_ptrs),
            torch.from_numpy(sizes),
            is_src_access_order_any=is_src_access_order_any,
        )
        _UVA_BATCH_PROBED = True
        logger.info("honeycomb_kv: Host-UVA refine transfers using ops.swap_blocks_batch")
    except Exception as exc:
        _UVA_BATCH_PROBED = False
        logger.warning(
            "honeycomb_kv: ops.swap_blocks_batch rejected Host-UVA pointers (%s); "
            "falling back to cudaMemcpyAsync on transfer stream",
            exc,
        )
        _dispatch_memcpy_async_loop(src_ptrs, dst_ptrs, sizes, stream)
