"""HoneycombTieredOffloadingSpec: 3-tier hybrid KV offloading with atomic Host-UVA refine.

Extends 1Cat-vLLM's ``TieringOffloadingSpec`` without modifying site-packages:
  1. Reserves deterministic tail space in the attention KV group's
     ``SharedOffloadRegion`` for Honeycomb's Host-UVA refinement slab (Q4S
     ``host_kv16``, Q27 ``_ts_host_slab``, Inkling ``pool[0]``).
  2. Aligns every group's per-worker ``cpu_page_size`` to 4096 bytes so
     ``SharedOffloadRegion`` rows satisfy zero-copy Linux ``O_DIRECT`` alignment
     for ``HoneycombFlashRingTier``.
  3. Proportionally partitions ``max_bytes`` across KV cache groups for
     ``honeycomb_flash_ring`` secondary tiers and injects a DP-invariant
     ``layout_hash`` so DP0 and DP1 share a single bounded NVMe Flash Ring.
  4. Wraps GPU<->CPU transfer handlers to move GPU KV blocks AND Host-UVA
     refinement slab slices atomically on the same CUDA transfer stream (plus
     TS-QJL2 ``hot_map`` invalidation on CPU->GPU load).
"""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import ExitStack
from typing import Any

import numpy as np
import torch
from typing_extensions import override

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, UniformTypeKVCacheSpecs
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    GPULoadStoreSpec,
    OffloadingManager,
)
from vllm.v1.kv_offload.cpu.gpu_worker import (
    CpuGpuOffloadingHandlers,
    SingleDirectionOffloadingHandler,
    Transfer,
    compute_sub_block_ptrs,
)
from vllm.v1.kv_offload.cpu.manager import GroupedCPUOffloadingManager
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import mamba_state_slots
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec
from vllm.v1.kv_offload.worker.worker import TransferSpec

from honeycomb_kv.refine_hooks import (
    RefinePlan,
    ResolvedRefineGroup,
    discover_refine_plan,
    dispatch_refine_copies,
    resolve_refine_group,
)

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:
    logger = logging.getLogger(__name__)


def _align_up(n: int, align: int) -> int:
    if align <= 1:
        return n
    return ((n + align - 1) // align) * align


def _compute_dp_invariant_layout_hash(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    partition_by_group: bool,
    block_size_factor: int,
    cpu_group_page_sizes: dict[int, int],
    cpu_page_size_per_worker: int,
    refine_plan: RefinePlan,
) -> str:
    """Compute a SHA-256 layout hash identical across DP replicas and restarts."""
    mc = vllm_config.model_config
    pc = vllm_config.parallel_config
    cc = vllm_config.cache_config
    ac = vllm_config.attention_config

    payload = {
        "schema": "honeycomb-kv-v1",
        "model": str(getattr(mc, "model", "")),
        "revision": str(getattr(mc, "revision", "")),
        "dtype": str(getattr(mc, "dtype", "")),
        "quantization": str(getattr(mc, "quantization", "")),
        "tp": int(getattr(pc, "tensor_parallel_size", 1)),
        "pp": int(getattr(pc, "pipeline_parallel_size", 1)),
        "dcp": int(getattr(pc, "decode_context_parallel_size", 1)),
        "cache_dtype": str(getattr(cc, "cache_dtype", "")),
        "block_size": int(getattr(cc, "block_size", 0) or 0),
        "mamba_block_size": getattr(cc, "mamba_block_size", None),
        "mamba_cache_mode": str(getattr(cc, "mamba_cache_mode", "")),
        "mamba_ssm_cache_dtype": str(getattr(cc, "mamba_ssm_cache_dtype", "")),
        "retention_interval": getattr(cc, "prefix_cache_retention_interval", None),
        "attention_backend": str(getattr(ac, "backend", "")),
        "partition_by_group": bool(partition_by_group),
        "block_size_factor": int(block_size_factor),
        "cpu_page_size_per_worker": int(cpu_page_size_per_worker),
        "cpu_group_page_sizes": {
            str(k): int(v) for k, v in sorted(cpu_group_page_sizes.items())
        },
        "groups": [
            {
                "gid": idx,
                "block_size": int(g.kv_cache_spec.block_size),
                "prefix_cacheable": bool(g.kv_cache_spec.prefix_cacheable),
                "layers": list(g.layer_names),
            }
            for idx, g in enumerate(kv_cache_config.kv_cache_groups)
        ],
        "tensors": [
            {
                "page_size": int(t.size // kv_cache_config.num_blocks)
                if kv_cache_config.num_blocks > 0
                else 0,
                "shared_by": list(t.shared_by),
            }
            for t in kv_cache_config.kv_cache_tensors
        ],
        "refine": refine_plan.signature,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class HoneycombOffloadingHandler(SingleDirectionOffloadingHandler):
    """GPU<->CPU handler transferring GPU KV AND Host-UVA refinement slabs atomically."""

    def __init__(
        self,
        gpu_tensors: list[torch.Tensor],
        cpu_tensors: list[torch.Tensor],
        block_size_factor: int,
        kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
        gpu_to_cpu: bool,
        refine_plan: RefinePlan,
        refine_cpu_layer_views: dict[int, list[torch.Tensor]],
        num_gpu_blocks: int,
        mmap_region: SharedOffloadRegion | None = None,
        group_mmap_regions: dict[int, SharedOffloadRegion] | None = None,
    ) -> None:
        super().__init__(
            gpu_tensors=gpu_tensors,
            cpu_tensors=cpu_tensors,
            block_size_factor=block_size_factor,
            kv_cache_groups_data_refs=kv_cache_groups_data_refs,
            gpu_to_cpu=gpu_to_cpu,
            mmap_region=mmap_region,
            group_mmap_regions=group_mmap_regions,
        )
        self._refine_plan = refine_plan
        # group_idx -> list[int8 CPU tensor view (num_cpu_blocks, per_layer_cpu_bytes)]
        self._refine_cpu_layer_views = refine_cpu_layer_views
        self._num_gpu_blocks = int(num_gpu_blocks)
        self._resolved_groups: dict[int, ResolvedRefineGroup] = {}
        # Dedicated stream so Host-RAM H2H refine copies overlap 100% with GPU PCIe DMA
        self._refine_stream: torch.cuda.Stream | None = None

    def _get_resolved(self, group_idx: int) -> ResolvedRefineGroup:
        res = self._resolved_groups.get(group_idx)
        if res is not None:
            return res
        sample_gpu: torch.Tensor | None = None
        refs = self.kv_cache_groups_data_refs[group_idx]
        if refs:
            t_idx = refs[0].tensor_idx
            sample_gpu = (
                self.src_tensors[t_idx] if self.gpu_to_cpu else self.dst_tensors[t_idx]
            )
        res = resolve_refine_group(
            self._refine_plan,
            group_idx,
            self._num_gpu_blocks,
            gpu_group_sample_tensor=sample_gpu,
        )
        assert len(res.slab_views) == len(self._refine_cpu_layer_views[group_idx]), (
            f"honeycomb_kv: resolved slab count {len(res.slab_views)} != "
            f"CPU refine views {len(self._refine_cpu_layer_views[group_idx])}"
        )
        self._resolved_groups[group_idx] = res
        return res

    @override
    def transfer_async(self, job_id: int, transfer_spec: TransferSpec) -> bool:
        src_spec, dst_spec = transfer_spec
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)

        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        assert src_blocks.ndim == 1
        assert dst_blocks.ndim == 1

        num_src_blocks = len(src_blocks)
        num_dst_blocks = len(dst_blocks)

        gpu_spec = src_spec if self.gpu_to_cpu else dst_spec
        assert isinstance(gpu_spec, GPULoadStoreSpec)
        group_sizes = gpu_spec.group_sizes
        block_indices = gpu_spec.block_indices
        assert len(group_sizes) == len(self.kv_cache_groups_data_refs)
        assert len(block_indices) == len(self.kv_cache_groups_data_refs)

        # Count GPU KV copy ops and Host-UVA refine copy ops
        num_gpu_ops = 0
        num_ref_ops = 0
        for gid, (group_size, group_data_refs) in enumerate(
            zip(group_sizes, self.kv_cache_groups_data_refs)
        ):
            if group_size == 0:
                continue
            num_gpu_ops += group_size * len(group_data_refs)
            if gid in self._refine_cpu_layer_views:
                num_ref_ops += group_size * len(self._refine_cpu_layer_views[gid])

        all_src = np.empty(num_gpu_ops, dtype=np.int64)
        all_dst = np.empty(num_gpu_ops, dtype=np.int64)
        all_sizes = np.empty(num_gpu_ops, dtype=np.int64)

        ref_src = np.empty(num_ref_ops, dtype=np.int64)
        ref_dst = np.empty(num_ref_ops, dtype=np.int64)
        ref_sizes = np.empty(num_ref_ops, dtype=np.int64)

        hot_map_invalidations: list[tuple[list[torch.Tensor], np.ndarray]] = []

        src_offset = 0
        dst_offset = 0
        gpu_op_idx = 0
        ref_op_idx = 0
        num_transfer_bytes = 0

        for gid, (group_size, block_idx, group_data_refs) in enumerate(
            zip(group_sizes, block_indices, self.kv_cache_groups_data_refs)
        ):
            if group_size == 0:
                continue

            src_skip = block_idx % self.src_block_size_factor
            dst_skip = block_idx % self.dst_block_size_factor
            src_cnt = cdiv(group_size + src_skip, self.src_block_size_factor)
            dst_cnt = cdiv(group_size + dst_skip, self.dst_block_size_factor)

            src_end = src_offset + src_cnt
            dst_end = dst_offset + dst_cnt
            assert src_end <= num_src_blocks
            assert dst_end <= num_dst_blocks

            group_src = src_blocks[src_offset:src_end]
            group_dst = dst_blocks[dst_offset:dst_end]

            # 1. Standard GPU KV canonical tensors
            for data_ref in group_data_refs:
                t_idx = data_ref.tensor_idx
                end_idx = gpu_op_idx + group_size
                compute_sub_block_ptrs(
                    group_src,
                    self.src_block_size_factor,
                    all_src[gpu_op_idx:end_idx],
                    self.src_tensors[t_idx],
                    skip_count=src_skip,
                )
                compute_sub_block_ptrs(
                    group_dst,
                    self.dst_block_size_factor,
                    all_dst[gpu_op_idx:end_idx],
                    self.dst_tensors[t_idx],
                    skip_count=dst_skip,
                )
                all_sizes[gpu_op_idx:end_idx] = data_ref.page_size_bytes
                num_transfer_bytes += group_size * data_ref.page_size_bytes
                gpu_op_idx = end_idx

            # 2. Honeycomb Host-UVA refinement slabs for this group
            if gid in self._refine_cpu_layer_views:
                resolved = self._get_resolved(gid)
                cpu_views = self._refine_cpu_layer_views[gid]
                layer_bytes = resolved.per_layer_gpu_block_bytes

                for slab_view, cpu_view in zip(resolved.slab_views, cpu_views):
                    end_idx = ref_op_idx + group_size
                    s_tensor = slab_view if self.gpu_to_cpu else cpu_view
                    d_tensor = cpu_view if self.gpu_to_cpu else slab_view
                    compute_sub_block_ptrs(
                        group_src,
                        self.src_block_size_factor,
                        ref_src[ref_op_idx:end_idx],
                        s_tensor,
                        skip_count=src_skip,
                    )
                    compute_sub_block_ptrs(
                        group_dst,
                        self.dst_block_size_factor,
                        ref_dst[ref_op_idx:end_idx],
                        d_tensor,
                        skip_count=dst_skip,
                    )
                    ref_sizes[ref_op_idx:end_idx] = layer_bytes
                    num_transfer_bytes += group_size * layer_bytes
                    ref_op_idx = end_idx

                # On CPU->GPU reload, invalidate TS-QJL2 GPU hot_map entries for dst GPU blocks
                if (not self.gpu_to_cpu) and resolved.hot_map_views:
                    hot_map_invalidations.append(
                        (resolved.hot_map_views, np.asarray(group_dst, dtype=np.int64))
                    )

            src_offset = src_end
            dst_offset = dst_end

        assert src_offset == num_src_blocks
        assert dst_offset == num_dst_blocks
        assert gpu_op_idx == num_gpu_ops
        assert ref_op_idx == num_ref_ops

        batch_src = torch.from_numpy(all_src)
        batch_dst = torch.from_numpy(all_dst)
        batch_sizes = torch.from_numpy(all_sizes)

        stream = self._stream_pool.pop() if self._stream_pool else torch.cuda.Stream()
        start_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )
        end_event = (
            self._event_pool.pop()
            if self._event_pool
            else torch.Event(enable_timing=True)
        )

        # Wait for compute stream (D2H waits for KV+Host-UVA writes; H2D waits for zeroing)
        compute_stream = torch.cuda.current_stream()
        stream.wait_stream(compute_stream)
        last_event = self._transfers[-1].end_event if self._transfers else None
        if last_event is not None:
            stream.wait_event(last_event)

        is_src_access_order_any = not self.gpu_to_cpu
        with torch.cuda.stream(stream):
            start_event.record(stream)
            if num_gpu_ops > 0:
                ops.swap_blocks_batch(
                    batch_src,
                    batch_dst,
                    batch_sizes,
                    is_src_access_order_any=is_src_access_order_any,
                )

        if num_ref_ops > 0:
            if self._refine_stream is None:
                self._refine_stream = torch.cuda.Stream()
            rstream = self._refine_stream
            rstream.wait_stream(compute_stream)
            if last_event is not None:
                rstream.wait_event(last_event)
            with torch.cuda.stream(rstream):
                dispatch_refine_copies(
                    ref_src,
                    ref_dst,
                    ref_sizes,
                    rstream,
                    is_src_access_order_any=is_src_access_order_any,
                )
            stream.wait_stream(rstream)

        with torch.cuda.stream(stream):
            for hot_maps, dst_gpu_ids in hot_map_invalidations:
                if len(dst_gpu_ids) == 0:
                    continue
                dev = hot_maps[0].device
                idx_t = torch.from_numpy(dst_gpu_ids).to(device=dev)
                for hm in hot_maps:
                    hm.index_fill_(0, idx_t, -1)
            end_event.record(stream)

        self._transfer_events[job_id] = end_event
        self._transfers.append(
            Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
            )
        )
        return True

    @override
    def shutdown(self) -> None:
        self._resolved_groups.clear()
        self._refine_cpu_layer_views.clear()
        super().shutdown()
        self._refine_stream = None


class HoneycombTieredOffloadingSpec(TieringOffloadingSpec):
    """3-tier Honeycomb KV Offloading Spec (VRAM <-> Host DRAM <-> Fixed Flash Ring)."""

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> None:
        super().__init__(vllm_config, kv_cache_config)

        include_refine = bool(self.extra_config.get("include_host_refine", True))
        self.page_align_bytes: int = int(self.extra_config.get("page_align_bytes", 4096))
        self.refine_plan: RefinePlan = discover_refine_plan(
            vllm_config,
            kv_cache_config,
            block_size_factor=self.block_size_factor,
            include_host_refine=include_refine,
        )

        # Recompute page sizes (GPU KV + Host-UVA refine, 4096B aligned) and block counts
        cpu_bytes_to_use = int(self.extra_config["cpu_bytes_to_use"])
        world_size = vllm_config.parallel_config.world_size
        budget_per_worker = cpu_bytes_to_use // world_size

        if self.partition_by_group:
            cacheable_groups = {
                i: group
                for i, group in enumerate(kv_cache_config.kv_cache_groups)
                if group.kv_cache_spec.prefix_cacheable
            }
            mamba_groups: set[int] = set()
            mamba_spec: MambaSpec | None = None
            for i, group in cacheable_groups.items():
                spec = group.kv_cache_spec
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = next(iter(spec.kv_cache_specs.values()))
                if isinstance(spec, MambaSpec):
                    mamba_groups.add(i)
                    mamba_spec = spec

            for gid in list(self.cpu_group_page_sizes):
                extra = self.refine_plan.group_extra_bytes.get(gid, 0)
                self.cpu_group_page_sizes[gid] = _align_up(
                    self.cpu_group_page_sizes[gid] + extra, self.page_align_bytes
                )

            self.cpu_page_size_per_worker = sum(self.cpu_group_page_sizes.values())
            token_page = sum(
                page
                for i, page in self.cpu_group_page_sizes.items()
                if i not in mamba_groups
            )
            state_page = sum(self.cpu_group_page_sizes[i] for i in mamba_groups)
            assert mamba_spec is not None
            block_size = mamba_spec.block_size * self.block_size_factor
            alignment_tokens = block_size

            def state_slots(num_token_blocks: int) -> int:
                return mamba_state_slots(
                    num_token_blocks,
                    block_size,
                    alignment_tokens,
                    mamba_spec,
                    self.retention_interval,
                    self.state_slots_reference_tokens,
                )

            def bytes_per_worker(num_token_blocks: int) -> int:
                return (
                    num_token_blocks * token_page
                    + state_slots(num_token_blocks) * state_page
                )

            num_blocks = 0
            if token_page + state_page > 0:
                num_blocks = budget_per_worker // (token_page + state_page)
                while bytes_per_worker(num_blocks + 1) <= budget_per_worker:
                    num_blocks += 1
                while num_blocks > 0 and bytes_per_worker(num_blocks) > budget_per_worker:
                    num_blocks -= 1
            if num_blocks < 1:
                raise ValueError(
                    f"HoneycombTieredOffloadingSpec: cpu_bytes_to_use={cpu_bytes_to_use} "
                    f"is too small for even 1 grouped block (token_page={token_page} B/rank, "
                    f"state_page={state_page} B/rank, world_size={world_size})"
                )
            self.num_blocks = num_blocks
            for gid in self.cpu_group_page_sizes:
                self.cpu_group_num_blocks[gid] = (
                    state_slots(num_blocks) if gid in mamba_groups else num_blocks
                )
            if self.persistent_layout is not None:
                self.persistent_layout["group_pages"] = dict(self.cpu_group_page_sizes)
                self.persistent_layout["honeycomb_refine"] = self.refine_plan.signature
        else:
            total_extra = sum(self.refine_plan.group_extra_bytes.values())
            self.cpu_page_size_per_worker = _align_up(
                self.cpu_page_size_per_worker + total_extra, self.page_align_bytes
            )
            kv_bytes_per_block = self.cpu_page_size_per_worker * world_size
            self.num_blocks = (
                cpu_bytes_to_use // kv_bytes_per_block if kv_bytes_per_block > 0 else 0
            )
            if self.num_blocks < 1:
                raise ValueError(
                    f"HoneycombTieredOffloadingSpec: cpu_bytes_to_use={cpu_bytes_to_use} "
                    f"too small for 1 block ({kv_bytes_per_block} B)"
                )

        self.layout_hash: str = _compute_dp_invariant_layout_hash(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            partition_by_group=self.partition_by_group,
            block_size_factor=self.block_size_factor,
            cpu_group_page_sizes=self.cpu_group_page_sizes,
            cpu_page_size_per_worker=self.cpu_page_size_per_worker,
            refine_plan=self.refine_plan,
        )

        logger.info(
            "HoneycombTieredOffloadingSpec: partitioned=%s, num_blocks=%d, "
            "cpu_page_per_worker=%.2f MiB, refine=%s, group_pages=%s, "
            "group_blocks=%s, layout_hash=%s",
            self.partition_by_group,
            self.num_blocks,
            self.cpu_page_size_per_worker / (1 << 20),
            self.refine_plan.signature,
            self.cpu_group_page_sizes,
            self.cpu_group_num_blocks,
            self.layout_hash[:12],
        )

    def _partition_flash_ring_max_bytes(self, total_max_bytes: int) -> dict[int, int]:
        """Partition Flash Ring max_bytes proportionally across KV groups."""
        world_size = self.vllm_config.parallel_config.world_size
        weights = {
            gid: max(1, self.cpu_group_num_blocks[gid] * self.cpu_group_page_sizes[gid])
            for gid in self.cpu_group_page_sizes
        }
        total_w = sum(weights.values())
        out: dict[int, int] = {}
        for gid, w in weights.items():
            row_stride = _align_up(self.cpu_group_page_sizes[gid] * world_size, 4096)
            share = int(total_max_bytes * (w / total_w))
            # Guarantee at least 1 slot per group
            out[gid] = max(row_stride, (share // row_stride) * row_stride)
        return out

    def _prepare_tier_config(
        self,
        raw_cfg: dict[str, Any],
        group_idx: int,
        group_max_bytes_map: dict[int, int] | None,
    ) -> dict[str, Any]:
        cfg = raw_cfg.copy()
        if cfg.get("type") == "honeycomb_flash_ring":
            cfg.setdefault("group_idx", group_idx)
            cfg.setdefault("layout_hash", self.layout_hash)
            if group_max_bytes_map is not None and group_idx in group_max_bytes_map:
                cfg["max_bytes"] = group_max_bytes_map[group_idx]
        return cfg

    @override
    def _get_grouped_manager(self, enable_events: bool) -> OffloadingManager:
        if int(self.extra_config.get("store_threshold", 0)) >= 2:
            raise ValueError(
                "store_threshold is not supported for HoneycombTieredOffloadingSpec"
            )
        # Precompute proportional per-group Flash Ring budgets
        per_tier_budgets: list[dict[int, int] | None] = []
        for cfg in self.secondary_tier_configs:
            if cfg.get("type") == "honeycomb_flash_ring" and "max_bytes" in cfg:
                per_tier_budgets.append(
                    self._partition_flash_ring_max_bytes(int(cfg["max_bytes"]))
                )
            else:
                per_tier_budgets.append(None)

        with ExitStack() as cleanup:
            regions = self._create_group_regions(None)
            for region in regions.values():
                cleanup.callback(region.cleanup)
                region.unlink()
            managers: dict[int, OffloadingManager] = {}
            for group, region in regions.items():
                primary = CPUPrimaryTierOffloadingManager(
                    num_blocks=self.cpu_group_num_blocks[group],
                    cache_policy=self.eviction_policy,  # type: ignore[arg-type]
                    enable_events=enable_events,
                    mmap_region=region,
                )
                cleanup.callback(primary.shutdown)
                tiers = []
                for cfg, budget_map in zip(self.secondary_tier_configs, per_tier_budgets):
                    tier_cfg = self._prepare_tier_config(cfg, group, budget_map)
                    tier = SecondaryTierFactory.create_secondary_tier(
                        tier_cfg, primary.get_kv_memoryview(), self
                    )
                    cleanup.callback(tier.shutdown)
                    tiers.append(tier)
                managers[group] = TieringOffloadingManager(
                    primary_tier=primary,
                    secondary_tiers=tiers,
                    enable_events=enable_events,
                )
            manager = GroupedCPUOffloadingManager(managers)
            cleanup.pop_all()
            return manager

    @override
    def get_manager(self) -> OffloadingManager:
        if self._manager is not None:
            return self._manager
        if self.partition_by_group:
            return super().get_manager()

        # Unpartitioned mode: inject group_idx=0 and layout_hash into honeycomb_flash_ring
        orig_cfgs = self.secondary_tier_configs
        self.secondary_tier_configs = [
            self._prepare_tier_config(cfg, 0, None) for cfg in orig_cfgs
        ]
        try:
            return super().get_manager()
        finally:
            self.secondary_tier_configs = orig_cfgs

    @override
    def create_handlers(self, kv_caches: CanonicalKVCaches) -> CpuGpuOffloadingHandlers:
        handlers = super().create_handlers(kv_caches)
        if not self.refine_plan.has_refine:
            return handlers

        g2c = handlers.gpu_to_cpu_handler
        c2g = handlers.cpu_to_gpu_handler
        assert isinstance(g2c, SingleDirectionOffloadingHandler)
        assert isinstance(c2g, SingleDirectionOffloadingHandler)

        # Carve Host-UVA refine CPU views from the tail of each refine group's SharedOffloadRegion
        refine_cpu_layer_views: dict[int, list[torch.Tensor]] = {}
        for gid, gs in self.refine_plan.groups.items():
            if self.partition_by_group:
                region = g2c._group_mmap_regions.get(gid)
            else:
                region = g2c._mmap_region
            if region is None:
                raise RuntimeError(
                    f"honeycomb_kv: missing SharedOffloadRegion for refine group {gid}"
                )
            per_layer_cpu_b = gs.per_layer_gpu_block_bytes * self.block_size_factor
            layer_views = [
                region.create_next_view(per_layer_cpu_b) for _ in gs.layer_names
            ]
            refine_cpu_layer_views[gid] = layer_views

        # Transfer ownership of mmap regions cleanly to the wrapped gpu_to_cpu handler
        mmap_region = g2c._mmap_region
        group_mmap_regions = dict(g2c._group_mmap_regions)
        g2c._mmap_region = None
        g2c._group_mmap_regions = {}

        num_gpu_blocks = int(self.kv_cache_config.num_blocks)

        handlers.gpu_to_cpu_handler = HoneycombOffloadingHandler(
            gpu_tensors=list(g2c.src_tensors),
            cpu_tensors=list(g2c.dst_tensors),
            block_size_factor=self.block_size_factor,
            kv_cache_groups_data_refs=g2c.kv_cache_groups_data_refs,
            gpu_to_cpu=True,
            refine_plan=self.refine_plan,
            refine_cpu_layer_views=refine_cpu_layer_views,
            num_gpu_blocks=num_gpu_blocks,
            mmap_region=mmap_region,
            group_mmap_regions=group_mmap_regions,
        )
        handlers.cpu_to_gpu_handler = HoneycombOffloadingHandler(
            gpu_tensors=list(c2g.dst_tensors),
            cpu_tensors=list(c2g.src_tensors),
            block_size_factor=self.block_size_factor,
            kv_cache_groups_data_refs=c2g.kv_cache_groups_data_refs,
            gpu_to_cpu=False,
            refine_plan=self.refine_plan,
            refine_cpu_layer_views=refine_cpu_layer_views,
            num_gpu_blocks=num_gpu_blocks,
        )
        return handlers
