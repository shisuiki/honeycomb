"""CPU unit tests for honeycomb_kv.flash_ring (runs on Linux & macOS without vLLM or GPU)."""

from __future__ import annotations

import struct
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _ensure_vllm_kv_offload_stub() -> None:
    """Install minimal vllm.v1.kv_offload stubs only when 1Cat-vLLM is absent."""
    if "vllm.v1.kv_offload.tiering.base" in sys.modules:
        return
    try:
        __import__("vllm.v1.kv_offload.tiering.base")
        return
    except ModuleNotFoundError:
        pass

    vllm_mod = types.ModuleType("vllm")
    v1_mod = types.ModuleType("vllm.v1")
    kv_mod = types.ModuleType("vllm.v1.kv_offload")
    base_mod = types.ModuleType("vllm.v1.kv_offload.base")
    tiering_mod = types.ModuleType("vllm.v1.kv_offload.tiering")
    tbase_mod = types.ModuleType("vllm.v1.kv_offload.tiering.base")

    OffloadKey = bytes

    @dataclass
    class ReqContext:
        req_id: str = "req0"

    class RequestOffloadingContext:
        pass

    @dataclass
    class JobMetadata:
        job_id: int
        keys: list[OffloadKey]
        block_ids: Any
        is_promotion: bool
        req_context: ReqContext | None = None

    @dataclass
    class JobResult:
        job_id: int
        success: bool

    class SecondaryTierManager:
        def __init__(
            self,
            offloading_spec: Any = None,
            primary_kv_view: Any = None,
            tier_type: str = "",
            **kwargs: Any,
        ) -> None:
            self.offloading_spec = offloading_spec
            self.primary_kv_view = primary_kv_view
            self.tier_type = tier_type

    base_mod.OffloadKey = OffloadKey
    base_mod.ReqContext = ReqContext
    base_mod.RequestOffloadingContext = RequestOffloadingContext
    base_mod.make_offload_key = lambda h, gid=0: bytes(h) + struct.pack("<I", int(gid))

    tbase_mod.JobId = int
    tbase_mod.JobMetadata = JobMetadata
    tbase_mod.JobResult = JobResult
    tbase_mod.SecondaryTierManager = SecondaryTierManager

    sys.modules["vllm"] = vllm_mod
    sys.modules["vllm.v1"] = v1_mod
    sys.modules["vllm.v1.kv_offload"] = kv_mod
    sys.modules["vllm.v1.kv_offload.base"] = base_mod
    sys.modules["vllm.v1.kv_offload.tiering"] = tiering_mod
    sys.modules["vllm.v1.kv_offload.tiering.base"] = tbase_mod


def _make_aligned_view(num_blocks: int, block_bytes: int) -> tuple[np.ndarray, memoryview]:
    arr = np.zeros((num_blocks, block_bytes), dtype=np.uint8)
    return arr, memoryview(arr)


def _wait_jobs(tier: Any, expected_ids: set[int], timeout_s: float = 15.0) -> dict[int, bool]:
    out: dict[int, bool] = {}
    deadline = time.monotonic() + timeout_s
    while len(out) < len(expected_ids):
        for res in tier.get_finished_jobs():
            out[res.job_id] = res.success
        if len(out) >= len(expected_ids):
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"Timed out waiting for jobs {expected_ids - set(out)}")
        time.sleep(0.001)
    return out


def test_flash_ring_bounded_store_load_evict_and_restart(tmp_path: Path) -> None:
    _ensure_vllm_kv_offload_stub()
    from honeycomb_kv.flash_ring import HoneycombFlashRingTier
    from vllm.v1.kv_offload.base import ReqContext, make_offload_key
    from vllm.v1.kv_offload.tiering.base import JobMetadata

    ring_dir = str(tmp_path / "ring")
    block_bytes = 64 * 1024
    ring_slots = 4
    max_bytes = ring_slots * block_bytes
    buf, kv_view = _make_aligned_view(10, block_bytes)
    rng = np.random.default_rng(123)

    def _k(tag: str):
        return make_offload_key(tag.encode().ljust(32, b"\x00")[:32], 0)

    tier = HoneycombFlashRingTier(
        offloading_spec=None,
        primary_kv_view=kv_view,
        tier_type="honeycomb_flash_ring",
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=2,
        n_write_threads=2,
        direct_io=False,
        shared_index=True,
        group_idx=0,
        layout_hash="b" * 64,
        log_interval_s=0.0,
    )
    try:
        ctx = ReqContext(req_id="cpu-test")
        dat_path = Path(ring_dir) / "ring_g0.dat"
        assert dat_path.stat().st_size == max_bytes

        # 1. Fill all 4 slots and verify bit-exact read-back
        keys = [_k(f"k{i}") for i in range(4)]
        patterns = {}
        for i in range(4):
            buf[i] = rng.integers(0, 256, size=block_bytes, dtype=np.uint8)
            patterns[i] = buf[i].tobytes()

        tier.submit_store(JobMetadata(1, keys, np.arange(4, dtype=np.int64), False, ctx))
        assert _wait_jobs(tier, {1})[1] is True
        assert all(tier.lookup(k, ctx) for k in keys)

        # Deduplicated store writes zero new blocks
        stores_before = tier.get_stats()["stores"]
        tier.submit_store(JobMetadata(2, keys[:2], np.arange(2, dtype=np.int64), False, ctx))
        assert _wait_jobs(tier, {2})[2] is True
        assert tier.get_stats()["stores"] == stores_before

        buf[4:8] = 0
        tier.submit_load(JobMetadata(3, keys, np.arange(4, 8, dtype=np.int64), True, ctx))
        assert _wait_jobs(tier, {3})[3] is True
        for i in range(4):
            assert buf[4 + i].tobytes() == patterns[i]

        # 2. Store 2 new blocks -> triggers bounded clock eviction; file never grows
        new_keys = [_k("k4"), _k("k5")]
        buf[8] = rng.integers(0, 256, size=block_bytes, dtype=np.uint8)
        buf[9] = rng.integers(0, 256, size=block_bytes, dtype=np.uint8)
        p4, p5 = buf[8].tobytes(), buf[9].tobytes()
        tier.touch([keys[0]], ctx)
        tier.submit_store(JobMetadata(4, new_keys, np.array([8, 9], dtype=np.int64), False, ctx))
        assert _wait_jobs(tier, {4})[4] is True
        assert dat_path.stat().st_size == max_bytes
        assert tier.lookup(new_keys[0], ctx) and tier.lookup(new_keys[1], ctx)
        assert tier.get_stats()["evictions"] >= 2
    finally:
        tier.shutdown()

    # 3. Restart persistence & cross-instance shared mmap visibility
    buf2, kv_view2 = _make_aligned_view(4, block_bytes)
    tier2 = HoneycombFlashRingTier(
        offloading_spec=None,
        primary_kv_view=kv_view2,
        tier_type="honeycomb_flash_ring",
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=2,
        n_write_threads=1,
        direct_io=False,
        shared_index=True,
        group_idx=0,
        layout_hash="b" * 64,
        log_interval_s=0.0,
    )
    try:
        ctx2 = ReqContext(req_id="restart-test")
        assert tier2.lookup(new_keys[0], ctx2) and tier2.lookup(new_keys[1], ctx2)
        buf2[:2] = 0
        tier2.submit_load(JobMetadata(10, new_keys, np.array([0, 1], dtype=np.int64), True, ctx2))
        assert _wait_jobs(tier2, {10})[10] is True
        assert buf2[0].tobytes() == p4
        assert buf2[1].tobytes() == p5

        # Verify dead-PID reaping helper on a nonexistent PID
        from honeycomb_kv.flash_ring import _STATE_WRITING

        tier2._write_slot_locked(0, b"\xab" * 32, _STATE_WRITING, 0, 0, 99999999, 1, 0)
        reaped = tier2._reap_stale_locked()
        assert reaped >= 1
    finally:
        tier2.shutdown()
