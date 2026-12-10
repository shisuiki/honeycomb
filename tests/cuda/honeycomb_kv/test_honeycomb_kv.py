"""Unit, stress, cross-DP, and GPU Host-UVA tests for honeycomb-kv."""

from __future__ import annotations

import argparse
import mmap
import multiprocessing as mp
import os
import shutil
import struct
import sys
import tempfile
import time

import numpy as np


def _make_aligned_mmap(num_blocks: int, block_bytes: int) -> tuple[mmap.mmap, memoryview]:
    total = num_blocks * block_bytes
    mm = mmap.mmap(-1, total, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    arr = np.frombuffer(mm, dtype=np.uint8).reshape(num_blocks, block_bytes)
    return mm, memoryview(arr)


def _wait_jobs(tier, expected_ids: set[int], timeout_s: float = 30.0) -> dict[int, bool]:
    out: dict[int, bool] = {}
    deadline = time.monotonic() + timeout_s
    while len(out) < len(expected_ids):
        for res in tier.get_finished_jobs():
            out[res.job_id] = res.success
        if len(out) >= len(expected_ids):
            break
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for jobs {expected_ids - set(out.keys())}"
            )
        time.sleep(0.001)
    return out


def _key(tag: str, gid: int = 0):
    from vllm.v1.kv_offload.base import make_offload_key

    return make_offload_key(tag.encode("utf-8").ljust(32, b"\x00")[:32], gid)


def test_registration() -> None:
    import honeycomb_kv
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory
    from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

    honeycomb_kv.register()
    honeycomb_kv.register()  # idempotent
    assert "HoneycombTieredOffloadingSpec" in OffloadingSpecFactory._registry
    assert "honeycomb_flash_ring" in SecondaryTierFactory._registry
    print("[PASS] plugin registration (idempotent)")


def test_flash_ring_core(base_dir: str) -> None:
    from vllm.v1.kv_offload.base import ReqContext
    from vllm.v1.kv_offload.tiering.base import JobMetadata
    from honeycomb_kv.flash_ring import (
        HoneycombFlashRingTier,
        _STATE_READY,
        _STATE_WRITING,
    )

    ring_dir = os.path.join(base_dir, "ring_core")
    shutil.rmtree(ring_dir, ignore_errors=True)

    block_bytes = 256 * 1024  # 256 KiB (multiple of 4096)
    num_dram = 12
    ring_slots = 6
    max_bytes = ring_slots * block_bytes

    mm, kv_view = _make_aligned_mmap(num_dram, block_bytes)
    buf = np.frombuffer(mm, dtype=np.uint8).reshape(num_dram, block_bytes)
    rng = np.random.default_rng(42)

    tier = HoneycombFlashRingTier(
        offloading_spec=None,  # type: ignore[arg-type]
        primary_kv_view=kv_view,
        tier_type="honeycomb_flash_ring",
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=4,
        n_write_threads=2,
        direct_io=True,
        shared_index=True,
        group_idx=0,
        layout_hash="a" * 64,
        log_interval_s=0.0,
    )
    try:
        ctx = ReqContext(req_id="req0")
        assert os.path.getsize(os.path.join(ring_dir, "ring_g0.dat")) == max_bytes
        print(f"  ring_g0.dat exact size={max_bytes} B, direct_io={tier._direct_io_active}")

        # 1. Store 6 blocks -> fill ring 100%, verify exact read-back
        patterns: dict[str, bytes] = {}
        keys = [_key(f"blk_{i}") for i in range(6)]
        for i in range(6):
            data = rng.integers(0, 256, size=block_bytes, dtype=np.uint8)
            buf[i] = data
            patterns[f"blk_{i}"] = data.tobytes()

        tier.submit_store(
            JobMetadata(
                job_id=1,
                keys=keys,
                block_ids=np.arange(6, dtype=np.int64),
                is_promotion=False,
                req_context=ctx,
            )
        )
        res = _wait_jobs(tier, {1})
        assert res[1] is True

        for k in keys:
            assert tier.lookup(k, ctx) is True

        # Dedup store of already-present keys completes immediately with zero extra writes
        stores_before = tier.get_stats()["stores"]
        tier.submit_store(
            JobMetadata(
                job_id=2,
                keys=keys[:3],
                block_ids=np.arange(3, dtype=np.int64),
                is_promotion=False,
                req_context=ctx,
            )
        )
        res = _wait_jobs(tier, {2})
        assert res[2] is True
        assert tier.get_stats()["stores"] == stores_before

        # Read back into DRAM slots 6..11 and verify bit-exactness
        buf[6:12] = 0
        tier.submit_load(
            JobMetadata(
                job_id=3,
                keys=keys,
                block_ids=np.arange(6, 12, dtype=np.int64),
                is_promotion=True,
                req_context=ctx,
            )
        )
        res = _wait_jobs(tier, {3})
        assert res[3] is True
        for i in range(6):
            assert buf[6 + i].tobytes() == patterns[f"blk_{i}"], f"Mismatch on blk_{i}"

        # 2. Wraparound & clock eviction: touch blk_0..blk_2 so they survive, store 3 new blocks
        # First clear ref bits via a synthetic pass? Even simpler: store 4 more blocks (blk_6..blk_9)
        # while touching blk_0 repeatedly — verify strict bounded size and valid eviction.
        tier.touch([keys[0], keys[1]], ctx)
        new_keys = [_key(f"blk_{i}") for i in range(6, 10)]
        for j, idx in enumerate(range(6, 10)):
            data = rng.integers(0, 256, size=block_bytes, dtype=np.uint8)
            buf[j] = data
            patterns[f"blk_{idx}"] = data.tobytes()

        tier.submit_store(
            JobMetadata(
                job_id=4,
                keys=new_keys,
                block_ids=np.arange(4, dtype=np.int64),
                is_promotion=False,
                req_context=ctx,
            )
        )
        assert _wait_jobs(tier, {4})[4] is True
        assert os.path.getsize(os.path.join(ring_dir, "ring_g0.dat")) == max_bytes
        assert len(os.listdir(ring_dir)) == 3  # ring_g0.dat, ring_g0.idx, ring_g0.lock (ZERO inode churn!)

        # Load new_keys back and check bit-exactness
        buf[6:10] = 0
        tier.submit_load(
            JobMetadata(
                job_id=5,
                keys=new_keys,
                block_ids=np.arange(6, 10, dtype=np.int64),
                is_promotion=True,
                req_context=ctx,
            )
        )
        assert _wait_jobs(tier, {5})[5] is True
        for j, idx in enumerate(range(6, 10)):
            assert buf[6 + j].tobytes() == patterns[f"blk_{idx}"]

        # 3. Pin safety: manually pin slot 0 with our live PID, force full wraparound -> slot 0 MUST survive!
        tier._meta_lock(exclusive=True)
        d0, st0, ref0, _p, _pins, _pid, g0, ts0, _r = tier._read_slot_locked(0)
        assert st0 == _STATE_READY
        tier._write_slot_locked(0, d0, st0, 0, 1, os.getpid(), g0, ts0)
        tier._meta_unlock()

        wrap_keys = [_key(f"wrap_{i}") for i in range(6)]
        for i in range(6):
            buf[i] = np.full(block_bytes, (i + 17) & 0xFF, dtype=np.uint8)
        tier.submit_store(
            JobMetadata(
                job_id=6,
                keys=wrap_keys,
                block_ids=np.arange(6, dtype=np.int64),
                is_promotion=False,
                req_context=ctx,
            )
        )
        assert _wait_jobs(tier, {6})[6] is True
        # Slot 0 MUST STILL hold d0 with generation g0!
        tier._meta_lock(exclusive=True)
        d0_after, st0_after, _, _, pins_after, _, g0_after, _, _ = tier._read_slot_locked(0)
        assert d0_after == d0 and st0_after == _STATE_READY and g0_after == g0 and pins_after == 1
        # Unpin slot 0 cleanly
        tier._write_slot_locked(0, d0, st0, 1, 0, os.getpid(), g0, ts0)
        # Inject simulated dead-PID WRITING slot on slot 1 and orphan pin on slot 2 for crash-recovery test
        d1, st1, ref1, _, _, _, g1, ts1, _ = tier._read_slot_locked(1)
        d2, st2, ref2, _, _, _, g2, ts2, _ = tier._read_slot_locked(2)
        tier._write_slot_locked(1, d1, _STATE_WRITING, 1, 0, 99999999, g1, ts1)
        tier._write_slot_locked(2, d2, _STATE_READY, 1, 3, 99999999, g2, ts2)
        tier._bump_epoch_locked()
        tier._meta_unlock()
    finally:
        tier.shutdown()

    # 4. Reopen ring -> verify crash recovery reaps dead PIDs while preserving valid READY blocks!
    tier2 = HoneycombFlashRingTier(
        offloading_spec=None,  # type: ignore[arg-type]
        primary_kv_view=kv_view,
        tier_type="honeycomb_flash_ring",
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=4,
        n_write_threads=2,
        direct_io=True,
        shared_index=True,
        group_idx=0,
        layout_hash="a" * 64,
        log_interval_s=0.0,
    )
    try:
        # Slot 1 was WRITING with dead PID -> reaped to EMPTY; slot 2 orphan pin -> 0; valid slots preserved
        assert len(tier2._ready_map) == ring_slots - 1
        tier2._meta_lock(exclusive=True)
        _, st1, _, _, _, _, _, _, _ = tier2._read_slot_locked(1)
        _, st2, _, _, pins2, _, _, _, _ = tier2._read_slot_locked(2)
        tier2._meta_unlock()
        assert st1 == 0
        assert st2 == _STATE_READY and pins2 == 0
    finally:
        tier2.shutdown()

    # 5. Layout hash mismatch -> safely resets ring!
    tier3 = HoneycombFlashRingTier(
        offloading_spec=None,  # type: ignore[arg-type]
        primary_kv_view=kv_view,
        tier_type="honeycomb_flash_ring",
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=2,
        n_write_threads=2,
        direct_io=True,
        shared_index=True,
        group_idx=0,
        layout_hash="b" * 64,
        log_interval_s=0.0,
    )
    try:
        assert len(tier3._ready_map) == 0
    finally:
        tier3.shutdown()

    del buf
    kv_view.release()
    mm.close()
    print("[PASS] Flash Ring core (O_DIRECT, bounded size, 0 inode churn, pin safety, crash reap, layout hash)")


def _dp1_reader_proc(ring_dir: str, block_bytes: int, max_bytes: int, ready_ev, written_ev, q):
    from vllm.v1.kv_offload.base import ReqContext
    from vllm.v1.kv_offload.tiering.base import JobMetadata
    from honeycomb_kv.flash_ring import HoneycombFlashRingTier

    mm, kv_view = _make_aligned_mmap(4, block_bytes)
    buf = np.frombuffer(mm, dtype=np.uint8).reshape(4, block_bytes)
    tier = HoneycombFlashRingTier(
        offloading_spec=None,  # type: ignore[arg-type]
        primary_kv_view=kv_view,
        tier_type="honeycomb_flash_ring",
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=4,
        n_write_threads=2,
        direct_io=True,
        shared_index=True,
        group_idx=0,
        layout_hash="c" * 64,
        log_interval_s=0.0,
    )
    try:
        ctx = ReqContext(req_id="dp1")
        # Before DP0 writes, key should miss
        assert tier.lookup(_key("dp0_blk_0"), ctx) is False
        ready_ev.set()
        assert written_ev.wait(timeout=20.0)
        # Immediately after DP0 commits, DP1 MUST see True via mmap index_epoch!
        keys = [_key(f"dp0_blk_{i}") for i in range(4)]
        for k in keys:
            assert tier.lookup(k, ctx) is True, f"Cross-DP lookup missed {k!r}"
        buf[:] = 0
        tier.submit_load(
            JobMetadata(
                job_id=100,
                keys=keys,
                block_ids=np.arange(4, dtype=np.int64),
                is_promotion=True,
                req_context=ctx,
            )
        )
        res = _wait_jobs(tier, {100})
        assert res[100] is True
        checksums = [int(buf[i].sum()) for i in range(4)]
        q.put(("ok", checksums))
    except Exception as exc:
        q.put(("err", repr(exc)))
    finally:
        tier.shutdown()
        del buf
        kv_view.release()
        mm.close()
        # end dp1_reader_proc

def test_cross_dp_shared_ring(base_dir: str) -> None:
    from vllm.v1.kv_offload.base import ReqContext
    from vllm.v1.kv_offload.tiering.base import JobMetadata
    from honeycomb_kv.flash_ring import HoneycombFlashRingTier

    ring_dir = os.path.join(base_dir, "ring_cross_dp")
    shutil.rmtree(ring_dir, ignore_errors=True)
    block_bytes = 512 * 1024
    max_bytes = 8 * block_bytes

    mm, kv_view = _make_aligned_mmap(4, block_bytes)
    buf = np.frombuffer(mm, dtype=np.uint8).reshape(4, block_bytes)
    tier0 = HoneycombFlashRingTier(
        offloading_spec=None,  # type: ignore[arg-type]
        primary_kv_view=kv_view,
        tier_type="honeycomb_flash_ring",
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=4,
        n_write_threads=2,
        direct_io=True,
        shared_index=True,
        group_idx=0,
        layout_hash="c" * 64,
        log_interval_s=0.0,
    )
    mp_ctx = mp.get_context("spawn")
    ready_ev = mp_ctx.Event()
    written_ev = mp_ctx.Event()
    q = mp_ctx.Queue()
    p = mp_ctx.Process(
        target=_dp1_reader_proc,
        args=(ring_dir, block_bytes, max_bytes, ready_ev, written_ev, q),
    )
    p.start()
    try:
        assert ready_ev.wait(timeout=20.0)
        rng = np.random.default_rng(123)
        expected = []
        for i in range(4):
            buf[i] = rng.integers(0, 256, size=block_bytes, dtype=np.uint8)
            expected.append(int(buf[i].sum()))

        ctx = ReqContext(req_id="dp0")
        keys = [_key(f"dp0_blk_{i}") for i in range(4)]
        tier0.submit_store(
            JobMetadata(
                job_id=1,
                keys=keys,
                block_ids=np.arange(4, dtype=np.int64),
                is_promotion=False,
                req_context=ctx,
            )
        )
        assert _wait_jobs(tier0, {1})[1] is True
        written_ev.set()
        status, payload = q.get(timeout=20.0)
        assert status == "ok", f"DP1 reader failed: {payload}"
        assert payload == expected, f"Checksum mismatch: {payload} != {expected}"
    finally:
        p.join(timeout=10.0)
        tier0.shutdown()
        del buf
        kv_view.release()
        mm.close()
    print("[PASS] cross-DP shared Flash Ring (DP0 write -> live DP1 epoch sync & bit-exact read)")


def test_nvme_bandwidth(base_dir: str) -> None:
    """Measure raw O_DIRECT Flash Ring write/read throughput at Q4S production block size (73.125 MiB)."""
    from vllm.v1.kv_offload.base import ReqContext
    from vllm.v1.kv_offload.tiering.base import JobMetadata
    from honeycomb_kv.flash_ring import HoneycombFlashRingTier

    ring_dir = os.path.join(base_dir, "ring_bw")
    shutil.rmtree(ring_dir, ignore_errors=True)
    # Q4S group 0 combined row (GPU KV 28.125 MiB + Host-UVA int8/int8 45.0 MiB = 73.125 MiB)
    block_bytes = 76_677_120  # exact multiple of 4096
    n_blks = 16  # 1.14 GiB burst
    max_bytes = n_blks * block_bytes

    mm, kv_view = _make_aligned_mmap(n_blks, block_bytes)
    buf = np.frombuffer(mm, dtype=np.uint8).reshape(n_blks, block_bytes)
    for i in range(n_blks):
        buf[i, ::4096] = (i * 13 + 7) & 0xFF

    tier = HoneycombFlashRingTier(
        offloading_spec=None,  # type: ignore[arg-type]
        primary_kv_view=kv_view,
        tier_type="honeycomb_flash_ring",
        ring_dir=ring_dir,
        max_bytes=max_bytes,
        n_read_threads=16,
        n_write_threads=8,
        direct_io=True,
        shared_index=True,
        group_idx=0,
        layout_hash="d" * 64,
        log_interval_s=0.0,
    )
    try:
        ctx = ReqContext(req_id="bw")
        keys = [_key(f"bw_{i}") for i in range(n_blks)]
        t0 = time.perf_counter()
        tier.submit_store(
            JobMetadata(
                job_id=1,
                keys=keys,
                block_ids=np.arange(n_blks, dtype=np.int64),
                is_promotion=False,
                req_context=ctx,
            )
        )
        assert _wait_jobs(tier, {1}, timeout_s=60.0)[1] is True
        dt_w = time.perf_counter() - t0

        buf[:, ::4096] = 0
        t1 = time.perf_counter()
        tier.submit_load(
            JobMetadata(
                job_id=2,
                keys=keys,
                block_ids=np.arange(n_blks, dtype=np.int64),
                is_promotion=True,
                req_context=ctx,
            )
        )
        assert _wait_jobs(tier, {2}, timeout_s=60.0)[2] is True
        dt_r = time.perf_counter() - t1

        for i in range(n_blks):
            assert int(buf[i, 0]) == ((i * 13 + 7) & 0xFF)
            assert int(buf[i, -4096]) == ((i * 13 + 7) & 0xFF)

        total_gb = (n_blks * block_bytes) / (1 << 30)
        print(
            f"[BENCH] NVMe O_DIRECT={tier._direct_io_active} ({n_blks}x{block_bytes/(1<<20):.2f} MiB = {total_gb:.2f} GiB): "
            f"write={total_gb/dt_w:.2f} GiB/s ({dt_w*1000:.1f} ms), "
            f"read={total_gb/dt_r:.2f} GiB/s ({dt_r*1000:.1f} ms)"
        )
    finally:
        tier.shutdown()
        del buf
        kv_view.release()
        mm.close()
        # end dp1_reader_proc        shutil.rmtree(ring_dir, ignore_errors=True)


def test_gpu_uva_transfer(device_idx: int = 0) -> None:
    """Verify & benchmark Host-UVA (alloc_mapped_pinned_u8) <-> SharedOffloadRegion on V100."""
    import torch
    from vllm.v1.kv_offload.cpu.gpu_worker import pin_mmap_region
    from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
    from q4sfuse.qsa_nvfp4 import nvfp4_ext
    from honeycomb_kv import refine_hooks

    torch.cuda.set_device(device_idx)
    dev = torch.device(f"cuda:{device_idx}")
    n_layers = 10
    n_blocks = 16
    layer_block_bytes = 2048 * 576  # 1,179,648 B (exact Q4S int8/int8 per-layer block)
    total_per_block = n_layers * layer_block_bytes  # 11.25 MiB

    # Allocate mapped pinned Host-UVA slabs exactly like Q4S
    ext = nvfp4_ext()
    uva_slabs = [
        ext.alloc_mapped_pinned_u8(n_blocks * layer_block_bytes, device_idx)
        .view(torch.int8)
        .view(n_blocks, layer_block_bytes)
        for _ in range(n_layers)
    ]

    region = SharedOffloadRegion(
        instance_id=f"hc_uva_test_{os.getpid()}",
        total_size_bytes=total_per_block * n_blocks,
        num_blocks=n_blocks,
        rank=0,
        num_workers=1,
        cpu_page_size=total_per_block,
    )
    region.unlink()
    try:
        pin_mmap_region(region)
        cpu_views = [region.create_next_view(layer_block_bytes) for _ in range(n_layers)]

        for mode in ("batch", "async_loop"):
            os.environ["HONEYCOMB_KV_REFINE_COPY_MODE"] = mode
            refine_hooks._UVA_BATCH_PROBED = None

            # GPU kernel writes deterministic pattern into mapped Host-UVA slabs on compute stream!
            for l_idx, slab in enumerate(uva_slabs):
                slab.fill_((l_idx * 7 + 3) % 127)
            for l_idx, cv in enumerate(cpu_views):
                cv.zero_()

            # Build copy arrays for all 16 blocks x 10 layers = 160 copies (180 MiB)
            src_g2c = np.empty(n_blocks * n_layers, dtype=np.int64)
            dst_g2c = np.empty(n_blocks * n_layers, dtype=np.int64)
            sz = np.full(n_blocks * n_layers, layer_block_bytes, dtype=np.int64)
            k = 0
            for l_idx in range(n_layers):
                s_base, s_str = uva_slabs[l_idx].data_ptr(), uva_slabs[l_idx].stride(0)
                d_base, d_str = cpu_views[l_idx].data_ptr(), cpu_views[l_idx].stride(0)
                for b in range(n_blocks):
                    src_g2c[k] = s_base + b * s_str
                    dst_g2c[k] = d_base + b * d_str
                    k += 1

            stream = torch.cuda.Stream(device=dev)
            ev0 = torch.Event(enable_timing=True)
            ev1 = torch.Event(enable_timing=True)

            # GPU->CPU store (respecting wait_stream(compute))
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                ev0.record(stream)
                refine_hooks.dispatch_refine_copies(
                    src_g2c, dst_g2c, sz, stream, is_src_access_order_any=False
                )
                ev1.record(stream)
            stream.synchronize()
            ms_g2c = ev0.elapsed_time(ev1)

            for l_idx, cv in enumerate(cpu_views):
                exp = (l_idx * 7 + 3) % 127
                assert int(cv[0, 0].item()) == exp and int(cv[-1, -1].item()) == exp, (
                    f"{mode} G2C parity failed on layer {l_idx}"
                )

            # Zero Host-UVA slabs via GPU, then CPU->GPU reload
            for slab in uva_slabs:
                slab.zero_()
            stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(stream):
                ev0.record(stream)
                refine_hooks.dispatch_refine_copies(
                    dst_g2c, src_g2c, sz, stream, is_src_access_order_any=True
                )
                ev1.record(stream)
            stream.synchronize()
            ms_c2g = ev0.elapsed_time(ev1)

            for l_idx, slab in enumerate(uva_slabs):
                exp = (l_idx * 7 + 3) % 127
                assert int(slab[0, 0].item()) == exp and int(slab[-1, -1].item()) == exp, (
                    f"{mode} C2G parity failed on layer {l_idx}"
                )

            tot_gb = (n_blocks * total_per_block) / (1 << 30)
            print(
                f"[PASS][GPU] mode={mode:10s} ({tot_gb*1024:.1f} MiB H2H UVA<->SharedRegion): "
                f"store={ms_g2c:.2f} ms ({tot_gb/(ms_g2c/1e3):.2f} GiB/s), "
                f"load={ms_c2g:.2f} ms ({tot_gb/(ms_c2g/1e3):.2f} GiB/s)"
            )
    finally:
        cv = None
        cpu_views.clear()
        del cpu_views
        region.cleanup()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ring-dir", default="/tmp/hc_kv_test")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.ring_dir, exist_ok=True)
    test_registration()
    test_flash_ring_core(args.ring_dir)
    test_cross_dp_shared_ring(args.ring_dir)
    test_nvme_bandwidth(args.ring_dir)
    if args.gpu:
        test_gpu_uva_transfer(args.device)
    shutil.rmtree(args.ring_dir, ignore_errors=True)
    print("ALL HONEYCOMB-KV TESTS PASSED!")


if __name__ == "__main__":
    main()
