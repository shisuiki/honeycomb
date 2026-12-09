"""Fixed-size bounded O_DIRECT Flash/NVMe Ring Pool secondary tier.

Implements ``HoneycombFlashRingTier(SecondaryTierManager)`` for 1Cat-vLLM:
  - Single preallocated fixed-size data file per KV cache group
    (``ring_g<gid>.dat``), strictly bounded by ``max_bytes`` with zero inode
    churn during serving.
  - Zero-copy Linux ``O_DIRECT`` ``os.preadv`` / ``os.pwritev`` directly into
    ``SharedOffloadRegion``'s 4096-byte-aligned pinned rows (automatic fallback
    to buffered I/O if the target filesystem does not support ``O_DIRECT``).
  - Shared mmap index (``ring_g<gid>.idx``) allowing BOTH persistence across
    restarts AND cross-DP sharing (DP0 writes are immediately visible to DP1).
  - Zero-syscall fast-path ``lookup()`` via a single 8-byte mmap ``index_epoch``
    read; ``threading.Lock`` + ``fcntl.flock`` held only during <5 us metadata
    updates (never during disk I/O).
  - Clock / second-chance eviction skipping actively pinned (reading) and
    in-flight writing slots, with generation-based ABA protection and automatic
    dead-PID reaping after crashes.
  - Dual-queue read-priority / write-priority worker thread pool so returning
    users preempt background NVMe writes.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import logging
import mmap
import os
import struct
import threading
import time
from collections import deque
from collections.abc import Collection, Iterable
from typing import TYPE_CHECKING, Any

from vllm.v1.kv_offload.base import OffloadKey, ReqContext, RequestOffloadingContext
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobMetadata,
    JobResult,
    SecondaryTierManager,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:
    logger = logging.getLogger(__name__)

_O_DIRECT = getattr(os, "O_DIRECT", 0)
_ALIGN = 4096

# Index file binary layout (little-endian)
_MAGIC = b"HCKVRNG1"
_VERSION = 1
_HEADER_FMT = "<8sIIQQQQQ32s40s"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
assert _HEADER_SIZE == 128

_EPOCH_OFFSET = struct.calcsize("<8sIIQQQQ")  # offset of index_epoch uint64 in header
_CLOCK_OFFSET = struct.calcsize("<8sIIQQQ")  # offset of clock_hand uint64 in header

# Slot record (64 bytes, little-endian)
_SLOT_FMT = "<32sBBHIIQQ4s"
_SLOT_SIZE = struct.calcsize(_SLOT_FMT)
assert _SLOT_SIZE == 64

_STATE_EMPTY = 0
_STATE_WRITING = 1
_STATE_READY = 2


def _align_up(n: int, align: int = _ALIGN) -> int:
    return ((n + align - 1) // align) * align


def _key_digest(key: OffloadKey | bytes) -> bytes:
    return hashlib.blake2b(bytes(key), digest_size=32).digest()


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _now_ms() -> int:
    return int(time.time() * 1000)


class _JobCounter:
    __slots__ = ("job_id", "_remaining", "_success", "_lock")

    def __init__(self, job_id: JobId, total: int) -> None:
        self.job_id = job_id
        self._remaining = total
        self._success = True
        self._lock = threading.Lock()

    def mark_done(self, ok: bool) -> tuple[bool, bool]:
        with self._lock:
            if not ok:
                self._success = False
            self._remaining -= 1
            return self._remaining == 0, self._success


class _PriorityIOPool:
    """Dual-queue thread pool with strict read-priority over background writes."""

    def __init__(
        self,
        n_read_threads: int,
        n_write_threads: int,
        name_prefix: str = "hc_flash_ring",
    ) -> None:
        self._load_q: deque[tuple[Any, _JobCounter]] = deque()
        self._store_q: deque[tuple[Any, _JobCounter]] = deque()
        self._finished_q: deque[tuple[JobId, bool]] = deque()
        self._finished_lock = threading.Lock()
        self._cond = threading.Condition(threading.Lock())
        self._stop = False
        self._threads: list[threading.Thread] = []

        for i in range(max(1, n_read_threads)):
            t = threading.Thread(
                target=self._worker,
                args=(True,),
                name=f"{name_prefix}_r{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

        for i in range(max(1, n_write_threads)):
            t = threading.Thread(
                target=self._worker,
                args=(False,),
                name=f"{name_prefix}_w{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def complete_immediately(self, job_id: JobId, success: bool) -> None:
        with self._finished_lock:
            self._finished_q.append((job_id, success))

    def enqueue_load(self, job_id: JobId, tasks: list[Any]) -> None:
        if not tasks:
            self.complete_immediately(job_id, True)
            return
        ctr = _JobCounter(job_id, len(tasks))
        with self._cond:
            for fn in tasks:
                self._load_q.append((fn, ctr))
            self._cond.notify(len(tasks))

    def enqueue_store(self, job_id: JobId, tasks: list[Any]) -> None:
        if not tasks:
            self.complete_immediately(job_id, True)
            return
        ctr = _JobCounter(job_id, len(tasks))
        with self._cond:
            for fn in tasks:
                self._store_q.append((fn, ctr))
            self._cond.notify(len(tasks))

    def get_finished(self) -> list[tuple[JobId, bool]]:
        out: list[tuple[JobId, bool]] = []
        with self._finished_lock:
            while self._finished_q:
                out.append(self._finished_q.popleft())
        return out

    def shutdown(self, wait: bool = True) -> None:
        with self._cond:
            self._stop = True
            self._load_q.clear()
            self._store_q.clear()
            self._cond.notify_all()
        if wait:
            for t in self._threads:
                t.join(timeout=10.0)

    def _worker(self, read_priority: bool) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(
                    lambda: self._stop or bool(self._load_q) or bool(self._store_q)
                )
                if self._stop:
                    return
                primary = self._load_q if read_priority else self._store_q
                secondary = self._store_q if read_priority else self._load_q
                if primary:
                    fn, ctr = primary.popleft()
                else:
                    fn, ctr = secondary.popleft()
            ok = True
            try:
                fn()
            except Exception as exc:
                ok = False
                logger.error("honeycomb_flash_ring: job %s I/O error: %s", ctr.job_id, exc)
            done, job_ok = ctr.mark_done(ok)
            if done:
                with self._finished_lock:
                    self._finished_q.append((ctr.job_id, job_ok))


class HoneycombFlashRingTier(SecondaryTierManager):
    """Fixed-size bounded O_DIRECT Flash/NVMe Ring Pool with shared cross-DP index."""

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str,
        ring_dir: str,
        max_bytes: int,
        n_read_threads: int = 16,
        n_write_threads: int = 8,
        direct_io: bool = True,
        shared_index: bool = True,
        group_idx: int = 0,
        layout_hash: str = "",
        log_interval_s: float = 30.0,
    ) -> None:
        super().__init__(offloading_spec, primary_kv_view, tier_type)

        assert primary_kv_view.strides is not None, (
            "primary_kv_view.strides cannot be None"
        )
        self._flat_view: memoryview = primary_kv_view.cast("B")
        self._raw_block_bytes: int = int(primary_kv_view.strides[0])
        if self._raw_block_bytes <= 0:
            raise ValueError(f"Invalid primary_kv_view row stride: {self._raw_block_bytes}")

        self._slot_stride: int = _align_up(self._raw_block_bytes, _ALIGN)
        self._max_bytes: int = int(max_bytes)
        self._num_slots: int = self._max_bytes // self._slot_stride
        if self._num_slots < 1:
            raise ValueError(
                f"honeycomb_flash_ring: max_bytes={self._max_bytes} too small for "
                f"slot_stride={self._slot_stride} (group={group_idx})"
            )
        self._ring_bytes: int = self._num_slots * self._slot_stride
        self._group_idx: int = int(group_idx)
        self._shared_index: bool = bool(shared_index)
        if (
            self._shared_index
            and self._group_idx == 0
            and not os.environ.get("PYTHONHASHSEED")
        ):
            logger.warning(
                "honeycomb_flash_ring: PYTHONHASHSEED is unset! vLLM randomizes "
                "prefix cache NONE_HASH per process, so cross-DP and restart hits "
                "will miss. Set PYTHONHASHSEED=<fixed_int> and "
                "--prefix-caching-hash-algo sha256 to enable shared ring hits."
            )
        self._pid: int = os.getpid()
        self._ring_dir: str = os.path.abspath(ring_dir)
        os.makedirs(self._ring_dir, exist_ok=True)

        # Normalize layout_hash to 32 raw bytes
        if layout_hash:
            try:
                lh_bytes = bytes.fromhex(layout_hash)
                if len(lh_bytes) != 32:
                    lh_bytes = hashlib.sha256(layout_hash.encode("utf-8")).digest()
            except ValueError:
                lh_bytes = hashlib.sha256(layout_hash.encode("utf-8")).digest()
        else:
            lh_bytes = hashlib.sha256(
                f"g{self._group_idx}:raw={self._raw_block_bytes}:stride={self._slot_stride}".encode()
            ).digest()
        self._layout_hash: bytes = lh_bytes

        self._dat_path = os.path.join(self._ring_dir, f"ring_g{self._group_idx}.dat")
        self._idx_path = os.path.join(self._ring_dir, f"ring_g{self._group_idx}.idx")
        self._lock_path = os.path.join(self._ring_dir, f"ring_g{self._group_idx}.lock")

        self._thread_lock = threading.Lock()
        self._lock_fd = os.open(self._lock_path, os.O_CREAT | os.O_RDWR, 0o644)

        self._data_fd: int = -1
        self._direct_io_active: bool = False
        self._idx_fd: int = -1
        self._idx_mm: mmap.mmap | None = None

        # Local mirrored cache of mmap index (synchronized via index_epoch)
        self._local_epoch: int = -1
        self._ready_map: dict[bytes, tuple[int, int]] = {}  # digest -> (slot_idx, gen)
        self._writing_map: dict[bytes, tuple[int, int]] = {}  # digest -> (slot_idx, gen)

        # Telemetry counters (protected by _stats_lock)
        self._stats_lock = threading.Lock()
        self._stats_lookups = 0
        self._stats_hits = 0
        self._stats_stores = 0
        self._stats_store_dedup = 0
        self._stats_loads = 0
        self._stats_evictions = 0
        self._stats_read_bytes = 0
        self._stats_write_bytes = 0
        self._stats_read_s = 0.0
        self._stats_write_s = 0.0
        self._log_interval_s = float(log_interval_s)
        self._last_log_t = time.monotonic()
        self._warned_ring_full = False

        self._open_and_init(bool(direct_io))

        self._pool = _PriorityIOPool(
            n_read_threads=int(n_read_threads),
            n_write_threads=int(n_write_threads),
            name_prefix=f"hc_ring_g{self._group_idx}",
        )

    # ------------------------------------------------------------------
    # Locking helpers (always acquire _thread_lock BEFORE flock!)
    # ------------------------------------------------------------------
    def _meta_lock(self, exclusive: bool = True) -> None:
        self._thread_lock.acquire()
        if self._shared_index:
            fcntl.flock(
                self._lock_fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            )

    def _meta_unlock(self) -> None:
        try:
            if self._shared_index:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        finally:
            self._thread_lock.release()

    # ------------------------------------------------------------------
    # Initialization & mmap index layout
    # ------------------------------------------------------------------
    def _buffer_aligned(self) -> bool:
        try:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(self._flat_view))
            return (addr % _ALIGN) == 0
        except Exception:
            return False

    def _open_data_fd(self, want_direct: bool) -> tuple[int, bool]:
        base_flags = os.O_CREAT | os.O_RDWR
        can_direct = (
            want_direct
            and _O_DIRECT != 0
            and (self._raw_block_bytes % _ALIGN) == 0
            and self._buffer_aligned()
        )
        if want_direct and _O_DIRECT != 0 and not can_direct:
            logger.warning(
                "honeycomb_flash_ring[g%d]: buffer or stride not %dB-aligned "
                "(raw_block_bytes=%d, buf_aligned=%s); using buffered I/O",
                self._group_idx,
                _ALIGN,
                self._raw_block_bytes,
                self._buffer_aligned(),
            )
        if can_direct:
            try:
                fd = os.open(self._dat_path, base_flags | _O_DIRECT, 0o644)
                return fd, True
            except OSError as exc:
                if exc.errno not in (errno.EINVAL, errno.EOPNOTSUPP):
                    raise
                logger.warning(
                    "honeycomb_flash_ring[g%d]: O_DIRECT unsupported on %s (%s); "
                    "falling back to buffered I/O",
                    self._group_idx,
                    self._dat_path,
                    exc,
                )
        fd = os.open(self._dat_path, base_flags, 0o644)
        return fd, False

    def _preallocate_data_file(self, fd: int) -> None:
        cur_size = os.fstat(fd).st_size
        if cur_size == self._ring_bytes:
            return
        if cur_size > self._ring_bytes:
            os.ftruncate(fd, self._ring_bytes)
            return
        falloc = getattr(os, "posix_fallocate", None)
        if falloc is not None:
            try:
                falloc(fd, 0, self._ring_bytes)
                return
            except OSError as exc:
                logger.debug(
                    "honeycomb_flash_ring[g%d]: posix_fallocate fallback (%s)",
                    self._group_idx,
                    exc,
                )
        os.ftruncate(fd, self._ring_bytes)

    def _open_and_init(self, want_direct: bool) -> None:
        idx_bytes = _HEADER_SIZE + self._num_slots * _SLOT_SIZE
        self._meta_lock(exclusive=True)
        try:
            self._data_fd, self._direct_io_active = self._open_data_fd(want_direct)
            self._idx_fd = os.open(self._idx_path, os.O_CREAT | os.O_RDWR, 0o644)

            reused = False
            existing_idx_size = os.fstat(self._idx_fd).st_size
            existing_dat_size = os.fstat(self._data_fd).st_size

            if existing_idx_size == idx_bytes and existing_dat_size == self._ring_bytes:
                mm = mmap.mmap(
                    self._idx_fd,
                    idx_bytes,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
                hdr = struct.unpack_from(_HEADER_FMT, mm, 0)
                (
                    magic,
                    version,
                    gid,
                    num_slots,
                    slot_stride,
                    raw_block_bytes,
                    _clock_hand,
                    _epoch,
                    layout_hash,
                    _res,
                ) = hdr
                if (
                    magic == _MAGIC
                    and version == _VERSION
                    and gid == self._group_idx
                    and num_slots == self._num_slots
                    and slot_stride == self._slot_stride
                    and raw_block_bytes == self._raw_block_bytes
                    and layout_hash == self._layout_hash
                ):
                    self._idx_mm = mm
                    reused = True
                    reaped = self._reap_stale_locked()
                    self._rebuild_local_maps_locked()
                    logger.info(
                        "honeycomb_flash_ring[g%d]: attached existing ring %s "
                        "(%d/%d ready slots, %.2f GiB, slot=%.2f MiB, direct_io=%s, reaped=%d)",
                        self._group_idx,
                        self._dat_path,
                        len(self._ready_map),
                        self._num_slots,
                        self._ring_bytes / (1 << 30),
                        self._slot_stride / (1 << 20),
                        self._direct_io_active,
                        reaped,
                    )
                else:
                    mm.close()

            if not reused:
                self._preallocate_data_file(self._data_fd)
                os.ftruncate(self._idx_fd, 0)
                os.ftruncate(self._idx_fd, idx_bytes)
                self._idx_mm = mmap.mmap(
                    self._idx_fd,
                    idx_bytes,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
                struct.pack_into(
                    _HEADER_FMT,
                    self._idx_mm,
                    0,
                    _MAGIC,
                    _VERSION,
                    self._group_idx,
                    self._num_slots,
                    self._slot_stride,
                    self._raw_block_bytes,
                    0,  # clock_hand
                    1,  # index_epoch
                    self._layout_hash,
                    b"\x00" * 40,
                )
                self._local_epoch = 1
                self._ready_map.clear()
                self._writing_map.clear()
                logger.info(
                    "honeycomb_flash_ring[g%d]: initialized fixed ring %s "
                    "(%d slots x %.2f MiB = %.2f GiB, direct_io=%s, shared_index=%s)",
                    self._group_idx,
                    self._dat_path,
                    self._num_slots,
                    self._slot_stride / (1 << 20),
                    self._ring_bytes / (1 << 30),
                    self._direct_io_active,
                    self._shared_index,
                )
        finally:
            self._meta_unlock()

    # ------------------------------------------------------------------
    # Index slot helpers (caller MUST hold _meta_lock)
    # ------------------------------------------------------------------
    def _slot_off(self, slot_idx: int) -> int:
        return _HEADER_SIZE + slot_idx * _SLOT_SIZE

    def _read_slot_locked(self, slot_idx: int):
        assert self._idx_mm is not None
        return struct.unpack_from(_SLOT_FMT, self._idx_mm, self._slot_off(slot_idx))

    def _write_slot_locked(
        self,
        slot_idx: int,
        digest: bytes,
        state: int,
        ref_bit: int,
        pin_count: int,
        owner_pid: int,
        generation: int,
        last_touch_ms: int,
    ) -> None:
        assert self._idx_mm is not None
        struct.pack_into(
            _SLOT_FMT,
            self._idx_mm,
            self._slot_off(slot_idx),
            digest,
            state,
            ref_bit,
            0,
            pin_count,
            owner_pid,
            generation,
            last_touch_ms,
            b"\x00\x00\x00\x00",
        )

    def _read_epoch(self) -> int:
        assert self._idx_mm is not None
        return struct.unpack_from("<Q", self._idx_mm, _EPOCH_OFFSET)[0]

    def _bump_epoch_locked(self) -> int:
        assert self._idx_mm is not None
        ep = struct.unpack_from("<Q", self._idx_mm, _EPOCH_OFFSET)[0] + 1
        struct.pack_into("<Q", self._idx_mm, _EPOCH_OFFSET, ep)
        self._local_epoch = ep
        return ep

    def _read_clock_locked(self) -> int:
        assert self._idx_mm is not None
        return struct.unpack_from("<Q", self._idx_mm, _CLOCK_OFFSET)[0]

    def _write_clock_locked(self, hand: int) -> None:
        assert self._idx_mm is not None
        struct.pack_into("<Q", self._idx_mm, _CLOCK_OFFSET, hand % self._num_slots)

    def _reap_stale_locked(self) -> int:
        """Clean up incomplete WRITING slots or orphan pins from dead PIDs."""
        reaped = 0
        mutated = False
        for s in range(self._num_slots):
            digest, state, ref_bit, _pad, pins, pid, gen, ts, _r = self._read_slot_locked(s)
            if state == _STATE_WRITING and not _pid_alive(pid):
                self._write_slot_locked(
                    s, b"\x00" * 32, _STATE_EMPTY, 0, 0, 0, gen + 1, 0
                )
                reaped += 1
                mutated = True
            elif state == _STATE_READY and pins > 0 and not _pid_alive(pid):
                self._write_slot_locked(s, digest, state, ref_bit, 0, 0, gen, ts)
                reaped += 1
                mutated = True
        if mutated:
            self._bump_epoch_locked()
        return reaped

    def _rebuild_local_maps_locked(self) -> None:
        assert self._idx_mm is not None
        ready: dict[bytes, tuple[int, int]] = {}
        writing: dict[bytes, tuple[int, int]] = {}
        for s in range(self._num_slots):
            digest, state, _ref, _pad, _pins, _pid, gen, _ts, _r = self._read_slot_locked(s)
            if state == _STATE_READY:
                ready[digest] = (s, gen)
            elif state == _STATE_WRITING:
                writing[digest] = (s, gen)
        self._ready_map = ready
        self._writing_map = writing
        self._local_epoch = self._read_epoch()

    def _sync_if_stale_locked(self) -> None:
        if self._read_epoch() != self._local_epoch:
            self._rebuild_local_maps_locked()

    def _allocate_slot_locked(self) -> tuple[int, int, bytes | None] | None:
        """Clock / second-chance eviction returning (slot_idx, new_gen, evicted_digest) or None."""
        hand = self._read_clock_locked() % self._num_slots
        n = self._num_slots

        for attempt in range(2):
            for _ in range(2 * n):
                digest, state, ref_bit, _pad, pins, pid, gen, ts, _r = self._read_slot_locked(hand)
                next_hand = (hand + 1) % n

                if state == _STATE_EMPTY:
                    self._write_clock_locked(next_hand)
                    return hand, gen + 1, None

                if state == _STATE_WRITING:
                    if not _pid_alive(pid):
                        self._writing_map.pop(digest, None)
                        self._write_clock_locked(next_hand)
                        return hand, gen + 1, None
                    hand = next_hand
                    continue

                # state == _STATE_READY
                if pins > 0:
                    if attempt == 1 and not _pid_alive(pid):
                        pins = 0
                    else:
                        hand = next_hand
                        continue

                if ref_bit != 0:
                    # Second chance: clear ref_bit and advance
                    self._write_slot_locked(hand, digest, state, 0, pins, pid, gen, ts)
                    hand = next_hand
                    continue

                # Evict this unpinned, unreferenced slot
                self._ready_map.pop(digest, None)
                self._write_clock_locked(next_hand)
                return hand, gen + 1, digest

            # Second pass after reaping any dead-PID pins/writes
            if attempt == 0:
                self._reap_stale_locked()

        return None

    # ------------------------------------------------------------------
    # Direct / buffered I/O primitives
    # ------------------------------------------------------------------
    def _pwrite_exact(self, buf: memoryview, file_off: int) -> None:
        nbytes = len(buf)
        written = 0
        pwritev = getattr(os, "pwritev", None)
        while written < nbytes:
            sub = buf[written:]
            if pwritev is not None:
                n = pwritev(self._data_fd, [sub], file_off + written)
            else:
                n = os.pwrite(self._data_fd, sub, file_off + written)
            if n <= 0:
                raise OSError(
                    f"Short pwritev at off={file_off + written}: wrote {written}/{nbytes}"
                )
            written += n

    def _pread_exact(self, buf: memoryview, file_off: int) -> None:
        nbytes = len(buf)
        read_total = 0
        preadv = getattr(os, "preadv", None)
        while read_total < nbytes:
            sub = buf[read_total:]
            if preadv is not None:
                n = preadv(self._data_fd, [sub], file_off + read_total)
            else:
                chunk = os.pread(self._data_fd, len(sub), file_off + read_total)
                n = len(chunk)
                if n > 0:
                    sub[:n] = chunk
            if n <= 0:
                raise OSError(
                    f"Short preadv at off={file_off + read_total}: read {read_total}/{nbytes}"
                )
            read_total += n

    def _exec_store_task(
        self, digest: bytes, slot_idx: int, gen: int, primary_bid: int
    ) -> None:
        raw_off = primary_bid * self._raw_block_bytes
        buf = self._flat_view[raw_off : raw_off + self._raw_block_bytes]
        file_off = slot_idx * self._slot_stride
        t0 = time.perf_counter()
        ok = False
        try:
            self._pwrite_exact(buf, file_off)
            ok = True
        finally:
            dt = time.perf_counter() - t0
            self._meta_lock(exclusive=True)
            try:
                self._sync_if_stale_locked()
                cur_d, cur_st, _ref, _pad, _pins, _pid, cur_gen, _ts, _r = (
                    self._read_slot_locked(slot_idx)
                )
                if cur_gen == gen and cur_st == _STATE_WRITING and cur_d == digest:
                    if ok:
                        self._write_slot_locked(
                            slot_idx,
                            digest,
                            _STATE_READY,
                            1,
                            0,
                            self._pid,
                            gen,
                            _now_ms(),
                        )
                        self._ready_map[digest] = (slot_idx, gen)
                        self._writing_map.pop(digest, None)
                    else:
                        self._write_slot_locked(
                            slot_idx, b"\x00" * 32, _STATE_EMPTY, 0, 0, 0, gen + 1, 0
                        )
                        self._writing_map.pop(digest, None)
                    self._bump_epoch_locked()
            finally:
                self._meta_unlock()
            if ok:
                with self._stats_lock:
                    self._stats_stores += 1
                    self._stats_write_bytes += self._raw_block_bytes
                    self._stats_write_s += dt

    def _exec_load_task(
        self, slot_idx: int, gen: int, primary_bid: int
    ) -> None:
        raw_off = primary_bid * self._raw_block_bytes
        buf = self._flat_view[raw_off : raw_off + self._raw_block_bytes]
        file_off = slot_idx * self._slot_stride
        t0 = time.perf_counter()
        ok = False
        try:
            self._pread_exact(buf, file_off)
            ok = True
        finally:
            dt = time.perf_counter() - t0
            # ALWAYS release pin even if read failed
            self._meta_lock(exclusive=True)
            try:
                cur_d, cur_st, cur_ref, _pad, cur_pins, cur_pid, cur_gen, cur_ts, _r = (
                    self._read_slot_locked(slot_idx)
                )
                if cur_gen == gen and cur_pins > 0:
                    self._write_slot_locked(
                        slot_idx,
                        cur_d,
                        cur_st,
                        1 if ok else cur_ref,
                        cur_pins - 1,
                        cur_pid,
                        cur_gen,
                        _now_ms() if ok else cur_ts,
                    )
            finally:
                self._meta_unlock()
            if ok:
                with self._stats_lock:
                    self._stats_loads += 1
                    self._stats_read_bytes += self._raw_block_bytes
                    self._stats_read_s += dt

    # ------------------------------------------------------------------
    # SecondaryTierManager interface
    # ------------------------------------------------------------------
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    def lookup(
        self, key: OffloadKey, req_context: ReqContext | None = None
    ) -> bool | None:
        # Zero-syscall fast path: single 8-byte mmap read!
        if self._read_epoch() != self._local_epoch:
            self._meta_lock(exclusive=False)
            try:
                self._sync_if_stale_locked()
            finally:
                self._meta_unlock()

        digest = _key_digest(key)
        hit = digest in self._ready_map
        with self._stats_lock:
            self._stats_lookups += 1
            if hit:
                self._stats_hits += 1
        if hit:
            return True
        if digest in self._writing_map:
            return None
        return False

    def touch(
        self, keys: Collection[OffloadKey], req_context: ReqContext | None = None
    ) -> None:
        if not keys:
            return
        digests = [_key_digest(k) for k in keys]
        # Only take lock if at least one key is locally known ready
        if not any(d in self._ready_map for d in digests):
            return
        now = _now_ms()
        self._meta_lock(exclusive=True)
        try:
            self._sync_if_stale_locked()
            for d in digests:
                entry = self._ready_map.get(d)
                if entry is None:
                    continue
                s, gen = entry
                cur_d, cur_st, cur_ref, _pad, cur_pins, cur_pid, cur_gen, _ts, _r = (
                    self._read_slot_locked(s)
                )
                if cur_gen == gen and cur_st == _STATE_READY and cur_d == d:
                    if cur_ref == 0:
                        self._write_slot_locked(
                            s, cur_d, cur_st, 1, cur_pins, cur_pid, cur_gen, now
                        )
        finally:
            self._meta_unlock()

    def submit_store(self, job_metadata: JobMetadata) -> None:
        tasks: list[Any] = []
        evicted_count = 0
        dedup_count = 0

        self._meta_lock(exclusive=True)
        try:
            self._sync_if_stale_locked()
            mutated = False
            now = _now_ms()
            for key, bid in zip(job_metadata.keys, job_metadata.block_ids):
                digest = _key_digest(key)
                ready_entry = self._ready_map.get(digest)
                if ready_entry is not None:
                    # Already stored in ring — refresh clock bit, skip redundant write
                    s, gen = ready_entry
                    cur_d, cur_st, cur_ref, _p, pins, pid, cur_gen, _ts, _r = (
                        self._read_slot_locked(s)
                    )
                    if cur_gen == gen and cur_st == _STATE_READY and cur_d == digest:
                        if cur_ref == 0:
                            self._write_slot_locked(
                                s, cur_d, cur_st, 1, pins, pid, cur_gen, now
                            )
                        dedup_count += 1
                        continue
                if digest in self._writing_map:
                    dedup_count += 1
                    continue

                alloc = self._allocate_slot_locked()
                if alloc is None:
                    if not self._warned_ring_full:
                        self._warned_ring_full = True
                        logger.warning(
                            "honeycomb_flash_ring[g%d]: all %d slots pinned/writing; "
                            "skipping store to avoid stall",
                            self._group_idx,
                            self._num_slots,
                        )
                    continue

                slot_idx, new_gen, evicted_digest = alloc
                if evicted_digest is not None:
                    evicted_count += 1

                self._write_slot_locked(
                    slot_idx,
                    digest,
                    _STATE_WRITING,
                    1,
                    0,
                    self._pid,
                    new_gen,
                    now,
                )
                self._writing_map[digest] = (slot_idx, new_gen)
                mutated = True

                bid_i = int(bid)
                tasks.append(
                    lambda d=digest, s=slot_idx, g=new_gen, b=bid_i: self._exec_store_task(
                        d, s, g, b
                    )
                )

            if mutated:
                self._bump_epoch_locked()
        finally:
            self._meta_unlock()

        if evicted_count or dedup_count:
            with self._stats_lock:
                self._stats_evictions += evicted_count
                self._stats_store_dedup += dedup_count

        self._pool.enqueue_store(job_metadata.job_id, tasks)
        self._maybe_log_stats()

    def submit_load(self, job_metadata: JobMetadata) -> None:
        pinned: list[tuple[int, int, int]] = []  # (slot_idx, gen, primary_bid)
        missing = False

        self._meta_lock(exclusive=True)
        try:
            self._sync_if_stale_locked()
            now = _now_ms()
            for key, bid in zip(job_metadata.keys, job_metadata.block_ids):
                digest = _key_digest(key)
                entry = self._ready_map.get(digest)
                if entry is None:
                    missing = True
                    break
                slot_idx, gen = entry
                cur_d, cur_st, _ref, _pad, pins, _pid, cur_gen, _ts, _r = (
                    self._read_slot_locked(slot_idx)
                )
                if cur_gen != gen or cur_st != _STATE_READY or cur_d != digest:
                    missing = True
                    break
                # Pin slot against concurrent eviction during NVMe read
                self._write_slot_locked(
                    slot_idx,
                    cur_d,
                    cur_st,
                    1,
                    pins + 1,
                    self._pid,
                    cur_gen,
                    now,
                )
                pinned.append((slot_idx, cur_gen, int(bid)))

            if missing and pinned:
                # Roll back pins acquired for this aborted job
                for slot_idx, gen, _bid in pinned:
                    cur_d, cur_st, cur_ref, _p, pins, pid, cur_gen, ts, _r = (
                        self._read_slot_locked(slot_idx)
                    )
                    if cur_gen == gen and pins > 0:
                        self._write_slot_locked(
                            slot_idx, cur_d, cur_st, cur_ref, pins - 1, pid, cur_gen, ts
                        )
        finally:
            self._meta_unlock()

        if missing:
            self._pool.complete_immediately(job_metadata.job_id, False)
            return

        tasks = [
            (lambda s=s, g=g, b=b: self._exec_load_task(s, g, b))
            for s, g, b in pinned
        ]
        self._pool.enqueue_load(job_metadata.job_id, tasks)
        self._maybe_log_stats()

    def get_finished_jobs(self) -> Iterable[JobResult]:
        return [
            JobResult(job_id=job_id, success=success)
            for job_id, success in self._pool.get_finished()
        ]

    def get_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            rb = self._stats_read_bytes
            wb = self._stats_write_bytes
            rs = self._stats_read_s
            ws = self._stats_write_s
            return {
                "group_idx": self._group_idx,
                "num_slots": self._num_slots,
                "ready_slots": len(self._ready_map),
                "writing_slots": len(self._writing_map),
                "slot_stride_bytes": self._slot_stride,
                "ring_bytes": self._ring_bytes,
                "direct_io": self._direct_io_active,
                "lookups": self._stats_lookups,
                "hits": self._stats_hits,
                "stores": self._stats_stores,
                "store_dedup": self._stats_store_dedup,
                "loads": self._stats_loads,
                "evictions": self._stats_evictions,
                "read_bytes": rb,
                "write_bytes": wb,
                "read_mb_s": (rb / (1 << 20) / rs) if rs > 0 else 0.0,
                "write_mb_s": (wb / (1 << 20) / ws) if ws > 0 else 0.0,
            }

    def _maybe_log_stats(self) -> None:
        if self._log_interval_s <= 0:
            return
        now = time.monotonic()
        if (now - self._last_log_t) < self._log_interval_s:
            return
        self._last_log_t = now
        st = self.get_stats()
        if st["stores"] == 0 and st["loads"] == 0 and st["hits"] == 0:
            return
        logger.info(
            "honeycomb_flash_ring[g%d]: fill=%d/%d (%.1f%%), lookups=%d hits=%d, "
            "stores=%d (dedup=%d evict=%d, %.0f MB/s), loads=%d (%.0f MB/s)",
            self._group_idx,
            st["ready_slots"],
            st["num_slots"],
            100.0 * st["ready_slots"] / max(1, st["num_slots"]),
            st["lookups"],
            st["hits"],
            st["stores"],
            st["store_dedup"],
            st["evictions"],
            st["write_mb_s"],
            st["loads"],
            st["read_mb_s"],
        )

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)
        if getattr(self, "_flat_view", None) is not None:
            try:
                self._flat_view.release()
            except Exception:
                pass
            self._flat_view = None  # type: ignore[assignment]
        self._primary_kv_view = None  # type: ignore[assignment]
        self._meta_lock(exclusive=True)
        try:
            if self._idx_mm is not None:
                try:
                    self._idx_mm.flush()
                    self._idx_mm.close()
                except Exception:
                    pass
                self._idx_mm = None
            if self._idx_fd >= 0:
                try:
                    os.close(self._idx_fd)
                except OSError:
                    pass
                self._idx_fd = -1
            if self._data_fd >= 0:
                try:
                    os.close(self._data_fd)
                except OSError:
                    pass
                self._data_fd = -1
        finally:
            self._meta_unlock()
        if self._lock_fd >= 0:
            try:
                os.close(self._lock_fd)
            except OSError:
                pass
            self._lock_fd = -1
