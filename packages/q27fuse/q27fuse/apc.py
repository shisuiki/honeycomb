"""q27fuse.apc - Hybrid Mamba/Attention partial prefix-cache fixes for Volta sm_70.

Eliminates the multi-turn agentic S>=12 KV eviction cliff on 4x V100-SXM2-16GB (405-450 unified blocks):
  1. Disables per-request Mamba decode-checkpoint double-buffering (Q27_DECODE_CKPT=0 by default):
       1Cat-vLLM's _enable_decode_ckpt reserves 2 extra Mamba blocks per group per active decoding
       request (+6 blocks/req = 96 blocks = 23% of the entire 422-block KV pool at S=16) just to
       cache a few hundred generated tokens (~80 ms prefill), causing 18K-30K multi-turn contexts
       to thrash and evict (>12,000 ms re-prefill penalty). Turning it off frees 72-96 blocks at
       S=12..16 and automatically disables coalesce_gen_tail so the exact prompt-end boundary
       (~97% of the next turn's prompt) is snapshotted cleanly at zero active-decode block cost.
  2. Pure-LRU PartialPrefixCache.evict_one():
       1Cat-vLLM's default evict_one() evicts hit_count==0 entries before hit_count>=1 entries.
       In multi-turn serving, completed sessions from earlier traffic already got hit (hit_count>=1)
       and stay pinned indefinitely while brand-new Turn-1 entries (hit_count==0) are evicted before
       their Turn 2 arrives. Pure LRU retires dead sessions while lookup()'s move_to_end() still
       protects shared system/prompt prefixes.
  3. Deduplicated prompt-tail snapshots + consume-on-hit for single-session turn tails:
       In partial_prefix_stops(), retains shared prefix boundaries (<=2048 tokens or first message
       boundary) plus ONLY the final boundary of each prompt, skipping redundant interior turn
       boundaries that otherwise leak +4 blocks/turn. When the next turn hits that single-session
       turn-tail snapshot in _redirect_partial_hit(), removes it from PartialPrefixCache once CoW
       private copies and _defer_release (3-step async guard) are armed, preventing +4 blocks/session
       accumulation and MRU domino eviction of other sessions' unconsumed turns.
  4. Sized PartialPrefixCache cap (Q27_PARTIAL_CACHE_FRAC=0.70) + demand-driven reclamation:
       Raises max_blocks from 40% (~162-168 blocks, < 12 concurrent 19K sessions) to 70% (~283-295
       blocks) so S=12..16 simultaneous Turn-1->2 handoffs fit without self-eviction, and reclaims
       entries only when actual allocation demand requires free blocks (no speculative soft reserve).

Opt-out: Q27_APC_FIX=0.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("q27fuse.apc")


def enabled() -> bool:
    return (os.environ.get("Q27_APC_FIX", "1") or "1").strip() != "0"


def _partial_frac() -> float:
    raw = os.environ.get("Q27_PARTIAL_CACHE_FRAC", "0.70").strip()
    try:
        return max(0.2, min(0.9, float(raw)))
    except ValueError:
        return 0.70


def _keep_decode_ckpt() -> bool:
    return (os.environ.get("Q27_DECODE_CKPT", "0") or "0").strip() != "0"


def apply() -> None:
    if not enabled():
        return

    # 1. Pure-LRU PartialPrefixCache eviction + Async CoW 3-step deferred-release guard
    # (fixes both dead-session zombie pinning at S>=12 AND the async CoW same-step free race!)
    try:
        from vllm.v1.core import partial_prefix_cache as PPC

        cls = PPC.PartialPrefixCache
        if not getattr(cls, "_q27_apc_patched", False):
            orig_insert = cls.insert
            orig_clear = cls.clear

            def _safe_insert(self, entry) -> None:
                kcm = getattr(self, "_q27_kcm", None)
                if kcm is not None:
                    entry._q27_created_step = int(getattr(kcm, "_step", 0))
                orig_insert(self, entry)

            def _safe_remove(self, key) -> None:
                entry = self.entries.pop(key)
                siblings = self.by_parent.get(key[0])
                if siblings is not None:
                    siblings.discard(key)
                    if not siblings:
                        del self.by_parent[key[0]]
                self.num_blocks -= entry.owned_blocks
                for blk in entry.pinned_blocks:
                    rem = self.pinned_ref_counts.get(blk.block_id, 1) - 1
                    if rem <= 0:
                        self.pinned_ref_counts.pop(blk.block_id, None)
                        self.num_blocks -= 1
                    else:
                        self.pinned_ref_counts[blk.block_id] = rem

                owned = [b for blocks in entry.blocks for b in blocks]
                pinned = list(entry.pinned_blocks)
                kcm = getattr(self, "_q27_kcm", None)
                is_clearing = bool(getattr(self, "_q27_clearing", False))
                if kcm is not None and not is_clearing and owned:
                    cur_step = int(getattr(kcm, "_step", 0))
                    created_step = getattr(entry, "_q27_created_step", None)
                    copy_origins = getattr(kcm, "_copy_origin_this_step", None)
                    in_origin_map = bool(
                        copy_origins and any(b.block_id in copy_origins for b in owned)
                    )
                    if (
                        created_step is None
                        or cur_step < int(created_step) + 3
                        or in_origin_map
                    ):
                        kcm._defer_release(owned)
                        if pinned:
                            self.block_pool.free_blocks(pinned)
                        return
                self.block_pool.free_blocks(owned + pinned)

            def _safe_touch(self, key) -> None:
                if key in self.entries:
                    self.entries.move_to_end(key)

            def _lru_evict_one(self, protected=None) -> bool:
                if not self.entries:
                    return False
                kcm = getattr(self, "_q27_kcm", None)
                cur_step = int(getattr(kcm, "_step", 0)) if kcm is not None else 999999
                # Prefer mature entries (>= 3 steps old) first to avoid deferring in-flight CoW copies.
                for key, entry in self.entries.items():
                    if entry is protected:
                        continue
                    created = getattr(entry, "_q27_created_step", None)
                    if created is not None and (cur_step - int(created)) >= 3:
                        self._remove(key)
                        return True
                for key, entry in self.entries.items():
                    if entry is not protected:
                        self._remove(key)
                        return True
                return False

            def _safe_clear(self) -> None:
                self._q27_clearing = True
                try:
                    orig_clear(self)
                finally:
                    self._q27_clearing = False

            if not hasattr(cls, "touch"):
                cls.touch = _safe_touch
            cls.insert = _safe_insert
            cls._remove = _safe_remove
            cls.evict_one = _lru_evict_one
            cls.clear = _safe_clear
            cls._q27_apc_patched = True
    except Exception as e:  # noqa: BLE001
        log.warning("q27fuse.apc: failed to patch PartialPrefixCache (%r)", e)

    # 2. Pool-efficient PartialPrefixCache lifecycle in KVCacheManager
    try:
        from vllm.v1.core import kv_cache_manager as KCM

        M = KCM.KVCacheManager
        if not getattr(M, "_q27_apc_patched", False):
            orig_init_partial = M._init_partial_prefix_cache
            orig_stops = M.partial_prefix_stops
            orig_mat_snaps = M._materialize_snapshots
            orig_mat_decode = M._materialize_decode_snapshots
            orig_redirect = M._redirect_partial_hit

            def _init_partial_prefix_cache(self, hash_block_size: int) -> None:
                orig_init_partial(self, hash_block_size)
                if self.partial_cache is not None:
                    self.partial_cache._q27_kcm = self
                    self.partial_cache._q27_clearing = False
                    frac = _partial_frac()
                    managers = self.coordinator.single_type_managers
                    num_gpu = int(self.block_pool.num_gpu_blocks)
                    state_blocks = getattr(self.block_pool, "_device_state_blocks", 0) or 0
                    new_max = int(num_gpu * frac)
                    if state_blocks > 0:
                        from vllm.v1.core.single_type_kv_cache_manager import MambaManager

                        mamba_groups = max(1, sum(1 for m in managers if isinstance(m, MambaManager)))
                        max_state_entries = max(2, int(state_blocks * frac) // mamba_groups)
                        new_max = min(new_max, max_state_entries * len(managers))
                    new_max = max(4 * len(managers), new_max)
                    old_max = self.partial_cache.max_blocks
                    self.partial_cache.max_blocks = new_max
                    old_dckpt = bool(getattr(self, "_enable_decode_ckpt", False))
                    if old_dckpt and not _keep_decode_ckpt():
                        self._enable_decode_ckpt = False
                    log.warning(
                        "q27fuse.apc: pure-LRU + turn-tail consume-on-hit PartialPrefixCache active "
                        "(max_blocks %d -> %d / %d, frac=%.2f, decode_ckpt %s -> %s)",
                        old_max,
                        new_max,
                        num_gpu,
                        frac,
                        old_dckpt,
                        bool(getattr(self, "_enable_decode_ckpt", False)),
                    )

            def _partial_prefix_stops(self, request, start: int, end: int) -> tuple[int, ...]:
                res = orig_stops(self, request, start, end)
                if not res or not request.prefix_cache_boundaries:
                    return res
                # Keep short shared prefixes (<=2048), the first boundary (system prompt, <=8192),
                # and ONLY the final turn-end boundary of the prompt (skip stale interior turns).
                first_b = min(request.prefix_cache_boundaries)
                last_b = max(request.prefix_cache_boundaries)
                return tuple(
                    b for b in res
                    if b <= 2048 or (b == first_b and b <= 8192) or b == last_b
                )

            def _materialize_snapshots(self) -> None:
                cache = self.partial_cache
                if cache is None or not self._pending_snapshots:
                    return orig_mat_snaps(self)
                tail_keys = set()
                for req, b, num_preemptions in self._pending_snapshots:
                    if (
                        req.num_preemptions == num_preemptions
                        and not req.is_finished()
                        and b > 2048
                        and req.prefix_cache_boundaries
                        and b == max(req.prefix_cache_boundaries)
                    ):
                        tail_keys.add(self._partial_key(req, b))
                orig_mat_snaps(self)
                for key in tail_keys:
                    entry = cache.entries.get(key)
                    if entry is not None:
                        entry._q27_turn_tail = True

            def _materialize_decode_snapshots(self) -> None:
                cache = self.partial_cache
                if cache is None or not self._pending_decode_snapshots:
                    return orig_mat_decode(self)
                prev_keys = set(cache.entries.keys())
                orig_mat_decode(self)
                for key, entry in cache.entries.items():
                    if key not in prev_keys:
                        entry._q27_turn_tail = True

            def _redirect_partial_hit(self, request, entry) -> None:
                orig_redirect(self, request, entry)
                # orig_redirect already deferred release of copied tail blocks for 3 async steps,
                # and allocate_new_computed_blocks already holds refs on all parent FullAttn blocks.
                if (
                    self.partial_cache is not None
                    and getattr(entry, "_q27_turn_tail", False)
                ):
                    self.partial_cache.remove(entry.key)

            def _reclaim_partial_blocks(
                self,
                num_blocks: int,
                protected=None,
                demand: dict[int, int] | None = None,
            ) -> bool:
                cache = self.partial_cache

                def _satisfied() -> bool:
                    return num_blocks <= self.block_pool.get_num_free_blocks() and (
                        demand is None or self.block_pool.can_allocate_group_blocks(demand)
                    )

                if _satisfied():
                    return True
                while cache is not None and cache.evict_one(protected=protected):
                    if _satisfied():
                        return True
                return _satisfied()

            M._init_partial_prefix_cache = _init_partial_prefix_cache
            M.partial_prefix_stops = _partial_prefix_stops
            M._materialize_snapshots = _materialize_snapshots
            M._materialize_decode_snapshots = _materialize_decode_snapshots
            M._redirect_partial_hit = _redirect_partial_hit
            M._reclaim_partial_blocks = _reclaim_partial_blocks
            # Belt-and-suspenders guard against duplicate (dst, group_id) CoW copies in one step.
            if hasattr(M, "take_block_copies_with_groups"):
                orig_take_copies = M.take_block_copies_with_groups

                def _safe_take_copies(self):
                    copies, groups = orig_take_copies(self)
                    if len(copies) <= 1:
                        return copies, groups
                    has_groups = len(groups) == len(copies)
                    last_idx = {}
                    dup = False
                    for i, (_, dst) in enumerate(copies):
                        key = (dst, groups[i] if has_groups else -1)
                        if key in last_idx:
                            dup = True
                        last_idx[key] = i
                    if not dup:
                        return copies, groups
                    keep = sorted(last_idx.values())
                    return [copies[i] for i in keep], (
                        [groups[i] for i in keep] if has_groups else groups
                    )

                M.take_block_copies_with_groups = _safe_take_copies
            # Backport 1Cat-vLLM v1.6.1 (#1771) _touch_passed_partial_entries on v1.6.0.
            if not hasattr(M, "_touch_passed_partial_entries") and hasattr(M, "get_computed_blocks"):
                orig_get_computed = M.get_computed_blocks

                def _touch_passed_partial_entries(self, request, hit_length: int) -> None:
                    cache = self.partial_cache
                    if cache is None or not cache.entries or not hit_length:
                        return
                    hashed = len(request.block_hashes) * self.hash_block_size
                    for b in request.prefix_cache_boundaries:
                        if (
                            b <= hit_length
                            and b % self.partial_block_size
                            and b // self.partial_block_size * self.partial_block_size <= hashed
                        ):
                            cache.touch(self._partial_key(request, b))
                    if request.partial_prefix_entry is not None:
                        cache.touch(request.partial_prefix_entry.key)

                def _wrapped_get_computed(self, request):
                    res = orig_get_computed(self, request)
                    try:
                        if int(res[1]) > 0:
                            self._touch_passed_partial_entries(request, int(res[1]))
                    except Exception:
                        pass
                    return res

                M._touch_passed_partial_entries = _touch_passed_partial_entries
                M.get_computed_blocks = _wrapped_get_computed
            M._q27_apc_patched = True
    except Exception as e:  # noqa: BLE001
        log.warning("q27fuse.apc: failed to patch KVCacheManager (%r)", e)

    # 3. Backport 1Cat-vLLM v1.6.1 Volta CUDA >= 12.8 conditional-graph stall bypass on v1.6.0.
    try:
        import torch
        from vllm.v1.worker.gpu.spec_decode import sm70_sparse_target as _st

        if not hasattr(_st, "_volta_cuda128_conditional_graph_stall") and not getattr(
            _st, "_hc_cu128_patched", False
        ):
            parts = (getattr(torch.version, "cuda", None) or "").split(".")
            if len(parts) >= 2 and (int(parts[0]), int(parts[1])) >= (12, 8):
                orig_tg = getattr(_st, "try_graph_greedy_draft_rejection", None)
                orig_cap = getattr(_st, "maybe_capture_sparse_target_graphs", None)
                if orig_tg is not None:
                    def _g_tg(model, rej, hidden, *a, **kw):
                        if hidden.device.type == "cuda" and torch.cuda.get_device_capability(hidden.device) == (7, 0):
                            return None
                        return orig_tg(model, rej, hidden, *a, **kw)
                    _st.try_graph_greedy_draft_rejection = _g_tg
                if orig_cap is not None:
                    def _g_cap(spec, *a, **kw):
                        if spec.device.type == "cuda" and torch.cuda.get_device_capability(spec.device) == (7, 0):
                            return None
                        return orig_cap(spec, *a, **kw)
                    _st.maybe_capture_sparse_target_graphs = _g_cap
                _st._hc_cu128_patched = True
    except Exception:
        pass

    # 4. Chunk sm70_compact_topk.compact_half_topk across 64-row slices for M > 64.
    try:
        import torch
        from vllm.model_executor.layers import sm70_compact_topk as _ct

        orig_ct = getattr(_ct, "compact_half_topk", None)
        if orig_ct is not None and not getattr(orig_ct, "_hc_chunk64_wrapped", False):
            def _chunked_ct(logits: torch.Tensor):
                if logits.ndim == 2 and logits.shape[0] <= 64:
                    return orig_ct(logits)
                if (
                    not logits.is_cuda
                    or logits.dtype != torch.float16
                    or logits.ndim != 2
                    or logits.shape[0] <= 0
                    or logits.stride(1) != 1
                ):
                    return None
                rows = int(logits.shape[0])
                vals = torch.empty((rows, 64), dtype=torch.float32, device=logits.device)
                ids = torch.empty((rows, 64), dtype=torch.int64, device=logits.device)
                for s in range(0, rows, 64):
                    e = min(s + 64, rows)
                    res = orig_ct(logits[s:e])
                    if res is None:
                        return None
                    vals[s:e].copy_(res[0])
                    ids[s:e].copy_(res[1])
                return vals, ids

            _chunked_ct._hc_chunk64_wrapped = True  # type: ignore[attr-defined]
            _ct.compact_half_topk = _chunked_ct  # type: ignore[assignment]
    except Exception:
        pass
