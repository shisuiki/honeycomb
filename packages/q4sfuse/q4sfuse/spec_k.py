"""q4sfuse.spec_k - Batch-adaptive speculative draft length K(B) for Q4S DFly2-KV.

Q4S_SPEC_K="K1@n1,K2@n2,...": from n_i requests per step up, draft K_i tokens (the entry with the
largest n_i not above the step's request count; below the first n_i the server's own K).
Example for high-concurrency agentic swarms:
  Q4S_SPEC_K="7@1,5@4,4@7"
  - B=1..3  -> K=7 (verify M=8..24, peak single/few-user tok/s)
  - B=4..6  -> K=5 (verify M=24..36, cuts low-acceptance positions 6-7 & Stage C -29%)
  - B=7..16 -> K=4 (verify M=35..80; B=12 -> M=60 <= 64, stays inside 1-pass HC LL & compact_half_topk!)

K_i = 0 is a draft-free step (plain decoding of 1 token per request, with multi-req greedy fastpath).
Target verification remains 100% exact across every k.
"""

from __future__ import annotations

import logging
import os

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.spec_k")
except Exception:
    log = logging.getLogger("q4sfuse.spec_k")


def config() -> list[tuple[int, int]] | None:
    """Return [(n, k)] ascending in n (k = -1 stands for the server's K), or None if unset."""
    v = (os.environ.get("Q4S_SPEC_K", "") or "").strip()
    if not v or v.lower() in ("0", "off", "none", "false"):
        return None
    if ":" in v:
        k, n = (int(x) for x in v.split(":"))
        ent = [(1, -1), (n, k)]
    else:
        ent = []
        for part in v.split(","):
            part = part.strip()
            if not part:
                continue
            k, n = part.split("@")
            ent.append((int(n), int(k)))
    ent.sort()
    assert ent and all(n >= 1 and k >= -1 for n, k in ent), (
        f"Q4S_SPEC_K={v!r}: expected K@n entries with K >= 0 and n >= 1"
    )
    return ent


def k_for(num_reqs: int, K: int, cfg: list[tuple[int, int]] | None) -> int:
    if not cfg:
        return K
    k = -1
    for n, kk in cfg:
        if num_reqs >= n:
            k = kk
    return K if k == -1 else min(k, K)


def ranges(cfg: list[tuple[int, int]], K: int, max_reqs: int) -> list[tuple[int, int, int]]:
    """Return [(k, lo_reqs, hi_reqs)] for every entry, k resolved against the server's K."""
    out: list[tuple[int, int, int]] = []
    lo0 = cfg[0][0]
    if lo0 > 1:
        out.append((K, 1, min(lo0 - 1, max_reqs)))
    for i, (n, k) in enumerate(cfg):
        hi = cfg[i + 1][0] - 1 if i + 1 < len(cfg) else max_reqs
        if n <= min(hi, max_reqs):
            out.append((K if k == -1 else min(k, K), n, min(hi, max_reqs)))
    return out


def capture_counts(lo: int, hi: int) -> list[int]:
    """Request-count graph buckets inside [lo, hi] (includes 10, 12 to eliminate B=9..12 cliff)."""
    base = {1, 2, 3, 4, 6, 8, 10, 12, 16}
    return sorted({b for b in range(lo, hi + 1) if b in base or b % 8 == 0} | {hi})


def apply() -> None:
    cfg = config()
    if cfg is None:
        return
    _patch_scheduler(cfg)
    _patch_graphs(cfg)
    _patch_greedy()
    log.info(
        "q4sfuse.spec_k: adaptive draft length active: %s (Q4S_SPEC_K)",
        ", ".join(f"{'K' if k == -1 else k}@{n}" for n, k in cfg),
    )


install = apply


def _patch_scheduler(cfg: list[tuple[int, int]]) -> None:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    if getattr(AsyncScheduler, "_q4s_spec_k", False):
        return
    orig = AsyncScheduler._update_after_schedule

    def _update_after_schedule(self, scheduler_output):
        K = self.num_spec_tokens
        if K >= 1:
            k = k_for(len(scheduler_output.num_scheduled_tokens), K, cfg)
            if len(self._spec_token_placeholders) != k:
                self._spec_token_placeholders = (-1,) * k
        orig(self, scheduler_output)

    AsyncScheduler._update_after_schedule = _update_after_schedule
    AsyncScheduler._q4s_spec_k = True


def _patch_greedy() -> None:
    """Enable multi-req greedy token fastpath when adaptive K drops to 0."""
    try:
        from vllm.v1.worker.gpu import model_runner as MR
        from vllm.v1.worker.gpu.spec_decode import sm70_greedy_verify as GV
    except Exception:
        return
    if getattr(GV, "_q4s_spec_k", False) or getattr(GV, "_q27_spec_k", False):
        return
    orig = MR.maybe_sample_greedy

    def maybe_sample_greedy(
        model,
        sampler,
        rejection_sampler,
        capability_enabled,
        verify_enabled,
        sample_hidden_states,
        input_batch,
        grammar_output,
        sampler_output,
        cached_logits,
    ):
        n = input_batch.num_reqs
        if (
            sampler_output is None
            and cached_logits is None
            and n > 1
            and input_batch.num_draft_tokens == 0
            and input_batch.num_tokens == n
            and not input_batch.is_prefilling_np[:n].any()
            and grammar_output is None
            and capability_enabled
            and hasattr(model, "get_top_tokens")
            and sampler is not None
            and sampler.can_use_sm70_greedy_token_fastpath(input_batch)
        ):
            sampled = model.get_top_tokens(sample_hidden_states)
            return GV.SamplerOutput(
                sampled_token_ids=sampled.view(-1, 1),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=input_batch.seq_lens.new_ones(n),
            )
        return orig(
            model,
            sampler,
            rejection_sampler,
            capability_enabled,
            verify_enabled,
            sample_hidden_states,
            input_batch,
            grammar_output,
            sampler_output,
            cached_logits,
        )

    MR.maybe_sample_greedy = maybe_sample_greedy
    GV._q4s_spec_k = True


def _patch_graphs(cfg: list[tuple[int, int]]) -> None:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import cudagraph_utils as CU

    if getattr(CU.CudaGraphManager, "_q4s_spec_k", False):
        return
    orig = CU.CudaGraphManager._init_candidates

    def add(self, mode, q: int, reqs: list[int]) -> int:
        descs = self._capture_descs.setdefault(mode, [])
        have = {
            d.num_tokens
            for d in descs
            if d.uniform_token_count == q and d.attention_context_bucket is None
        }
        new = [
            CU.BatchExecutionDescriptor(
                cg_mode=mode,
                num_tokens=q * b,
                num_reqs=b,
                uniform_token_count=q,
            )
            for b in reqs
            if q * b not in have
        ]
        if not new:
            return 0
        top = max(d.num_tokens for d in new)
        if len(self._candidates) <= top:
            self._candidates.extend([] for _ in range(top + 1 - len(self._candidates)))
        sizes = sorted(have | {d.num_tokens for d in new})
        for d in new:
            lo = max([t for t in sizes if t < d.num_tokens], default=0)
            for i in range(lo + 1, d.num_tokens + 1):
                self._candidates[i] = [d] + [
                    c
                    for c in self._candidates[i]
                    if not (c.uniform_token_count == q and c.num_tokens > d.num_tokens)
                ]
        descs.extend(new)
        descs.sort(key=lambda d: d.num_tokens, reverse=True)
        return len(new)

    def _init_candidates(self) -> None:
        sc = self.vllm_config.speculative_config
        is_spec = sc is not None and sc.method == "mtp"
        K = int(sc.num_speculative_tokens) if is_spec else 0
        rng = ranges(cfg, K, self.max_num_reqs) if is_spec else []
        verifier = (
            is_spec
            and isinstance(self, CU.ModelCudaGraphManager)
            and self.decode_query_len == K + 1
        )
        if verifier:
            for k, _, _ in rng:
                if 1 < k + 1 < self.decode_query_len and (k + 1) not in self.decode_query_lens:
                    self.decode_query_lens = (*self.decode_query_lens, k + 1)
        orig(self)
        mode = self.cudagraph_mode.decode_mode() if self.cudagraph_mode else None
        if not (
            verifier
            and mode == CUDAGraphMode.FULL
            and self.cudagraph_mode.separate_routine()
            and self._candidates
        ):
            return
        for k, lo, hi in rng:
            n = add(self, mode, k + 1, capture_counts(lo, hi))
            if n:
                log.info(
                    "q4sfuse.spec_k: %s adds %d FULL %d-token decode graphs (%d..%d reqs, buckets=%s)",
                    type(self).__name__,
                    n,
                    k + 1,
                    lo,
                    hi,
                    capture_counts(lo, hi),
                )

    CU.CudaGraphManager._init_candidates = _init_candidates
    CU.CudaGraphManager._q4s_spec_k = True
