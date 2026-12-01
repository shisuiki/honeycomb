# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 CUDA extension loader & runtime helpers for Inkling2 Global-KV TurboQuant K6V4 (+ ExactVPool)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import pathlib
from typing import Any

import torch

from .attn_rel_dec_cuda import plan_rel_decode_splits, preallocate_workspace as preallocate_dec_ws

_EXT: Any = None
_LINEAR_SLOTS: dict[tuple[str, int | None], torch.Tensor] = {}
_EMPTY_F32_BY_DEV: dict[tuple[str, int | None], torch.Tensor] = {}
_ACTIVE_OWNERS: list[Any] = []
_PREALLOC_INSTALLED = False
ETILE = 16
HALF_B = 84


def _ensure_cuda_in_path() -> None:
    if os.environ.get("CUDA_HOME"):
        return
    for cand in ("/usr/local/cuda", "/usr/local/cuda-12.9", "/usr/local/cuda-12.8", "/usr/local/cuda-12"):
        if (pathlib.Path(cand) / "bin" / "nvcc").exists():
            os.environ["CUDA_HOME"] = cand
            path = os.environ.get("PATH", "")
            bin_dir = str(pathlib.Path(cand) / "bin")
            if bin_dir not in path.split(os.pathsep):
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{path}" if path else bin_dir
            return


def k6v4_global_enabled() -> bool:
    raw = os.environ.get("INKLING_K6V4", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def k6v4_sinks_cfg() -> int:
    v = int(os.environ.get("INKLING_K6V4_SINKS", "64") or "0")
    return ((v + ETILE - 1) & ~(ETILE - 1)) if v > 0 else 0


def k6v4_recent_cfg() -> int:
    v = int(os.environ.get("INKLING_K6V4_RECENT", "256") or "0")
    return ((v + ETILE - 1) & ~(ETILE - 1)) if v > 0 else 0


def _pool_slots_override() -> int:
    return int(os.environ.get("INKLING_K6V4_POOL_SLOTS", "0") or "0")


def layer_seeds(prefix: str, pass_idx: int, tp_rank: int) -> tuple[int, int]:
    hk = hashlib.sha256(f"ink.k6v4.K.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    hv = hashlib.sha256(f"ink.k6v4.V.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    return int.from_bytes(hk[:4], "little"), int.from_bytes(hv[:4], "little")


def _ext_dir() -> pathlib.Path:
    env_dir = os.environ.get("INKLING_V100_EXT_DIR")
    if env_dir:
        p = pathlib.Path(env_dir)
    else:
        p = pathlib.Path(__file__).resolve().parents[1] / "_ext"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_attn_rel_k6v4_ext(verbose: bool = False) -> Any:
    """Build (if needed) and import `inkling_attn_rel_k6v4` from `csrc/attn_rel_k6v4.cu`."""
    global _EXT
    if _EXT is not None:
        return _EXT

    csrc_path = pathlib.Path(__file__).resolve().parents[1] / "csrc" / "attn_rel_k6v4.cu"
    build_dir = _ext_dir() / "attn_rel_k6v4"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "inkling_attn_rel_k6v4.so"

    rebuild = os.environ.get("INKLING_REBUILD_EXT") == "1"
    if not rebuild and so_path.exists() and so_path.stat().st_mtime >= csrc_path.stat().st_mtime:
        spec = importlib.util.spec_from_file_location("inkling_attn_rel_k6v4", str(so_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT

    _ensure_cuda_in_path()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
    from torch.utils.cpp_extension import load

    _EXT = load(
        name="inkling_attn_rel_k6v4",
        sources=[str(csrc_path)],
        build_directory=str(build_dir),
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_70,code=sm_70",
            "-std=c++17",
            "--ptxas-options=-v",
        ],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=verbose,
    )
    return _EXT


def get_k6v4_linear_slots(num_tokens: int, device: torch.device) -> torch.Tensor:
    key = (device.type, device.index)
    ls = _LINEAR_SLOTS.get(key)
    if ls is None or ls.numel() < num_tokens:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"K6V4 linear_slots buffer too small for {num_tokens} tokens in capture")
        ls = torch.arange(max(num_tokens, 8192), dtype=torch.int64, device=device)
        _LINEAR_SLOTS[key] = ls
    return ls[:num_tokens]


def _get_empty_f32(device: torch.device) -> torch.Tensor:
    key = (device.type, device.index)
    t = _EMPTY_F32_BY_DEV.get(key)
    if t is None:
        if torch.cuda.is_current_stream_capturing():
            return torch.empty((0,), dtype=torch.float32, device=device)
        t = torch.empty((0,), dtype=torch.float32, device=device)
        _EMPTY_F32_BY_DEV[key] = t
    return t


def ensure_exact_pool(
    owner_mod: Any,
    pass_idx: int,
    key_cache: torch.Tensor,
    max_num_seqs: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None:
    """Return per-(layer, pass) ExactVPool buffers, allocating lazily before CUDA graph capture."""
    sinks = int(owner_mod._k6v4_sinks)
    recent = int(owner_mod._k6v4_recent)
    if sinks <= 0 and recent <= 0:
        return None
    eff_pass = 0 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else pass_idx
    pools = owner_mod._k6v4_pools
    num_blocks = int(key_cache.shape[0])
    page = int(key_cache.shape[1])
    total_sub = num_blocks * (page // ETILE)
    cur = pools.get(eff_pass)
    if cur is not None and cur[0].numel() == total_sub:
        return cur
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("attn_rel_k6v4_cuda: ExactVPool cannot be allocated inside CUDA graph capture")
    dev = key_cache.device
    ovr = _pool_slots_override()
    s_tiles = sinks // ETILE
    r_tiles = (recent // ETILE + 2) if recent > 0 else 0
    if ovr > 0:
        if s_tiles > 0 and r_tiles > 0:
            n_sink = max(s_tiles * 4, int(ovr * s_tiles / (s_tiles + r_tiles)))
            n_rec = max(r_tiles * 4, ovr - n_sink)
        elif s_tiles > 0:
            n_sink, n_rec = ovr, 0
        else:
            n_sink, n_rec = 0, ovr
    else:
        n_sink = min(256, max(32, max_num_seqs) * s_tiles) if s_tiles > 0 else 0
        n_rec = min(768, max(32, max_num_seqs) * r_tiles) if r_tiles > 0 else 0
    n_tot = n_sink + n_rec
    em = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
    eo = torch.full((n_tot,), -1, dtype=torch.int32, device=dev)
    es = torch.zeros((n_tot,), dtype=torch.int64, device=dev)
    ev = torch.empty((n_tot, ETILE, 2, 128), dtype=torch.uint8, device=dev)
    ec = torch.zeros((2,), dtype=torch.int32, device=dev)
    res = (em, eo, es, ev, ec, n_sink, n_rec)
    pools[eff_pass] = res
    return res


def get_pass_seeds(owner_mod: Any, pass_idx: int) -> tuple[int, int]:
    eff_pass = 0 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else pass_idx
    seeds = owner_mod._k6v4_seeds.get(eff_pass)
    if seeds is None:
        seeds = layer_seeds(owner_mod.prefix, eff_pass, owner_mod.tp_rank)
        owner_mod._k6v4_seeds[eff_pass] = seeds
    return seeds


def register_k6v4_owner(owner_mod: Any) -> None:
    global _PREALLOC_INSTALLED
    if owner_mod not in _ACTIVE_OWNERS:
        _ACTIVE_OWNERS.append(owner_mod)
    if _PREALLOC_INSTALLED:
        return
    try:
        from vllm.v1.worker.gpu import cudagraph_utils as CU

        M = CU.CudaGraphManager
        if not getattr(M, "_inkling_k6v4_prealloc", False):
            prev = M.capture

            def capture(self, *a, **kw):
                try:
                    dev = torch.device(self.device) if not isinstance(self.device, torch.device) else self.device
                    if dev.type == "cuda":
                        get_k6v4_linear_slots(8192, dev)
                        preallocate_dec_ws(slots=65536, device=dev)
                        cfg = getattr(self, "vllm_config", None)
                        mseqs = int(cfg.scheduler_config.max_num_seqs) if cfg is not None else 64
                        for owner in _ACTIVE_OWNERS:
                            n_p = 1 if (owner.elr_global_kv or not owner.pass_caches) else len(owner.conv_states)
                            for p in range(n_p):
                                get_pass_seeds(owner, p)
                                _, kvc = owner._pass_cache(p)
                                if isinstance(kvc, torch.Tensor) and kvc.numel() > 0:
                                    kc, _ = owner._split_kv_cache(kvc)
                                    ensure_exact_pool(owner, p, kc, mseqs)
                except Exception:
                    pass
                return prev(self, *a, **kw)

            M.capture = capture
            M._inkling_k6v4_prealloc = True
        _PREALLOC_INSTALLED = True
    except Exception:
        pass


def k6v4_scatter_write_cuda(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    *,
    seed_k: int,
    seed_v: int,
    positions: torch.Tensor | None = None,
    token_seq_lens: torch.Tensor | None = None,
    pool: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None = None,
    sinks: int = 0,
    recent: int = 0,
) -> None:
    ext = load_attn_rel_k6v4_ext()
    em = eo = es = ev = ec = None
    n_sink = n_rec = 0
    if pool is not None:
        em, eo, es, ev, ec, n_sink, n_rec = pool
    ext.k6v4_scatter_write(
        k_in,
        v_in,
        key_cache.view(torch.uint8),
        value_cache.view(torch.uint8),
        kv_slot_mapping,
        positions,
        token_seq_lens,
        em,
        eo,
        es,
        ev,
        ec,
        int(sinks),
        int(recent),
        int(n_sink),
        int(n_rec),
        int(seed_k),
        int(seed_v),
    )


def rel_k6v4_decode_attention_cuda(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    seed_k: int,
    seed_v: int,
    num_splits: int = 0,
    pool: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None = None,
) -> None:
    T_total = q.shape[0]
    if T_total == 0:
        return
    if num_splits <= 0:
        num_splits = plan_rel_decode_splits(
            False,
            num_reqs=int(cache_seqlens.shape[0]),
            max_query_len=max_query_len,
            num_heads=6,
            num_kv_heads=2,
            rel_extent=1024,
        )
    ext = load_attn_rel_k6v4_ext()
    if num_splits > 1:
        slots = T_total * 6 * num_splits
        o_part, ml_part = preallocate_dec_ws(slots=slots, device=q.device)
    else:
        empty = _get_empty_f32(q.device)
        o_part, ml_part = empty, empty
    em = es = ev = None
    if pool is not None:
        em, _, es, ev, _, _, _ = pool
    ext.attn_rel_k6v4_dec_forward(
        q,
        key_cache.view(torch.uint8),
        value_cache.view(torch.uint8),
        rel_logits,
        gate,
        sinks,
        out,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        o_part,
        ml_part,
        int(max_query_len),
        int(num_actual_tokens),
        float(softmax_scale),
        int(num_splits),
        int(seed_k),
        int(seed_v),
        em,
        es,
        ev,
    )


def rel_k6v4_prefill_wmma_cuda(
    q: torch.Tensor,
    r: torch.Tensor,
    rel_proj: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    seed_k: int,
    seed_v: int,
    pool: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None = None,
) -> None:
    if q.shape[0] == 0:
        return
    ext = load_attn_rel_k6v4_ext()
    em = es = ev = None
    if pool is not None:
        em, _, es, ev, _, _, _ = pool
    ext.attn_rel_k6v4_pf_wmma_forward(
        q,
        r,
        rel_proj,
        key_cache.view(torch.uint8),
        value_cache.view(torch.uint8),
        gate,
        sinks,
        out,
        block_table,
        cache_seqlens,
        cu_seqlens_q,
        int(max_query_len),
        int(num_actual_tokens),
        float(softmax_scale),
        int(seed_k),
        int(seed_v),
        em,
        es,
        ev,
    )


def dfly2_k6v4_ctx_attn_cuda(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_all: torch.Tensor,
    out: torch.Tensor,
    lse_out: torch.Tensor | None,
    block_table: torch.Tensor,
    ctx_lens: torch.Tensor,
    anchor_pos: torch.Tensor,
    o_part: torch.Tensor,
    ml_part: torch.Tensor,
    *,
    Q: int,
    slot_fixed: int,
    softmax_scale: float,
    num_splits: int,
    seed_k: int,
    seed_v: int,
    pool: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int] | None = None,
) -> None:
    ext = load_attn_rel_k6v4_ext()
    em = es = ev = None
    if pool is not None:
        em, _, es, ev, _, _, _ = pool
    ext.dfly2_k6v4_ctx_attn_forward(
        q,
        key_cache.view(torch.uint8),
        value_cache.view(torch.uint8),
        rel_all,
        out,
        lse_out,
        block_table,
        ctx_lens,
        anchor_pos,
        o_part,
        ml_part,
        int(Q),
        int(slot_fixed),
        float(softmax_scale),
        int(num_splits),
        int(seed_k),
        int(seed_v),
        em,
        es,
        ev,
    )
