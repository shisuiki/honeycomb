# SPDX-License-Identifier: Apache-2.0
"""Volta sm_70 CUDA extension loader & runtime helpers for Inkling2 Tiered TS-QJL2(K6V4) Global KV."""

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
_STAGE_WS_BY_DEV: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_REFINE_WS_BY_DEV: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}
_DEDUP_WS_BY_DEV: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}
_DEDUP_HT_SIZE = 32768
_DEDUP_MAX_UNIQUE = 6144
_ACTIVE_OWNERS: list[Any] = []
_PREALLOC_INSTALLED = False

PT = 16
HALF_B = 40
SUB_BYTES = 2688
MAX_B = 256
MAX_PAGES_PER_SEQ = 8192  # supports up to 131,072 tokens/seq

HOST_PREC_NONE = 0
HOST_PREC_INT8 = 1   # 144 B/tok/h (128B sym int8 + 16B 4xFP32 group-32 scales)
HOST_PREC_FP16 = 2   # 256 B/tok/h (128 x FP16)
HOST_PREC_K6V4 = 3   # 2688 B / (16-tok sub_id, h) compact K6V4 slab

_PREC_NAMES = {
    HOST_PREC_NONE: "none",
    HOST_PREC_INT8: "int8",
    HOST_PREC_FP16: "fp16",
    HOST_PREC_K6V4: "k6v4",
}


def host_plane_bytes(prec: int) -> int:
    return 256 if prec == HOST_PREC_FP16 else (144 if prec == HOST_PREC_INT8 else 0)


def host_sub_bytes(k_prec: int, v_prec: int) -> int:
    if k_prec == HOST_PREC_K6V4 or v_prec == HOST_PREC_K6V4:
        return SUB_BYTES
    return PT * (host_plane_bytes(k_prec) + host_plane_bytes(v_prec))


def prec_name(prec: int) -> str:
    return _PREC_NAMES.get(int(prec), str(prec))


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


def ts_qjl2_global_enabled() -> bool:
    raw = os.environ.get("INKLING_TS_QJL2", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def ts_qjl2_top_frac_cfg() -> float:
    return max(0.0, min(1.0, float(os.environ.get("INKLING_TS_TOP_FRAC", "0.125") or "0.125")))


def ts_qjl2_sinks_cfg() -> int:
    v = int(os.environ.get("INKLING_TS_SINKS", "64") or "0")
    return ((v + PT - 1) & ~(PT - 1)) if v > 0 else 0


def ts_qjl2_recent_cfg() -> int:
    v = int(os.environ.get("INKLING_TS_RECENT", "256") or "0")
    return ((v + PT - 1) & ~(PT - 1)) if v > 0 else 0


def ts_qjl2_hot_mb_cfg() -> float:
    return float(os.environ.get("INKLING_TS_HOT_MB", "384") or "384")


def _parse_single_prec(raw: str, is_k: bool) -> int:
    s = raw.strip().lower()
    if s in ("k6", "v4", "k6v4", "compact"):
        return HOST_PREC_K6V4
    if s in ("int8", "i8", "q8", "8"):
        return HOST_PREC_INT8
    if s in ("fp16", "f16", "half", "16"):
        return HOST_PREC_FP16
    raise ValueError(
        f"attn_rel_ts_qjl2_cuda: unsupported host {'K' if is_k else 'V'} precision {raw!r} "
        "(expected k6v4|int8|fp16)"
    )


def ts_qjl2_refine_mode_cfg() -> str:
    """Return Stage-2b refinement mode: 'off', 'v', or 'kv'."""
    raw = (os.environ.get("INKLING_TS_REFINE", "") or "").strip().lower()
    if not raw or raw in ("0", "false", "no", "off", "none"):
        return "off"
    if raw in ("v", "fp16v", "v_only"):
        return "v"
    if raw in ("1", "true", "yes", "on", "kv", "fp16kv", "both"):
        return "kv"
    raise ValueError(f"attn_rel_ts_qjl2_cuda: unsupported INKLING_TS_REFINE={raw!r} (expected off|v|kv)")


def ts_qjl2_host_prec_cfg() -> tuple[int, int]:
    """Return (host_k_prec, host_v_prec) for the single zero-duplication Tier-2 Host slab."""
    rmode = ts_qjl2_refine_mode_cfg()
    kv_raw = (os.environ.get("INKLING_TS_HOST_KV", "") or "").strip().lower()
    k_raw = (os.environ.get("INKLING_TS_HOST_K", "") or "").strip().lower()
    v_raw = (os.environ.get("INKLING_TS_HOST_V", "") or "").strip().lower()

    if kv_raw:
        if kv_raw in ("k6v4", "compact"):
            kp, vp = HOST_PREC_K6V4, HOST_PREC_K6V4
        elif kv_raw in ("int8", "i8", "i8i8", "q8"):
            kp, vp = HOST_PREC_INT8, HOST_PREC_INT8
        elif kv_raw in ("i8f16", "k8v16", "int8_fp16"):
            kp, vp = HOST_PREC_INT8, HOST_PREC_FP16
        elif kv_raw in ("f16i8", "k16v8", "fp16_int8"):
            kp, vp = HOST_PREC_FP16, HOST_PREC_INT8
        elif kv_raw in ("fp16", "f16", "f16f16", "half"):
            kp, vp = HOST_PREC_FP16, HOST_PREC_FP16
        else:
            raise ValueError(
                f"attn_rel_ts_qjl2_cuda: unsupported INKLING_TS_HOST_KV={kv_raw!r} "
                "(expected k6v4|int8|i8f16|f16i8|fp16)"
            )
    elif k_raw or v_raw:
        default_p = "fp16" if rmode != "off" else "k6v4"
        kp = _parse_single_prec(k_raw or default_p, True)
        vp = _parse_single_prec(v_raw or default_p, False)
    else:
        if rmode == "off":
            kp, vp = HOST_PREC_K6V4, HOST_PREC_K6V4
        else:
            kp, vp = HOST_PREC_FP16, HOST_PREC_FP16

    if (kp == HOST_PREC_K6V4) != (vp == HOST_PREC_K6V4):
        raise ValueError(
            "attn_rel_ts_qjl2_cuda: compact k6v4 host mode applies to both K and V; "
            "for mixed precision use int8 + fp16 (e.g. INKLING_TS_HOST_K=int8 INKLING_TS_HOST_V=fp16)"
        )
    if rmode != "off" and kp == HOST_PREC_K6V4:
        raise ValueError(
            f"attn_rel_ts_qjl2_cuda: INKLING_TS_REFINE={rmode!r} requires unified host precision "
            "(set INKLING_TS_HOST_KV=int8|i8f16|f16i8|fp16)"
        )
    return kp, vp


def ts_qjl2_refine_eps_cfg() -> float:
    return max(0.0, float((os.environ.get("INKLING_TS_REFINE_EPS", "") or "0.001").strip()))


def ts_qjl2_refine_max_k_cfg() -> int:
    return max(16, int((os.environ.get("INKLING_TS_REFINE_MAX_K", "") or "256").strip()))


def ts_qjl2_refine_dedup_enabled() -> bool:
    return (os.environ.get("INKLING_TS_REFINE_DEDUP", "1") or "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def layer_seeds(prefix: str, pass_idx: int, tp_rank: int) -> tuple[int, int, int]:
    hk = hashlib.sha256(f"ink.tsqjl2.K.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    hq = hashlib.sha256(f"ink.tsqjl2.QJL.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    hv = hashlib.sha256(f"ink.tsqjl2.V.{prefix}.p{pass_idx}.r{tp_rank}".encode()).digest()
    return (
        int.from_bytes(hk[:4], "little"),
        int.from_bytes(hq[:4], "little"),
        int.from_bytes(hv[:4], "little"),
    )


def _ext_dir() -> pathlib.Path:
    env_dir = os.environ.get("INKLING_V100_EXT_DIR")
    if env_dir:
        p = pathlib.Path(env_dir)
    else:
        p = pathlib.Path(__file__).resolve().parents[1] / "_ext"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_attn_rel_ts_qjl2_ext(verbose: bool = False) -> Any:
    """Build (if needed) and import `inkling_attn_rel_ts_qjl2` from `csrc/attn_rel_ts_qjl2.cu`."""
    global _EXT
    if _EXT is not None:
        return _EXT

    csrc_path = pathlib.Path(__file__).resolve().parents[1] / "csrc" / "attn_rel_ts_qjl2.cu"
    build_dir = _ext_dir() / "attn_rel_ts_qjl2"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / "inkling_attn_rel_ts_qjl2.so"

    rebuild = os.environ.get("INKLING_REBUILD_EXT") == "1"
    if not rebuild and so_path.exists() and so_path.stat().st_mtime >= csrc_path.stat().st_mtime:
        spec = importlib.util.spec_from_file_location("inkling_attn_rel_ts_qjl2", str(so_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT

    _ensure_cuda_in_path()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
    from torch.utils.cpp_extension import load

    _EXT = load(
        name="inkling_attn_rel_ts_qjl2",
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


def get_ts_linear_slots(num_tokens: int, device: torch.device) -> torch.Tensor:
    key = (device.type, device.index)
    ls = _LINEAR_SLOTS.get(key)
    if ls is None or ls.numel() < num_tokens:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(f"TS-QJL2 linear_slots buffer too small for {num_tokens} tokens in capture")
        new_ls = torch.arange(max(num_tokens, 8192), dtype=torch.int64, device=device)
        if ls is None:
            _LINEAR_SLOTS[key] = new_ls
        return new_ls[:num_tokens]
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


def get_ts_stage_ws(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    ws = _STAGE_WS_BY_DEV.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attn_rel_ts_qjl2_cuda: stage workspace cannot be allocated inside capture")
        ps = torch.empty((MAX_B * 2, MAX_PAGES_PER_SEQ), dtype=torch.float32, device=device)
        pl = torch.empty((MAX_B * 2, MAX_PAGES_PER_SEQ), dtype=torch.int32, device=device)
        pm = torch.empty((MAX_B * 2, MAX_PAGES_PER_SEQ), dtype=torch.int32, device=device)
        ws = (ps, pl, pm)
        _STAGE_WS_BY_DEV[key] = ws
    return ws


def get_ts_refine_ws(
    device: torch.device,
    min_tokens: int = 2048,
    min_max_k: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    ws = _REFINE_WS_BY_DEV.get(key)
    if ws is None or ws[5] < min_tokens or ws[6] < min_max_k:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"attn_rel_ts_qjl2_cuda: refine workspace too small ({min_tokens}, {min_max_k}) inside capture"
            )
        t_cap = max(min_tokens, ws[5] if ws is not None else 2048)
        k_cap = max(min_max_k, ws[6] if ws is not None else 256)
        lse_buf = torch.empty((t_cap, 6), dtype=torch.float32, device=device)
        ref_meta = torch.empty((t_cap * 2, k_cap, 4), dtype=torch.int32, device=device)
        ref_p = torch.empty((t_cap * 2, k_cap, 3), dtype=torch.float32, device=device)
        ref_cnt = torch.zeros((t_cap * 2 * 2,), dtype=torch.int32, device=device)
        ref_stats = torch.zeros((2,), dtype=torch.int64, device=device)
        new_ws = (lse_buf, ref_meta, ref_p, ref_cnt, ref_stats, t_cap, k_cap)
        if ws is None:
            _REFINE_WS_BY_DEV[key] = new_ws
        return new_ws[0], new_ws[1], new_ws[2], new_ws[3], new_ws[4]
    return ws[0], ws[1], ws[2], ws[3], ws[4]


def get_ts_refine_dedup_ws(
    device: torch.device,
    min_tokens: int = 2048,
    min_max_k: int = 256,
    slot_bytes: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    need_bytes = _DEDUP_MAX_UNIQUE * max(16, int(slot_bytes))
    ws = _DEDUP_WS_BY_DEV.get(key)
    if ws is None or ws[6] < min_tokens or ws[7] < min_max_k or int(ws[5].numel()) < need_bytes:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("attn_rel_ts_qjl2_cuda: refine dedup workspace too small inside capture")
        t_cap = max(min_tokens, ws[6] if ws is not None else 2048)
        k_cap = max(min_max_k, ws[7] if ws is not None else 256)
        ht_pos = torch.empty((t_cap * 2, k_cap), dtype=torch.int32, device=device)
        ht_keys = torch.full((_DEDUP_HT_SIZE,), -1, dtype=torch.int32, device=device)
        ht_vals = torch.empty((_DEDUP_HT_SIZE,), dtype=torch.int32, device=device)
        uniq_idx = torch.empty((_DEDUP_MAX_UNIQUE,), dtype=torch.int32, device=device)
        uniq_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
        gpu_cache = torch.empty((need_bytes,), dtype=torch.uint8, device=device)
        new_ws = (ht_pos, ht_keys, ht_vals, uniq_idx, uniq_cnt, gpu_cache, t_cap, k_cap)
        if ws is None:
            _DEDUP_WS_BY_DEV[key] = new_ws
        return new_ws[0], new_ws[1], new_ws[2], new_ws[3], new_ws[4], new_ws[5]
    return ws[0], ws[1], ws[2], ws[3], ws[4], ws[5]


def get_pass_seeds(owner_mod: Any, pass_idx: int) -> tuple[int, int, int]:
    eff_pass = 0 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else pass_idx
    seeds = owner_mod._ts_seeds.get(eff_pass)
    if seeds is None:
        seeds = layer_seeds(owner_mod.prefix, eff_pass, owner_mod.tp_rank)
        owner_mod._ts_seeds[eff_pass] = seeds
    return seeds


def ensure_ts_pool(
    owner_mod: Any,
    pass_idx: int,
    key_cache: torch.Tensor,
    max_num_seqs: int = 64,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, int, int,
]:
    """Return per-(layer, pass) Tier-1/Tier-2 pool buffers (SINGLE non-duplicated host_slab)."""
    eff_pass = 0 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else pass_idx
    pools = owner_mod._ts_pools
    num_blocks = int(key_cache.shape[0])
    page = int(key_cache.shape[1])
    total_sub_h = num_blocks * (page // PT) * 2
    cur = pools.get(eff_pass)
    if cur is not None and cur[2].numel() == total_sub_h:
        return cur
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("attn_rel_ts_qjl2_cuda: tiered pool cannot be allocated inside CUDA graph capture")
    ext = load_attn_rel_ts_qjl2_ext()
    dev = key_cache.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()

    n_owners = max(1, len(_ACTIVE_OWNERS))
    n_passes_per = 1 if (owner_mod.elr_global_kv or not owner_mod.pass_caches) else max(1, len(owner_mod.conv_states))
    total_pools = n_owners * n_passes_per
    per_pool_bytes = int((ts_qjl2_hot_mb_cfg() * (1 << 20)) / total_pools)
    n_tot = max(512, per_pool_bytes // SUB_BYTES)

    s_pages = (int(owner_mod._ts_sinks) // PT) * 2
    r_pages = ((int(owner_mod._ts_recent) // PT + 2) * 2) if int(owner_mod._ts_recent) > 0 else 0
    n_sink = min(n_tot // 8, max(16, max_num_seqs) * s_pages) if s_pages > 0 else 0
    n_rec = min(n_tot // 4, max(16, max_num_seqs) * r_pages) if r_pages > 0 else 0
    n_cold = max(128, n_tot - n_sink - n_rec)
    n_tot = n_sink + n_rec + n_cold

    host_k_prec = int(getattr(owner_mod, "_ts_host_k_prec", HOST_PREC_K6V4))
    host_v_prec = int(getattr(owner_mod, "_ts_host_v_prec", HOST_PREC_K6V4))
    h_sub_bytes = host_sub_bytes(host_k_prec, host_v_prec)

    host_slab = ext.alloc_mapped_pinned_u8(total_sub_h * h_sub_bytes, idx)
    hot_k6v4 = torch.empty((n_tot, SUB_BYTES), dtype=torch.uint8, device=dev)
    hot_map = torch.full((total_sub_h,), -1, dtype=torch.int32, device=dev)
    hot_owner = torch.full((n_tot,), -1, dtype=torch.int32, device=dev)
    hot_sig = torch.zeros((n_tot,), dtype=torch.int64, device=dev)
    hot_ref = torch.zeros((n_tot,), dtype=torch.int32, device=dev)
    hot_cursors = torch.zeros((8,), dtype=torch.int32, device=dev)
    hot_stats = torch.zeros((2,), dtype=torch.int64, device=dev)

    res = (
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, hot_stats, n_sink, n_rec, n_cold,
        host_k_prec, host_v_prec,
    )
    pools[eff_pass] = res
    return res


def register_ts_owner(owner_mod: Any) -> None:
    global _PREALLOC_INSTALLED
    if owner_mod not in _ACTIVE_OWNERS:
        _ACTIVE_OWNERS.append(owner_mod)
    if _PREALLOC_INSTALLED:
        return
    try:
        from vllm.v1.worker.gpu import cudagraph_utils as CU

        M = CU.CudaGraphManager
        if not getattr(M, "_inkling_ts_prealloc", False):
            prev = M.capture

            def capture(self, *a, **kw):
                try:
                    dev = torch.device(self.device) if not isinstance(self.device, torch.device) else self.device
                    if dev.type == "cuda":
                        get_ts_linear_slots(8192, dev)
                        get_ts_stage_ws(dev)
                        preallocate_dec_ws(slots=65536, device=dev)
                        if ts_qjl2_refine_mode_cfg() != "off":
                            mk = ts_qjl2_refine_max_k_cfg()
                            get_ts_refine_ws(dev, min_tokens=2048, min_max_k=mk)
                            if ts_qjl2_refine_dedup_enabled():
                                kp, vp = ts_qjl2_host_prec_cfg()
                                sb = host_plane_bytes(kp) + host_plane_bytes(vp)
                                if sb > 0 and (sb & 15) == 0:
                                    get_ts_refine_dedup_ws(dev, min_tokens=2048, min_max_k=mk, slot_bytes=sb)
                        cfg = getattr(self, "vllm_config", None)
                        mseqs = int(cfg.scheduler_config.max_num_seqs) if cfg is not None else 64
                        for owner in _ACTIVE_OWNERS:
                            n_p = 1 if (owner.elr_global_kv or not owner.pass_caches) else len(owner.conv_states)
                            for p in range(n_p):
                                get_pass_seeds(owner, p)
                                _, kvc = owner._pass_cache(p)
                                if isinstance(kvc, torch.Tensor) and kvc.numel() > 0:
                                    kc, _ = owner._split_kv_cache(kvc)
                                    ensure_ts_pool(owner, p, kc, mseqs)
                except Exception:
                    pass
                return prev(self, *a, **kw)

            M.capture = capture
            M._inkling_ts_prealloc = True
        _PREALLOC_INSTALLED = True
    except Exception:
        pass


def ts_qjl2_scatter_write_cuda(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    *,
    pool: tuple,
    seed_k: int,
    seed_qjl: int,
    seed_v: int,
    positions: torch.Tensor | None = None,
    token_seq_lens: torch.Tensor | None = None,
    sinks: int = 64,
    recent: int = 256,
) -> None:
    ext = load_attn_rel_ts_qjl2_ext()
    (
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, _, n_sink, n_rec, _, host_k_prec, host_v_prec,
    ) = pool
    ext.ts_qjl2_scatter_write(
        k_in,
        v_in,
        key_cache.view(torch.uint8),
        value_cache.view(torch.uint8),
        kv_slot_mapping,
        positions,
        token_seq_lens,
        host_slab,
        hot_k6v4,
        hot_map,
        hot_owner,
        hot_sig,
        hot_ref,
        hot_cursors,
        int(sinks),
        int(recent),
        int(n_sink),
        int(n_rec),
        int(seed_k),
        int(seed_qjl),
        int(seed_v),
        int(host_k_prec),
        int(host_v_prec),
    )


def rel_ts_qjl2_decode_attention_cuda(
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
    pool: tuple,
    seed_k: int,
    seed_qjl: int,
    seed_v: int,
    ts_sinks: int = 64,
    ts_recent: int = 256,
    top_frac: float = 0.125,
    num_splits: int = 0,
    track_stats: bool = False,
    refine_mode: str = "off",
    refine_eps: float = 0.001,
    refine_max_k: int = 256,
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
    ext = load_attn_rel_ts_qjl2_ext()
    if num_splits > 1:
        o_part, ml_part = preallocate_dec_ws(slots=T_total * 6 * num_splits, device=q.device)
    else:
        empty = _get_empty_f32(q.device)
        o_part, ml_part = empty, empty
    p_sc, p_sl, p_mp = get_ts_stage_ws(q.device)
    (
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, hot_stats, n_sink, n_rec, n_cold,
        host_k_prec, host_v_prec,
    ) = pool
    rmode_i = 0 if refine_mode == "off" else (1 if refine_mode == "v" else 2)
    lse_buf = ref_meta = ref_p = ref_cnt = ref_stats = None
    dedup_args: tuple[Any, ...] = (None, None, None, None, None, None)
    if rmode_i > 0:
        lse_buf, ref_meta, ref_p, ref_cnt, rstats_t = get_ts_refine_ws(
            q.device, min_tokens=max(T_total, num_actual_tokens), min_max_k=int(refine_max_k)
        )
        ref_stats = rstats_t if track_stats else None
        sb_rt = host_plane_bytes(host_k_prec) + host_plane_bytes(host_v_prec)
        if num_actual_tokens >= 2 and ts_qjl2_refine_dedup_enabled() and sb_rt > 0 and (sb_rt & 15) == 0:
            dedup_args = get_ts_refine_dedup_ws(
                q.device,
                min_tokens=max(T_total, num_actual_tokens),
                min_max_k=int(refine_max_k),
                slot_bytes=sb_rt,
            )
    ext.attn_rel_ts_qjl2_dec_forward(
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
        p_sc,
        p_sl,
        p_mp,
        host_slab,
        hot_k6v4,
        hot_map,
        hot_owner,
        hot_sig,
        hot_ref,
        hot_cursors,
        hot_stats if track_stats else None,
        int(max_query_len),
        int(num_actual_tokens),
        float(softmax_scale),
        int(num_splits),
        int(ts_sinks),
        int(ts_recent),
        float(top_frac),
        int(n_sink),
        int(n_rec),
        int(n_cold),
        int(seed_k),
        int(seed_qjl),
        int(seed_v),
        int(host_k_prec),
        int(host_v_prec),
        int(rmode_i),
        float(refine_eps),
        int(refine_max_k),
        lse_buf,
        ref_meta,
        ref_p,
        ref_cnt,
        ref_stats,
        *dedup_args,
    )


def rel_ts_qjl2_prefill_wmma_cuda(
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
    pool: tuple,
    seed_k: int,
    seed_v: int,
) -> None:
    if num_actual_tokens <= 0 or q.shape[0] == 0 or cache_seqlens.numel() == 0:
        return
    ext = load_attn_rel_ts_qjl2_ext()
    host_slab, hot_k6v4, hot_map, hot_owner, hot_sig, _, _, _, _, _, _, host_k_prec, host_v_prec = pool
    sl_list = cache_seqlens.to(dtype=torch.int32).tolist()
    cu_list = [0]
    total_subs = 0
    for sl in sl_list:
        if sl > 0:
            total_subs += (sl + PT - 1) // PT
        cu_list.append(total_subs)
    cu_sub_offsets = torch.tensor(cu_list, dtype=torch.int32, device=q.device)
    staged_k6v4 = torch.empty((total_subs * 2, SUB_BYTES), dtype=torch.uint8, device=q.device)
    ext.attn_rel_ts_qjl2_pf_wmma_forward(
        q,
        r,
        rel_proj,
        key_cache.view(torch.uint8),
        value_cache.view(torch.uint8),
        host_slab,
        hot_k6v4,
        hot_map,
        hot_owner,
        hot_sig,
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
        staged_k6v4,
        cu_sub_offsets,
        int(host_k_prec),
        int(host_v_prec),
    )


def dfly2_ts_qjl2_ctx_attn_cuda(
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
    pool: tuple,
    seed_k: int,
    seed_qjl: int,
    seed_v: int,
    ts_sinks: int = 64,
    ts_recent: int = 256,
    top_frac: float = 0.125,
) -> None:
    ext = load_attn_rel_ts_qjl2_ext()
    p_sc, p_sl, p_mp = get_ts_stage_ws(q.device)
    (
        host_slab, hot_k6v4, hot_map, hot_owner, hot_sig,
        hot_ref, hot_cursors, _, n_sink, n_rec, n_cold,
        host_k_prec, host_v_prec,
    ) = pool
    ext.dfly2_ts_qjl2_ctx_attn_forward(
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
        p_sc,
        p_sl,
        p_mp,
        host_slab,
        hot_k6v4,
        hot_map,
        hot_owner,
        hot_sig,
        hot_ref,
        hot_cursors,
        None,
        int(Q),
        int(slot_fixed),
        float(softmax_scale),
        int(num_splits),
        int(ts_sinks),
        int(ts_recent),
        float(top_frac),
        int(n_sink),
        int(n_rec),
        int(n_cold),
        int(seed_k),
        int(seed_qjl),
        int(seed_v),
        int(host_k_prec),
        int(host_v_prec),
    )
