"""q27fuse.ts_qjl2 - Zero-spill Volta (sm_70) Tiered Two-Stage QJL2 + Hot-K6V4 + Unified Host Slab for Qwen3.8-27B.

Activated only when Q27_TS_QJL2=1 (mutually exclusive with Q27_K8V4, Q27_K6V4; zero impact when unset/0).

3-Tier Storage Architecture (ZERO host-RAM duplication):
  - Tier 0 (GPU VRAM Stage-1 Index inside vLLM kv_cache [num_blocks, 2, page, Hkv=1, 72] uint8):
      144 B/tok (3.556x denser than 512 B/tok FP8 KV in GPU VRAM!):
      K_lm1 (32B) + K_qjl1 (32B) + V_2b (64B) + meta (16B: k_rms, k_res_sc, v_rms).
  - Tier 1 (GPU Hot-Page K6V4 LRU Cache, 3-zone: Sinks / Recent / Cold-Hit Clock-Hand LRU):
      5,376 B per 16-token sub-page (default Q27_TS_HOT_MB=512 total across 16 layers = 32 MiB/layer).
  - Tier 2 (SINGLE Zero-Copy Mapped Pinned Host-RAM Slab via cudaHostAllocMapped):
      * Compact `k6v4` (336 B/tok, default when refine=off): 5.25 KiB direct memcpy on Tier-1 miss.
      * Unified `(int8|fp16) x (int8|fp16)` (`576 | 800 | 1,024 B/tok`): raw unrotated K+V slab;
        quantizes to K6V4 in registers on Tier-1 miss, serves exact unrotated warm prefill (0 FWHT),
        and powers selective Stage-2b `v` or `kv` refinement at 0 B extra GPU VRAM & 0 duplication!

Decoupled Levers:
  1. Tier-0 QJL2:     Q27_TS_QJL2=0|1
  2. Hot cache frac:  Q27_TS_TOP_FRAC=0.125, Q27_TS_HOT_MB=512, Q27_TS_SINKS=64, Q27_TS_RECENT=256
  3. Host K/V prec:   Q27_TS_HOST_KV=k6v4|int8|i8f16|f16i8|fp16  (or Q27_TS_HOST_K / Q27_TS_HOST_V)
  4. Refine target:   Q27_TS_REFINE=off|v|kv                     (alias: Q27_TS_HOST_FP16V=1 -> v)
  5. Score mass cap:  Q27_TS_REFINE_EPS=1e-3, Q27_TS_REFINE_MAX_K=256 (aliases: Q27_TS_FP16V_EPS/MAX_K)
"""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import torch

log = logging.getLogger("q27fuse.ts_qjl2")

FULL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63)
FULL_LAYER_SET = set(FULL_LAYERS)
HALF_B = 72
TILE = 32
PT = 16
SUB_BYTES = 5376
MAX_B = 256
MAX_PAGES_PER_SEQ = 8192  # supports up to 131,072 tokens/seq!
MAX_ROUTE_A_TOK = 2048

HOST_PREC_NONE = 0
HOST_PREC_INT8 = 1   # 288 B/tok (256B sym int8 + 32B 8xFP32 group-32 scales)
HOST_PREC_FP16 = 2   # 512 B/tok (256 x FP16)
HOST_PREC_K6V4 = 3   # 336 B/tok (5376 B / 16-tok compact K6V4 sub-page)

_PREC_NAMES = {
    HOST_PREC_NONE: "none",
    HOST_PREC_INT8: "int8",
    HOST_PREC_FP16: "fp16",
    HOST_PREC_K6V4: "k6v4",
}

_EXT = None
_WS: dict[tuple, tuple] = {}
_DEDUP_WS: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_DEDUP_HT_SIZE = 32768
_DEDUP_MAX_UNIQUE = 6144
_OFFSETS: dict[tuple, torch.Tensor] = {}
_SEEN: set = set()
_ACTIVE_OWNERS: list = []
_AOT_TAGS: list[str] = []


def host_plane_bytes(prec: int) -> int:
    return 512 if prec == HOST_PREC_FP16 else (288 if prec == HOST_PREC_INT8 else 0)


def host_sub_bytes(k_prec: int, v_prec: int) -> int:
    if k_prec == HOST_PREC_K6V4 or v_prec == HOST_PREC_K6V4:
        return SUB_BYTES
    return PT * (host_plane_bytes(k_prec) + host_plane_bytes(v_prec))


def enabled() -> bool:
    return (os.environ.get("Q27_TS_QJL2", "") or "0").strip() not in ("", "0", "false", "False")


def top_frac_cfg() -> float:
    return max(0.0, min(1.0, float(os.environ.get("Q27_TS_TOP_FRAC", "0.125") or "0.125")))


def sinks_cfg() -> int:
    v = int(os.environ.get("Q27_TS_SINKS", "64") or "0")
    return ((v + PT - 1) & ~(PT - 1)) if v > 0 else 0


def recent_cfg() -> int:
    v = int(os.environ.get("Q27_TS_RECENT", "256") or "0")
    return ((v + PT - 1) & ~(PT - 1)) if v > 0 else 0


def hot_mb_cfg() -> float:
    return float(os.environ.get("Q27_TS_HOT_MB", "512") or "512")


def mtp_enabled() -> bool:
    return (os.environ.get("Q27_TS_MTP", "1") or "1").strip() not in ("0", "false", "False")


def _splits_cfg() -> int:
    return int(os.environ.get("Q27_TS_S", "128") or "128")


def _parse_single_prec(raw: str, is_k: bool) -> int:
    s = raw.strip().lower()
    if s in ("k6", "v4", "k6v4", "compact"):
        return HOST_PREC_K6V4
    if s in ("int8", "i8", "q8", "8"):
        return HOST_PREC_INT8
    if s in ("fp16", "f16", "half", "16"):
        return HOST_PREC_FP16
    raise ValueError(f"q27fuse.ts_qjl2: unsupported host {'K' if is_k else 'V'} precision {raw!r} (expected k6v4|int8|fp16)")


def refine_mode_cfg() -> str:
    """Return Stage-2b refinement mode: 'off', 'v', or 'kv'."""
    raw = (os.environ.get("Q27_TS_REFINE", "") or "").strip().lower()
    if not raw:
        legacy = (os.environ.get("Q27_TS_HOST_FP16V", "") or "").strip().lower()
        if legacy in ("", "0", "false", "no", "off", "none"):
            return "off"
        if legacy in ("kv", "fp16kv", "both"):
            return "kv"
        return "v"
    if raw in ("0", "false", "no", "off", "none"):
        return "off"
    if raw in ("v", "fp16v", "v_only"):
        return "v"
    if raw in ("1", "true", "yes", "on", "kv", "fp16kv", "both"):
        return "kv"
    raise ValueError(f"q27fuse.ts_qjl2: unsupported Q27_TS_REFINE={raw!r} (expected off|v|kv)")


def host_prec_cfg() -> tuple[int, int]:
    """Return (host_k_prec, host_v_prec) for the single non-duplicated Host Tier-2 slab."""
    rmode = refine_mode_cfg()
    kv_raw = (os.environ.get("Q27_TS_HOST_KV", "") or "").strip().lower()
    k_raw = (os.environ.get("Q27_TS_HOST_K", "") or "").strip().lower()
    v_raw = (os.environ.get("Q27_TS_HOST_V", "") or "").strip().lower()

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
                f"q27fuse.ts_qjl2: unsupported Q27_TS_HOST_KV={kv_raw!r} (expected k6v4|int8|i8f16|f16i8|fp16)"
            )
    elif k_raw or v_raw:
        default_p = "fp16" if rmode != "off" else "k6v4"
        kp = _parse_single_prec(k_raw or default_p, True)
        vp = _parse_single_prec(v_raw or default_p, False)
    else:
        # Auto-select zero-duplication host slab: compact K6V4 when refine=off, unified FP16 when refine!=off
        if rmode == "off":
            kp, vp = HOST_PREC_K6V4, HOST_PREC_K6V4
        else:
            kp, vp = HOST_PREC_FP16, HOST_PREC_FP16

    if (kp == HOST_PREC_K6V4) != (vp == HOST_PREC_K6V4):
        raise ValueError(
            "q27fuse.ts_qjl2: compact k6v4 host mode applies to both K and V; "
            "for mixed precision use int8 + fp16 (e.g. Q27_TS_HOST_K=int8 Q27_TS_HOST_V=fp16)"
        )
    if rmode != "off" and kp == HOST_PREC_K6V4:
        raise ValueError(
            f"q27fuse.ts_qjl2: Q27_TS_REFINE={rmode!r} requires unified host precision "
            "(set Q27_TS_HOST_KV=int8|i8f16|f16i8|fp16)"
        )
    return kp, vp


def host_fp16v_enabled() -> bool:
    return refine_mode_cfg() != "off"


def fp16v_eps_cfg() -> float:
    raw = (os.environ.get("Q27_TS_REFINE_EPS", "") or os.environ.get("Q27_TS_FP16V_EPS", "") or "0.001").strip()
    return max(0.0, float(raw))


def fp16v_max_k_cfg() -> int:
    raw = (os.environ.get("Q27_TS_REFINE_MAX_K", "") or os.environ.get("Q27_TS_FP16V_MAX_K", "") or "256").strip()
    return max(16, int(raw))


def refine_dedup_enabled() -> bool:
    return (os.environ.get("Q27_TS_REFINE_DEDUP", "1") or "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _ensure_dedup_workspace(
    dev: torch.device, slot_bytes: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    need_bytes = _DEDUP_MAX_UNIQUE * max(16, int(slot_bytes))
    ws = _DEDUP_WS.get(idx)
    if ws is not None and int(ws[4].numel()) >= need_bytes:
        return ws
    with torch.cuda.device(dev):
        ht_keys = torch.full((_DEDUP_HT_SIZE,), -1, dtype=torch.int32, device=dev)
        ht_vals = torch.empty((_DEDUP_HT_SIZE,), dtype=torch.int32, device=dev)
        uniq_idx = torch.empty((_DEDUP_MAX_UNIQUE,), dtype=torch.int32, device=dev)
        uniq_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
        gpu_cache = torch.empty((need_bytes,), dtype=torch.uint8, device=dev)
    new_ws = (ht_keys, ht_vals, uniq_idx, uniq_cnt, gpu_cache)
    if ws is None and not torch.cuda.is_current_stream_capturing():
        _DEDUP_WS[idx] = new_ws
    return new_ws


def layer_seeds(tag: str, tp_rank: int) -> tuple[int, int, int]:
    hk = hashlib.sha256(f"q27.tsqjl2.K.{tag}.r{tp_rank}".encode()).digest()
    hq = hashlib.sha256(f"q27.tsqjl2.QJL.{tag}.r{tp_rank}".encode()).digest()
    hv = hashlib.sha256(f"q27.tsqjl2.V.{tag}.r{tp_rank}".encode()).digest()
    return (
        int.from_bytes(hk[:4], "little"),
        int.from_bytes(hq[:4], "little"),
        int.from_bytes(hv[:4], "little"),
    )


def _ts_csrc() -> str:
    env_src = os.environ.get("Q27_TS_QJL2_CSRC", "").strip()
    if env_src and os.path.isfile(env_src):
        return env_src
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "attn_ts_qjl2_mq.cu")


def ts_qjl2_ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        from .ops import default_build_dir
        bdir = os.environ.get("Q27_TS_QJL2_BUILD", "").strip() or default_build_dir("_ts_qjl2")
        os.makedirs(bdir, exist_ok=True)
        _EXT = load(
            name="q27_attn_ts_qjl2_mq",
            sources=[_ts_csrc()],
            build_directory=bdir,
            extra_cuda_cflags=["-O3", "-arch=sm_70", "-std=c++17", "--use_fast_math", "--ptxas-options=-v"],
            verbose=False,
        )
    return _EXT


def _get_offsets(dev: torch.device, Q: int) -> torch.Tensor:
    key = (dev.index, Q)
    t = _OFFSETS.get(key)
    if t is None:
        t = torch.arange(-(Q - 1), 1, dtype=torch.int32, device=dev)
        _OFFSETS[key] = t
    return t


def _pick_splits(B: int, Q: int) -> int:
    s_max = _splits_cfg()
    target_ctas = 320 if Q <= 2 else (240 if Q <= 4 else 160)
    return max(1, min(s_max, target_ctas // max(1, B)))


def _ensure_runtime_buffers(owner_mod, device: torch.device) -> None:
    if owner_mod._ts_rt_ready:
        return
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.ts_qjl2: runtime buffers first initialized inside CUDA graph capture!"
    )
    owner_mod._ts_q_norm_w1p = (
        1.0 + owner_mod.q_norm.weight.detach().to(device=device, dtype=torch.float32)
    ).contiguous()
    owner_mod._ts_k_norm_w1p = (
        1.0 + owner_mod.k_norm.weight.detach().to(device=device, dtype=torch.float32)
    ).contiguous()
    owner_mod._ts_rt_ready = True


def _ensure_workspace(dev: torch.device, hkv: int = 1):
    key = (dev.index, hkv)
    ws = _WS.get(key)
    if ws is not None:
        return ws
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.ts_qjl2: workspace first allocated inside CUDA graph capture!"
    )
    ext = ts_qjl2_ext()
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ext.init(idx)
    n_po = 16
    n_pml = 16
    with torch.cuda.device(dev):
        for Q in range(1, 9):
            for b in range(1, MAX_B + 1):
                s_req = _pick_splits(b, Q)
                a, c2 = ext.ts_qjl2_workspace(b * hkv, s_req, Q)
                n_po = max(n_po, int(a))
                n_pml = max(n_pml, int(c2))
        po = torch.empty((n_po,), dtype=torch.float32, device=dev)
        pml = torch.empty((n_pml,), dtype=torch.float32, device=dev)
        q_full_buf = torch.empty((MAX_ROUTE_A_TOK * 6 * 256,), dtype=torch.float16, device=dev)
        page_scores = torch.empty((MAX_B * hkv, MAX_PAGES_PER_SEQ), dtype=torch.float32, device=dev)
        page_slot = torch.empty((MAX_B * hkv, MAX_PAGES_PER_SEQ), dtype=torch.int32, device=dev)
        miss_pages = torch.empty((MAX_B * hkv, MAX_PAGES_PER_SEQ), dtype=torch.int32, device=dev)
        if host_fp16v_enabled():
            mk = fp16v_max_k_cfg()
            lse_buf = torch.empty((MAX_ROUTE_A_TOK * hkv * 6,), dtype=torch.float32, device=dev)
            ref_meta = torch.empty((MAX_ROUTE_A_TOK * hkv, mk, 4), dtype=torch.int32, device=dev)
            ref_p = torch.empty((MAX_ROUTE_A_TOK * hkv, mk, 6), dtype=torch.float32, device=dev)
            ref_cnt = torch.zeros((MAX_ROUTE_A_TOK * hkv * 2,), dtype=torch.int32, device=dev)
            if refine_dedup_enabled():
                kp, vp = host_prec_cfg()
                sb = host_plane_bytes(kp) + host_plane_bytes(vp)
                if sb > 0 and (sb & 15) == 0:
                    _ensure_dedup_workspace(dev, sb)
        else:
            lse_buf = ref_meta = ref_p = ref_cnt = None
        for Q in range(1, 9):
            _get_offsets(dev, Q)
    _WS[key] = (po, pml, q_full_buf, page_scores, page_slot, miss_pages, lse_buf, ref_meta, ref_p, ref_cnt)
    if idx == 0:
        tot_mb = (
            (n_po + n_pml) * 4
            + q_full_buf.numel() * 2
            + (page_scores.numel() + page_slot.numel() + miss_pages.numel()) * 4
        ) / (1 << 20)
        log.warning("q27fuse.ts_qjl2: preallocated workspace %.2f MiB on cuda:%d", tot_mb, idx)
    return _WS[key]


def _ensure_tiered_pool(owner_mod, k_cache: torch.Tensor, max_num_seqs: int = 64) -> None:
    """Allocate per-layer Tier-2 mapped host K6V4 slab + Tier-1 GPU Hot-Page LRU cache (outside capture!)."""
    num_blocks = int(k_cache.shape[0])
    page = int(k_cache.shape[1])
    total_sub = num_blocks * (page // PT)
    if owner_mod._ts_hot_map is not None and owner_mod._ts_hot_map.numel() == total_sub:
        return
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.ts_qjl2: tiered pool first allocated inside CUDA graph capture!"
    )
    ext = ts_qjl2_ext()
    dev = k_cache.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()

    n_layers = max(1, len(_ACTIVE_OWNERS))
    per_layer_bytes = int((hot_mb_cfg() * (1 << 20)) / n_layers)
    n_tot = max(256, per_layer_bytes // SUB_BYTES)

    s_pages = owner_mod._ts_sinks // PT
    r_pages = (owner_mod._ts_recent // PT + 2) if owner_mod._ts_recent > 0 else 0
    # Split GPU hot cache cleanly across Zone 0 (Sinks), Zone 1 (Recent), Zone 2 (Cold-Hit LRU)
    n_sink = min(n_tot // 8, max(16, max_num_seqs) * s_pages) if s_pages > 0 else 0
    n_rec = min(n_tot // 4, max(16, max_num_seqs) * r_pages) if r_pages > 0 else 0
    n_cold = max(64, n_tot - n_sink - n_rec)
    n_tot = n_sink + n_rec + n_cold

    owner_mod._ts_n_sink_slots = n_sink
    owner_mod._ts_n_rec_slots = n_rec
    owner_mod._ts_n_cold_slots = n_cold
    owner_mod._ts_num_blocks = num_blocks
    owner_mod._ts_sub_per_blk = page // PT
    hk_prec = owner_mod._ts_host_k_prec
    hv_prec = owner_mod._ts_host_v_prec
    sub_b_host = host_sub_bytes(hk_prec, hv_prec)
    owner_mod._ts_host_sub_bytes = sub_b_host
    # Strictly ONE mapped pinned Host-RAM slab per layer (zero duplication!).
    owner_mod._ts_host_slab = ext.alloc_mapped_pinned_u8(total_sub * sub_b_host, idx)
    if owner_mod._ts_refine_mode != "off":
        owner_mod._ts_ref_stats = torch.zeros((2,), dtype=torch.int64, device=dev)
    else:
        owner_mod._ts_ref_stats = None
    owner_mod._ts_hot_k6v4 = torch.empty((n_tot, SUB_BYTES), dtype=torch.uint8, device=dev)
    owner_mod._ts_hot_map = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
    owner_mod._ts_hot_owner = torch.full((n_tot,), -1, dtype=torch.int32, device=dev)
    owner_mod._ts_hot_sig = torch.zeros((n_tot,), dtype=torch.int64, device=dev)
    owner_mod._ts_hot_ref = torch.zeros((n_tot,), dtype=torch.int32, device=dev)
    owner_mod._ts_hot_cursors = torch.zeros((8,), dtype=torch.int32, device=dev)
    owner_mod._ts_hot_stats = torch.zeros((2,), dtype=torch.int64, device=dev)

    if idx == 0 and owner_mod._ts_tag in ("L3", "mtp0"):
        gpu_mb = (
            owner_mod._ts_hot_k6v4.numel()
            + owner_mod._ts_hot_map.numel() * 4
            + owner_mod._ts_hot_owner.numel() * 4
            + owner_mod._ts_hot_sig.numel() * 8
            + owner_mod._ts_hot_ref.numel() * 4
        ) / (1 << 20)
        host_mb = (total_sub * sub_b_host) / (1 << 20)
        host_lbl = (
            "k6v4"
            if hk_prec == HOST_PREC_K6V4
            else f"{_PREC_NAMES[hk_prec]}/{_PREC_NAMES[hv_prec]}"
        )
        log.warning(
            "q27fuse.ts_qjl2: tiered pool on %s -> GPU hot=%.2f MiB (sink=%d, rec=%d, cold=%d slots), "
            "SINGLE mapped Host slab [%s, %d B/tok]=%.1f MiB (%d sub-pages, top_frac=%.3f, refine=%s, eps=%.4g)",
            owner_mod._ts_tag, gpu_mb, n_sink, n_rec, n_cold,
            host_lbl, sub_b_host // PT, host_mb, total_sub,
            owner_mod._ts_top_frac, owner_mod._ts_refine_mode, owner_mod._ts_fp16v_eps,
        )


def _install_prealloc():
    from vllm.v1.worker.gpu import cudagraph_utils as CU
    from vllm.v1.attention.backends.flash_v100 import kv_layout as _kv_layout
    M = CU.CudaGraphManager
    if getattr(M, "_q27_ts_prealloc", False):
        return
    prev = M.capture

    def capture(self, *a, **kw):
        try:
            dev = torch.device(self.device) if not isinstance(self.device, torch.device) else self.device
            if dev.type == "cuda":
                _ensure_workspace(dev, 1)
                cfg = getattr(self, "vllm_config", None)
                mseqs = int(cfg.scheduler_config.max_num_seqs) if cfg is not None else 64
                for owner in _ACTIVE_OWNERS:
                    _ensure_runtime_buffers(owner, dev)
                    kv_raw = getattr(owner.attn, "kv_cache", None)
                    kv_t = kv_raw[0] if isinstance(kv_raw, (list, tuple)) and len(kv_raw) > 0 else kv_raw
                    if isinstance(kv_t, torch.Tensor) and kv_t.numel() > 0:
                        kc, _ = _kv_layout.split_paged_kv_cache(kv_t)
                        _ensure_tiered_pool(owner, kc, mseqs)
        except Exception as e:  # noqa: BLE001
            log.warning("q27fuse.ts_qjl2: pre-capture init failed (%r)", e)
        return prev(self, *a, **kw)

    M.capture = capture
    M._q27_ts_prealloc = True


def _install_copy_blocks_hook():
    """Mirror PartialPrefixCache CoW block copies into Tier-2 mapped host_k6v4 and invalidate Tier-1 hot slots."""
    try:
        from vllm.v1.worker import utils as _wu
    except Exception:  # noqa: BLE001
        return
    Z = getattr(_wu, "KVBlockZeroer", None)
    if Z is None or getattr(Z, "_q27_ts_copy_patched", False):
        return

    orig_init_meta = Z.init_meta
    orig_copy = Z.copy_block_ids

    def init_meta(self, attn_groups_iter, *a, **kw):
        groups = list(attn_groups_iter)
        name_to_gid: dict[str, int] = {}
        name_to_bs: dict[str, int] = {}
        for grp in groups:
            gid = int(getattr(grp, "kv_cache_group_id", -1))
            spec = getattr(grp, "kv_cache_spec", None)
            sbs = int(getattr(spec, "storage_block_size", 0) or getattr(spec, "block_size", 0) or 0)
            for lname in getattr(grp, "layer_names", ()):
                name_to_gid[lname] = gid
                name_to_bs[lname] = sbs
        for owner in _ACTIVE_OWNERS:
            lname = owner.attn.layer_name
            if lname in name_to_gid:
                owner._ts_kv_group_id = name_to_gid[lname]
                owner._ts_kv_spec_bs = name_to_bs[lname]
        return orig_init_meta(self, groups, *a, **kw)

    def copy_block_ids(self, pairs, group_ids=None):
        orig_copy(self, pairs, group_ids)
        if not pairs or not _ACTIVE_OWNERS:
            return
        has_groups = group_ids is not None and len(group_ids) == len(pairs)
        ext = None
        by_gid_tensors: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        for owner in _ACTIVE_OWNERS:
            if owner._ts_host_slab is None or owner._ts_sub_per_blk <= 0:
                continue
            ogid = int(getattr(owner, "_ts_kv_group_id", -1))
            page = owner._ts_sub_per_blk * PT
            sbs = int(getattr(owner, "_ts_kv_spec_bs", 0) or 0)
            ratio = max(1, sbs // page) if (sbs > page and (sbs % page) == 0) else 1
            key = (ogid, ratio)
            tensors = by_gid_tensors.get(key)
            if tensors is None:
                srcs: list[int] = []
                dsts: list[int] = []
                if has_groups:
                    for (s_blk, d_blk), g in zip(pairs, group_ids):
                        if s_blk < 0 or d_blk < 0 or s_blk == d_blk:
                            continue
                        if ogid >= 0 and g >= 0 and g != ogid:
                            continue
                        for r in range(ratio):
                            srcs.append(int(s_blk) * ratio + r)
                            dsts.append(int(d_blk) * ratio + r)
                else:
                    for s_blk, d_blk in pairs:
                        if s_blk < 0 or d_blk < 0 or s_blk == d_blk:
                            continue
                        for r in range(ratio):
                            srcs.append(int(s_blk) * ratio + r)
                            dsts.append(int(d_blk) * ratio + r)
                if srcs:
                    dev = owner._ts_hot_map.device
                    tensors = (
                        torch.tensor(srcs, dtype=torch.int32, device=dev),
                        torch.tensor(dsts, dtype=torch.int32, device=dev),
                    )
                else:
                    tensors = (None, None)
                by_gid_tensors[key] = tensors
            src_t, dst_t = tensors
            if src_t is None:
                continue
            if ext is None:
                ext = ts_qjl2_ext()
            if ("cow_copy", owner._ts_tag) not in _SEEN and owner._ts_hot_map.device.index == 0 and owner._ts_tag == "L3":
                _SEEN.add(("cow_copy", owner._ts_tag))
                log.warning(
                    "q27fuse.ts_qjl2: PartialPrefixCache CoW host_slab mirror active (gid=%d, ratio=%d, pairs=%d, sub_bytes=%d)",
                    ogid, ratio, int(src_t.numel()), int(owner._ts_host_sub_bytes),
                )
            ext.ts_qjl2_copy_blocks(
                owner._ts_host_slab,
                owner._ts_hot_map,
                owner._ts_hot_owner,
                owner._ts_hot_sig,
                src_t,
                dst_t,
                owner._ts_sub_per_blk,
                owner._ts_num_blocks,
                owner._ts_host_sub_bytes,
            )

    Z.init_meta = init_meta
    Z.copy_block_ids = copy_block_ids
    Z._q27_ts_copy_patched = True


def _tag_aot_cache(tag: str) -> None:
    from vllm.compilation import decorators as D
    if tag not in _AOT_TAGS:
        _AOT_TAGS.append(tag)
    orig = D._model_hash_key
    if not getattr(orig, "_q27_ts_tagged", False):
        def _model_hash_key(fn):
            h = orig(fn)
            if _AOT_TAGS:
                h = hashlib.sha256((h + "|" + "|".join(_AOT_TAGS)).encode()).hexdigest()
            return h

        _model_hash_key._q27_ts_tagged = True
        D._model_hash_key = _model_hash_key

    try:
        from vllm.config.vllm import VllmConfig
        orig_ch = VllmConfig.compute_hash
        if not getattr(orig_ch, "_q27_ts_tagged", False):
            def _compute_hash(self):
                h = orig_ch(self)
                if _AOT_TAGS:
                    h = hashlib.sha256((h + "|" + "|".join(_AOT_TAGS)).encode()).hexdigest()
                return h

            _compute_hash._q27_ts_tagged = True
            VllmConfig.compute_hash = _compute_hash
    except Exception:  # noqa: BLE001
        pass


def _install_hybrid_block_sizing(mtp_on: bool) -> None:
    """Align Mamba/Attention hybrid page sizing to TS-QJL2's 144 B/tok (half_b=72) VRAM index width."""
    try:
        from vllm.platforms.interface import Platform
    except Exception:  # noqa: BLE001
        return
    if getattr(Platform, "_q27_ts_bs_patched", False):
        return
    orig_fn = Platform.update_block_size_for_backend.__func__

    @classmethod
    def _ts_update_block_size(cls, vllm_config):
        mc = vllm_config.model_config
        cc = vllm_config.cache_config
        tc = getattr(mc, "hf_text_config", None)
        is_q35 = getattr(tc, "model_type", "") == "qwen3_5_text" and getattr(tc, "hidden_size", 0) == 5120
        has_mtp = vllm_config.speculative_config is not None
        has_dfly2 = bool(os.environ.get("Q27_DFLY2_CKPT", "").strip())
        if not is_q35 or (has_mtp and not mtp_on and not has_dfly2):
            return orig_fn(cls, vllm_config)

        orig_get_hs = mc.get_head_size
        if (cc.block_size or 0) > 256 and getattr(cc, "mamba_cache_mode", None) == "align":
            cc.block_size = 32
            cc.user_specified_block_size = False
            cc.mamba_block_size = None
            cc.user_specified_mamba_block_size = False
        elif not getattr(cc, "user_specified_block_size", False) and (cc.block_size or 0) > 256:
            cc.block_size = 32
            if not getattr(cc, "user_specified_mamba_block_size", False):
                cc.mamba_block_size = None
        mc.get_head_size = lambda: HALF_B
        try:
            res = orig_fn(cls, vllm_config)
        finally:
            mc.get_head_size = orig_get_hs
        if cc.block_size and (cc.block_size % TILE) != 0:
            cc.block_size = ((cc.block_size + TILE - 1) // TILE) * TILE
        mbs = getattr(cc, "mamba_block_size", None)
        if isinstance(mbs, int) and mbs > 0 and cc.block_size and (mbs % cc.block_size) != 0:
            cc.mamba_block_size = ((mbs + cc.block_size - 1) // cc.block_size) * cc.block_size
        ret = getattr(cc, "prefix_cache_retention_interval", None)
        bs_eff = max(cc.block_size or 0, getattr(cc, "mamba_block_size", None) or 0)
        if isinstance(ret, int) and ret > 0 and bs_eff > 0 and (ret % bs_eff) != 0:
            cc.prefix_cache_retention_interval = ((ret + bs_eff - 1) // bs_eff) * bs_eff
        return res

    Platform.update_block_size_for_backend = _ts_update_block_size
    Platform._q27_ts_bs_patched = True

    try:
        from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
        if not getattr(KVCacheCoordinator, "_q27_ts_ret_patched", False):
            orig_cfg_ret = KVCacheCoordinator.configure_prefix_cache_retention

            def _ts_configure_prefix_cache_retention(self, interval: int):
                if isinstance(interval, int) and interval > 0:
                    mamba = [m for m in self.single_type_managers if hasattr(m, "block_size")]
                    alignment = getattr(self, "lcm_block_size", mamba[0].block_size if mamba else 0)
                    if alignment and alignment > 0 and (interval % alignment) != 0:
                        aligned = ((interval + alignment - 1) // alignment) * alignment
                        log.warning(
                            "q27fuse.ts_qjl2: aligning prefix_cache_retention_interval %d -> %d (alignment=%d)",
                            interval, aligned, alignment,
                        )
                        interval = aligned
                return orig_cfg_ret(self, interval)

            KVCacheCoordinator.configure_prefix_cache_retention = _ts_configure_prefix_cache_retention
            KVCacheCoordinator._q27_ts_ret_patched = True
    except Exception:  # noqa: BLE001
        pass


def _make_ts_impl_forward(owner_mod):
    from vllm.v1.attention.backends.flash_v100 import dense_prefill as _dense_prefill
    from vllm.v1.attention.backends.flash_v100 import kv_layout as _kv_layout
    from vllm.v1.attention.backends.flash_v100 import ops as _ops

    scale = float(owner_mod.scaling)
    eps = float(owner_mod.q_norm.variance_epsilon)
    tag = owner_mod._ts_tag
    sinks = owner_mod._ts_sinks
    recent = owner_mod._ts_recent
    top_frac = owner_mod._ts_top_frac
    seed_k = int(owner_mod._ts_seed_k)
    seed_qjl = int(owner_mod._ts_seed_qjl)
    seed_v = int(owner_mod._ts_seed_v)

    def ts_impl_forward(
        layer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata,
        output: torch.Tensor | None = None,
        output_scale=None,
        output_block_scale=None,
    ) -> torch.Tensor:
        assert output is not None
        if attn_metadata is None:
            if not torch.cuda.is_current_stream_capturing() and output.is_cuda and output.numel() >= 6 * 256:
                q_prof = output.view(-1, 6, 256)
                _dense_prefill.profile_sm70_prefill_workspace(q_prof, 1)
                _dense_prefill.profile_sm70_long_prefix_workspaces(
                    q_prof,
                    num_kv_heads=1,
                    max_model_len=32768,
                    kv_block_size=2048,
                    fp8_bridge=False,
                )
                if tag == "L3":
                    _get_pad = getattr(_dense_prefill, "_get_sm70_79t_q8192_padding_workspace", None)
                    if _get_pad is not None:
                        _get_pad(q_prof[:1].unsqueeze(0), 4096)
                    _get_skv = getattr(_dense_prefill, "_get_prefill_dense_splitkv_workspace", None)
                    if _get_skv is not None and q_prof.shape[0] >= 64:
                        _get_skv(q_prof[:64].unsqueeze(0))
                    # Reserve headroom for Tier-1 GPU Hot-Page cache (hot_mb_cfg) + Route B2 k_all/v_all + workspaces
                    _res_bytes = int((hot_mb_cfg() + 160.0) * (1 << 20))
                    _res = torch.empty((_res_bytes,), dtype=torch.uint8, device=output.device)
                    del _res
            return output.fill_(0)

        ext = ts_qjl2_ext()
        qkv = query
        positions = key
        dev = qkv.device
        dtype = qkv.dtype
        _ensure_runtime_buffers(owner_mod, dev)

        N = int(qkv.shape[0])
        if N == 0:
            return output

        k_cache, v_cache = _kv_layout.split_paged_kv_cache(kv_cache)
        if k_cache.dtype != torch.uint8:
            k_cache = k_cache.view(torch.uint8)
            v_cache = v_cache.view(torch.uint8)
        _ensure_tiered_pool(owner_mod, k_cache)

        slot_mapping = attn_metadata.slot_mapping[:N].contiguous()
        cos_sin_cache = owner_mod.rotary_emb.cos_sin_cache
        k_scale = float(getattr(layer, "_k_scale_float", 1.0))
        v_scale = float(getattr(layer, "_v_scale_float", 1.0))

        hs_slab = owner_mod._ts_host_slab
        hk_prec = owner_mod._ts_host_k_prec
        hv_prec = owner_mod._ts_host_v_prec
        rmode = owner_mod._ts_refine_mode
        refine_on = (rmode != "off")
        refine_k = (rmode == "kv")
        rst = owner_mod._ts_ref_stats
        gk = owner_mod._ts_hot_k6v4
        hm = owner_mod._ts_hot_map
        ho = owner_mod._ts_hot_owner
        hs = owner_mod._ts_hot_sig
        hr = owner_mod._ts_hot_ref
        hc = owner_mod._ts_hot_cursors
        hst = owner_mod._ts_hot_stats
        n_sink = owner_mod._ts_n_sink_slots
        n_rec = owner_mod._ts_n_rec_slots
        n_cold = owner_mod._ts_n_cold_slots
        page_sz = int(k_cache.shape[1])
        num_blks = int(k_cache.shape[0])
        fp16v_eps = owner_mod._ts_fp16v_eps

        is_capturing = torch.cuda.is_current_stream_capturing()
        max_q = int(attn_metadata.max_query_len)
        B_bt = int(attn_metadata.seq_lens.shape[0])

        use_route_a = False
        Q = 1
        if N <= MAX_ROUTE_A_TOK:
            if max_q == 1 and N == B_bt:
                use_route_a = True
                Q = 1
            elif 2 <= max_q <= 8 and B_bt > 0 and N == B_bt * max_q:
                if is_capturing:
                    use_route_a = True
                    Q = max_q
                else:
                    qsl_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
                    if qsl_cpu is not None and len(qsl_cpu) == B_bt + 1:
                        qlens = qsl_cpu[1:] - qsl_cpu[:-1]
                        if bool(torch.all(qlens == max_q).item()):
                            use_route_a = True
                            Q = max_q
                    else:
                        qsl = attn_metadata.query_start_loc
                        if len(qsl) == B_bt + 1:
                            qlens = qsl[1:] - qsl[:-1]
                            if bool(torch.all(qlens == max_q).item()):
                                use_route_a = True
                                Q = max_q

        # ---- Route A: Zero-Sync CUDA-Graph-Safe Tiered Decode & Verify ----
        if use_route_a:
            po, pml, q_full_buf, p_sc, p_sl, p_mp, lse_buf, ref_meta, ref_p, ref_cnt = _ensure_workspace(dev, 1)
            if ("route_a", tag, Q) not in _SEEN and dev.index == 0:
                _SEEN.add(("route_a", tag, Q))
                log.warning(
                    "q27fuse.ts_qjl2: Route A active (%s, B=%d, Q=%d, top_frac=%.3f, S=%d, W=%d, host=%s/%s, refine=%s, cap=%s)",
                    tag, B_bt, Q, top_frac, sinks, recent,
                    _PREC_NAMES[hk_prec], _PREC_NAMES[hv_prec], rmode, is_capturing,
                )
            q_full = q_full_buf[:N * 6 * 256].view(N, 6, 256)

            ext.ts_qjl2_prep_write(
                qkv, positions,
                owner_mod._ts_q_norm_w1p, owner_mod._ts_k_norm_w1p,
                cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
                None, None,
                hs_slab, gk, hm, ho, hs, hr, hc, None,
                sinks, recent, n_sink, n_rec,
                eps, k_scale, v_scale, seed_k, seed_qjl, seed_v,
                hk_prec, hv_prec,
            )

            seq_lens = attn_metadata.seq_lens[:B_bt].contiguous()
            if Q == 1:
                per_row_lens = seq_lens
            else:
                smallq_lens = getattr(attn_metadata, "smallq_decode_seq_lens", None)
                if smallq_lens is not None and int(smallq_lens.shape[0]) >= N:
                    per_row_lens = smallq_lens[:N].contiguous()
                else:
                    offs = _get_offsets(dev, Q)
                    per_row_lens = (seq_lens[:, None] + offs[None, :]).clamp_(min=0).reshape(-1).contiguous()

            S_req = _pick_splits(B_bt, Q)
            if refine_on:
                lse_slice = lse_buf[: N * 6]
                ext.attn_ts_qjl2_mq(
                    q_full, k_cache, v_cache, attn_metadata.block_table[:B_bt],
                    per_row_lens, output, po, pml,
                    p_sc[:B_bt], p_sl[:B_bt], p_mp[:B_bt],
                    hs_slab, gk, hm, ho, hs, hr, hc, hst,
                    scale, k_scale, v_scale, Q, S_req, 1,
                    sinks, recent, top_frac, n_sink, n_rec, n_cold,
                    seed_k, seed_qjl, seed_v, None, lse_slice,
                    hk_prec, hv_prec,
                )
                dedup_args = (None, None, None, None, None)
                sb_rt = host_plane_bytes(hk_prec) + host_plane_bytes(hv_prec)
                if N >= 2 and refine_dedup_enabled() and sb_rt > 0 and (sb_rt & 15) == 0:
                    dedup_args = _ensure_dedup_workspace(dev, sb_rt)
                ext.ts_qjl2_host_refine(
                    q_full, gk, hs_slab, p_sl[:B_bt], attn_metadata.block_table[:B_bt],
                    per_row_lens, lse_slice, output,
                    ref_meta[:N], ref_p[:N], ref_cnt[: 2 * N], rst,
                    page_sz, scale, k_scale, v_scale, Q, fp16v_eps,
                    seed_k, seed_v, qkv,
                    hk_prec, hv_prec, refine_k,
                    *dedup_args,
                )
            else:
                ext.attn_ts_qjl2_mq(
                    q_full, k_cache, v_cache, attn_metadata.block_table[:B_bt],
                    per_row_lens, output, po, pml,
                    p_sc[:B_bt], p_sl[:B_bt], p_mp[:B_bt],
                    hs_slab, gk, hm, ho, hs, hr, hc, hst,
                    scale, k_scale, v_scale, Q, S_req, 1,
                    sinks, recent, top_frac, n_sink, n_rec, n_cold,
                    seed_k, seed_qjl, seed_v, qkv, None,
                    hk_prec, hv_prec,
                )
            return output

        # ---- Route B: Cold / Warm / Chunked Prefill & Mixed Decode+Prefill ----
        has_prefix = _kv_layout.has_prefix_context(attn_metadata)
        num_actual = min(int(attn_metadata.num_actual_tokens), N)
        qsl_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
        qsl = qsl_cpu if qsl_cpu is not None else attn_metadata.query_start_loc.cpu()
        qsl = _kv_layout.normalize_query_start_loc_for_available_tokens(qsl, num_actual)
        num_seqs = len(qsl) - 1

        # Always read authoritative device seq_lens once (under async spec decode, attn_metadata.seq_lens_cpu
        # is an upper bound; slicing k_all/v_all with an upper bound exposes uninitialized NaNs!)
        seq_lens_gpu = attn_metadata.seq_lens[:num_seqs].contiguous() if num_seqs > 0 else None
        seq_lens_cpu = seq_lens_gpu.cpu() if (seq_lens_gpu is not None and (has_prefix or recent > 0)) else None

        tok_seq_lens = None
        if recent > 0 and seq_lens_cpu is not None:
            q_lens_cpu = qsl[1:] - qsl[:-1]
            tsl = torch.repeat_interleave(seq_lens_cpu.to(torch.int32), q_lens_cpu.to(torch.int64))
            if tsl.numel() < N:
                tsl = torch.cat([tsl, torch.zeros((N - tsl.numel(),), dtype=torch.int32)], dim=0)
            tok_seq_lens = tsl[:N].to(dev, non_blocking=True)

        q_full = torch.empty((N, 6, 256), dtype=dtype, device=dev)
        if not has_prefix:
            if ("route_b1", tag) not in _SEEN and dev.index == 0:
                _SEEN.add(("route_b1", tag))
                log.warning("q27fuse.ts_qjl2: Route B1 cold prefill active (%s, N=%d)", tag, num_actual)
            k_full = torch.empty((N, 1, 256), dtype=dtype, device=dev)
            v_full = torch.empty((N, 1, 256), dtype=dtype, device=dev)
            ext.ts_qjl2_prep_write(
                qkv, positions,
                owner_mod._ts_q_norm_w1p, owner_mod._ts_k_norm_w1p,
                cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
                k_full, v_full,
                hs_slab, gk, hm, ho, hs, hr, hc, tok_seq_lens,
                sinks, recent, n_sink, n_rec,
                eps, k_scale, v_scale, seed_k, seed_qjl, seed_v,
                hk_prec, hv_prec,
            )
            _dense_prefill.flash_v100_dense_prefill(
                query=q_full, key=k_full, value=v_full, output=output,
                query_start_loc=qsl, num_actual_tokens=num_actual,
                softmax_scale=scale, causal=True, window_size=(-1, -1),
                query_start_loc_device=attn_metadata.query_start_loc,
            )
            ext.ts_qjl2_gate_only(output, qkv, output)
            return output

        # ---- Route B2: Split Decode (1..8) -> attn_ts_qjl2_mq vs Prefill (>8) -> 79T FA2 ----
        if ("route_b2", tag) not in _SEEN and dev.index == 0:
            _SEEN.add(("route_b2", tag))
            log.warning(
                "q27fuse.ts_qjl2: Route B2 split decode + %s prefill active (%s, seqs=%d)",
                "rotated-K6V4" if hk_prec == HOST_PREC_K6V4 else f"direct-unrotated({_PREC_NAMES[hk_prec]}/{_PREC_NAMES[hv_prec]})",
                tag, num_seqs,
            )
        ext.ts_qjl2_prep_write(
            qkv, positions,
            owner_mod._ts_q_norm_w1p, owner_mod._ts_k_norm_w1p,
            cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
            None, None,
            hs_slab, gk, hm, ho, hs, hr, hc, tok_seq_lens,
            sinks, recent, n_sink, n_rec,
            eps, k_scale, v_scale, seed_k, seed_qjl, seed_v,
            hk_prec, hv_prec,
        )

        if num_seqs == 0:
            if num_actual < N:
                output[num_actual:].zero_()
            return output

        qsl_list = qsl.tolist()
        seq_lens_list = seq_lens_cpu.tolist()
        dec_groups: dict[int, list[int]] = {}
        pf_seqs: list[int] = []
        max_dec_len = MAX_PAGES_PER_SEQ * PT
        for b_i in range(num_seqs):
            qs = qsl_list[b_i]
            qe = qsl_list[b_i + 1]
            ql = qe - qs
            sl = seq_lens_list[b_i]
            if ql <= 0:
                continue
            if sl <= 0:
                output[qs:qe].zero_()
                continue
            if 1 <= ql <= 8 and sl <= max_dec_len:
                dec_groups.setdefault(ql, []).append(b_i)
            else:
                pf_seqs.append(b_i)

        block_table = attn_metadata.block_table

        # 1. Decode sequences (1 <= q_len <= 8): grouped by unique q_len -> fused attn_ts_qjl2_mq (zero gather_dequant!)
        if dec_groups:
            po, pml, _, p_sc, p_sl, p_mp, lse_buf, ref_meta, ref_p, ref_cnt = _ensure_workspace(dev, 1)
            for Q_g, b_ids_all in dec_groups.items():
                for g0 in range(0, len(b_ids_all), MAX_B):
                    b_ids = b_ids_all[g0 : g0 + MAX_B]
                    B_g = len(b_ids)
                    is_contig = (b_ids[-1] - b_ids[0] + 1 == B_g)
                    if is_contig:
                        b0, b1 = b_ids[0], b_ids[-1] + 1
                        t0, t1 = qsl_list[b0], qsl_list[b1]
                        q_g = q_full[t0:t1]
                        qkv_g = qkv[t0:t1]
                        out_slice = output[t0:t1]
                        out_g = out_slice if out_slice.is_contiguous() else torch.empty(
                            (B_g * Q_g, 6, 256), dtype=dtype, device=dev
                        )
                        bt_g = block_table[b0:b1]
                        sl_g = seq_lens_gpu[b0:b1]
                        t_idx_t = None
                    else:
                        b_idx_t = torch.tensor(b_ids, dtype=torch.int64, device=dev)
                        tok_ids = [t for bi in b_ids for t in range(qsl_list[bi], qsl_list[bi] + Q_g)]
                        t_idx_t = torch.tensor(tok_ids, dtype=torch.int64, device=dev)
                        q_g = q_full.index_select(0, t_idx_t).contiguous()
                        qkv_g = qkv.index_select(0, t_idx_t).contiguous()
                        out_slice = None
                        out_g = torch.empty((B_g * Q_g, 6, 256), dtype=dtype, device=dev)
                        bt_g = block_table.index_select(0, b_idx_t).contiguous()
                        sl_g = seq_lens_gpu.index_select(0, b_idx_t).contiguous()

                    if Q_g == 1:
                        per_row_lens_g = sl_g.contiguous()
                    else:
                        offs = _get_offsets(dev, Q_g)
                        per_row_lens_g = (sl_g[:, None] + offs[None, :]).clamp_(min=0).reshape(-1).contiguous()

                    S_req = _pick_splits(B_g, Q_g)
                    N_g = B_g * Q_g
                    if refine_on and N_g <= MAX_ROUTE_A_TOK:
                        lse_slice = lse_buf[: N_g * 6]
                        ext.attn_ts_qjl2_mq(
                            q_g, k_cache, v_cache, bt_g,
                            per_row_lens_g, out_g, po, pml,
                            p_sc[:B_g], p_sl[:B_g], p_mp[:B_g],
                            hs_slab, gk, hm, ho, hs, hr, hc, hst,
                            scale, k_scale, v_scale, Q_g, S_req, 1,
                            sinks, recent, top_frac, n_sink, n_rec, n_cold,
                            seed_k, seed_qjl, seed_v, None, lse_slice,
                            hk_prec, hv_prec,
                        )
                        dedup_args_g = (None, None, None, None, None)
                        sb_rt_g = host_plane_bytes(hk_prec) + host_plane_bytes(hv_prec)
                        if N_g >= 2 and refine_dedup_enabled() and sb_rt_g > 0 and (sb_rt_g & 15) == 0:
                            dedup_args_g = _ensure_dedup_workspace(dev, sb_rt_g)
                        ext.ts_qjl2_host_refine(
                            q_g, gk, hs_slab, p_sl[:B_g], bt_g,
                            per_row_lens_g, lse_slice, out_g,
                            ref_meta[:N_g], ref_p[:N_g], ref_cnt[: 2 * N_g], rst,
                            page_sz, scale, k_scale, v_scale, Q_g, fp16v_eps,
                            seed_k, seed_v, qkv_g,
                            hk_prec, hv_prec, refine_k,
                            *dedup_args_g,
                        )
                    else:
                        ext.attn_ts_qjl2_mq(
                            q_g, k_cache, v_cache, bt_g,
                            per_row_lens_g, out_g, po, pml,
                            p_sc[:B_g], p_sl[:B_g], p_mp[:B_g],
                            hs_slab, gk, hm, ho, hs, hr, hc, hst,
                            scale, k_scale, v_scale, Q_g, S_req, 1,
                            sinks, recent, top_frac, n_sink, n_rec, n_cold,
                            seed_k, seed_qjl, seed_v, qkv_g, None,
                            hk_prec, hv_prec,
                        )
                    if t_idx_t is not None:
                        output.index_copy_(0, t_idx_t, out_g)
                    elif out_g is not out_slice:
                        out_slice.copy_(out_g)

        # 2. Prefill sequences (q_len > 8): direct unrotated gather (unified host) or rotated-K6V4 gather + 79T FA2!
        if pf_seqs:
            n_pf = len(pf_seqs)
            if pf_seqs[-1] - pf_seqs[0] + 1 == n_pf:
                pf_bt = block_table[pf_seqs[0] : pf_seqs[-1] + 1]
                pf_sl_gpu = seq_lens_gpu[pf_seqs[0] : pf_seqs[-1] + 1].contiguous()
            else:
                pf_idx_t = torch.tensor(pf_seqs, dtype=torch.int64, device=dev)
                pf_bt = block_table.index_select(0, pf_idx_t).contiguous()
                pf_sl_gpu = seq_lens_gpu.index_select(0, pf_idx_t).contiguous()

            pf_sl_cpu = torch.tensor([seq_lens_list[bi] for bi in pf_seqs], dtype=torch.int32)
            cu_kv_cpu = torch.zeros((n_pf + 1,), dtype=torch.int32)
            torch.cumsum(pf_sl_cpu, dim=0, out=cu_kv_cpu[1:])
            total_kv = int(cu_kv_cpu[-1].item())
            cu_kv_gpu = cu_kv_cpu.to(dev, non_blocking=True)

            k_all = torch.empty((total_kv, 1, 256), dtype=dtype, device=dev)
            v_all = torch.empty((total_kv, 1, 256), dtype=dtype, device=dev)
            use_rotated_fa2 = (hk_prec == HOST_PREC_K6V4)
            if use_rotated_fa2:
                ext.ts_qjl2_gather_dequant(
                    k_cache, v_cache, hs_slab, gk, hm, ho, hs,
                    pf_bt, pf_sl_gpu, cu_kv_gpu, k_all, v_all,
                    k_scale, v_scale, seed_k, seed_v, True,
                )
            else:
                ext.ts_qjl2_gather_host_kv(
                    hs_slab, page_sz, num_blks,
                    pf_bt, pf_sl_gpu, cu_kv_gpu, k_all, v_all,
                    hk_prec, hv_prec,
                )

            try_fa2_d256 = getattr(_dense_prefill, "try_sm70_fa2_d256_prefill", None)
            cu_pairs_gpu = None
            if try_fa2_d256 is not None:
                cu_pairs_cpu = torch.zeros((n_pf, 2, 2), dtype=torch.int32)
                for idx_p, b_i in enumerate(pf_seqs):
                    cu_pairs_cpu[idx_p, 0, 1] = qsl_list[b_i + 1] - qsl_list[b_i]
                    cu_pairs_cpu[idx_p, 1, 1] = seq_lens_list[b_i]
                cu_pairs_gpu = cu_pairs_cpu.to(dev, non_blocking=True)

            flash_attn_func = None
            cu_kv_list = cu_kv_cpu.tolist()
            for idx_p, b_i in enumerate(pf_seqs):
                qs = qsl_list[b_i]
                qe = qsl_list[b_i + 1]
                ks = cu_kv_list[idx_p]
                ke = cu_kv_list[idx_p + 1]
                q_len = qe - qs
                kv_len = ke - ks
                if q_len <= 0:
                    continue
                if kv_len <= 0:
                    output[qs:qe].zero_()
                    continue

                q_seq = q_full[qs:qe]
                if use_rotated_fa2:
                    ext.ts_qjl2_rot_q(q_seq, q_seq, seed_k)

                out_slice = output[qs:qe]
                out_contig = out_slice if out_slice.is_contiguous() else torch.empty(
                    (q_len, 6, 256), dtype=dtype, device=dev
                )
                q_4d = q_seq.unsqueeze(0)
                k_4d = k_all[ks:ke].unsqueeze(0)
                v_4d = v_all[ks:ke].unsqueeze(0)
                o_4d = out_contig.unsqueeze(0)

                fa2_res = None
                if try_fa2_d256 is not None and q_len >= 64:
                    fa2_res = try_fa2_d256(
                        q_4d,
                        k_4d,
                        v_4d,
                        cu_seqlens_q=cu_pairs_gpu[idx_p, 0],
                        cu_seqlens_k=cu_pairs_gpu[idx_p, 1],
                        max_seqlen_q=q_len,
                        max_seqlen_k=kv_len,
                        softmax_scale=scale,
                        causal=True,
                        window_size=(-1, -1),
                        out=o_4d,
                    )
                if fa2_res is None:
                    if flash_attn_func is None:
                        flash_attn_func = _ops.get_flash_ops()[0]
                    flash_attn_func(
                        q_4d,
                        k_4d,
                        v_4d,
                        softmax_scale=scale,
                        causal=True,
                        out=o_4d,
                    )
                    out_raw_3d = out_contig
                else:
                    out_raw_3d = fa2_res.squeeze(0)

                if use_rotated_fa2:
                    ext.ts_qjl2_unrot_gate(out_raw_3d, qkv[qs:qe], out_contig, seed_v)
                else:
                    ext.ts_qjl2_gate_only(out_raw_3d, qkv[qs:qe], out_contig)
                if out_contig is not out_slice:
                    out_slice.copy_(out_contig)

        if num_actual < N:
            output[num_actual:].zero_()
        return output

    return ts_impl_forward


def apply() -> None:
    if not enabled():
        return
    assert (os.environ.get("Q27_K8V4", "0") or "0").strip() in ("", "0", "false", "False"), "q27fuse: Q27_TS_QJL2 and Q27_K8V4 are mutually exclusive!"
    assert (os.environ.get("Q27_K6V4", "0") or "0").strip() in ("", "0", "false", "False"), "q27fuse: Q27_TS_QJL2 and Q27_K6V4 are mutually exclusive!"

    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    from vllm.utils.torch_utils import _encode_layer_name

    if getattr(Qwen3NextAttention, "_q27_ts_patched", False):
        return

    sinks = sinks_cfg()
    recent = recent_cfg()
    top_frac = top_frac_cfg()
    mtp_on = mtp_enabled()
    rmode = refine_mode_cfg()
    hk_prec, hv_prec = host_prec_cfg()
    fp16v_eps = fp16v_eps_cfg()
    _tag_aot_cache(
        f"q27fuse.ts_qjl2/tf{top_frac:.4f}/s{sinks}/r{recent}/m{int(mtp_on)}/"
        f"hk{hk_prec}/hv{hv_prec}/ref{rmode}/v2"
    )
    _install_hybrid_block_sizing(mtp_on)

    orig_init = Qwen3NextAttention.__init__
    orig_fwd = Qwen3NextAttention.forward

    def __init__(self, config, model_config=None, cache_config=None, quant_config=None, prefix=""):
        orig_init(self, config, model_config, cache_config, quant_config, prefix)
        self._ts_active = False
        is_mtp = "mtp" in (prefix or "").lower()
        if is_mtp:
            if not mtp_on:
                return
            tag = "mtp0"
        else:
            if self.layer_idx not in FULL_LAYER_SET:
                return
            tag = f"L{self.layer_idx}"

        tp_rank = get_tensor_model_parallel_rank()
        sk, sq, sv = layer_seeds(tag, tp_rank)
        self.sm70_qk_rope_prep = False
        self._ts_active = True
        self._ts_tag = tag
        self._ts_sinks = sinks
        self._ts_recent = recent
        self._ts_top_frac = top_frac
        self._ts_seed_k = sk
        self._ts_seed_qjl = sq
        self._ts_seed_v = sv
        self._ts_rt_ready = False
        self._ts_encoded_name = _encode_layer_name(self.attn.layer_name)
        self._ts_host_slab = None
        self._ts_host_k_prec = hk_prec
        self._ts_host_v_prec = hv_prec
        self._ts_host_sub_bytes = host_sub_bytes(hk_prec, hv_prec)
        self._ts_refine_mode = rmode
        self._ts_ref_stats = None
        self._ts_fp16v_eps = fp16v_eps
        self._ts_hot_k6v4 = None
        self._ts_hot_map = None
        self._ts_hot_owner = None
        self._ts_hot_sig = None
        self._ts_hot_ref = None
        self._ts_hot_cursors = None
        self._ts_hot_stats = None
        self._ts_n_sink_slots = 0
        self._ts_n_rec_slots = 0
        self._ts_n_cold_slots = 0
        self._ts_num_blocks = 0
        self._ts_sub_per_blk = 0
        self._ts_kv_group_id = -1
        self._ts_kv_spec_bs = 0

        _ACTIVE_OWNERS.append(self)

        attn_mod = self.attn
        orig_get_spec = attn_mod.get_kv_cache_spec

        def _ts_get_kv_cache_spec(vllm_config):
            spec = orig_get_spec(vllm_config)
            if spec is None:
                return None
            assert spec.dtype in (torch.uint8, torch.float8_e4m3fn), (
                f"q27fuse.ts_qjl2 requires --kv-cache-dtype fp8, got spec.dtype={spec.dtype}"
            )
            return dataclasses.replace(spec, head_size=HALF_B, head_size_v=HALF_B)

        attn_mod.get_kv_cache_spec = _ts_get_kv_cache_spec
        attn_mod.impl.forward = _make_ts_impl_forward(self)

        if tp_rank == 0 and tag in ("L3", "mtp0"):
            host_lbl = "k6v4" if hk_prec == HOST_PREC_K6V4 else f"{_PREC_NAMES[hk_prec]}/{_PREC_NAMES[hv_prec]}"
            log.warning(
                "q27fuse.ts_qjl2: active on %s (144 B/tok VRAM idx, single Host slab [%s, %d B/tok], "
                "top_frac=%.3f, sinks=%d, recent=%d, hot_mb=%.0f, refine=%s, eps=%.4g)",
                tag, host_lbl, host_sub_bytes(hk_prec, hv_prec) // PT,
                top_frac, sinks, recent, hot_mb_cfg(), rmode, fp16v_eps,
            )

    def forward(self, positions: torch.Tensor, output: torch.Tensor | None, hidden_states: torch.Tensor):
        if not getattr(self, "_ts_active", False):
            return orig_fwd(self, positions, output, hidden_states)

        n = hidden_states.shape[0]
        qkv, _ = self.qkv_proj(hidden_states)
        attn_out = torch.empty((n, self.q_size), dtype=hidden_states.dtype, device=hidden_states.device)
        torch.ops.vllm.unified_attention_with_output(
            qkv,
            positions,
            positions,
            attn_out.view(n, self.num_heads, self.head_dim),
            self._ts_encoded_name,
        )
        projected_output, _ = self.o_proj(attn_out)
        if output is not None:
            output[:] = projected_output
        return projected_output

    Qwen3NextAttention.__init__ = __init__
    Qwen3NextAttention.forward = forward
    Qwen3NextAttention._q27_ts_patched = True
    _install_prealloc()
    _install_copy_blocks_hook()
    log.warning(
        "q27fuse.ts_qjl2: patched Qwen3NextAttention (144 B/tok VRAM idx, top_frac=%.3f, sinks=%d, recent=%d, mtp=%s)",
        top_frac, sinks, recent, mtp_on,
    )
