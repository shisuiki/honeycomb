"""q27fuse.k6v4 - Zero-spill Volta (sm_70) TurboQuant K6V4 paged KV cache & Exact-FP8 Sinks/Recent backend for Qwen3.8-27B.

Activated only when Q27_K6V4=1 (mutually exclusive with Q27_K8V4, Q27_TS_QJL2; zero impact when unset/0).

Storage layout inside standard vLLM kv_cache [num_blocks, 2, page, Hkv, 168] uint8 (336 B/tok, 1.524x over FP8):
  - Region 0 (K4_hi):   [page, Hkv, 128] uint8  sign + top-3 FP6 E2M3 bits of H_256(D_K k) (16B-aligned, byte-paired)
  - Region 1 (K2_lo):   [page, Hkv, 64]  uint8  bottom-2 FP6 E2M3 bits of H_256(D_K k)     (16B-aligned, byte-paired)
  - Region 2 (V4):      [page, Hkv, 128] uint8  4-bit V4 codes of H_256(D_V v)             (16B-aligned, byte-paired)
  - Region 3 (KV_meta): [page, Hkv, 8]   fp16   [k_rms, v_rms, ...]                        (16B-aligned)
  100% compatible with vLLM APC, KV eviction, DFly2-KV, and native CPU KV offloading without core vLLM edits.

Environment flags:
  Q27_K6V4=1            Enable TurboQuant K6V4 paged KV cache (default 0)
  Q27_K6V4_SINKS=64     Keep first S tokens (rounded to multiple of 32) in rotated Exact-FP8 V via ExactVPool (0 disables)
  Q27_K6V4_RECENT=256   Keep last W tokens/seq (rounded to multiple of 32) in rotated Exact-FP8 V via ExactVPool (0 disables)
  Q27_K6V4_POOL_SLOTS=0 Optional override for ExactVPool total 32-token tile slots per layer (0 = auto)
  Q27_K6V4_S=128        Max KV split count (default 128)
"""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
import torch

log = logging.getLogger("q27fuse.k6v4")

FULL_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63)
FULL_LAYER_SET = set(FULL_LAYERS)
HALF_B = 168
TILE = 32
MAX_B = 256
MAX_ROUTE_A_TOK = 2048

_EXT = None
_WS: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_OFFSETS: dict[tuple, torch.Tensor] = {}
_SEEN: set = set()
_ACTIVE_OWNERS: list = []
_AOT_TAGS: list[str] = []


def enabled() -> bool:
    return (os.environ.get("Q27_K6V4", "") or "0").strip() not in ("", "0", "false", "False")


def sinks_cfg() -> int:
    v = int(os.environ.get("Q27_K6V4_SINKS", "64") or "0")
    return ((v + 31) & ~31) if v > 0 else 0


def recent_cfg() -> int:
    v = int(os.environ.get("Q27_K6V4_RECENT", "256") or "0")
    return ((v + 31) & ~31) if v > 0 else 0


def mtp_enabled() -> bool:
    return (os.environ.get("Q27_K6V4_MTP", "1") or "1").strip() not in ("0", "false", "False")


def _splits_cfg() -> int:
    return int(os.environ.get("Q27_K6V4_S", "128") or "128")


def _pool_slots_override() -> int:
    return int(os.environ.get("Q27_K6V4_POOL_SLOTS", "0") or "0")


def layer_seeds(tag: str, tp_rank: int) -> tuple[int, int]:
    hk = hashlib.sha256(f"q27.k6v4.K.{tag}.r{tp_rank}".encode()).digest()
    hv = hashlib.sha256(f"q27.k6v4.V.{tag}.r{tp_rank}".encode()).digest()
    return int.from_bytes(hk[:4], "little"), int.from_bytes(hv[:4], "little")


def _k6v4_csrc() -> str:
    env_src = os.environ.get("Q27_K6V4_CSRC", "").strip()
    if env_src and os.path.isfile(env_src):
        return env_src
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "attn_k6v4_mq.cu")


def k6v4_ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load
        from .ops import default_build_dir
        bdir = os.environ.get("Q27_K6V4_BUILD", "").strip() or default_build_dir("_k6v4")
        os.makedirs(bdir, exist_ok=True)
        _EXT = load(
            name="q27_attn_k6v4_mq",
            sources=[_k6v4_csrc()],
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
    if owner_mod._k6v4_rt_ready:
        return
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.k6v4: runtime buffers first initialized inside CUDA graph capture!"
    )
    owner_mod._k6v4_q_norm_w1p = (
        1.0 + owner_mod.q_norm.weight.detach().to(device=device, dtype=torch.float32)
    ).contiguous()
    owner_mod._k6v4_k_norm_w1p = (
        1.0 + owner_mod.k_norm.weight.detach().to(device=device, dtype=torch.float32)
    ).contiguous()
    owner_mod._k6v4_rt_ready = True


def _ensure_workspace(dev: torch.device, hkv: int = 1):
    key = (dev.index, hkv)
    ws = _WS.get(key)
    if ws is not None:
        return ws
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.k6v4: workspace first allocated inside CUDA graph capture!"
    )
    ext = k6v4_ext()
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ext.init(idx)
    use_ex = (sinks_cfg() > 0) or (recent_cfg() > 0)
    n_po = 16
    n_pml = 16
    with torch.cuda.device(dev):
        for Q in range(1, 9):
            for b in range(1, MAX_B + 1):
                s_req = _pick_splits(b, Q)
                a, c2 = ext.k6v4_workspace(b * hkv, s_req, Q, use_ex)
                n_po = max(n_po, int(a))
                n_pml = max(n_pml, int(c2))
        po = torch.empty((n_po,), dtype=torch.float32, device=dev)
        pml = torch.empty((n_pml,), dtype=torch.float32, device=dev)
        q_full_buf = torch.empty((MAX_ROUTE_A_TOK * 6 * 256,), dtype=torch.float16, device=dev)
        for Q in range(1, 9):
            _get_offsets(dev, Q)
    _WS[key] = (po, pml, q_full_buf)
    if idx == 0:
        tot_mb = ((n_po + n_pml) * 4 + q_full_buf.numel() * 2) / (1 << 20)
        log.warning(
            "q27fuse.k6v4: preallocated workspace %.2f MiB on cuda:%d (po=%d, pml=%d, exact=%s)",
            tot_mb, idx, n_po, n_pml, use_ex,
        )
    return _WS[key]


def _ensure_exact_pool(owner_mod, k_cache: torch.Tensor, max_num_seqs: int = 64) -> None:
    """Allocate per-layer rotated ExactVPool buffers once kv_cache shape is known (outside CUDA graph capture!)."""
    sinks = owner_mod._k6v4_sinks
    recent = owner_mod._k6v4_recent
    if sinks <= 0 and recent <= 0:
        return
    num_blocks = int(k_cache.shape[0])
    page = int(k_cache.shape[1])
    hkv = int(k_cache.shape[2])
    total_sub = num_blocks * (page // TILE)
    if owner_mod._k6v4_exact_map is not None and owner_mod._k6v4_exact_map.numel() == total_sub:
        return
    assert not torch.cuda.is_current_stream_capturing(), (
        "q27fuse.k6v4: ExactVPool first allocated inside CUDA graph capture!"
    )
    dev = k_cache.device
    ovr = _pool_slots_override()
    s_tiles = sinks // TILE
    r_tiles = (recent // TILE + 2) if recent > 0 else 0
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
        n_rec = min(512, max(32, max_num_seqs) * r_tiles) if r_tiles > 0 else 0
    n_tot = n_sink + n_rec
    owner_mod._k6v4_n_sink_slots = n_sink
    owner_mod._k6v4_n_rec_slots = n_rec
    owner_mod._k6v4_exact_map = torch.full((total_sub,), -1, dtype=torch.int32, device=dev)
    owner_mod._k6v4_exact_owner = torch.full((n_tot,), -1, dtype=torch.int32, device=dev)
    owner_mod._k6v4_exact_sig = torch.zeros((n_tot,), dtype=torch.int64, device=dev)
    owner_mod._k6v4_exact_v = torch.empty((n_tot, TILE, hkv, 256), dtype=torch.uint8, device=dev)
    owner_mod._k6v4_exact_cursors = torch.zeros((2,), dtype=torch.int32, device=dev)
    if dev.index == 0 and owner_mod._k6v4_tag in ("L3", "mtp0"):
        mb = (
            owner_mod._k6v4_exact_v.numel()
            + owner_mod._k6v4_exact_map.numel() * 4
            + owner_mod._k6v4_exact_owner.numel() * 4
            + owner_mod._k6v4_exact_sig.numel() * 8
        ) / (1 << 20)
        log.warning(
            "q27fuse.k6v4: ExactVPool on %s -> sinks=%d (%d slots), recent=%d (%d slots), %.2f MiB/layer",
            owner_mod._k6v4_tag, sinks, n_sink, recent, n_rec, mb,
        )


def _install_prealloc():
    from vllm.v1.worker.gpu import cudagraph_utils as CU
    from vllm.v1.attention.backends.flash_v100 import kv_layout as _kv_layout
    M = CU.CudaGraphManager
    if getattr(M, "_q27_k6v4_prealloc", False):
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
                        _ensure_exact_pool(owner, kc, mseqs)
        except Exception as e:  # noqa: BLE001
            log.warning("q27fuse.k6v4: pre-capture init failed (%r)", e)
        return prev(self, *a, **kw)

    M.capture = capture
    M._q27_k6v4_prealloc = True


def _tag_aot_cache(tag: str) -> None:
    from vllm.compilation import decorators as D
    if tag not in _AOT_TAGS:
        _AOT_TAGS.append(tag)
    orig = D._model_hash_key
    if not getattr(orig, "_q27_k6v4_tagged", False):
        def _model_hash_key(fn):
            h = orig(fn)
            if _AOT_TAGS:
                h = hashlib.sha256((h + "|" + "|".join(_AOT_TAGS)).encode()).hexdigest()
            return h

        _model_hash_key._q27_k6v4_tagged = True
        D._model_hash_key = _model_hash_key

    try:
        from vllm.config.vllm import VllmConfig
        orig_ch = VllmConfig.compute_hash
        if not getattr(orig_ch, "_q27_k6v4_tagged", False):
            def _compute_hash(self):
                h = orig_ch(self)
                if _AOT_TAGS:
                    h = hashlib.sha256((h + "|" + "|".join(_AOT_TAGS)).encode()).hexdigest()
                return h

            _compute_hash._q27_k6v4_tagged = True
            VllmConfig.compute_hash = _compute_hash
    except Exception:  # noqa: BLE001
        pass


def _install_hybrid_block_sizing(mtp_on: bool) -> None:
    """Align Mamba/Attention hybrid page sizing to K6V4's 336 B/tok (half_b=168) width."""
    try:
        from vllm.platforms.interface import Platform
    except Exception:  # noqa: BLE001
        return
    if getattr(Platform, "_q27_k6v4_bs_patched", False):
        return
    orig_fn = Platform.update_block_size_for_backend.__func__

    @classmethod
    def _k6v4_update_block_size(cls, vllm_config):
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

    Platform.update_block_size_for_backend = _k6v4_update_block_size
    Platform._q27_k6v4_bs_patched = True

    try:
        from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
        if not getattr(KVCacheCoordinator, "_q27_k6v4_ret_patched", False):
            orig_cfg_ret = KVCacheCoordinator.configure_prefix_cache_retention

            def _k6v4_configure_prefix_cache_retention(self, interval: int):
                if isinstance(interval, int) and interval > 0:
                    mamba = [m for m in self.single_type_managers if hasattr(m, "block_size")]
                    alignment = getattr(self, "lcm_block_size", mamba[0].block_size if mamba else 0)
                    if alignment and alignment > 0 and (interval % alignment) != 0:
                        interval = ((interval + alignment - 1) // alignment) * alignment
                return orig_cfg_ret(self, interval)

            KVCacheCoordinator.configure_prefix_cache_retention = _k6v4_configure_prefix_cache_retention
            KVCacheCoordinator._q27_k6v4_ret_patched = True
    except Exception:  # noqa: BLE001
        pass


def _make_k6v4_impl_forward(owner_mod):
    """Wrap Attention.impl.forward for a TurboQuant K6V4 full-attention layer.

    Caller passes:
      query  = qkv [N, 3584] fp16 contiguous (raw qkv_proj output)
      key    = positions ([N] or [3, N], int64/int32)
      output = [N, 6, 256] fp16 contiguous (written with post-gate attention output)
    """
    from vllm.v1.attention.backends.flash_v100 import dense_prefill as _dense_prefill
    from vllm.v1.attention.backends.flash_v100 import kv_layout as _kv_layout
    from vllm.v1.attention.backends.flash_v100 import ops as _ops

    scale = float(owner_mod.scaling)
    eps = float(owner_mod.q_norm.variance_epsilon)
    tag = owner_mod._k6v4_tag
    sinks = owner_mod._k6v4_sinks
    recent = owner_mod._k6v4_recent
    seed_k = int(owner_mod._k6v4_seed_k)
    seed_v = int(owner_mod._k6v4_seed_v)

    def k6v4_impl_forward(
        layer,
        query: torch.Tensor,       # qkv [N, 3584]
        key: torch.Tensor,         # positions
        value: torch.Tensor,       # unused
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
                    # Reserve headroom for ExactVPool (~52 MiB) + Route B2 k_all/v_all + workspaces
                    _res = torch.empty((160 * 1024 * 1024,), dtype=torch.uint8, device=output.device)
                    del _res
            return output.fill_(0)

        ext = k6v4_ext()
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
        _ensure_exact_pool(owner_mod, k_cache)

        slot_mapping = attn_metadata.slot_mapping[:N].contiguous()
        cos_sin_cache = owner_mod.rotary_emb.cos_sin_cache
        k_scale = float(getattr(layer, "_k_scale_float", 1.0))
        v_scale = float(getattr(layer, "_v_scale_float", 1.0))

        em = owner_mod._k6v4_exact_map
        eo = owner_mod._k6v4_exact_owner
        es = owner_mod._k6v4_exact_sig
        ev = owner_mod._k6v4_exact_v
        ec = owner_mod._k6v4_exact_cursors
        n_sink = owner_mod._k6v4_n_sink_slots
        n_rec = owner_mod._k6v4_n_rec_slots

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

        # ---- Route A: 2-Kernel Fused Decode & MTP Verify (Zero Allocations Inside Capture!) ----
        if use_route_a:
            po, pml, q_full_buf = _ensure_workspace(dev, 1)
            if ("route_a", tag, Q) not in _SEEN and dev.index == 0:
                _SEEN.add(("route_a", tag, Q))
                log.warning(
                    "q27fuse.k6v4: Route A active (%s, B=%d, Q=%d, S=%d, W=%d, cap=%s)",
                    tag, B_bt, Q, sinks, recent, is_capturing,
                )
            q_full = q_full_buf[:N * 6 * 256].view(N, 6, 256)

            ext.k6v4_prep_write(
                qkv, positions,
                owner_mod._k6v4_q_norm_w1p, owner_mod._k6v4_k_norm_w1p,
                cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
                None, None,
                em, eo, es, ev, ec, None,
                sinks, recent, n_sink, n_rec,
                eps, k_scale, v_scale, seed_k, seed_v,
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
            ext.attn_k6v4_mq(
                q_full, k_cache, v_cache, attn_metadata.block_table[:B_bt],
                per_row_lens, output, po, pml,
                scale, k_scale, v_scale, Q, S_req, 1, seed_k, seed_v,
                qkv, None, em, es, ev,
            )
            return output

        # ---- Route B: Cold / Warm / Chunked Prefill ----
        has_prefix = _kv_layout.has_prefix_context(attn_metadata)
        num_actual = min(int(attn_metadata.num_actual_tokens), N)
        qsl_cpu = getattr(attn_metadata, "query_start_loc_cpu", None)
        qsl = qsl_cpu if qsl_cpu is not None else attn_metadata.query_start_loc.cpu()
        qsl = _kv_layout.normalize_query_start_loc_for_available_tokens(qsl, num_actual)
        num_seqs = len(qsl) - 1

        # Exact GPU seq_lens (never rely on seq_lens_cpu, which may be an upper bound under async spec!)
        seq_lens_gpu = attn_metadata.seq_lens[:num_seqs].contiguous() if num_seqs > 0 else attn_metadata.seq_lens[:0]
        seq_lens_auth = None
        tok_seq_lens = None
        if recent > 0 and em is not None and num_seqs > 0:
            seq_lens_auth = seq_lens_gpu.cpu()
            q_lens_cpu = qsl[1:] - qsl[:-1]
            tsl = torch.repeat_interleave(seq_lens_auth.to(torch.int32), q_lens_cpu.to(torch.int64))
            if tsl.numel() < N:
                pad = torch.zeros((N - tsl.numel(),), dtype=torch.int32)
                tsl = torch.cat([tsl, pad], dim=0)
            tok_seq_lens = tsl[:N].to(dev, non_blocking=True)

        q_full = torch.empty((N, 6, 256), dtype=dtype, device=dev)
        if not has_prefix:
            if ("route_b1", tag) not in _SEEN and dev.index == 0:
                _SEEN.add(("route_b1", tag))
                log.warning(
                    "q27fuse.k6v4: Route B1 cold prefill active (%s, N=%d, S=%d, W=%d)",
                    tag, num_actual, sinks, recent,
                )
            k_full = torch.empty((N, 1, 256), dtype=dtype, device=dev)
            v_full = torch.empty((N, 1, 256), dtype=dtype, device=dev)
            ext.k6v4_prep_write(
                qkv, positions,
                owner_mod._k6v4_q_norm_w1p, owner_mod._k6v4_k_norm_w1p,
                cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
                k_full, v_full,
                em, eo, es, ev, ec, tok_seq_lens,
                sinks, recent, n_sink, n_rec,
                eps, k_scale, v_scale, seed_k, seed_v,
            )
            _dense_prefill.flash_v100_dense_prefill(
                query=q_full,
                key=k_full,
                value=v_full,
                output=output,
                query_start_loc=qsl,
                num_actual_tokens=num_actual,
                softmax_scale=scale,
                causal=True,
                window_size=(-1, -1),
                query_start_loc_device=attn_metadata.query_start_loc,
            )
            ext.k6v4_gate_only(output, qkv, output)
            return output

        # Route B2: Warm / chunked / mixed prefill+decode
        #   - Decode seqs (1 <= q_len <= 8): grouped by q_len -> direct attn_k6v4_mq (zero gather_dequant!)
        #   - Prefill seqs (q_len > 8): rotated-space gather_dequant(rotated=True) + rot_q + FA2-d256 + unrot_gate
        ext.k6v4_prep_write(
            qkv, positions,
            owner_mod._k6v4_q_norm_w1p, owner_mod._k6v4_k_norm_w1p,
            cos_sin_cache, slot_mapping, k_cache, v_cache, q_full,
            None, None,
            em, eo, es, ev, ec, tok_seq_lens,
            sinks, recent, n_sink, n_rec,
            eps, k_scale, v_scale, seed_k, seed_v,
        )

        qsl_list = qsl.tolist()
        dec_groups: dict[int, list[tuple[int, int, int]]] = {}
        pf_seqs: list[tuple[int, int, int]] = []
        for b_i in range(num_seqs):
            qs = int(qsl_list[b_i])
            qe = int(qsl_list[b_i + 1])
            q_len = qe - qs
            if q_len <= 0:
                continue
            if q_len <= 8:
                dec_groups.setdefault(q_len, []).append((b_i, qs, qe))
            else:
                pf_seqs.append((b_i, qs, qe))

        if ("route_b2", tag) not in _SEEN and dev.index == 0:
            _SEEN.add(("route_b2", tag))
            log.warning(
                "q27fuse.k6v4: Route B2 split decode/prefill active (%s, dec_seqs=%d, pf_seqs=%d, S=%d, W=%d)",
                tag, sum(len(v) for v in dec_groups.values()), len(pf_seqs), sinks, recent,
            )

        # B2.1: Decode / verify groups (1 <= q_len <= 8) via direct split-KV HMMA.884 attn_k6v4_mq (+ fused gate)
        if dec_groups:
            po, pml, _ = _ensure_workspace(dev, 1)
            use_ex = (em is not None) and (es is not None) and (ev is not None)
            for Q_g, items in dec_groups.items():
                B_g = len(items)
                b0 = items[0][0]
                seqs_contig = (items[-1][0] - b0 == B_g - 1)
                tok0 = items[0][1]
                tok1 = items[-1][2]
                toks_contig = (tok1 - tok0 == B_g * Q_g)

                if seqs_contig:
                    bt_g = attn_metadata.block_table[b0 : b0 + B_g]
                    sl_g = seq_lens_gpu[b0 : b0 + B_g]
                else:
                    b_idx = torch.tensor([it[0] for it in items], dtype=torch.int64, device=dev)
                    bt_g = attn_metadata.block_table.index_select(0, b_idx).contiguous()
                    sl_g = seq_lens_gpu.index_select(0, b_idx).contiguous()

                if toks_contig:
                    q_g = q_full[tok0:tok1]
                    if not q_g.is_contiguous():
                        q_g = q_g.contiguous()
                    qkv_g = qkv[tok0:tok1]
                    if qkv_g.stride(1) != 1:
                        qkv_g = qkv_g.contiguous()
                    out_slice = output[tok0:tok1]
                    out_direct = out_slice.is_contiguous()
                    out_g = out_slice if out_direct else torch.empty_like(q_g)
                    tok_idx = None
                else:
                    if Q_g == 1:
                        tok_idx = torch.tensor([it[1] for it in items], dtype=torch.int64, device=dev)
                    else:
                        tok_idx = torch.tensor(
                            [t for _, qs, qe in items for t in range(qs, qe)],
                            dtype=torch.int64,
                            device=dev,
                        )
                    q_g = q_full.index_select(0, tok_idx).contiguous()
                    qkv_g = qkv.index_select(0, tok_idx).contiguous()
                    out_g = torch.empty_like(q_g)
                    out_direct = False

                if Q_g == 1:
                    per_row_lens = sl_g.contiguous()
                else:
                    offs = _get_offsets(dev, Q_g)
                    per_row_lens = (sl_g[:, None] + offs[None, :]).clamp_(min=0).reshape(-1).contiguous()

                S_req = _pick_splits(B_g, Q_g)
                n_po, n_pml = ext.k6v4_workspace(B_g, S_req, Q_g, use_ex)
                po_g = po if n_po <= po.numel() else torch.empty((n_po,), dtype=torch.float32, device=dev)
                pml_g = pml if n_pml <= pml.numel() else torch.empty((n_pml,), dtype=torch.float32, device=dev)

                ext.attn_k6v4_mq(
                    q_g, k_cache, v_cache, bt_g,
                    per_row_lens, out_g, po_g, pml_g,
                    scale, k_scale, v_scale, Q_g, S_req, 1, seed_k, seed_v,
                    qkv_g, None, em, es, ev,
                )
                if not out_direct:
                    if tok_idx is None:
                        output[tok0:tok1].copy_(out_g)
                    else:
                        output.index_copy_(0, tok_idx, out_g)

        # B2.2: Prefill sequences (q_len > 8) via rotated-space gather_dequant + FA2-d256 + unrot_gate
        if pf_seqs:
            # Always read authoritative device seq_lens (under async spec decode, attn_metadata.seq_lens_cpu
            # is an upper bound; slicing k_all/v_all with an upper bound exposes uninitialized NaNs!)
            seq_lens_cpu = seq_lens_auth if seq_lens_auth is not None else seq_lens_gpu.cpu()
            P = len(pf_seqs)
            pb0 = pf_seqs[0][0]
            if pf_seqs[-1][0] - pb0 == P - 1:
                pf_bt = attn_metadata.block_table[pb0 : pb0 + P]
                pf_sl_gpu = seq_lens_gpu[pb0 : pb0 + P].contiguous()
                pf_sl_cpu = seq_lens_cpu[pb0 : pb0 + P]
            else:
                pf_b_cpu = torch.tensor([it[0] for it in pf_seqs], dtype=torch.int64)
                pf_b_gpu = pf_b_cpu.to(dev, non_blocking=True)
                pf_bt = attn_metadata.block_table.index_select(0, pf_b_gpu).contiguous()
                pf_sl_gpu = seq_lens_gpu.index_select(0, pf_b_gpu).contiguous()
                pf_sl_cpu = seq_lens_cpu.index_select(0, pf_b_cpu)

            pf_cu_kv_cpu = torch.zeros((P + 1,), dtype=torch.int32)
            torch.cumsum(pf_sl_cpu, dim=0, out=pf_cu_kv_cpu[1:])
            total_pf_kv = int(pf_cu_kv_cpu[-1].item())

            if total_pf_kv > 0:
                pf_cu_kv_gpu = pf_cu_kv_cpu.to(dev, non_blocking=True)
                k_all = torch.empty((total_pf_kv, 1, 256), dtype=dtype, device=dev)
                v_all = torch.empty((total_pf_kv, 1, 256), dtype=dtype, device=dev)
                ext.k6v4_gather_dequant(
                    k_cache, v_cache, pf_bt,
                    pf_sl_gpu, pf_cu_kv_gpu, k_all, v_all,
                    k_scale, v_scale, seed_k, seed_v, em, es, ev,
                    True,
                )

                try_fa2 = getattr(_dense_prefill, "try_sm70_fa2_d256_prefill", None)
                uni_cu = getattr(_dense_prefill, "uniform_cu_seqlens", None)
                flash_attn_func = None

                for p_i, (_, qs, qe) in enumerate(pf_seqs):
                    q_len = qe - qs
                    ks = int(pf_cu_kv_cpu[p_i].item())
                    ke = int(pf_cu_kv_cpu[p_i + 1].item())
                    kv_len = ke - ks
                    if q_len <= 0:
                        continue
                    if kv_len <= 0:
                        output[qs:qe].zero_()
                        continue

                    q_pf = q_full[qs:qe]
                    if not q_pf.is_contiguous():
                        q_pf = q_pf.contiguous()
                    ext.k6v4_rot_q(q_pf, q_pf, seed_k)

                    out_pf = output[qs:qe]
                    out_pf_direct = out_pf.is_contiguous()
                    out_pf_buf = out_pf if out_pf_direct else torch.empty_like(q_pf)

                    fa_out = None
                    if try_fa2 is not None and uni_cu is not None and q_len >= 64:
                        cu_q_1, cu_k_1 = uni_cu(
                            q_pf, batch_size=1, query_len=q_len, kv_len=kv_len
                        )
                        fa_out = try_fa2(
                            q_pf.unsqueeze(0),
                            k_all[ks:ke].unsqueeze(0),
                            v_all[ks:ke].unsqueeze(0),
                            cu_seqlens_q=cu_q_1,
                            cu_seqlens_k=cu_k_1,
                            max_seqlen_q=q_len,
                            max_seqlen_k=kv_len,
                            softmax_scale=scale,
                            causal=True,
                            window_size=(-1, -1),
                            out=out_pf_buf.unsqueeze(0),
                        )
                    if fa_out is None:
                        if flash_attn_func is None:
                            flash_attn_func = _ops.get_flash_ops()[0]
                        flash_attn_func(
                            q_pf.unsqueeze(0),
                            k_all[ks:ke].unsqueeze(0),
                            v_all[ks:ke].unsqueeze(0),
                            softmax_scale=scale,
                            causal=True,
                            out=out_pf_buf.unsqueeze(0),
                        )
                    else:
                        fa_t = fa_out[0] if isinstance(fa_out, tuple) else fa_out
                        if isinstance(fa_t, torch.Tensor) and fa_t.data_ptr() != out_pf_buf.data_ptr():
                            out_pf_buf.copy_(fa_t.view_as(out_pf_buf))

                    qkv_pf = qkv[qs:qe]
                    if qkv_pf.stride(1) != 1 or (qkv_pf.data_ptr() & 15) != 0:
                        qkv_pf = qkv_pf.contiguous()
                    ext.k6v4_unrot_gate(out_pf_buf, qkv_pf, out_pf_buf, seed_v)
                    if not out_pf_direct:
                        out_pf.copy_(out_pf_buf)
            else:
                for _, qs, qe in pf_seqs:
                    if qe > qs:
                        output[qs:qe].zero_()

        if num_actual < N:
            output[num_actual:].zero_()
        return output

    return k6v4_impl_forward


def apply() -> None:
    if not enabled():
        return
    assert (os.environ.get("Q27_K8V4", "0") or "0").strip() in ("", "0", "false", "False"), (
        "q27fuse: Q27_K6V4=1 and Q27_K8V4=1 are mutually exclusive!"
    )
    assert (os.environ.get("Q27_TS_QJL2", "0") or "0").strip() in ("", "0", "false", "False"), (
        "q27fuse: Q27_K6V4=1 and Q27_TS_QJL2=1 are mutually exclusive!"
    )

    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    from vllm.utils.torch_utils import _encode_layer_name

    if getattr(Qwen3NextAttention, "_q27_k6v4_patched", False):
        return

    sinks = sinks_cfg()
    recent = recent_cfg()
    mtp_on = mtp_enabled()
    _tag_aot_cache(f"q27fuse.k6v4/s{sinks}/r{recent}/m{int(mtp_on)}/v1")
    _install_hybrid_block_sizing(mtp_on)

    orig_init = Qwen3NextAttention.__init__
    orig_fwd = Qwen3NextAttention.forward

    def __init__(self, config, model_config=None, cache_config=None, quant_config=None, prefix=""):
        orig_init(self, config, model_config, cache_config, quant_config, prefix)
        self._k6v4_active = False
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
        seed_k, seed_v = layer_seeds(tag, tp_rank)
        self.sm70_qk_rope_prep = False
        self._k6v4_active = True
        self._k6v4_tag = tag
        self._k6v4_sinks = sinks
        self._k6v4_recent = recent
        self._k6v4_seed_k = seed_k
        self._k6v4_seed_v = seed_v
        self._k6v4_rt_ready = False
        self._k6v4_encoded_name = _encode_layer_name(self.attn.layer_name)
        self._k6v4_exact_map = None
        self._k6v4_exact_owner = None
        self._k6v4_exact_sig = None
        self._k6v4_exact_v = None
        self._k6v4_exact_cursors = None
        self._k6v4_n_sink_slots = 0
        self._k6v4_n_rec_slots = 0

        _ACTIVE_OWNERS.append(self)

        attn_mod = self.attn
        orig_get_spec = attn_mod.get_kv_cache_spec

        def _k6v4_get_kv_cache_spec(vllm_config):
            spec = orig_get_spec(vllm_config)
            if spec is None:
                return None
            assert spec.dtype in (torch.uint8, torch.float8_e4m3fn), (
                f"q27fuse.k6v4 requires --kv-cache-dtype fp8 (1B uint8/fp8 KV), got spec.dtype={spec.dtype}"
            )
            return dataclasses.replace(spec, head_size=HALF_B, head_size_v=HALF_B)

        attn_mod.get_kv_cache_spec = _k6v4_get_kv_cache_spec
        attn_mod.impl.forward = _make_k6v4_impl_forward(self)

        if tp_rank == 0 and tag in ("L3", "mtp0"):
            log.warning(
                "q27fuse.k6v4: active on %s (336 B/tok, 1.524x vs FP8, sinks=%d, recent=%d, mtp=%s)",
                tag, sinks, recent, mtp_on,
            )

    def forward(self, positions: torch.Tensor, output: torch.Tensor | None, hidden_states: torch.Tensor):
        if not getattr(self, "_k6v4_active", False):
            return orig_fwd(self, positions, output, hidden_states)

        n = hidden_states.shape[0]
        qkv, _ = self.qkv_proj(hidden_states)
        attn_out = torch.empty((n, self.q_size), dtype=hidden_states.dtype, device=hidden_states.device)
        torch.ops.vllm.unified_attention_with_output(
            qkv,
            positions,
            positions,
            attn_out.view(n, self.num_heads, self.head_dim),
            self._k6v4_encoded_name,
        )
        projected_output, _ = self.o_proj(attn_out)
        if output is not None:
            output[:] = projected_output
        return projected_output

    Qwen3NextAttention.__init__ = __init__
    Qwen3NextAttention.forward = forward
    Qwen3NextAttention._q27_k6v4_patched = True
    _install_prealloc()
    log.warning(
        "q27fuse.k6v4: patched Qwen3NextAttention (336 B/tok, sinks=%d, recent=%d, mtp=%s)",
        sinks, recent, mtp_on,
    )
