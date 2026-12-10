"""Native GPU-resident NVFP4 QSA KV cache & Volta (sm_70) sparse/dense attention for Qwen4-35B-A3B.

Replaces 1Cat-vLLM's HostQSAKV (`int8_per_token_head` + 1,040 MiB/GPU hot cache + PCIe miss
staging + `H4->H6` padding) on Q4S target QSA layers (`{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`)
with Qwen4-35B-A3B's native OCP NVFP4 (FP4 E2M1 + group-16 FP8 E4M3FN scales + FP32 token gscale)
GPU-resident paged KV cache and zero-spill native `H=4` (DCP=1) / `H=8` (DCP=2) CUDA kernels:

  - Exact NVFP4 layout per layer:
      * `kv_nvfp4`:  `[gpu_blocks, 2, block_size, 144]` uint8 (128B E2M1 codes + 16B E4M3FN scales,
                     16-byte aligned per token for coalesced 128B warp loads).
      * `kv_gscale`: `[gpu_blocks, block_size, 2]` float32 (`[0]=K, [1]=V` global token scale).
      * Total: `296 B/tok/layer` -> **`740.0 MiB/GPU`** for `256K` tokens across all 10 QSA layers
        (`~742 MiB` incl. 1.5 MiB shared split-KV scratch vs `>1,150 MiB` in HostQSAKV for 192K).
  - Dual residency mode (automatic, 100% CUDA-graph safe, zero host sync):
      * **Direct Mode** (`num_blocks * block_size <= Q4S_NVFP4_KV_MAX_TOKENS`): 1-to-1 physical
        block mapping with zero indirection and zero host-RAM traffic.
      * **Block-Resident Pool Mode** (`num_blocks * block_size > Q4S_NVFP4_KV_MAX_TOKENS`, e.g.
        Q4S's 832 x 2048 = 1.7M host block pool): keeps `gpu_blocks = max_tokens // block_size`
        blocks (`256K` tokens default) hot in GPU HBM with an O(1) GPU `phys_to_gpu` CLOCK map,
        reusing vLLM's already-pinned `host_kv.history` / `scales` (0 extra host RAM) as a
        transparent zero-copy NVFP4 eviction mirror (no `M > 20` FP16 miss-staging cliff!).
  - Zero-copy `Q4S_NVFP4_REGISTRY` tap for `Q4S DFly2-KV` (`dfly2.py`):
      * Exposes every QSA layer's `Q4SNvFp4LayerState` (`kv_nvfp4`, `kv_gscale`, `block_size`,
        `direct_mode`, `phys_to_gpu`, `host_nvfp4`, `host_gscale`, `last_dense_flag`,
        `last_block_table`, `last_seq_lens`, `last_token_to_req`, `last_positions`, and per-layer
        captured `last_topk_indices` / `last_topk_active` for tapped layers `[27, 31, 35, 39]`).
  - QSA indexer `M = 65..511` medium-batch fix (opt-out `Q4S_QSA_INDEXER_CHUNK64=0`):
      * Chunks `maybe_shared_key_topk` into `<= 64`-row slices when `contiguous_keys is None`,
        eliminating the `SM70 QSA shared-key scorer fallback: requires_M2_64_H4_D128` Triton
        fallback on `M = 65..511` prefill / mixed batches.

Opt out with `Q4S_NVFP4_KV=0`.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import logging
import math
import os
from dataclasses import dataclass
from typing import Any

import torch

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.qsa_nvfp4")
except Exception:
    log = logging.getLogger("q4sfuse.qsa_nvfp4")


def _is_q4s_config(hf_cfg: Any) -> bool:
    if hf_cfg is None:
        return False
    archs = set(getattr(hf_cfg, "architectures", None) or ())
    if archs & {
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
    }:
        return True
    tc = getattr(hf_cfg, "text_config", hf_cfg)
    mt = str(getattr(tc, "model_type", "") or "").lower()
    hs = int(getattr(tc, "hidden_size", 0) or 0)
    return ("qwen4_moe" in mt or "qwen4_exp" in mt) and hs == 2048

_INSTALLED = False
_EXT: Any = None
_LOGGED_SUMMARY = False

# Default target layers whose selected top-k indices are copied into persistent per-layer GPU
# tap buffers for Q4S DFly2-KV (`dfly2.py`). Overridable via `Q4S_NVFP4_TAP_LAYERS`.
Q4S_DEFAULT_TAP_LAYERS: tuple[int, ...] = (27, 31, 35, 39)
Q4S_ALL_QSA_LAYERS: tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)

# Shared split-KV scratch per device: (part_o [128*12*256] fp32, part_ml [128*12*2] fp32) = 1.51 MiB.
_SPLIT_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
# Shared selective Host-UVA FP16 V/KV refinement workspace per (device, num_heads, max_k):
# (lse_buf [cap, H], ref_meta [cap, max_k, 4], ref_p [cap, max_k, H], ref_cnt [2*cap]) (~0.5 MiB/GPU).
_REFINE_WS: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_REFINE_DEDUP_WS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_REFINE_SCORES_WS: dict[tuple[int, int], torch.Tensor] = {}
# Per-device persistent async Host-UVA stream + fork/join events (CUDA-graph safe, 0 runtime allocs).
_UVA_ASYNC_STATE: dict[int, dict[str, Any]] = {}
_REFINE_DEDUP_HT_SIZE = 32768
_REFINE_DEDUP_MAX_UNIQUE = 6144
_REFINE_SCORES_MAX_M = 128
_REFINE_SCORES_MAX_W = 2051
# Per-device static DCP=2 FP32 partial buffers (H_q=8) when vLLM's shared buffer is FP16 or H=12.
_DCP_H8_BUFS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

# Module-level registry: layer_id -> Q4SNvFp4LayerState (read by dfly2.py via get_q4s_qsa_nvfp4_state).
Q4S_NVFP4_REGISTRY: dict[int, "Q4SNvFp4LayerState"] = {}


HOST_PREC_NONE = 0
HOST_PREC_INT8 = 1  # 288 B/tok (256B sym int8 + 32B 8xFP32 group-32 scales)
HOST_PREC_FP16 = 2  # 512 B/tok (256 x FP16)

_HOST_PREC_NAMES = {
    HOST_PREC_NONE: "none",
    HOST_PREC_INT8: "int8",
    HOST_PREC_FP16: "fp16",
}


def host_plane_bytes(prec: int) -> int:
    return 512 if prec == HOST_PREC_FP16 else (288 if prec == HOST_PREC_INT8 else 0)


def enabled() -> bool:
    return (os.environ.get("Q4S_NVFP4_KV", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def host_refine_mode() -> str:
    """Return Host-UVA precision-recovery mode: 'off', 'v', or 'kv'."""
    raw = (
        os.environ.get("Q4S_NVFP4_HOST_REFINE", "")
        or os.environ.get("Q4S_REFINE", "")
        or ""
    ).strip().lower()
    if not raw:
        v_alias = (os.environ.get("Q4S_NVFP4_HOST_FP16V", "") or "").strip().lower()
        if v_alias in ("1", "true", "yes", "on", "v", "fp16v"):
            return "v"
        if v_alias in ("kv", "fp16kv", "both"):
            return "kv"
        return "off"
    if raw in ("0", "false", "no", "off", "none"):
        return "off"
    if raw in ("v", "fp16v", "v_only"):
        return "v"
    if raw in ("1", "true", "yes", "on", "kv", "fp16kv", "both"):
        return "kv"
    raise ValueError(f"q4sfuse.qsa_nvfp4: unsupported Q4S_NVFP4_HOST_REFINE={raw!r} (expected off|v|kv)")


def _parse_q4s_single_prec(raw: str, is_k: bool) -> int:
    s = raw.strip().lower()
    if s in ("", "0", "none", "off", "false"):
        return HOST_PREC_NONE
    if s in ("int8", "i8", "q8", "8"):
        return HOST_PREC_INT8
    if s in ("fp16", "f16", "half", "16"):
        return HOST_PREC_FP16
    raise ValueError(
        f"q4sfuse.qsa_nvfp4: unsupported host {'K' if is_k else 'V'} precision {raw!r} (expected none|int8|fp16)"
    )


def host_prec_cfg() -> tuple[int, int]:
    """Return (host_k_prec, host_v_prec) for Q4S's single non-duplicated Host-UVA slab."""
    rmode = host_refine_mode()
    kv_raw = (os.environ.get("Q4S_HOST_KV", "") or "").strip().lower()
    k_raw = (os.environ.get("Q4S_HOST_K", "") or "").strip().lower()
    v_raw = (os.environ.get("Q4S_HOST_V", "") or "").strip().lower()

    if kv_raw:
        if kv_raw in ("0", "none", "off"):
            kp, vp = HOST_PREC_NONE, HOST_PREC_NONE
        elif kv_raw in ("v8", "v_int8", "none_int8"):
            kp, vp = HOST_PREC_NONE, HOST_PREC_INT8
        elif kv_raw in ("v16", "v_fp16", "none_fp16"):
            kp, vp = HOST_PREC_NONE, HOST_PREC_FP16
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
                f"q4sfuse.qsa_nvfp4: unsupported Q4S_HOST_KV={kv_raw!r} "
                "(expected none|v8|v16|int8|i8f16|f16i8|fp16)"
            )
    elif k_raw or v_raw:
        kp = _parse_q4s_single_prec(k_raw, True) if k_raw else (HOST_PREC_FP16 if rmode == "kv" else HOST_PREC_NONE)
        vp = _parse_q4s_single_prec(v_raw, False) if v_raw else (HOST_PREC_FP16 if rmode != "off" else HOST_PREC_NONE)
    else:
        if rmode == "kv":
            kp, vp = HOST_PREC_FP16, HOST_PREC_FP16
        elif rmode == "v":
            kp, vp = HOST_PREC_NONE, HOST_PREC_FP16
        else:
            kp, vp = HOST_PREC_NONE, HOST_PREC_NONE

    if rmode == "v" and vp == HOST_PREC_NONE:
        raise ValueError("q4sfuse.qsa_nvfp4: refine='v' requires host_v_prec in {int8, fp16}")
    if rmode == "kv" and (kp == HOST_PREC_NONE or vp == HOST_PREC_NONE):
        raise ValueError("q4sfuse.qsa_nvfp4: refine='kv' requires both host_k_prec and host_v_prec in {int8, fp16}")
    return kp, vp


def host_refine_planes() -> int:
    kp, vp = host_prec_cfg()
    return (1 if kp > 0 else 0) + (1 if vp > 0 else 0)


def host_refine_eps() -> float:
    raw = (
        os.environ.get("Q4S_NVFP4_REFINE_EPS", "")
        or os.environ.get("Q4S_REFINE_EPS", "")
        or "0.001"
    ).strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.001


def host_refine_max_k() -> int:
    raw = (
        os.environ.get("Q4S_NVFP4_REFINE_MAX_K", "")
        or os.environ.get("Q4S_REFINE_MAX_K", "")
        or "256"
    ).strip()
    try:
        return max(16, int(raw))
    except ValueError:
        return 256


def _tap_layers_set() -> frozenset[int]:
    raw = (os.environ.get("Q4S_NVFP4_TAP_LAYERS", "") or "").strip().lower()
    if not raw:
        # Only allocate per-layer topk tap buffers when DFly2-KV is active (0 extra VRAM in No-Spec).
        dfly2_on = bool((os.environ.get("Q4S_DFLY2_CKPT", "") or "").strip()) or (
            (os.environ.get("Q4S_DFLY2_SYNTHETIC_TEST", "0") or "0").strip().lower()
            in ("1", "true", "yes", "on")
        )
        return frozenset(Q4S_DEFAULT_TAP_LAYERS) if dfly2_on else frozenset()
    if raw == "all":
        return frozenset(Q4S_ALL_QSA_LAYERS)
    if raw in ("none", "0", "off"):
        return frozenset()
    out: set[int] = set()
    for part in raw.split(","):
        p = part.strip()
        if p:
            out.add(int(p))
    return frozenset(out)


def _prefill_dequant_max_tokens() -> int:
    raw = (os.environ.get("Q4S_NVFP4_PREFILL_DEQUANT_MAX_TOKENS", "98304") or "98304").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 98304


_ARANGE_I32: dict[int, torch.Tensor] = {}


def _get_arange_i32(device: torch.device, n: int) -> torch.Tensor:
    idx = device.index if device.index is not None else 0
    buf = _ARANGE_I32.get(idx)
    if buf is None or int(buf.numel()) < n:
        cap = max(2048, n)
        buf = torch.arange(cap, dtype=torch.int32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _ARANGE_I32[idx] = buf
    return buf[:n]


def _max_gpu_tokens_budget() -> int:
    # Default 262,144 tokens -> 740.0 MiB/GPU across all 10 QSA layers (saving ~400 MiB vs HostQSAKV).
    raw = os.environ.get("Q4S_NVFP4_KV_MAX_TOKENS", "262144").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 262144
    return max(16384, val)


def _default_build_dir(tag: str) -> str:
    base = os.environ.get("Q4S_FUSE_BUILD", "").strip()
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".cache", "q4sfuse", "build")
    return f"{base}_{tag}"


def nvfp4_ext() -> Any:
    """JIT-compile (once, process-safe across TP4 workers) and load `csrc/q4s_qsa_nvfp4.cu`."""
    global _EXT
    if _EXT is not None:
        return _EXT

    from torch.utils.cpp_extension import load

    here = os.path.dirname(os.path.abspath(__file__))
    csrc_dir = os.environ.get("Q4S_CSRC_DIR", os.path.join(here, "csrc"))
    src_path = os.path.join(csrc_dir, "q4s_qsa_nvfp4.cu")
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"q4sfuse.qsa_nvfp4: CUDA source not found at {src_path}")

    with open(src_path, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:8]

    arch = (os.environ.get("Q4S_CUDA_ARCH", "70") or "70").strip()
    tag = f"qsa_nvfp4_sm{arch}_{src_hash}"
    build_dir = _default_build_dir(tag)
    os.makedirs(build_dir, exist_ok=True)
    mod_name = f"q4sfuse_{tag}"

    flags = [
        "-O3",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        "-std=c++17",
        "--use_fast_math",
    ]

    # Guard concurrent TP4 worker builds with an exclusive file lock.
    lock_path = os.path.join(build_dir, ".build.lock")
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            _EXT = load(
                name=mod_name,
                sources=[src_path],
                build_directory=build_dir,
                extra_cuda_cflags=flags,
                verbose=False,
            )
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    return _EXT


def _get_split_workspace(
    device: torch.device, num_heads: int = 4
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return shared `(part_o, part_ml)` split-KV scratch (`4.0 MiB` for H=4, `8.0 MiB` for H=8)."""
    idx = device.index if device.index is not None else 0
    need_h = max(4, int(num_heads))
    need_o = 1024 * need_h * 256
    need_ml = 1024 * need_h * 2
    ws = _SPLIT_WS.get(idx)
    if ws is not None and ws[0].numel() >= need_o and ws[1].numel() >= need_ml:
        return ws
    # Across all M = 1..64, max(M * num_splits) == 1024 (M=64 x S=16); D == 256.
    part_o = torch.empty((need_o,), dtype=torch.float32, device=device)
    part_ml = torch.empty((need_ml,), dtype=torch.float32, device=device)
    new_ws = (part_o, part_ml)
    if ws is None and not torch.cuda.is_current_stream_capturing():
        _SPLIT_WS[idx] = new_ws
    return new_ws


def _get_refine_workspace(
    device: torch.device,
    rows: int,
    num_heads: int,
    max_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return shared `(lse_buf, ref_meta, ref_p, ref_cnt)` buffers for Host-UVA FP16 V/KV refine."""
    idx = device.index if device.index is not None else 0
    key = (idx, int(num_heads), int(max_k))
    ws = _REFINE_WS.get(key)
    if ws is not None and int(ws[0].shape[0]) >= rows:
        return ws
    cap = max(64, int(rows))
    with torch.cuda.device(device):
        lse_buf = torch.empty((cap, int(num_heads)), dtype=torch.float32, device=device)
        ref_meta = torch.empty((cap, int(max_k), 4), dtype=torch.int32, device=device)
        ref_p = torch.empty((cap, int(max_k), int(num_heads)), dtype=torch.float32, device=device)
        ref_cnt = torch.zeros((2 * cap,), dtype=torch.int32, device=device)
    new_ws = (lse_buf, ref_meta, ref_p, ref_cnt)
    if ws is None and not torch.cuda.is_current_stream_capturing():
        _REFINE_WS[key] = new_ws
    return new_ws


def _refine_dedup_enabled() -> bool:
    return (os.environ.get("Q4S_REFINE_DEDUP", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _refine_score_sieve_enabled() -> bool:
    return (os.environ.get("Q4S_QSA_SCORE_SIEVE", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def uva_sm_split_enabled() -> bool:
    """Master toggle for Volta SM-split async Host-UVA prefetch/writeback (default ON)."""
    return (os.environ.get("Q4S_UVA_SM_SPLIT", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def async_host_write_enabled() -> bool:
    """Overlap Host-UVA INT8/FP16 KV slab writes on a 4-8 SM aux stream with QSA indexer + attn."""
    raw = (os.environ.get("Q4S_QSA_ASYNC_HOST_WRITE", "") or "").strip().lower()
    if raw:
        return raw not in ("0", "false", "no", "off")
    return uva_sm_split_enabled()


def pipe_refine_enabled() -> bool:
    """Half-batch pipeline Stage-B Host-UVA prefetch on aux stream behind Stage-A NVFP4 attn."""
    raw = (os.environ.get("Q4S_QSA_PIPE_REFINE", "0") or "0").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def qsa_aux_sms() -> int:
    """Persistent CTA cap for async QSA Host-UVA write/prefetch stream (default 8 SMs)."""
    raw = (os.environ.get("Q4S_QSA_AUX_SMS", "8") or "8").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 8


def async_host_write_min_tokens() -> int:
    """Min token count to split Host-UVA KV slab write onto aux SM-split stream (default 256: prefill)."""
    raw = (os.environ.get("Q4S_QSA_ASYNC_WRITE_MIN_TOKENS", "256") or "256").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 256


def uva_aux_smem_bytes() -> int:
    """Dynamic SMEM per aux UVA CTA (default 53248 B = 52 KiB -> 1 CTA/SM Volta SM-splitting)."""
    raw = (os.environ.get("Q4S_UVA_AUX_SMEM", "53248") or "53248").strip()
    try:
        return max(0, min(53248, int(raw)))
    except ValueError:
        return 53248


def refine_prefetch_ctas() -> int:
    """Grid CTA count for synchronous k_q4s_refine_prefetch_host (default 256)."""
    raw = (os.environ.get("Q4S_REFINE_PREFETCH_CTAS", "256") or "256").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 256


def _get_uva_async_state(device: torch.device) -> dict[str, Any] | None:
    """Return persistent per-device aux UVA stream & events (None if uninitialized during capture)."""
    idx = device.index if device.index is not None else 0
    st = _UVA_ASYNC_STATE.get(idx)
    if st is not None:
        return st
    if torch.cuda.is_current_stream_capturing():
        return None
    with torch.cuda.device(device):
        st = {
            "stream": torch.cuda.Stream(device=device),
            "ev_wr_start": torch.cuda.Event(),
            "ev_wr_done": torch.cuda.Event(),
            "ev_pf0_start": torch.cuda.Event(),
            "ev_pf0_done": torch.cuda.Event(),
            "ev_pf1_start": torch.cuda.Event(),
            "ev_pf1_done": torch.cuda.Event(),
        }
    _UVA_ASYNC_STATE[idx] = st
    return st


def _get_refine_scores_workspace(
    device: torch.device,
    rows: int,
    width: int,
    num_heads: int,
) -> torch.Tensor | None:
    """Return compact contiguous L2-resident Stage-A score view `[rows, width, H_q]` (~0.5 MiB at M=64 W=512)."""
    if not _refine_score_sieve_enabled():
        return None
    if rows <= 0 or rows > _REFINE_SCORES_MAX_M or width <= 0 or width > _REFINE_SCORES_MAX_W:
        return None
    # At tiny M<=8 & narrow W<=512, Stage-A score-write overhead (+0.7us) exceeds narrow sieve savings.
    if rows <= 8 and width <= 512:
        return None
    h = int(num_heads)
    need = int(rows) * int(width) * h
    idx = device.index if device.index is not None else 0
    key = (idx, h)
    ws = _REFINE_SCORES_WS.get(key)
    if ws is not None:
        return ws[:need].view(int(rows), int(width), h) if int(ws.numel()) >= need else None
    if torch.cuda.is_current_stream_capturing():
        return None
    cap_elems = _REFINE_SCORES_MAX_M * _REFINE_SCORES_MAX_W * h
    with torch.cuda.device(device):
        ws = torch.empty((cap_elems,), dtype=torch.float32, device=device)
    _REFINE_SCORES_WS[key] = ws
    return ws[:need].view(int(rows), int(width), h)


def _get_refine_dedup_workspace(
    device: torch.device,
    slot_bytes: int,
    slot_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return shared per-device GPU-HBM deduplication scratch (~3.6 MiB for INT8/INT8, 0 per-layer VRAM)."""
    idx = device.index if device.index is not None else 0
    key = (idx, int(slot_id))
    need_bytes = _REFINE_DEDUP_MAX_UNIQUE * max(16, int(slot_bytes))
    ws = _REFINE_DEDUP_WS.get(key)
    if ws is not None and int(ws[4].numel()) >= need_bytes:
        return ws
    with torch.cuda.device(device):
        ht_keys = torch.full((_REFINE_DEDUP_HT_SIZE,), -1, dtype=torch.int32, device=device)
        ht_vals = torch.empty((_REFINE_DEDUP_HT_SIZE,), dtype=torch.int32, device=device)
        uniq_idx = torch.empty((_REFINE_DEDUP_MAX_UNIQUE,), dtype=torch.int32, device=device)
        uniq_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
        gpu_cache = torch.empty((need_bytes,), dtype=torch.uint8, device=device)
    new_ws = (ht_keys, ht_vals, uniq_idx, uniq_cnt, gpu_cache)
    if ws is None and not torch.cuda.is_current_stream_capturing():
        _REFINE_DEDUP_WS[key] = new_ws
    return new_ws


def _get_dcp_h8_buffers(
    device: torch.device, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return persistent FP32 `(partial_output [rows, 8, 256], partial_lse [rows, 8])` for DCP=2."""
    if torch.cuda.is_current_stream_capturing():
        # Reuse the pre-allocated decode buffer whenever possible.
        idx = device.index if device.index is not None else 0
        for (d_idx, cap), pair in _DCP_H8_BUFS.items():
            if d_idx == idx and cap >= rows:
                return pair[0][:rows], pair[1][:rows]
        return (
            torch.empty((rows, 8, 256), dtype=torch.float32, device=device),
            torch.empty((rows, 8), dtype=torch.float32, device=device),
        )
    idx = device.index if device.index is not None else 0
    cap = max(rows, 64)
    key = (idx, cap)
    # Reuse any existing buffer with >= rows on this device.
    for (d_idx, existing_cap), pair in _DCP_H8_BUFS.items():
        if d_idx == idx and existing_cap >= rows:
            return pair[0][:rows], pair[1][:rows]
    pair = (
        torch.empty((cap, 8, 256), dtype=torch.float32, device=device),
        torch.empty((cap, 8), dtype=torch.float32, device=device),
    )
    _DCP_H8_BUFS[key] = pair
    return pair[0][:rows], pair[1][:rows]


@dataclass
class Q4SNvFp4LayerState:
    """Per-layer GPU-resident NVFP4 QSA KV cache + DFly2-KV zero-copy tap state.

    Public fields consumed by `dfly2.py` (Workstream 4):
      - `layer_id`: target model layer index (`{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`).
      - `kv_nvfp4`: `[gpu_blocks, 2, block_size, 144]` uint8 on GPU (`0=K, 1=V`, 128B E2M1 + 16B E4M3FN).
      - `kv_gscale`: `[gpu_blocks, block_size, 2]` float32 on GPU (`0=K, 1=V` token global scale).
      - `block_size`: local tokens per physical block (`2048` for DCP=1, `1024` for DCP=2).
      - `direct_mode`: True iff `gpu_blocks == num_phys_blocks` (1-to-1 physical block mapping).
      - `phys_to_gpu`, `host_nvfp4`, `host_gscale`: non-None only in Pool Mode (`not direct_mode`).
      - `last_topk_indices`: `[tap_cap, topk_width]` int32 GPU buffer (for tapped layers `[27, 31, 35, 39]`).
      - `last_topk_active`: active `[last_num_tokens, topk_width]` int32 GPU view from the most recent step.
      - `last_num_tokens`: active token count of the most recent step.
      - `last_dense_flag`: True if the most recent step ran in dense short-context mode.
      - `last_block_table`: `[num_reqs, max_blocks]` int32 GPU block table from the most recent step.
      - `last_seq_lens`: `[num_reqs]` int32 GPU sequence lengths from the most recent step.
      - `last_token_to_req`: `[last_num_tokens]` int32 GPU request IDs from the most recent step.
      - `last_positions`: `[last_num_tokens]` int64 GPU logical positions from the most recent step.
    """

    layer_id: int
    layer_name: str
    num_heads: int
    head_dim: int
    block_size: int
    num_phys_blocks: int
    gpu_blocks: int
    direct_mode: bool
    topk_width: int
    kv_nvfp4: torch.Tensor
    kv_gscale: torch.Tensor
    # Format & indexing contract metadata (consumed by dfly2.py)
    gscale_is_inv: bool = False
    topk_indexed_by: str = "token"
    vllm_pool_backed: bool = False
    _kv_keepalive: Any = None
    # Pool-mode residency & host-mirror tensors (all None in Direct Mode)
    phys_to_gpu: torch.Tensor | None = None
    gpu_to_phys: torch.Tensor | None = None
    gpu_epoch: torch.Tensor | None = None
    clock_epoch: torch.Tensor | None = None
    promote_queue: torch.Tensor | None = None
    host_nvfp4: torch.Tensor | None = None
    host_gscale: torch.Tensor | None = None
    _host_keepalive: Any = None
    # Selective Host-UVA INT8/FP16 V or K+V precision-recovery slab (single slab, 0 B GPU VRAM!)
    host_kv16: torch.Tensor | None = None
    host_kv16_planes: int = 0
    host_k_prec: int = 0
    host_v_prec: int = 0
    host_slot_bytes: int = 0
    host_refine_mode: str = "off"
    host_refine_k: bool = False
    host_refine_eps: float = 0.001
    host_refine_max_k: int = 256
    host_refine_stats: torch.Tensor | None = None
    kv_group_id: int = -1
    kv_spec_bs: int = 0
    # DFly2-KV per-step zero-copy tap state
    tap_enabled: bool = False
    last_topk_indices: torch.Tensor | None = None
    last_topk_active: torch.Tensor | None = None
    _dense_row_template: torch.Tensor | None = None
    last_num_tokens: int = 0
    last_dense_flag: bool = False
    last_block_table: torch.Tensor | None = None
    last_seq_lens: torch.Tensor | None = None
    last_token_to_req: torch.Tensor | None = None
    last_positions: torch.Tensor | None = None
    # Internal flag passed from `_run_qsa` into `host_kv_forward`
    _step_dense: bool = False
    # Pending async Host-UVA slab write completion event (joined before Stage-B refine or layer exit)
    _pending_host_write_ev: Any = None

    def vram_bytes(self) -> int:
        total = self.extra_vram_bytes()
        if self.vllm_pool_backed:
            total += self.kv_nvfp4.numel() * self.kv_nvfp4.element_size()
            total += self.kv_gscale.numel() * self.kv_gscale.element_size()
        return total

    def extra_vram_bytes(self) -> int:
        """VRAM allocated outside vLLM's managed KV pool."""
        total = 0
        if not self.vllm_pool_backed:
            total += self.kv_nvfp4.numel() * self.kv_nvfp4.element_size()
            total += self.kv_gscale.numel() * self.kv_gscale.element_size()
        for t in (
            self.phys_to_gpu,
            self.gpu_to_phys,
            self.gpu_epoch,
            self.clock_epoch,
            self.promote_queue,
            self.last_topk_indices,
        ):
            if t is not None and t.is_cuda:
                total += t.numel() * t.element_size()
        return total

    def ensure_blocks(
        self,
        slot_mapping: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        *,
        promote_from_host: bool = True,
    ) -> None:
        if self.direct_mode:
            return
        assert self.phys_to_gpu is not None
        assert self.gpu_to_phys is not None
        assert self.gpu_epoch is not None
        assert self.clock_epoch is not None
        assert self.promote_queue is not None
        assert self.host_nvfp4 is not None
        assert self.host_gscale is not None
        slots = (
            slot_mapping.contiguous()
            if slot_mapping is not None and not slot_mapping.is_contiguous()
            else slot_mapping
        )
        lens = (
            lengths.contiguous()
            if lengths is not None and not lengths.is_contiguous()
            else lengths
        )
        nvfp4_ext().q4s_nvfp4_ensure_blocks(
            slots,
            block_table,
            lens,
            self.phys_to_gpu,
            self.gpu_to_phys,
            self.gpu_epoch,
            self.clock_epoch,
            self.promote_queue,
            self.kv_nvfp4,
            self.kv_gscale,
            self.host_nvfp4,
            self.host_gscale,
            promote_from_host,
        )

    def write(
        self,
        k_fp16: torch.Tensor,
        v_fp16: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        block_table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        skip_host_slab: bool = False,
    ) -> None:
        if slot_mapping.numel() == 0:
            return
        slots = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        if not self.direct_mode:
            self.ensure_blocks(slots, block_table, lengths, promote_from_host=True)
        k_in = k_fp16 if k_fp16.stride(-1) == 1 else k_fp16.contiguous()
        v_in = v_fp16 if v_fp16.stride(-1) == 1 else v_fp16.contiguous()
        nvfp4_ext().q4s_nvfp4_kv_write(
            k_in,
            v_in,
            slots,
            self.kv_nvfp4,
            self.kv_gscale,
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
            None if skip_host_slab else self.host_kv16,
            0 if skip_host_slab else self.host_kv16_planes,
            HOST_PREC_NONE if skip_host_slab else self.host_k_prec,
            HOST_PREC_NONE if skip_host_slab else self.host_v_prec,
        )

    def prep_write(
        self,
        raw_qkv: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        eps: float,
        out_q: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        block_table: torch.Tensor | None = None,
        lengths: torch.Tensor | None = None,
        skip_host_slab: bool = False,
    ) -> None:
        if raw_qkv.shape[0] == 0:
            return
        pos_c = positions if positions.is_contiguous() else positions.contiguous()
        slots = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        if not self.direct_mode:
            self.ensure_blocks(slots, block_table, lengths, promote_from_host=True)
        qkv_in = raw_qkv if raw_qkv.stride(1) == 1 else raw_qkv.contiguous()
        cs = cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()
        qw = q_norm_w if q_norm_w.dtype == torch.float16 else q_norm_w.half()
        kw = k_norm_w if k_norm_w.dtype == torch.float16 else k_norm_w.half()
        nvfp4_ext().q4s_nvfp4_prep_write(
            qkv_in,
            pos_c,
            cs,
            qw if qw.is_contiguous() else qw.contiguous(),
            kw if kw.is_contiguous() else kw.contiguous(),
            float(eps),
            out_q,
            slots,
            self.kv_nvfp4,
            self.kv_gscale,
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
            None if skip_host_slab else self.host_kv16,
            0 if skip_host_slab else self.host_kv16_planes,
            HOST_PREC_NONE if skip_host_slab else self.host_k_prec,
            HOST_PREC_NONE if skip_host_slab else self.host_v_prec,
        )

    def start_async_host_write_kv(
        self,
        k_fp16: torch.Tensor,
        v_fp16: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> Any:
        """Launch SM-capped Host-UVA slab write on persistent aux stream; returns ev_done or None."""
        if (
            slot_mapping.numel() == 0
            or self.host_kv16 is None
            or self.host_slot_bytes <= 0
            or (self.host_k_prec <= HOST_PREC_NONE and self.host_v_prec <= HOST_PREC_NONE)
        ):
            return None
        uva = _get_uva_async_state(k_fp16.device)
        if uva is None:
            return None
        slots = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        k_in = k_fp16 if k_fp16.stride(-1) == 1 else k_fp16.contiguous()
        v_in = v_fp16 if v_fp16.stride(-1) == 1 else v_fp16.contiguous()
        cur_st = torch.cuda.current_stream(k_fp16.device)
        aux_st = uva["stream"]
        uva["ev_wr_start"].record(cur_st)
        with torch.cuda.stream(aux_st):
            aux_st.wait_event(uva["ev_wr_start"])
            nvfp4_ext().q4s_nvfp4_host_slab_write(
                k_in,
                v_in,
                slots,
                self.host_kv16,
                int(self.block_size),
                int(self.num_phys_blocks),
                int(self.host_k_prec),
                int(self.host_v_prec),
                qsa_aux_sms(),
                uva_aux_smem_bytes(),
            )
            uva["ev_wr_done"].record(aux_st)
        return uva["ev_wr_done"]

    def start_async_host_write_prep(
        self,
        raw_qkv: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        k_norm_w: torch.Tensor,
        eps: float,
        slot_mapping: torch.Tensor,
    ) -> Any:
        """Launch SM-capped Host-UVA prep+write on persistent aux stream (CUDA-graph safe)."""
        if (
            raw_qkv.shape[0] == 0
            or self.host_kv16 is None
            or self.host_slot_bytes <= 0
            or (self.host_k_prec <= HOST_PREC_NONE and self.host_v_prec <= HOST_PREC_NONE)
        ):
            return None
        uva = _get_uva_async_state(raw_qkv.device)
        if uva is None:
            return None
        pos_c = positions if positions.is_contiguous() else positions.contiguous()
        slots = slot_mapping if slot_mapping.is_contiguous() else slot_mapping.contiguous()
        qkv_in = raw_qkv if raw_qkv.stride(1) == 1 else raw_qkv.contiguous()
        cs = cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()
        kw = k_norm_w if k_norm_w.dtype == torch.float16 else k_norm_w.half()
        kw_c = kw if kw.is_contiguous() else kw.contiguous()
        cur_st = torch.cuda.current_stream(raw_qkv.device)
        aux_st = uva["stream"]
        uva["ev_wr_start"].record(cur_st)
        with torch.cuda.stream(aux_st):
            aux_st.wait_event(uva["ev_wr_start"])
            nvfp4_ext().q4s_nvfp4_host_slab_prep_write(
                qkv_in,
                pos_c,
                cs,
                kw_c,
                float(eps),
                int(self.num_heads),
                slots,
                self.host_kv16,
                int(self.block_size),
                int(self.num_phys_blocks),
                int(self.host_k_prec),
                int(self.host_v_prec),
                qsa_aux_sms(),
                uva_aux_smem_bytes(),
            )
            uva["ev_wr_done"].record(aux_st)
        return uva["ev_wr_done"]

    def attend(
        self,
        q_fp16: torch.Tensor,
        indices: torch.Tensor | None,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        positions: torch.Tensor,
        lengths: torch.Tensor,
        out: torch.Tensor,
        *,
        gate: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
        scale: float = 0.0625,
        dense_short_context: bool = False,
        lse_base2: bool = True,
    ) -> torch.Tensor:
        if q_fp16.shape[0] == 0:
            return out
        part_o, part_ml = _get_split_workspace(q_fp16.device, int(q_fp16.shape[1]))
        q_in = q_fp16 if q_fp16.stride(2) == 1 else q_fp16.contiguous()
        req_c = token_to_req if token_to_req.is_contiguous() else token_to_req.contiguous()
        pos_c = positions if positions.is_contiguous() else positions.contiguous()
        len_c = lengths if lengths.is_contiguous() else lengths.contiguous()
        bt_c = block_table if block_table.stride(1) == 1 else block_table.contiguous()
        idx_c = (
            None
            if dense_short_context or indices is None
            else (indices if indices.stride(1) == 1 else indices.contiguous())
        )
        use_host_refine = self.host_kv16 is not None and self.host_refine_mode != "off" and self.host_slot_bytes > 0
        if not use_host_refine:
            nvfp4_ext().q4s_nvfp4_qsa_attn(
                q_in,
                idx_c,
                bt_c,
                req_c,
                pos_c,
                len_c,
                self.kv_nvfp4,
                self.kv_gscale,
                out,
                gate,
                lse,
                float(scale),
                bool(dense_short_context),
                bool(lse_base2),
                part_o,
                part_ml,
                self.phys_to_gpu,
                self.host_nvfp4,
                self.host_gscale,
            )
            return out

        m_rows = int(q_in.shape[0])
        h_q = int(q_in.shape[1])
        lse_ws, ref_meta, ref_p, ref_cnt = _get_refine_workspace(
            q_in.device, m_rows, h_q, self.host_refine_max_k
        )
        use_lse = lse if lse is not None else lse_ws[:m_rows]
        eff_w = _REFINE_SCORES_MAX_W if dense_short_context else (int(idx_c.shape[1]) if idx_c is not None else 0)
        scores_ws = _get_refine_scores_workspace(q_in.device, m_rows, eff_w, h_q)

        # Optional half-batch pipelined Stage-A || Stage-B Host-UVA prefetch (`Q4S_QSA_PIPE_REFINE=1`):
        # Overlaps half 0's SM-capped Host-UVA PCIe read on aux stream behind half 1's Stage-A NVFP4 attn,
        # and half 1's Host-UVA PCIe read behind half 0's GPU gather-apply!
        use_pipe = (
            pipe_refine_enabled()
            and m_rows >= 16
            and _refine_dedup_enabled()
            and (self.host_slot_bytes & 15) == 0
        )
        uva_pipe = _get_uva_async_state(q_in.device) if use_pipe else None
        if use_pipe and uva_pipe is not None:
            m0 = m_rows // 2
            cur_st = torch.cuda.current_stream(q_in.device)
            aux_st = uva_pipe["stream"]
            dedup0 = _get_refine_dedup_workspace(q_in.device, self.host_slot_bytes, slot_id=0)
            dedup1 = _get_refine_dedup_workspace(q_in.device, self.host_slot_bytes, slot_id=1)
            pf_ctas = qsa_aux_sms()
            pf_smem = uva_aux_smem_bytes()
            ext = nvfp4_ext()

            # 1) Half 0: Stage A (NVFP4 attn) + Sieve/DedupInsert
            ext.q4s_nvfp4_qsa_attn(
                q_in[:m0],
                None if idx_c is None else idx_c[:m0],
                bt_c,
                req_c[:m0],
                pos_c[:m0],
                len_c,
                self.kv_nvfp4,
                self.kv_gscale,
                out[:m0],
                None,
                use_lse[:m0],
                float(scale),
                bool(dense_short_context),
                True,
                part_o,
                part_ml,
                self.phys_to_gpu,
                self.host_nvfp4,
                self.host_gscale,
                None if scores_ws is None else scores_ws[:m0],
            )
            ext.q4s_nvfp4_host_refine(
                q_in[:m0],
                None if idx_c is None else idx_c[:m0],
                bt_c,
                req_c[:m0],
                pos_c[:m0],
                len_c,
                self.kv_nvfp4,
                self.kv_gscale,
                self.host_kv16,
                self.host_kv16_planes,
                use_lse[:m0],
                out[:m0],
                ref_meta[:m0],
                ref_p[:m0],
                ref_cnt[: 2 * m0],
                self.host_refine_stats,
                None if gate is None else gate[:m0],
                float(scale),
                float(self.host_refine_eps),
                bool(dense_short_context),
                bool(self.host_refine_k),
                bool(lse is not None),
                bool(lse_base2),
                self.phys_to_gpu,
                self.host_nvfp4,
                self.host_gscale,
                self.host_k_prec,
                self.host_v_prec,
                *dedup0,
                None if scores_ws is None else scores_ws[:m0],
                pf_ctas,
                pf_smem,
                1,  # sieve + dedup_insert only
            )
            # If async host slab write was in flight on aux_st, aux_st FIFO ordering guarantees
            # it completes before Half-0's prefetch starts on aux_st (no premature cur_st stall!);
            # ev_pf0_done transitively covers ev_wr_done once cur_st waits on ev_pf0_done below.
            had_pending_wr = self._pending_host_write_ev is not None
            self._pending_host_write_ev = None
            del had_pending_wr

            # 2) Fork Half-0 Host-UVA Prefetch on aux_st (4-8 SMs) || Half-1 Stage A + Sieve/Dedup on cur_st!
            uva_pipe["ev_pf0_start"].record(cur_st)
            with torch.cuda.stream(aux_st):
                aux_st.wait_event(uva_pipe["ev_pf0_start"])
                ext.q4s_nvfp4_host_refine_prefetch(
                    self.host_kv16,
                    dedup0[4],
                    dedup0[2],
                    dedup0[3],
                    int(self.host_slot_bytes),
                    pf_ctas,
                    pf_smem,
                )
                uva_pipe["ev_pf0_done"].record(aux_st)

            ext.q4s_nvfp4_qsa_attn(
                q_in[m0:],
                None if idx_c is None else idx_c[m0:],
                bt_c,
                req_c[m0:],
                pos_c[m0:],
                len_c,
                self.kv_nvfp4,
                self.kv_gscale,
                out[m0:],
                None,
                use_lse[m0:],
                float(scale),
                bool(dense_short_context),
                True,
                part_o,
                part_ml,
                self.phys_to_gpu,
                self.host_nvfp4,
                self.host_gscale,
                None if scores_ws is None else scores_ws[m0:],
            )
            ext.q4s_nvfp4_host_refine(
                q_in[m0:],
                None if idx_c is None else idx_c[m0:],
                bt_c,
                req_c[m0:],
                pos_c[m0:],
                len_c,
                self.kv_nvfp4,
                self.kv_gscale,
                self.host_kv16,
                self.host_kv16_planes,
                use_lse[m0:],
                out[m0:],
                ref_meta[m0:m_rows],
                ref_p[m0:m_rows],
                ref_cnt[2 * m0 : 2 * m_rows],
                self.host_refine_stats,
                None if gate is None else gate[m0:],
                float(scale),
                float(self.host_refine_eps),
                bool(dense_short_context),
                bool(self.host_refine_k),
                bool(lse is not None),
                bool(lse_base2),
                self.phys_to_gpu,
                self.host_nvfp4,
                self.host_gscale,
                self.host_k_prec,
                self.host_v_prec,
                *dedup1,
                None if scores_ws is None else scores_ws[m0:],
                pf_ctas,
                pf_smem,
                1,  # sieve + dedup_insert only
            )

            # 3) Fork Half-1 Host-UVA Prefetch on aux_st || Join Half-0 & run Half-0 GatherApply on cur_st!
            uva_pipe["ev_pf1_start"].record(cur_st)
            with torch.cuda.stream(aux_st):
                aux_st.wait_event(uva_pipe["ev_pf1_start"])
                ext.q4s_nvfp4_host_refine_prefetch(
                    self.host_kv16,
                    dedup1[4],
                    dedup1[2],
                    dedup1[3],
                    int(self.host_slot_bytes),
                    pf_ctas,
                    pf_smem,
                )
                uva_pipe["ev_pf1_done"].record(aux_st)

            cur_st.wait_event(uva_pipe["ev_pf0_done"])
            ext.q4s_nvfp4_host_refine(
                q_in[:m0],
                None if idx_c is None else idx_c[:m0],
                bt_c,
                req_c[:m0],
                pos_c[:m0],
                len_c,
                self.kv_nvfp4,
                self.kv_gscale,
                self.host_kv16,
                self.host_kv16_planes,
                use_lse[:m0],
                out[:m0],
                ref_meta[:m0],
                ref_p[:m0],
                ref_cnt[: 2 * m0],
                self.host_refine_stats,
                None if gate is None else gate[:m0],
                float(scale),
                float(self.host_refine_eps),
                bool(dense_short_context),
                bool(self.host_refine_k),
                bool(lse is not None),
                bool(lse_base2),
                self.phys_to_gpu,
                self.host_nvfp4,
                self.host_gscale,
                self.host_k_prec,
                self.host_v_prec,
                *dedup0,
                None if scores_ws is None else scores_ws[:m0],
                pf_ctas,
                pf_smem,
                4,  # gather_apply + dedup_reset only
            )

            # 4) Join Half-1 Prefetch & run Half-1 GatherApply!
            cur_st.wait_event(uva_pipe["ev_pf1_done"])
            ext.q4s_nvfp4_host_refine(
                q_in[m0:],
                None if idx_c is None else idx_c[m0:],
                bt_c,
                req_c[m0:],
                pos_c[m0:],
                len_c,
                self.kv_nvfp4,
                self.kv_gscale,
                self.host_kv16,
                self.host_kv16_planes,
                use_lse[m0:],
                out[m0:],
                ref_meta[m0:m_rows],
                ref_p[m0:m_rows],
                ref_cnt[2 * m0 : 2 * m_rows],
                self.host_refine_stats,
                None if gate is None else gate[m0:],
                float(scale),
                float(self.host_refine_eps),
                bool(dense_short_context),
                bool(self.host_refine_k),
                bool(lse is not None),
                bool(lse_base2),
                self.phys_to_gpu,
                self.host_nvfp4,
                self.host_gscale,
                self.host_k_prec,
                self.host_v_prec,
                *dedup1,
                None if scores_ws is None else scores_ws[m0:],
                pf_ctas,
                pf_smem,
                4,  # gather_apply + dedup_reset only
            )
            if lse is not None and not self.host_refine_k and not lse_base2:
                lse[:m_rows].mul_(math.log(2.0))
            return out

        # Stage A: emit ungated NVFP4 output + exact base-2 LSE (+ L2 score buffer to eliminate sieve K re-scan!).
        nvfp4_ext().q4s_nvfp4_qsa_attn(
            q_in,
            idx_c,
            bt_c,
            req_c,
            pos_c,
            len_c,
            self.kv_nvfp4,
            self.kv_gscale,
            out,
            None,
            use_lse,
            float(scale),
            bool(dense_short_context),
            True,
            part_o,
            part_ml,
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
            scores_ws,
        )
        # Join any in-flight async Host-UVA slab write right BEFORE Stage B reads `host_kv16`!
        if self._pending_host_write_ev is not None:
            torch.cuda.current_stream(q_in.device).wait_event(self._pending_host_write_ev)
            self._pending_host_write_ev = None
        # Stage B: O(1) L2-score sieve + deduplicated Host-UVA INT8/FP16 V (or K+V) residual + gate!
        dedup_args: tuple[Any, ...] = (None, None, None, None, None)
        if m_rows >= 2 and _refine_dedup_enabled() and (self.host_slot_bytes & 15) == 0:
            dedup_args = _get_refine_dedup_workspace(q_in.device, self.host_slot_bytes, slot_id=0)
        nvfp4_ext().q4s_nvfp4_host_refine(
            q_in,
            idx_c,
            bt_c,
            req_c,
            pos_c,
            len_c,
            self.kv_nvfp4,
            self.kv_gscale,
            self.host_kv16,
            self.host_kv16_planes,
            use_lse,
            out,
            ref_meta[:m_rows],
            ref_p[:m_rows],
            ref_cnt[: 2 * m_rows],
            self.host_refine_stats,
            gate,
            float(scale),
            float(self.host_refine_eps),
            bool(dense_short_context),
            bool(self.host_refine_k),
            bool(lse is not None),
            bool(lse_base2),
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
            self.host_k_prec,
            self.host_v_prec,
            *dedup_args,
            scores_ws,
            refine_prefetch_ctas(),
            0,
            7,
        )
        if lse is not None and not self.host_refine_k and not lse_base2:
            lse[:m_rows].mul_(math.log(2.0))
        return out

    def gather_kv_fp16(
        self,
        indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        positions: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather and dequantize selected KV tokens `[M, W, 256]` FP16 (testing/fallback)."""
        m, w = int(indices.shape[0]), int(indices.shape[1])
        out_k = torch.empty((m, w, 256), dtype=torch.float16, device=self.kv_nvfp4.device)
        out_v = torch.empty((m, w, 256), dtype=torch.float16, device=self.kv_nvfp4.device)
        if m == 0 or w == 0:
            return out_k, out_v
        nvfp4_ext().q4s_nvfp4_gather_kv_fp16(
            indices if indices.stride(1) == 1 else indices.contiguous(),
            block_table if block_table.stride(1) == 1 else block_table.contiguous(),
            token_to_req if token_to_req.is_contiguous() else token_to_req.contiguous(),
            positions if positions.is_contiguous() else positions.contiguous(),
            lengths if lengths.is_contiguous() else lengths.contiguous(),
            self.kv_nvfp4,
            self.kv_gscale,
            out_k,
            out_v,
            self.phys_to_gpu,
            self.host_nvfp4,
            self.host_gscale,
        )
        return out_k, out_v

    def dequant_blocks_fp16(
        self,
        phys_block_ids: torch.Tensor,
        out_kv_fp16: torch.Tensor,
    ) -> None:
        """Fast transient dequant of `U` physical NVFP4 blocks into `[U, 2, block_size, 1, 256]` FP16."""
        if phys_block_ids.numel() == 0:
            return
        ids_c = phys_block_ids if phys_block_ids.is_contiguous() else phys_block_ids.contiguous()
        nvfp4_ext().q4s_nvfp4_dequant_blocks_fp16(
            ids_c,
            self.kv_nvfp4,
            self.kv_gscale,
            out_kv_fp16,
        )

    def record_step(
        self,
        selected: torch.Tensor,
        dense: bool,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        token_to_req: torch.Tensor,
        positions: torch.Tensor,
        num_tokens: int,
    ) -> None:
        """Capture per-step QSA selection & metadata for DFly2-KV with zero CPU sync."""
        self.last_num_tokens = int(num_tokens)
        self.last_dense_flag = bool(dense)
        self.last_block_table = block_table
        self.last_seq_lens = seq_lens
        self.last_token_to_req = token_to_req
        self.last_positions = positions
        if not self.tap_enabled or self.last_topk_indices is None:
            self.last_topk_active = None
            return
        if num_tokens <= 0:
            self.last_topk_active = self.last_topk_indices[:0]
            return
        cap = int(self.last_topk_indices.shape[0])
        if dense:
            # In dense short-context mode, populate 0..2047 (+ -1 tail) so direct-index readers
            # (e.g., dfly2.py's stage_b_attn_nvfp4, which clamps tok < ctx_len) attend densely.
            rows_w = min(num_tokens, cap)
            if self._dense_row_template is not None:
                self.last_topk_indices[:rows_w].copy_(
                    self._dense_row_template.unsqueeze(0).expand(rows_w, -1)
                )
            self.last_topk_active = self.last_topk_indices[:rows_w]
            return
        if num_tokens <= cap:
            dst = self.last_topk_indices[:num_tokens]
            dst.copy_(selected[:num_tokens])
            self.last_topk_active = dst
        elif not torch.cuda.is_current_stream_capturing():
            # Eager large prefill exceeding tap_cap: store cloned selection outside capture.
            self.last_topk_active = selected[:num_tokens].clone()
        else:
            # Should never occur inside graph capture (tap_cap >= max capture size), keep safe.
            dst = self.last_topk_indices
            dst.copy_(selected[:cap])
            self.last_topk_active = dst


class Q4SNvFp4DirectView:
    """Direct physical-block-indexed view over a Pool-Mode `Q4SNvFp4LayerState`.

    External consumers (such as `dfly2.py`'s `stage_b_attn_nvfp4` / `stage_c_attn_nvfp4`) index
    `kv_nvfp4[phys_blk]` directly without a `phys_to_gpu` map. In Direct Mode, `state` itself is
    returned (100% GPU HBM). In Pool Mode, this lightweight view exposes the coherent direct-indexed
    `host_nvfp4` / `host_gscale` as `.kv_nvfp4` / `.kv_gscale` while retaining `.gpu_kv_nvfp4`,
    `.gpu_kv_gscale`, `.phys_to_gpu`, and `.state` for map-aware callers.
    """

    def __init__(self, state: Q4SNvFp4LayerState) -> None:
        self._state = state
        self.state = state
        self.layer_id = state.layer_id
        self.layer_name = state.layer_name
        self.num_heads = state.num_heads
        self.head_dim = state.head_dim
        self.block_size = state.block_size
        self.num_phys_blocks = state.num_phys_blocks
        self.gpu_blocks = state.gpu_blocks
        self.direct_mode = False
        self.gscale_is_inv = state.gscale_is_inv
        self.topk_indexed_by = state.topk_indexed_by
        self.topk_width = state.topk_width
        self.kv_nvfp4 = state.host_nvfp4
        self.kv_gscale = state.host_gscale
        self.gpu_kv_nvfp4 = state.kv_nvfp4
        self.gpu_kv_gscale = state.kv_gscale
        self.phys_to_gpu = state.phys_to_gpu
        self.tap_enabled = state.tap_enabled

    @property
    def last_topk_indices(self) -> torch.Tensor | None:
        return self._state.last_topk_indices

    @property
    def last_topk_active(self) -> torch.Tensor | None:
        return self._state.last_topk_active

    @property
    def last_num_tokens(self) -> int:
        return self._state.last_num_tokens

    @property
    def last_dense_flag(self) -> bool:
        return self._state.last_dense_flag

    @property
    def last_block_table(self) -> torch.Tensor | None:
        return self._state.last_block_table

    @property
    def last_seq_lens(self) -> torch.Tensor | None:
        return self._state.last_seq_lens

    @property
    def last_token_to_req(self) -> torch.Tensor | None:
        return self._state.last_token_to_req

    @property
    def last_positions(self) -> torch.Tensor | None:
        return self._state.last_positions


def get_q4s_qsa_nvfp4_state(
    layer_id: int, *, raw_pool_state: bool = False
) -> Q4SNvFp4LayerState | Q4SNvFp4DirectView | None:
    """Return the NVFP4 KV & tap state for QSA target layer `layer_id`.

    By default returns a direct `phys_blk`-indexed state (the GPU HBM `Q4SNvFp4LayerState` directly
    in Direct Mode, or a coherent `Q4SNvFp4DirectView` in Pool Mode) so callers without a
    `phys_to_gpu` indirection (like `dfly2.py`) always read exact physical blocks. Pass
    `raw_pool_state=True` to always retrieve the underlying `Q4SNvFp4LayerState`.
    """
    st = Q4S_NVFP4_REGISTRY.get(int(layer_id))
    if st is None or raw_pool_state or st.direct_mode:
        return st
    return Q4SNvFp4DirectView(st)


def get_q4s_qsa_nvfp4_registry() -> dict[int, Q4SNvFp4LayerState]:
    """Return the live mapping `layer_id -> Q4SNvFp4LayerState` for all active QSA target layers."""
    return Q4S_NVFP4_REGISTRY


def _is_target_q4s_qsa_layer(layer: Any) -> bool:
    if getattr(layer, "host_kv_is_draft", False):
        return False
    if getattr(layer, "head_dim", 0) != 256 or getattr(layer, "num_kv_heads", 0) != 1:
        return False
    if _is_q4s_config(getattr(layer, "config", None)):
        return True
    return (
        getattr(layer, "num_heads", 0) == 4
        and getattr(layer, "hidden_size", 0) == 2048
    )


def _carve_vllm_device_nvfp4_views(
    kv_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Zero-copy carve `(kv_nvfp4, kv_gscale, num_blocks, block_size)` from vLLM's uint8 KV pool.

    Each physical block `pb` in vLLM's `[num_blocks, 2, block_size, 1, 148]` uint8 tensor is
    self-contained (`2 * block_size * 148 = 606,208 B` for `block_size = 2048`), keeping both
    `kv_nvfp4[pb]` (first `2 * block_size * 144` bytes, 16B-aligned per token) and `kv_gscale[pb]`
    (trailing `block_size * 8` bytes, 8B-aligned FP32 pairs) strictly inside block `pb` so vLLM's
    hybrid `shared_by=5` (`QSA + 3 GDN + PLE`) block sharing and block-level moves stay 100% safe.
    """
    if not (
        kv_cache.is_cuda
        and kv_cache.dtype == torch.uint8
        and kv_cache.ndim == 5
        and kv_cache.shape[1] == 2
        and kv_cache.shape[3] == 1
        and kv_cache.shape[4] >= 148
    ):
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: expected CUDA uint8 [num_blocks, 2, block_size, 1, >=148] "
            f"kv_cache, got shape={tuple(kv_cache.shape)} dtype={kv_cache.dtype} dev={kv_cache.device}"
        )
    num_blocks = int(kv_cache.shape[0])
    block_size = int(kv_cache.shape[2])
    hs_u8 = int(kv_cache.shape[4])
    blk_stride_bytes = int(kv_cache.stride(0))
    min_blk_bytes = 2 * block_size * 148
    if num_blocks > 1 and (blk_stride_bytes < min_blk_bytes or (blk_stride_bytes & 15) != 0):
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: kv_cache block stride {blk_stride_bytes} must be >= {min_blk_bytes} "
            f"and 16B-aligned (shape={tuple(kv_cache.shape)}, strides={tuple(kv_cache.stride())})"
        )
    if num_blocks <= 1:
        blk_stride_bytes = max(blk_stride_bytes, min_blk_bytes)
    if not (
        kv_cache.stride(4) == 1
        and (kv_cache.shape[3] == 1 or kv_cache.stride(3) == hs_u8)
        and kv_cache.stride(2) == hs_u8
        and kv_cache.stride(1) == block_size * hs_u8
    ):
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: non-contiguous inner kv_cache strides {tuple(kv_cache.stride())} "
            f"for shape {tuple(kv_cache.shape)}"
        )

    base_off_bytes = int(kv_cache.storage_offset())
    if (base_off_bytes & 15) != 0:
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: kv_cache storage_offset {base_off_bytes} is not 16B-aligned"
        )
    gs_off_bytes = base_off_bytes + 2 * block_size * 144
    if (gs_off_bytes & 3) != 0 or (blk_stride_bytes & 3) != 0:
        raise RuntimeError(
            f"q4sfuse.qsa_nvfp4: unaligned gscale offset/stride ({gs_off_bytes}, {blk_stride_bytes})"
        )

    storage = kv_cache.untyped_storage()
    dev = kv_cache.device
    kv_nvfp4 = torch.empty(0, dtype=torch.uint8, device=dev).set_(
        storage,
        base_off_bytes,
        (num_blocks, 2, block_size, 144),
        (blk_stride_bytes, block_size * 144, 144, 1),
    )
    kv_gscale = torch.empty(0, dtype=torch.float32, device=dev).set_(
        storage,
        gs_off_bytes // 4,
        (num_blocks, block_size, 2),
        (blk_stride_bytes // 4, 2, 1),
    )
    return kv_nvfp4, kv_gscale, num_blocks, block_size


def _allocate_layer_state(layer: Any, kv_cache: torch.Tensor) -> Q4SNvFp4LayerState:
    device = kv_cache.device
    layer_id = int(getattr(layer.indexer, "layer_id", -1))
    topk_width = int(getattr(layer.indexer, "output_width", 2051))

    phys_to_gpu = gpu_to_phys = gpu_epoch = clock_epoch = promote_queue = None
    host_nvfp4 = host_gscale = None
    host_keepalive: Any = None
    kv_keepalive: Any = None
    vllm_pool_backed = False

    if not getattr(layer, "host_kv_enabled", False):
        # 1Cat-vLLM v1.6.0 device-KV path: zero-copy self-contained NVFP4 directly inside vLLM's
        # GPU KV pool (0.0 MiB extra KV VRAM, 3.02x more GPU KV tokens than FP16!).
        kv_nvfp4, kv_gscale, num_phys_blocks, block_size = _carve_vllm_device_nvfp4_views(kv_cache)
        direct_mode = True
        gpu_blocks = num_phys_blocks
        vllm_pool_backed = True
        kv_keepalive = kv_cache
    else:
        host_kv = layer.host_kv
        num_phys_blocks = int(host_kv.blocks)
        block_size = int(host_kv.page_size)
        total_slots = num_phys_blocks * block_size
        max_gpu_tokens = _max_gpu_tokens_budget()

        if total_slots <= max_gpu_tokens:
            direct_mode = True
            gpu_blocks = num_phys_blocks
        else:
            direct_mode = False
            gpu_blocks = max(1, min(num_phys_blocks, max_gpu_tokens // block_size))
            if gpu_blocks >= num_phys_blocks:
                direct_mode = True
                gpu_blocks = num_phys_blocks

        kv_nvfp4 = torch.empty(
            (gpu_blocks, 2, block_size, 144), dtype=torch.uint8, device=device
        )
        kv_gscale = torch.ones(
            (gpu_blocks, block_size, 2), dtype=torch.float32, device=device
        )

        if not direct_mode:
            phys_to_gpu = torch.full((num_phys_blocks,), -1, dtype=torch.int32, device=device)
            gpu_to_phys = torch.full((gpu_blocks,), -1, dtype=torch.int32, device=device)
            gpu_epoch = torch.zeros((gpu_blocks,), dtype=torch.int32, device=device)
            clock_epoch = torch.zeros((2,), dtype=torch.int32, device=device)
            promote_queue = torch.zeros((2 * gpu_blocks + 1,), dtype=torch.int32, device=device)

            # Reuse vLLM's already-pinned zero-copy mapped host_kv.history & scales -> 0 extra host RAM!
            need_bytes = num_phys_blocks * 2 * block_size * 144
            hist_u8 = host_kv.history.view(torch.uint8).reshape(-1)
            if hist_u8.numel() >= need_bytes and hist_u8.is_contiguous():
                host_nvfp4 = hist_u8[:need_bytes].view(num_phys_blocks, 2, block_size, 144)
                host_keepalive = (host_kv, host_kv.host, host_kv.host_scales)
            else:
                from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

                cpu_nv = torch.empty(
                    (num_phys_blocks, 2, block_size, 144), dtype=torch.uint8, pin_memory=True
                )
                with torch.cuda.device(device):
                    host_nvfp4 = get_accelerator_view_from_cpu_tensor(cpu_nv)
                host_keepalive = (host_kv, cpu_nv)

            need_scales = num_phys_blocks * block_size * 2
            if (
                host_kv.scales is not None
                and host_kv.scales.dtype == torch.float32
                and host_kv.scales.is_contiguous()
                and host_kv.scales.numel() == need_scales
            ):
                host_gscale = host_kv.scales.view(num_phys_blocks, block_size, 2)
            else:
                from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

                cpu_gs = torch.ones(
                    (num_phys_blocks, block_size, 2), dtype=torch.float32, pin_memory=True
                )
                with torch.cuda.device(device):
                    host_gscale = get_accelerator_view_from_cpu_tensor(cpu_gs)
                host_keepalive = (host_keepalive, cpu_gs)

    tap_layers = _tap_layers_set()
    tap_enabled = layer_id in tap_layers
    last_topk_indices: torch.Tensor | None = None
    dense_row_template: torch.Tensor | None = None
    if tap_enabled:
        max_toks = int(getattr(layer.topk_indices_buffer, "shape", (4096,))[0])
        tap_cap_env = os.environ.get("Q4S_NVFP4_TAP_CAP", "").strip()
        if tap_cap_env:
            tap_cap = max(64, int(tap_cap_env))
        elif vllm_pool_backed:
            # 512 rows covers every decode/verify CUDA graph (`<= 64*8`) at only 4.2 MiB/layer
            # (16.8 MiB total across 4 tapped layers); larger eager prefills use `last_topk_active`.
            tap_cap = max(256, min(512, max_toks))
        else:
            tap_cap = max(256, max_toks)
        last_topk_indices = torch.full(
            (tap_cap, topk_width), -1, dtype=torch.int32, device=device
        )
        dense_row_template = torch.full((topk_width,), -1, dtype=torch.int32, device=device)
        n_dense = min(int(getattr(layer.indexer, "token_topk", 2048)), topk_width)
        dense_row_template[:n_dense] = torch.arange(n_dense, dtype=torch.int32, device=device)

    h_rmode = host_refine_mode()
    h_k_prec, h_v_prec = host_prec_cfg()
    h_slot_bytes = host_plane_bytes(h_k_prec) + host_plane_bytes(h_v_prec)
    h_planes = (1 if h_k_prec > 0 else 0) + (1 if h_v_prec > 0 else 0)
    h_refine_k = (h_rmode == "kv")
    h_refine_eps = host_refine_eps()
    h_refine_max_k = host_refine_max_k()
    host_kv16: torch.Tensor | None = None
    host_refine_stats: torch.Tensor | None = None
    if h_slot_bytes > 0:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        host_kv16 = nvfp4_ext().alloc_mapped_pinned_u8(
            int(num_phys_blocks) * int(block_size) * int(h_slot_bytes),
            dev_idx,
        )
        host_refine_stats = torch.zeros((2,), dtype=torch.int64, device=device)

    return Q4SNvFp4LayerState(
        layer_id=layer_id,
        layer_name=str(getattr(layer, "layer_name", f"layer_{layer_id}")),
        num_heads=int(layer.num_heads),
        head_dim=int(layer.head_dim),
        block_size=block_size,
        num_phys_blocks=num_phys_blocks,
        gpu_blocks=gpu_blocks,
        direct_mode=direct_mode,
        topk_width=topk_width,
        kv_nvfp4=kv_nvfp4,
        kv_gscale=kv_gscale,
        gscale_is_inv=False,
        topk_indexed_by="token",
        vllm_pool_backed=vllm_pool_backed,
        _kv_keepalive=kv_keepalive,
        phys_to_gpu=phys_to_gpu,
        gpu_to_phys=gpu_to_phys,
        gpu_epoch=gpu_epoch,
        clock_epoch=clock_epoch,
        promote_queue=promote_queue,
        host_nvfp4=host_nvfp4,
        host_gscale=host_gscale,
        _host_keepalive=host_keepalive,
        host_kv16=host_kv16,
        host_kv16_planes=h_planes,
        host_k_prec=h_k_prec,
        host_v_prec=h_v_prec,
        host_slot_bytes=h_slot_bytes,
        host_refine_mode=h_rmode,
        host_refine_k=h_refine_k,
        host_refine_eps=h_refine_eps,
        host_refine_max_k=h_refine_max_k,
        host_refine_stats=host_refine_stats,
        tap_enabled=tap_enabled,
        last_topk_indices=last_topk_indices,
        _dense_row_template=dense_row_template,
    )


def _install_copy_blocks_hook() -> None:
    """Mirror PartialPrefixCache CoW block copies into mapped pinned `host_kv16` for all QSA layers."""
    try:
        from vllm.v1.worker import utils as _wu
    except Exception:
        return
    Z = getattr(_wu, "KVBlockZeroer", None)
    if Z is None or getattr(Z, "_q4s_kv16_copy_patched", False):
        return

    orig_init_meta = Z.init_meta
    orig_copy = Z.copy_block_ids
    _logged_cow = [False]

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
        for st in Q4S_NVFP4_REGISTRY.values():
            if st.layer_name in name_to_gid:
                st.kv_group_id = name_to_gid[st.layer_name]
                st.kv_spec_bs = name_to_bs[st.layer_name]
        return orig_init_meta(self, groups, *a, **kw)

    def copy_block_ids(self, pairs, group_ids=None):
        orig_copy(self, pairs, group_ids)
        if not pairs or not Q4S_NVFP4_REGISTRY:
            return
        has_groups = group_ids is not None and len(group_ids) == len(pairs)
        ext = None
        by_key: dict[tuple[int, int], tuple[torch.Tensor | None, torch.Tensor | None]] = {}
        for st in Q4S_NVFP4_REGISTRY.values():
            if st.host_kv16 is None or st.host_slot_bytes <= 0:
                continue
            ogid = int(st.kv_group_id)
            bs = int(st.block_size)
            sbs = int(st.kv_spec_bs or 0)
            ratio = max(1, sbs // bs) if (sbs > bs and (sbs % bs) == 0) else 1
            key = (ogid, ratio)
            tensors = by_key.get(key)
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
                    dev = st.kv_nvfp4.device
                    tensors = (
                        torch.tensor(srcs, dtype=torch.int32, device=dev),
                        torch.tensor(dsts, dtype=torch.int32, device=dev),
                    )
                else:
                    tensors = (None, None)
                by_key[key] = tensors
            src_t, dst_t = tensors
            if src_t is None or dst_t is None:
                continue
            if ext is None:
                ext = nvfp4_ext()
            if not _logged_cow[0]:
                _logged_cow[0] = True
                log.info(
                    "q4sfuse.qsa_nvfp4: PartialPrefixCache CoW host slab mirror active "
                    "(gid=%d, ratio=%d, pairs=%d, host=%s/%s, slot_bytes=%d)",
                    ogid,
                    ratio,
                    int(src_t.numel()),
                    _HOST_PREC_NAMES.get(st.host_k_prec, str(st.host_k_prec)),
                    _HOST_PREC_NAMES.get(st.host_v_prec, str(st.host_v_prec)),
                    st.host_slot_bytes,
                )
            ext.q4s_copy_host_kv16_blocks(
                st.host_kv16,
                src_t,
                dst_t,
                st.block_size,
                st.host_kv16_planes,
                st.num_phys_blocks,
                st.host_slot_bytes,
            )

    Z.init_meta = init_meta
    Z.copy_block_ids = copy_block_ids
    Z._q4s_kv16_copy_patched = True


def _install_indexer_chunk64_fix() -> bool:
    """Chunk `maybe_shared_key_topk` across `<= 64`-row slices for `M = 65..511` medium batches.

    1Cat-vLLM's `qsa_shared_key.maybe_shared_key_topk` enforces `1 <= M <= 64`. When `65 <= M < 512`
    (e.g. short/medium prefill prompts like `L=200` or mixed batches where `contiguous_keys` is not
    built), `qsa_select_paged_tokens` skips `maybe_shared_key_topk` and falls back to the generic
    Triton `_qsa_mqa_paged_kernel` + separate `qsa_lexicographic_topk`, logging:
      `SM70 QSA shared-key scorer fallback: requires_M2_64_H4_D128.`
    Chunking `M > 64` into 64-row slices routes those batches onto the native SM70 `run_topk` kernel.
    """
    if (os.environ.get("Q4S_QSA_INDEXER_CHUNK64", "1") or "1").strip() == "0":
        return False
    try:
        import vllm.models.qwen4_exp.nvidia.ops.qsa_shared_key as qsk
    except Exception as exc:
        log.debug("q4sfuse.qsa_nvfp4: qsa_shared_key unavailable (%s)", exc)
        return False

    if getattr(qsk.maybe_shared_key_topk, "_q4s_chunk64_wrapped", False):
        return False

    orig_topk = qsk.maybe_shared_key_topk
    max_rows = int(getattr(qsk, "_MAX_ROWS", 64))

    def _chunked_maybe_shared_key_topk(
        q,
        cache,
        table,
        requests,
        positions,
        lengths,
        compress,
        columns,
        divisor,
        out_blocks,
    ) -> bool:
        m = int(q.shape[0])
        if m <= max_rows:
            return orig_topk(
                q,
                cache,
                table,
                requests,
                positions,
                lengths,
                compress,
                columns,
                divisor,
                out_blocks,
            )
        if (
            out_blocks.ndim != 2
            or out_blocks.shape != (m, 512)
            or out_blocks.dtype != torch.int32
            or not out_blocks.is_contiguous()
            or q.shape[1:] != (4, 128)
            or q.dtype != torch.float16
            or cache.dtype != torch.float16
        ):
            return False
        for start in range(0, m, max_rows):
            stop = min(start + max_rows, m)
            ok = orig_topk(
                q[start:stop],
                cache,
                table,
                requests[start:stop],
                positions[start:stop],
                lengths,
                compress,
                columns,
                divisor,
                out_blocks[start:stop],
            )
            if not ok:
                return False
        return True

    _chunked_maybe_shared_key_topk._q4s_chunk64_wrapped = True  # type: ignore[attr-defined]
    qsk.maybe_shared_key_topk = _chunked_maybe_shared_key_topk  # type: ignore[assignment]
    return True


def install() -> None:
    """Install Q4S QSA indexer chunk64 fix and optional GPU-resident NVFP4 QSA KV hooks (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    chunk64_ok = _install_indexer_chunk64_fix()
    if not enabled():
        if chunk64_ok:
            log.info("q4sfuse.qsa_nvfp4: installed QSA indexer chunk64 fix (Q4S_NVFP4_KV=0, using v1.6.0 device FP16 QSA KV)")
        return

    try:
        from vllm.models.qwen4_exp.nvidia.qsa import (
            Qwen4ExpQSAAttention,
            Qwen4ExpQSAFlashAttentionImpl,
            _sm70_dump_qwen_layer_tensor,
        )
        from vllm.v1.kv_cache_interface import FullAttentionSpec, KVQuantMode
    except Exception as exc:
        log.debug("q4sfuse.qsa_nvfp4: Qwen4ExpQSAAttention unavailable (%s)", exc)
        return

    if getattr(Qwen4ExpQSAAttention.bind_kv_cache, "_q4s_nvfp4_wrapped", False):
        return

    orig_get_kv_cache_spec = Qwen4ExpQSAAttention.get_kv_cache_spec
    orig_bind_kv_cache = Qwen4ExpQSAAttention.bind_kv_cache
    orig_run_qsa = Qwen4ExpQSAAttention._run_qsa
    orig_host_kv_forward = Qwen4ExpQSAAttention.host_kv_forward
    orig_do_kv_update = Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update

    def _nvfp4_get_kv_cache_spec(self: Any, vllm_config: Any) -> Any:
        spec = orig_get_kv_cache_spec(self, vllm_config)
        if (
            not getattr(self, "host_kv_enabled", False)
            and _is_target_q4s_qsa_layer(self)
            and isinstance(spec, FullAttentionSpec)
        ):
            from dataclasses import replace

            # Self-contained per-block NVFP4 layout: 2 * block_size * 148 B/block
            # (144 B/tok E2M1+E4M3FN + 4 B/tok FP32 gscale), 16B-aligned per token and
            # 16 KiB-aligned per 2048-token block (606,208 B -> 3.02x FP16 GPU KV capacity!).
            return replace(
                spec,
                head_size=148,
                head_size_v=148,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.NONE,
            )
        return spec

    def _nvfp4_do_kv_cache_update(
        self: Any,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        state: Q4SNvFp4LayerState | None = getattr(layer, "_q4s_nvfp4", None)
        if state is not None and not getattr(layer, "host_kv_enabled", False):
            n = int(slot_mapping.shape[0])
            if n > 0:
                state.write(key[:n], value[:n], slot_mapping[:n])
            return
        orig_do_kv_update(self, layer, key, value, kv_cache, slot_mapping)

    def _nvfp4_bind_kv_cache(self: Any, kv_cache: torch.Tensor) -> None:
        global _LOGGED_SUMMARY
        if not _is_target_q4s_qsa_layer(self):
            orig_bind_kv_cache(self, kv_cache)
            return

        # Compile/load CUDA extension outside any CUDA-graph capture.
        nvfp4_ext()

        if getattr(self, "host_kv_enabled", False):
            # Legacy HostQSAKV path: reclaim HostQSAKV's redundant ~1,150 MiB/GPU buffers
            # before allocating our compact GPU-resident NVFP4 cache.
            self._prealloc_gpu_page_cache = None
            self.host_kv_hot_tokens = 16
            self.host_kv_prefill_stage_tokens = 0
            self.host_kv_staging_rows = 1
            self.host_kv_direct_device = False

        orig_bind_kv_cache(self, kv_cache)

        # Immediately release any fallback _gpu_page_cache allocated by HostQSAKV.__init__.
        hk = getattr(self, "host_kv", None)
        if hk is not None:
            hk._gpu_page_cache_hist = None
            hk._gpu_page_cache_scales = None
            hk._gpu_cache_cap = 0
            hk._cpu_page_pairs = None
            hk._cpu_page_pairs_np = None
            hk._gpu_page_pairs = None

        state = _allocate_layer_state(self, kv_cache)
        self._q4s_nvfp4 = state
        Q4S_NVFP4_REGISTRY[state.layer_id] = state

        # Pre-allocate shared split-KV scratch, Host-UVA refine workspace & DCP=2 H=8 partial buffers
        # outside capture (cap >= 256 covers FULL decode CUDA graphs up to M=256 / B=16 K=7).
        h_eff = 8 if getattr(self, "qsa_dcp_sharded", False) else state.num_heads
        _get_split_workspace(kv_cache.device, h_eff)
        max_cap = max(256, int(getattr(self, "host_kv_decode_rows", 64)))
        if state.host_kv16 is not None and state.host_kv16_planes > 0:
            _get_refine_workspace(kv_cache.device, max_cap, h_eff, state.host_refine_max_k)
            if _refine_score_sieve_enabled():
                _get_refine_scores_workspace(
                    kv_cache.device,
                    min(_REFINE_SCORES_MAX_M, max_cap),
                    min(_REFINE_SCORES_MAX_W, state.topk_width),
                    h_eff,
                )
            if _refine_dedup_enabled() and state.host_slot_bytes > 0 and (state.host_slot_bytes & 15) == 0:
                _get_refine_dedup_workspace(kv_cache.device, state.host_slot_bytes, slot_id=0)
                if pipe_refine_enabled():
                    _get_refine_dedup_workspace(kv_cache.device, state.host_slot_bytes, slot_id=1)
            if async_host_write_enabled() or pipe_refine_enabled():
                _get_uva_async_state(kv_cache.device)
        if getattr(self, "qsa_dcp_sharded", False):
            _get_dcp_h8_buffers(kv_cache.device, max_cap)

        # Route direct `self.host_kv.write(...)` calls (e.g., `forward_kv_only`, `forward_last_rows`)
        # straight into our GPU NVFP4 cache, skipping host-RAM writes & D2H syncs.
        if hk is not None:

            def _bound_nvfp4_write(
                key: torch.Tensor, value: torch.Tensor, slots: torch.Tensor
            ) -> None:
                state.write(key, value, slots)

            hk.write = _bound_nvfp4_write  # type: ignore[method-assign]
            hk.sync_pending_d2h = lambda: None  # type: ignore[method-assign]

        if not _LOGGED_SUMMARY:
            _LOGGED_SUMMARY = True
            per_layer_mib = state.vram_bytes() / (1024.0 * 1024.0)
            extra_mib = state.extra_vram_bytes() / (1024.0 * 1024.0)
            if state.vllm_pool_backed:
                max_deq_toks = _prefill_dequant_max_tokens()
                mode_str = (
                    f"v1.6.0 device-pool ({state.gpu_blocks}x{state.block_size}="
                    f"{state.gpu_blocks * state.block_size} tok, 0.0 MiB extra KV VRAM, "
                    f"prefill_dequant_max_tokens={max_deq_toks} [{max_deq_toks // state.block_size} blks])"
                )
            elif state.direct_mode:
                mode_str = (
                    f"direct ({state.gpu_blocks}x{state.block_size}="
                    f"{state.gpu_blocks * state.block_size} tok)"
                )
            else:
                mode_str = (
                    f"pool ({state.gpu_blocks}/{state.num_phys_blocks} blks x {state.block_size} = "
                    f"{state.gpu_blocks * state.block_size} GPU tok + zero-copy pinned mirror)"
                )
            href_str = "off"
            if state.host_kv16 is not None and state.host_slot_bytes > 0:
                h_mib = state.host_kv16.numel() / (1024.0 * 1024.0)
                hk_n = _HOST_PREC_NAMES.get(state.host_k_prec, str(state.host_k_prec))
                hv_n = _HOST_PREC_NAMES.get(state.host_v_prec, str(state.host_v_prec))
                href_str = (
                    f"{state.host_refine_mode}"
                    f"[host={hk_n}/{hv_n}({state.host_slot_bytes}B/tok),"
                    f"eps={state.host_refine_eps:g},max_k={state.host_refine_max_k},"
                    f"{h_mib:.1f}MiB/L pinned,0B VRAM]"
                )
            log.info(
                "q4sfuse.qsa_nvfp4: enabled GPU-resident NVFP4 QSA KV (%s, %.1f MiB/layer "
                "[extra=%.1f MiB/layer], native H=%d/H=8; host_refine=%s; tap_layers=%s; "
                "indexer_chunk64=%s; uva_sm_split=%s[async_wr=%s,pipe_ref=%s,aux_sms=%d,aux_smem=%d])",
                mode_str,
                per_layer_mib,
                extra_mib,
                state.num_heads,
                href_str,
                sorted(_tap_layers_set()),
                chunk64_ok,
                uva_sm_split_enabled(),
                async_host_write_enabled(),
                pipe_refine_enabled(),
                qsa_aux_sms(),
                uva_aux_smem_bytes(),
            )

    def _nvfp4_run_qsa(
        self: Any,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        output_gate: torch.Tensor | None = None,
    ) -> None:
        state: Q4SNvFp4LayerState | None = getattr(self, "_q4s_nvfp4", None)
        if state is None:
            orig_run_qsa(
                self,
                hidden_states,
                positions,
                query,
                key,
                value,
                output,
                output_gate,
            )
            return

        if not self._qsa_kv_scales_finalized:
            raise RuntimeError(
                f"QSA E4M3 scales were not finalized for {self.layer_name}"
            )
        from vllm.forward_context import get_forward_context

        fc = get_forward_context()
        metadata = fc.attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            return
        main_metadata = metadata[self.layer_name]
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = int(main_metadata.num_actual_tokens)
        side_metadata = metadata[self.indexer.raw_key_cache.prefix]
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")

        from vllm.diagnostics import diagnostic_channel

        if diagnostic_channel("qsa_calibration").policy.directory:
            from vllm.models.qwen4_exp.nvidia.ops.qsa_kv_calibration import (
                observe_qsa_kv,
            )

            observe_qsa_kv(
                self.indexer.layer_id,
                key[:num_tokens],
                value[:num_tokens],
            )

        is_capturing = torch.cuda.is_current_stream_capturing()
        dcp_sharded = bool(getattr(self, "qsa_dcp_sharded", False))

        if not self.host_kv_enabled:
            dense_decode = False
            if (
                getattr(self, "_dense_short_context", False)
                and not self.indexer.skip_topk
                and not dcp_sharded
            ):
                descriptor = getattr(fc, "batch_descriptor", None)
                bucket = getattr(descriptor, "attention_context_bucket", None)
                if bucket is not None and bucket <= self.indexer.token_topk:
                    dense_decode = True
            dense_prefill = bool(
                not dense_decode
                and not self.indexer.skip_topk
                and not dcp_sharded
                and not is_capturing
                and num_tokens > 64
                and getattr(main_metadata, "max_seq_len", 0) > 0
                and main_metadata.max_seq_len <= self.indexer.token_topk
                and self.head_dim == 256
            )
            dense = dense_decode or dense_prefill
        else:
            dense_decode = bool(self._use_dense_short_context(num_tokens, side_metadata))
            dense_prefill = False
            if (
                not dense_decode
                and (os.environ.get("Q4S_NVFP4_DENSE_SHORT", "0") or "0").strip()
                not in ("0", "false", "no", "off")
                and not dcp_sharded
                and not self.indexer.skip_topk
            ):
                descriptor = getattr(fc, "batch_descriptor", None)
                bucket = getattr(descriptor, "attention_context_bucket", None)
                if bucket is not None and bucket <= self.indexer.token_topk:
                    dense_decode = True
                elif (
                    not is_capturing
                    and side_metadata.max_seq_len is not None
                    and side_metadata.max_seq_len <= self.indexer.token_topk
                ):
                    dense_decode = True
            dense = dense_decode

        # Launch SM-capped async Host-UVA slab write BEFORE `self.indexer(...)` so PCIe writes
        # overlap behind Indexer + GPU NVFP4 write + HMMA FlashAttn (prefill) or Stage-A NVFP4 attn
        # (decode/verify FULL CUDA graphs)! Always joined inside `try/finally` before exit.
        pending_host_ev: Any = None
        slot_slice: torch.Tensor | None = None
        pos_slice_cached: torch.Tensor | None = None
        if num_tokens > 0:
            slot_slice = main_metadata.slot_mapping[:num_tokens]
            if not slot_slice.is_contiguous():
                slot_slice = slot_slice.contiguous()
            if (
                async_host_write_enabled()
                and num_tokens >= async_host_write_min_tokens()
                and state.direct_mode
                and state.host_kv16 is not None
                and state.host_slot_bytes > 0
            ):
                if query.dim() == 2:
                    text_positions = positions[0] if positions.dim() == 2 else positions
                    pos_slice_cached = text_positions[:num_tokens]
                    if not pos_slice_cached.is_contiguous():
                        pos_slice_cached = pos_slice_cached.contiguous()
                    pending_host_ev = state.start_async_host_write_prep(
                        query[:num_tokens],
                        pos_slice_cached,
                        self.rotary_emb.cos_sin_cache,
                        self.k_norm.weight,
                        float(self.q_norm.variance_epsilon),
                        slot_slice,
                    )
                else:
                    pending_host_ev = state.start_async_host_write_kv(
                        key[:num_tokens],
                        value[:num_tokens],
                        slot_slice,
                    )
        state._pending_host_write_ev = pending_host_ev

        try:
            selected = self.indexer(
                hidden_states,
                positions,
                self.topk_indices_buffer[:num_tokens],
                select=not dense,
            )
            if selected.shape != (num_tokens, self.indexer.output_width):
                raise RuntimeError("QSA indexer returned an invalid selection shape")
            selected = _sm70_dump_qwen_layer_tensor(
                "qsa_selected_indices",
                self.indexer.layer_id,
                "qsa",
                selected,
            )
            if (
                not dense
                and num_tokens > 0
                and selected.data_ptr() != self.topk_indices_buffer.data_ptr()
            ):
                self.topk_indices_buffer[:num_tokens].copy_(selected)
            recorder = self._round_cost_selection
            if recorder is not None and not dense:
                recorder.capture(
                    selected,
                    side_metadata.token_to_req[:num_tokens],
                    side_metadata.logical_positions[:num_tokens],
                )

            # Capture zero-copy GPU metadata + per-layer top-k indices for DFly2-KV.
            tok_to_req = side_metadata.token_to_req[:num_tokens]
            log_pos = side_metadata.logical_positions[:num_tokens]
            state.record_step(
                selected,
                dense,
                main_metadata.block_table,
                side_metadata.seq_lens,
                tok_to_req,
                log_pos,
                num_tokens,
            )

            # Write KV straight into GPU NVFP4 cache (skipping Host-UVA write on main stream if already
            # running asynchronously on the SM-capped aux UVA stream!).
            skip_h = pending_host_ev is not None
            if num_tokens > 0:
                assert slot_slice is not None
                if query.dim() == 2:
                    # Fused raw-QKV decode/graph path: GemmaRMSNorm + NeoX RoPE + GPU NVFP4 write!
                    raw_qkv = query[:num_tokens]
                    prepared_q = raw_qkv.new_empty(
                        (num_tokens, self.num_heads, self.head_dim)
                    )
                    if pos_slice_cached is None:
                        text_positions = positions[0] if positions.dim() == 2 else positions
                        pos_slice_cached = text_positions[:num_tokens]
                        if not pos_slice_cached.is_contiguous():
                            pos_slice_cached = pos_slice_cached.contiguous()
                    state.prep_write(
                        raw_qkv,
                        pos_slice_cached,
                        self.rotary_emb.cos_sin_cache,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        float(self.q_norm.variance_epsilon),
                        prepared_q,
                        slot_slice,
                        block_table=main_metadata.block_table,
                        lengths=side_metadata.seq_lens,
                        skip_host_slab=skip_h,
                    )
                    query = prepared_q
                else:
                    state.write(
                        key[:num_tokens],
                        value[:num_tokens],
                        slot_slice,
                        block_table=main_metadata.block_table,
                        lengths=side_metadata.seq_lens,
                        skip_host_slab=skip_h,
                    )

            # Zero graph-padding tail rows; active rows are written completely below.
            if num_tokens == 0:
                output.zero_()
                return

            # v1.6.0 Device-KV HMMA Prefill Fast Path (`M > 64` & `max_query_len > 32`, eager):
            # Transiently dequantize the `U` unique referenced NVFP4 blocks (`~45-120 us` for 32K)
            # and invoke v1.6.0's native SM70 HMMA D=256 Page4 sparse or Flash-V100 dense causal prefill!
            # Guard on `max_query_len > 32` so multi-req decode (`B=9..16, M=65..128, max_q<=16`) stays
            # on native NVFP4 + HostRefine with ZERO `torch.unique` CPU syncs and ZERO 100-block dequant!
            max_deq_blks = _prefill_dequant_max_tokens() // state.block_size
            max_q_len = int(getattr(main_metadata, "max_query_len", 0) or 0)
            if (
                not self.host_kv_enabled
                and num_tokens > 64
                and (max_q_len == 0 or max_q_len > 32)
                and not is_capturing
                and max_deq_blks > 0
                and self.kv_cache_dtype in ("auto", "float16")
                and query.dtype == torch.float16
            ):
                bt_full = main_metadata.block_table
                seq_lens = side_metadata.seq_lens
                num_reqs = min(int(bt_full.shape[0]), int(seq_lens.shape[0]))
                max_sl = int(getattr(main_metadata, "max_seq_len", 0) or 0)
                n_cols = (
                    min(int(bt_full.shape[1]), (max_sl + state.block_size - 1) // state.block_size)
                    if max_sl > 0
                    else int(bt_full.shape[1])
                )
                if num_reqs > 0 and n_cols > 0:
                    uniq_blks: torch.Tensor | None = None
                    compact_bt: torch.Tensor | None = None
                    u_cnt = 0
                    if num_reqs == 1 and 1 <= n_cols <= max_deq_blks:
                        # Single-request fast path: blocks within one sequence are already distinct ->
                        # ZERO torch.unique, ZERO D2H sync, ZERO scatter!
                        uniq_blks = bt_full[0, :n_cols]
                        compact_bt = _get_arange_i32(bt_full.device, n_cols).unsqueeze(0)
                        u_cnt = n_cols
                    else:
                        # Cache `(uniq_blks, compact_bt, u_cnt)` on `fc` across all 10 QSA layers in
                        # this forward step (identical block_table & seq_lens -> 10x -> 1x torch.unique!).
                        step_key = (
                            int(bt_full.data_ptr()),
                            int(seq_lens.data_ptr()),
                            num_reqs,
                            n_cols,
                            max_sl,
                            state.gpu_blocks,
                            max_deq_blks,
                        )
                        step_cache = getattr(fc, "_q4s_qsa_uniq_blk_cache", None)
                        if step_cache is not None and step_cache[0] == step_key:
                            _, uniq_blks, compact_bt, u_cnt = step_cache
                        else:
                            bt_sub = bt_full[:num_reqs, :n_cols]
                            req_blks = (seq_lens[:num_reqs] + (state.block_size - 1)) // state.block_size
                            col_ids = _get_arange_i32(bt_sub.device, n_cols).unsqueeze(0)
                            valid_mask = (
                                (col_ids < req_blks.unsqueeze(1))
                                & (bt_sub >= 0)
                                & (bt_sub < state.gpu_blocks)
                            )
                            valid_vals = bt_sub[valid_mask]
                            if valid_vals.numel() > 0:
                                uniq_blks, inv = torch.unique(
                                    valid_vals, sorted=False, return_inverse=True
                                )
                                u_cnt = int(uniq_blks.numel())
                                if 1 <= u_cnt <= max_deq_blks:
                                    compact_bt = torch.zeros(
                                        (num_reqs, n_cols), dtype=torch.int32, device=bt_sub.device
                                    )
                                    compact_bt[valid_mask] = inv.to(torch.int32)
                                else:
                                    uniq_blks = None
                                    compact_bt = None
                            try:
                                fc._q4s_qsa_uniq_blk_cache = (step_key, uniq_blks, compact_bt, u_cnt)
                            except Exception:
                                pass

                    if uniq_blks is not None and compact_bt is not None and 1 <= u_cnt <= max_deq_blks:
                        tmp_kv = torch.empty(
                            (u_cnt, 2, state.block_size, 1, 256),
                            dtype=torch.float16,
                            device=query.device,
                        )
                        state.dequant_blocks_fp16(
                            uniq_blks if uniq_blks.dtype == torch.int32 else uniq_blks.to(torch.int32),
                            tmp_kv,
                        )
                        compact_meta = copy.copy(main_metadata)
                        compact_meta.block_table = compact_bt
                        self.impl.forward_qsa(
                            self,
                            query,
                            key,
                            value,
                            tmp_kv,
                            compact_meta,
                            output,
                            token_to_req=side_metadata.token_to_req,
                            output_gate=output_gate,
                            query_positions=side_metadata.logical_positions,
                            sequence_lengths=side_metadata.seq_lens,
                            dense_short_context=False,
                            dense_short_prefill=dense_prefill,
                        )
                        _sm70_dump_qwen_layer_tensor(
                            "qsa_core_out",
                            self.indexer.layer_id,
                            "qsa",
                            output[:num_tokens],
                        )
                        return

            if num_tokens < output.shape[0]:
                output[num_tokens:].zero_()

            state._step_dense = dense
            try:
                self.host_kv_forward(
                    query[:num_tokens],
                    selected,
                    main_metadata.block_table,
                    tok_to_req,
                    log_pos,
                    side_metadata.seq_lens,
                    output[:num_tokens],
                    output_gate[:num_tokens] if output_gate is not None else None,
                    metadata=main_metadata,
                )
            finally:
                state._step_dense = False

            _sm70_dump_qwen_layer_tensor(
                "qsa_core_out",
                self.indexer.layer_id,
                "qsa",
                output[:num_tokens],
            )
        finally:
            if state._pending_host_write_ev is not None:
                torch.cuda.current_stream(query.device).wait_event(state._pending_host_write_ev)
                state._pending_host_write_ev = None

    def _nvfp4_host_kv_forward(
        self: Any,
        query: torch.Tensor,
        indices: torch.Tensor,
        table: torch.Tensor,
        requests: torch.Tensor,
        positions: torch.Tensor,
        lengths: torch.Tensor,
        output: torch.Tensor,
        gate: torch.Tensor | None,
        metadata: Any = None,
    ) -> None:
        state: Q4SNvFp4LayerState | None = getattr(self, "_q4s_nvfp4", None)
        if state is None:
            orig_host_kv_forward(
                self,
                query,
                indices,
                table,
                requests,
                positions,
                lengths,
                output,
                gate,
                metadata=metadata,
            )
            return

        if query.shape[0] == 0:
            return

        dense = bool(getattr(state, "_step_dense", False))

        # Native DCP=2 path (H_q = 4 -> gathered H_q = 8, zero H4->H6 padding!)
        if getattr(self, "qsa_dcp_sharded", False):
            from vllm.distributed import get_dcp_group
            from vllm.models.qwen4_exp.nvidia.ops.qsa import _qsa_output_gate
            from vllm.models.qwen4_exp.nvidia.ops.qsa_dcp import (
                qsa_dcp_local_selection_width,
                qsa_localize_dcp_indices,
            )

            if gate is None:
                raise RuntimeError("Host QSA DCP requires its output gate")
            dcp_world_size = int(self.impl.dcp_world_size)
            dcp_rank = int(self.impl.dcp_rank)
            if metadata is not None:
                metadata._qsa_global_seq_lens = lengths
            m_q = int(query.shape[0])
            local_indices_buffer = self.dcp_local_indices_buffer
            local_idx_out = (
                local_indices_buffer[:m_q]
                if local_indices_buffer is not None and m_q <= local_indices_buffer.shape[0]
                else torch.empty(
                    (m_q, indices.shape[1]),
                    dtype=torch.int32,
                    device=indices.device,
                )
            )
            hk = getattr(self, "host_kv", None)
            local_w = (
                int(hk.width)
                if hk is not None
                else qsa_dcp_local_selection_width(
                    self.indexer.token_topk,
                    self.indexer.compress_ratio,
                    dcp_world_size,
                    self.cp_kv_cache_interleave_size,
                    int(indices.shape[1]),
                )
            )
            local_indices = qsa_localize_dcp_indices(
                indices,
                local_idx_out,
                dcp_world_size=dcp_world_size,
                dcp_rank=dcp_rank,
                interleave_size=self.cp_kv_cache_interleave_size,
                local_block_size=state.block_size,
            )[:, :local_w]
            local_positions, local_lengths = self._dcp_local_positions_and_lengths(
                positions,
                lengths,
                dcp_world_size,
                dcp_rank,
                self.cp_kv_cache_interleave_size,
            )
            group = get_dcp_group()
            gathered_query = group.all_gather(query.contiguous(), dim=1)
            h_gathered = int(gathered_query.shape[1])
            if h_gathered == 8:
                partial_output, partial_lse = _get_dcp_h8_buffers(query.device, m_q)
            else:
                partial_output = torch.empty(
                    (m_q, h_gathered, state.head_dim),
                    dtype=torch.float32,
                    device=query.device,
                )
                partial_lse = torch.empty(
                    (m_q, h_gathered),
                    dtype=torch.float32,
                    device=query.device,
                )

            state.attend(
                gathered_query,
                local_indices,
                table,
                requests,
                local_positions,
                local_lengths,
                partial_output,
                gate=None,
                lse=partial_lse,
                scale=float(self.scaling),
                dense_short_context=False,
                lse_base2=True,
            )
            merged = self.impl.dcp_combine(
                partial_output,
                partial_lse,
                group,
                is_lse_base_on_e=False,
            )
            output.copy_(merged)
            _qsa_output_gate(output, gate.view_as(output))
            return

        # Native DCP=1 path (H_q = 4 directly on GPU NVFP4 with fused sigmoid gate epilogue!)
        state.attend(
            query,
            None if dense else indices,
            table,
            requests,
            positions,
            lengths,
            output,
            gate=gate,
            lse=None,
            scale=float(self.scaling),
            dense_short_context=dense,
        )

    _nvfp4_get_kv_cache_spec._q4s_nvfp4_wrapped = True  # type: ignore[attr-defined]
    _nvfp4_do_kv_cache_update._q4s_nvfp4_wrapped = True  # type: ignore[attr-defined]
    _nvfp4_bind_kv_cache._q4s_nvfp4_wrapped = True  # type: ignore[attr-defined]
    _nvfp4_run_qsa._q4s_nvfp4_wrapped = True  # type: ignore[attr-defined]
    _nvfp4_host_kv_forward._q4s_nvfp4_wrapped = True  # type: ignore[attr-defined]

    Qwen4ExpQSAAttention.get_kv_cache_spec = _nvfp4_get_kv_cache_spec  # type: ignore[method-assign]
    Qwen4ExpQSAFlashAttentionImpl.do_kv_cache_update = _nvfp4_do_kv_cache_update  # type: ignore[method-assign]
    Qwen4ExpQSAAttention.bind_kv_cache = _nvfp4_bind_kv_cache  # type: ignore[method-assign]
    Qwen4ExpQSAAttention._run_qsa = _nvfp4_run_qsa  # type: ignore[method-assign]
    Qwen4ExpQSAAttention.host_kv_forward = _nvfp4_host_kv_forward  # type: ignore[method-assign]
    if host_refine_planes() > 0:
        _install_copy_blocks_hook()
    log.info(
        "q4sfuse.qsa_nvfp4: installed native GPU-resident NVFP4 QSA KV (v1.6.0 device-pool "
        "hs=148 u8 + transient HMMA prefill + H4/H8 decode; host_refine=%s; opt out with Q4S_NVFP4_KV=0; "
        "indexer_chunk64=%s)",
        host_refine_mode(),
        chunk64_ok,
    )


# =============================================================================
# Standalone Verification & Parity Unit Test Suite (callable on GPU 0)
# =============================================================================


def _ref_sparse_attention_fp32(
    q_fp16: torch.Tensor,
    k_all_fp32: torch.Tensor,
    v_all_fp32: torch.Tensor,
    indices: torch.Tensor | None,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    scale: float,
    *,
    gate_fp16: torch.Tensor | None = None,
    dense_short_context: bool = False,
    lse_base2: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch FP32 reference for sparse/dense QSA attention with sigmoid gate & LSE."""
    m, h_q, d = q_fp16.shape
    device = q_fp16.device
    out = torch.zeros((m, h_q, d), dtype=torch.float32, device=device)
    lse = torch.full((m, h_q), float("-inf"), dtype=torch.float32, device=device)
    q_f = q_fp16.float()
    g_f = gate_fp16.view(m, h_q, d).float() if gate_fp16 is not None else None

    for row in range(m):
        req = int(token_to_req[row].item())
        pos = int(positions[row].item())
        if req < 0 or req >= lengths.numel() or pos < 0:
            continue
        sl = int(lengths[req].item())
        max_tok = min(sl - 1, pos)
        if max_tok < 0:
            continue
        if dense_short_context:
            toks = torch.arange(0, max_tok + 1, dtype=torch.long, device=device)
        else:
            assert indices is not None
            raw_idx = indices[row].long()
            toks = raw_idx[(raw_idx >= 0) & (raw_idx <= max_tok)]
        if toks.numel() == 0:
            continue
        # k_all_fp32 / v_all_fp32: [num_reqs, max_len, D]
        k_sel = k_all_fp32[req, toks]  # [N_sel, D]
        v_sel = v_all_fp32[req, toks]  # [N_sel, D]
        logits = torch.matmul(q_f[row], k_sel.t()) * scale  # [H_q, N_sel]
        row_lse_e = torch.logsumexp(logits, dim=-1)  # [H_q]
        lse[row] = row_lse_e / math.log(2.0) if lse_base2 else row_lse_e
        probs = torch.softmax(logits, dim=-1)  # [H_q, N_sel]
        o_row = torch.matmul(probs, v_sel)  # [H_q, D]
        if g_f is not None:
            o_row = o_row.half().float() * torch.sigmoid(g_f[row])
        out[row] = o_row
    return out, lse


def _sqnr_and_cos(ref: torch.Tensor, approx: torch.Tensor) -> tuple[float, float]:
    r = ref.float().reshape(-1)
    a = approx.float().reshape(-1)
    sig_pow = float(torch.mean(r * r).item())
    err_pow = float(torch.mean((r - a) ** 2).item())
    sqnr_db = 10.0 * math.log10(sig_pow / max(err_pow, 1e-30))
    cos = float(torch.nn.functional.cosine_similarity(r.unsqueeze(0), a.unsqueeze(0)).item())
    return sqnr_db, cos


def verify_parity_unit_test(
    device: str | torch.device = "cuda:0",
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full NVFP4 SQNR, prep_write, sparse/dense attention, Pool Mode, and CUDA-graph tests.

    Tests:
      1. NVFP4 quantization round-trip SQNR & cosine similarity (> 0.995) on heavy-tailed K/V,
         extreme dynamic ranges (`1e-4`..`1e3`), and padded `slot = -1` rows.
      2. Fused `q4s_nvfp4_prep_write` vs PyTorch GemmaRMSNorm + NeoX RoPE (rotary_dim=64) + kv_write.
      3. Sparse & dense QSA attention parity vs PyTorch FP32 reference across:
         `M in {1, 4, 8, 16, 32, 64, 256}` and `L in {128, 4096, 20000}`,
         both `H_q = 4` (with strided fused sigmoid gate) and `H_q = 8` (DCP=2 FP32 out + base-2 LSE),
         including `-1` index padding, causal masking, and `pos = -1` padded rows.
      4. Pool Mode eviction, zero-copy pinned host fallback, and GPU block promotion coherence.
      5. CUDA-graph capture and replay bit-exactness (`M = 8`, Direct Mode & Pool Mode).
    """
    dev = torch.device(device)
    ext = nvfp4_ext()
    torch.manual_seed(42)
    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. NVFP4 Quantization Round-Trip SQNR & Cosine Similarity
    # ------------------------------------------------------------------
    n_tok = 4096
    block_size = 512
    num_blocks = n_tok // block_size
    kv_nvfp4 = torch.empty((num_blocks, 2, block_size, 144), dtype=torch.uint8, device=dev)
    kv_gscale = torch.ones((num_blocks, block_size, 2), dtype=torch.float32, device=dev)

    # Realistic post-RMSNorm K (with outliers) and heavy-tailed V + extreme scales.
    k_orig = torch.randn((n_tok, 1, 256), dtype=torch.float16, device=dev) * 1.5
    v_orig = torch.randn((n_tok, 1, 256), dtype=torch.float16, device=dev) * 2.5
    # Inject outliers on random channels (like Q4S attention sinks / outlier channels).
    k_orig[:, :, 0] *= 8.0
    v_orig[:, :, 7] *= 15.0
    # Extreme dynamic range tokens (small & huge magnitudes).
    k_orig[0] = torch.randn((1, 256), dtype=torch.float16, device=dev) * 1e-3
    v_orig[0] = torch.randn((1, 256), dtype=torch.float16, device=dev) * 500.0
    k_orig[1].zero_()
    v_orig[1].zero_()

    slots = torch.arange(n_tok, dtype=torch.int64, device=dev)
    # Verify slot = -1 is skipped cleanly.
    slots_with_pad = torch.cat([slots, torch.tensor([-1, -1], dtype=torch.int64, device=dev)])
    k_pad = torch.cat([k_orig, torch.ones((2, 1, 256), dtype=torch.float16, device=dev)], dim=0)
    v_pad = torch.cat([v_orig, torch.ones((2, 1, 256), dtype=torch.float16, device=dev)], dim=0)
    ext.q4s_nvfp4_kv_write(k_pad, v_pad, slots_with_pad, kv_nvfp4, kv_gscale)

    k_deq = torch.empty((n_tok, 256), dtype=torch.float16, device=dev)
    v_deq = torch.empty((n_tok, 256), dtype=torch.float16, device=dev)
    ext.q4s_nvfp4_dequant_slots_fp16(slots, kv_nvfp4, kv_gscale, k_deq, v_deq)

    k_sqnr, k_cos = _sqnr_and_cos(k_orig[:, 0], k_deq)
    v_sqnr, v_cos = _sqnr_and_cos(v_orig[:, 0], v_deq)
    assert k_cos > 0.995, f"NVFP4 K cosine similarity {k_cos:.6f} <= 0.995"
    assert v_cos > 0.995, f"NVFP4 V cosine similarity {v_cos:.6f} <= 0.995"
    assert torch.all(k_deq[1] == 0) and torch.all(v_deq[1] == 0), "Zero vector did not round-trip to 0"
    results["quant"] = {
        "k_sqnr_db": round(k_sqnr, 3),
        "k_cos": round(k_cos, 6),
        "v_sqnr_db": round(v_sqnr, 3),
        "v_cos": round(v_cos, 6),
    }
    if verbose:
        log.info(
            "verify_parity[quant]: K SQNR=%.2f dB cos=%.6f | V SQNR=%.2f dB cos=%.6f",
            k_sqnr,
            k_cos,
            v_sqnr,
            v_cos,
        )

    # ------------------------------------------------------------------
    # 2. Fused q4s_nvfp4_prep_write Parity vs PyTorch GemmaRMSNorm + NeoX RoPE
    # ------------------------------------------------------------------
    m_prep = 16
    h_q = 4
    rotary_dim = 64
    raw_qkv = torch.randn((m_prep, (h_q + 1) * 512), dtype=torch.float16, device=dev)
    q_w = torch.randn((256,), dtype=torch.float16, device=dev) * 0.2
    k_w = torch.randn((256,), dtype=torch.float16, device=dev) * 0.2
    pos_prep = torch.randint(0, 1024, (m_prep,), dtype=torch.int64, device=dev)
    theta = torch.arange(0, rotary_dim // 2, device=dev, dtype=torch.float32)
    inv_freq = 1.0 / (10000000.0 ** (2.0 * theta / rotary_dim))
    freqs = torch.outer(torch.arange(1024, device=dev, dtype=torch.float32), inv_freq)
    cos_sin_f32 = torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()
    slots_prep = torch.arange(m_prep, dtype=torch.int64, device=dev)

    # PyTorch reference
    q_gate = raw_qkv[:, : h_q * 512].view(m_prep, h_q, 2, 256)
    q_raw = q_gate[:, :, 0, :].float()
    k_raw = raw_qkv[:, h_q * 512 : h_q * 512 + 256].float()
    v_raw = raw_qkv[:, h_q * 512 + 256 : h_q * 512 + 512]

    def _gemma_rms(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (x * inv * (1.0 + w.float())).half().float()

    def _neox_rope(x: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
        hr = cs.shape[1] // 2
        c = cs[pos, :hr]
        s = cs[pos, hr:]
        if x.ndim == 3:
            c = c.unsqueeze(1)
            s = s.unsqueeze(1)
        x1 = x[..., :hr]
        x2 = x[..., hr : 2 * hr]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., 2 * hr :]], dim=-1).half()

    q_ref = _neox_rope(_gemma_rms(q_raw, q_w), pos_prep, cos_sin_f32)
    k_ref = _neox_rope(_gemma_rms(k_raw, k_w), pos_prep, cos_sin_f32).unsqueeze(1)

    kv_nv_ref = torch.empty((1, 2, 64, 144), dtype=torch.uint8, device=dev)
    kv_gs_ref = torch.ones((1, 64, 2), dtype=torch.float32, device=dev)
    ext.q4s_nvfp4_kv_write(k_ref, v_raw.unsqueeze(1), slots_prep, kv_nv_ref, kv_gs_ref)

    kv_nv_fused = torch.empty_like(kv_nv_ref)
    kv_gs_fused = torch.ones_like(kv_gs_ref)
    q_fused = torch.empty((m_prep, h_q, 256), dtype=torch.float16, device=dev)
    ext.q4s_nvfp4_prep_write(
        raw_qkv,
        pos_prep,
        cos_sin_f32,
        q_w,
        k_w,
        1e-6,
        q_fused,
        slots_prep,
        kv_nv_fused,
        kv_gs_fused,
    )
    q_max_err = float((q_fused.float() - q_ref.float()).abs().max().item())
    assert q_max_err < 3e-3, f"prep_write Q max abs err {q_max_err:.6f} >= 3e-3"
    # Dequantized K/V from prep_write vs reference kv_write
    kd1 = torch.empty((m_prep, 256), dtype=torch.float16, device=dev)
    vd1 = torch.empty((m_prep, 256), dtype=torch.float16, device=dev)
    kd2 = torch.empty((m_prep, 256), dtype=torch.float16, device=dev)
    vd2 = torch.empty((m_prep, 256), dtype=torch.float16, device=dev)
    ext.q4s_nvfp4_dequant_slots_fp16(slots_prep, kv_nv_ref, kv_gs_ref, kd1, vd1)
    ext.q4s_nvfp4_dequant_slots_fp16(slots_prep, kv_nv_fused, kv_gs_fused, kd2, vd2)
    assert torch.equal(vd1, vd2), "prep_write V did not bit-match kv_write"
    _, k_prep_cos = _sqnr_and_cos(kd1, kd2)
    assert k_prep_cos > 0.9999, f"prep_write K cosine {k_prep_cos:.6f} <= 0.9999"
    results["prep_write"] = {"q_max_err": round(q_max_err, 6), "k_cos": round(k_prep_cos, 6)}

    # ------------------------------------------------------------------
    # 3. Sparse & Dense Attention Parity across M in {1,4,8,16,32,64,256} x L in {128,4096,20000}
    # ------------------------------------------------------------------
    page_size = 1024
    max_L = 20000
    n_blks_max = (max_L + page_size - 1) // page_size  # 20 blocks
    # Allocate shuffled physical block mapping to test non-contiguous block_table!
    perm_blks = torch.randperm(n_blks_max, dtype=torch.int32, device=dev)
    kv_nv_attn = torch.empty((n_blks_max, 2, page_size, 144), dtype=torch.uint8, device=dev)
    kv_gs_attn = torch.ones((n_blks_max, page_size, 2), dtype=torch.float32, device=dev)

    k_full = torch.randn((1, max_L, 256), dtype=torch.float16, device=dev) * 0.8
    v_full = torch.randn((1, max_L, 256), dtype=torch.float16, device=dev) * 0.8
    # Map logical token t -> physical slot perm_blks[t // page_size] * page_size + (t % page_size)
    t_all = torch.arange(max_L, dtype=torch.int64, device=dev)
    phys_slots_all = perm_blks[t_all // page_size].to(torch.int64) * page_size + (t_all % page_size)
    ext.q4s_nvfp4_kv_write(k_full[0].unsqueeze(1), v_full[0].unsqueeze(1), phys_slots_all, kv_nv_attn, kv_gs_attn)

    # Dequantize all stored KV tokens once to build exact quantized-KV FP32 reference!
    k_deq_all = torch.empty((max_L, 256), dtype=torch.float16, device=dev)
    v_deq_all = torch.empty((max_L, 256), dtype=torch.float16, device=dev)
    ext.q4s_nvfp4_dequant_slots_fp16(phys_slots_all, kv_nv_attn, kv_gs_attn, k_deq_all, v_deq_all)
    k_deq_ref = k_deq_all.unsqueeze(0).float()
    v_deq_ref = v_deq_all.unsqueeze(0).float()
    k_unq_ref = k_full.float()
    v_unq_ref = v_full.float()

    part_o, part_ml = _get_split_workspace(dev)
    scale = 1.0 / math.sqrt(256.0)
    attn_cases: list[dict[str, Any]] = []

    for L in (128, 4096, 20000):
        nb_L = (L + page_size - 1) // page_size
        bt = perm_blks[:nb_L].unsqueeze(0).contiguous()  # [1, nb_L]
        lengths = torch.tensor([L], dtype=torch.int32, device=dev)
        W = 2051

        for M in (1, 4, 8, 16, 32, 64, 256):
            # Test H=4 (with strided gate!) on all (M, L), plus H=8 (DCP=2 FP32 out + LSE) on M in {1, 8, 64}.
            head_configs = [(4, True, False)]
            if M in (1, 8, 64):
                head_configs.append((8, False, True))

            for H_q, use_gate, use_lse in head_configs:
                q_t = torch.randn((M, H_q, 256), dtype=torch.float16, device=dev) * 0.5
                # Strided gate view just like Q4S raw_qkv `q_gate[..., 256:]`!
                gate_t = None
                if use_gate:
                    qkv_dummy = torch.randn((M, (H_q + 1) * 512), dtype=torch.float16, device=dev)
                    gate_t = qkv_dummy[:, : H_q * 512].view(M, H_q, 2, 256)[:, :, 1, :]
                tok_to_req = torch.zeros((M,), dtype=torch.int32, device=dev)
                # Spread query positions near L-1, with last row padded pos=-1 when M >= 8 to test masking!
                pos = torch.clamp(
                    torch.arange(L - M, L, dtype=torch.int64, device=dev), min=0, max=L - 1
                )
                if M >= 8:
                    pos[-1] = -1

                # Build realistic QSA 4-token-block indices with valid tokens, causal-overflow tokens, and -1 tail.
                if L <= 2048:
                    # Include all 0..L-1 followed by -1 padding.
                    base_idx = torch.full((W,), -1, dtype=torch.int32, device=dev)
                    base_idx[:L] = torch.arange(L, dtype=torch.int32, device=dev)
                    indices = base_idx.unsqueeze(0).expand(M, W).contiguous()
                else:
                    n_groups = L // 4
                    blk_sel = torch.randint(0, n_groups, (M, 512), dtype=torch.int32, device=dev)
                    expanded = (blk_sel.unsqueeze(-1) * 4 + torch.arange(4, dtype=torch.int32, device=dev)).reshape(M, 2048)
                    tail = torch.full((M, 3), -1, dtype=torch.int32, device=dev)
                    indices = torch.cat([expanded, tail], dim=-1).contiguous()

                out_dtype = torch.float32 if use_lse else torch.float16
                out_gpu = torch.empty((M, H_q, 256), dtype=out_dtype, device=dev)
                lse_gpu = torch.empty((M, H_q), dtype=torch.float32, device=dev) if use_lse else None

                ext.q4s_nvfp4_qsa_attn(
                    q_t,
                    indices,
                    bt,
                    tok_to_req,
                    pos,
                    lengths,
                    kv_nv_attn,
                    kv_gs_attn,
                    out_gpu,
                    gate_t,
                    lse_gpu,
                    scale,
                    False,
                    True,
                    part_o,
                    part_ml,
                )

                # Reference on exact quantized KV (tests kernel arithmetic & masking!)
                ref_q_out, ref_q_lse = _ref_sparse_attention_fp32(
                    q_t,
                    k_deq_ref,
                    v_deq_ref,
                    indices,
                    pos,
                    lengths,
                    tok_to_req,
                    scale,
                    gate_fp16=gate_t,
                    dense_short_context=False,
                    lse_base2=True,
                )
                max_err_q = float((out_gpu.float() - ref_q_out).abs().max().item())
                assert max_err_q < 5e-3, (
                    f"Sparse attn kernel mismatch at M={M}, L={L}, H={H_q}: max_err={max_err_q:.6f}"
                )
                if use_lse and lse_gpu is not None:
                    valid_lse = torch.isfinite(ref_q_lse)
                    lse_err = float((lse_gpu[valid_lse] - ref_q_lse[valid_lse]).abs().max().item())
                    assert lse_err < 1e-3, f"LSE mismatch at M={M}, L={L}, H={H_q}: err={lse_err:.6f}"
                    assert torch.all(torch.isneginf(lse_gpu[~valid_lse])), "Empty row LSE must be -inf"

                # Reference on unquantized FP32 KV (end-to-end NVFP4 attention cosine similarity!)
                ref_unq_out, _ = _ref_sparse_attention_fp32(
                    q_t,
                    k_unq_ref,
                    v_unq_ref,
                    indices,
                    pos,
                    lengths,
                    tok_to_req,
                    scale,
                    gate_fp16=gate_t,
                    dense_short_context=False,
                    lse_base2=True,
                )
                active_rows = pos >= 0
                _, cos_e2e = _sqnr_and_cos(ref_unq_out[active_rows], out_gpu.float()[active_rows])
                assert cos_e2e > 0.990, (
                    f"End-to-end NVFP4 attn cos={cos_e2e:.6f} <= 0.990 at M={M}, L={L}, H={H_q}"
                )
                attn_cases.append(
                    {
                        "M": M,
                        "L": L,
                        "H": H_q,
                        "mode": "sparse",
                        "max_err_vs_deq_fp32": round(max_err_q, 6),
                        "cos_vs_fp32_kv": round(cos_e2e, 6),
                    }
                )

                # Also verify Dense Short-Context Mode on L == 128!
                if L == 128 and H_q == 4:
                    out_dense = torch.empty((M, H_q, 256), dtype=torch.float16, device=dev)
                    ext.q4s_nvfp4_qsa_attn(
                        q_t,
                        None,
                        bt,
                        tok_to_req,
                        pos,
                        lengths,
                        kv_nv_attn,
                        kv_gs_attn,
                        out_dense,
                        gate_t,
                        None,
                        scale,
                        True,
                        True,
                        part_o,
                        part_ml,
                    )
                    dense_diff = float((out_dense.float() - out_gpu.float()).abs().max().item())
                    assert dense_diff < 2e-3, f"Dense vs sparse diff {dense_diff:.6f} at M={M}, L=128"

    results["attn_cases_passed"] = len(attn_cases)
    results["attn_worst_kernel_err"] = max(c["max_err_vs_deq_fp32"] for c in attn_cases)
    results["attn_min_e2e_cos"] = min(c["cos_vs_fp32_kv"] for c in attn_cases)

    # ------------------------------------------------------------------
    # 4. Gather Helper Parity + Pool Mode (Eviction / Host Fallback / Promotion) + CUDA Graph Replay
    # ------------------------------------------------------------------
    # Pool Mode: 8 physical blocks, only 3 GPU blocks -> forces eviction + host fallback + promotion!
    p_phys, p_gpu, p_bs = 8, 3, 256
    p_gpu_nv = torch.empty((p_gpu, 2, p_bs, 144), dtype=torch.uint8, device=dev)
    p_gpu_gs = torch.ones((p_gpu, p_bs, 2), dtype=torch.float32, device=dev)
    p_host_nv = torch.empty((p_phys, 2, p_bs, 144), dtype=torch.uint8, device=dev)
    p_host_gs = torch.ones((p_phys, p_bs, 2), dtype=torch.float32, device=dev)
    p_map = torch.full((p_phys,), -1, dtype=torch.int32, device=dev)
    p_g2p = torch.full((p_gpu,), -1, dtype=torch.int32, device=dev)
    p_ep = torch.zeros((p_gpu,), dtype=torch.int32, device=dev)
    p_clk = torch.zeros((2,), dtype=torch.int32, device=dev)
    p_q = torch.zeros((2 * p_gpu + 1,), dtype=torch.int32, device=dev)

    pool_state = Q4SNvFp4LayerState(
        layer_id=39,
        layer_name="test_pool",
        num_heads=4,
        head_dim=256,
        block_size=p_bs,
        num_phys_blocks=p_phys,
        gpu_blocks=p_gpu,
        direct_mode=False,
        topk_width=2048,
        kv_nvfp4=p_gpu_nv,
        kv_gscale=p_gpu_gs,
        phys_to_gpu=p_map,
        gpu_to_phys=p_g2p,
        gpu_epoch=p_ep,
        clock_epoch=p_clk,
        promote_queue=p_q,
        host_nvfp4=p_host_nv,
        host_gscale=p_host_gs,
    )
    k_pool = torch.randn((p_phys * p_bs, 1, 256), dtype=torch.float16, device=dev)
    v_pool = torch.randn((p_phys * p_bs, 1, 256), dtype=torch.float16, device=dev)
    # Write 1 block at a time to force multiple CLOCK evictions across 8 phys blocks into 3 GPU slots!
    for b in range(p_phys):
        s_b = torch.arange(b * p_bs, (b + 1) * p_bs, dtype=torch.int64, device=dev)
        pool_state.write(k_pool[s_b], v_pool[s_b], s_b)

    # Attend across ALL 8 physical blocks simultaneously (5 blocks read from host mirror, 3 from GPU!).
    bt_pool = torch.arange(p_phys, dtype=torch.int32, device=dev).unsqueeze(0)
    len_pool = torch.tensor([p_phys * p_bs], dtype=torch.int32, device=dev)
    q_pool = torch.randn((8, 4, 256), dtype=torch.float16, device=dev) * 0.5
    pos_pool = torch.full((8,), p_phys * p_bs - 1, dtype=torch.int64, device=dev)
    req_pool = torch.zeros((8,), dtype=torch.int32, device=dev)
    idx_pool = torch.arange(p_phys * p_bs, dtype=torch.int32, device=dev).unsqueeze(0).expand(8, -1).contiguous()
    out_pool_eager = torch.empty((8, 4, 256), dtype=torch.float16, device=dev)
    pool_state.attend(q_pool, idx_pool, bt_pool, req_pool, pos_pool, len_pool, out_pool_eager)

    # Compare against gathered FP16 KV from Pool Mode!
    gk, gv = pool_state.gather_kv_fp16(idx_pool[:1], bt_pool, req_pool[:1], pos_pool[:1], len_pool)
    ref_pool, _ = _ref_sparse_attention_fp32(
        q_pool,
        gk.float(),
        gv.float(),
        idx_pool,
        pos_pool,
        len_pool,
        req_pool,
        scale,
    )
    pool_err = float((out_pool_eager.float() - ref_pool).abs().max().item())
    assert pool_err < 5e-3, f"Pool Mode eviction+fallback attn err {pool_err:.6f} >= 5e-3"

    # CUDA-graph capture & replay test (M = 8, Pool Mode: ensure_blocks + kv_write + attend)!
    slots_cg = torch.arange(p_phys * p_bs - 8, p_phys * p_bs, dtype=torch.int64, device=dev)
    out_pool_graph = torch.empty_like(out_pool_eager)
    s_cap = torch.cuda.Stream(device=dev)
    s_cap.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s_cap):
        # Warmup before capture
        pool_state.write(
            k_pool[slots_cg], v_pool[slots_cg], slots_cg, block_table=bt_pool, lengths=len_pool
        )
        pool_state.attend(q_pool, idx_pool, bt_pool, req_pool, pos_pool, len_pool, out_pool_graph)
    torch.cuda.current_stream(dev).wait_stream(s_cap)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pool_state.write(
            k_pool[slots_cg], v_pool[slots_cg], slots_cg, block_table=bt_pool, lengths=len_pool
        )
        pool_state.attend(q_pool, idx_pool, bt_pool, req_pool, pos_pool, len_pool, out_pool_graph)
    out_pool_graph.zero_()
    g.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(out_pool_eager, out_pool_graph), "CUDA-graph replay did not bit-match eager!"

    results["pool_mode_max_err"] = round(pool_err, 6)
    results["cuda_graph_bit_exact"] = True
    results["passed"] = True
    if verbose:
        log.info(
            "verify_parity[ALL PASS]: %d attn cases (worst_kernel_err=%.6f, min_e2e_cos=%.6f), "
            "pool_err=%.6f, cuda_graph_bit_exact=True",
            results["attn_cases_passed"],
            results["attn_worst_kernel_err"],
            results["attn_min_e2e_cos"],
            results["pool_mode_max_err"],
        )
    return results
