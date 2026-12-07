"""Volta (sm_70) Q8_0 dense linear & lm_head engine for Qwen4-35B-A3B-GGUF (Q4S).

Replaces 1Cat-vLLM v1.6.0's uncalibrated K=2048 GGUF Q8_0 fallback paths on Q4S
(`Q8_0`, `UD-Q6_K_XL`, `UD-Q8_K_XL`) with lossless 16-byte aligned split-plane storage
(`q_i8 [N, K]` int8 + `d_f16 [N, K/32]` fp16 = exact 34 B / 32 weights, 0 extra VRAM)
and zero-register-spill Volta CUDA kernels (`csrc/q4s_q8_0_dense.cu`):

  - Regime A (Decode / Small Batch): warp-coalesced 128-bit `Q8_0` GEMV with FP32
    accumulation, specialized for wide-N (`lm_head [62080, 2048]`, `in_proj_qkvz`,
    `qkv_proj`, `out_proj`, `o_proj`), small-N coop split-K (`shared_expert.gate_up_proj`),
    and small-K (`shared_expert.down_proj [2048, 128]`).
  - Regime B (Medium Batch / Spec-Verify): direct 1-pass `Q8_0` -> Volta `HMMA.884`
    (`mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`) GEMM with zero HBM dequant
    intermediate and 0-way bank-conflict XOR-swizzled static SMEM.
  - Regime C (Prefill): coalesced split-plane `Q8_0` -> FP16 dequant into a reusable
    16 MiB per-device scratch buffer (chunked along N for wide `lm_head`) + cuBLAS HGEMM.

Layout handling:
  - Restores `GGUFHeadTilingLayout` (e.g. Q4S `linear_attn.out_proj`:
    `GGUFHeadTilingLayout(heads_per_group=2, head_dim=128)`) directly onto `(q_i8, d_f16)`
    at weight-load time when `head_dim % 32 == 0`, eliminating runtime input transposition.
    Falls back to `self.layout.input_to_gguf(x)` in `apply()` for any other layout.

Controls:
  - `Q4S_GGUF_DENSE`: `"1"` (default ON) or `"0"` (opt-out).
  - `Q4S_GGUF_DENSE_REBUILD`: `"1"` forces JIT rebuild of `q4s_q8_0_dense_sm70`.
  - `Q4S_GGUF_DENSE_EXT_DIR`: custom build directory for compiled extension.

Safety invariants:
  - Zero edits to `1Cat-vLLM` site-packages.
  - Strictly gated to Q4S (`Qwen4Exp*`/`Qwen4Moe*` with `hidden_size == 2048`, FP16, `sm_70`),
    leaving Flash-Next (`H=2560`), Q27, Inkling-2-Mini, and all non-Q4S models untouched.
  - Never modifies `GGUFEmbeddingMethod` (`embed_tokens`); handles `ParallelLMHead`
    (`GGUFLMHeadMethod`) cleanly while exposing `lm_head._q4s_q8_0_q` / `lm_head._q4s_q8_0_d`
    and `dequant_q8_0_rows_fp16` / `dequant_q8_0_raw_to_fp16` helpers for `dfly2.py`.
"""

from __future__ import annotations

import fcntl
import importlib.util
import logging
import os
from pathlib import Path
from typing import Any

import torch
from torch.nn.parameter import Parameter

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.gguf_dense")
except Exception:
    log = logging.getLogger("q4sfuse.gguf_dense")

_Q8_0_TYPE = 8
_Q8_0_BLOCK_ELEMS = 32
_Q8_0_BLOCK_BYTES = 34

# Default 16 MiB per-device reusable FP16 scratch (8,388,608 fp16 = 4096 x 2048).
_DEFAULT_SCRATCH_ELEMS = 4096 * 2048

# Empirically calibrated regime thresholds on V100-SXM2 (1053 MHz HBM2); env-overridable.
_GEMV_MAX_M = int(os.environ.get("Q4S_GGUF_Q8_GEMV_MAX_M", "4"))
_GEMV_MAX_M_SMALL_N = int(os.environ.get("Q4S_GGUF_Q8_GEMV_MAX_M_SMALL_N", "8"))
_HMMA_MAX_M = int(os.environ.get("Q4S_GGUF_Q8_HMMA_MAX_M", "256"))
_HMMA_MAX_M_LM_HEAD = int(os.environ.get("Q4S_GGUF_Q8_HMMA_MAX_M_LM_HEAD", "320"))
_HMMA_MAX_M_SMALL_N = int(os.environ.get("Q4S_GGUF_Q8_HMMA_MAX_M_SMALL_N", "768"))
_HMMA_MAX_M_SMALL_K = int(os.environ.get("Q4S_GGUF_Q8_HMMA_MAX_M_SMALL_K", "1024"))

_DENY_PREFIX_SUBSTRS = ("visual.", "mtp.", "embed_tokens")

_INSTALLED = False
_OPS_REGISTERED = False
_EXT: Any = None
_SCRATCH_WS: dict[torch.device, torch.Tensor] = {}


def gguf_dense_enabled() -> bool:
    return (os.environ.get("Q4S_GGUF_DENSE", "1") or "1").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _ensure_cuda_in_path() -> None:
    if os.environ.get("CUDA_HOME"):
        return
    for cand in ("/usr/local/cuda-12.9", "/usr/local/cuda-12", "/usr/local/cuda"):
        if (Path(cand) / "bin" / "nvcc").exists():
            os.environ["CUDA_HOME"] = cand
            path = os.environ.get("PATH", "")
            bin_dir = str(Path(cand) / "bin")
            if bin_dir not in path.split(os.pathsep):
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{path}" if path else bin_dir
            return


def _ext_dir() -> Path:
    env_dir = os.environ.get("Q4S_GGUF_DENSE_EXT_DIR")
    p = Path(env_dir) if env_dir else Path(__file__).resolve().parent / "_ext"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_so(ext_name: str, so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_q4s_q8_0_ext(
    *,
    verbose: bool = False,
    force_rebuild: bool = False,
    extra_cuda_cflags: list[str] | None = None,
) -> Any:
    """JIT-compile/load `q4s_q8_0_dense_sm70` safely across TP4 ranks."""
    global _EXT
    if _EXT is not None and not force_rebuild:
        return _EXT

    pkg_dir = Path(__file__).resolve().parent
    src = pkg_dir / "csrc" / "q4s_q8_0_dense.cu"
    build_dir = _ext_dir() / "q4s_q8_0_dense"
    build_dir.mkdir(parents=True, exist_ok=True)
    ext_name = "q4s_q8_0_dense_sm70"
    so_path = build_dir / f"{ext_name}.so"
    rebuild = force_rebuild or os.environ.get("Q4S_GGUF_DENSE_REBUILD") == "1"

    if not rebuild and so_path.exists() and so_path.stat().st_mtime >= src.stat().st_mtime:
        _EXT = _load_so(ext_name, so_path)
        return _EXT

    lock_path = build_dir / ".build.lock"
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if (
                not rebuild
                and so_path.exists()
                and so_path.stat().st_mtime >= src.stat().st_mtime
            ):
                _EXT = _load_so(ext_name, so_path)
            else:
                from torch.utils.cpp_extension import load as load_cpp_ext

                _ensure_cuda_in_path()
                os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
                cflags = [
                    "-O3",
                    "-std=c++17",
                    "-gencode=arch=compute_70,code=sm_70",
                    "--use_fast_math",
                ]
                if extra_cuda_cflags:
                    cflags.extend(extra_cuda_cflags)
                _EXT = load_cpp_ext(
                    name=ext_name,
                    sources=[str(src)],
                    build_directory=str(build_dir),
                    extra_cuda_cflags=cflags,
                    verbose=verbose,
                )
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
    return _EXT


def preallocate_workspace(
    device: torch.device,
    elems: int = _DEFAULT_SCRATCH_ELEMS,
) -> torch.Tensor:
    """Pre-allocate persistent per-device FP16 scratch buffer for Regime C prefill."""
    ws = _SCRATCH_WS.get(device)
    if ws is None or ws.numel() < elems:
        ws = torch.empty(elems, dtype=torch.float16, device=device)
        _SCRATCH_WS[device] = ws
    return ws


def _get_scratch_ws(device: torch.device, min_elems: int = _DEFAULT_SCRATCH_ELEMS) -> torch.Tensor:
    ws = _SCRATCH_WS.get(device)
    if ws is None or ws.numel() < min_elems:
        alloc = max(min_elems, _DEFAULT_SCRATCH_ELEMS)
        new_ws = torch.empty(alloc, dtype=torch.float16, device=device)
        if ws is None and not torch.cuda.is_current_stream_capturing():
            _SCRATCH_WS[device] = new_ws
        return new_ws
    return ws


# ---------------------------------------------------------------------------
# Public Repack & Dequantization Helpers (also usable by dfly2.py)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def repack_q8_0_raw_to_split(
    raw_u8: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Losslessly repack raw Q8_0 `[N, (K/32)*34]` uint8 -> `(q_i8 [N, K], d_f16 [N, K/32])`."""
    if not raw_u8.is_contiguous():
        raw_u8 = raw_u8.contiguous()
    assert raw_u8.is_cuda and raw_u8.dtype == torch.uint8 and raw_u8.ndim == 2
    n, raw_cols = int(raw_u8.shape[0]), int(raw_u8.shape[1])
    assert raw_cols % _Q8_0_BLOCK_BYTES == 0, f"Invalid Q8_0 row bytes: {raw_cols}"
    nb = raw_cols // _Q8_0_BLOCK_BYTES
    k = nb * _Q8_0_BLOCK_ELEMS
    q_i8 = torch.empty((n, k), dtype=torch.int8, device=raw_u8.device)
    d_f16 = torch.empty((n, nb), dtype=torch.float16, device=raw_u8.device)
    ext = load_q4s_q8_0_ext()
    ext.repack_q8_0_raw_to_split(raw_u8, q_i8, d_f16)
    return q_i8, d_f16


def dequant_q8_0_to_fp16(
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize split-plane `(q_i8 [N, K], d_f16 [N, K/32])` -> FP16 `[N, K]`."""
    if not q_i8.is_contiguous():
        q_i8 = q_i8.contiguous()
    if not d_f16.is_contiguous():
        d_f16 = d_f16.contiguous()
    n, k = int(q_i8.shape[0]), int(q_i8.shape[1])
    if out is None:
        out = torch.empty((n, k), dtype=torch.float16, device=q_i8.device)
    ext = load_q4s_q8_0_ext()
    ext.q8_0_dequant_to_fp16(q_i8, d_f16, out)
    return out


def dequant_q8_0_rows_fp16(
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
    row_start: int = 0,
    row_end: int | None = None,
) -> torch.Tensor:
    """Dequantize row slice `[row_start:row_end]` of split-plane Q8_0 -> FP16 `[rows, K]`."""
    n = int(q_i8.shape[0])
    r0 = max(0, int(row_start))
    r1 = n if row_end is None else min(n, int(row_end))
    return dequant_q8_0_to_fp16(q_i8[r0:r1], d_f16[r0:r1])


def dequant_q8_0_raw_to_fp16(
    raw_u8: torch.Tensor,
    row_start: int = 0,
    row_end: int | None = None,
) -> torch.Tensor:
    """Dequantize raw Q8_0 `[N, (K/32)*34]` uint8 (or row slice) -> FP16 `[rows, K]`."""
    n = int(raw_u8.shape[0])
    r0 = max(0, int(row_start))
    r1 = n if row_end is None else min(n, int(row_end))
    sub = raw_u8[r0:r1]
    if not sub.is_contiguous():
        sub = sub.contiguous()
    assert sub.is_cuda and sub.dtype == torch.uint8 and sub.ndim == 2
    raw_cols = int(sub.shape[1])
    assert raw_cols % _Q8_0_BLOCK_BYTES == 0, f"Invalid Q8_0 row bytes: {raw_cols}"
    k = (raw_cols // _Q8_0_BLOCK_BYTES) * _Q8_0_BLOCK_ELEMS
    out = torch.empty((int(sub.shape[0]), k), dtype=torch.float16, device=sub.device)
    ext = load_q4s_q8_0_ext()
    ext.dequant_q8_0_raw_to_fp16(sub, out)
    return out


# ---------------------------------------------------------------------------
# Core 3-Regime Q8_0 Linear Dispatch (Zero Host Sync, CUDA-Graph Safe)
# ---------------------------------------------------------------------------
def _pick_hmma_cfg(m: int, n: int, k: int) -> int:
    if k < 512:
        if m <= 8:
            return 0
        if m <= 16:
            return 6
        if m <= 32:
            return 2
        if m <= 64:
            return 3
        return 4
    if n <= 512:
        if m <= 16:
            return 0
        if m <= 256:
            return 2
        return 3
    if n >= 16384:
        if m <= 8:
            return 0
        if m <= 16:
            return 1
        if m <= 32:
            return 3
        if m <= 64:
            return 8
        if m <= 96:
            return 3
        return 8
    if m <= 8:
        return 0
    if m <= 16:
        return 1
    if m <= 64:
        return 2
    if m <= 96:
        return 3 if n >= 3072 else 2
    if m <= 128:
        return 3
    return 4 if n >= 3072 else 5


def _wait_hc_ag_if_needed(x: torch.Tensor) -> None:
    """Ensure any async TP4 HC prefill AllGather pull into `x` has completed before reading `x`.

    Under `torch.compile`, upstream GDN/QSA fallback paths elide `if not torch.compiler.is_compiling():
    wait_hc_ag_peers_if_needed(hidden_states)`. Because `torch.ops.vllm.q4s_q8_0_linear` is a
    Dynamo-opaque custom op, syncing here runs unconditionally at runtime (and in Regime C we
    overlap the `q8_0_dequant_to_fp16` weight unpack with the async NVLink pull first).
    """
    try:
        from vllm._sm70_flashnext_prefill_ops import wait_hc_ag_peers_if_needed

        wait_hc_ag_peers_if_needed(x)
    except Exception:
        pass


def _dequant_cublas_forward(
    x2: torch.Tensor,
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
    out: torch.Tensor,
    ext: Any,
) -> None:
    n, k = int(q_i8.shape[0]), int(q_i8.shape[1])
    ws = _get_scratch_ws(x2.device, min(_DEFAULT_SCRATCH_ELEMS, max(k * 32, n * k)))
    ws_elems = int(ws.numel())
    if n * k <= ws_elems:
        w_fp16 = ws[: n * k].view(n, k)
        ext.q8_0_dequant_to_fp16(q_i8, d_f16, w_fp16)
        if not torch.cuda.is_current_stream_capturing():
            _wait_hc_ag_if_needed(x2)
        torch.mm(x2, w_fp16.t(), out=out)
        return

    # Wide-N tiled prefill (e.g. lm_head [62080, 2048] in 4096-row chunks using 16 MiB scratch).
    chunk_rows = max(32, (ws_elems // k // 32) * 32)
    waited = False
    for r0 in range(0, n, chunk_rows):
        r1 = min(r0 + chunk_rows, n)
        rows = r1 - r0
        w_chunk = ws[: rows * k].view(rows, k)
        ext.q8_0_dequant_to_fp16(q_i8[r0:r1], d_f16[r0:r1], w_chunk)
        if not waited:
            if not torch.cuda.is_current_stream_capturing():
                _wait_hc_ag_if_needed(x2)
            waited = True
        torch.mm(x2, w_chunk.t(), out=out[:, r0:r1])


def q4s_q8_0_linear_forward(
    x: torch.Tensor,
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
) -> torch.Tensor:
    """Compute `x @ W_q8_0^T -> [*x.shape[:-1], N]` FP16 across all M=1..4096+."""
    batch_shape = x.shape[:-1]
    k = int(x.shape[-1])
    n = int(q_i8.shape[0])
    x2 = x.reshape(-1, k) if x.ndim != 2 else x
    if not x2.is_contiguous():
        if not torch.cuda.is_current_stream_capturing() and int(x2.shape[0]) >= 160:
            _wait_hc_ag_if_needed(x2)
        x2 = x2.contiguous()
    m = int(x2.shape[0])
    out = x2.new_empty((m, n))
    if m == 0 or n == 0:
        return out.reshape(*batch_shape, n)

    ext = load_q4s_q8_0_ext()

    # Regime A: Decode / tiny-batch GEMV (measured V100 crossover per shape class)
    if k < 512:
        gemv_max_m = 0  # HMMA c0/c7 beats k128 GEMV even at M=1..8 (4.2 us vs 4.5 us)
    elif n <= 512:
        gemv_max_m = _GEMV_MAX_M_SMALL_N
    elif k <= 1024:
        gemv_max_m = min(_GEMV_MAX_M, 2)
    else:
        gemv_max_m = _GEMV_MAX_M

    if m <= gemv_max_m:
        ext.q8_0_gemv(x2, q_i8, d_f16, out, 0)
        return out.reshape(*batch_shape, n)

    # Regime B: Direct 1-pass Volta HMMA.884 GEMM (zero HBM dequant round-trip)
    if n >= 16384:
        hmma_max_m = _HMMA_MAX_M_LM_HEAD
    elif k < 512:
        hmma_max_m = _HMMA_MAX_M_SMALL_K
    elif n <= 512:
        hmma_max_m = _HMMA_MAX_M_SMALL_N
    elif n == 2048 and k == 2048:
        hmma_max_m = min(_HMMA_MAX_M, 192)
    else:
        hmma_max_m = _HMMA_MAX_M

    if m <= hmma_max_m:
        if m >= 160 and not torch.cuda.is_current_stream_capturing():
            _wait_hc_ag_if_needed(x2)
        cfg = _pick_hmma_cfg(m, n, k)
        ext.q8_0_hmma_gemm(x2, q_i8, d_f16, out, cfg)
        return out.reshape(*batch_shape, n)

    # Regime C: Coalesced split-plane dequant into reusable 16 MiB scratch + cuBLAS HGEMM
    _dequant_cublas_forward(x2, q_i8, d_f16, out, ext)
    return out.reshape(*batch_shape, n)


# ---------------------------------------------------------------------------
# TorchDynamo / Inductor-Safe Opaque Custom Op (`torch.ops.vllm.q4s_q8_0_linear`)
# ---------------------------------------------------------------------------
def _op_q8_0_linear_impl(
    x: torch.Tensor,
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
) -> torch.Tensor:
    return q4s_q8_0_linear_forward(x, q_i8, d_f16)


def _op_q8_0_linear_fake(
    x: torch.Tensor,
    q_i8: torch.Tensor,
    d_f16: torch.Tensor,
) -> torch.Tensor:
    del d_f16
    return x.new_empty((*x.shape[:-1], q_i8.shape[0]))


def _ensure_custom_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    _OPS_REGISTERED = True

    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        if not hasattr(torch.ops.vllm, "q4s_q8_0_linear"):
            direct_register_custom_op(
                op_name="q4s_q8_0_linear",
                op_func=_op_q8_0_linear_impl,
                fake_impl=_op_q8_0_linear_fake,
            )
    except Exception:
        if not hasattr(torch.ops.vllm, "q4s_q8_0_linear"):
            fn = torch.library.custom_op("vllm::q4s_q8_0_linear", mutates_args=())(
                _op_q8_0_linear_impl
            )
            fn.register_fake(_op_q8_0_linear_fake)


# ---------------------------------------------------------------------------
# Q4S Model Qualification & Layer Weight Preparation
# ---------------------------------------------------------------------------
def _is_q4s_vllm_config(vllm_config: Any) -> bool:
    if vllm_config is None:
        return False
    model_cfg = getattr(vllm_config, "model_config", None)
    if model_cfg is None:
        return False
    hf_cfg = getattr(model_cfg, "hf_config", None)
    if hf_cfg is None:
        return False
    tc = getattr(model_cfg, "hf_text_config", None) or getattr(hf_cfg, "text_config", hf_cfg)
    if int(getattr(tc, "hidden_size", 0) or 0) != 2048:
        return False
    from .profile import is_q4s_config

    return bool(is_q4s_config(hf_cfg))


def _is_q4s_method_active(method: Any) -> bool:
    cached = getattr(method, "_q4s_q8_0_is_q4s", None)
    if cached is not None:
        return bool(cached)
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
    except Exception:
        cfg = None
    if cfg is None:
        return False
    return _is_q4s_vllm_config(cfg)


def _is_denied_prefix(prefix: str) -> bool:
    p = prefix.lower()
    return any(s in p for s in _DENY_PREFIX_SUBSTRS)


def _extract_q8_0_sources(
    layer: torch.nn.Module,
) -> tuple[list[torch.Tensor], torch.device, int, int] | None:
    """Return `(raw_shards, device, N, K)` if ALL shards are CUDA Q8_0 with K%32==0, N%8==0."""
    qweight = getattr(layer, "qweight", None)
    qweight_type = getattr(layer, "qweight_type", None)
    if qweight is None or qweight_type is None:
        return None
    if not isinstance(qweight, torch.Tensor):
        return None

    dev = qweight.device
    if dev.type != "cuda":
        return None

    container = getattr(qweight, "data_container", None)
    if container:
        shard_ids = list(getattr(qweight, "shard_id", ()))
        if not shard_ids:
            return None
        ordered_ids = ["q", "k", "v"] if "q" in shard_ids else sorted(shard_ids)
        shard_id_map = qweight.shard_id_map
        shard_type_map = qweight_type.shard_weight_type
        sources = [
            (container[shard_id_map[idx]], int(shard_type_map[idx]))
            for idx in ordered_ids
        ]
    else:
        sources = [(qweight.data, int(qweight_type.weight_type))]

    if not sources:
        return None

    raw_cols: int | None = None
    total_n = 0
    shards: list[torch.Tensor] = []
    for w, wtype in sources:
        if wtype != _Q8_0_TYPE:
            return None
        if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.dtype != torch.uint8:
            return None
        cols = int(w.shape[1])
        if cols == 0 or (cols % _Q8_0_BLOCK_BYTES) != 0:
            return None
        if raw_cols is None:
            raw_cols = cols
        elif cols != raw_cols:
            return None
        total_n += int(w.shape[0])
        shards.append(w)

    assert raw_cols is not None
    k = (raw_cols // _Q8_0_BLOCK_BYTES) * _Q8_0_BLOCK_ELEMS
    if k < _Q8_0_BLOCK_ELEMS or (k % _Q8_0_BLOCK_ELEMS) != 0:
        return None
    if total_n < 8 or (total_n % 8) != 0:
        return None

    return shards, dev, total_n, k


@torch.inference_mode()
def _promote_floating_head_tiled_layer(method: Any, layer: torch.nn.Module) -> bool:
    """Restore `GGUFHeadTilingLayout` onto floating-point GGUF weights (e.g. UD-Q8_K_XL `ssm_out`)
    and promote them to native `UnquantizedLinearMethod` so runtime `input_to_gguf` transpose is eliminated.
    """
    layout = getattr(method, "layout", None)
    if layout is None:
        return False
    qweight = getattr(layer, "qweight", None)
    qweight_type = getattr(layer, "qweight_type", None)
    if qweight is None or qweight_type is None or getattr(qweight, "data_container", None):
        return False
    if not isinstance(qweight, torch.Tensor) or qweight.ndim != 2 or not qweight.is_floating_point():
        return False
    if qweight.dtype != getattr(method, "params_dtype", None):
        return False
    wtype = int(getattr(qweight_type, "weight_type", -1))
    if wtype not in (0, 1, 30):  # F32, F16, BF16
        return False
    try:
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.quantization.gguf_layout import (
            GGUFHeadTilingLayout,
        )

        if not isinstance(layout, GGUFHeadTilingLayout):
            return False
    except Exception:
        return False

    w = layout.weight_to_vllm(qweight.data, dim=1).contiguous()
    layer.register_parameter("weight", Parameter(w, requires_grad=False))
    del layer.qweight
    del layer.qweight_type
    method.layout = None
    layer.quant_method = UnquantizedLinearMethod()
    layer.quant_method.process_weights_after_loading(layer)
    return True


@torch.inference_mode()
def prepare_q8_0_layer(
    method: Any,
    layer: torch.nn.Module,
    *,
    is_lm_head: bool = False,
) -> bool:
    """Repack a GGUF Q8_0 linear or ParallelLMHead layer into lossless split-plane `(q_i8, d_f16)`.

    Handles single-tensor and multi-shard merged layers, restores `GGUFHeadTilingLayout`
    in-place onto `(q_i8, d_f16)` when `head_dim % 32 == 0` (clearing `method.layout = None`),
    and releases raw `layer.qweight` with zero duplicate VRAM.
    """
    if getattr(layer, "_q4s_q8_0_ready", False):
        return True
    if getattr(method, "params_dtype", None) != torch.float16:
        return False
    prefix = str(getattr(layer, "prefix", "") or "")
    if not is_lm_head and _is_denied_prefix(prefix):
        return False

    if not is_lm_head and _promote_floating_head_tiled_layer(method, layer):
        return True

    extracted = _extract_q8_0_sources(layer)
    if extracted is None:
        return False
    shards, dev, total_n, k = extracted

    try:
        from vllm.platforms import current_platform

        if not current_platform.is_device_capability((7, 0), device_id=dev.index):
            return False
    except Exception:
        if torch.cuda.get_device_capability(dev) != (7, 0):
            return False

    _ensure_custom_ops()
    ext = load_q4s_q8_0_ext()
    preallocate_workspace(dev)

    nb = k // _Q8_0_BLOCK_ELEMS
    q_i8 = torch.empty((total_n, k), dtype=torch.int8, device=dev)
    d_f16 = torch.empty((total_n, nb), dtype=torch.float16, device=dev)

    r0 = 0
    for w in shards:
        r1 = r0 + int(w.shape[0])
        w_gpu = w.to(device=dev).contiguous() if (w.device != dev or not w.is_contiguous()) else w
        ext.repack_q8_0_raw_to_split(w_gpu, q_i8[r0:r1], d_f16[r0:r1])
        r0 = r1

    # Handle GGUFLinearLayout (e.g. Q4S linear_attn.out_proj GGUFHeadTilingLayout(2, 128)):
    # Restore directly onto (q_i8, d_f16) when head_dim % 32 == 0 -> zero runtime transpose!
    layout = getattr(method, "layout", None)
    layout_restored = False
    if layout is not None:
        try:
            from vllm.model_executor.layers.quantization.gguf_layout import (
                GGUFHeadTilingLayout,
            )

            is_head_tiling = isinstance(layout, GGUFHeadTilingLayout)
        except Exception:
            is_head_tiling = hasattr(layout, "heads_per_group") and hasattr(layout, "head_dim")
        if is_head_tiling and (int(layout.head_dim) % _Q8_0_BLOCK_ELEMS) == 0:
            q_i8 = layout.weight_to_vllm(q_i8, dim=1).contiguous()
            d_f16 = layout.weight_to_vllm(
                d_f16, dim=1, head_dim=int(layout.head_dim) // _Q8_0_BLOCK_ELEMS
            ).contiguous()
            method.layout = None
            layout_restored = True

    layer.register_buffer("_q4s_q8_0_q", q_i8, persistent=False)
    layer.register_buffer("_q4s_q8_0_d", d_f16, persistent=False)
    layer._q4s_q8_0_is_lm_head = bool(is_lm_head)
    layer._q4s_q8_0_layout_restored = bool(layout_restored)
    layer._q4s_q8_0_ready = True

    # Release raw layer.qweight cleanly without mutating shared checkpoint storage.
    qweight = layer.qweight
    if getattr(qweight, "data_container", None):
        qweight.data_container.clear()
    empty = Parameter(
        torch.empty(0, dtype=method.params_dtype, device=dev),
        requires_grad=False,
    )
    try:
        from vllm.model_executor.utils import set_weight_attrs

        set_weight_attrs(empty, vars(qweight))
    except Exception:
        for attr_k, attr_v in vars(qweight).items():
            if not attr_k.startswith("_"):
                setattr(empty, attr_k, attr_v)
    layer.register_parameter("qweight", empty)

    admission = {
        "operator": "q4s_q8_0_linear",
        "reason": None,
        "local_shape": [total_n, k],
        "num_shards": len(shards),
        "layout_restored": layout_restored,
    }
    method.native_admission = {"q4s_q8_0_dense": admission}
    if is_lm_head:
        method.canonical_lm_head = False
        method.lm_head_capability = None
        method.native_admission["lm_head"] = admission

    return True


# ---------------------------------------------------------------------------
# Runtime Hook Installation (Zero Site-Packages Edits)
# ---------------------------------------------------------------------------
def install() -> None:
    """Install Q4S Volta Q8_0 hooks on `GGUFLinearMethod` and `GGUFLMHeadMethod`."""
    global _INSTALLED
    if _INSTALLED or not gguf_dense_enabled():
        return
    _INSTALLED = True

    try:
        from vllm.config import get_current_vllm_config_or_none
        from vllm.model_executor.layers.ple_offload_layer import is_offload_process
        from vllm.model_executor.layers.quantization.gguf import (
            GGUFEmbeddingMethod,
            GGUFLinearMethod,
            GGUFLMHeadMethod,
        )
    except Exception as exc:
        log.debug("q4sfuse.gguf_dense: vllm GGUF modules unavailable (%s)", exc)
        return

    _ensure_custom_ops()

    # 1. Capture Q4S model eligibility during `GGUFLinearMethod.__init__` (when vllm_config is active).
    if not getattr(GGUFLinearMethod.__init__, "_q4s_q8_0_wrapped", False):
        orig_init = GGUFLinearMethod.__init__

        def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            cfg = get_current_vllm_config_or_none()
            self._q4s_q8_0_is_q4s = bool(
                cfg is not None and not is_offload_process() and _is_q4s_vllm_config(cfg)
            )

        _wrapped_init._q4s_q8_0_wrapped = True  # type: ignore[attr-defined]
        GGUFLinearMethod.__init__ = _wrapped_init  # type: ignore[method-assign]

    # 2. Hook `GGUFLinearMethod.process_weights_after_loading` (excludes `GGUFEmbeddingMethod`!).
    if not getattr(GGUFLinearMethod.process_weights_after_loading, "_q4s_q8_0_wrapped", False):
        orig_lin_proc = GGUFLinearMethod.process_weights_after_loading

        def _wrapped_lin_proc(self: Any, layer: torch.nn.Module) -> None:
            if (
                not isinstance(self, GGUFEmbeddingMethod)
                and gguf_dense_enabled()
                and not is_offload_process()
                and _is_q4s_method_active(self)
                and prepare_q8_0_layer(self, layer, is_lm_head=False)
            ):
                return
            orig_lin_proc(self, layer)

        _wrapped_lin_proc._q4s_q8_0_wrapped = True  # type: ignore[attr-defined]
        GGUFLinearMethod.process_weights_after_loading = _wrapped_lin_proc  # type: ignore[method-assign]

    # 3. Hook `GGUFLinearMethod.apply` (also inherited by `GGUFLMHeadMethod.apply` fallback).
    if not getattr(GGUFLinearMethod.apply, "_q4s_q8_0_wrapped", False):
        orig_lin_apply = GGUFLinearMethod.apply

        def _wrapped_lin_apply(
            self: Any,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if getattr(layer, "_q4s_q8_0_ready", False) and x.is_cuda and x.dtype == torch.float16:
                if self.layout is not None:
                    x = self.layout.input_to_gguf(x)
                out = torch.ops.vllm.q4s_q8_0_linear(x, layer._q4s_q8_0_q, layer._q4s_q8_0_d)
                return out if bias is None else out + bias
            return orig_lin_apply(self, layer, x, bias)

        _wrapped_lin_apply._q4s_q8_0_wrapped = True  # type: ignore[attr-defined]
        GGUFLinearMethod.apply = _wrapped_lin_apply  # type: ignore[method-assign]

    # 4. Hook `GGUFLMHeadMethod.process_weights_after_loading` & `.apply` for `ParallelLMHead`.
    if not getattr(GGUFLMHeadMethod.process_weights_after_loading, "_q4s_q8_0_wrapped", False):
        orig_lm_proc = GGUFLMHeadMethod.process_weights_after_loading

        def _wrapped_lm_proc(self: Any, layer: torch.nn.Module) -> None:
            if (
                gguf_dense_enabled()
                and not is_offload_process()
                and _is_q4s_method_active(self)
                and prepare_q8_0_layer(self, layer, is_lm_head=True)
            ):
                log.info(
                    "q4sfuse.gguf_dense: ParallelLMHead repacked to lossless split-plane Q8_0 "
                    "(shape=%s, 0 extra VRAM)",
                    tuple(layer._q4s_q8_0_q.shape),
                )
                return
            orig_lm_proc(self, layer)

        _wrapped_lm_proc._q4s_q8_0_wrapped = True  # type: ignore[attr-defined]
        GGUFLMHeadMethod.process_weights_after_loading = _wrapped_lm_proc  # type: ignore[method-assign]

    if not getattr(GGUFLMHeadMethod.apply, "_q4s_q8_0_wrapped", False):
        orig_lm_apply = GGUFLMHeadMethod.apply

        def _wrapped_lm_apply(
            self: Any,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if getattr(layer, "_q4s_q8_0_ready", False) and x.is_cuda and x.dtype == torch.float16:
                out = torch.ops.vllm.q4s_q8_0_linear(x, layer._q4s_q8_0_q, layer._q4s_q8_0_d)
                return out if bias is None else out + bias
            return orig_lm_apply(self, layer, x, bias)

        _wrapped_lm_apply._q4s_q8_0_wrapped = True  # type: ignore[attr-defined]
        GGUFLMHeadMethod.apply = _wrapped_lm_apply  # type: ignore[method-assign]

    log.info(
        "q4sfuse.gguf_dense: installed Q4S Volta Q8_0 dense & lm_head hooks "
        "(gemv<=%d, hmma<=%d/%d, scratch=16 MiB)",
        _GEMV_MAX_M,
        _HMMA_MAX_M,
        _HMMA_MAX_M_LM_HEAD,
    )
