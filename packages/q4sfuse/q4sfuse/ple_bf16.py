"""Unified SM70 pinned-host UVA PLE (Engram) engine for Qwen4-35B-A3B (NVFP4 & GGUF).

Supports three zero-spill, 100%-coalesced Volta (sm_70) UVA formats (0 B GPU VRAM,
0 disk offload, CUDA-graph & TorchInductor safe, works at any `max_num_seqs`):
  - **`fp8` (default on NVFP4 Q4S)**: block-32 OCP FP8 E4M3FN + FP16 scale (`136 B/row`,
    `5.07 GiB/rank`), quantized on GPU at load time from upstream `Qwen/Qwen4-35B-A3B`
    BF16 PLE shards (`Q4S_BF16_PLE_DIR`). Eliminates the NVFP4 checkpoint's single-global-scale
    FP8 clipping at half the host RAM / PCIe bandwidth of BF16.
  - **`q8_0` (default on GGUF Q4S)**: native GGUF `Q8_0` (`4 x [fp16 d, 32 x int8]`,
    `136 B/row`, `5.07 GiB/rank`) gathered and dequantized directly over UVA in ONE
    coalesced warp kernel (`0` repacking overhead on GGUF, bit-exact to `gguf.quants.dequantize`,
    replaces v1.6.0's 2-pass Triton byte gather + `dequantize_gguf_rows` / disk offload).
    Also selectable on NVFP4 Q4S (quantized on GPU from BF16 PLE shards).
  - **`bf16`**: exact lossless IEEE-754 BF16 (`256 B/row`, `9.54 GiB/rank`) from upstream
    `Qwen/Qwen4-35B-A3B` BF16 PLE shards (supported on both NVFP4 and GGUF).

Environment variables:
  - `Q4S_PLE_PREC`: `"auto"` (default: `fp8` on NVFP4, native `q8_0` on GGUF),
    `"fp8"`, `"q8_0"`, `"bf16"`, or `"off"` (stock vLLM PLE).
  - `Q4S_BF16_PLE`: legacy alias (`"0"` disables the hook -> `"off"`; `"bf16"` forces BF16).
  - `Q4S_BF16_PLE_DIR`: path to directory holding `model.safetensors.index.json` and
    `model-00001..00011-of-00033.safetensors` (default `/data/models/Qwen4-35B-A3B-BF16-PLE`).
"""

from __future__ import annotations

import fcntl
import importlib.util
import json
import logging
import os
import shutil
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.ple_bf16")
except Exception:
    log = logging.getLogger("q4sfuse.ple_bf16")

_INSTALLED = False
_OP_REGISTERED = False
_EXT_MOD: ModuleType | None = None

DEFAULT_BF16_PLE_DIR = "/data/models/Qwen4-35B-A3B-BF16-PLE"
_Q4S_PLE_ORG_VOCAB_SIZE = 160_003_584
_Q4S_PLE_HEAD_DIM = 128
_Q4S_PLE_SPLIT_PARTS = 128
_GGUF_TYPE_Q8_0 = 8

MODE_BF16 = 0
MODE_FP8_G32 = 1
MODE_Q8_0 = 2

_MODE_ROW_BYTES = {
    MODE_BF16: 256,
    MODE_FP8_G32: 136,
    MODE_Q8_0: 136,
}
_MODE_NAMES = {
    MODE_BF16: "bf16",
    MODE_FP8_G32: "fp8_g32",
    MODE_Q8_0: "q8_0",
}


def ple_prec_setting() -> str:
    """Return normalized PLE precision setting: 'auto', 'fp8', 'q8_0', 'bf16', or 'off'."""
    raw = (os.environ.get("Q4S_PLE_PREC", "") or "").strip().lower()
    if raw:
        if raw in ("0", "false", "no", "off", "none", "checkpoint"):
            return "off"
        if raw in ("auto", "default"):
            return "auto"
        if raw in ("fp8", "fp8_g32", "e4m3", "e4m3fn"):
            return "fp8"
        if raw in ("q8_0", "q8", "int8"):
            return "q8_0"
        if raw in ("bf16", "bfloat16"):
            return "bf16"
        raise ValueError(
            f"q4sfuse.ple_bf16: unsupported Q4S_PLE_PREC={raw!r} "
            "(expected auto|fp8|q8_0|bf16|off)"
        )
    legacy = (os.environ.get("Q4S_BF16_PLE", "1") or "1").strip().lower()
    if legacy in ("0", "false", "no", "off"):
        return "off"
    if legacy in ("bf16", "bfloat16"):
        return "bf16"
    if legacy in ("fp8", "fp8_g32"):
        return "fp8"
    if legacy in ("q8_0", "q8"):
        return "q8_0"
    return "auto"


def uva_sm_split_enabled() -> bool:
    """Master toggle for Volta SM-split async Host-UVA prefetching (default ON)."""
    return (os.environ.get("Q4S_UVA_SM_SPLIT", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def ple_aux_sms() -> int:
    """Persistent CTA cap for async Layer-0/1 PLE Host-UVA prefetch (0 = unbounded)."""
    if not uva_sm_split_enabled():
        return 0
    raw = (os.environ.get("Q4S_PLE_AUX_SMS", "8") or "8").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 8


def uva_aux_smem_bytes() -> int:
    """Dynamic SMEM per aux UVA CTA (default 53248 B = 52 KiB -> 1 CTA/SM Volta exclusivity)."""
    if not uva_sm_split_enabled():
        return 0
    raw = (os.environ.get("Q4S_UVA_AUX_SMEM", "53248") or "53248").strip()
    try:
        return max(0, min(53248, int(raw)))
    except ValueError:
        return 53248


def enabled() -> bool:
    return ple_prec_setting() != "off"


def bf16_ple_dir() -> str:
    return (os.environ.get("Q4S_BF16_PLE_DIR", DEFAULT_BF16_PLE_DIR) or DEFAULT_BF16_PLE_DIR).strip()


def _load_bf16_shard_map(directory: str) -> dict[int, tuple[str, str]] | None:
    """Return `{shard_index: (full_file_path, tensor_key)}` if all 128 BF16 shards exist."""
    index_path = os.path.join(directory, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        return None
    try:
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
    except Exception:
        return None

    shard_map: dict[int, tuple[str, str]] = {}
    needed_files: set[str] = set()
    marker = "ngram_embedding.shard_"
    for key, rel_file in weight_map.items():
        if marker not in key or not key.endswith(".weight"):
            continue
        idx_text = key.split(marker, 1)[1][: -len(".weight")]
        if not idx_text.isdigit():
            continue
        idx = int(idx_text)
        full_path = os.path.join(directory, rel_file)
        shard_map[idx] = (full_path, key)
        needed_files.add(full_path)

    if len(shard_map) != _Q4S_PLE_SPLIT_PARTS:
        return None
    for idx in range(_Q4S_PLE_SPLIT_PARTS):
        if idx not in shard_map:
            return None
    for path in needed_files:
        if not os.path.isfile(path) or os.path.getsize(path) <= 0:
            return None
    return shard_map


def has_bf16_shards() -> bool:
    return _load_bf16_shard_map(bf16_ple_dir()) is not None


def resolved_mode_for_nvfp4() -> int | None:
    """Resolve active UVA PLE mode for NVFP4/safetensors Q4S, or None if inactive."""
    setting = ple_prec_setting()
    if setting == "off":
        return None
    if not has_bf16_shards():
        return None
    if setting in ("auto", "fp8"):
        return MODE_FP8_G32
    if setting == "q8_0":
        return MODE_Q8_0
    if setting == "bf16":
        return MODE_BF16
    return None


def resolved_mode_for_gguf(source_type: int | None = _GGUF_TYPE_Q8_0) -> int | None:
    """Resolve active UVA PLE mode for GGUF Q4S, or None if inactive."""
    setting = ple_prec_setting()
    if setting == "off":
        return None
    if setting in ("auto", "q8_0"):
        if source_type == _GGUF_TYPE_Q8_0:
            return MODE_Q8_0
        if setting == "q8_0" and has_bf16_shards():
            return MODE_Q8_0
        return None
    if setting == "fp8":
        return MODE_FP8_G32 if has_bf16_shards() else None
    if setting == "bf16":
        return MODE_BF16 if has_bf16_shards() else None
    return None


def is_active(is_gguf: bool = False) -> bool:
    """True when q4sfuse pinned UVA PLE is active for the given checkpoint family."""
    if not enabled():
        return False
    if is_gguf:
        return resolved_mode_for_gguf(_GGUF_TYPE_Q8_0) is not None
    return resolved_mode_for_nvfp4() is not None


def ple_host_gib_budget(is_gguf: bool = False) -> float:
    mode = resolved_mode_for_gguf(_GGUF_TYPE_Q8_0) if is_gguf else resolved_mode_for_nvfp4()
    if mode == MODE_BF16:
        return 9.6
    return 5.2


def active_label(is_gguf: bool = False) -> str:
    mode = resolved_mode_for_gguf(_GGUF_TYPE_Q8_0) if is_gguf else resolved_mode_for_nvfp4()
    return _MODE_NAMES.get(mode, "off") if mode is not None else "off"


def _is_q4s_pinned_table(embedding: Any) -> bool:
    ov = int(getattr(embedding, "org_vocab_size", 0))
    return (
        ov in (_Q4S_PLE_ORG_VOCAB_SIZE, 160_003_200)
        and int(getattr(embedding, "embedding_dim", 0)) == _Q4S_PLE_HEAD_DIM
    )


# ---------------------------------------------------------------------------
# CUDA extension compilation & atomic multi-rank caching (sm_70, zero spill)
# ---------------------------------------------------------------------------


def _pkg_dir() -> Path:
    return Path(__file__).resolve().parent


def _default_ext_dir() -> Path:
    env = os.environ.get("Q4S_EXT_DIR")
    return Path(env) if env else (_pkg_dir() / "_ext")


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


def _load_so(ext_name: str, so_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_ple_uva_ext(verbose: bool = False, force_rebuild: bool = False) -> ModuleType:
    global _EXT_MOD
    if _EXT_MOD is not None and not force_rebuild:
        return _EXT_MOD

    ext_name = "q4s_ple_uva"
    csrc = _pkg_dir() / "csrc" / "q4s_ple_uva.cu"
    if not csrc.exists():
        raise FileNotFoundError(f"q4sfuse.ple_bf16: CUDA source not found: {csrc}")

    ext_dir = _default_ext_dir()
    ext_dir.mkdir(parents=True, exist_ok=True)
    so_path = ext_dir / f"{ext_name}.so"

    rebuild = force_rebuild or os.environ.get("Q4S_REBUILD_EXT") == "1"
    if not rebuild and so_path.exists() and so_path.stat().st_mtime >= csrc.stat().st_mtime:
        _EXT_MOD = _load_so(ext_name, so_path)
        return _EXT_MOD

    lock_path = ext_dir / f".{ext_name}.lock"
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        try:
            if (
                not rebuild
                and so_path.exists()
                and so_path.stat().st_mtime >= csrc.stat().st_mtime
            ):
                _EXT_MOD = _load_so(ext_name, so_path)
                return _EXT_MOD

            _ensure_cuda_in_path()
            os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
            from torch.utils.cpp_extension import load

            build_dir = ext_dir / f"_build_{ext_name}"
            build_dir.mkdir(parents=True, exist_ok=True)
            built_so = build_dir / f"{ext_name}.so"
            if rebuild:
                for p in (*build_dir.glob("*.o"), built_so, so_path):
                    if p.exists():
                        p.unlink()

            load(
                name=ext_name,
                sources=[str(csrc)],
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
            tmp_so = ext_dir / f".{ext_name}.{os.getpid()}.tmp.so"
            shutil.copy2(built_so, tmp_so)
            os.replace(tmp_so, so_path)
            _EXT_MOD = _load_so(ext_name, so_path)
            return _EXT_MOD
        finally:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# Opaque custom ops (CUDA-graph & TorchDynamo/Inductor safe)
# ---------------------------------------------------------------------------


def _register_custom_op() -> None:
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    _OP_REGISTERED = True

    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import direct_register_custom_op

    def q4s_ple_uva_gather(
        input_ids: torch.Tensor,
        output: torch.Tensor,
        layer_name: str,
        use_host_table: bool,
        fmt_id: int,
    ) -> None:
        if input_ids.numel() == 0:
            return
        table = get_forward_context().no_compile_layers[layer_name]
        if use_host_table:
            device_index = (
                torch.accelerator.current_device_index()
                if input_ids.device.index is None
                else input_ids.device.index
            )
            weight_ptr = int(table._accelerator_weight_ptrs[device_index])
        else:
            weight_ptr = int(table._device_table_ptr)
        ext = load_ple_uva_ext()
        ext.ple_uva_gather(weight_ptr, input_ids, output, int(fmt_id))

    def q4s_ple_uva_gather_fake(
        input_ids: torch.Tensor,
        output: torch.Tensor,
        layer_name: str,
        use_host_table: bool,
        fmt_id: int,
    ) -> None:
        return

    direct_register_custom_op(
        op_name="q4s_ple_uva_gather",
        op_func=q4s_ple_uva_gather,
        mutates_args=["output"],
        fake_impl=q4s_ple_uva_gather_fake,
    )

    def q4s_ple_uva_gather_masked(
        input_ids: torch.Tensor,
        input_mask: torch.Tensor,
        output: torch.Tensor,
        layer_name: str,
        use_host_table: bool,
        fmt_id: int,
    ) -> None:
        if input_ids.numel() == 0:
            return
        table = get_forward_context().no_compile_layers[layer_name]
        if use_host_table:
            device_index = (
                torch.accelerator.current_device_index()
                if input_ids.device.index is None
                else input_ids.device.index
            )
            weight_ptr = int(table._accelerator_weight_ptrs[device_index])
        else:
            weight_ptr = int(table._device_table_ptr)
        ext = load_ple_uva_ext()
        ext.ple_uva_gather_ex(weight_ptr, input_ids, output, int(fmt_id), input_mask, 0, 0)

    def q4s_ple_uva_gather_masked_fake(
        input_ids: torch.Tensor,
        input_mask: torch.Tensor,
        output: torch.Tensor,
        layer_name: str,
        use_host_table: bool,
        fmt_id: int,
    ) -> None:
        return

    direct_register_custom_op(
        op_name="q4s_ple_uva_gather_masked",
        op_func=q4s_ple_uva_gather_masked,
        mutates_args=["output"],
        fake_impl=q4s_ple_uva_gather_masked_fake,
    )

    # Backward-compatible op name alias for existing callers/tests.
    def q4s_ple_bf16_pinned_gather(
        input_ids: torch.Tensor,
        output: torch.Tensor,
        layer_name: str,
        use_host_table: bool,
        embedding_dim: int,
    ) -> None:
        del embedding_dim
        q4s_ple_uva_gather(input_ids, output, layer_name, use_host_table, MODE_BF16)

    def q4s_ple_bf16_pinned_gather_fake(
        input_ids: torch.Tensor,
        output: torch.Tensor,
        layer_name: str,
        use_host_table: bool,
        embedding_dim: int,
    ) -> None:
        return

    direct_register_custom_op(
        op_name="q4s_ple_bf16_pinned_gather",
        op_func=q4s_ple_bf16_pinned_gather,
        mutates_args=["output"],
        fake_impl=q4s_ple_bf16_pinned_gather_fake,
    )


# ---------------------------------------------------------------------------
# Fast GPU chunked BF16 -> {BF16, FP8-g32, Q8_0} shard loader
# ---------------------------------------------------------------------------


def _encode_bf16_rows_to_mode(
    raw_i16_cpu: torch.Tensor,
    mode: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert `[R, 128]` int16 (BF16 bits) on CPU into `[R, row_bytes]` uint8 on CPU."""
    rows = int(raw_i16_cpu.shape[0])
    if mode == MODE_BF16:
        return raw_i16_cpu.contiguous().view(torch.uint8).reshape(rows, 256)

    ext = load_ple_uva_ext()
    out_cpu = torch.empty((rows, _MODE_ROW_BYTES[mode]), dtype=torch.uint8, device="cpu")
    chunk_rows = 262_144  # 64 MiB BF16 -> 34 MiB packed transient GPU scratch
    src_gpu = torch.empty((min(rows, chunk_rows), _Q4S_PLE_HEAD_DIM), dtype=torch.int16, device=device)
    dst_gpu = torch.empty(
        (min(rows, chunk_rows), _MODE_ROW_BYTES[mode]), dtype=torch.uint8, device=device
    )
    fn = ext.quantize_bf16_to_fp8_g32 if mode == MODE_FP8_G32 else ext.quantize_bf16_to_q8_0
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        n = r1 - r0
        s_view = src_gpu[:n]
        d_view = dst_gpu[:n]
        s_view.copy_(raw_i16_cpu[r0:r1], non_blocking=False)
        fn(s_view, d_view)
        out_cpu[r0:r1].copy_(d_view, non_blocking=False)
    del src_gpu, dst_gpu
    return out_cpu


def _load_bf16_shards_into_pinned_table(
    embedding: Any,
    split_ngram_parts: int,
    mode: int,
) -> int:
    """Load only this TP rank's overlapping BF16 PLE shards directly from disk into `mode`."""
    from safetensors import safe_open
    from vllm.models.qwen4_exp.common.ple import (
        compute_ple_shard_overlap,
        copy_ple_embedding_shard_tiers_,
    )

    directory = bf16_ple_dir()
    shard_map = _load_bf16_shard_map(directory)
    if shard_map is None:
        raise RuntimeError(
            f"Q4S BF16 PLE shards not found or incomplete in {directory}"
        )

    embedding.materialize_tables()
    assert embedding.ple_device_table is not None
    assert embedding.ple_host_storage is not None

    device = torch.device("cuda", torch.accelerator.current_device_index())
    tp_start = int(embedding.shard_indices.org_vocab_start_index)
    tp_end = int(embedding.shard_indices.org_vocab_end_index)
    org_vocab_size = _Q4S_PLE_ORG_VOCAB_SIZE
    shard_size = (org_vocab_size + split_ngram_parts - 1) // split_ngram_parts

    by_file: dict[str, list[tuple[int, str, int, int]]] = defaultdict(list)
    for shard_index in range(split_ngram_parts):
        checkpoint_start = shard_index * shard_size
        expected_rows = max(0, min(shard_size, org_vocab_size - checkpoint_start))
        if expected_rows <= 0:
            continue
        overlap = compute_ple_shard_overlap(
            checkpoint_start=checkpoint_start,
            checkpoint_rows=expected_rows,
            tp_start=tp_start,
            tp_end=tp_end,
        )
        if overlap is None:
            continue
        file_path, key = shard_map[shard_index]
        by_file[file_path].append((shard_index, key, checkpoint_start, expected_rows))

    row_bytes = _MODE_ROW_BYTES[mode]
    tiers = [
        (embedding._device_rows, embedding.ple_device_table),
        (embedding._host_rows, embedding.ple_host_storage),
        (embedding._disk_rows, None),
    ]

    t0 = time.perf_counter()
    copied_rows = 0
    shard_count = 0
    for file_path in sorted(by_file):
        with safe_open(file_path, framework="pt", device="cpu") as sf:
            for shard_index, key, checkpoint_start, expected_rows in by_file[file_path]:
                tensor = sf.get_tensor(key)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(
                        f"Expected bfloat16 for {key} in {file_path}, got {tensor.dtype}"
                    )
                if tuple(tensor.shape) != (expected_rows, embedding.embedding_dim):
                    raise ValueError(
                        f"Shape mismatch for BF16 PLE shard {shard_index}: "
                        f"expected {(expected_rows, embedding.embedding_dim)}, "
                        f"got {tuple(tensor.shape)}"
                    )
                # Slice only the rows overlapping this TP rank BEFORE quantizing!
                overlap = compute_ple_shard_overlap(
                    checkpoint_start=checkpoint_start,
                    checkpoint_rows=expected_rows,
                    tp_start=tp_start,
                    tp_end=tp_end,
                )
                assert overlap is not None
                src_start = int(overlap.source_start)
                src_end = src_start + int(overlap.row_count)
                sub_i16 = tensor[src_start:src_end].contiguous().view(torch.int16)
                encoded_u8 = _encode_bf16_rows_to_mode(sub_i16, mode, device)
                copied_rows += copy_ple_embedding_shard_tiers_(
                    tiers,
                    encoded_u8,
                    checkpoint_start=checkpoint_start + src_start,
                    tp_start=tp_start,
                    tp_end=tp_end,
                )
                shard_count += 1

    if mode != MODE_BF16:
        torch.cuda.empty_cache()

    embedding._checkpoint_shard_loaded = True
    embedding._q4s_bf16_loaded = True
    elapsed = time.perf_counter() - t0
    log.info(
        "q4sfuse.ple_bf16: loaded %d %s PLE rows (%d shards, %.2f GiB, %d B/row) from %s in %.2fs "
        "[tp_range=%d..%d, vram_rows=%d, host_rows=%d]",
        copied_rows,
        _MODE_NAMES[mode].upper(),
        shard_count,
        (copied_rows * row_bytes) / (1 << 30),
        row_bytes,
        directory,
        elapsed,
        tp_start,
        tp_end,
        embedding._device_rows,
        embedding._host_rows,
    )
    return copied_rows


def _run_uva_forward_masked(embedding: Any, input_: torch.Tensor, mode: int) -> torch.Tensor:
    """TP-aware UVA PLE forward skipping out-of-shard PCIe reads (4x less PCIe traffic on TP=4)."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        get_masked_input_and_mask,
    )

    device_index = (
        torch.accelerator.current_device_index()
        if input_.device.index is None
        else input_.device.index
    )
    host_ptr = embedding._accelerator_weight_ptrs.get(device_index)
    if host_ptr is None:
        embedding.get_accelerator_weight(input_.device)

    input_mask = None
    masked_input = input_
    if embedding.tp_size > 1:
        masked_input, input_mask = get_masked_input_and_mask(
            input_,
            embedding.shard_indices.org_vocab_start_index,
            embedding.shard_indices.org_vocab_end_index,
            embedding.shard_indices.num_org_vocab_padding,
            embedding.shard_indices.added_vocab_start_index,
            embedding.shard_indices.added_vocab_end_index,
        )
    flat_ids = masked_input.long().reshape(-1).contiguous()
    output = torch.empty(
        (*input_.shape, embedding.embedding_dim),
        dtype=embedding._output_dtype,
        device=input_.device,
    )
    out_flat = output.reshape(-1, embedding.embedding_dim)
    if input_mask is not None:
        flat_mask = input_mask.reshape(-1).contiguous()
        torch.ops.vllm.q4s_ple_uva_gather_masked(
            flat_ids,
            flat_mask,
            out_flat,
            embedding.layer_name,
            True,
            mode,
        )
    else:
        torch.ops.vllm.q4s_ple_uva_gather(
            flat_ids,
            out_flat,
            embedding.layer_name,
            True,
            mode,
        )
    if embedding.tp_size > 1:
        return tensor_model_parallel_all_reduce(output)
    return output


def _run_uva_lookup(embedding: Any, input_: torch.Tensor, mode: int) -> torch.Tensor:
    device_index = (
        torch.accelerator.current_device_index()
        if input_.device.index is None
        else input_.device.index
    )
    host_ptr = embedding._accelerator_weight_ptrs.get(device_index)
    if host_ptr is None:
        embedding.get_accelerator_weight(input_.device)
    flat_ids = input_.reshape(-1).contiguous()
    output = torch.empty(
        (*input_.shape, embedding.embedding_dim),
        dtype=embedding._output_dtype,
        device=input_.device,
    )
    out_flat = output.reshape(-1, embedding.embedding_dim)
    if embedding._host_rows == 0 or embedding._device_rows == 0:
        torch.ops.vllm.q4s_ple_uva_gather(
            flat_ids,
            out_flat,
            embedding.layer_name,
            embedding._host_rows != 0,
            mode,
        )
    else:
        boundary = embedding._device_rows
        on_host = flat_ids >= boundary
        zero = flat_ids.new_zeros(())
        device_ids = torch.where(on_host, zero, flat_ids)
        host_ids = torch.where(on_host, flat_ids - boundary, zero)
        host_out = torch.empty_like(out_flat)
        torch.ops.vllm.q4s_ple_uva_gather(
            device_ids,
            out_flat,
            embedding.layer_name,
            False,
            mode,
        )
        torch.ops.vllm.q4s_ple_uva_gather(
            host_ids,
            host_out,
            embedding.layer_name,
            True,
            mode,
        )
        out_flat.copy_(torch.where(on_host.unsqueeze(-1), host_out, out_flat))
    return output


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    if not enabled():
        log.info("q4sfuse.ple_bf16: disabled via Q4S_PLE_PREC=off / Q4S_BF16_PLE=0 (using stock PLE)")
        return

    try:
        import vllm.models.qwen4_exp.nvidia.ple_layer as ple_mod
        from vllm.model_executor.layers.ple_offload_layer import (
            is_offload_process,
            ple_offload_enabled,
        )
        from vllm.models.qwen4_exp.common.ple import (
            PLE_SHARD_PREFIX,
            ple_host_budget_bytes,
            plan_ple_placement,
        )
        from vllm.utils.mem_utils import format_gib
    except Exception as exc:
        log.debug("q4sfuse.ple_bf16: ple_layer unavailable (%s)", exc)
        return

    _register_custom_op()

    PinnedCls = ple_mod.Qwen4ExpPinnedHostEmbedding
    NGramCls = ple_mod.Qwen4ExpNGramEmbedding

    if not getattr(PinnedCls, "_q4s_bf16_patched", False):
        orig_pinned_init = PinnedCls.__init__
        orig_materialize = PinnedCls.materialize_tables
        orig_plan = PinnedCls._plan_placement
        orig_lookup = PinnedCls.embedding_lookup
        orig_pinned_forward = PinnedCls.forward
        orig_ngram_load = NGramCls.load_weights

        def _patched_pinned_init(self, *args: Any, **kwargs: Any) -> None:
            orig_pinned_init(self, *args, **kwargs)
            self._q4s_bf16_ple = False
            self._q4s_bf16_loaded = False
            self._q4s_ple_mode: int | None = None
            mode = resolved_mode_for_nvfp4()
            if mode is None:
                return
            if not _is_q4s_pinned_table(self):
                return
            if is_offload_process() or ple_offload_enabled():
                log.warning(
                    "q4sfuse.ple_bf16: ple_offload_enabled=True (explicit offload override); "
                    "keeping stock PLE to preserve GPU/CPU worker dtype parity"
                )
                return
            self._q4s_bf16_ple = True
            self._q4s_ple_mode = mode
            self._storage_dim = _MODE_ROW_BYTES[mode]
            self._meta_weight_dtype = torch.uint8

        def _patched_plan_placement(self, device: torch.device):
            mode = getattr(self, "_q4s_ple_mode", None)
            if mode is None:
                return orig_plan(self, device)
            row_bytes = _MODE_ROW_BYTES[mode]
            total_rows = self._meta_weight_shape[0]
            table_bytes = total_rows * row_bytes
            explicit_host = ple_host_budget_bytes()
            if explicit_host is not None:
                host_budget = self._cap_derived_host_budget(explicit_host)
            else:
                host_budget = self._cap_derived_host_budget(table_bytes)
            return plan_ple_placement(
                total_rows=total_rows,
                row_bytes=row_bytes,
                host_budget_bytes=host_budget,
                vram_budget_bytes=None,
                disk_allowed=False,
            )

        def _patched_materialize_tables(self) -> None:
            mode = getattr(self, "_q4s_ple_mode", None)
            if not getattr(self, "_q4s_bf16_ple", False) or mode is None:
                return orig_materialize(self)
            if self.ple_device_table is not None:
                return
            device = torch.device("cuda", torch.accelerator.current_device_index())
            placement = self._plan_placement(device)
            row_bytes = _MODE_ROW_BYTES[mode]
            device_table = torch.empty(
                (placement.vram_rows, row_bytes),
                dtype=torch.uint8,
                device=device,
            )
            host_storage = torch.empty(
                (placement.host_rows, row_bytes),
                dtype=torch.uint8,
                device="cpu",
            )
            if placement.host_rows > 0:
                ple_mod._pin_host_tensor_exact(host_storage)
            self.ple_device_table = device_table
            self.ple_host_storage = host_storage
            self._device_rows = placement.vram_rows
            self._host_rows = placement.host_rows
            self._disk_rows = placement.disk_rows
            self._device_table_ptr = self.ple_device_table.data_ptr()
            load_ple_uva_ext()
            log.info(
                "q4sfuse.ple_bf16: %s PLE table placement: %d of %d rows in device memory "
                "(%s GiB), %d rows in pinned host memory (%s GiB), %d rows on disk (%s GiB)",
                _MODE_NAMES[mode].upper(),
                placement.vram_rows,
                placement.total_rows,
                format_gib(placement.vram_rows * row_bytes),
                placement.host_rows,
                format_gib(placement.host_rows * row_bytes),
                placement.disk_rows,
                format_gib(placement.disk_rows * row_bytes),
            )

        def _patched_embedding_lookup(
            self, input_: torch.Tensor, remote_rows: torch.Tensor | None = None
        ) -> torch.Tensor:
            mode = getattr(self, "_q4s_ple_mode", None)
            if not getattr(self, "_q4s_bf16_ple", False) or mode is None:
                return orig_lookup(self, input_, remote_rows)
            if remote_rows is not None:
                raise RuntimeError("q4sfuse.ple_bf16 does not expect remote offload rows")
            return _run_uva_lookup(self, input_, mode)

        def _patched_ngram_load_weights(
            self, weights: Iterable[tuple[str, torch.Tensor]]
        ) -> set[str]:
            embedding = getattr(self, "ngram_embedding", None)
            mode = getattr(embedding, "_q4s_ple_mode", None)
            if not getattr(embedding, "_q4s_bf16_ple", False) or mode is None:
                return orig_ngram_load(self, weights)

            loaded: set[str] = set()
            saw_any_shard = False
            filtered: list[tuple[str, torch.Tensor]] = []
            for name, loaded_weight in weights:
                if name.startswith(PLE_SHARD_PREFIX) and name.endswith(".weight"):
                    shard_text = name[len(PLE_SHARD_PREFIX) : -len(".weight")]
                    if shard_text.isdigit():
                        saw_any_shard = True
                        loaded.add("ngram_embedding.weight")
                        continue
                if name == "ngram_embedding.weight_scale":
                    with torch.no_grad():
                        embedding.weight_scale.fill_(1.0)
                    loaded.add(name)
                    continue
                filtered.append((name, loaded_weight))

            if filtered:
                loaded.update(orig_ngram_load(self, filtered))

            if saw_any_shard and not getattr(embedding, "_q4s_bf16_loaded", False):
                _load_bf16_shards_into_pinned_table(embedding, self.split_ngram_parts, mode)
                loaded.add("ngram_embedding.weight")
            return loaded

        def _patched_pinned_forward(
            self, input_: torch.Tensor, remote_rows: torch.Tensor | None = None
        ) -> torch.Tensor:
            mode = getattr(self, "_q4s_ple_mode", None)
            if (
                remote_rows is None
                and getattr(self, "_q4s_bf16_ple", False)
                and mode is not None
                and input_.is_cuda
                and getattr(self, "_host_rows", 0) > 0
                and getattr(self, "_device_rows", 0) == 0
                and getattr(self, "_disk_rows", 0) == 0
            ):
                return _run_uva_forward_masked(self, input_, mode)
            return orig_pinned_forward(self, input_, remote_rows)

        PinnedCls.__init__ = _patched_pinned_init
        PinnedCls._plan_placement = _patched_plan_placement
        PinnedCls.materialize_tables = _patched_materialize_tables
        PinnedCls.embedding_lookup = _patched_embedding_lookup
        PinnedCls.forward = _patched_pinned_forward
        NGramCls.load_weights = _patched_ngram_load_weights
        PinnedCls._q4s_bf16_patched = True

    # Hook Qwen4ExpPackedGGUFEmbedding so GGUF Q4S Q8_0 (and optional BF16/FP8-g32 override)
    # runs wholly pinned in host UVA RAM via our single-pass zero-spill CUDA kernel at ANY max_seqs!
    try:
        import vllm.models.qwen4_exp.nvidia.gguf_embedding as gguf_ple_mod
    except Exception as exc:
        log.debug("q4sfuse.ple_bf16: gguf_embedding unavailable (%s)", exc)
        gguf_ple_mod = None

    if gguf_ple_mod is not None:
        GgufCls = gguf_ple_mod.Qwen4ExpPackedGGUFEmbedding
        if not getattr(GgufCls, "_q4s_gguf_ple_patched", False):
            orig_g_init = GgufCls.__init__
            orig_g_wl = GgufCls.weight_loader
            orig_g_mat = GgufCls.materialize_tables
            orig_g_prep = GgufCls.prepare_accelerator_weight
            orig_g_lookup = GgufCls.embedding_lookup
            orig_g_forward = GgufCls.forward

            def _patched_g_init(self, *args: Any, **kwargs: Any) -> None:
                orig_g_init(self, *args, **kwargs)
                self._q4s_ple_mode: int | None = None
                self._q4s_gguf_ple_uva: bool = False
                self._q4s_gguf_override_bf16_src: bool = False

            def _patched_g_wl(self, param: Any, loaded_weight: torch.Tensor) -> None:
                if param is self.qweight_type:
                    orig_g_wl(self, param, loaded_weight)
                    if (
                        _is_q4s_pinned_table(self)
                        and not self._cpu_owned
                        and not is_offload_process()
                        and not ple_offload_enabled()
                    ):
                        mode = resolved_mode_for_gguf(self._source_type)
                        if mode is not None:
                            self._q4s_ple_mode = mode
                            self._q4s_gguf_ple_uva = True
                            self._q4s_gguf_override_bf16_src = not (
                                mode == MODE_Q8_0 and self._source_type == _GGUF_TYPE_Q8_0
                            )
                            self._storage_dim = _MODE_ROW_BYTES[mode]
                    return

                if not getattr(self, "_q4s_gguf_ple_uva", False):
                    return orig_g_wl(self, param, loaded_weight)

                mode = self._q4s_ple_mode
                assert mode is not None
                if self._q4s_gguf_override_bf16_src:
                    # Override GGUF PLE table from upstream BF16 shards (0 page faults on shard 2).
                    _load_bf16_shards_into_pinned_table(self, _Q4S_PLE_SPLIT_PARTS, mode)
                    return

                # Native GGUF Q8_0 (136 B/row) straight from mmap into exact pinned host RAM!
                self._storage_dim = _MODE_ROW_BYTES[MODE_Q8_0]
                data = (
                    loaded_weight.detach()
                    .view(torch.uint8)
                    .reshape(loaded_weight.shape[0], -1)
                )
                if data.device.type != "cpu" or data.shape[1] != self._storage_dim:
                    raise ValueError(
                        f"q4sfuse.ple_bf16: expected GGUF Q8_0 PLE width {self._storage_dim}, "
                        f"got {tuple(data.shape)}"
                    )
                if data.shape[0] < self.org_vocab_size:
                    raise ValueError("PLE GGUF table is shorter than the logical vocabulary")
                self.materialize_tables()
                assert self.ple_device_table is not None
                assert self.ple_host_storage is not None
                start = int(self.shard_indices.org_vocab_start_index)
                local = data[start : start + self.num_embeddings_per_partition]
                t0 = time.perf_counter()
                if self._device_rows > 0:
                    self.ple_device_table.copy_(local[: self._device_rows])
                if self._host_rows > 0:
                    from vllm.model_executor.kernels.ple.gguf_pinned import (
                        pinned_table_load_affinity,
                    )

                    with pinned_table_load_affinity():
                        self.ple_host_storage.copy_(
                            local[self._device_rows : self._device_rows + self._host_rows]
                        )
                self._checkpoint_shard_loaded = True
                elapsed = time.perf_counter() - t0
                log.info(
                    "q4sfuse.ple_bf16: loaded %d native GGUF Q8_0 PLE rows (%.2f GiB, 136 B/row) "
                    "in %.2fs [tp_range=%d..%d, vram_rows=%d, host_rows=%d]",
                    self._device_rows + self._host_rows,
                    ((self._device_rows + self._host_rows) * self._storage_dim) / (1 << 30),
                    elapsed,
                    start,
                    start + self.num_embeddings_per_partition,
                    self._device_rows,
                    self._host_rows,
                )

            def _patched_g_mat(self) -> None:
                if not getattr(self, "_q4s_gguf_ple_uva", False):
                    return orig_g_mat(self)
                if self._cpu_owned or self.ple_device_table is not None:
                    return
                mode = self._q4s_ple_mode
                assert mode is not None
                row_bytes = _MODE_ROW_BYTES[mode]
                device = torch.device("cuda", torch.accelerator.current_device_index())
                placement = self._plan_placement(device)
                self.ple_device_table = torch.empty(
                    (placement.vram_rows, row_bytes), dtype=torch.uint8, device=device
                )
                host_storage = torch.empty(
                    (placement.host_rows, row_bytes), dtype=torch.uint8, device="cpu"
                )
                if placement.host_rows > 0:
                    ple_mod._pin_host_tensor_exact(host_storage)
                self.ple_host_storage = host_storage
                self._device_rows = placement.vram_rows
                self._host_rows = placement.host_rows
                self._disk_rows = placement.disk_rows
                self._device_table_ptr = self.ple_device_table.data_ptr()
                load_ple_uva_ext()
                log.info(
                    "q4sfuse.ple_bf16: GGUF %s PLE placement: %d VRAM rows (%s GiB), "
                    "%d pinned host rows (%s GiB), %d disk rows",
                    _MODE_NAMES[mode].upper(),
                    placement.vram_rows,
                    format_gib(placement.vram_rows * row_bytes),
                    placement.host_rows,
                    format_gib(placement.host_rows * row_bytes),
                    placement.disk_rows,
                )

            def _patched_g_prep(self) -> None:
                if not getattr(self, "_q4s_gguf_ple_uva", False):
                    return orig_g_prep(self)
                if not self._checkpoint_shard_loaded:
                    raise ValueError("PLE GGUF packed table was not loaded")
                device = torch.device("cuda", torch.accelerator.current_device_index())
                self.get_accelerator_weight(device)
                ext = load_ple_uva_ext()
                # Quick 3-row UVA self-check for native Q8_0 parity against gguf.quants.dequantize.
                if (
                    self._q4s_ple_mode == MODE_Q8_0
                    and not self._q4s_gguf_override_bf16_src
                    and self._host_rows >= 3
                    and self.ple_host_storage is not None
                ):
                    import gguf

                    check_rows = [0, self._host_rows // 2, self._host_rows - 1]
                    ids = torch.tensor(check_rows, dtype=torch.int64, device=device)
                    out = torch.empty((3, self.embedding_dim), dtype=self._output_dtype, device=device)
                    ext.ple_uva_gather(
                        int(self._accelerator_weight_ptrs[device.index]),
                        ids,
                        out,
                        MODE_Q8_0,
                    )
                    packed = self.ple_host_storage[check_rows].numpy()
                    expected = torch.from_numpy(
                        gguf.quants.dequantize(packed, gguf.GGMLQuantizationType.Q8_0)
                    ).to(device=device, dtype=self._output_dtype)
                    max_err = float((out.float() - expected.float()).abs().max().item())
                    if max_err > 1e-3:
                        raise RuntimeError(
                            f"q4sfuse.ple_bf16: GGUF Q8_0 UVA startup self-check failed (max_err={max_err})"
                        )
                    log.info(
                        "q4sfuse.ple_bf16: GGUF Q8_0 UVA startup self-check PASSED (max_err=%.6g)",
                        max_err,
                    )

            def _patched_g_lookup(
                self, input_: torch.Tensor, remote_rows: torch.Tensor | None = None
            ) -> torch.Tensor:
                if not getattr(self, "_q4s_gguf_ple_uva", False):
                    return orig_g_lookup(self, input_, remote_rows)
                if input_.device.type == "cpu":
                    return orig_g_lookup(self, input_, remote_rows)
                if remote_rows is not None:
                    raise RuntimeError("q4sfuse.ple_bf16 GGUF UVA does not expect remote offload rows")
                assert self._q4s_ple_mode is not None
                return _run_uva_lookup(self, input_, self._q4s_ple_mode)

            def _patched_g_forward(
                self, input_: torch.Tensor, remote_rows: torch.Tensor | None = None
            ) -> torch.Tensor:
                mode = getattr(self, "_q4s_ple_mode", None)
                if (
                    remote_rows is None
                    and getattr(self, "_q4s_gguf_ple_uva", False)
                    and mode is not None
                    and input_.is_cuda
                    and getattr(self, "_host_rows", 0) > 0
                    and getattr(self, "_device_rows", 0) == 0
                    and getattr(self, "_disk_rows", 0) == 0
                ):
                    return _run_uva_forward_masked(self, input_, mode)
                return orig_g_forward(self, input_, remote_rows)

            GgufCls.__init__ = _patched_g_init
            GgufCls.weight_loader = _patched_g_wl
            GgufCls.materialize_tables = _patched_g_mat
            GgufCls.prepare_accelerator_weight = _patched_g_prep
            GgufCls.embedding_lookup = _patched_g_lookup
            GgufCls.forward = _patched_g_forward
            GgufCls._q4s_gguf_ple_patched = True

    # v1.6.1+ Layer-0/Layer-1 async PLE pinned-host prefetch compatibility & UVA acceleration:
    # Stock v1.6.1's `qwen4_exp_ple_prefetch_start` checks `isinstance(table, Qwen4ExpPinnedHostEmbedding)`
    # and runs `qwen38_ple_gather_pinned_fp8_sm70_out` (128 B/row FP8 E4M3) directly on host_ptr,
    # which would misread our Q8_0 (136B) / FP8_G32 (136B) / BF16 (256B) tables AND skips GGUF PLE!
    # Override the op's CUDA impl to dispatch our zero-spill `ple_uva_gather` on `aux_stream`
    # for BOTH NVFP4 and GGUF UVA tables (falling back to disabling prefetch if override fails).
    PLELayerCls = getattr(ple_mod, "Qwen4ExpPLELayer", None)
    if (
        PLELayerCls is not None
        and hasattr(PLELayerCls, "_supports_sm70_ple_prefetch")
        and not getattr(PLELayerCls, "_q4s_ple_prefetch_patched", False)
    ):
        orig_supports_prefetch = PLELayerCls._supports_sm70_ple_prefetch
        orig_prefetch_start = getattr(ple_mod, "qwen4_exp_ple_prefetch_start", None)
        prefetch_impl_ok = False

        if orig_prefetch_start is not None:
            try:
                from vllm.forward_context import get_forward_context
                from vllm.utils.torch_utils import vllm_lib

                # Expand upstream 64-token decode prefetch cap to 256 (covers B=16 K=7 M=128 verify).
                if int(getattr(ple_mod, "_PLE_PREFETCH_MAX_TOKENS", 64)) < 256:
                    ple_mod._PLE_PREFETCH_MAX_TOKENS = 256

                def _q4s_uva_ple_prefetch_start(
                    input_ids: torch.Tensor,
                    query_start_loc: torch.Tensor,
                    ngram_context: torch.Tensor,
                    layer_name: str,
                ) -> torch.Tensor:
                    layer = get_forward_context().no_compile_layers[layer_name]
                    ple_emb = getattr(layer, "ple_embedding", None)
                    table = getattr(ple_emb, "ngram_embedding", None)
                    is_uva = bool(
                        getattr(table, "_q4s_bf16_ple", False)
                        or getattr(table, "_q4s_gguf_ple_uva", False)
                    )
                    mode = getattr(table, "_q4s_ple_mode", None)
                    if not is_uva or mode is None:
                        return orig_prefetch_start(
                            input_ids, query_start_loc, ngram_context, layer_name
                        )
                    token = input_ids.new_empty((1,), dtype=torch.uint8)
                    state = getattr(layer, "_sm70_ple_prefetch_state", None)
                    if state is not None:
                        state["active"] = False
                    ids_1d = input_ids.reshape(-1)
                    m = int(ids_1d.shape[0])
                    max_m = int(getattr(ple_mod, "_PLE_PREFETCH_MAX_TOKENS", 256))
                    if (
                        not (1 <= m <= max_m)
                        or not ids_1d.is_cuda
                        or is_offload_process()
                        or getattr(layer, "_sm70_hcx_diagnostics", False)
                        or getattr(table, "_disk_rows", 0) != 0
                        or getattr(table, "_host_rows", 0) == 0
                        or getattr(table, "_device_rows", 0) != 0
                    ):
                        return token
                    device = ids_1d.device
                    dev_idx = (
                        torch.accelerator.current_device_index()
                        if device.index is None
                        else int(device.index)
                    )
                    host_ptr = table._accelerator_weight_ptrs.get(dev_idx)
                    if host_ptr is None:
                        table.get_accelerator_weight(device)
                        host_ptr = table._accelerator_weight_ptrs.get(dev_idx)
                    if host_ptr is None:
                        return token
                    state = ple_mod._ensure_ple_prefetch_state(
                        layer, device, ple_emb.embedding_dim, table._output_dtype
                    )
                    cur_stream = torch.cuda.current_stream(device)
                    aux_stream = state["stream"]
                    state["ev_start"].record(cur_stream)
                    out_slice = state["buf"][:m]
                    ext = load_ple_uva_ext()
                    aux_ctas = ple_aux_sms()
                    aux_smem = uva_aux_smem_bytes()
                    with torch.cuda.stream(aux_stream):
                        aux_stream.wait_event(state["ev_start"])
                        ngram_ids = ple_emb.compute_ngram_ids(
                            ids_1d, query_start_loc, ngram_context
                        )
                        input_mask = None
                        masked_input = ngram_ids
                        if table.tp_size > 1:
                            masked_input, input_mask = ple_mod.get_masked_input_and_mask(
                                ngram_ids,
                                table.shard_indices.org_vocab_start_index,
                                table.shard_indices.org_vocab_end_index,
                                table.shard_indices.num_org_vocab_padding,
                                table.shard_indices.added_vocab_start_index,
                                table.shard_indices.added_vocab_end_index,
                            )
                        flat_ids = masked_input.long().reshape(-1).contiguous()
                        out_flat = out_slice.view(-1, table.embedding_dim)
                        flat_mask = (
                            input_mask.reshape(-1).contiguous()
                            if input_mask is not None
                            else None
                        )
                        # Fused mask skip (4x less TP4 PCIe traffic) + persistent SM cap (aux_ctas)
                        # leaves 72-76 SMs free for Layer-0 GDN/MoE Tensor-Core GEMMs!
                        ext.ple_uva_gather_ex(
                            int(host_ptr),
                            flat_ids,
                            out_flat,
                            int(mode),
                            flat_mask,
                            aux_ctas,
                            aux_smem,
                        )
                        state["ev_done"].record(aux_stream)
                    state["active"] = True
                    return token

                vllm_lib.impl(
                    "qwen4_exp_ple_prefetch_start",
                    _q4s_uva_ple_prefetch_start,
                    dispatch_key="CUDA",
                    allow_override=True,
                )
                ple_mod.qwen4_exp_ple_prefetch_start = _q4s_uva_ple_prefetch_start
                prefetch_impl_ok = True
            except Exception as exc:
                log.warning(
                    "q4sfuse.ple_bf16: could not override v1.6.1 qwen4_exp_ple_prefetch_start (%s); "
                    "disabling v1.6.1 prefetch on UVA tables to guarantee correctness",
                    exc,
                )

        def _patched_supports_sm70_ple_prefetch(self: Any) -> bool:
            ple_emb = getattr(self, "ple_embedding", None)
            table = getattr(ple_emb, "ngram_embedding", None)
            is_uva = bool(
                getattr(table, "_q4s_bf16_ple", False)
                or getattr(table, "_q4s_gguf_ple_uva", False)
            )
            if is_uva:
                if not prefetch_impl_ok:
                    return False
                if getattr(self, "_sm70_hcx_diagnostics", False):
                    return False
                if getattr(ple_emb, "_is_cpu_offloaded", False):
                    return False
                return bool(
                    getattr(table, "_disk_rows", 0) == 0
                    and getattr(table, "_host_rows", 0) > 0
                    and getattr(table, "_device_rows", 0) == 0
                )
            return orig_supports_prefetch(self)

        PLELayerCls._supports_sm70_ple_prefetch = _patched_supports_sm70_ple_prefetch
        PLELayerCls._q4s_ple_prefetch_patched = True
        log.info(
            "q4sfuse.ple_bf16: hooked v1.6.1 Layer-0/Layer-1 async PLE prefetch "
            "(uva_aux_stream=%s, max_tokens=%d, sm_split=%s, aux_sms=%d, aux_smem=%d)",
            prefetch_impl_ok,
            int(getattr(ple_mod, "_PLE_PREFETCH_MAX_TOKENS", 64)),
            uva_sm_split_enabled(),
            ple_aux_sms(),
            uva_aux_smem_bytes(),
        )

    log.info(
        "q4sfuse.ple_bf16: installed SM70 UVA PLE hook (setting=%s, nvfp4=%s, gguf=%s, bf16_dir=%s)",
        ple_prec_setting(),
        active_label(is_gguf=False),
        active_label(is_gguf=True),
        bf16_ple_dir(),
    )
