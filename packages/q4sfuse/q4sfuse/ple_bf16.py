"""BF16 pinned-host PLE (Engram) loader and SM70 UVA gather hook for Qwen4-35B-A3B (Q4S).

Replaces the checkpoint's single-global-scale FP8 E4M3FN PLE n-gram table
(`160,003,584 x 128`, `19.07 GiB` total) with the exact upstream BF16 shards
from `Qwen/Qwen4-35B-A3B` (`model-00001..00011-of-00033.safetensors`,
`38.15 GiB` raw BF16 = `9.54 GiB` per TP4 rank in exact page-locked host RAM):
  - Zero edits to `1Cat-vLLM` site-packages.
  - Zero modifications to `/data/models/Qwen4-35B-A3B-NVFP4/`.
  - Zero GPU VRAM cost (`0` device rows, `40,000,896` pinned host rows/rank,
    `0` disk rows -> QSA KV capacity unchanged).
  - Bit-exact IEEE-754 BF16 -> FP32 -> FP16 conversion inside an opaque custom
    op (`torch.ops.vllm.q4s_ple_bf16_pinned_gather`) over UVA for BOTH prefill
    and decode (CUDA-graph & TorchInductor/AOT-compile safe; no `PleOffloadWorker`
    subprocess or double RAM copy needed).
  - Completely inert for non-Q4S models (Q27, Q38S, Inkling-2-Mini) and cleanly
    reversible with `Q4S_BF16_PLE=0`.

Environment variables:
  - `Q4S_BF16_PLE`: `"1"` (default) enables BF16 PLE whenever `Q4S_BF16_PLE_DIR`
    has all 11 upstream BF16 PLE shards; `"0"` opts out back to checkpoint FP8 PLE.
  - `Q4S_BF16_PLE_DIR`: path to directory holding `model.safetensors.index.json`
    and `model-00001-of-00033.safetensors` .. `model-00011-of-00033.safetensors`
    (default `/data/models/Qwen4-35B-A3B-BF16-PLE`).
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import torch

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.ple_bf16")
except Exception:
    log = logging.getLogger("q4sfuse.ple_bf16")

_INSTALLED = False
_OP_REGISTERED = False

DEFAULT_BF16_PLE_DIR = "/data/models/Qwen4-35B-A3B-BF16-PLE"
_Q4S_PLE_ORG_VOCAB_SIZE = 160_003_584
_Q4S_PLE_HEAD_DIM = 128
_Q4S_PLE_SPLIT_PARTS = 128
_BF16_PLE_HOST_GIB_DEFAULT = 9.6


def enabled() -> bool:
    return (os.environ.get("Q4S_BF16_PLE", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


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
        idx_text = key.split(marker, 1)[1][:-len(".weight")]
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


def is_active() -> bool:
    """True when BF16 PLE is enabled and all 11 upstream BF16 PLE shards are present."""
    if not enabled():
        return False
    return _load_bf16_shard_map(bf16_ple_dir()) is not None


def _is_q4s_pinned_table(embedding: Any) -> bool:
    return (
        int(getattr(embedding, "org_vocab_size", 0)) == _Q4S_PLE_ORG_VOCAB_SIZE
        and int(getattr(embedding, "embedding_dim", 0)) == _Q4S_PLE_HEAD_DIM
    )


def _register_custom_op() -> None:
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    _OP_REGISTERED = True

    import triton
    import triton.language as tl
    from vllm.forward_context import get_forward_context
    from vllm.utils.torch_utils import direct_register_custom_op

    @triton.jit
    def _gather_ple_bf16_from_pinned_kernel(
        weight_ptr,
        ids_ptr,
        output_ptr,
        embedding_dim: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Gather one BF16 PLE row per program from pinned host/device memory -> FP16."""
        row_idx = tl.program_id(0)
        local_idx = tl.load(ids_ptr + row_idx).to(tl.int64)
        offsets = tl.arange(0, BLOCK_D)
        mask = offsets < embedding_dim
        i16_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.int16))
        raw = tl.load(
            i16_ptr + local_idx * embedding_dim + offsets,
            mask=mask,
            other=0,
        )
        # Exact IEEE-754 BF16 -> FP32 bitcast (upper 16 bits of float32), then -> FP16.
        bits = (raw.to(tl.int32) & 0xFFFF) << 16
        values = bits.to(tl.float32, bitcast=True).to(tl.float16)
        tl.store(output_ptr + row_idx * embedding_dim + offsets, values, mask=mask)

    def q4s_ple_bf16_pinned_gather(
        input_ids: torch.Tensor,
        output: torch.Tensor,
        layer_name: str,
        use_host_table: bool,
        embedding_dim: int,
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
            weight_ptr = table._accelerator_weight_ptrs[device_index]
        else:
            weight_ptr = table._device_table_ptr
        block_d = triton.next_power_of_2(embedding_dim)
        _gather_ple_bf16_from_pinned_kernel[(input_ids.numel(),)](
            weight_ptr,
            input_ids,
            output,
            embedding_dim=embedding_dim,
            BLOCK_D=block_d,
            num_warps=4,
        )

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


def _load_bf16_shards_into_pinned_table(embedding: Any, split_ngram_parts: int) -> int:
    """Load only this TP rank's overlapping BF16 PLE shards directly from disk."""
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

    tp_start = int(embedding.shard_indices.org_vocab_start_index)
    tp_end = int(embedding.shard_indices.org_vocab_end_index)
    org_vocab_size = int(embedding.org_vocab_size)
    shard_size = (org_vocab_size + split_ngram_parts - 1) // split_ngram_parts

    # Group only shards that overlap [tp_start, tp_end) by safetensors file so
    # each TP rank reads only its ~9.54 GiB subset (2-3 files instead of all 11).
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
                raw_i16 = tensor.contiguous().view(torch.int16)
                copied_rows += copy_ple_embedding_shard_tiers_(
                    tiers,
                    raw_i16,
                    checkpoint_start=checkpoint_start,
                    tp_start=tp_start,
                    tp_end=tp_end,
                )
                shard_count += 1

    embedding._checkpoint_shard_loaded = True
    embedding._q4s_bf16_loaded = True
    elapsed = time.perf_counter() - t0
    log.info(
        "q4sfuse.ple_bf16: loaded %d BF16 PLE rows (%d shards, %.2f GiB) from %s in %.2fs "
        "[tp_range=%d..%d, vram_rows=%d, host_rows=%d]",
        copied_rows,
        shard_count,
        (copied_rows * embedding.embedding_dim * 2) / (1 << 30),
        directory,
        elapsed,
        tp_start,
        tp_end,
        embedding._device_rows,
        embedding._host_rows,
    )
    return copied_rows


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    if not enabled():
        log.info("q4sfuse.ple_bf16: disabled via Q4S_BF16_PLE=0 (using checkpoint FP8 PLE)")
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

    if getattr(PinnedCls, "_q4s_bf16_patched", False):
        return

    orig_pinned_init = PinnedCls.__init__
    orig_materialize = PinnedCls.materialize_tables
    orig_plan = PinnedCls._plan_placement
    orig_lookup = PinnedCls.embedding_lookup
    orig_ngram_load = NGramCls.load_weights

    def _patched_pinned_init(self, *args: Any, **kwargs: Any) -> None:
        orig_pinned_init(self, *args, **kwargs)
        self._q4s_bf16_ple = False
        self._q4s_bf16_loaded = False
        if not is_active():
            return
        if not _is_q4s_pinned_table(self):
            return
        if is_offload_process() or ple_offload_enabled():
            log.warning(
                "q4sfuse.ple_bf16: ple_offload_enabled=True (explicit offload override); "
                "keeping checkpoint FP8 PLE to preserve GPU/CPU worker dtype parity"
            )
            return
        self._q4s_bf16_ple = True
        # 2 bytes per BF16 element -> 256 B/row (9.54 GiB/rank across 40,000,896 rows)
        self._storage_dim = self.embedding_dim * 2
        self._meta_weight_dtype = torch.int16

    def _patched_plan_placement(self, device: torch.device):
        if not getattr(self, "_q4s_bf16_ple", False):
            return orig_plan(self, device)
        row_bytes = self.embedding_dim * 2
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
        if not getattr(self, "_q4s_bf16_ple", False):
            return orig_materialize(self)
        if self.ple_device_table is not None:
            return
        device = torch.device("cuda", torch.accelerator.current_device_index())
        placement = self._plan_placement(device)
        device_table = torch.empty(
            (placement.vram_rows, self.embedding_dim),
            dtype=torch.int16,
            device=device,
        )
        host_storage = torch.empty(
            (placement.host_rows, self.embedding_dim),
            dtype=torch.int16,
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
        row_bytes = self.embedding_dim * 2
        log.info(
            "q4sfuse.ple_bf16: BF16 PLE table placement: %d of %d rows in device memory "
            "(%s GiB), %d rows in pinned host memory (%s GiB), %d rows on disk (%s GiB)",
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
        if not getattr(self, "_q4s_bf16_ple", False):
            return orig_lookup(self, input_, remote_rows)
        if remote_rows is not None:
            raise RuntimeError("q4sfuse.ple_bf16 does not expect remote offload rows")
        device_index = (
            torch.accelerator.current_device_index()
            if input_.device.index is None
            else input_.device.index
        )
        host_ptr = self._accelerator_weight_ptrs.get(device_index)
        if host_ptr is None:
            self.get_accelerator_weight(input_.device)
        flat_ids = input_.reshape(-1).contiguous()
        output = torch.empty(
            (*input_.shape, self.embedding_dim),
            dtype=self._output_dtype,
            device=input_.device,
        )
        out_flat = output.reshape(-1, self.embedding_dim)
        if self._host_rows == 0 or self._device_rows == 0:
            torch.ops.vllm.q4s_ple_bf16_pinned_gather(
                flat_ids,
                out_flat,
                self.layer_name,
                self._host_rows != 0,
                self.embedding_dim,
            )
        else:
            boundary = self._device_rows
            on_host = flat_ids >= boundary
            zero = flat_ids.new_zeros(())
            device_ids = torch.where(on_host, zero, flat_ids)
            host_ids = torch.where(on_host, flat_ids - boundary, zero)
            host_out = torch.empty_like(out_flat)
            torch.ops.vllm.q4s_ple_bf16_pinned_gather(
                device_ids,
                out_flat,
                self.layer_name,
                False,
                self.embedding_dim,
            )
            torch.ops.vllm.q4s_ple_bf16_pinned_gather(
                host_ids,
                host_out,
                self.layer_name,
                True,
                self.embedding_dim,
            )
            out_flat.copy_(torch.where(on_host.unsqueeze(-1), host_out, out_flat))
        return output

    def _patched_ngram_load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        embedding = getattr(self, "ngram_embedding", None)
        if not getattr(embedding, "_q4s_bf16_ple", False):
            return orig_ngram_load(self, weights)

        # Pass non-shard weights (hash multipliers/offsets/vocab_sizes) through
        # the original loader while skipping FP8 shard & scale weights from the
        # NVFP4 checkpoint (zero disk page faults on the 19.07 GiB FP8 shards!).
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
            _load_bf16_shards_into_pinned_table(embedding, self.split_ngram_parts)
            loaded.add("ngram_embedding.weight")
        return loaded

    PinnedCls.__init__ = _patched_pinned_init
    PinnedCls._plan_placement = _patched_plan_placement
    PinnedCls.materialize_tables = _patched_materialize_tables
    PinnedCls.embedding_lookup = _patched_embedding_lookup
    NGramCls.load_weights = _patched_ngram_load_weights
    PinnedCls._q4s_bf16_patched = True

    active = is_active()
    log.info(
        "q4sfuse.ple_bf16: installed BF16 pinned-host PLE hook (active=%s, dir=%s)",
        active,
        bf16_ple_dir(),
    )
