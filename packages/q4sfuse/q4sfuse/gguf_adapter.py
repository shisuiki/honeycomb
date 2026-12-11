"""Unsloth Qwen4-35B-A3B-GGUF tensor adapter shim for 1Cat-vLLM v1.6.0.

Zero edits to 1Cat-vLLM site-packages. Extends `Qwen4ExpAdapter` cleanly to map
Unsloth `Qwen4-35B-A3B-GGUF` fused projections (present in `UD-Q6_K_XL`, `UD-Q8_K_XL`,
and `Q8_0`) while remaining 100% backward-compatible with split-tensor Qwen4Exp GGUFs:
  - `blk.{L}.hc_{attn,ffn}_down_inject.weight` (`[260, 8192]` -> split into
    `input_mix_weight_down.weight` `[:hc_lowrank]` + `block_inject_weight.weight` `[hc_lowrank:]`,
    dequantized to FP16 so `v1.6.0`'s `hc_ll_shard` + `enable_sm70_ll_partial_hc` activate on all 80 HC modules).
  - `blk.{L}.attn_qkv_gate.weight` (`[12288, 2048]` -> split into `in_proj_qkv` `[:8192]` +
    `in_proj_z` `[8192:]`, preserving packed `Q8_0` bytes via lossless row-wise `restore()` or
    restoring `BF16` to FP16 on `UD-Q8_K_XL`).
  - `blk.{L}.ssm_beta_alpha.weight` (`[64, 2048]` -> split into `in_proj_b` `[:32]` +
    `in_proj_a` `[32:]`, preserving packed `Q8_0` bytes or restoring `BF16` to FP16).

Opt out with `Q4S_GGUF_ADAPTER=0`.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.gguf_adapter")
except Exception:
    log = logging.getLogger("q4sfuse.gguf_adapter")

_INSTALLED = False

_FUSED_LAYER_ENTRIES: dict[str, str] = {
    "hc_attn_down_inject.weight": "attn_hyper_connection.input_mix_weight_down_block_inject.weight",
    "hc_ffn_down_inject.weight": "mlp_hyper_connection.input_mix_weight_down_block_inject.weight",
    "attn_qkv_gate.weight": "linear_attn.in_proj_qkvz.weight",
    "ssm_beta_alpha.weight": "linear_attn.in_proj_ba.weight",
}


def enabled() -> bool:
    return (os.environ.get("Q4S_GGUF_ADAPTER", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def install() -> None:
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    _INSTALLED = True

    try:
        import gguf
        from vllm.model_executor.model_loader.gguf_adapters.qwen4exp import (
            Qwen4ExpAdapter,
        )
    except Exception as exc:
        log.debug("q4sfuse.gguf_adapter: Qwen4ExpAdapter unavailable (%s)", exc)
        return

    if getattr(Qwen4ExpAdapter, "_q4s_unsloth_patched", False):
        return

    # Extend class-level layer_names without breaking split-tensor Qwen4Exp GGUFs.
    Qwen4ExpAdapter.layer_names = {**Qwen4ExpAdapter.layer_names, **_FUSED_LAYER_ENTRIES}

    orig_weights = Qwen4ExpAdapter.weights

    def _patched_weights(
        self: Any,
        tensors: dict[str, Any],
        name_map: dict[str, str],
        dtype: torch.dtype,
    ):
        regular: dict[str, str] = {}
        fused_hc_di: list[tuple[str, str]] = []
        fused_qkvz: list[tuple[str, str]] = []
        fused_ba: list[tuple[str, str]] = []
        table_entry: tuple[str, str] | None = None

        for raw, name in name_map.items():
            if name.endswith("ngram_embedding.weight"):
                table_entry = (raw, name)
            elif name.endswith(".input_mix_weight_down_block_inject.weight"):
                fused_hc_di.append((raw, name))
            elif name.endswith(".linear_attn.in_proj_qkvz.weight"):
                fused_qkvz.append((raw, name))
            elif name.endswith(".linear_attn.in_proj_ba.weight"):
                fused_ba.append((raw, name))
            else:
                regular[raw] = name

        # 1. Yield all standard tensors via upstream Qwen4ExpAdapter.
        # On 1Cat-vLLM v1.6.1+, `expand_shared_inputs` already splits `attn_qkv_gate` and
        # `ssm_beta_alpha` before `build_name_map`. On UD-Q8_K_XL where `in_proj_qkv` is BF16
        # and `in_proj_b`/`in_proj_a` are Q8_0, still promote the tiny 1 MiB `in_proj_b`/`a`
        # to FP16 so both stay on native UnquantizedLinearMethod (FP16 GDN prefill fast-path).
        floating_types = (
            gguf.GGMLQuantizationType.F32,
            gguf.GGMLQuantizationType.F16,
            gguf.GGMLQuantizationType.BF16,
        )
        dtype_to_gguf = {
            torch.float16: int(gguf.GGMLQuantizationType.F16),
            torch.float32: int(gguf.GGMLQuantizationType.F32),
            torch.bfloat16: int(gguf.GGMLQuantizationType.BF16),
        }
        pre_split_float_prefixes: set[str] = set()
        for raw, name in regular.items():
            if name.endswith(".linear_attn.in_proj_qkv.weight"):
                if tensors[raw].tensor_type in floating_types:
                    pre_split_float_prefixes.add(name.removesuffix(".in_proj_qkv.weight"))
        promote_pre_split_ba: list[tuple[str, str]] = []
        if pre_split_float_prefixes:
            filtered_regular: dict[str, str] = {}
            for raw, name in regular.items():
                if name.endswith((".linear_attn.in_proj_b.weight", ".linear_attn.in_proj_a.weight")):
                    pfx = name.rsplit(".", 2)[0]
                    if pfx in pre_split_float_prefixes and tensors[raw].tensor_type not in floating_types:
                        promote_pre_split_ba.append((raw, name))
                        continue
                filtered_regular[raw] = name
            regular = filtered_regular

        yield from orig_weights(self, tensors, regular, dtype)

        for raw, name in promote_pre_split_ba:
            yield name.removesuffix(".weight") + ".qweight_type", torch.tensor(dtype_to_gguf[dtype])
        for raw, name in promote_pre_split_ba:
            w = self.restore(name, self._dense(tensors[raw], dtype))
            yield name.removesuffix(".weight") + ".qweight", w.contiguous()

        # 1b. Emit GGUF PLE table accepting 512-padded (160,003,584) as well as 128-padded (160,003,200).
        if table_entry is not None:
            raw, name = table_entry
            tensor = tensors[raw]
            constants = self.config.gguf_ple_constants
            count = int(
                constants["ngram_heads_offsets"][-1]
                + constants["ngram_heads_vocab_sizes"][-1]
            )
            row_dim = int(self.config.ple_embed_dim) // (
                (int(self.config.ngram_size) - 1) * int(self.config.heads_per_ngram)
            )
            t_shape = [int(x) for x in tensor.shape]
            if len(t_shape) != 2 or t_shape[0] != row_dim or t_shape[1] < count:
                raise ValueError(
                    f"GGUF PLE table shape {t_shape} disagrees with hash metadata "
                    f"(expected [{row_dim}, >={count}])"
                )
            yield (
                name.removesuffix(".weight") + ".qweight_type",
                torch.tensor(int(tensor.tensor_type)),
            )
            yield (
                name.removesuffix(".weight") + ".qweight",
                torch.from_numpy(tensor.data),
            )
            prefix = name.removesuffix(".ngram_embedding.weight")
            for constant, values in constants.items():
                yield f"{prefix}.{constant}", torch.tensor(values, dtype=torch.int64)

        # 2. Emit ALL qweight_type descriptors for split linear projections BEFORE payloads.
        # Track layers whose `attn_qkv_gate` is floating-point (e.g. UD-Q8_K_XL BF16 GDN):
        # promoting their tiny `[64, 2048]` `ssm_beta_alpha` (1.0 MiB/GPU total across 30 layers)
        # losslessly from Q8_0 -> FP16 lets BOTH `in_proj_qkvz` and `in_proj_ba` become native
        # `UnquantizedLinearMethod`, unlocking 1Cat-vLLM's fused zero-copy strided FP16 GDN
        # prefill with HC AllGather overlap (`_linear2_with_ag_overlap`).
        float_qkvz_prefixes: set[str] = set()
        for raw, name in fused_qkvz:
            tensor = tensors[raw]
            is_float = tensor.tensor_type in floating_types
            prefix = name.removesuffix(".in_proj_qkvz.weight")
            if is_float:
                float_qkvz_prefixes.add(prefix)
            st = dtype_to_gguf[dtype] if is_float else int(tensor.tensor_type)
            yield prefix + ".in_proj_qkv.qweight_type", torch.tensor(st)
            yield prefix + ".in_proj_z.qweight_type", torch.tensor(st)

        for raw, name in fused_ba:
            tensor = tensors[raw]
            prefix = name.removesuffix(".in_proj_ba.weight")
            promote_fp = (tensor.tensor_type in floating_types) or (prefix in float_qkvz_prefixes)
            st = dtype_to_gguf[dtype] if promote_fp else int(tensor.tensor_type)
            yield prefix + ".in_proj_b.qweight_type", torch.tensor(st)
            yield prefix + ".in_proj_a.qweight_type", torch.tensor(st)

        # 3. Emit fused HyperConnection down+inject splits as FP16 (enables hc_ll_shard + LL HCX).
        lora_rank = int(self.config.hc_lowrank)
        hc_count = int(self.config.hc_count)
        for raw, name in fused_hc_di:
            tensor = tensors[raw]
            w = self._dense(tensor, dtype)
            if int(w.shape[0]) != lora_rank + hc_count:
                raise ValueError(
                    f"q4sfuse.gguf_adapter: unexpected {raw} shape {tuple(w.shape)} "
                    f"(expected rows={lora_rank + hc_count})"
                )
            prefix = name.removesuffix(".input_mix_weight_down_block_inject.weight")
            yield prefix + ".input_mix_weight_down.weight", w[:lora_rank].contiguous()
            yield prefix + ".block_inject_weight.weight", w[lora_rank:].contiguous()

        # 4. Emit fused GDN in_proj_qkvz -> (in_proj_qkv, in_proj_z) with lossless dim=0 restore.
        qk_dim = int(self.config.linear_key_head_dim) * int(self.config.linear_num_key_heads) * 2
        v_dim = int(self.config.linear_value_head_dim) * int(self.config.linear_num_value_heads)
        qkv_rows = qk_dim + v_dim
        z_rows = v_dim
        for raw, name in fused_qkvz:
            tensor = tensors[raw]
            is_float = tensor.tensor_type in floating_types
            w = self._dense(tensor, dtype) if is_float else torch.from_numpy(tensor.data.copy())
            if int(w.shape[0]) != qkv_rows + z_rows:
                raise ValueError(
                    f"q4sfuse.gguf_adapter: unexpected {raw} shape {tuple(w.shape)} "
                    f"(expected rows={qkv_rows + z_rows})"
                )
            prefix = name.removesuffix(".in_proj_qkvz.weight")
            w_qkv = self.restore(prefix + ".in_proj_qkv.weight", w[:qkv_rows])
            w_z = self.restore(prefix + ".in_proj_z.weight", w[qkv_rows : qkv_rows + z_rows])
            yield prefix + ".in_proj_qkv.qweight", w_qkv.contiguous()
            yield prefix + ".in_proj_z.qweight", w_z.contiguous()

        # 5. Emit fused GDN in_proj_ba -> (in_proj_b, in_proj_a) with lossless dim=0 restore.
        nv = int(self.config.linear_num_value_heads)
        for raw, name in fused_ba:
            tensor = tensors[raw]
            prefix = name.removesuffix(".in_proj_ba.weight")
            promote_fp = (tensor.tensor_type in floating_types) or (prefix in float_qkvz_prefixes)
            w = self._dense(tensor, dtype) if promote_fp else torch.from_numpy(tensor.data.copy())
            if int(w.shape[0]) != 2 * nv:
                raise ValueError(
                    f"q4sfuse.gguf_adapter: unexpected {raw} shape {tuple(w.shape)} "
                    f"(expected rows={2 * nv})"
                )
            w_b = self.restore(prefix + ".in_proj_b.weight", w[:nv])
            w_a = self.restore(prefix + ".in_proj_a.weight", w[nv : 2 * nv])
            yield prefix + ".in_proj_b.qweight", w_b.contiguous()
            yield prefix + ".in_proj_a.qweight", w_a.contiguous()

    Qwen4ExpAdapter.weights = _patched_weights
    Qwen4ExpAdapter._q4s_unsloth_patched = True

    # Guard 1Cat-vLLM v1.6.0's FP16-only GDN prefill fast-path against quantized
    # GGUF in_proj_qkvz / in_proj_ba layers (which hold qweight / _q4s_q8_0_q, not .weight).
    try:
        import vllm._prefill_custom_ops as _pco

        if hasattr(_pco, "maybe_gdn_input_prefill") and not getattr(
            _pco.maybe_gdn_input_prefill, "_q4s_gguf_guarded", False
        ):
            _orig_gdn_in = _pco.maybe_gdn_input_prefill

            def _guarded_gdn_input_prefill(
                attn: Any,
                hidden_states: torch.Tensor,
                num_tokens: int,
                side: Any,
                layer_name: str,
            ):
                if (
                    getattr(getattr(attn, "in_proj_qkvz", None), "weight", None) is None
                    or getattr(getattr(attn, "in_proj_ba", None), "weight", None) is None
                ):
                    return None
                return _orig_gdn_in(attn, hidden_states, num_tokens, side, layer_name)

            _guarded_gdn_input_prefill._q4s_gguf_guarded = True  # type: ignore[attr-defined]
            _pco.maybe_gdn_input_prefill = _guarded_gdn_input_prefill
    except Exception:
        pass

    # Guard 1Cat-vLLM v1.6.1's stock FP8-only PLE prefetch against packed GGUF tables
    # when q4sfuse.ple_bf16's native Q8_0 UVA prefetch hook is disabled (Q4S_PLE_PREC=off).
    try:
        import vllm.models.qwen4_exp.nvidia.ple_layer as _ple_mod

        _PLELayerCls = getattr(_ple_mod, "Qwen4ExpPLELayer", None)
        if (
            _PLELayerCls is not None
            and hasattr(_PLELayerCls, "_supports_sm70_ple_prefetch")
            and not getattr(_PLELayerCls, "_q4s_gguf_prefetch_guarded", False)
        ):
            _orig_supports_prefetch = _PLELayerCls._supports_sm70_ple_prefetch

            def _guarded_supports_sm70_ple_prefetch(self: Any) -> bool:
                ple_emb = getattr(self, "ple_embedding", None)
                table = getattr(ple_emb, "ngram_embedding", None) if ple_emb is not None else None
                if (
                    table is not None
                    and not hasattr(table, "weight_scale")
                    and getattr(table, "_q4s_uva_table", None) is None
                ):
                    return False
                return _orig_supports_prefetch(self)

            _PLELayerCls._supports_sm70_ple_prefetch = _guarded_supports_sm70_ple_prefetch
            _PLELayerCls._q4s_gguf_prefetch_guarded = True
    except Exception:
        pass

    log.info(
        "q4sfuse.gguf_adapter: enabled Unsloth Qwen4-35B-A3B-GGUF fused tensor adapter "
        "(hc_*_down_inject, attn_qkv_gate, ssm_beta_alpha)"
    )
