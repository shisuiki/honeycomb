# SPDX-License-Identifier: Apache-2.0
"""Inkling2 relative-bias GQA attention & 1Cat-vLLM v1.5.4 backend for Volta sm_70."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    SlidingWindowSpec,
)

from .configs import Inkling2ModelConfig
from .conv_state import Inkling2ShortConv, InklingConvState, K_STREAM, V_STREAM, conv_metadata
from .ops.attention_sm70 import (
    MODE_OUT_LSE,
    gate_sink,
    plan_decode_attention,
    rel_attention,
    rel_decode_attention,
)
from .ops.attn_rel_dec_cuda import (
    load_attn_rel_dec_ext,
    plan_rel_decode_splits,
    preallocate_workspace as preallocate_attn_workspace,
    rel_decode_attention_cuda,
)
from .ops.attn_rel_dec2_cuda import (
    load_attn_rel_dec2_ext,
    plan_dec2_splits,
    preallocate_dec2_workspace,
    rel_decode_attention2_cuda,
    supports_dec2,
    usable_dec2,
)
from .ops.attn_rel_k8v4_cuda import (
    HALF_B as K8V4_HALF_B,
    ensure_exact_pool as ensure_k8v4_exact_pool,
    get_k8v4_linear_slots,
    k8v4_global_enabled,
    k8v4_h32_enabled,
    k8v4_recent_cfg,
    k8v4_scatter_write_cuda,
    k8v4_sinks_cfg,
    load_attn_rel_k8v4_ext,
    register_k8v4_owner,
    rel_k8v4_decode_attention_cuda,
    rel_k8v4_prefill_wmma_cuda,
)
from .ops.attn_rel_k6v4_cuda import (
    HALF_B as K6V4_HALF_B,
    ensure_exact_pool as ensure_k6v4_exact_pool,
    get_k6v4_linear_slots,
    get_pass_seeds as get_k6v4_pass_seeds,
    k6v4_global_enabled,
    k6v4_recent_cfg,
    k6v4_scatter_write_cuda,
    k6v4_sinks_cfg,
    load_attn_rel_k6v4_ext,
    register_k6v4_owner,
    rel_k6v4_decode_attention_cuda,
    rel_k6v4_prefill_wmma_cuda,
)
from .ops.attn_rel_ts_qjl2_cuda import (
    HALF_B as TS_QJL2_HALF_B,
    HOST_PREC_K6V4 as TS_QJL2_HOST_K6V4,
    ensure_ts_pool,
    get_pass_seeds as get_ts_pass_seeds,
    get_ts_linear_slots,
    get_ts_stage_ws,
    load_attn_rel_ts_qjl2_ext,
    prec_name as ts_qjl2_prec_name,
    register_ts_owner,
    rel_ts_qjl2_decode_attention_cuda,
    rel_ts_qjl2_prefill_wmma_cuda,
    ts_qjl2_global_enabled,
    ts_qjl2_host_prec_cfg,
    ts_qjl2_hot_mb_cfg,
    ts_qjl2_recent_cfg,
    ts_qjl2_refine_eps_cfg,
    ts_qjl2_refine_max_k_cfg,
    ts_qjl2_refine_mode_cfg,
    ts_qjl2_scatter_write_cuda,
    ts_qjl2_sinks_cfg,
    ts_qjl2_top_frac_cfg,
)
from .ops.attn_rel_pf_cuda import (
    load_attn_rel_pf_ext,
    rel_prefill_attention_cuda,
)
from .ops.attn_rel_pf_wmma_cuda import (
    clip_qr,
    load_attn_rel_pf_wmma_ext,
    rel_prefill_attention_wmma_cuda,
    supports_prefill_wmma,
)
from .ops.fp8_dense_cuda import (
    fp8_enabled_tiers,
    fp8_qpn8_linear,
    fp8_qpn8_linear_qkv3,
    get_fp8_safetensors,
    load_fp8_dense_ext,
    preallocate_fp8_dequant_ws,
    prepare_qpn8_weight,
)
from .ops.sconv import (
    attention_prologue,
    kv_conv_prologue,
    qr_clip_rel_only,
    shift_rel_proj,
)

log = init_logger("vllm.inkling_v100.attention")
_GLOBAL_OPT_LOGGED = False


@dataclass
class Inkling2AttentionMetadata(AttentionMetadata):
    num_actual_tokens: int
    max_query_len: int
    query_start_loc: torch.Tensor  # [num_reqs + 1] int32
    seq_lens: torch.Tensor  # [num_reqs] int32
    block_table: torch.Tensor  # [num_reqs, max_blocks] int32
    slot_mapping: torch.Tensor  # [T] int64
    num_decode_reqs: int = 0
    num_prefill_reqs: int = 0
    num_decode_tokens: int = 0
    num_prefill_tokens: int = 0


class Inkling2AttentionMetadataBuilder(AttentionMetadataBuilder[Inkling2AttentionMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Inkling2AttentionMetadata:
        cm = common_attn_metadata
        thresh = self.reorder_batch_threshold or 1
        if cm.max_query_len <= thresh:
            n_dec_r, n_pf_r, n_dec_t, n_pf_t = (
                cm.num_reqs,
                0,
                cm.num_actual_tokens,
                0,
            )
        else:
            n_dec_r, n_pf_r, n_dec_t, n_pf_t = split_decodes_and_prefills(
                cm, decode_threshold=thresh
            )
        return Inkling2AttentionMetadata(
            num_actual_tokens=cm.num_actual_tokens,
            max_query_len=cm.max_query_len,
            query_start_loc=cm.query_start_loc,
            seq_lens=cm.seq_lens,
            block_table=cm.block_table_tensor,
            slot_mapping=cm.slot_mapping,
            num_decode_reqs=n_dec_r,
            num_prefill_reqs=n_pf_r,
            num_decode_tokens=n_dec_t,
            num_prefill_tokens=n_pf_t,
        )


class Inkling2AttentionBackend(AttentionBackend):
    """Standalone 1Cat-vLLM v1.5.4 backend for Inkling2 relative-bias attention on sm_70."""

    @staticmethod
    def get_name() -> str:
        return "INKLING2_REL_SM70"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError("Inkling2Attention runs its own sm_70 kernels directly.")

    @staticmethod
    def get_builder_cls() -> type[Inkling2AttentionMetadataBuilder]:
        return Inkling2AttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        # [num_blocks, 2, block_size, num_kv_heads, head_size]
        # -> key_cache = kv_cache[:, 0], value_cache = kv_cache[:, 1]
        # both have shape [num_blocks, block_size, num_kv_heads, head_size], stride(3)==1!
        return (num_blocks, 2, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int]:
        return [16, 32, 48, 64, 80, 96, 128, 160, 176, 192, 256]

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (40, 64, 84, 100, 128, 160, 176, 192, 256)

    @classmethod
    def supports_dtype(cls, dtype: torch.dtype) -> bool:
        return dtype in (torch.float16, torch.bfloat16)

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype) -> bool:
        return kv_cache_dtype in (None, "auto", "float16", "half", "fp8", "fp8_e4m3")

    @classmethod
    def supports_compute_capability(cls, capability) -> bool:
        return True


def _make_kv_cache_spec(
    vllm_config: VllmConfig,
    num_kv_heads: int,
    head_dim: int,
    sliding_window: int | None,
) -> KVCacheSpec:
    kv_dtype = kv_cache_dtype_str_to_dtype(
        vllm_config.cache_config.cache_dtype, vllm_config.model_config
    )
    if kv_dtype == torch.bfloat16:
        kv_dtype = torch.float16
    bs = vllm_config.cache_config.block_size
    # Align local SWA (512 B/tok, power-of-2 block_size) and compressed global KV page bytes
    # so vLLM's unified hybrid pool realizes real global KV capacity gains (<6% trailing pad).
    if kv_dtype in (torch.uint8, torch.float8_e4m3fn):
        if ts_qjl2_global_enabled():
            # 64 * 512 B = 32,768 B (local) vs 192 * 160 B = 30,720 B (global TS-QJL2 -> exact 3.00x, lcm=192, 93.75% util)
            bs = 64 if sliding_window is not None else 192
        elif k6v4_global_enabled():
            # 64 * 512 B = 32,768 B (local) vs 96 * 336 B = 32,256 B (global K6V4 -> exact 1.50x, lcm=192, 98.4% util)
            bs = 64 if sliding_window is not None else 96
        elif k8v4_global_enabled():
            # 64 * 512 B = 32,768 B (local) vs 80 * 400 B = 32,000 B (global K8V4 -> 1.25x, lcm=320)
            bs = 64 if sliding_window is not None else 80
    if sliding_window is not None:
        return SlidingWindowSpec(
            block_size=bs,
            num_kv_heads=num_kv_heads,
            head_size=head_dim,
            dtype=kv_dtype,
            sliding_window=sliding_window,
        )
    return FullAttentionSpec(
        block_size=bs,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        dtype=kv_dtype,
    )


class Inkling2AttentionPassCache(nn.Module, AttentionLayerBase):
    """Per-pass KV cache owner for loop core layers (`pass_idx >= 1`)."""

    def __init__(
        self,
        prefix: str,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sliding_window: int | None,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.sliding_window = sliding_window
        self.kv_cache = torch.tensor([])
        forward_context = get_current_vllm_config().compilation_config
        if prefix in forward_context.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        forward_context.static_forward_context[prefix] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2AttentionBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return _make_kv_cache_spec(
            vllm_config, self.num_kv_heads, self.head_dim, self.sliding_window
        )


class Inkling2Attention(nn.Module, AttentionLayerBase):
    """Inkling2 attention on Volta sm_70 (FP16 compute, FP16 or unit-scale FP8 E4M3 KV)."""

    def __init__(
        self,
        config: Inkling2ModelConfig,
        is_local: bool,
        conv_state: InklingConvState,
        prefix: str,
        pass_conv_states: tuple[InklingConvState, ...] = (),
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.is_local = is_local
        num_heads = (
            config.swa_num_attention_heads if is_local else config.num_attention_heads
        )
        num_kv_heads = (
            config.swa_num_key_value_heads if is_local else config.num_key_value_heads
        )
        self.head_dim = config.swa_head_dim if is_local else config.head_dim
        self.d_rel = config.d_rel
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self._fp8_attn = False
        self._fp8_qkvr: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
        self._fp8_qside: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
        self._fp8_k: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
        self._fp8_v: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
        self._fp8_wo: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
        self._fp8_fused_splits: list[int] | None = None
        assert num_heads % tp_size == 0 and num_kv_heads % tp_size == 0
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = num_kv_heads // tp_size
        self.scaling = self.head_dim**-0.5
        self.sliding_window = config.sliding_window_size
        self.rel_extent = config.sliding_window_size if is_local else config.rel_extent
        self.qk_clip = config.qk_l2_clip_threshold
        self.rel_clip = config.rel_l2_clip_threshold
        self.eps = config.rms_norm_eps

        q_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        self.split_sizes = [
            q_size,
            self.num_heads * self.d_rel,
            q_size,
            self.num_heads,
            kv_size,
            kv_size,
        ]
        q_side = sum(self.split_sizes[:4])
        self.q_side_splits = [*self.split_sizes[:4], -q_side % 8]
        pad_size = -sum(self.split_sizes) % 8
        if pad_size:
            self.split_sizes.append(pad_size)

        self.qkvr = MergedColumnParallelLinear(
            config.hidden_size,
            [size * tp_size for size in self.split_sizes],
            bias=False,
            params_dtype=torch.float16,
            prefix=f"{prefix}.qkvr",
        )
        self.wo_ud = RowParallelLinear(
            q_size * tp_size,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            params_dtype=torch.float16,
            prefix=f"{prefix}.wo_ud",
        )
        self.rel_logits_proj = nn.Parameter(
            torch.empty(self.d_rel, self.rel_extent, dtype=torch.float16),
            requires_grad=False,
        )
        self.q_scale = nn.Parameter(
            torch.empty(self.num_heads, self.head_dim, dtype=torch.float16),
            requires_grad=False,
        )
        self.r_scale = nn.Parameter(
            torch.empty(self.num_heads, self.d_rel, dtype=torch.float16),
            requires_grad=False,
        )
        for param in (self.q_scale, self.r_scale):
            set_weight_attrs(
                param,
                {
                    "weight_loader": lambda p, w, r=tp_rank: p.data.copy_(
                        w.narrow(0, r * p.shape[0], p.shape[0]).to(p.dtype)
                    )
                },
            )
        set_weight_attrs(
            self.rel_logits_proj,
            {"weight_loader": lambda p, w: p.data.copy_(w.to(p.dtype))},
        )

        vllm_config = get_current_vllm_config()
        spec = vllm_config.speculative_config
        self.max_decode_query_len = 1 + (0 if spec is None else spec.num_speculative_tokens)
        cache_dtype = vllm_config.cache_config.cache_dtype
        self.fp8_kv = cache_dtype in ("fp8", "fp8_e4m3")

        # Optional composable global-KV optimizations:
        #   - INKLING_ELR_GLOBAL_KV=1: ELR Last-Loop KV sharing on looped global layers (L11, L17)
        #   - INKLING_K8V4=1: Global K8V4 paged KV (400 B/tok, 1.28x vs FP8; optional H32 + ExactVPool)
        #   - INKLING_K6V4=1: Global TurboQuant K6V4 paged KV (336 B/tok, 1.524x vs FP8, exact 1.50x 64/96 + ExactVPool)
        #   - INKLING_TS_QJL2=1: Global Tiered TS-QJL2(K6V4) paged KV (160 B/tok, 3.20x vs FP8, exact 3.00x 64/192)
        self.elr_global_kv = (not is_local) and (
            (os.environ.get("INKLING_ELR_GLOBAL_KV", "0") or "0").strip() not in ("", "0", "false", "False")
        )
        self.use_k8v4 = (not is_local) and k8v4_global_enabled()
        self.use_k6v4 = (not is_local) and k6v4_global_enabled()
        self.use_ts_qjl2 = (not is_local) and ts_qjl2_global_enabled()
        if int(self.use_k8v4) + int(self.use_k6v4) + int(self.use_ts_qjl2) > 1:
            raise ValueError("INKLING_K8V4=1, INKLING_K6V4=1, and INKLING_TS_QJL2=1 are mutually exclusive")
        if self.use_k8v4:
            if not self.fp8_kv:
                raise ValueError("INKLING_K8V4=1 requires --kv-cache-dtype fp8")
            if not (self.num_heads == 6 and self.num_kv_heads == 2 and self.head_dim == 128):
                raise ValueError(
                    f"INKLING_K8V4=1 requires TP4 Inkling2 global shape "
                    f"(num_heads=6, num_kv_heads=2, head_dim=128), got "
                    f"({self.num_heads}, {self.num_kv_heads}, {self.head_dim})"
                )
        if self.use_k6v4:
            if not self.fp8_kv:
                raise ValueError("INKLING_K6V4=1 requires --kv-cache-dtype fp8")
            if not (self.num_heads == 6 and self.num_kv_heads == 2 and self.head_dim == 128):
                raise ValueError(
                    f"INKLING_K6V4=1 requires TP4 Inkling2 global shape "
                    f"(num_heads=6, num_kv_heads=2, head_dim=128), got "
                    f"({self.num_heads}, {self.num_kv_heads}, {self.head_dim})"
                )
        if self.use_ts_qjl2:
            if not self.fp8_kv:
                raise ValueError("INKLING_TS_QJL2=1 requires --kv-cache-dtype fp8")
            if not (self.num_heads == 6 and self.num_kv_heads == 2 and self.head_dim == 128):
                raise ValueError(
                    f"INKLING_TS_QJL2=1 requires TP4 Inkling2 global shape "
                    f"(num_heads=6, num_kv_heads=2, head_dim=128), got "
                    f"({self.num_heads}, {self.num_kv_heads}, {self.head_dim})"
                )
        self._k8v4_h32 = k8v4_h32_enabled() if self.use_k8v4 else False
        self._k8v4_sinks = k8v4_sinks_cfg() if self.use_k8v4 else 0
        self._k8v4_recent = k8v4_recent_cfg() if self.use_k8v4 else 0
        self._k8v4_pools: dict[int, tuple] = {}
        self._k6v4_sinks = k6v4_sinks_cfg() if self.use_k6v4 else 0
        self._k6v4_recent = k6v4_recent_cfg() if self.use_k6v4 else 0
        self._k6v4_pools: dict[int, tuple] = {}
        self._k6v4_seeds: dict[int, tuple[int, int]] = {}
        self._ts_sinks = ts_qjl2_sinks_cfg() if self.use_ts_qjl2 else 0
        self._ts_recent = ts_qjl2_recent_cfg() if self.use_ts_qjl2 else 0
        self._ts_top_frac = ts_qjl2_top_frac_cfg() if self.use_ts_qjl2 else 0.125
        if self.use_ts_qjl2:
            self._ts_host_k_prec, self._ts_host_v_prec = ts_qjl2_host_prec_cfg()
            self._ts_refine_mode = ts_qjl2_refine_mode_cfg()
            self._ts_refine_eps = ts_qjl2_refine_eps_cfg()
            self._ts_refine_max_k = ts_qjl2_refine_max_k_cfg()
        else:
            self._ts_host_k_prec = TS_QJL2_HOST_K6V4
            self._ts_host_v_prec = TS_QJL2_HOST_K6V4
            self._ts_refine_mode = "off"
            self._ts_refine_eps = 0.001
            self._ts_refine_max_k = 256
        self._ts_pools: dict[int, tuple] = {}
        self._ts_seeds: dict[int, tuple[int, int, int]] = {}
        self.kv_cache_num_heads = self.num_kv_heads
        self.kv_cache_head_dim = (
            TS_QJL2_HALF_B
            if self.use_ts_qjl2
            else (
                K6V4_HALF_B
                if self.use_k6v4
                else (K8V4_HALF_B if self.use_k8v4 else self.head_dim)
            )
        )

        global _GLOBAL_OPT_LOGGED
        if (self.elr_global_kv or self.use_k8v4 or self.use_k6v4 or self.use_ts_qjl2) and not _GLOBAL_OPT_LOGGED:
            _GLOBAL_OPT_LOGGED = True
            log.info(
                "Inkling2 global KV opts: ELR=%s | K8V4=%s (h32=%s, S=%d, W=%d) | K6V4=%s (S=%d, W=%d) | "
                "TS_QJL2=%s (tf=%.3f, S=%d, W=%d, host=%s/%s, refine=%s, eps=%.4g, max_k=%d)",
                self.elr_global_kv,
                self.use_k8v4,
                self._k8v4_h32,
                self._k8v4_sinks,
                self._k8v4_recent,
                self.use_k6v4,
                self._k6v4_sinks,
                self._k6v4_recent,
                self.use_ts_qjl2,
                self._ts_top_frac,
                self._ts_sinks,
                self._ts_recent,
                ts_qjl2_prec_name(self._ts_host_k_prec),
                ts_qjl2_prec_name(self._ts_host_v_prec),
                self._ts_refine_mode,
                self._ts_refine_eps,
                self._ts_refine_max_k,
            )

        self.conv_state = conv_state
        self.conv_states = (conv_state, *pass_conv_states)
        share_kv = config.loop_share_cache or self.elr_global_kv
        self.pass_caches = nn.ModuleList(
            Inkling2AttentionPassCache(
                f"{prefix}.pass{p}",
                self.num_heads,
                self.kv_cache_num_heads,
                self.kv_cache_head_dim,
                self.sliding_window if is_local else None,
            )
            for p in range(1, 1 if share_kv else len(self.conv_states))
        )
        if self.use_k8v4:
            register_k8v4_owner(self)
        if self.use_k6v4:
            register_k6v4_owner(self)
        if self.use_ts_qjl2:
            register_ts_owner(self)
        self.k_sconv, self.v_sconv = (
            Inkling2ShortConv(
                kv_size,
                config.sconv_kernel_size,
                conv_state,
                stream,
                dynamic_input_size=None if is_local else config.hidden_size,
                num_heads=self.num_kv_heads,
            )
            for stream in (K_STREAM, V_STREAM)
        )

        self._use_cuda_attn = (
            self.head_dim == 128 and os.environ.get("INKLING_USE_CUDA_ATTN", "1") != "0"
        )
        self._use_cuda_attn_dec2 = (
            self._use_cuda_attn
            and not self.use_k8v4
            and not self.use_k6v4
            and not self.use_ts_qjl2
            and supports_dec2(
                self.num_heads, self.num_kv_heads, self.head_dim, self.d_rel, torch.float16
            )
        )
        self._dec2_max_reqs = int(
            os.environ.get(
                "INKLING_DEC2_MAX_REQS",
                os.environ.get(
                    "INKLING_DEC2_MAX_REQS_LOCAL" if is_local else "INKLING_DEC2_MAX_REQS_GLOBAL",
                    "8" if is_local else "1",
                ),
            )
        )
        self._use_cuda_attn_pf = (
            self.head_dim == 128 and os.environ.get("INKLING_USE_CUDA_ATTN_PF", "1") != "0"
        )
        self._use_cuda_attn_pf_wmma = (
            self._use_cuda_attn_pf
            and not self.use_k8v4
            and not self.use_k6v4
            and not self.use_ts_qjl2
            and os.environ.get("INKLING_USE_CUDA_ATTN_PF_WMMA", "1") != "0"
            and supports_prefill_wmma(
                self.num_heads, self.num_kv_heads, self.head_dim, self.d_rel, torch.float16
            )
        )
        self.rel_proj_t: torch.Tensor | None = None
        self.kv_cache = torch.tensor([])
        forward_context = vllm_config.compilation_config.static_forward_context
        if prefix in forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        forward_context[prefix] = self

    def process_weights_after_loading(self) -> None:
        dev = self.qkvr.weight.device
        if len(self.split_sizes) > 6 and self.split_sizes[6] > 0 and self.qkvr.weight.numel() > 0:
            self.qkvr.weight.data[-self.split_sizes[6] :].zero_()
        self.rel_proj_shifted = shift_rel_proj(self.rel_logits_proj, self.is_local)
        self.rel_proj_t = self.rel_logits_proj.t().contiguous()
        if self._use_cuda_attn:
            load_attn_rel_dec_ext()
            preallocate_attn_workspace(slots=65536, device=dev)
        if self._use_cuda_attn_dec2:
            load_attn_rel_dec2_ext()
            preallocate_dec2_workspace(device=dev, max_slots=8192)
        if self._use_cuda_attn_pf:
            load_attn_rel_pf_ext()
        if self._use_cuda_attn_pf_wmma or (
            (self.use_k6v4 or self.use_ts_qjl2)
            and supports_prefill_wmma(
                self.num_heads, self.num_kv_heads, self.head_dim, self.d_rel, torch.float16
            )
        ):
            load_attn_rel_pf_wmma_ext()
        if "attn" in fp8_enabled_tiers() and not self._fp8_attn:
            self._load_offline_fp8_weights(dev)
        if self.use_k8v4:
            load_attn_rel_k8v4_ext()
            get_k8v4_linear_slots(8192, dev)
        if self.use_k6v4:
            load_attn_rel_k6v4_ext()
            get_k6v4_linear_slots(8192, dev)
        if self.use_ts_qjl2:
            load_attn_rel_ts_qjl2_ext()
            get_ts_linear_slots(8192, dev)
            get_ts_stage_ws(dev)

    def _load_offline_fp8_weights(self, dev: torch.device) -> None:
        sf = get_fp8_safetensors()
        load_fp8_dense_ext()
        preallocate_fp8_dequant_ws(dev, 2176 * 2304)
        ckpt_pfx = self.prefix.replace("model.layers.", "model.llm.layers.", 1)
        r, tp = self.tp_rank, self.tp_size

        def _quant_ch(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            wf = w.float()
            sc = (wf.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
            w8 = (wf / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return w8, sc

        if sf is not None:
            def load_col_shard(leaf: str) -> tuple[torch.Tensor, torch.Tensor]:
                key = f"{ckpt_pfx}.{leaf}.weight"
                w_full = sf.get_tensor(key)
                s_full = sf.get_tensor(f"{key}_scale")
                n_sh = w_full.shape[0] // tp
                w_sh = w_full[r * n_sh : (r + 1) * n_sh].to(dev)
                s_sh = s_full[r * n_sh : (r + 1) * n_sh].to(dev)
                return w_sh, s_sh

            parts = [load_col_shard(k) for k in ("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv")]
            w_q_raw = torch.cat([p[0] for p in parts[:4]], dim=0)
            s_q_raw = torch.cat([p[1] for p in parts[:4]], dim=0)
            wk, sk = parts[4]
            wv, sv = parts[5]
        else:
            # Online per-output-channel FP8 E4M3 quantization straight from loaded FP16 shards!
            q_len = sum(self.split_sizes[:4])
            k_len = self.split_sizes[4]
            v_len = self.split_sizes[5]
            w_qkvr = self.qkvr.weight.data
            w_q_raw, s_q_raw = _quant_ch(w_qkvr[:q_len])
            wk, sk = _quant_ch(w_qkvr[q_len : q_len + k_len])
            wv, sv = _quant_ch(w_qkvr[q_len + k_len : q_len + k_len + v_len])

        # Pack ONE zero-copy contiguous QPN8 buffer: [q_side padded to 64-align | k (256) | v (256)].
        # Because QPN8 stores 32-column tiles contiguously along dim N, the 3 sub-slabs serve
        # both fused single-launch (Pass 0 local) AND 3-input single-launch qkv3 (global + looped passes 1-2)
        # with ZERO weight duplication!
        nq_out, k_dim = w_q_raw.shape
        nq_pad = ((nq_out + 63) // 64) * 64  # 1638 -> 1664 (26*64)
        q_pad_rows = nq_pad - nq_out
        w_q_pad = torch.zeros((nq_pad, k_dim), dtype=torch.uint8, device=dev)
        w_q_pad[:nq_out].copy_(w_q_raw.view(torch.uint8))
        s_q_pad = torch.zeros((nq_pad,), dtype=torch.float32, device=dev)
        s_q_pad[:nq_out].copy_(s_q_raw.float())

        nk, nv = wk.shape[0], wv.shape[0]
        assert nk % 64 == 0 and nv % 64 == 0, f"Expected k/v multiples of 64, got {nk}, {nv}"

        w_cat = torch.cat([w_q_pad, wk.view(torch.uint8), wv.view(torch.uint8)], dim=0).view(torch.float8_e4m3fn)
        s_cat = torch.cat([s_q_pad, sk.float(), sv.float()], dim=0)
        c_all, s16_all, s32_all, n_all_pad, _ = prepare_qpn8_weight(w_cat, s_cat, pad_align=64)
        assert n_all_pad == nq_pad + nk + nv

        # Zero-copy views into the single QPN8 buffer (tile_bytes = k_dim * 32 per 32 cols -> k_dim bytes/col):
        c_flat = c_all.view(-1)
        b_q = nq_pad * k_dim
        b_k = nk * k_dim
        b_v = nv * k_dim
        self._fp8_qkvr = (c_all, s16_all, s32_all, n_all_pad)
        self._fp8_qside = (
            c_flat[:b_q].view(k_dim, nq_pad),
            s16_all[:nq_pad],
            s32_all[:nq_pad],
            nq_out,
        )
        self._fp8_k = (
            c_flat[b_q : b_q + b_k].view(k_dim, nk),
            s16_all[nq_pad : nq_pad + nk],
            s32_all[nq_pad : nq_pad + nk],
            nk,
        )
        self._fp8_v = (
            c_flat[b_q + b_k : b_q + b_k + b_v].view(k_dim, nv),
            s16_all[nq_pad + nk : n_all_pad],
            s32_all[nq_pad + nk : n_all_pad],
            nv,
        )
        self._fp8_fused_splits = [*self.split_sizes[:4], q_pad_rows, nk, nv]

        # RowParallel wo_ud: shard along dim=1 (K), per-output-channel scale!
        if sf is not None:
            wo_key = f"{ckpt_pfx}.wo_ud.weight"
            wo_full = sf.get_tensor(wo_key)
            wo_s = sf.get_tensor(f"{wo_key}_scale").to(dev)
            k_sh = wo_full.shape[1] // tp
            wo_sh = wo_full[:, r * k_sh : (r + 1) * k_sh].to(dev).contiguous()
        else:
            wo_sh, wo_s = _quant_ch(self.wo_ud.weight.data)
        cwo, swo16, swo32, _, nwo = prepare_qpn8_weight(wo_sh, wo_s, pad_align=64)
        self._fp8_wo = (cwo, swo16, swo32, nwo)

        # Free duplicate FP16 weights cleanly before KV cache sizing!
        self.qkvr.weight.data = torch.empty(0, dtype=torch.float16, device=dev)
        self.wo_ud.weight.data = torch.empty(0, dtype=torch.float16, device=dev)
        self._fp8_attn = True

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Inkling2AttentionBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return _make_kv_cache_spec(
            vllm_config,
            self.kv_cache_num_heads,
            self.kv_cache_head_dim,
            self.sliding_window if self.is_local else None,
        )

    def _pass_cache(self, pass_idx: int) -> tuple[str, torch.Tensor]:
        if pass_idx == 0 or not self.pass_caches:
            return self.prefix, self.kv_cache
        cache = self.pass_caches[pass_idx - 1]
        return cache.prefix, cache.kv_cache

    def _project(
        self, x_q: torch.Tensor, x_k: torch.Tensor, x_v: torch.Tensor
    ) -> list[torch.Tensor]:
        if self._fp8_attn:
            if self._fp8_qkvr is not None:
                c, s16, s32, n_out = self._fp8_qkvr
                assert self._fp8_fused_splits is not None
                if x_k is x_q and x_v is x_q:
                    projected = fp8_qpn8_linear(x_q, c, s16, s32, n_out)
                else:
                    nq_pad = sum(self._fp8_fused_splits[:5])
                    nk = self._fp8_fused_splits[5]
                    projected = fp8_qpn8_linear_qkv3(
                        x_q, x_k, x_v, c, s16, s32, nq_pad, nq_pad + nk, n_out
                    )
                sp = projected.split(self._fp8_fused_splits, dim=-1)
                return [sp[0], sp[1], sp[2], sp[3], sp[5], sp[6]]
            assert self._fp8_qside is not None and self._fp8_k is not None and self._fp8_v is not None
            cq, sq16, sq32, nq = self._fp8_qside
            ck, sk16, sk32, nk = self._fp8_k
            cv, sv16, sv32, nv = self._fp8_v
            projected = fp8_qpn8_linear(x_q, cq, sq16, sq32, nq)
            k = fp8_qpn8_linear(x_k, ck, sk16, sk32, nk)
            v = fp8_qpn8_linear(x_v, cv, sv16, sv32, nv)
            return [*projected.split(self.q_side_splits[:4], dim=-1), k, v]
        weight = self.qkvr.weight
        if x_k is x_q and x_v is x_q:
            projected = torch.nn.functional.linear(x_q, weight)
            return list(projected.split(self.split_sizes, dim=-1)[:6])
        q_side, kv_size = sum(self.split_sizes[:4]), self.split_sizes[4]
        k_end = q_side + kv_size
        projected = torch.nn.functional.linear(x_q, weight[: sum(self.q_side_splits)])
        k = torch.nn.functional.linear(x_k, weight[q_side:k_end])
        v = torch.nn.functional.linear(x_v, weight[k_end : k_end + kv_size])
        return [*projected.split(self.q_side_splits, dim=-1)[:4], k, v]

    def _split_kv_cache(self, kv_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Layout from Inkling2AttentionBackend.get_kv_cache_shape:
        # [num_blocks, 2, block_size, num_kv_heads, head_size]
        return kv_cache[:, 0], kv_cache[:, 1]

    def _plan_decode(
        self, md: Inkling2AttentionMetadata, num_tokens: int
    ) -> tuple[int, int, int]:
        num_reqs = md.seq_lens.shape[0]
        planner = plan_rel_decode_splits if self._use_cuda_attn else plan_decode_attention
        if self._use_cuda_attn and md.max_query_len > 8:
            num_splits = 0
        else:
            num_splits = planner(
                self.is_local,
                num_reqs=num_reqs,
                max_query_len=md.max_query_len,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                rel_extent=self.rel_extent,
            )
        if num_splits:
            return num_reqs, num_tokens, num_splits
        num_decodes, num_decode_tokens = md.num_decode_reqs, md.num_decode_tokens
        if not 0 < num_decodes < num_reqs:
            return 0, 0, 0
        max_q = min(self.max_decode_query_len, num_decode_tokens - num_decodes + 1)
        if self._use_cuda_attn and max_q > 8:
            return 0, 0, 0
        num_splits = planner(
            self.is_local,
            num_reqs=num_decodes,
            max_query_len=max_q,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            rel_extent=self.rel_extent,
        )
        if not num_splits:
            return 0, 0, 0
        return num_decodes, num_decode_tokens, num_splits

    def forward(
        self,
        positions: torch.Tensor,
        x_q: torch.Tensor,
        x_k: torch.Tensor | None = None,
        x_v: torch.Tensor | None = None,
        tau: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        if self.is_local and x_k is None:
            x_k = x_v = x_q
        assert x_k is not None and x_v is not None
        q, r, gate, sinks, k, v = self._project(x_q, x_k, x_v)
        num_tokens = q.shape[0]
        output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
        self._attention(
            positions,
            q.view(num_tokens, self.num_heads, self.head_dim),
            r.view(num_tokens, self.num_heads, self.d_rel),
            gate,
            sinks,
            k,
            v,
            self.k_sconv.dynamic_taps(x_k),
            self.v_sconv.dynamic_taps(x_v),
            tau,
            output,
            pass_idx,
        )
        if self._fp8_attn and self._fp8_wo is not None:
            cwo, swo16, swo32, nwo = self._fp8_wo
            return fp8_qpn8_linear(output, cwo, swo16, swo32, nwo, out=out)
        if out is not None:
            return torch.mm(output, self.wo_ud.weight.t(), out=out)
        return torch.nn.functional.linear(output, self.wo_ud.weight)

    def _try_cold_fp16_prefill_wmma(
        self,
        pf_q: torch.Tensor,
        pf_r: torch.Tensor,
        k_scratch: torch.Tensor,
        v_scratch: torch.Tensor,
        gate_pf: torch.Tensor,
        sinks_pf: torch.Tensor,
        out_pf: torch.Tensor,
        cu_q: torch.Tensor,
        pf_slens: torch.Tensor,
        num_decode_tokens: int,
        num_tokens: int,
        nt: int,
        max_query_len: int,
    ) -> bool:
        """Fast path for cold (past == 0) uniform-length prefill directly from FP16 k_scratch/v_scratch."""
        if (
            nt <= 0
            or torch.cuda.is_current_stream_capturing()
            or not supports_prefill_wmma(
                self.num_heads, self.num_kv_heads, self.head_dim, self.d_rel, pf_q.dtype
            )
        ):
            return False
        num_pf = int(cu_q.numel()) - 1
        if num_pf <= 0 or pf_slens.numel() < num_pf:
            return False
        sl_cpu = pf_slens[:num_pf].cpu()
        ql_cpu = (cu_q[1:] - cu_q[:-1]).cpu()
        q0 = int(ql_cpu[0].item())
        if q0 <= 0 or not bool((sl_cpu == ql_cpu).all().item()):
            return False
        if num_pf > 1 and not bool((ql_cpu == q0).all().item()):
            return False
        pf_tot = num_pf * q0
        if num_decode_tokens + pf_tot > num_tokens:
            return False
        k_cold = k_scratch[0, num_decode_tokens : num_decode_tokens + pf_tot].view(
            num_pf, q0, self.num_kv_heads, self.head_dim
        )
        v_cold = v_scratch[0, num_decode_tokens : num_decode_tokens + pf_tot].view(
            num_pf, q0, self.num_kv_heads, self.head_dim
        )
        bt_cold = torch.arange(num_pf, dtype=torch.int32, device=pf_q.device).unsqueeze(1)
        rel_prefill_attention_wmma_cuda(
            pf_q,
            pf_r,
            self.rel_logits_proj,
            k_cold,
            v_cold,
            gate_pf,
            sinks_pf,
            out_pf,
            block_table=bt_cold,
            cache_seqlens=pf_slens[:num_pf],
            cu_seqlens_q=cu_q,
            max_query_len=max_query_len,
            softmax_scale=self.scaling,
            window=0,
            num_actual_tokens=nt,
        )
        return True

    def _attention(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        r: torch.Tensor,
        gate: torch.Tensor,
        sinks: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_dynamic: torch.Tensor | None,
        v_dynamic: torch.Tensor | None,
        tau: torch.Tensor | None,
        output: torch.Tensor,
        pass_idx: int = 0,
    ) -> None:
        num_tokens = q.shape[0]
        attn_metadata = get_forward_context().attn_metadata
        layer_name, kv_cache = self._pass_cache(pass_idx)
        conv_state = self.conv_states[pass_idx]
        md = None
        if isinstance(attn_metadata, dict) and kv_cache.numel() > 0:
            md = cast(Inkling2AttentionMetadata | None, attn_metadata.get(layer_name))
        if md is None:
            # Profile run before KV allocation: reserve transient attention workspace peak.
            if self._use_cuda_attn_pf_wmma or self.use_k8v4 or self.use_k6v4 or self.use_ts_qjl2:
                _q_tmp = torch.empty(q.shape, dtype=q.dtype, device=q.device)
                _r_tmp = torch.empty(r.shape, dtype=r.dtype, device=r.device)
                if self.use_ts_qjl2 and pass_idx == 0:
                    _extra_mb = 48.0 if self._ts_refine_mode != "off" else 0.0
                    _res_bytes = int((ts_qjl2_hot_mb_cfg() + 96.0 + _extra_mb) * (1 << 20))
                    _ts_res = torch.empty((_res_bytes,), dtype=torch.uint8, device=q.device)
                    del _ts_res
                del _q_tmp, _r_tmp
            else:
                _rel_tmp = q.new_empty((num_tokens + 128, self.num_heads, self.rel_extent + 256))
                _pf_tmp = q.new_empty(
                    (num_tokens, self.num_heads, self.head_dim), dtype=torch.float32
                )
                del _rel_tmp, _pf_tmp
            output.zero_()
            return

        conv_md = conv_metadata(conv_state)
        assert conv_md is not None
        key_cache, value_cache = self._split_kv_cache(kv_cache)

        # Fast path 1: 1-launch short-SASS fused kv_conv_prologue + decode_attention2 (C<=max_reqs, Q<=8).
        if (
            self._use_cuda_attn_dec2
            and self.rel_proj_t is not None
            and conv_md.num_tail_writes == 0
            and conv_md.num_ckpt_writes == 0
            and md.max_query_len <= 8
            and int(md.seq_lens.shape[0]) <= self._dec2_max_reqs
        ):
            dec2_splits = plan_dec2_splits(
                num_reqs=int(md.seq_lens.shape[0]),
                num_kv_heads=self.num_kv_heads,
                max_query_len=md.max_query_len,
                is_local=self.is_local,
            )
            if dec2_splits > 0 and usable_dec2(
                q,
                k,
                v,
                self.k_sconv.conv_weight,
                self.v_sconv.conv_weight,
                k_dynamic,
                v_dynamic,
                key_cache,
                value_cache,
                conv_state.kv_cache,
                positions,
                conv_md.slot_mapping,
                md.slot_mapping,
                r=r,
                gate=gate,
                sinks=sinks,
                rel_t=self.rel_proj_t,
                out=output,
            ):
                rel_decode_attention2_cuda(
                    q,
                    r,
                    self.q_scale,
                    self.r_scale,
                    tau,
                    self.rel_proj_t,
                    key_cache,
                    value_cache,
                    gate,
                    sinks,
                    output,
                    k=k,
                    v=v,
                    k_weight=self.k_sconv.conv_weight,
                    v_weight=self.v_sconv.conv_weight,
                    k_dynamic=k_dynamic,
                    v_dynamic=v_dynamic,
                    conv_cache=conv_state.kv_cache,
                    positions=positions,
                    conv_block_table=conv_md.block_table,
                    seq_idx=conv_md.seq_idx,
                    conv_slot_mapping=conv_md.slot_mapping,
                    query_start=conv_md.query_start,
                    kv_slot_mapping=md.slot_mapping,
                    block_table=md.block_table,
                    seq_lens=md.seq_lens,
                    cu_seqlens_q=md.query_start_loc,
                    max_query_len=md.max_query_len,
                    num_actual_tokens=md.num_actual_tokens,
                    softmax_scale=self.scaling,
                    window=self.sliding_window if self.is_local else 0,
                    num_splits=dec2_splits,
                    qk_clip=self.qk_clip,
                    rel_clip=self.rel_clip,
                    norm_eps=self.eps,
                )
                return

        num_decodes, num_decode_tokens, decode_splits = self._plan_decode(md, num_tokens)

        # Global Tiered TS-QJL2(K6V4) path (160 B/tok VRAM, 3.20x vs FP8, exact 3.00x 64/192; composable with ELR & RingAPC).
        if self.use_ts_qjl2:
            kv_post = q.new_empty((2, 1, num_tokens, 2, 128))
            k_scratch = kv_post[0]
            v_scratch = kv_post[1]
            lin_slots = get_ts_linear_slots(num_tokens, q.device)
            pool = ensure_ts_pool(self, pass_idx, key_cache)
            seed_k, seed_qjl, seed_v = get_ts_pass_seeds(self, pass_idx)
            pos64 = positions if positions.dtype == torch.int64 else positions.to(torch.int64)

            if decode_splits and num_decode_tokens == num_tokens:
                clipped_q = q.new_empty(q.shape)
                rel_logits = q.new_empty((num_tokens + 128, self.num_heads, self.rel_extent + 256))
                attention_prologue(
                    q, r, k, v,
                    self.q_scale, self.r_scale, tau, self.rel_proj_shifted,
                    self.k_sconv.conv_weight, self.v_sconv.conv_weight,
                    k_dynamic, v_dynamic, conv_state.kv_cache,
                    positions, conv_md.block_table, conv_md.seq_idx,
                    conv_md.slot_mapping, conv_md.query_start,
                    k_scratch, v_scratch, lin_slots,
                    clipped_q, rel_logits, md.query_start_loc, md.seq_lens,
                    clip_threshold=self.qk_clip, rel_threshold=self.rel_clip, norm_eps=self.eps,
                    tail_src_toks=conv_md.tail_src_toks, tail_req_slots=conv_md.tail_req_slots,
                    num_tail_writes=conv_md.num_tail_writes,
                    ckpt_dst=conv_md.layer_ckpt_dst(conv_state.ring_layer_idx),
                    ckpt_b_pos=conv_md.ckpt_b_pos, ckpt_qstart=conv_md.ckpt_qstart,
                    ckpt_start_pos=conv_md.ckpt_start_pos, ckpt_req_slots=conv_md.ckpt_req_slots,
                    num_ckpt_writes=conv_md.num_ckpt_writes,
                )
                ts_qjl2_scatter_write_cuda(
                    k_scratch[0], v_scratch[0], key_cache, value_cache, md.slot_mapping,
                    pool=pool, seed_k=seed_k, seed_qjl=seed_qjl, seed_v=seed_v,
                    positions=pos64, token_seq_lens=None,
                    sinks=self._ts_sinks, recent=self._ts_recent,
                )
                rel_ts_qjl2_decode_attention_cuda(
                    clipped_q, key_cache, value_cache, rel_logits, gate, sinks, output,
                    block_table=md.block_table, cache_seqlens=md.seq_lens,
                    cu_seqlens_q=md.query_start_loc, max_query_len=md.max_query_len,
                    num_actual_tokens=md.num_actual_tokens, softmax_scale=self.scaling,
                    pool=pool, seed_k=seed_k, seed_qjl=seed_qjl, seed_v=seed_v,
                    ts_sinks=self._ts_sinks, ts_recent=self._ts_recent,
                    top_frac=self._ts_top_frac, num_splits=decode_splits,
                    refine_mode=self._ts_refine_mode,
                    refine_eps=self._ts_refine_eps,
                    refine_max_k=self._ts_refine_max_k,
                )
                return

            kv_conv_prologue(
                k, v, self.k_sconv.conv_weight, self.v_sconv.conv_weight,
                k_dynamic, v_dynamic, conv_state.kv_cache,
                positions, conv_md.block_table, conv_md.seq_idx,
                conv_md.slot_mapping, conv_md.query_start,
                k_scratch, v_scratch, lin_slots,
                clip_threshold=self.qk_clip, norm_eps=self.eps,
                tail_src_toks=conv_md.tail_src_toks, tail_req_slots=conv_md.tail_req_slots,
                num_tail_writes=conv_md.num_tail_writes,
                ckpt_dst=conv_md.layer_ckpt_dst(conv_state.ring_layer_idx),
                ckpt_b_pos=conv_md.ckpt_b_pos, ckpt_qstart=conv_md.ckpt_qstart,
                ckpt_start_pos=conv_md.ckpt_start_pos, ckpt_req_slots=conv_md.ckpt_req_slots,
                num_ckpt_writes=conv_md.num_ckpt_writes,
            )
            tok_seq_lens = None
            if self._ts_recent > 0:
                q_lens = md.query_start_loc[1:] - md.query_start_loc[:-1]
                tsl = torch.repeat_interleave(md.seq_lens.to(torch.int32), q_lens.to(torch.int64))
                if tsl.numel() < num_tokens:
                    tsl = torch.cat([tsl, torch.zeros(num_tokens - tsl.numel(), dtype=torch.int32, device=q.device)])
                tok_seq_lens = tsl[:num_tokens].contiguous()
            ts_qjl2_scatter_write_cuda(
                k_scratch[0], v_scratch[0], key_cache, value_cache, md.slot_mapping,
                pool=pool, seed_k=seed_k, seed_qjl=seed_qjl, seed_v=seed_v,
                positions=pos64, token_seq_lens=tok_seq_lens,
                sinks=self._ts_sinks, recent=self._ts_recent,
            )
            if decode_splits:
                dec_q = torch.empty((num_decode_tokens, self.num_heads, self.head_dim), dtype=q.dtype, device=q.device)
                dec_rel = q.new_empty((num_decode_tokens + 128, self.num_heads, self.rel_extent + 256))
                qr_clip_rel_only(
                    q[:num_decode_tokens], r[:num_decode_tokens],
                    self.q_scale, self.r_scale,
                    None if tau is None else tau[:num_decode_tokens],
                    self.rel_proj_shifted, dec_q, dec_rel,
                    conv_md.seq_idx[:num_decode_tokens],
                    md.query_start_loc[: num_decodes + 1], md.seq_lens[:num_decodes],
                    clip_threshold=self.qk_clip, rel_threshold=self.rel_clip,
                )
                dec_actual = md.num_decode_tokens
                max_q = min(self.max_decode_query_len, dec_actual - num_decodes + 1)
                rel_ts_qjl2_decode_attention_cuda(
                    dec_q, key_cache, value_cache, dec_rel,
                    gate[:num_decode_tokens], sinks[:num_decode_tokens], output[:num_decode_tokens],
                    block_table=md.block_table[:num_decodes], cache_seqlens=md.seq_lens[:num_decodes],
                    cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                    max_query_len=max_q, num_actual_tokens=dec_actual,
                    softmax_scale=self.scaling, pool=pool,
                    seed_k=seed_k, seed_qjl=seed_qjl, seed_v=seed_v,
                    ts_sinks=self._ts_sinks, ts_recent=self._ts_recent,
                    top_frac=self._ts_top_frac, num_splits=decode_splits,
                    refine_mode=self._ts_refine_mode,
                    refine_eps=self._ts_refine_eps,
                    refine_max_k=self._ts_refine_max_k,
                )
            pf_q, pf_r = clip_qr(
                q[num_decode_tokens:], r[num_decode_tokens:],
                self.q_scale, self.r_scale,
                None if tau is None else tau[num_decode_tokens:],
                clip_threshold=self.qk_clip, rel_threshold=self.rel_clip,
            )
            nt = md.num_actual_tokens - (md.num_decode_tokens if num_decodes else 0)
            cu_q = md.query_start_loc[num_decodes:]
            if num_decodes:
                cu_q = cu_q - md.num_decode_tokens
            if not self._try_cold_fp16_prefill_wmma(
                pf_q, pf_r, k_scratch, v_scratch,
                gate[num_decode_tokens:], sinks[num_decode_tokens:], output[num_decode_tokens:],
                cu_q, md.seq_lens[num_decodes:],
                num_decode_tokens, num_tokens, max(nt, 0), md.max_query_len,
            ):
                rel_ts_qjl2_prefill_wmma_cuda(
                    pf_q, pf_r, self.rel_logits_proj, key_cache, value_cache,
                    gate[num_decode_tokens:], sinks[num_decode_tokens:], output[num_decode_tokens:],
                    block_table=md.block_table[num_decodes:], cache_seqlens=md.seq_lens[num_decodes:],
                    cu_seqlens_q=cu_q, max_query_len=md.max_query_len,
                    num_actual_tokens=max(nt, 0), softmax_scale=self.scaling,
                    pool=pool, seed_k=seed_k, seed_v=seed_v,
                )
            return

        # Global TurboQuant K6V4 path (336 B/tok, 1.524x over FP8, exact 1.50x 64/96; composable with ELR, RingAPC & ExactVPool).
        if self.use_k6v4:
            kv_post = q.new_empty((2, 1, num_tokens, 2, 128))
            k_scratch = kv_post[0]
            v_scratch = kv_post[1]
            lin_slots = get_k6v4_linear_slots(num_tokens, q.device)
            pool = ensure_k6v4_exact_pool(self, pass_idx, key_cache)
            seed_k, seed_v = get_k6v4_pass_seeds(self, pass_idx)
            pos64 = positions if positions.dtype == torch.int64 else positions.to(torch.int64)

            if decode_splits and num_decode_tokens == num_tokens:
                clipped_q = q.new_empty(q.shape)
                rel_logits = q.new_empty((num_tokens + 128, self.num_heads, self.rel_extent + 256))
                attention_prologue(
                    q, r, k, v,
                    self.q_scale, self.r_scale, tau, self.rel_proj_shifted,
                    self.k_sconv.conv_weight, self.v_sconv.conv_weight,
                    k_dynamic, v_dynamic, conv_state.kv_cache,
                    positions, conv_md.block_table, conv_md.seq_idx,
                    conv_md.slot_mapping, conv_md.query_start,
                    k_scratch, v_scratch, lin_slots,
                    clipped_q, rel_logits, md.query_start_loc, md.seq_lens,
                    clip_threshold=self.qk_clip, rel_threshold=self.rel_clip, norm_eps=self.eps,
                    tail_src_toks=conv_md.tail_src_toks, tail_req_slots=conv_md.tail_req_slots,
                    num_tail_writes=conv_md.num_tail_writes,
                    ckpt_dst=conv_md.layer_ckpt_dst(conv_state.ring_layer_idx),
                    ckpt_b_pos=conv_md.ckpt_b_pos, ckpt_qstart=conv_md.ckpt_qstart,
                    ckpt_start_pos=conv_md.ckpt_start_pos, ckpt_req_slots=conv_md.ckpt_req_slots,
                    num_ckpt_writes=conv_md.num_ckpt_writes,
                )
                k6v4_scatter_write_cuda(
                    k_scratch[0], v_scratch[0], key_cache, value_cache, md.slot_mapping,
                    seed_k=seed_k, seed_v=seed_v,
                    positions=pos64, token_seq_lens=None, pool=pool,
                    sinks=self._k6v4_sinks, recent=self._k6v4_recent,
                )
                rel_k6v4_decode_attention_cuda(
                    clipped_q, key_cache, value_cache, rel_logits, gate, sinks, output,
                    block_table=md.block_table, cache_seqlens=md.seq_lens,
                    cu_seqlens_q=md.query_start_loc, max_query_len=md.max_query_len,
                    num_actual_tokens=md.num_actual_tokens, softmax_scale=self.scaling,
                    seed_k=seed_k, seed_v=seed_v,
                    num_splits=decode_splits, pool=pool,
                )
                return

            kv_conv_prologue(
                k, v, self.k_sconv.conv_weight, self.v_sconv.conv_weight,
                k_dynamic, v_dynamic, conv_state.kv_cache,
                positions, conv_md.block_table, conv_md.seq_idx,
                conv_md.slot_mapping, conv_md.query_start,
                k_scratch, v_scratch, lin_slots,
                clip_threshold=self.qk_clip, norm_eps=self.eps,
                tail_src_toks=conv_md.tail_src_toks, tail_req_slots=conv_md.tail_req_slots,
                num_tail_writes=conv_md.num_tail_writes,
                ckpt_dst=conv_md.layer_ckpt_dst(conv_state.ring_layer_idx),
                ckpt_b_pos=conv_md.ckpt_b_pos, ckpt_qstart=conv_md.ckpt_qstart,
                ckpt_start_pos=conv_md.ckpt_start_pos, ckpt_req_slots=conv_md.ckpt_req_slots,
                num_ckpt_writes=conv_md.num_ckpt_writes,
            )
            tok_seq_lens = None
            if self._k6v4_recent > 0 and pool is not None:
                q_lens = md.query_start_loc[1:] - md.query_start_loc[:-1]
                tsl = torch.repeat_interleave(md.seq_lens.to(torch.int32), q_lens.to(torch.int64))
                if tsl.numel() < num_tokens:
                    tsl = torch.cat([tsl, torch.zeros(num_tokens - tsl.numel(), dtype=torch.int32, device=q.device)])
                tok_seq_lens = tsl[:num_tokens].contiguous()
            k6v4_scatter_write_cuda(
                k_scratch[0], v_scratch[0], key_cache, value_cache, md.slot_mapping,
                seed_k=seed_k, seed_v=seed_v,
                positions=pos64, token_seq_lens=tok_seq_lens, pool=pool,
                sinks=self._k6v4_sinks, recent=self._k6v4_recent,
            )
            if decode_splits:
                dec_q = torch.empty((num_decode_tokens, self.num_heads, self.head_dim), dtype=q.dtype, device=q.device)
                dec_rel = q.new_empty((num_decode_tokens + 128, self.num_heads, self.rel_extent + 256))
                qr_clip_rel_only(
                    q[:num_decode_tokens], r[:num_decode_tokens],
                    self.q_scale, self.r_scale,
                    None if tau is None else tau[:num_decode_tokens],
                    self.rel_proj_shifted, dec_q, dec_rel,
                    conv_md.seq_idx[:num_decode_tokens],
                    md.query_start_loc[: num_decodes + 1], md.seq_lens[:num_decodes],
                    clip_threshold=self.qk_clip, rel_threshold=self.rel_clip,
                )
                dec_actual = md.num_decode_tokens
                max_q = min(self.max_decode_query_len, dec_actual - num_decodes + 1)
                rel_k6v4_decode_attention_cuda(
                    dec_q, key_cache, value_cache, dec_rel,
                    gate[:num_decode_tokens], sinks[:num_decode_tokens], output[:num_decode_tokens],
                    block_table=md.block_table[:num_decodes], cache_seqlens=md.seq_lens[:num_decodes],
                    cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                    max_query_len=max_q, num_actual_tokens=dec_actual,
                    softmax_scale=self.scaling, seed_k=seed_k, seed_v=seed_v,
                    num_splits=decode_splits, pool=pool,
                )
            pf_q, pf_r = clip_qr(
                q[num_decode_tokens:], r[num_decode_tokens:],
                self.q_scale, self.r_scale,
                None if tau is None else tau[num_decode_tokens:],
                clip_threshold=self.qk_clip, rel_threshold=self.rel_clip,
            )
            nt = md.num_actual_tokens - (md.num_decode_tokens if num_decodes else 0)
            cu_q = md.query_start_loc[num_decodes:]
            if num_decodes:
                cu_q = cu_q - md.num_decode_tokens
            if not self._try_cold_fp16_prefill_wmma(
                pf_q, pf_r, k_scratch, v_scratch,
                gate[num_decode_tokens:], sinks[num_decode_tokens:], output[num_decode_tokens:],
                cu_q, md.seq_lens[num_decodes:],
                num_decode_tokens, num_tokens, max(nt, 0), md.max_query_len,
            ):
                rel_k6v4_prefill_wmma_cuda(
                    pf_q, pf_r, self.rel_logits_proj, key_cache, value_cache,
                    gate[num_decode_tokens:], sinks[num_decode_tokens:], output[num_decode_tokens:],
                    block_table=md.block_table[num_decodes:], cache_seqlens=md.seq_lens[num_decodes:],
                    cu_seqlens_q=cu_q, max_query_len=md.max_query_len,
                    num_actual_tokens=max(nt, 0), softmax_scale=self.scaling,
                    seed_k=seed_k, seed_v=seed_v, pool=pool,
                )
            return

        # Global K8V4 path (400 B/tok, 1.28x over FP8; composable with ELR, RingAPC, H32 & ExactVPool).
        if self.use_k8v4:
            kv_post = q.new_empty((2, 1, num_tokens, 2, 128))
            k_scratch = kv_post[0]
            v_scratch = kv_post[1]
            lin_slots = get_k8v4_linear_slots(num_tokens, q.device)
            pool = ensure_k8v4_exact_pool(self, pass_idx, key_cache)
            pos64 = positions if positions.dtype == torch.int64 else positions.to(torch.int64)

            if decode_splits and num_decode_tokens == num_tokens:
                # Pure decode / verify path (100% CUDA-graph safe, zero CPU syncs).
                clipped_q = q.new_empty(q.shape)
                rel_logits = q.new_empty((num_tokens + 128, self.num_heads, self.rel_extent + 256))
                attention_prologue(
                    q, r, k, v,
                    self.q_scale, self.r_scale, tau, self.rel_proj_shifted,
                    self.k_sconv.conv_weight, self.v_sconv.conv_weight,
                    k_dynamic, v_dynamic, conv_state.kv_cache,
                    positions, conv_md.block_table, conv_md.seq_idx,
                    conv_md.slot_mapping, conv_md.query_start,
                    k_scratch, v_scratch, lin_slots,
                    clipped_q, rel_logits, md.query_start_loc, md.seq_lens,
                    clip_threshold=self.qk_clip, rel_threshold=self.rel_clip, norm_eps=self.eps,
                    tail_src_toks=conv_md.tail_src_toks, tail_req_slots=conv_md.tail_req_slots,
                    num_tail_writes=conv_md.num_tail_writes,
                    ckpt_dst=conv_md.layer_ckpt_dst(conv_state.ring_layer_idx),
                    ckpt_b_pos=conv_md.ckpt_b_pos, ckpt_qstart=conv_md.ckpt_qstart,
                    ckpt_start_pos=conv_md.ckpt_start_pos, ckpt_req_slots=conv_md.ckpt_req_slots,
                    num_ckpt_writes=conv_md.num_ckpt_writes,
                )
                k8v4_scatter_write_cuda(
                    k_scratch[0], v_scratch[0], key_cache, value_cache, md.slot_mapping,
                    positions=pos64, token_seq_lens=None, pool=pool,
                    sinks=self._k8v4_sinks, recent=self._k8v4_recent, use_h32=self._k8v4_h32,
                )
                rel_k8v4_decode_attention_cuda(
                    clipped_q, key_cache, value_cache, rel_logits, gate, sinks, output,
                    block_table=md.block_table, cache_seqlens=md.seq_lens,
                    cu_seqlens_q=md.query_start_loc, max_query_len=md.max_query_len,
                    num_actual_tokens=md.num_actual_tokens, softmax_scale=self.scaling,
                    num_splits=decode_splits, use_h32=self._k8v4_h32, pool=pool,
                )
                return

            # Prefill or mixed batch: run kv_conv_prologue + K8V4 scatter + WMMA on-the-fly prefill!
            kv_conv_prologue(
                k, v, self.k_sconv.conv_weight, self.v_sconv.conv_weight,
                k_dynamic, v_dynamic, conv_state.kv_cache,
                positions, conv_md.block_table, conv_md.seq_idx,
                conv_md.slot_mapping, conv_md.query_start,
                k_scratch, v_scratch, lin_slots,
                clip_threshold=self.qk_clip, norm_eps=self.eps,
                tail_src_toks=conv_md.tail_src_toks, tail_req_slots=conv_md.tail_req_slots,
                num_tail_writes=conv_md.num_tail_writes,
                ckpt_dst=conv_md.layer_ckpt_dst(conv_state.ring_layer_idx),
                ckpt_b_pos=conv_md.ckpt_b_pos, ckpt_qstart=conv_md.ckpt_qstart,
                ckpt_start_pos=conv_md.ckpt_start_pos, ckpt_req_slots=conv_md.ckpt_req_slots,
                num_ckpt_writes=conv_md.num_ckpt_writes,
            )
            tok_seq_lens = None
            if self._k8v4_recent > 0 and pool is not None:
                q_lens = md.query_start_loc[1:] - md.query_start_loc[:-1]
                tsl = torch.repeat_interleave(md.seq_lens.to(torch.int32), q_lens.to(torch.int64))
                if tsl.numel() < num_tokens:
                    tsl = torch.cat([tsl, torch.zeros(num_tokens - tsl.numel(), dtype=torch.int32, device=q.device)])
                tok_seq_lens = tsl[:num_tokens].contiguous()
            k8v4_scatter_write_cuda(
                k_scratch[0], v_scratch[0], key_cache, value_cache, md.slot_mapping,
                positions=pos64, token_seq_lens=tok_seq_lens, pool=pool,
                sinks=self._k8v4_sinks, recent=self._k8v4_recent, use_h32=self._k8v4_h32,
            )
            if decode_splits:
                dec_q = torch.empty((num_decode_tokens, self.num_heads, self.head_dim), dtype=q.dtype, device=q.device)
                dec_rel = q.new_empty((num_decode_tokens + 128, self.num_heads, self.rel_extent + 256))
                qr_clip_rel_only(
                    q[:num_decode_tokens], r[:num_decode_tokens],
                    self.q_scale, self.r_scale,
                    None if tau is None else tau[:num_decode_tokens],
                    self.rel_proj_shifted, dec_q, dec_rel,
                    conv_md.seq_idx[:num_decode_tokens],
                    md.query_start_loc[: num_decodes + 1], md.seq_lens[:num_decodes],
                    clip_threshold=self.qk_clip, rel_threshold=self.rel_clip,
                )
                dec_actual = md.num_decode_tokens
                max_q = min(self.max_decode_query_len, dec_actual - num_decodes + 1)
                rel_k8v4_decode_attention_cuda(
                    dec_q, key_cache, value_cache, dec_rel,
                    gate[:num_decode_tokens], sinks[:num_decode_tokens], output[:num_decode_tokens],
                    block_table=md.block_table[:num_decodes], cache_seqlens=md.seq_lens[:num_decodes],
                    cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                    max_query_len=max_q, num_actual_tokens=dec_actual,
                    softmax_scale=self.scaling, num_splits=decode_splits,
                    use_h32=self._k8v4_h32, pool=pool,
                )
            pf_q, pf_r = clip_qr(
                q[num_decode_tokens:], r[num_decode_tokens:],
                self.q_scale, self.r_scale,
                None if tau is None else tau[num_decode_tokens:],
                clip_threshold=self.qk_clip, rel_threshold=self.rel_clip,
            )
            nt = md.num_actual_tokens - (md.num_decode_tokens if num_decodes else 0)
            cu_q = md.query_start_loc[num_decodes:]
            if num_decodes:
                cu_q = cu_q - md.num_decode_tokens
            rel_k8v4_prefill_wmma_cuda(
                pf_q, pf_r, self.rel_logits_proj, key_cache, value_cache,
                gate[num_decode_tokens:], sinks[num_decode_tokens:], output[num_decode_tokens:],
                block_table=md.block_table[num_decodes:], cache_seqlens=md.seq_lens[num_decodes:],
                cu_seqlens_q=cu_q, max_query_len=md.max_query_len,
                num_actual_tokens=max(nt, 0), softmax_scale=self.scaling,
                use_h32=self._k8v4_h32, pool=pool,
            )
            return

        # Fast path 2: On-the-fly Tensor-Core R @ rel_proj WMMA prefill (eliminates global rel_logits!).
        if (
            self._use_cuda_attn_pf_wmma
            and num_decode_tokens < num_tokens
        ):
            kv_conv_prologue(
                k,
                v,
                self.k_sconv.conv_weight,
                self.v_sconv.conv_weight,
                k_dynamic,
                v_dynamic,
                conv_state.kv_cache,
                positions,
                conv_md.block_table,
                conv_md.seq_idx,
                conv_md.slot_mapping,
                conv_md.query_start,
                key_cache,
                value_cache,
                md.slot_mapping,
                clip_threshold=self.qk_clip,
                norm_eps=self.eps,
                tail_src_toks=conv_md.tail_src_toks,
                tail_req_slots=conv_md.tail_req_slots,
                num_tail_writes=conv_md.num_tail_writes,
                ckpt_dst=conv_md.layer_ckpt_dst(conv_state.ring_layer_idx),
                ckpt_b_pos=conv_md.ckpt_b_pos,
                ckpt_qstart=conv_md.ckpt_qstart,
                ckpt_start_pos=conv_md.ckpt_start_pos,
                ckpt_req_slots=conv_md.ckpt_req_slots,
                num_ckpt_writes=conv_md.num_ckpt_writes,
            )
            if decode_splits:
                # Mixed batch: materialize tiny sheared rel_logits ONLY for the decode prefix.
                dec_q = torch.empty(
                    (num_decode_tokens, self.num_heads, self.head_dim),
                    dtype=q.dtype,
                    device=q.device,
                )
                dec_rel = q.new_empty(
                    (num_decode_tokens + 128, self.num_heads, self.rel_extent + 256)
                )
                qr_clip_rel_only(
                    q[:num_decode_tokens],
                    r[:num_decode_tokens],
                    self.q_scale,
                    self.r_scale,
                    None if tau is None else tau[:num_decode_tokens],
                    self.rel_proj_shifted,
                    dec_q,
                    dec_rel,
                    conv_md.seq_idx[:num_decode_tokens],
                    md.query_start_loc[: num_decodes + 1],
                    md.seq_lens[:num_decodes],
                    clip_threshold=self.qk_clip,
                    rel_threshold=self.rel_clip,
                )
                dec_actual = md.num_decode_tokens
                max_q = min(self.max_decode_query_len, dec_actual - num_decodes + 1)
                dec_fn = rel_decode_attention_cuda if self._use_cuda_attn else rel_decode_attention
                dec_fn(
                    dec_q,
                    key_cache,
                    value_cache,
                    dec_rel,
                    gate[:num_decode_tokens],
                    sinks[:num_decode_tokens],
                    output[:num_decode_tokens],
                    block_table=md.block_table[:num_decodes],
                    cache_seqlens=md.seq_lens[:num_decodes],
                    cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                    max_query_len=max_q,
                    num_actual_tokens=dec_actual,
                    softmax_scale=self.scaling,
                    is_local=self.is_local,
                    num_splits=decode_splits,
                )
            pf_q, pf_r = clip_qr(
                q[num_decode_tokens:],
                r[num_decode_tokens:],
                self.q_scale,
                self.r_scale,
                None if tau is None else tau[num_decode_tokens:],
                clip_threshold=self.qk_clip,
                rel_threshold=self.rel_clip,
            )
            nt = md.num_actual_tokens - (md.num_decode_tokens if num_decodes else 0)
            cu_q = md.query_start_loc[num_decodes:]
            if num_decodes:
                cu_q = cu_q - md.num_decode_tokens
            rel_prefill_attention_wmma_cuda(
                pf_q,
                pf_r,
                self.rel_logits_proj,
                key_cache,
                value_cache,
                gate[num_decode_tokens:],
                sinks[num_decode_tokens:],
                output[num_decode_tokens:],
                block_table=md.block_table[num_decodes:],
                cache_seqlens=md.seq_lens[num_decodes:],
                cu_seqlens_q=cu_q,
                max_query_len=md.max_query_len,
                softmax_scale=self.scaling,
                window=self.sliding_window if self.is_local else 0,
                num_actual_tokens=max(nt, 0),
            )
            return

        clipped_q = q.new_empty(q.shape)
        rel_logits = q.new_empty((num_tokens + 128, self.num_heads, self.rel_extent + 256))

        attention_prologue(
            q,
            r,
            k,
            v,
            self.q_scale,
            self.r_scale,
            tau,
            self.rel_proj_shifted,
            self.k_sconv.conv_weight,
            self.v_sconv.conv_weight,
            k_dynamic,
            v_dynamic,
            conv_state.kv_cache,
            positions,
            conv_md.block_table,
            conv_md.seq_idx,
            conv_md.slot_mapping,
            conv_md.query_start,
            key_cache,
            value_cache,
            md.slot_mapping,
            clipped_q,
            rel_logits,
            md.query_start_loc,
            md.seq_lens,
            clip_threshold=self.qk_clip,
            rel_threshold=self.rel_clip,
            norm_eps=self.eps,
            tail_src_toks=conv_md.tail_src_toks,
            tail_req_slots=conv_md.tail_req_slots,
            num_tail_writes=conv_md.num_tail_writes,
            ckpt_dst=conv_md.layer_ckpt_dst(conv_state.ring_layer_idx),
            ckpt_b_pos=conv_md.ckpt_b_pos,
            ckpt_qstart=conv_md.ckpt_qstart,
            ckpt_start_pos=conv_md.ckpt_start_pos,
            ckpt_req_slots=conv_md.ckpt_req_slots,
            num_ckpt_writes=conv_md.num_ckpt_writes,
        )
        if decode_splits:
            mixed = num_decodes < md.seq_lens.shape[0]
            dec_actual = md.num_decode_tokens if mixed else md.num_actual_tokens
            max_q = (
                min(self.max_decode_query_len, dec_actual - num_decodes + 1)
                if mixed
                else md.max_query_len
            )
            dec_fn = rel_decode_attention_cuda if self._use_cuda_attn else rel_decode_attention
            dec_fn(
                clipped_q[:num_decode_tokens],
                key_cache,
                value_cache,
                rel_logits,
                gate[:num_decode_tokens],
                sinks[:num_decode_tokens],
                output[:num_decode_tokens],
                block_table=md.block_table[:num_decodes],
                cache_seqlens=md.seq_lens[:num_decodes],
                cu_seqlens_q=md.query_start_loc[: num_decodes + 1],
                max_query_len=max_q,
                num_actual_tokens=dec_actual,
                softmax_scale=self.scaling,
                is_local=self.is_local,
                num_splits=decode_splits,
            )
        if num_decode_tokens < num_tokens:
            nt = md.num_actual_tokens - (md.num_decode_tokens if num_decodes else 0)
            cu_q = md.query_start_loc[num_decodes:]
            if num_decodes:
                cu_q = cu_q - md.num_decode_tokens
            if self._use_cuda_attn_pf:
                rel_prefill_attention_cuda(
                    clipped_q[num_decode_tokens:],
                    key_cache,
                    value_cache,
                    rel_logits[num_decode_tokens:],
                    gate[num_decode_tokens:],
                    sinks[num_decode_tokens:],
                    output[num_decode_tokens:],
                    block_table=md.block_table[num_decodes:],
                    cache_seqlens=md.seq_lens[num_decodes:],
                    cu_seqlens_q=cu_q,
                    max_query_len=md.max_query_len,
                    softmax_scale=self.scaling,
                    window=self.sliding_window if self.is_local else 0,
                    num_actual_tokens=max(nt, 0),
                )
            else:
                pf_out = q.new_empty(
                    (num_tokens - num_decode_tokens, self.num_heads, self.head_dim),
                    dtype=torch.float32,
                )
                lse = q.new_empty((self.num_heads, pf_out.shape[0]), dtype=torch.float32)
                if nt > 0:
                    rel_attention(
                        clipped_q[num_decode_tokens : num_decode_tokens + nt],
                        key_cache,
                        value_cache,
                        pf_out[:nt],
                        lse[:, :nt],
                        rel_logits[num_decode_tokens:],
                        block_table=md.block_table[num_decodes:],
                        cache_seqlens=md.seq_lens[num_decodes:],
                        cu_seqlens_q=cu_q,
                        max_query_len=md.max_query_len,
                        softmax_scale=self.scaling,
                        window=self.sliding_window if self.is_local else 0,
                        num_splits=1,
                        mode=MODE_OUT_LSE,
                    )
                if nt < pf_out.shape[0]:
                    pf_out[nt:].zero_()
                    lse[:, nt:].zero_()
                gate_sink(
                    pf_out,
                    gate[num_decode_tokens:],
                    lse.t(),
                    sinks[num_decode_tokens:],
                    output[num_decode_tokens:],
                )
