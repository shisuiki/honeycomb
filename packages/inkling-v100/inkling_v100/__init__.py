"""Volta (sm_70) plugin for serving thinkingmachines/Inkling-2-Mini on 1Cat-vLLM v1.6.0.

Zero edits to 1Cat-vLLM site-packages; zero interference with Qwen3.8-27B / q27fuse.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger("inkling_v100")
_REGISTERED = False


def register() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("INKLING_V100", "1") == "0":
        return
    _REGISTERED = True

    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    from .configs import (
        INKLING2_ARCHITECTURE,
        INKLING2_LOOP_ARCHITECTURE,
        Inkling2DFly2Config,
        Inkling2LoopMMConfig,
        Inkling2MMConfig,
        Inkling2ModelConfig,
    )
    from .quant_config import Inkling2QuantConfig

    # 1. Register HF config classes for AutoConfig / vLLM get_config.
    _CONFIG_REGISTRY["inkling2_loop"] = Inkling2LoopMMConfig
    _CONFIG_REGISTRY["inkling2"] = Inkling2MMConfig
    _CONFIG_REGISTRY["inkling2_model"] = Inkling2ModelConfig
    _CONFIG_REGISTRY["inkling2_loop_text"] = Inkling2ModelConfig
    _CONFIG_REGISTRY["inkling2_dfly2_kv"] = Inkling2DFly2Config

    # 2. Register quantization config (takes precedence over config.json's ModelOpt block).
    register_quantization_config("inkling2")(Inkling2QuantConfig)

    # 3. Register model architectures (lazy module path to avoid early torch/CUDA init).
    ModelRegistry.register_model(
        INKLING2_LOOP_ARCHITECTURE,
        "inkling_v100.model:Inkling2LoopForConditionalGeneration",
    )
    ModelRegistry.register_model(
        INKLING2_ARCHITECTURE,
        "inkling_v100.model:Inkling2ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "I2MDFly2DraftModel",
        "inkling_v100.dfly2:Inkling2DFly2DraftModel",
    )
    ModelRegistry.register_model(
        "DFlashI2MDFly2DraftModel",
        "inkling_v100.dfly2:Inkling2DFly2DraftModel",
    )

    # 4. Route `inkling2_dfly2_kv` draft configs without editing 1Cat-vLLM site-packages.
    _install_dfly2_speculator_hook()
    from .conv_state import install_ring_conv_hook
    from .spec_k import apply_spec_k

    install_ring_conv_hook()
    apply_spec_k()
    _install_sm70_runtime_compat()
    log.info(
        "inkling_v100: registered Inkling2Loop/Inkling2/DFly2 configs, quant, models, and speculator hook for sm_70"
    )


def _install_sm70_runtime_compat() -> None:
    """Install Volta CUDA 12.8+ conditional-graph stall bypass (1.6.0 backport) & compact_half_topk chunk64."""
    try:
        import torch
        from vllm.v1.worker.gpu.spec_decode import sm70_sparse_target as _st

        if not hasattr(_st, "_volta_cuda128_conditional_graph_stall") and not getattr(
            _st, "_hc_cu128_patched", False
        ):
            parts = (getattr(torch.version, "cuda", None) or "").split(".")
            if len(parts) >= 2 and (int(parts[0]), int(parts[1])) >= (12, 8):
                orig_tg = getattr(_st, "try_graph_greedy_draft_rejection", None)
                orig_cap = getattr(_st, "maybe_capture_sparse_target_graphs", None)
                if orig_tg is not None:
                    def _g_tg(model, rej, hidden, *a, **kw):
                        if hidden.device.type == "cuda" and torch.cuda.get_device_capability(hidden.device) == (7, 0):
                            return None
                        return orig_tg(model, rej, hidden, *a, **kw)
                    _st.try_graph_greedy_draft_rejection = _g_tg
                if orig_cap is not None:
                    def _g_cap(spec, *a, **kw):
                        if spec.device.type == "cuda" and torch.cuda.get_device_capability(spec.device) == (7, 0):
                            return None
                        return orig_cap(spec, *a, **kw)
                    _st.maybe_capture_sparse_target_graphs = _g_cap
                _st._hc_cu128_patched = True
    except Exception:
        pass
    try:
        import torch
        from vllm.model_executor.layers import sm70_compact_topk as _ct

        orig_ct = getattr(_ct, "compact_half_topk", None)
        if orig_ct is not None and not getattr(orig_ct, "_hc_chunk64_wrapped", False):
            def _chunked_ct(logits: torch.Tensor):
                if logits.ndim == 2 and logits.shape[0] <= 64:
                    return orig_ct(logits)
                if (
                    not logits.is_cuda
                    or logits.dtype != torch.float16
                    or logits.ndim != 2
                    or logits.shape[0] <= 0
                    or logits.stride(1) != 1
                ):
                    return None
                rows = int(logits.shape[0])
                vals = torch.empty((rows, 64), dtype=torch.float32, device=logits.device)
                ids = torch.empty((rows, 64), dtype=torch.int64, device=logits.device)
                for s in range(0, rows, 64):
                    e = min(s + 64, rows)
                    res = orig_ct(logits[s:e])
                    if res is None:
                        return None
                    vals[s:e].copy_(res[0])
                    ids[s:e].copy_(res[1])
                return vals, ids

            _chunked_ct._hc_chunk64_wrapped = True  # type: ignore[attr-defined]
            _ct.compact_half_topk = _chunked_ct  # type: ignore[assignment]
    except Exception:
        pass


def _is_inkling2_dfly2(vllm_config) -> bool:
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None:
        return False
    if os.environ.get("INKLING_DFLY2_CKPT", "").strip():
        mc_archs = getattr(vllm_config.model_config.hf_config, "architectures", None) or ()
        if any("Inkling2" in a for a in mc_archs):
            return True
    draft_cfg = getattr(spec, "draft_model_config", None)
    hf_cfg = getattr(draft_cfg, "hf_config", None)
    if hf_cfg is None:
        return False
    if getattr(hf_cfg, "model_type", None) == "inkling2_dfly2_kv":
        return True
    inner = getattr(hf_cfg, "model", None)
    if getattr(inner, "model_type", None) == "inkling2_dfly2_kv":
        return True
    archs = getattr(hf_cfg, "architectures", None) or ()
    return ("I2MDFly2DraftModel" in archs) or ("DFlashI2MDFly2DraftModel" in archs)


def _install_dfly2_speculator_hook() -> None:
    import sys
    import vllm.v1.worker.gpu.spec_decode as sd

    if getattr(sd.init_speculator, "_inkling_v100_wrapped", False):
        return
    orig_init = sd.init_speculator

    def _wrapped_init_speculator(vllm_config, device):
        if _is_inkling2_dfly2(vllm_config):
            from .dfly2 import Inkling2DFly2Speculator

            return Inkling2DFly2Speculator(vllm_config, device)
        return orig_init(vllm_config, device)

    _wrapped_init_speculator._inkling_v100_wrapped = True  # type: ignore[attr-defined]
    sd.init_speculator = _wrapped_init_speculator
    mr = sys.modules.get("vllm.v1.worker.gpu.model_runner")
    if mr is not None and getattr(mr, "init_speculator", None) is orig_init:
        mr.init_speculator = _wrapped_init_speculator
