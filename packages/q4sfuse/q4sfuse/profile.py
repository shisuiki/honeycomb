"""Q4S (Qwen4-35B-A3B-NVFP4) 1Cat-vLLM v1.6.0 auto-profile hook.

Preserves 1Cat-vLLM v1.6.0's native Qwen4-35B-A3B defaults (sharded H=2048 HCX LL AllReduce,
native K=128 signed-INT8 QPN8 GDN/QSA/out_proj, GPU-resident FP16 QSA KV, native HMMA D=256
Page4 prefill, and hybrid pinned PLE) while enforcing our serving policy:
  - Default speculation is either No-Spec (opt out of v1.6.0's auto-MTP4 head) or Zero-KV
    `DFly2-KV` when `Q4S_DFLY2_CKPT` is set (`gamma=7`, `0 B` draft KV, `DCP=1`).
  - Never activates the target MTP head or DFlash2/DSpark2.

Opt out with `Q4S_PROFILE=0`.
"""

from __future__ import annotations

import logging
import os
from typing import Any

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.profile")
except Exception:
    log = logging.getLogger("q4sfuse.profile")

_INSTALLED = False


def is_q4s_config(hf_cfg: Any) -> bool:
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


def install() -> None:
    global _INSTALLED
    if _INSTALLED or os.environ.get("Q4S_PROFILE", "1") == "0":
        return
    _INSTALLED = True

    try:
        import vllm.sm70_profiles.auto_profile as ap
    except Exception as exc:
        log.debug("q4sfuse.profile: auto_profile unavailable (%s)", exc)
        return

    if getattr(ap.resolve_sm70_auto_profile, "_q4s_profile_wrapped", False):
        return

    orig_resolve = ap.resolve_sm70_auto_profile

    def _wrapped_resolve(engine_args: Any, model_config: Any, *args: Any, **kwargs: Any):
        hf_cfg = getattr(model_config, "hf_config", None)
        is_q4s = is_q4s_config(hf_cfg)

        from . import dfly2 as _dfly2_mod
        from . import gguf_dense as _gguf_dense_mod
        from . import ple_bf16 as _ple_bf16_mod

        dfly2_active = _dfly2_mod.enabled()
        model_path_str = str(getattr(model_config, "model", "") or "").lower()
        is_gguf = (
            str(getattr(model_config, "quantization", "") or "").lower() == "gguf"
            or model_path_str.endswith(".gguf")
        )
        # Under `torch.compile`, upstream GDN (`qwen_gdn_linear_attn.py:3191`) and QSA
        # (`qsa.py:2584,2599`) elide `if not torch.compiler.is_compiling(): wait_hc_ag_peers_if_needed`
        # for compiled prefill graphs whenever `in_proj_qkvz`/`qkv_proj` use `F.linear` (FP16 on
        # NVFP4 & UD-Q8_K_XL) or fallback `GGUFLinearMethod`, racing against async NVLink HC AG
        # pulls (+0.088 NLL corruption). Defaulting `FN_HC_ASYNC_PULL=0` uses the fused 1-kernel
        # `hc_p2p_up_gate_mix_peers_pull` synchronously with zero race across all Q4S checkpoints.
        if is_q4s:
            os.environ.setdefault("FN_HC_ASYNC_PULL", "0")
        ple_uva_active = _ple_bf16_mod.is_active(is_gguf=is_gguf)
        ple_label = _ple_bf16_mod.active_label(is_gguf=is_gguf)
        ple_gib = _ple_bf16_mod.ple_host_gib_budget(is_gguf=is_gguf)

        # When running Q4S without DFly2 and without explicit speculative CLI flags, opt out of
        # 1Cat-vLLM v1.6.0's automatic MTP4 head so default mode is clean No-Spec.
        explicit_flags, explicit_kc_keys = ap._extract_explicit_cli_flags(kwargs.get("argv"))
        kc = getattr(engine_args, "kernel_config", None)
        if kc is not None:
            explicit_kc_keys = set(explicit_kc_keys) | set(
                getattr(kc, "model_fields_set", ()) or ()
            )
        spec_explicit = bool(
            getattr(engine_args, "speculative_config", None) is not None
            or getattr(engine_args, "spec_method", None)
            or getattr(engine_args, "spec_model", None)
            or getattr(engine_args, "spec_tokens", None)
            or (explicit_flags & {"speculative_config", "spec_method", "spec_model", "spec_tokens"})
        )

        # Serve BOTH prefill and decode directly from the 4x TP ranks' UVA pinned-host PLE table
        # (5.07 GiB/rank for FP8-g32 / native GGUF Q8_0, or 9.54 GiB/rank for BF16; 0 B GPU VRAM)
        # without spawning a redundant disk-offload PleOffloadWorker.
        explicit_ple_offload = any(
            k in os.environ
            for k in (
                "VLLM_SM70_QWEN38_HYBRID_PLE",
                "VLLM_PLE_CPU_OFFLOAD",
                "VLLM_PLE_DISK_OFFLOAD",
            )
        )
        ple_uva_applied = False
        if is_q4s and ple_uva_active and not explicit_ple_offload:
            os.environ["VLLM_SM70_QWEN38_HYBRID_PLE"] = "0"
            os.environ["VLLM_PLE_CPU_OFFLOAD"] = "0"
            os.environ["VLLM_PLE_DISK_OFFLOAD"] = "0"
            os.environ.setdefault("VLLM_QWEN4EXP_PLE_HOST_GIB", f"{ple_gib:.1f}")
            if kc is not None and "ple_disk_cascade" not in explicit_kc_keys:
                kc.ple_disk_cascade = False
            ple_uva_applied = True

        prev_disable_mtp = os.environ.get("VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS")
        injected_opt_out = False
        if is_q4s and not dfly2_active and not spec_explicit and prev_disable_mtp is None:
            os.environ["VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS"] = "1"
            injected_opt_out = True
        try:
            report = orig_resolve(engine_args, model_config, *args, **kwargs)
        finally:
            if injected_opt_out:
                os.environ.pop("VLLM_1CAT_DISABLE_SM70_MTP_DEFAULTS", None)

        if not getattr(report, "enabled", False) or not is_q4s:
            return report

        if ple_uva_applied:
            report.applied_defaults["q4s_ple_uva"] = f"{ple_label}_pinned_host_{ple_gib:.1f}gib"

        # When Q4S_DFLY2_CKPT is set and user didn't pass --speculative-config, wire K=7 DFly2-KV
        # automatically (using method="mtp" transport which Q4SDFly2Speculator intercepts with 0 draft KV).
        if dfly2_active:
            if not spec_explicit:
                engine_args.speculative_config = {
                    "method": "mtp",
                    "num_speculative_tokens": 7,
                    "draft_sample_method": "greedy",
                    "attention_backend": "FLASH_ATTN_V100",
                }
                report.applied_defaults["speculative_config"] = "q4s_dfly2_k7"
            if "decode_context_parallel_size" not in explicit_flags:
                engine_args.decode_context_parallel_size = 1
                report.applied_defaults["decode_context_parallel_size"] = 1

        from . import qsa_nvfp4 as _qsa_nvfp4_mod

        # v1.6.1 auto_profile lowered default block_size from 2048 -> 1024, which halves
        # _split_mtp_concurrent_prefill_cap's block floor (2048 -> 1024) and doubles transient
        # NVFP4-KV prefill dequantizations under concurrent swarms (-30% B=4/8, 2.2x inj_TTFT).
        # Preserve block_size=2048 for Q4S_NVFP4_KV unless explicitly overridden via CLI or Q4S_BLOCK_SIZE=auto.
        bs_env = (os.environ.get("Q4S_BLOCK_SIZE", "2048") or "2048").strip().lower()
        if _qsa_nvfp4_mod.enabled() and bs_env not in ("auto", "0", "off", "none", "false"):
            try:
                target_bs = int(bs_env)
            except ValueError:
                target_bs = 2048
            if "block_size" not in explicit_flags and getattr(engine_args, "block_size", None) != target_bs:
                engine_args.block_size = target_bs
                report.applied_defaults["block_size"] = target_bs
            if "mamba_block_size" not in explicit_flags and getattr(engine_args, "mamba_block_size", None) != target_bs:
                engine_args.mamba_block_size = target_bs
                report.applied_defaults["mamba_block_size"] = target_bs

        log.info(
            "q4sfuse.profile: v1.6.0/v1.6.1 Q4S profile active (gguf=%s, ep4=True, nvfp4_kv=%s, ple_uva=%s(%s), dfly2=%s, bs=%s, spec=%s)",
            is_gguf,
            _qsa_nvfp4_mod.enabled(),
            ple_uva_applied,
            ple_label,
            dfly2_active,
            getattr(engine_args, "block_size", None),
            getattr(engine_args, "speculative_config", None),
        )
        return report

    _wrapped_resolve._q4s_profile_wrapped = True  # type: ignore[attr-defined]
    ap.resolve_sm70_auto_profile = _wrapped_resolve
