"""Unit & registration test suite for Honeycomb `q4sfuse` on 1Cat-vLLM v1.6.0 (Q4S)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch


def test_registration_and_profile() -> None:
    import q4sfuse
    from q4sfuse.profile import is_q4s_config
    from vllm.config.kernel import KernelConfig
    from vllm.sm70_profiles import auto_profile as ap

    q4sfuse.register()

    cfg = SimpleNamespace(
        architectures=["Qwen4MoeForConditionalGeneration"],
        model_type="qwen4_moe",
        text_config=SimpleNamespace(model_type="qwen4_moe_text", hidden_size=2048),
    )
    assert is_q4s_config(cfg)

    non_q4s = SimpleNamespace(
        architectures=["Qwen3_5ForCausalLM"],
        model_type="qwen3_5",
        text_config=SimpleNamespace(model_type="qwen3_5_text", hidden_size=5120),
    )
    assert not is_q4s_config(non_q4s)

    fake_mc = SimpleNamespace(
        hf_config=cfg,
        hf_text_config=cfg.text_config,
        model="/data/models/Qwen4-35B-A3B-NVFP4",
        is_moe=True,
    )
    hw = ap.probe_hardware(include_native_ops=False)

    # 1. Default without Q4S_DFLY2_CKPT -> clean No-Spec (no auto-MTP4), preserving v1.6.0 sharded HCX.
    prev_ckpt = os.environ.pop("Q4S_DFLY2_CKPT", None)
    try:
        ea = SimpleNamespace(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            mixed_prefill_step_latency_ms=0,
            attention_backend=None,
            disable_custom_all_reduce=False,
            speculative_config=None,
            max_num_batched_tokens=None,
            max_num_seqs=None,
            split_mtp_phase_pure=None,
            kernel_config=KernelConfig(),
        )
        rep = ap.resolve_sm70_auto_profile(ea, fake_mc, hardware=hw, argv=[])
        assert rep.enabled and rep.family == "qwen38_flash_next", rep
        assert ea.kernel_config.hc_weight_storage == "sharded", ea.kernel_config
        assert ea.speculative_config is None, f"Unexpected auto-spec: {ea.speculative_config}"
        print(
            f"[PASS] v1.6.0 Q4S No-Spec auto-profile "
            f"(hc={ea.kernel_config.hc_weight_storage}, spec={ea.speculative_config})"
        )
    finally:
        if prev_ckpt is not None:
            os.environ["Q4S_DFLY2_CKPT"] = prev_ckpt


def test_ep4_moe_cuda() -> None:
    if not torch.cuda.is_available():
        return
    from q4sfuse.ep4_moe import verify_parity_unit_test

    verify_parity_unit_test(device="cuda:0", batch_sizes=(1, 4, 8, 16, 64, 512), verbose=True)


if __name__ == "__main__":
    test_registration_and_profile()
    test_ep4_moe_cuda()
    print("ALL q4sfuse v1.6.0 TESTS PASSED!")
