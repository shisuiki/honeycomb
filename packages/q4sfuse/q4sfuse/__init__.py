"""q4sfuse - Volta (sm_70) vLLM plugin for Qwen4-35B-A3B-NVFP4 (Q4S) on 1Cat-vLLM v1.6.0.

Zero edits to 1Cat-vLLM site-packages; completely inert for non-Q4S models (Q27, Inkling-2-Mini).

Capabilities layered cleanly on top of 1Cat-vLLM v1.6.0's native Qwen4Moe engine
(sharded H=2048 HCX LL AllReduce, K=128 signed-INT8 QPN8 GDN/QSA/out_proj, GPU-resident
FP16 QSA KV, native HMMA D=256 QSA Page4 prefill, and hybrid pinned PLE):
  - **EP4 NVFP4 MoE (`ep4_moe.py`)**: replaces TP4 skinny (`I_local=128`) with full-width
    EP4 (`64` experts/rank, `I=512`), seamlessly wired into `v1.6.0`'s `enable_sm70_ll_partial_hc`
    (1-kernel TP4 LL `allreduce_combine_norm`) and HC sequence-parallel prefill (`Q4S_EP4=0` opts out).
  - **Zero-KV `DFly2-KV` Drafter (`dfly2.py`)**: 319M-param `gamma=7` block-diffusion +
    `AttentiveCorrection` drafter reading target QSA layers `[27, 31, 35, 39]` directly on GPU HBM
    with `0 B` draft KV and `0` extra indexer compute (`Q4S_DFLY2_CKPT=<dir>`).
  - **Native GPU-Resident NVFP4 QSA KV + Indexer `chunk64` (`qsa_nvfp4.py`)**: packs OCP NVFP4
    (`E2M1 + E4M3FN-g16 + FP32 gscale`, `148 B/side/tok` self-contained per block) directly inside
    `v1.6.0`'s managed GPU KV pool (`~3.02x` FP16 capacity, `0 B` extra KV VRAM), with `~49 us`
    transient block dequant onto `v1.6.0`'s HMMA `D=256` prefill kernels and native `H=4` NVFP4
    decode (`Q4S_NVFP4_KV=0` opts out to `v1.6.0` FP16 device KV).
  - **Lossless BF16 Pinned-Host PLE (`ple_bf16.py`)**: replaces the checkpoint's single-scale FP8
    PLE table (`160M x 128`) with the upstream `Qwen/Qwen4-35B-A3B` BF16 shards (`9.54 GiB/rank`
    in page-locked host RAM, `0 B` GPU VRAM) gathered over UVA via an opaque SM70 custom op for
    both prefill and decode (`Q4S_BF16_PLE=0` opts out to checkpoint FP8 PLE).
  - **Clean `v1.6.0` Auto-Profile (`profile.py`)**: defaults to No-Spec or Zero-KV `DFly2-KV`
    (never activates target MTP head or DFlash2/DSpark2).

Master switch:
  `Q4S_FUSE=0` disables the plugin; default is enabled (`1`).
"""

from __future__ import annotations

import logging
import os

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse")
except Exception:
    log = logging.getLogger("q4sfuse")

_REGISTERED = False


def enabled() -> bool:
    return (os.environ.get("Q4S_FUSE", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def register() -> None:
    global _REGISTERED
    if _REGISTERED or not enabled():
        return
    _REGISTERED = True

    from . import (
        dfly2,
        ep4_moe,
        ep4_moe_gguf,
        gguf_adapter,
        gguf_dense,
        hc_ll_chunk64,
        ple_bf16,
        profile,
        qsa_nvfp4,
        spec_k,
    )

    gguf_adapter.install()
    hc_ll_chunk64.install()
    ep4_moe.install()
    ep4_moe_gguf.install()
    gguf_dense.install()
    qsa_nvfp4.install()
    ple_bf16.install()
    dfly2.install()
    spec_k.install()
    profile.install()

    # Optional online FP8 dense override (default OFF on v1.6.0, which already runs native
    # K=128 signed-INT8 QPN8 GDN/QSA/out_proj + H=2048 LL HCX).
    if (os.environ.get("Q4S_FP8_DENSE", "0") or "0").strip().lower() in ("1", "true", "yes", "on"):
        from . import fp8_dense

        fp8_dense.install()

    log.info(
        "q4sfuse: registered Qwen4-35B-A3B v1.6.0 stack (EP4 NVFP4=%s / EP4 GGUF=%s MoE + "
        "Q8_0 GGUF dense=%s, QSA NVFP4 KV=%s, HC-LL-chunk64=%s, PLE UVA=%s[nvfp4=%s,gguf=%s], Zero-KV DFly2-KV=%s)",
        ep4_moe.is_ep4_enabled(),
        ep4_moe_gguf.is_ep4_gguf_enabled(),
        gguf_dense.gguf_dense_enabled(),
        qsa_nvfp4.enabled(),
        hc_ll_chunk64.hc_ll_chunk64_enabled(),
        ple_bf16.ple_prec_setting(),
        ple_bf16.active_label(is_gguf=False),
        ple_bf16.active_label(is_gguf=True),
        dfly2.enabled(),
    )
