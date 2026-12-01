"""q27fuse - vLLM plugin for serving Qwen3.8-27B-NVFP4 on 4x Tesla V100-SXM2 (sm_70, 1Cat-vLLM v1.5.3 / v1.5.4).

Master switch:
  Q27_FUSE unset or 0 -> plugin is inert; any non-zero value enables the exact serving stack:
    - Decode & MTP verify: single-copy NVFP4 MLP (mlp_fp4.cu), single-pass QPN8 FP8 projections
      (fp8_lin.cu, fp8_gdn_in.cu), single-copy FP8 LM head (fp8_head.cu), split-KV verify attention
      (attn_mq.cu, attn_dec.cu), fused GDN decode/verify cores (gdn_core.cu, gdn_verify.cu, gdn_decode.cu),
      rotated 1-bit MTP draft screen (draft_screen.cu), step-tail fusions (tail_ops.cu), and batch-adaptive
      speculative length (Q27_SPEC_K).
    - Exact prefill (default ON): unified CUDA-graph-safe TP4 all-reduce + Gemma norm (arn.cu, M = 65..4608,
      Q27_ARN=1), cuBLAS algo 6 FP8 prefill GEMMs (pf_gemm.cu), and short/agentic W4/W8 GEMMs
      (mlp_short.cu, fp8_short.cu; Q27_SPF=0 opts out).

Opt-in lossy acceleration modes (default OFF):
  - Packed long prefill (Q27_PF_PK=1, optional Q27_PF_H32_PLANE=<dir> for 1-bit BF16 plane):
      Online H_32 Walsh-Hadamard INT4-(1,256) packed NVFP4 MLP (pk_h32.cu) with zero-sync Freivalds guard.
  - Opt-in K8V4 paged KV cache (Q27_K8V4=1, optional Q27_K8V4_SINKS=64 Q27_K8V4_RECENT=256):
      400 B/tok (1.28x KV layout, +36% live GPU KV capacity) with exact E4M3FN K8 + symmetric INT4-g32 V4,
      opt-in Exact-FP8 V side-pool for sinks + recent window (0-spill HMMA.884 attn_k8v4_mq.cu, DFly2-KV & MTP4).
  - Opt-in TurboQuant K6V4 paged KV cache (Q27_K6V4=1, default Q27_K6V4_SINKS=64 Q27_K6V4_RECENT=256):
      336 B/tok (1.524x KV layout over FP8) with full H_256 randomized Hadamard rotation, 6-bit sphere
      Lloyd-Max K6 + 4-bit sphere Lloyd-Max V4, zero-SMEM warp-shuffle LUTs, and Exact-FP8 V side-pool
      (0-spill HMMA.884 attn_k6v4_mq.cu, DFly2-KV & MTP4).
  - Opt-in Tiered Two-Stage QJL2(K6V4) KV cache (Q27_TS_QJL2=1, Q27_TS_TOP_FRAC=0.125):
      144 B/tok GPU VRAM Stage-1 index (3.56x over FP8) + Tier-1 GPU Hot-Page K6V4 LRU cache + Tier-2
      zero-copy mapped pinned Host-RAM K6V4 slab (0-spill HMMA.884 attn_ts_qjl2_mq.cu, DFly2-KV & MTP4).
"""
import logging
import os

log = logging.getLogger("q27fuse")


def enabled() -> bool:
    return (os.environ.get("Q27_FUSE", "") or "0").strip() != "0"


def register():
    if not enabled():
        if os.environ.get("Q27_SPEC_K"):
            log.warning("q27fuse: Q27_SPEC_K is set but Q27_FUSE is unset/0; ignored")
        return
    log.info(
        "q27fuse: enabled (Q27_FUSE=%s, Q27_SPEC_K=%s, Q27_SPF=%s, Q27_PF_PK=%s, Q27_K8V4=%s, Q27_K6V4=%s, Q27_TS_QJL2=%s, Q27_DFLY2=%s)",
        os.environ.get("Q27_FUSE"),
        os.environ.get("Q27_SPEC_K", ""),
        os.environ.get("Q27_SPF", "1"),
        os.environ.get("Q27_PF_PK", "0"),
        (os.environ.get("Q27_K8V4", "0") or "0").strip() not in ("", "0", "false", "False"),
        (os.environ.get("Q27_K6V4", "0") or "0").strip() not in ("", "0", "false", "False"),
        (os.environ.get("Q27_TS_QJL2", "0") or "0").strip() not in ("", "0", "false", "False"),
        bool(os.environ.get("Q27_DFLY2_CKPT", "").strip()),
    )
    from . import apc, draftscreen, gdnv, head, patch, spec_k, tail, tail_mtp

    has_dfly2 = bool(os.environ.get("Q27_DFLY2_CKPT", "").strip())
    apc.apply()
    patch.apply()
    spec_k.apply()
    if not has_dfly2:
        draftscreen.apply()
    tail.apply()
    if not has_dfly2:
        tail_mtp.apply()
    head.apply()  # wraps tail's get_top_tokens
    if gdnv.CKPT_FIX and patch._on("Q27_GDNV"):
        gdnv.install_ckpt_fix()

    if (os.environ.get("Q27_SPF", "1") or "1").strip() != "0":
        from . import shortpf

        shortpf.apply()

    if (os.environ.get("Q27_TS_QJL2", "0") or "0").strip() not in ("", "0", "false", "False"):
        from . import ts_qjl2

        ts_qjl2.apply()
    elif (os.environ.get("Q27_K6V4", "0") or "0").strip() not in ("", "0", "false", "False"):
        from . import k6v4

        k6v4.apply()
    elif (os.environ.get("Q27_K8V4", "0") or "0").strip() not in ("", "0", "false", "False"):
        from . import k8v4

        k8v4.apply()

    if has_dfly2:
        from . import dfly2

        dfly2.apply()
