#!/usr/bin/env bash
# Launch thinkingmachines/Inkling-2-Mini on 4x V100-SXM2-16GB with inkling_v100 (1Cat-vLLM v1.5.5b).
#
# Usage:
#   # Zero-KV DFly2-KV V2 drafter (0 B draft KV, zero draft prefill):
#   MODEL_DIR=/path/to/Inkling-2-Mini DFLY2_DIR=/path/to/Inkling-2-Mini-DFly2 ./serve_inkling.sh
#
# Optional env vars:
#   DFLY2_DIR=<path>               Zero-KV DFly2-KV drafter directory
#   INKLING_DFLY2_W4=1             Enable W4-g32 DFly2-KV projections + TP4 sentinel DirectPush (default: 1)
#   INKLING_DFLY2_SCREEN=1         Enable rotated 1-bit Hadamard Stage C draft screen (default: 1)
#   KV_DTYPE=fp8                   Target KV cache dtype: fp8 (default, near-lossless) or float16 (exact FP16 KV)
#   INKLING_FP8_DENSE_PATH=auto    Online per-channel FP8 QPN8 attention (`auto`, default) or offline .safetensors path
#   INKLING_FP8_TIERS=attn         Dense tiers quantized to FP8 (`attn` default keeps target lm_head exact FP16)
#   INKLING_SPEC_K="7@1,5@2,3@4"   Adaptive speculative verify width by concurrency
#   INKLING_K6V4=0                 Opt-in Global TurboQuant K6V4 paged KV (336 B/tok, bs=64/96, +32.4% GPU KV; composable with ELR)
#   INKLING_K6V4_SINKS=64          Exact-FP8 V side-pool sink tokens for K6V4 (0 disables)
#   INKLING_K6V4_RECENT=256        Exact-FP8 V side-pool recent window tokens for K6V4 (0 disables)
#   INKLING_TS_QJL2=0              Opt-in Global Tiered Two-Stage QJL2(K6V4) KV (160 B/tok GPU index, bs=64/192 + host-RAM K6V4 mirror; composable with ELR)
#   INKLING_TS_TOP_FRAC=0.125      Stage-2 K6V4 page upgrade budget for TS-QJL2 (0.125 or 0.25)
#   INKLING_TS_HOT_MB=256          Tier-1 GPU hot-page K6V4 LRU cache size per TP rank (MiB)
#   INKLING_K8V4=0                 Opt-in Global K8V4 paged KV (400 B/tok, bs=64/80, +17.1% GPU KV; composable with ELR & native CPU offload)
#   INKLING_K8V4_H32=1             H_32 Walsh-Hadamard V rotation for K8V4 (default: 1; recommended for Inkling V outliers)
#   INKLING_K8V4_SINKS=64          Exact-FP8 V side-pool sink token count for K8V4 (default: 64; 0 disables)
#   INKLING_K8V4_RECENT=256        Exact-FP8 V side-pool recent window tokens for K8V4 (default: 256; 0 disables)
#   INKLING_ELR_GLOBAL_KV=0        Opt-in ELR Last-Loop KV sharing on L11/L17 (set 1 to enable; composable with K6V4, TS-QJL2, or K8V4)
#   PREFIX_CACHING=1               Default 1 (--enable-prefix-caching auto-enables lossless RingAPC on top of RingConv; set 0 for --no-enable-prefix-caching)
#   KV_OFFLOAD_GB=0                Optional native Host RAM KV cache tier in GiB (e.g. 64 => --kv-offloading-backend native --kv-offloading-size 64)
#   INKLING_RING_APC_STRIDE=512    Token checkpoint stride for RingAPC prefix caching
#   INKLING_RING_APC_RETENTION=4096 SWA replay-window retention interval in tokens (0 = tail windows only)
#   INKLING_RING_APC_MAX_SLOTS=3072 Max pinned host-RAM checkpoints per TP rank (auto-6144 when KV_OFFLOAD_GB > 0)
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-${1:-}}"
if [ -z "$MODEL_DIR" ]; then
  echo "Usage: MODEL_DIR=/path/to/Inkling-2-Mini [DFLY2_DIR=...] $0" >&2
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"
export VLLM_USE_SPINLOOP_EXT="${VLLM_USE_SPINLOOP_EXT:-1}"
export VLLM_V41_PIN_CORES="${VLLM_V41_PIN_CORES:-0,1,2,3}"
export VLLM_V41_PIN_ENGINE="${VLLM_V41_PIN_ENGINE:-4}"
export INKLING_FP8_DENSE_PATH="${INKLING_FP8_DENSE_PATH:-auto}"
export INKLING_FP8_TIERS="${INKLING_FP8_TIERS:-attn}"
export INKLING_DFLY2_W4="${INKLING_DFLY2_W4:-1}"
export INKLING_DFLY2_SCREEN="${INKLING_DFLY2_SCREEN:-1}"
export INKLING_SPEC_K="${INKLING_SPEC_K:-7@1,5@2,3@4}"

ARGS=(
  "$MODEL_DIR"
  --served-model-name "${SERVED_NAME:-inkling-2-mini}"
  -tp 4
  --dtype half
  --kv-cache-dtype "${KV_DTYPE:-fp8}"
  --gpu-memory-utilization "${GPU_UTIL:-0.88}"
  --max-model-len "${MAX_LEN:-32768}"
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-4096}"
  --max-num-seqs "${MAX_SEQS:-32}"
  --host "${HOST:-127.0.0.1}"
  --port "${PORT:-8000}"
  -cc.mode=none
  -cc.cudagraph_mode=FULL_DECODE_ONLY
)

if [ "${PREFIX_CACHING:-1}" = "0" ]; then
  ARGS+=(--no-enable-prefix-caching)
else
  ARGS+=(--enable-prefix-caching)
fi

VLLM_VER="$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)"
if [[ "$VLLM_VER" == 1.5.4* || "$VLLM_VER" == 1.5.5* ]]; then
  ARGS+=(--no-split-mtp-phase-pure)
fi

if [ "${KV_OFFLOAD_GB:-0}" != "0" ]; then
  ARGS+=(--kv-offloading-backend native --kv-offloading-size "${KV_OFFLOAD_GB}")
fi

DRAFT_DIR="${DFLY2_DIR:-}"
if [ -n "$DRAFT_DIR" ]; then
  DRAFT_SAMPLE="${DRAFT_SAMPLE_METHOD:-probabilistic}"
  ARGS+=(
    --speculative-config
    "{\"method\":\"dflash\",\"model\":\"${DRAFT_DIR}\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"${DRAFT_SAMPLE}\"}"
  )
fi

[ -n "${EXTRA_ARGS:-}" ] && read -ra XA <<< "$EXTRA_ARGS" && ARGS+=("${XA[@]}")
exec vllm serve "${ARGS[@]}"
