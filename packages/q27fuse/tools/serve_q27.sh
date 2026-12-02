#!/usr/bin/env bash
# Launch Qwen3.8-27B-NVFP4 on 4x V100-SXM2-16GB with q27fuse (1Cat-vLLM v1.5.3 / v1.5.4).
#
# Usage:
#   # Preferred zero-KV DFly2-KV drafter (0 B draft KV, zero draft prefill):
#   MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 Q27_DFLY2_CKPT=/path/to/Qwen3.8-27B-DFly2/nvfp4_fp8 ./serve_q27.sh [MAX_SEQS]
#
# Optional env vars:
#   SPEC=dfly2             Speculative mode: dfly2 (default, requires Q27_DFLY2_CKPT), mtp4, or none (target-only)
#   Q27_DFLY2_CKPT=""      Path to Qwen3.8-27B DFly2-KV checkpoint (NVFP4-FP8 / FP8 / BF16)
#   Q27_FUSE=1             Enable q27fuse plugin (default: 1; set 0 for stock 1Cat-vLLM)
#   Q27_SPF=1              Enable exact short/agentic prefill kernels (default: 1)
#   Q27_PF_PK=0            Opt-in packed H_32 long prefill (default: 0; optional Q27_PF_H32_PLANE=<dir> for 1-bit plane)
#   Q27_K6V4=0             Opt-in TurboQuant K6V4 paged KV cache (336 B/tok, 1.524x vs FP8; +62.5% live GPU KV)
#   Q27_K6V4_SINKS=64      Exact-FP8 V side-pool sink tokens for K6V4 (0 disables)
#   Q27_K6V4_RECENT=256    Exact-FP8 V side-pool recent window tokens for K6V4 (0 disables)
#   Q27_TS_QJL2=0          Opt-in Tiered Two-Stage QJL2(K6V4) KV cache (144 B/tok GPU index, 3.41x live GPU KV + host-RAM K6V4 mirror)
#   Q27_TS_TOP_FRAC=0.125  Stage-2 K6V4 page upgrade budget for TS-QJL2 (0.125 or 0.25)
#   Q27_TS_HOT_MB=256      Tier-1 GPU hot-page K6V4 LRU cache size per TP rank (MiB)
#   Q27_K8V4=0             Opt-in K8V4 paged KV cache (400 B/tok, 1.28x vs FP8; +36% live GPU KV, fastest C1/C16, native CPU offload compatible)
#   Q27_K8V4_H32=0         Opt-in H_32 Walsh-Hadamard V rotation for K8V4 (default: 0)
#   Q27_K8V4_SINKS=64      Exact-FP8 V side-pool sink token count for K8V4 (default: 64; 0 disables)
#   Q27_K8V4_RECENT=256    Exact-FP8 V side-pool recent window tokens for K8V4 (default: 256; 0 disables)
#   KV_OFFLOAD_GB=0        Optional native Host RAM KV cache tier in GiB (e.g. 64 => --kv-offloading-backend native --kv-offloading-size 64; works with FP8, K8V4, and K6V4)
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-${1:-}}"
if [ -z "$MODEL_DIR" ]; then
  echo "Usage: MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 Q27_DFLY2_CKPT=/path/to/dfly2/nvfp4_fp8 $0 [MAX_SEQS]" >&2
  exit 1
fi
MAX_SEQS="${MAX_SEQS:-${2:-64}}"
SPEC="${SPEC:-dfly2}"

export Q27_FUSE="${Q27_FUSE:-1}"
export Q27_SPF="${Q27_SPF:-1}"

ARGS=(
  "$MODEL_DIR"
  --served-model-name "${SERVED_NAME:-qwen3.8-27b}"
  --host "${HOST:-127.0.0.1}"
  --port "${PORT:-8000}"
  --tensor-parallel-size 4
  --dtype half
  --kv-cache-dtype fp8_e4m3
  --attention-backend FLASH_ATTN_V100
  --max-model-len "${MAX_LEN:-16384}"
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-4096}"
  --max-num-seqs "$MAX_SEQS"
  --gpu-memory-utilization "${GPU_UTIL:-0.90}"
  --trust-remote-code
  --seed 0
  --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'
)

if [ "${KV_OFFLOAD_GB:-0}" != "0" ]; then
  ARGS+=(--kv-offloading-backend native --kv-offloading-size "${KV_OFFLOAD_GB}")
fi

if [ "$SPEC" = "dfly2" ]; then
  if [ -z "${Q27_DFLY2_CKPT:-}" ]; then
    echo "SPEC=dfly2 requires Q27_DFLY2_CKPT=/path/to/Qwen3.8-27B-DFly2/nvfp4_fp8 (see https://huggingface.co/shisuiki/Qwen3.8-27B-GLA-g4-DFly2)" >&2
    exit 1
  fi
  export Q27_SPEC_K="${Q27_SPEC_K:-5@1,3@4,2@17}"
  ARGS+=(
    --no-split-mtp-phase-pure
    --enable-prefix-caching
    --partial-prefix-cache
    --mamba-cache-mode align
    --speculative-config '{"method":"mtp","num_speculative_tokens":5}'
  )
  [ -n "${GRAPH_SIZES:-}" ] && ARGS+=(--compilation-config "{\"cudagraph_capture_sizes\": [$GRAPH_SIZES]}")
elif [[ "$SPEC" =~ ^mtp[1-9]$ ]]; then
  VLLM_VER="$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null || true)"
  if [[ "$VLLM_VER" == 1.5.4* ]]; then
    export Q27_SPEC_K="${Q27_SPEC_K:-4@1,3@9,1@16,2@17,1@22}"
    ARGS+=(--no-split-mtp-phase-pure)
  else
    export Q27_SPEC_K="${Q27_SPEC_K:-4@1,3@2,4@3,3@4,1@16,2@17,1@22}"
    ARGS+=(--mixed-prefill-step-latency-ms 0)
  fi
  ARGS+=(
    --enable-prefix-caching
    --partial-prefix-cache
    --mamba-cache-mode align
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${SPEC#mtp}}"
  )
  [ -n "${GRAPH_SIZES:-}" ] && ARGS+=(--compilation-config "{\"cudagraph_capture_sizes\": [$GRAPH_SIZES]}")
else
  ARGS+=(
    --no-enable-prefix-caching
    --compilation-config "{\"cudagraph_capture_sizes\": [${GRAPH_SIZES:-1,2,4,8,12,16,24,32,48,64}]}"
  )
fi

[ -n "${EXTRA_ARGS:-}" ] && read -ra XA <<< "$EXTRA_ARGS" && ARGS+=("${XA[@]}")
exec vllm serve "${ARGS[@]}"
