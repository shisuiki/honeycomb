#!/usr/bin/env bash
# Unified TP4 Board 1 (GPUs 4,5,6,7, :8099) convex-hull benchmark runner.
# NEVER touches Board 0 (GPUs 0..3) or live q4s-dp0.service.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITES_DIR="$(cd "${SCRIPT_DIR}/../suites" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORK_DIR="${WORK_DIR:-${TMPDIR:-/tmp}/honeycomb_bench}"
mkdir -p "${WORK_DIR}"

MODE="$1"      # q4s_q8kxl | q4s_nvfp4 | q27_nvfp4 | ink_nvfp4
TAG="$2"
VENV="$3"
EXTRA_ENV="${4:-}"
EXTRA_ARGS="${5:-}"

PORT=8099
LOG="${WORK_DIR}/bench_${TAG}.server.log"
OUT_JSON="${WORK_DIR}/bench_${TAG}.json"

export PATH="/usr/local/cuda-12.9/bin:${VENV}/bin:${PATH}"
export CUDA_HOME=/usr/local/cuda-12.9
export HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4,5,6,7
export CUDA_DISABLE_PERF_BOOST=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_SPINLOOP_EXT=1
export VLLM_V41_PIN_CORES=12,13,14,15
export VLLM_V41_PIN_ENGINE=16
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${WORK_DIR}/vllm_cache_${MODE}_$(basename "$VENV")}"

# Reset all plugin flags first
export Q4S_FUSE=0
export Q27_FUSE=0
export INKLING_V100=0

VLLM_ARGS=()
BENCH_ARGS=()
SERVED_NAME=""

case "$MODE" in
  q4s_q6kxl)
    SERVED_NAME="Qwen4-35B-A3B-UD-Q6_K_XL"
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${WORK_DIR}/vllm_cache_$(basename "$VENV")}"
    export Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1
    export Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1
    export Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2
    export Q4S_REFINE=kv Q4S_HOST_KV=int8
    export Q4S_NVFP4_PREFILL_DEQUANT_MAX_TOKENS=163840
    VLLM_ARGS=(
      /data/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
      --served-model-name "$SERVED_NAME"
      --hf-config-path /data/models/Qwen4-35B-A3B-GGUF/hf-vision-config
      --tokenizer /data/models/Qwen4-35B-A3B-GGUF/hf-vision-config
      --model-loader-extra-config '{"multimodal_safetensors":"/data/models/Qwen4-35B-A3B-GGUF/qwen4_vision_tower.safetensors"}'
      --limit-mm-per-prompt '{"image":4,"video":0}'
      --mm-processor-kwargs '{"max_pixels":1003520}'
      --mm-encoder-attn-backend TORCH_SDPA
      -tp 4 --dtype half --gpu-memory-utilization 0.92
      --max-model-len 163840 --max-num-seqs 16 --max-num-batched-tokens 8192
      --block-size 2048 --mamba-block-size 2048
      --attention-backend FLASH_ATTN_V100
      --enable-prefix-caching --partial-prefix-cache --enable-prompt-tokens-details
      --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
      --trust-remote-code
    )
    BENCH_ARGS=(--batches 1,4,8,12 --ctx-shared 26000 --ctx-unique 4000 --max-tokens 256)
    ;;

  q4s_q8kxl)
    SERVED_NAME="Qwen4-35B-A3B-UD-Q8_K_XL"
    export Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1
    export Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1
    export Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2
    export Q4S_REFINE=kv Q4S_HOST_KV=int8
    export Q4S_NVFP4_PREFILL_DEQUANT_MAX_TOKENS=163840
    VLLM_ARGS=(
      /data/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf
      --served-model-name "$SERVED_NAME"
      --hf-config-path /data/models/Qwen4-35B-A3B-GGUF/hf-vision-config
      --tokenizer /data/models/Qwen4-35B-A3B-GGUF/hf-vision-config
      --model-loader-extra-config '{"multimodal_safetensors":"/data/models/Qwen4-35B-A3B-GGUF/qwen4_vision_tower.safetensors"}'
      --limit-mm-per-prompt '{"image":4,"video":0}'
      --mm-processor-kwargs '{"max_pixels":1003520}'
      --mm-encoder-attn-backend TORCH_SDPA
      -tp 4 --dtype half --gpu-memory-utilization 0.92
      --max-model-len 163840 --max-num-seqs 16 --max-num-batched-tokens 8192
      --block-size 2048 --mamba-block-size 2048
      --attention-backend FLASH_ATTN_V100
      --enable-prefix-caching --partial-prefix-cache --enable-prompt-tokens-details
      --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
      --trust-remote-code
    )
    BENCH_ARGS=(--batches 1,4,8,12 --ctx-shared 26000 --ctx-unique 4000 --max-tokens 256)
    ;;

  q4s_nvfp4)
    SERVED_NAME="Qwen4-35B-A3B-NVFP4"
    export Q4S_FUSE=1 Q4S_EP4=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1
    export Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2
    export Q4S_REFINE=kv Q4S_HOST_KV=int8
    export Q4S_NVFP4_PREFILL_DEQUANT_MAX_TOKENS=163840
    VLLM_ARGS=(
      /data/models/Qwen4-35B-A3B-NVFP4
      --served-model-name "$SERVED_NAME"
      -tp 4 --dtype half --gpu-memory-utilization 0.90
      --max-model-len 163840 --max-num-seqs 16 --max-num-batched-tokens 8192
      --block-size 2048 --mamba-block-size 2048
      --attention-backend FLASH_ATTN_V100
      --enable-prefix-caching --partial-prefix-cache --enable-prompt-tokens-details
      --trust-remote-code
    )
    BENCH_ARGS=(--batches 1,4,8,12 --ctx-shared 26000 --ctx-unique 4000 --max-tokens 256)
    ;;

  q27_nvfp4)
    SERVED_NAME="qwen3.8-27b"
    export Q27_FUSE=1 Q27_DP=1 Q27_DFLY2_W4=1 Q27_SPF=1 Q27_APC_FIX=1
    export Q27_DFLY2_CKPT=/data/models/Qwen3.8-27B-DFly2-Pilot-OnPolicy-NVFP4-FP8
    export Q27_SPEC_K="5@1,3@4,2@17"
    export Q27_TS_QJL2=1 Q27_TS_HOST_KV=int8 Q27_TS_REFINE=kv
    export Q27_TS_TOP_FRAC=0.125 Q27_TS_HOT_MB=256
    export Q27_K6V4=0 Q27_K6V4_SINKS=64 Q27_K6V4_RECENT=256
    export Q27_FUSE_BUILD="${Q27_FUSE_BUILD:-${HOME}/.cache/q27fuse/build_$(basename "$VENV")}"
    VLLM_ARGS=(
      /data/models/Qwen3.8-27B-NVFP4
      --served-model-name "$SERVED_NAME"
      -tp 4 --dtype half --kv-cache-dtype fp8_e4m3
      --attention-backend FLASH_ATTN_V100
      --gpu-memory-utilization 0.88
      --max-model-len 32768 --max-num-batched-tokens 4096 --max-num-seqs 32
      --block-size 2048 --mamba-block-size 2048
      --trust-remote-code --seed 0
      --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'
      --enable-prefix-caching --partial-prefix-cache
      --prefix-cache-retention-interval 8192 --mamba-cache-mode align
      --no-split-mtp-phase-pure
      --speculative-config '{"method":"mtp","num_speculative_tokens":5}'
    )
    BENCH_ARGS=(--batches 1,4,8 --ctx-shared 20000 --ctx-unique 3000 --max-tokens 256 --skip-mixed)
    ;;

  ink_nvfp4)
    SERVED_NAME="inkling-2-mini"
    export INKLING_V100=1 INKLING_FP8_DENSE_PATH=auto INKLING_FP8_TIERS=attn
    export INKLING_DFLY2_W4=1 INKLING_DFLY2_SCREEN=1
    export INKLING_SPEC_K="7@1,5@2,3@4"
    export INKLING_TS_QJL2=1 INKLING_TS_HOST_KV=int8 INKLING_TS_REFINE=kv
    export INKLING_TS_TOP_FRAC=0.125 INKLING_TS_HOT_MB=384
    export INKLING_K6V4=0 INKLING_K6V4_SINKS=64 INKLING_K6V4_RECENT=256
    VLLM_ARGS=(
      /data/models/Inkling-2-Mini
      --served-model-name "$SERVED_NAME"
      -tp 4 --dtype half --kv-cache-dtype fp8
      --gpu-memory-utilization 0.88
      --max-model-len 32768 --max-num-batched-tokens 4096 --max-num-seqs 32
      --enable-prefix-caching --no-split-mtp-phase-pure
      --trust-remote-code --seed 0
      -cc.mode=none -cc.cudagraph_mode=FULL_DECODE_ONLY
      --speculative-config '{"method":"dflash","model":"/data/models/Inkling-2-Mini-DFly2-Pilot","num_speculative_tokens":7,"draft_sample_method":"greedy"}'
    )
    BENCH_ARGS=(--batches 1,4,8 --ctx-shared 20000 --ctx-unique 3000 --max-tokens 256 --skip-mixed)
    ;;

  *)
    echo "Unknown mode: $MODE"
    exit 1
    ;;
esac

if [ -n "$EXTRA_ENV" ]; then
  eval "$EXTRA_ENV"
fi

echo "=== Starting $TAG ($MODE, $VENV) on GPUs 4,5,6,7 port $PORT ==="
# shellcheck disable=SC2086
"${VENV}/bin/vllm" serve "${VLLM_ARGS[@]}" $EXTRA_ARGS --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
SRV_PID=$!

cleanup() {
  echo "Stopping server PID $SRV_PID..."
  kill -TERM "$SRV_PID" 2>/dev/null || true
  for _ in $(seq 1 25); do
    kill -0 "$SRV_PID" 2>/dev/null || break
    sleep 1
  done
  kill -KILL "$SRV_PID" 2>/dev/null || true
  for _ in $(seq 1 20); do
    u4=$(nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d " ")
    [ "${u4:-0}" -lt 50 ] && break
    sleep 1
  done
  u4=$(nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d " ")
  if [ "${u4:-0}" -ge 50 ]; then
    for uuid in $(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F", " '$1>=4 {print $2}'); do
      for pid in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep "$uuid" | awk -F", " '{print $1}'); do
        kill -9 "$pid" 2>/dev/null || true
      done
    done
    sleep 2
  fi
}
trap cleanup EXIT

READY=0
for i in $(seq 1 420); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "Server exited prematurely! Tail of $LOG:"
    tail -n 60 "$LOG"
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    echo "Server ready in ${i}s"
    break
  fi
  sleep 1
done

if [ "$READY" -ne 1 ]; then
  echo "Timed out waiting for server! Tail of $LOG:"
  tail -n 60 "$LOG"
  exit 1
fi

"${VENV}/bin/python" "${SUITES_DIR}/bench_swarm.py" \
  --url "http://127.0.0.1:${PORT}" \
  --model "$SERVED_NAME" \
  "${BENCH_ARGS[@]}" \
  --out-json "$OUT_JSON"

echo "=== Key startup/runtime log lines ($TAG) ==="
grep -E "q4sfuse|q27fuse|inkling_v100|sparse|SM70 compact|PLE|prefetch|CUDA graph|ERROR|Traceback|CRITICAL" "$LOG" | head -n 45 || true
