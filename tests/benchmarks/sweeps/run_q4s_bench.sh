#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITES_DIR="$(cd "${SCRIPT_DIR}/../suites" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORK_DIR="${WORK_DIR:-${TMPDIR:-/tmp}/honeycomb_bench}"
mkdir -p "${WORK_DIR}"

TAG="$1"
VENV="$2"
EXTRA_ENV="${3:-}"
EXTRA_VLLM_ARGS="${4:-}"
PORT=8099
LOG="${WORK_DIR}/bench_${TAG}.server.log"
OUT_JSON="${WORK_DIR}/bench_${TAG}.json"

MODEL="${MODEL_PATH:-/data/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf}"
HF_CFG="/data/models/Qwen4-35B-A3B-GGUF/hf-vision-config"
VISION_ST="/data/models/Qwen4-35B-A3B-GGUF/qwen4_vision_tower.safetensors"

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
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${WORK_DIR}/vllm_cache_$(basename "$VENV")}"

export Q27_FUSE=0
export INKLING_V100=0
export Q4S_FUSE=1
export Q4S_GGUF_ADAPTER=1
export Q4S_EP4_GGUF=1
export Q4S_GGUF_DENSE=1
export Q4S_NVFP4_KV=1
export Q4S_PLE_PREC=auto
export Q4S_PROFILE=1
export Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2
export Q4S_REFINE=kv
export Q4S_HOST_KV=int8
export Q4S_NVFP4_PREFILL_DEQUANT_MAX_TOKENS=163840

if [ -n "$EXTRA_ENV" ]; then
  eval "$EXTRA_ENV"
fi

echo "=== Starting $TAG ($VENV) on GPUs 4,5,6,7 port $PORT ==="
"${VENV}/bin/vllm" serve "$MODEL" \
  --served-model-name Qwen4-35B-A3B-UD-Q6_K_XL \
  --hf-config-path "$HF_CFG" \
  --tokenizer "$HF_CFG" \
  --model-loader-extra-config "{\"multimodal_safetensors\":\"${VISION_ST}\"}" \
  --limit-mm-per-prompt "{\"image\":4,\"video\":0}" \
  --mm-processor-kwargs "{\"max_pixels\":1003520}" \
  --mm-encoder-attn-backend TORCH_SDPA \
  -tp 4 \
  --dtype half \
  --gpu-memory-utilization 0.92 \
  --max-model-len 163840 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --attention-backend FLASH_ATTN_V100 \
  --enable-prefix-caching \
  --partial-prefix-cache \
  --enable-prompt-tokens-details \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --trust-remote-code \
  $EXTRA_VLLM_ARGS \n  --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
SRV_PID=$!

cleanup() {
  echo "Stopping server PID $SRV_PID..."
  kill -TERM "$SRV_PID" 2>/dev/null || true
  for _ in $(seq 1 25); do
    kill -0 "$SRV_PID" 2>/dev/null || break
    sleep 1
  done
  kill -KILL "$SRV_PID" 2>/dev/null || true
  # Ensure all child GPU workers on GPUs 4..7 exited cleanly (never touching GPUs 0..3)
  for _ in $(seq 1 20); do
    u4=$(nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d " ")
    [ "${u4:-0}" -lt 50 ] && break
    sleep 1
  done
  u4=$(nvidia-smi -i 4 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d " ")
  if [ "${u4:-0}" -ge 50 ]; then
    for uuid in $(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F", " "\$1>=4 {print \$2}"); do
      for pid in $(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | grep "$uuid" | awk -F", " "{print \$1}"); do
        kill -9 "$pid" 2>/dev/null || true
      done
    done
    sleep 2
  fi
}
trap cleanup EXIT

READY=0
for i in $(seq 1 360); do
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
  --model Qwen4-35B-A3B-UD-Q6_K_XL \
  --out-json "$OUT_JSON"

echo "=== Key startup/runtime log lines ($TAG) ==="
grep -E "q4sfuse|sparse|SM70|PLE|prefetch|CUDA graph|ERROR|Traceback|CRITICAL" "$LOG" | head -n 55 || true
