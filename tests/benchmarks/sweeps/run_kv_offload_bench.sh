#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITES_DIR="$(cd "${SCRIPT_DIR}/../suites" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORK_DIR="${WORK_DIR:-${TMPDIR:-/tmp}/honeycomb_bench}"
mkdir -p "${WORK_DIR}"

MODE="$1"      # q4s_baseline | q4s_tier1 | q4s_tier2 | q4s_tier2_warm | q27_baseline | q27_tier2
VENV="${VENV:-/data/venvs/1cat_161}"
PORT=8099
RING_DIR="${RING_DIR:-/data/kv_flash_ring_bench}"
LOG="${WORK_DIR}/kvbench_${MODE}.server.log"
OUT_JSON="${WORK_DIR}/kvbench_${MODE}.json"

export PATH="/usr/local/cuda-12.9/bin:${VENV}/bin:${PATH}"
export CUDA_HOME=/usr/local/cuda-12.9
export HF_HUB_OFFLINE=1
export PYTHONHASHSEED=42
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4,5,6,7
export CUDA_DISABLE_PERF_BOOST=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_SPINLOOP_EXT=1
export VLLM_V41_PIN_CORES=12,13,14,15
export VLLM_V41_PIN_ENGINE=16

export Q4S_FUSE=0
export Q27_FUSE=0
export INKLING_V100=0

VLLM_ARGS=()
BENCH_ARGS=()
SERVED_NAME=""

case "$MODE" in
  q4s_baseline|q4s_tier1|q4s_tier2|q4s_tier2_warm)
    SERVED_NAME="Qwen4-35B-A3B-UD-Q6_K_XL"
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${WORK_DIR}/vllm_cache_q4s_q6kxl_vision_dp1}"
    export Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1
    export Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1
    export Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2
    export Q4S_SPEC_K="7@1,5@4,4@7,3@11"
    export Q4S_SPARSE_TARGET=1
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
      -tp 4 --dtype half
      --gpu-memory-utilization 0.88
      --num-gpu-blocks-override 160
      --max-model-len 163840 --max-num-seqs 16 --max-num-batched-tokens 8192
      --block-size 2048 --mamba-block-size 2048
      --attention-backend FLASH_ATTN_V100
      --enable-prefix-caching --partial-prefix-cache --prefix-caching-hash-algo sha256
      --enable-prompt-tokens-details
      --reasoning-parser qwen3
      --enable-auto-tool-choice --tool-call-parser qwen3_coder
      --trust-remote-code
    )
    BENCH_ARGS=(--sessions 20 --concurrency 4 --ctx-tokens 21500 --r1-max-tokens 64 --r2-max-tokens 192 --no-think --settle-s 4.0)

    if [[ "$MODE" == "q4s_tier1" ]]; then
      VLLM_ARGS+=(--kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"HoneycombTieredOffloadingSpec","cpu_bytes_to_use":30064771072,"eviction_policy":"lru","secondary_tiers":[]}}')
    elif [[ "$MODE" == "q4s_tier2" ]]; then
      rm -rf "${RING_DIR}/q4s"
      VLLM_ARGS+=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"HoneycombTieredOffloadingSpec\",\"cpu_bytes_to_use\":7516192768,\"eviction_policy\":\"lru\",\"secondary_tiers\":[{\"type\":\"honeycomb_flash_ring\",\"ring_dir\":\"${RING_DIR}/q4s\",\"max_bytes\":34359738368,\"n_read_threads\":16,\"n_write_threads\":8,\"direct_io\":true,\"shared_index\":true,\"log_interval_s\":10.0}]}")
    elif [[ "$MODE" == "q4s_tier2_warm" ]]; then
      VLLM_ARGS+=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"HoneycombTieredOffloadingSpec\",\"cpu_bytes_to_use\":7516192768,\"eviction_policy\":\"lru\",\"secondary_tiers\":[{\"type\":\"honeycomb_flash_ring\",\"ring_dir\":\"${RING_DIR}/q4s\",\"max_bytes\":34359738368,\"n_read_threads\":16,\"n_write_threads\":8,\"direct_io\":true,\"shared_index\":true,\"log_interval_s\":10.0}]}")
      BENCH_ARGS+=(--round2-only)
    fi
    ;;

  q27_baseline|q27_tier2)
    SERVED_NAME="qwen3.8-27b"
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${WORK_DIR}/vllm_cache_q27_nvfp4_1cat_161}"
    export Q27_FUSE=1 Q27_DP=1 Q27_DFLY2_W4=1 Q27_SPF=1 Q27_APC_FIX=1
    export Q27_DFLY2_CKPT=/data/models/Qwen3.8-27B-DFly2-Pilot-OnPolicy-NVFP4-FP8
    export Q27_SPEC_K="5@1,3@4,2@17"
    export Q27_TS_QJL2=1 Q27_TS_HOST_KV=int8 Q27_TS_REFINE=kv
    export Q27_TS_TOP_FRAC=0.125 Q27_TS_HOT_MB=256
    export Q27_K6V4=0 Q27_K6V4_SINKS=64 Q27_K6V4_RECENT=256
    export Q27_FUSE_BUILD="${Q27_FUSE_BUILD:-${HOME}/.cache/q27fuse/build}"

    VLLM_ARGS=(
      /data/models/Qwen3.8-27B-NVFP4
      --served-model-name "$SERVED_NAME"
      -tp 4 --dtype half --kv-cache-dtype fp8_e4m3
      --attention-backend FLASH_ATTN_V100
      --gpu-memory-utilization 0.88
      --num-gpu-blocks-override 110
      --max-model-len 32768 --max-num-batched-tokens 4096 --max-num-seqs 16
      --block-size 2048 --mamba-block-size 2048
      --trust-remote-code --seed 0
      --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'
      --enable-prefix-caching --partial-prefix-cache --prefix-caching-hash-algo sha256
      --enable-prompt-tokens-details
      --prefix-cache-retention-interval 8192 --mamba-cache-mode align
      --no-split-mtp-phase-pure
      --speculative-config '{"method":"mtp","num_speculative_tokens":5}'
    )
    BENCH_ARGS=(--sessions 14 --concurrency 4 --ctx-tokens 17500 --r1-max-tokens 64 --r2-max-tokens 192 --no-think --settle-s 4.0)

    if [[ "$MODE" == "q27_tier2" ]]; then
      rm -rf "${RING_DIR}/q27"
      VLLM_ARGS+=(--kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"HoneycombTieredOffloadingSpec\",\"cpu_bytes_to_use\":6442450944,\"eviction_policy\":\"lru\",\"secondary_tiers\":[{\"type\":\"honeycomb_flash_ring\",\"ring_dir\":\"${RING_DIR}/q27\",\"max_bytes\":25769803776,\"n_read_threads\":16,\"n_write_threads\":8,\"direct_io\":true,\"shared_index\":true,\"log_interval_s\":10.0}]}")
    fi
    ;;

  *)
    echo "Unknown MODE=$MODE" >&2
    exit 1
    ;;
esac

SRV_PID=""
cleanup() {
  if [[ -n "$SRV_PID" ]]; then
    echo "Stopping server PID=$SRV_PID..."
    kill -TERM -- -"$SRV_PID" 2>/dev/null || kill -TERM "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      if ! kill -0 "$SRV_PID" 2>/dev/null; then break; fi
      sleep 1
    done
    kill -KILL -- -"$SRV_PID" 2>/dev/null || kill -KILL "$SRV_PID" 2>/dev/null || true
  fi
  # Wait until Board 1 GPUs are fully released
  for _ in $(seq 1 20); do
    mem=$(nvidia-smi -i 4,5,6,7 --query-gpu=memory.used --format=csv,noheader,nounits | awk "{s+=\$1} END{print s}")
    if [[ "$mem" -lt 20 ]]; then break; fi
    sleep 1
  done
}
trap cleanup EXIT

echo "=== Launching $MODE on port $PORT (log: $LOG) ==="
"${VENV}/bin/vllm" serve "${VLLM_ARGS[@]}" --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
SRV_PID=$!

# Wait for /health
READY=0
for i in $(seq 1 300); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "Server exited early! Last 60 lines of $LOG:" >&2
    tail -n 60 "$LOG" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
    READY=1
    echo "Server READY after ${i}s"
    break
  fi
  sleep 1
done

if [[ "$READY" -ne 1 ]]; then
  echo "Server timed out waiting for /health! Last 60 lines of $LOG:" >&2
  tail -n 60 "$LOG" >&2
  exit 1
fi

grep -E "KV pool:|GPU KV cache size:|HoneycombTieredOffloadingSpec|honeycomb_flash_ring" "$LOG" | head -n 20 || true

"${VENV}/bin/python" "${SUITES_DIR}/bench_s_gg_c.py" \
  --base-url "http://127.0.0.1:${PORT}" \
  --model "$SERVED_NAME" \
  "${BENCH_ARGS[@]}" \
  --out-json "$OUT_JSON"

if [[ "$MODE" == *"tier2"* ]]; then
  echo "=== Flash Ring files & stats ==="
  ls -lh "${RING_DIR}/"* 2>/dev/null || true
  du -sh "${RING_DIR}/"* 2>/dev/null || true
  grep -E "honeycomb_flash_ring|honeycomb_kv:" "$LOG" | tail -n 25 || true
fi
