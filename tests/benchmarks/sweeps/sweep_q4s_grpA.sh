#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITES_DIR="$(cd "${SCRIPT_DIR}/../suites" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORK_DIR="${WORK_DIR:-${TMPDIR:-/tmp}/honeycomb_bench}"
mkdir -p "${WORK_DIR}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_V41_PIN_CORES=12,13,14,15
export VLLM_V41_PIN_ENGINE=16
export PORT=8012
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GPU_UTIL=0.86
export MAX_SEQS=16
export MAX_BATCHED=8192
export Q4S_FUSE=1
export Q4S_EP4=1
export Q4S_NVFP4_KV=1
export Q4S_BF16_PLE=1
export Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2

wait_gpus_clean() {
  for _ in $(seq 1 20); do
    local n
    n=$(nvidia-smi -i 0,1,2,3 --query-compute-apps=pid --format=csv,noheader | grep -c "[0-9]" || true)
    [ "$n" -eq 0 ] && return 0
    sleep 1
  done
  for pid in $(nvidia-smi -i 0,1,2,3 --query-compute-apps=pid --format=csv,noheader | sort -u); do
    kill -9 "$pid" 2>/dev/null || true
  done
  sleep 2
}

run_one() {
  local label="$1" refine="$2" host_kv="$3"
  wait_gpus_clean
  rm -f "${RESDIR:-${WORK_DIR}/card_results}/${label}.json"
  echo ""
  echo "================================================================"
  echo "[$(date -u +%H:%M:%S)] START ${label} (Q4S_REFINE=${refine}, Q4S_HOST_KV=${host_kv})"
  echo "================================================================"
  Q4S_REFINE="$refine" \
  Q4S_HOST_KV="$host_kv" \
  VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_${label}" \
  "${SCRIPT_DIR}/run_q4s_160.sh" \
    "$label" \
    "prefill,decode,agentic" \
    "1,4,8,16" \
    "1,2,4,8,16" \
    ""
  wait_gpus_clean
  echo "[$(date -u +%H:%M:%S)] TEMPS AFTER ${label}:"
  nvidia-smi -i 0,1,2,3 --query-gpu=index,temperature.gpu,temperature.memory,power.draw,memory.used --format=csv,noheader
}

run_one "q4s_v160_s874_refine_off"    "off" ""
run_one "q4s_v160_s874_refine_int8kv" "kv"  "int8"
run_one "q4s_v160_s874_refine_fp16v"  "v"   "fp16"
run_one "q4s_v160_s874_refine_fp16kv" "kv"  "fp16"

echo ""
echo "=== Q4S SWEEP COMPLETE ==="
