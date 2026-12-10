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
export GPU_UTIL=0.88
export MAX_SEQS=32
export Q27_FUSE=1
export Q27_DP=1
export Q27_DFLY2_W4=1
export Q27_SPF=1
export Q27_APC_FIX=1
export Q27_DFLY2_CKPT=/data/models/Qwen3.8-27B-DFly2-Pilot-OnPolicy-NVFP4-FP8
export Q27_SPEC_K="5@1,3@4,2@17"

SPEC_JSON="{\"method\":\"mtp\",\"num_speculative_tokens\":5}"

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
  local label="$1" k6v4="$2" ts="$3" host_kv="$4" refine="$5"
  wait_gpus_clean
  rm -f "${RESDIR:-${WORK_DIR}/card_results}/${label}.json"
  echo ""
  echo "================================================================"
  echo "[$(date -u +%H:%M:%S)] START ${label} (K6V4=${k6v4} TS=${ts} HOST_KV=${host_kv} REFINE=${refine})"
  echo "================================================================"
  Q27_K6V4="$k6v4" \
  Q27_K6V4_SINKS=64 \
  Q27_K6V4_RECENT=256 \
  Q27_TS_QJL2="$ts" \
  Q27_TS_HOST_KV="$host_kv" \
  Q27_TS_REFINE="$refine" \
  Q27_TS_TOP_FRAC=0.125 \
  Q27_TS_HOT_MB=256 \
  VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_${label}" \
  "${SCRIPT_DIR}/run_q27_160.sh" \
    "$label" \
    "prefill,decode,agentic" \
    "1,4,8,16" \
    "1,4,8,16,32" \
    "fp8_e4m3" \
    "$SPEC_JSON"
  wait_gpus_clean
  echo "[$(date -u +%H:%M:%S)] TEMPS & RAM AFTER ${label}:"
  nvidia-smi -i 0,1,2,3 --query-gpu=index,temperature.gpu,temperature.memory,power.draw,memory.used --format=csv,noheader
  free -h | grep Mem:
}

run_one "q27_v160_fp8_dfly2"            0 0 ""     "off"
run_one "q27_v160_k6v4_dfly2"           1 0 ""     "off"
run_one "q27_v160_ts_qjl2_k6v4_dfly2"   0 1 "k6v4" "off"
run_one "q27_v160_ts_qjl2_int8kv_dfly2" 0 1 "int8" "kv"
run_one "q27_v160_ts_qjl2_fp16kv_dfly2" 0 1 "fp16" "kv"

echo ""
echo "=== Q27 SWEEP COMPLETE ==="
