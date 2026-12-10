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
export INKLING_V100=1
export INKLING_FP8_DENSE_PATH=auto
export INKLING_FP8_TIERS=attn
export INKLING_DFLY2_W4=1
export INKLING_DFLY2_SCREEN=1
export INKLING_SPEC_K="7@1,5@2,3@4"

SPEC_JSON="{\"method\":\"dflash\",\"model\":\"/data/models/Inkling-2-Mini-DFly2-Pilot\",\"num_speculative_tokens\":7,\"draft_sample_method\":\"probabilistic\"}"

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
  INKLING_K6V4="$k6v4" \
  INKLING_K6V4_SINKS=64 \
  INKLING_K6V4_RECENT=256 \
  INKLING_TS_QJL2="$ts" \
  INKLING_TS_HOST_KV="$host_kv" \
  INKLING_TS_REFINE="$refine" \
  INKLING_TS_TOP_FRAC=0.125 \
  INKLING_TS_HOT_MB=384 \
  VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_${label}" \
  "${SCRIPT_DIR}/run_ink_160.sh" \
    "$label" \
    "prefill,decode,agentic" \
    "1,4,8,16" \
    "1,4,8,16,32" \
    "fp8" \
    "$SPEC_JSON"
  wait_gpus_clean
  echo "[$(date -u +%H:%M:%S)] TEMPS & RAM AFTER ${label}:"
  nvidia-smi -i 0,1,2,3 --query-gpu=index,temperature.gpu,temperature.memory,power.draw,memory.used --format=csv,noheader
  free -h | grep Mem:
}

run_one "ink_v160_fp8_dfly2"            0 0 ""     "off"
run_one "ink_v160_k6v4_dfly2"           1 0 ""     "off"
run_one "ink_v160_ts_qjl2_k6v4_dfly2"   0 1 "k6v4" "off"
run_one "ink_v160_ts_qjl2_int8kv_dfly2" 0 1 "int8" "kv"
run_one "ink_v160_ts_qjl2_fp16kv_dfly2" 0 1 "fp16" "kv"

echo ""
echo "=== INKLING SWEEP COMPLETE ==="
