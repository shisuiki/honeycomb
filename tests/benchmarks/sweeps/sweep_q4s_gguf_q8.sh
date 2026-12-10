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

M_Q8KXL="/data/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
M_Q8_0="/data/models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
RESDIR="${RESDIR:-${WORK_DIR}/card_results}"

wait_gpus_clean() {
  for _ in $(seq 1 25); do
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

log_temps() {
  echo "[$(date -u +%H:%M:%S)] TEMPS AFTER $1:"
  nvidia-smi -i 0,1,2,3 --query-gpu=index,temperature.gpu,temperature.memory,power.draw,memory.used --format=csv,noheader
}

run_stock() {
  local label="$1" model="$2" kld_out="$3"
  wait_gpus_clean
  rm -f "${RESDIR}/${label}.json"
  echo "=== [$(date -u +%H:%M:%S)] STOCK: ${label} ==="
  if ! FN_HC_ASYNC_PULL=0 \
    Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=0 Q4S_GGUF_DENSE=0 Q4S_NVFP4_KV=0 Q4S_PLE_PREC=off Q4S_PROFILE=0 \
    VLLM_SM70_QWEN38_HYBRID_PLE=0 VLLM_PLE_CPU_OFFLOAD=0 VLLM_PLE_DISK_OFFLOAD=0 VLLM_QWEN4EXP_PLE_HOST_GIB=5.6 \
    KLD_DOCS=8 COLLECT_KLD_OUT="$kld_out" \
    "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
      "$label" "$model" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" "" \
      -- --kernel-config "{\"ple_disk_cascade\":false}"; then
    echo "=== [${label}] retrying Stock with GPU_UTIL=0.89 ==="
    wait_gpus_clean
    rm -f "${RESDIR}/${label}.json"
    GPU_UTIL=0.89 FN_HC_ASYNC_PULL=0 \
    Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=0 Q4S_GGUF_DENSE=0 Q4S_NVFP4_KV=0 Q4S_PLE_PREC=off Q4S_PROFILE=0 \
    VLLM_SM70_QWEN38_HYBRID_PLE=0 VLLM_PLE_CPU_OFFLOAD=0 VLLM_PLE_DISK_OFFLOAD=0 VLLM_QWEN4EXP_PLE_HOST_GIB=5.6 \
    KLD_DOCS=8 COLLECT_KLD_OUT="$kld_out" \
    "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
      "$label" "$model" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" "" \
      -- --kernel-config "{\"ple_disk_cascade\":false}"
  fi
  wait_gpus_clean
  log_temps "$label"
}

run_fuse_nospec() {
  local label="$1" model="$2" kld_out="$3"
  wait_gpus_clean
  rm -f "${RESDIR}/${label}.json"
  echo "=== [$(date -u +%H:%M:%S)] FUSE NO-SPEC: ${label} ==="
  Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
  KLD_DOCS=8 COLLECT_KLD_OUT="$kld_out" \
  "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
    "$label" "$model" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" ""
  wait_gpus_clean
  log_temps "$label"
}

run_fuse_s874() {
  local label="$1" model="$2" refine="$3" host_kv="$4"
  wait_gpus_clean
  rm -f "${RESDIR}/${label}.json"
  echo "=== [$(date -u +%H:%M:%S)] FUSE S874: ${label} (refine=${refine}, host_kv=${host_kv}) ==="
  Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
  Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2 \
  Q4S_REFINE="$refine" Q4S_HOST_KV="$host_kv" \
  "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
    "$label" "$model" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" ""
  wait_gpus_clean
  log_temps "$label"
}

# === PART 1: UD-Q8_K_XL ===
run_stock       "q4s_gguf_q8kxl_stock_nospec"            "$M_Q8KXL" "${RESDIR}/kld_q4s_q8kxl_stock_8doc.json"
run_fuse_nospec "q4s_gguf_q8kxl_fuse_nospec"             "$M_Q8KXL" "${RESDIR}/kld_q4s_q8kxl_fuse_8doc.json"
"${VENV:-/data/venvs/1cat_160}/bin/python" "${SUITES_DIR}/eval_kld.py" compare \
  --ref "${RESDIR}/kld_q4s_q8kxl_stock_8doc.json" \
  --cand "${RESDIR}/kld_q4s_q8kxl_fuse_8doc.json"
run_fuse_s874   "q4s_gguf_q8kxl_fuse_s874_refine_off"    "$M_Q8KXL" "off" ""
run_fuse_s874   "q4s_gguf_q8kxl_fuse_s874_refine_int8kv" "$M_Q8KXL" "kv"  "int8"
run_fuse_s874   "q4s_gguf_q8kxl_fuse_s874_refine_fp16kv" "$M_Q8KXL" "kv"  "fp16"

# === PART 2: Q8_0 ===
run_stock       "q4s_gguf_q8_0_stock_nospec"             "$M_Q8_0"  "${RESDIR}/kld_q4s_q8_0_stock_8doc.json"
run_fuse_nospec "q4s_gguf_q8_0_fuse_nospec"              "$M_Q8_0"  "${RESDIR}/kld_q4s_q8_0_fuse_8doc.json"
"${VENV:-/data/venvs/1cat_160}/bin/python" "${SUITES_DIR}/eval_kld.py" compare \
  --ref "${RESDIR}/kld_q4s_q8_0_stock_8doc.json" \
  --cand "${RESDIR}/kld_q4s_q8_0_fuse_8doc.json"
"${VENV:-/data/venvs/1cat_160}/bin/python" "${SUITES_DIR}/eval_kld.py" compare \
  --ref "${RESDIR}/kld_q4s_q8kxl_stock_8doc.json" \
  --cand "${RESDIR}/kld_q4s_q8_0_fuse_8doc.json"
run_fuse_s874   "q4s_gguf_q8_0_fuse_s874_refine_off"     "$M_Q8_0"  "off" ""
run_fuse_s874   "q4s_gguf_q8_0_fuse_s874_refine_int8kv"  "$M_Q8_0"  "kv"  "int8"

echo "=== UD-Q8_K_XL & Q8_0 FULL SWEEPS COMPLETE ==="
