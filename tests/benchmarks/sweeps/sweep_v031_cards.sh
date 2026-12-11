#!/usr/bin/env bash
# Honeycomb v0.3.1 / 1Cat-vLLM v1.6.1 Full 4-Card Sweep Driver (Board 1: GPUs 4,5,6,7, :8099).
# NEVER touches Board 0 (GPUs 0..3) or live q4s-dp0.service (:8011).
#
# Usage:
#   bash tests/benchmarks/sweeps/sweep_v031_cards.sh [q4s_nvfp4|q4s_gguf|q27|ink|all]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PHASE="${1:-all}"

export VENV="${VENV:-/data/venvs/1cat_161}"
export WORK_DIR="${WORK_DIR:-/data/1cat/work/v161}"
export RESDIR="${RESDIR:-${WORK_DIR}/card_results_v031}"
export PORT="${PORT:-8099}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export VLLM_V41_PIN_CORES="${VLLM_V41_PIN_CORES:-12,13,14,15}"
export VLLM_V41_PIN_ENGINE="${VLLM_V41_PIN_ENGINE:-16}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export INKLING_V100_EXT_DIR="${INKLING_V100_EXT_DIR:-/data/1cat/work/v161/packages/inkling-v100/inkling_v100/_ext}"
export Q27_FUSE_BUILD="${Q27_FUSE_BUILD:-/data/1cat/work/v161/build_q27}"
FORCE="${FORCE:-0}"

mkdir -p "${RESDIR}"

M_Q6KXL="/data/models/Qwen4-35B-A3B-GGUF/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
M_Q8_0="/data/models/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
M_Q8KXL="/data/models/Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"

wait_board1_clean() {
  local gpus="${CUDA_VISIBLE_DEVICES}"
  for _ in $(seq 1 25); do
    local n
    n=$(nvidia-smi -i "${gpus}" --query-compute-apps=pid --format=csv,noheader | grep -c "[0-9]" || true)
    [ "$n" -eq 0 ] && return 0
    sleep 1
  done
  for pid in $(nvidia-smi -i "${gpus}" --query-compute-apps=pid --format=csv,noheader | sort -u); do
    kill -9 "$pid" 2>/dev/null || true
  done
  sleep 2
}

is_done() {
  local label="$1"
  [ "${FORCE}" = "1" ] && return 1
  local f="${RESDIR}/${label}.json"
  [ -s "$f" ] || return 1
  "${VENV}/bin/python" - "$f" <<'PY' >/dev/null 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("kv_cache_tokens", 0) > 0
panels = d.get("panels", {})
assert len(panels) > 0 or "fp16kv" in d.get("label", "")
PY
}

log_board1() {
  echo "[$(date -u +%H:%M:%S)] Board 1 (${CUDA_VISIBLE_DEVICES}) after $1:"
  nvidia-smi -i "${CUDA_VISIBLE_DEVICES}" --query-gpu=index,temperature.gpu,power.draw,clocks.mem,memory.used --format=csv,noheader
}

run_q4s_nvfp4_phase() {
  echo "================ PHASE: Q4S NVFP4 (v1.6.1 + v0.3.1) ================"
  # 1. Stock 1Cat-vLLM v1.6.1 MTP4 (FP16 KV, max_seqs=8)
  if ! is_done "q4s_v161_stock_mtp4"; then
    wait_board1_clean
    rm -f "${RESDIR}/q4s_v161_stock_mtp4.json"
    GPU_UTIL=0.86 MAX_SEQS=8 MAX_BATCHED=8192 \
    Q4S_FUSE=0 Q27_FUSE=0 INKLING_V100=0 \
    VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_q4s_nvfp4_1cat_161" \
    "${SCRIPT_DIR}/run_q4s_160.sh" \
      "q4s_v161_stock_mtp4" "prefill,decode,agentic" "1,4,8" "1,4,8" \
      '{"method":"mtp","num_speculative_tokens":4}'
    wait_board1_clean
    log_board1 "q4s_v161_stock_mtp4"
  fi

  # 2. Honeycomb EP4 + FP16 KV + DFly2-KV (Panel d KV capacity bar + reference)
  if ! is_done "q4s_v161_ep4_dfly2_fp16kv"; then
    wait_board1_clean
    rm -f "${RESDIR}/q4s_v161_ep4_dfly2_fp16kv.json"
    GPU_UTIL=0.86 MAX_SEQS=16 MAX_BATCHED=8192 \
    Q4S_FUSE=1 Q4S_EP4=1 Q4S_NVFP4_KV=0 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
    Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2 \
    Q4S_SPEC_K="7@1,5@4,4@7" Q4S_SPARSE_TARGET=1 \
    VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_q4s_nvfp4_1cat_161" \
    "${SCRIPT_DIR}/run_q4s_160.sh" \
      "q4s_v161_ep4_dfly2_fp16kv" "" "" "" ""
    wait_board1_clean
    log_board1 "q4s_v161_ep4_dfly2_fp16kv"
  fi

  # 3-6. Honeycomb v0.3.1 NVFP4 + NVFP4 QSA KV + FP8 PLE (auto, 4x masked UVA) + SM-split UVA + DFly2-KV
  for entry in \
    "q4s_v161_s874_refine_off:off:" \
    "q4s_v161_s874_refine_int8kv:kv:int8" \
    "q4s_v161_s874_refine_fp16v:v:fp16" \
    "q4s_v161_s874_refine_fp16kv:kv:fp16"; do
    IFS=":" read -r label refine host_kv <<< "${entry}"
    if ! is_done "${label}"; then
      wait_board1_clean
      rm -f "${RESDIR}/${label}.json"
      echo "=== [$(date -u +%H:%M:%S)] START ${label} (refine=${refine}, host_kv=${host_kv}) ==="
      GPU_UTIL=0.86 MAX_SEQS=16 MAX_BATCHED=8192 \
      Q4S_FUSE=1 Q4S_EP4=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
      Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2 \
      Q4S_SPEC_K="7@1,5@4,4@7" Q4S_SPARSE_TARGET=1 \
      Q4S_REFINE="${refine}" Q4S_HOST_KV="${host_kv}" \
      VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_q4s_nvfp4_1cat_161" \
      "${SCRIPT_DIR}/run_q4s_160.sh" \
        "${label}" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" ""
      wait_board1_clean
      log_board1 "${label}"
    fi
  done
}

run_q4s_gguf_phase() {
  echo "================ PHASE: Q4S GGUF (v1.6.1 + v0.3.1) ================"
  # Stock 1Cat-vLLM v1.6.1 GGUF baselines (race-free)
  for entry in \
    "q4s_v161_gguf_q6kxl_stock_nospec:${M_Q6KXL}:0.86" \
    "q4s_v161_gguf_q8_0_stock_nospec:${M_Q8_0}:0.86" \
    "q4s_v161_gguf_q8kxl_stock_nospec:${M_Q8KXL}:0.89"; do
    IFS=":" read -r label model util <<< "${entry}"
    if ! is_done "${label}"; then
      wait_board1_clean
      rm -f "${RESDIR}/${label}.json"
      echo "=== [$(date -u +%H:%M:%S)] STOCK GGUF: ${label} ==="
      GPU_UTIL="${util}" MAX_SEQS=16 MAX_BATCHED=8192 FN_HC_ASYNC_PULL=0 \
      Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=0 Q4S_GGUF_DENSE=0 Q4S_NVFP4_KV=0 Q4S_PLE_PREC=off Q4S_PROFILE=0 \
      VLLM_SM70_QWEN38_HYBRID_PLE=0 VLLM_PLE_CPU_OFFLOAD=0 VLLM_PLE_DISK_OFFLOAD=0 VLLM_QWEN4EXP_PLE_HOST_GIB=5.6 \
      VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_1cat_161" \
      "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
        "${label}" "${model}" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" "" \
        -- --kernel-config '{"ple_disk_cascade":false}'
      wait_board1_clean
      log_board1 "${label}"
    fi
  done

  # Honeycomb v0.3.1 GGUF (EP4 GGUF + Q8_0 Dense + 4x masked Q8_0 PLE + 52KiB SM-split UVA + DFly2-KV + spec_k)
  for entry in \
    "q4s_v161_gguf_q6kxl_refine_off:${M_Q6KXL}:off:" \
    "q4s_v161_gguf_q6kxl_refine_int8kv:${M_Q6KXL}:kv:int8" \
    "q4s_v161_gguf_q6kxl_refine_fp16kv:${M_Q6KXL}:kv:fp16" \
    "q4s_v161_gguf_q8_0_refine_off:${M_Q8_0}:off:" \
    "q4s_v161_gguf_q8kxl_refine_off:${M_Q8KXL}:off:" \
    "q4s_v161_gguf_q8kxl_refine_int8kv:${M_Q8KXL}:kv:int8" \
    "q4s_v161_gguf_q8kxl_refine_fp16kv:${M_Q8KXL}:kv:fp16"; do
    IFS=":" read -r label model refine host_kv <<< "${entry}"
    if ! is_done "${label}"; then
      wait_board1_clean
      rm -f "${RESDIR}/${label}.json"
      echo "=== [$(date -u +%H:%M:%S)] START ${label} (refine=${refine}, host_kv=${host_kv}) ==="
      GPU_UTIL=0.86 MAX_SEQS=16 MAX_BATCHED=8192 \
      Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
      Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2 \
      Q4S_SPEC_K="7@1,5@4,4@7" Q4S_SPARSE_TARGET=1 \
      Q4S_REFINE="${refine}" Q4S_HOST_KV="${host_kv}" \
      VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_1cat_161" \
      "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
        "${label}" "${model}" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" ""
      wait_board1_clean
      log_board1 "${label}"
    fi
  done
}

run_q27_phase() {
  echo "================ PHASE: Qwen3.8-27B (v1.6.1 + v0.3.1) ================"
  # Stock 1Cat-vLLM v1.6.1 MTP4 baselines (INT8 KV & FP8 KV)
  for entry in \
    "q27_v161_stock_mtp4_int8:int8" \
    "q27_v161_stock_mtp4_fp8:fp8_e4m3"; do
    IFS=":" read -r label kvd <<< "${entry}"
    if ! is_done "${label}"; then
      wait_board1_clean
      rm -f "${RESDIR}/${label}.json"
      echo "=== [$(date -u +%H:%M:%S)] STOCK Q27: ${label} ==="
      GPU_UTIL=0.88 MAX_SEQS=32 Q27_FUSE=0 Q4S_FUSE=0 INKLING_V100=0 \
      VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_q27_nvfp4_1cat_161" \
      "${SCRIPT_DIR}/run_q27_160.sh" \
        "${label}" "prefill,decode,agentic" "1,4,8,16" "1,4,8,16,32" "${kvd}" \
        '{"method":"mtp","num_speculative_tokens":4}'
      wait_board1_clean
      log_board1 "${label}"
    fi
  done

  # Honeycomb v0.3.1 q27fuse (DFly2-KV + FP8 / K6V4 / TS-QJL2 K6V4 / INT8 / FP16)
  local spec_dfly='{"method":"mtp","num_speculative_tokens":5}'
  for entry in \
    "q27_v161_fp8_dfly2:0:0::off" \
    "q27_v161_k6v4_dfly2:1:0::off" \
    "q27_v161_ts_qjl2_k6v4_dfly2:0:1:k6v4:off" \
    "q27_v161_ts_qjl2_int8kv_dfly2:0:1:int8:kv" \
    "q27_v161_ts_qjl2_fp16kv_dfly2:0:1:fp16:kv"; do
    IFS=":" read -r label k6v4 ts host_kv refine <<< "${entry}"
    if ! is_done "${label}"; then
      wait_board1_clean
      rm -f "${RESDIR}/${label}.json"
      echo "=== [$(date -u +%H:%M:%S)] START ${label} ==="
      GPU_UTIL=0.88 MAX_SEQS=32 \
      Q27_FUSE=1 Q27_DP=1 Q27_DFLY2_W4=1 Q27_SPF=1 Q27_APC_FIX=1 \
      Q27_DFLY2_CKPT=/data/models/Qwen3.8-27B-DFly2-Pilot-OnPolicy-NVFP4-FP8 \
      Q27_SPEC_K="5@1,3@4,2@17" \
      Q27_K6V4="${k6v4}" Q27_K6V4_SINKS=64 Q27_K6V4_RECENT=256 \
      Q27_TS_QJL2="${ts}" Q27_TS_HOST_KV="${host_kv}" Q27_TS_REFINE="${refine}" \
      Q27_TS_TOP_FRAC=0.125 Q27_TS_HOT_MB=512 \
      VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_q27_nvfp4_1cat_161" \
      "${SCRIPT_DIR}/run_q27_160.sh" \
        "${label}" "prefill,decode,agentic" "1,4,8,16" "1,4,8,16,32" "fp8_e4m3" "${spec_dfly}"
      wait_board1_clean
      log_board1 "${label}"
    fi
  done
}

run_ink_phase() {
  echo "================ PHASE: Inkling-2-Mini (v1.6.1 + v0.3.1) ================"
  local spec_dfly='{"method":"dflash","model":"/data/models/Inkling-2-Mini-DFly2-Pilot","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
  for entry in \
    "ink_v161_fp8_dfly2:0:0::off" \
    "ink_v161_k6v4_dfly2:1:0::off" \
    "ink_v161_ts_qjl2_k6v4_dfly2:0:1:k6v4:off" \
    "ink_v161_ts_qjl2_int8kv_dfly2:0:1:int8:kv" \
    "ink_v161_ts_qjl2_fp16kv_dfly2:0:1:fp16:kv"; do
    IFS=":" read -r label k6v4 ts host_kv refine <<< "${entry}"
    if ! is_done "${label}"; then
      wait_board1_clean
      rm -f "${RESDIR}/${label}.json"
      echo "=== [$(date -u +%H:%M:%S)] START ${label} ==="
      GPU_UTIL=0.88 MAX_SEQS=32 \
      INKLING_V100=1 INKLING_FP8_DENSE_PATH=auto INKLING_FP8_TIERS=attn \
      INKLING_DFLY2_W4=1 INKLING_DFLY2_SCREEN=1 INKLING_SPEC_K="7@1,5@2,3@4" \
      INKLING_K6V4="${k6v4}" INKLING_K6V4_SINKS=64 INKLING_K6V4_RECENT=256 \
      INKLING_TS_QJL2="${ts}" INKLING_TS_HOST_KV="${host_kv}" INKLING_TS_REFINE="${refine}" \
      INKLING_TS_TOP_FRAC=0.125 INKLING_TS_HOT_MB=384 \
      VLLM_CACHE_ROOT="${WORK_DIR}/vllm_cache_ink_nvfp4_1cat_161" \
      "${SCRIPT_DIR}/run_ink_160.sh" \
        "${label}" "prefill,decode,agentic" "1,4,8,16" "1,4,8,16,32" "fp8" "${spec_dfly}"
      wait_board1_clean
      log_board1 "${label}"
    fi
  done
}

case "${PHASE}" in
  q4s_nvfp4) run_q4s_nvfp4_phase ;;
  q4s_gguf)  run_q4s_gguf_phase ;;
  q4s)       run_q4s_nvfp4_phase; run_q4s_gguf_phase ;;
  q27)       run_q27_phase ;;
  ink)       run_ink_phase ;;
  q27_ink)   run_q27_phase; run_ink_phase ;;
  all)
    run_q4s_nvfp4_phase
    run_q4s_gguf_phase
    run_q27_phase
    run_ink_phase
    ;;
  *)
    echo "Unknown phase: ${PHASE}" >&2
    exit 2
    ;;
esac

echo "=== SWEEP PHASE '${PHASE}' COMPLETE ==="
