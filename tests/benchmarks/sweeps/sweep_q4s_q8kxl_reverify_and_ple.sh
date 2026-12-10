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
M_NVFP4="/data/models/Qwen4-35B-A3B-NVFP4"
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

# === PART A: Re-verify UD-Q8_K_XL with profile.py FN_HC_ASYNC_PULL=0 fix ===
wait_gpus_clean
rm -f "${RESDIR}/q4s_gguf_q8kxl_fuse_nospec.json"
echo "=== [$(date -u +%H:%M:%S)] Re-run UD-Q8_K_XL fuse No-Spec (8-doc KLD + full panels) ==="
Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
KLD_DOCS=8 COLLECT_KLD_OUT="${RESDIR}/kld_q4s_q8kxl_fuse_8doc.json" \
"${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
  q4s_gguf_q8kxl_fuse_nospec \
  "$M_Q8KXL" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" ""
wait_gpus_clean

echo "=== 8-doc KLD AFTER FIX: UD-Q8_K_XL Stock vs q4sfuse ==="
"${VENV:-/data/venvs/1cat_160}/bin/python" "${SUITES_DIR}/eval_kld.py" compare \
  --ref "${RESDIR}/kld_q4s_q8kxl_stock_8doc.json" \
  --cand "${RESDIR}/kld_q4s_q8kxl_fuse_8doc.json"

for entry in \
  "q4s_gguf_q8kxl_fuse_s874_refine_off:off:" \
  "q4s_gguf_q8kxl_fuse_s874_refine_int8kv:kv:int8" \
  "q4s_gguf_q8kxl_fuse_s874_refine_fp16kv:kv:fp16"; do
  IFS=":" read -r label refine host_kv <<< "$entry"
  wait_gpus_clean
  rm -f "${RESDIR}/${label}.json"
  echo "=== [$(date -u +%H:%M:%S)] Re-run ${label} ==="
  Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
  Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2 \
  Q4S_REFINE="$refine" Q4S_HOST_KV="$host_kv" \
  "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
    "$label" "$M_Q8KXL" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" ""
  wait_gpus_clean
done

# === PART B: PLE Precision 8-doc KLD Sweep (Q4S_NVFP4_KV=0, pure PLE isolation!) ===
# B1: High-precision >4 bpw model (UD-Q8_K_XL): BF16 PLE vs Q8_0 PLE vs FP8-g32 PLE
for prec in bf16 q8_0 fp8; do
  wait_gpus_clean
  echo "=== [$(date -u +%H:%M:%S)] PLE Sweep: UD-Q8_K_XL Q4S_PLE_PREC=${prec} (8-doc KLD, FP16 KV) ==="
  Q4S_FUSE=1 Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1 Q4S_NVFP4_KV=0 Q4S_PLE_PREC="$prec" Q4S_PROFILE=1 \
  KLD_DOCS=8 COLLECT_KLD_OUT="${RESDIR}/kld_ple_q8kxl_${prec}_8doc.json" \
  "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
    "ple_q8kxl_${prec}" "$M_Q8KXL" "" "" "" "" \
    -- --compilation-config "{\"cudagraph_mode\":\"NONE\"}"
  wait_gpus_clean
done

# B2: 4-bpw model (Qwen4-35B-A3B-NVFP4): BF16 PLE vs Q8_0 PLE vs FP8-g32 PLE vs off (checkpoint FP8)
for prec in bf16 q8_0 fp8 off; do
  wait_gpus_clean
  echo "=== [$(date -u +%H:%M:%S)] PLE Sweep: NVFP4 Q4S_PLE_PREC=${prec} (8-doc KLD, FP16 KV) ==="
  EXTRA_ENV=""
  EXTRA_CLI=()
  if [ "$prec" = "off" ]; then
    VLLM_SM70_QWEN38_HYBRID_PLE=0 VLLM_PLE_CPU_OFFLOAD=0 VLLM_PLE_DISK_OFFLOAD=0 VLLM_QWEN4EXP_PLE_HOST_GIB=5.6 \
    Q4S_FUSE=1 Q4S_EP4=1 Q4S_NVFP4_KV=0 Q4S_PLE_PREC=off Q4S_PROFILE=1 \
    KLD_DOCS=8 COLLECT_KLD_OUT="${RESDIR}/kld_ple_nvfp4_${prec}_8doc.json" \
    "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
      "ple_nvfp4_${prec}" "$M_NVFP4" "" "" "" "" \
      -- --compilation-config "{\"cudagraph_mode\":\"NONE\"}" --kernel-config "{\"ple_disk_cascade\":false}"
  else
    Q4S_FUSE=1 Q4S_EP4=1 Q4S_NVFP4_KV=0 Q4S_PLE_PREC="$prec" Q4S_PROFILE=1 \
    KLD_DOCS=8 COLLECT_KLD_OUT="${RESDIR}/kld_ple_nvfp4_${prec}_8doc.json" \
    "${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
      "ple_nvfp4_${prec}" "$M_NVFP4" "" "" "" "" \
      -- --compilation-config "{\"cudagraph_mode\":\"NONE\"}"
  fi
  wait_gpus_clean
done

# B3: Also check NVFP4 default FP8-g32 PLE full-CUDA-graph speed (No-Spec + s874 refine=off)
wait_gpus_clean
rm -f "${RESDIR}/q4s_nvfp4_fp8ple_nospec.json"
echo "=== [$(date -u +%H:%M:%S)] NVFP4 default FP8-g32 PLE No-Spec speed check ==="
Q4S_FUSE=1 Q4S_EP4=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
"${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
  q4s_nvfp4_fp8ple_nospec \
  "$M_NVFP4" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" ""
wait_gpus_clean

rm -f "${RESDIR}/q4s_nvfp4_fp8ple_s874_refine_off.json"
echo "=== [$(date -u +%H:%M:%S)] NVFP4 default FP8-g32 PLE s874 refine=off speed check ==="
Q4S_FUSE=1 Q4S_EP4=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_PROFILE=1 \
Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2 \
Q4S_REFINE=off Q4S_HOST_KV="" \
"${SCRIPT_DIR}/run_q4s_gguf_160.sh" \
  q4s_nvfp4_fp8ple_s874_refine_off \
  "$M_NVFP4" "prefill,decode,agentic" "1,4,8,16" "1,2,4,8,16" ""
wait_gpus_clean

echo "=== ALL UD-Q8_K_XL REVERIFY + PLE PRECISION SWEEPS COMPLETE ==="
