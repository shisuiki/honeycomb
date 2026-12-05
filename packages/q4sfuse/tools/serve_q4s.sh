#!/usr/bin/env bash
# Serve Qwen4-35B-A3B-NVFP4 (Q4S) on 4x Tesla V100-SXM2-16GB (NVLink, 256 GB host RAM)
# using 1Cat-vLLM v1.6.0 + Honeycomb q4sfuse (EP4 NVFP4 MoE + GPU NVFP4 QSA KV + Zero-KV DFly2-KV).
#
# Usage:
#   # No-Spec (EP4 + v1.6.0 HCX + QPN8 + native GPU NVFP4 QSA KV; set Q4S_NVFP4_KV=0 for FP16 KV):
#   MODEL=/data/models/Qwen4-35B-A3B-NVFP4 ./serve_q4s.sh
#
#   # Zero-KV DFly2-KV speculative decoding (gamma=7, 0 B draft KV):
#   MODEL=/data/models/Qwen4-35B-A3B-NVFP4 Q4S_DFLY2_CKPT=/data/models/Qwen4-35B-A3B-DFly2-Epoch1 ./serve_q4s.sh
set -euo pipefail

VENV="${VENV:-/data/venvs/1cat_160}"
MODEL="${MODEL:-/data/models/Qwen4-35B-A3B-NVFP4}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
MAX_LEN="${MAX_LEN:-32768}"
MAX_SEQS="${MAX_SEQS:-8}"
MAX_BATCHED="${MAX_BATCHED:-8192}"
GPU_UTIL="${GPU_UTIL:-0.88}"

export PATH="/usr/local/cuda-12.9/bin:${VENV}/bin:${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_DISABLE_PERF_BOOST=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_SPINLOOP_EXT="${VLLM_USE_SPINLOOP_EXT:-1}"
export VLLM_V41_PIN_CORES="${VLLM_V41_PIN_CORES:-0,1,2,3}"
export VLLM_V41_PIN_ENGINE="${VLLM_V41_PIN_ENGINE:-4}"
export Q27_FUSE=0
export INKLING_V100=0
export Q4S_FUSE="${Q4S_FUSE:-1}"
export Q4S_EP4="${Q4S_EP4:-1}"
export Q4S_NVFP4_KV="${Q4S_NVFP4_KV:-1}"
export Q4S_DFLY2_CKPT="${Q4S_DFLY2_CKPT:-}"

TOKENIZER_ARGS=()
if [ -n "${TOKENIZER:-}" ]; then
  TOKENIZER_ARGS+=(--tokenizer "$TOKENIZER")
elif [ -f "${MODEL}/tokenizer-compat/tokenizer.json" ]; then
  # Fast Rust tokenizer (exact token-ID parity with slow CachedQwen4Tokenizer + official chat_template).
  TOKENIZER_ARGS+=(--tokenizer "${MODEL}/tokenizer-compat")
fi

SPEC_ARGS=()
if [ -n "$Q4S_DFLY2_CKPT" ]; then
  SPEC_ARGS+=(--speculative-config '{"method":"mtp","num_speculative_tokens":7}')
fi

exec "${VENV}/bin/vllm" serve "$MODEL" \
  "${TOKENIZER_ARGS[@]}" \
  --served-model-name qwen4-35b-a3b \
  -tp 4 \
  --dtype half \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_SEQS" \
  --max-num-batched-tokens "$MAX_BATCHED" \
  --attention-backend FLASH_ATTN_V100 \
  --enable-prefix-caching \
  --partial-prefix-cache \
  --trust-remote-code \
  --language-model-only \
  "${SPEC_ARGS[@]}" \
  --host "$HOST" --port "$PORT" \
  "$@"
