#!/usr/bin/env bash
# AOT-build all 13 q4sfuse Volta (sm_70) CUDA extensions without requiring a GPU.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
EXT_DIR="${1:-${Q4S_FUSE_EXT_DIR:-$SCRIPT_DIR/q4sfuse/_ext}}"

if [ -z "${CUDA_HOME:-}" ]; then
  for cand in /usr/local/cuda /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12; do
    if [ -x "$cand/bin/nvcc" ]; then
      export CUDA_HOME="$cand"
      export PATH="$cand/bin:$PATH"
      break
    fi
  done
fi

export Q4S_FUSE_EXT_DIR="$EXT_DIR" CUDA_VISIBLE_DEVICES="" PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
t0=$(date +%s)
python3 - <<'PY'
import time
import q4sfuse
from q4sfuse import dfly2, ep4_moe, ep4_moe_gguf, fp8_dense, gguf_dense, ple_bf16, qsa_nvfp4

t = time.time()
print("package:", q4sfuse.__file__, flush=True)
exts = [
    ("q4s_tp4_dp", dfly2.tp4_dp_ext),
    ("q4s_dfly2_w4", dfly2.dfly2_w4_ext),
    ("q4s_dfly2_ops", dfly2.dfly2_ops_ext),
    ("q4s_draft_screen", dfly2.draft_screen_ext),
    ("q4s_qsa_nvfp4", qsa_nvfp4.nvfp4_ext),
    ("q4s_ep4_moe_fused", ep4_moe.load_ep4_moe_fused_ext),
    ("q4s_ep4_route", ep4_moe.load_ep4_route_ext),
    ("q4s_ep4_prefill", ep4_moe.load_ep4_prefill_ext),
    ("q4s_ep4_gguf_fused", ep4_moe_gguf.load_ep4_gguf_fused_ext),
    ("q4s_ep4_gguf_prefill", ep4_moe_gguf.load_ep4_gguf_prefill_ext),
    ("q4s_fp8_dense", fp8_dense.load_q4s_fp8_ext),
    ("q4s_q8_0_dense", gguf_dense.load_q4s_q8_0_ext),
    ("q4s_ple_uva", ple_bf16.load_ple_uva_ext),
]
for name, fn in exts:
    t1 = time.time()
    fn()
    print(f"built {name:22s} ({time.time() - t1:.1f}s)", flush=True)
print(f"ALL BUILT ({len(exts)} extensions in {time.time() - t:.1f}s)", flush=True)
PY
echo "BUILD_DONE rc=$? ($(( $(date +%s) - t0 ))s)"
