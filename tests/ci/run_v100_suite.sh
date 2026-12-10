#!/usr/bin/env bash
# Unified V100 (sm_70) GPU test & benchmark runner for local execution and self-hosted CI.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SUITE="${1:-quick-parity}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="${REPO_ROOT}/packages/honeycomb-kv:${REPO_ROOT}/packages/inkling-v100:${REPO_ROOT}/packages/q27fuse:${REPO_ROOT}/packages/q4sfuse:${REPO_ROOT}/tools:${REPO_ROOT}/tests/kv_methods${PYTHONPATH:+:${PYTHONPATH}}"

echo "=== Honeycomb V100 Suite: ${SUITE} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}) ==="
nvidia-smi --query-gpu=index,name,power.limit,clocks.mem,memory.free --format=csv

case "${SUITE}" in
  cpu)
    "${PYTHON_BIN}" -m pytest -v tests/unit tests/traces
    ;;
  quick-parity)
    "${PYTHON_BIN}" -m pytest -v tests/unit tests/traces
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/benchmarks/micro/v100_sm_split/bench_q4sfuse_uva_overlap.py" --verify-only
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/cuda/q4sfuse/test_q4sfuse.py"
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/cuda/honeycomb_kv/test_honeycomb_kv.py"
    ;;
  sm70-compile)
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/ci/check_sm70_compile.py" --scope all --strict-zero-spills
    ;;
  sm-split-microbench)
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/benchmarks/micro/v100_sm_split/run_v100_sm_split.py" --tag ci_run
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/benchmarks/micro/v100_sm_split/bench_q4sfuse_uva_overlap.py" --tag ci_run
    ;;
  full-cuda-tests)
    "${PYTHON_BIN}" -m pytest -v tests/unit tests/traces
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/ci/check_sm70_compile.py" --scope all --strict-zero-spills
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/cuda/honeycomb_kv/test_honeycomb_kv.py"
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/cuda/q4sfuse/test_q4sfuse.py"
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/benchmarks/micro/v100_sm_split/bench_q4sfuse_uva_overlap.py" --verify-only
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/benchmarks/micro/bench_kernels_v161.py"
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/cuda/q27fuse/test_k6v4.py"
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/cuda/q27fuse/test_ts_qjl2.py"
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/cuda/inkling_v100/test_k6v4.py"
    "${PYTHON_BIN}" "${REPO_ROOT}/tests/cuda/inkling_v100/test_ts_qjl2.py"
    ;;
  *)
    echo "Unknown suite: ${SUITE}" >&2
    echo "Usage: $0 [cpu|quick-parity|sm70-compile|sm-split-microbench|full-cuda-tests]" >&2
    exit 2
    ;;
esac
