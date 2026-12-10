# Honeycomb Test, Benchmark, Trace & CI Suite

All unit tests, Volta (`sm_70`) CUDA kernel parity checks, microbenchmarks, end-to-end serving sweeps, and sanitized reference testbench traces are centralized under `tests/`.

## Directory Structure

```text
tests/
├── conftest.py                 # Shared pytest markers (cpu, gpu, sm70, vllm, slow) & auto-skip logic
├── unit/                       # Fast CPU unit tests (run on GitHub-hosted ubuntu-latest on every PR)
│   ├── test_packages_cpu.py        # Package manifests, entry points, Q4S config detection, adaptive spec_k math
│   ├── test_flash_ring_cpu.py      # Bounded O_DIRECT flash-ring store/load/dedup/eviction/restart/reap tests
│   ├── test_dp2_router_cpu.py      # Multi-turn prefix affinity, load-spill scaling & image base64 stripping
│   ├── test_vllm_aot_warmup_cpu.py # Mock OpenAI server tests for Stage 1-4 AOT warmup & PNG synthesis
│   └── test_kv_methods_cpu.py      # Pure-PyTorch FWHT, Lloyd-Max, TurboQuant, QJL2 & needle recall checks
├── kv_methods/                 # Reference KV quantization implementations & offline accuracy evaluators
├── cuda/                       # Volta sm_70 GPU kernel parity, ExactVPool & CUDA-graph unit tests
│   ├── honeycomb_kv/               # Full vLLM + cross-DP + Host-UVA slab preservation tests
│   ├── q4sfuse/                    # Q4S plugin registration, EP4 MoE & NVFP4 QSA Host-UVA refine parity
│   ├── q27fuse/                    # Q27 GDN, FP8, NVFP4 MLP, K6V4/K8V4/TS-QJL2, DraftScreen & DFly2 parity
│   └── inkling_v100/               # Inkling-2-Mini 18-kernel parity, RingConv/RingAPC, K6V4/TS-QJL2 & FP32 oracle
├── benchmarks/
│   ├── micro/                      # Standalone GPU/host kernel microbenchmarks
│   │   ├── v100_sm_split/              # Volta 52 KiB SM-splitting & q4sfuse Host-UVA overlap benchmarks
│   │   ├── bench_kernels_v161.py       # Cross-package Volta kernel parity & latency benchmark
│   │   ├── bench_unified_host_pareto.py
│   │   ├── bench_inkling_unified_host_pareto.py
│   │   ├── bench_ts_fp16v.py
│   │   ├── bench_dual_host.py          # Host DDR4 + per-GPU HBM2 bandwidth sweep
│   │   └── bench_uva.py                # Mapped pinned-host UVA gather latency/bandwidth probe
│   ├── suites/                     # Live OpenAI-compatible serving & quality benchmark harnesses
│   │   ├── bench_cards.py              # 4-panel (agentic / prefill / decode / kv) performance card harness
│   │   ├── bench_swarm.py              # Near-saturated long-ctx B=1..12 swarm + mixed prefill/decode harness
│   │   ├── bench_s_gg_c.py             # S >> C multi-session tiered KV offload + multi-needle recall harness
│   │   ├── bench_inkling.py
│   │   ├── bench_live_k8v4_gla.py
│   │   ├── eval_kld.py                 # Neutral-text NLL / Top-1 / top-20 KL divergence evaluator
│   │   ├── eval_fp8_oracle.py
│   │   └── eval_lossy_oracle.py
│   └── sweeps/                     # Reproducible multi-config sweep & convex-hull runner scripts
├── traces/                     # Sanitized live traces & golden benchmark baselines + regression tests
└── ci/                         # Headless sm_70 NVCC compiler/spill checker & V100 hardware suite runner
```

## Quick Commands

### 1. Fast CPU Unit & Trace Regression Tests (Runs Anywhere)

```bash
pytest
# or explicitly:
pytest -v tests/unit tests/traces
```

### 2. Headless Volta `sm_70` NVCC Compilation & Zero-Spill Audit (No GPU Required)

Compiles `sm_70` `.cu` kernels with `nvcc -gencode=arch=compute_70,code=sm_70 -Xptxas=-v` and enforces zero register spills across strict zero-spill kernels, plus verifies `tools/v100-ops/v100-idle-governor.c` under `gcc -Wall -Wextra`:

```bash
python3 tests/ci/check_sm70_compile.py --scope standalone --strict-zero-spills
python3 tests/ci/check_sm70_compile.py --scope all --jobs 8 --strict-zero-spills
```

### 3. Volta V100 Hardware Verification (`sm_70`)

```bash
# Quick parity check (CPU + q4sfuse UVA/QSA + EP4 MoE + honeycomb-kv)
CUDA_VISIBLE_DEVICES=2 bash tests/ci/run_v100_suite.sh quick-parity

# Full CUDA parity suite across all packages
CUDA_VISIBLE_DEVICES=2 bash tests/ci/run_v100_suite.sh full-cuda-tests

# Power-capped SM-splitting & q4sfuse Host-UVA overlap microbenchmarks
CUDA_VISIBLE_DEVICES=2 bash tests/ci/run_v100_suite.sh sm-split-microbench
```

### 4. End-to-End Serving Sweeps

All sweep scripts under `tests/benchmarks/sweeps/` resolve their sibling harnesses automatically and accept overrides via `WORK_DIR`, `RESDIR`, `VENV`, `PORT`, and `CUDA_VISIBLE_DEVICES`:

```bash
WORK_DIR=/tmp/honeycomb_bench \
  tests/benchmarks/sweeps/run_convex_hull.sh q4s_q6kxl v161_test /data/venvs/1cat_161

WORK_DIR=/tmp/honeycomb_bench \
  tests/benchmarks/sweeps/run_kv_offload_bench.sh q4s_tier1
```

## GitHub Actions CI/CD Workflows

| Workflow | Trigger | Runner | What It Verifies |
|---|---|---|---|
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | Every `push` (`main`), `pull_request`, `workflow_dispatch` | `ubuntu-latest` | `ruff` lint, `compileall`, `bash -n` + `shellcheck`, `gcc` C governor check, wheel/sdist builds & `vllm.general_plugins` entry points for all 4 packages, and CPU `pytest` (`py3.10` + `py3.12`) |
| [`.github/workflows/sm70-cuda-build.yml`](../.github/workflows/sm70-cuda-build.yml) | CUDA/C edits on `push`/`pull_request`, `workflow_dispatch` | `nvidia/cuda:12.8.0-devel-ubuntu24.04` | Parallel 4-scope `nvcc -arch=sm_70` compilation + `ptxas -v` zero-spill audit across all 55 `.cu` kernels |
| [`.github/workflows/v100-gpu.yml`](../.github/workflows/v100-gpu.yml) | Manual `workflow_dispatch` only *(fork-safe)* | `[self-hosted, linux, x64, v100]` | Runs `tests/ci/run_v100_suite.sh` on an isolated Tesla V100 GPU and archives benchmark JSON artifacts |
| [`.github/workflows/release.yml`](../.github/workflows/release.yml) | Tags `v*.*.*`, `workflow_dispatch` | `ubuntu-latest` | Builds & smoke-tests wheels/sdists for all 4 packages, generates `SHA256SUMS.txt`, and publishes a GitHub Release |
