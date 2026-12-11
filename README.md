# Honeycomb

[![CI](https://github.com/shisuiki/honeycomb/actions/workflows/ci.yml/badge.svg)](https://github.com/shisuiki/honeycomb/actions/workflows/ci.yml)
[![Volta sm_70 CUDA Compile](https://github.com/shisuiki/honeycomb/actions/workflows/sm70-cuda-build.yml/badge.svg)](https://github.com/shisuiki/honeycomb/actions/workflows/sm70-cuda-build.yml)

![Honeycomb — Tiny local swarms on sm_70](docs/assets/honeycomb_splash.png)

A collection of zero-spill multi-kernels and model-specific serving packages for Volta (`sm_70`) — pairing trained zero-KV `DFly2-KV` V2 speculative drafters with NVFP4 & GGUF (`Q8_K_XL` / `Q8_0` / `Q6_K_XL`) EP4 MoE kernels, zero-calibration KV compression (`TurboQuant K6V4`, unified Host-Slab `TS-QJL2`, native GPU `NVFP4` QSA KV + `52 KiB` SM-split Host-UVA refinement), 3-tier hybrid VRAM → DRAM → Flash Ring KV offloading (`honeycomb-kv`), and host-level `1053 MHz` HBM2 V100 ops tooling on top of unmodified [`1Cat-vLLM v1.6.1`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.1).

- **Changelog**: [`CHANGELOG.md`](CHANGELOG.md) · **Repository**: [github.com/shisuiki/honeycomb](https://github.com/shisuiki/honeycomb)
- **Checkpoints & Drafters**: [`shisuiki/Qwen3.8-27B-DFly2`](https://huggingface.co/shisuiki/Qwen3.8-27B-DFly2) · [`shisuiki/Inkling-2-Mini-DFly2`](https://huggingface.co/shisuiki/Inkling-2-Mini-DFly2) · [`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2)
- **On-Policy Rollout Datasets**: [`shisuiki/Qwen3.8-27B-OnPolicy-Targeted-250M`](https://huggingface.co/datasets/shisuiki/Qwen3.8-27B-OnPolicy-Targeted-250M) · [`shisuiki/Inkling-2-Mini-OnPolicy-500M`](https://huggingface.co/datasets/shisuiki/Inkling-2-Mini-OnPolicy-500M)

## Recommended Hardware Profile

LLM inference workloads are well-suited for boosted V100 HBM2 memory clocks when paired with our automated health-monitoring and memory-scrubbing stack. Honeycomb recommends running 4× Tesla V100-SXM2-16GB at **`1053 MHz` HBM2 (`NDIV=78`, `+20%` → `4.08 TB/s` aggregate)** with ECC disabled, TP-matched power limits (`v100_power_balance.py`), the warm-VRAM idle SM-clock governor (`v100-idle-governor`), and two-tier idle-gated canary + periodic full-VRAM scrub (`v100_health_guard.py` / `v100_mem_scrub.py`). See [docs/v100-ops.md](docs/v100-ops.md) for turnkey setup.

## Packages

| Package | Model | Target Hardware / Runtime | Highlights (`4× V100-SXM2`, `1053 MHz` HBM2, `1Cat-vLLM v1.6.1`) | Docs |
|---|---|---|---|---|
| [`packages/q27fuse`](packages/q27fuse/) | `Qwen3.8-27B-NVFP4` (hybrid GDN + Full Attn) | 4× Tesla V100-SXM2 (`sm_70`), stock `1Cat-vLLM v1.6.1` | Zero-KV `DFly2-KV` V2 (`W4-g32` + TP4 sentinel DirectPush + rotated 1-bit `draftscreen`, `0` spills): **`258.2 tok/s`** `S=16` agentic (`47.1 t/s/u`, `2.60×` stock `1Cat v1.6.1`), **`4,809 tok/s`** `1×8K` / **`4,496 tok/s`** `1×32K` cold prefill, **`1,197.5 tok/s`** `C=16` decode (`695.6K` FP8 KV); opt-in **`TurboQuant K6V4`** (`960.1K` @ `32K` / `1.08M` @ `131K`, **`247.2 tok/s`** `S=16`, **`1,024.6 tok/s`** `C=32`, `36/36` RULER @ `80K`), unified Host-Slab **`TS-QJL2`** (`1.52M` @ `32K` / `2.28M` @ `131K` `3.41×`, **`179.2 / 154.4 / 142.2 tok/s`** `S=16` w/ 4-ch DRAM), & `K8V4` | [Qwen3.8-27B](docs/qwen3-27b.md) |
| [`packages/inkling-v100`](packages/inkling-v100/) | `thinkingmachines/Inkling-2-Mini` (looped 128-expert MoE + `DFly2-KV`) | 4× Tesla V100-SXM2 (`sm_70`), stock `1Cat-vLLM v1.6.1` | **18 zero-spill `sm_70` CUDA extensions** (`DFly2-KV` V2 `W4-g32` + TP4 DirectPush + rotated 1-bit `9×H_256` screen, online `auto` FP8 QPN8 fused `qkv3`, NaN-sentinel `all_reduce_conv_mix`, `RingAPC`): **`431.4 tok/s`** `S=16` agentic (`55.0 t/s/u`, `303 ms` `S=8` TTFT, `2.44×` stock max), **`10,054 tok/s`** `1×8K` / **`9,452 tok/s`** `1×32K` prefill, **`2,341.1 tok/s`** `C=32` mixed decode (`836.4K` FP8 KV @ `32K` / `1.32M` @ `131K`); opt-in **`TurboQuant K6V4`** (`966.7K` @ `32K` / `1.75M` @ `131K` / `2.61M` w/ ELR, **`1,956.1 tok/s`** `C=32`), unified Host-Slab **`TS-QJL2`** (`1.13M` @ `32K` / `2.59M` @ `131K` / `3.42M` w/ ELR), & `K8V4` | [Inkling-2-Mini](docs/inkling2-mini.md) |
| [`packages/q4sfuse`](packages/q4sfuse/) | `Qwen4-35B-A3B` — **NVFP4 & GGUF (`Q6_K_XL` / `Q8_0` / `Q8_K_XL`)** | 4× Tesla V100-SXM2 (`sm_70`), stock `1Cat-vLLM v1.6.1` | Full-width **EP4 NVFP4 & GGUF MoE** (`64` exp/rank, `I=512`, `Q8_0` dense/lm_head), native GPU **`NVFP4` QSA KV** (`1.11M` NVFP4 = **`2.89×`** `MTP4`; `935K` `Q6_K_XL` = **`5.3×`** stock), **`4×` masked FP8/Q8_0 PLE** + **`52 KiB` SM-split async Host-UVA**, zero-KV **`DFly2-KV`** (`7@1,5@4,4@7`, `B_pad=12`, sparse target): **`465.8 tok/s`** NVFP4 / **`443.1 tok/s`** `UD-Q6_K_XL` `S=16` (`1,025` `C=16`), **`16.73K`** NVFP4 / **`15.92K`** `UD-Q8_K_XL` `1×16K` prefill, & **Host-UVA `INT8`/`FP16` KV** retaining **`90.9%`** (`423.2`) / **`84.1%`** (`391.6 tok/s`) | [Qwen4-35B-A3B](docs/qwen4-35b-a3b.md) |
| [`packages/honeycomb-kv`](packages/honeycomb-kv/) | `HoneycombTieredOffloadingSpec` (Q4S, Q27, general hybrid models) | `1Cat-vLLM v1.6.1` `OffloadingConnector` | 3-tier hybrid KV offload (**VRAM → Pinned Host DRAM → Fixed-Size `O_DIRECT` Flash Ring**) with atomic Host-UVA refinement slab preservation (`100%` multi-needle recall, `>4×` returning-session TTFT reduction, `≥90%` external prefix hits across `S >> C` workloads) | [Tests & Traces](tests/traces/README.md) |

All four packages register via standard `vllm.general_plugins` / `OffloadingConnector` entry points on top of **unmodified `1Cat-vLLM v1.6.1`** and coexist cleanly in the same environment.

## Repository Layout

```text
honeycomb/
├── .github/workflows/     # GitHub Actions CI/CD (CPU tests, lint, wheel builds, sm_70 NVCC audit, V100 dispatch, release CD)
├── CHANGELOG.md           # Release history (Added / Removed / Fixed)
├── pyproject.toml         # Root pytest & ruff configuration
├── docs/                  # Centralized documentation & diagrams
│   ├── qwen3-27b.md
│   ├── inkling2-mini.md
│   ├── qwen4-35b-a3b.md
│   ├── v100-ops.md        # Recommended 1053 MHz HBM2 unlock, power balancing, idle governor & ECC-off health ops
│   └── assets/
├── packages/              # Self-contained installable vLLM plugin packages
│   ├── honeycomb-kv/      # 3-tier hybrid KV offload (VRAM -> Host DRAM -> O_DIRECT Flash Ring) + Host-UVA slab preservation
│   ├── q27fuse/           # Qwen3.8-27B sm_70 plugin, CUDA kernels, build.sh, serve/quant tools
│   ├── inkling-v100/      # Inkling-2-Mini sm_70 plugin, CUDA kernels, build.sh, serve/quant tools
│   └── q4sfuse/           # Qwen4-35B-A3B (Q4S) sm_70 plugin, CUDA kernels, build.sh, serve tool
├── tests/                 # Unified test suites, CUDA parity checks, microbenchmarks, sweeps, traces & CI scripts
│   ├── unit/              # Fast CPU unit tests (packages, flash ring, DP2 router, AOT warmup, KV methods)
│   ├── kv_methods/        # Reference KV quantization algorithms & offline evaluators
│   ├── cuda/              # Volta sm_70 CUDA kernel parity & CUDA-graph unit suites (honeycomb_kv, q4sfuse, q27fuse, inkling_v100)
│   ├── benchmarks/        # Microbenchmarks (v100_sm_split, UVA/HBM2, Host-Slab Pareto), live suites & sweep scripts
│   ├── traces/            # Sanitized live swarm traces & golden benchmark baselines + pytest regression checks
│   └── ci/                # Headless sm_70 NVCC compile/spill checker & V100 hardware test runner
├── tools/                 # Operational & serving utilities
│   ├── dp2_prefix_router.py   # Prefix-cache-aware DP=2 OpenAI router for 2x TP4 V100 replicas
│   ├── vllm_aot_warmup.py     # Startup health-check + AOT Triton warmup probe
│   └── v100-ops/              # Card-to-card power sweep/balancer, idle SM governor, canary & VRAM scrub
└── weights/               # Quantized auxiliary safetensors (Git LFS)
    ├── qwen3-27b/         # H_32 1-bit selection planes
    └── inkling2-mini/     # Offline absmax FP8 dense weights (optional; `auto` mode quantizes online at load)
```

## Quick Start (Volta `sm_70` + `1Cat-vLLM v1.6.1`)

1. *(Recommended)* Configure `1053 MHz` HBM2 clocks, TP-matched power limits, idle governor, and ECC-off health canary/scrub per [docs/v100-ops.md](docs/v100-ops.md).

2. Install stock [`1Cat-vLLM v1.6.1`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.6.1) (CUDA 12.8/12.9, Python 3.12):

   ```bash
   pip install https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.6.1/1cat_vllm-1.6.1%2Bcu128-cp312-cp312-linux_x86_64.whl
   ```

3. Clone Honeycomb and install any or all packages (editable, no build isolation):

   ```bash
   git clone https://github.com/shisuiki/honeycomb.git && cd honeycomb
   pip install --no-build-isolation --no-deps -e packages/honeycomb-kv
   pip install --no-build-isolation --no-deps -e packages/q27fuse
   pip install --no-build-isolation --no-deps -e packages/inkling-v100
   pip install --no-build-isolation --no-deps -e packages/q4sfuse
   ```

4. *(Optional)* Pre-compile the CUDA extensions ahead of first launch:

   ```bash
   packages/q27fuse/build.sh
   packages/inkling-v100/build.sh
   packages/q4sfuse/build.sh
   ```

5. Serve:

   - **Qwen3.8-27B** *(trained zero-KV `DFly2-KV` drafter — root BF16 & `nvfp4_fp8/` — on [`shisuiki/Qwen3.8-27B-DFly2`](https://huggingface.co/shisuiki/Qwen3.8-27B-DFly2))*:
     ```bash
     hf download shisuiki/Qwen3.8-27B-DFly2 --local-dir ./Qwen3.8-27B-DFly2

     # Zero-KV DFly2-KV V2 drafter (FP8 KV default):
     MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 \
       Q27_DFLY2_CKPT=./Qwen3.8-27B-DFly2/nvfp4_fp8 \
       packages/q27fuse/tools/serve_q27.sh

     # Opt-in TurboQuant K6V4 (965K–1.08M GPU KV) or Tiered TS-QJL2 (Q27_TS_QJL2=1; optional Q27_TS_REFINE=kv Q27_TS_HOST_KV=int8):
     MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 \
       Q27_DFLY2_CKPT=./Qwen3.8-27B-DFly2/nvfp4_fp8 \
       Q27_K6V4=1 \
       packages/q27fuse/tools/serve_q27.sh
     ```
   - **Inkling-2-Mini** *(trained zero-KV `DFly2-KV` drafter at repo root on [`shisuiki/Inkling-2-Mini-DFly2`](https://huggingface.co/shisuiki/Inkling-2-Mini-DFly2))*:
     ```bash
     hf download shisuiki/Inkling-2-Mini-DFly2 --local-dir ./Inkling-2-Mini-DFly2

     # Zero-KV DFly2-KV V2 drafter + RingAPC + online auto FP8 QPN8 attention (FP8 KV default):
     MODEL_DIR=/path/to/Inkling-2-Mini DFLY2_DIR=./Inkling-2-Mini-DFly2 \
       packages/inkling-v100/tools/serve_inkling.sh

     # Opt-in TurboQuant K6V4 (952K @ 32K / 1.75M @ 131K) or Tiered TS-QJL2 (1.12M / 2.59M / 3.42M w/ ELR):
     MODEL_DIR=/path/to/Inkling-2-Mini DFLY2_DIR=./Inkling-2-Mini-DFly2 \
       INKLING_K6V4=1 \
       packages/inkling-v100/tools/serve_inkling.sh
     ```
   - **Qwen4-35B-A3B (Q4S)** *(trained zero-KV `DFly2-KV` drafter on [`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2))*:
     ```bash
     hf download shisuiki/Qwen4-35B-A3B-DFly2 --local-dir ./Qwen4-35B-A3B-DFly2

     # EP4 NVFP4 MoE + native GPU NVFP4 QSA KV + 4x masked FP8 PLE + Zero-KV DFly2-KV (adaptive 7@1,5@4,4@7):
     MODEL=/path/to/Qwen4-35B-A3B-NVFP4 \
       Q4S_DFLY2_CKPT=./Qwen4-35B-A3B-DFly2 \
       Q4S_SPEC_K="7@1,5@4,4@7" \
       packages/q4sfuse/tools/serve_q4s.sh

     # Or GGUF UD-Q6_K_XL / UD-Q8_K_XL + selective Host-UVA precision recovery (0 B extra GPU VRAM):
     MODEL=/path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
       Q4S_DFLY2_CKPT=./Qwen4-35B-A3B-DFly2 \
       Q4S_SPEC_K="7@1,5@4,4@7" Q4S_REFINE=kv Q4S_HOST_KV=int8 \
       packages/q4sfuse/tools/serve_q4s.sh
     ```

See [docs/qwen3-27b.md](docs/qwen3-27b.md), [docs/inkling2-mini.md](docs/inkling2-mini.md), [docs/qwen4-35b-a3b.md](docs/qwen4-35b-a3b.md), and [docs/v100-ops.md](docs/v100-ops.md) for architecture notes, `1053 MHz` `v1.6.1` benchmark tables, and optional flags.

## Testing, Benchmarks & CI/CD

All unit tests, Volta `sm_70` CUDA parity suites, microbenchmarks, multi-config sweep scripts, and sanitized reference traces live under [`tests/`](tests/README.md):

```bash
# Fast CPU unit & trace regression suite (runs in CI on every push & PR)
pytest

# Headless Volta sm_70 NVCC compilation + ptxas zero-spill check (no GPU needed)
python3 tests/ci/check_sm70_compile.py --scope all --strict-zero-spills

# On a Tesla V100 host: run quick parity or full CUDA suites
CUDA_VISIBLE_DEVICES=0 bash tests/ci/run_v100_suite.sh quick-parity
```

See [`tests/README.md`](tests/README.md) for the full suite layout, benchmark sweeps, trace archive guide, and GitHub Actions workflow overview.

## License

[GNU General Public License v3.0](LICENSE)
