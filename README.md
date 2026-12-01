# Honeycomb

![Honeycomb v0.1.0 — Tiny local swarms on sm_70](docs/assets/honeycomb_splash.png)

A collection of optimized multi-kernels and model-specific serving packages for Volta (`sm_70`) — pairing trained zero-KV `DFly2-KV` speculative drafters with training-free `GLA-g4` KV compression on top of unmodified `1Cat-vLLM v1.5.4`.

- **Release**: [`v0.1.0`](https://github.com/shisuiki/honeycomb/releases/tag/v0.1.0) · [github.com/shisuiki/honeycomb](https://github.com/shisuiki/honeycomb)
- **Checkpoints & Drafters**: [`hedgedhog/Qwen3.8-27B-GLA-g4-DFly2`](https://huggingface.co/hedgedhog/Qwen3.8-27B-GLA-g4-DFly2) · [`hedgedhog/Inkling-2-Mini-GLA-g4-DFly2`](https://huggingface.co/hedgedhog/Inkling-2-Mini-GLA-g4-DFly2)
- **On-Policy Rollout Datasets**: [`hedgedhog/Qwen3.8-27B-OnPolicy-Targeted-250M`](https://huggingface.co/datasets/hedgedhog/Qwen3.8-27B-OnPolicy-Targeted-250M) · [`hedgedhog/Inkling-2-Mini-OnPolicy-500M`](https://huggingface.co/datasets/hedgedhog/Inkling-2-Mini-OnPolicy-500M)

## Packages

| Package | Model | Target Hardware / Runtime | Highlights | Docs |
|---|---|---|---|---|
| [`packages/q27fuse`](packages/q27fuse/) | `Qwen3.8-27B-NVFP4` (hybrid GDN + Full Attn) | 4× Tesla V100-SXM2 (`sm_70`), stock [`1Cat-vLLM v1.5.4`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4) | `1,742 tok/s` `8K–32K` `C=16`, **`265 tok/s` (`MTP4`) / `256 tok/s` (`DFly2-KV`)** `S=16` agentic (`66.0%` APC hit, 0 eviction knee), `1.11–1.96×` prefill, opt-in zero-calibration **`K8V4` + Exact-FP8 Sinks/Recent** (`+36%` KV, `2,367 tok/s` `C=32`, `ΔNLL=+0.00025`, `36/36` RULER @ `80K`), zero-KV `DFly2-KV`, `H_32`, & `GLA-g4` (`r=192/256/320`) | [Qwen3.8-27B](docs/qwen3-27b.md) |
| [`packages/inkling-v100`](packages/inkling-v100/) | `thinkingmachines/Inkling-2-Mini` (looped 128-expert MoE + DSpark / DFly2-KV) | 4× Tesla V100-SXM2 (`sm_70`), stock [`1Cat-vLLM v1.5.4`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4) | 14 zero-spill `sm_70` CUDA extensions, **`392 tok/s`** `S=16` `8K–32K` agentic (`2.46×` upstream, `RingAPC`), **`10.0K tok/s`** `1×8K` prefill, **`1,943 tok/s`** `C=32` near-lossless FP8 KV + zero-KV `DFly2-KV`, opt-in zero-calibration **`K8V4 + H_32` (+ Exact-FP8 Sinks/Recent + ELR → `2.37M` KV, `36/36` RULER @ `80K`)**, & `GLA-g4` (`r=256/320/352/384`) | [Inkling-2-Mini](docs/inkling2-mini.md) |

Both Volta packages register via standard `vllm.general_plugins` entry points on top of **unmodified `1Cat-vLLM v1.5.4`** (no source patches required; the two plugins coexist cleanly in the same environment).

## Repository Layout

```text
honeycomb/
├── docs/                  # Centralized documentation & diagrams
│   ├── qwen3-27b.md
│   ├── inkling2-mini.md
│   ├── v100-ops.md        # V100 HBM2 unlock, power balancing, idle governor & ECC-off health ops
│   └── assets/
├── packages/              # Self-contained, model/runtime-independent packages
│   ├── q27fuse/           # Qwen3.8-27B sm_70 plugin, CUDA kernels, tools, tests
│   └── inkling-v100/      # Inkling-2-Mini sm_70 plugin, CUDA kernels, tools, tests
├── tools/
│   └── v100-ops/          # Card-to-card power sweep/balancer, idle SM governor, canary & VRAM scrub
└── weights/               # Calibrated / quantized auxiliary safetensors (Git LFS)
    ├── qwen3-27b/         # GLA-g4 r=192/256 projectors + H_32 1-bit selection planes
    └── inkling2-mini/     # Offline absmax FP8 dense weights + GLA-g4 r=256 projectors + DSpark config
```

## Quick Start (Volta `sm_70` + `1Cat-vLLM v1.5.4`)

1. Install stock [`1Cat-vLLM v1.5.4`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4) (CUDA 12.8/12.9, Python 3.12):

   ```bash
   pip install https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.5.4/1cat_vllm-1.5.4%2Bcu128-cp312-cp312-linux_x86_64.whl
   ```

2. Clone Honeycomb and install either or both packages (editable, no build isolation):

   ```bash
   git clone https://github.com/shisuiki/honeycomb.git && cd honeycomb
   pip install --no-build-isolation --no-deps -e packages/q27fuse
   pip install --no-build-isolation --no-deps -e packages/inkling-v100
   ```

3. *(Optional)* Pre-compile the CUDA extensions ahead of first launch:

   ```bash
   packages/q27fuse/build.sh
   packages/inkling-v100/build.sh
   ```

4. Serve:

   - **Qwen3.8-27B** *(prebuilt `GLA-g4` / `H_32` weights under `weights/qwen3-27b/`; trained `DFly2-KV` drafter — root BF16 & `nvfp4_fp8/` — plus `gla_g4/` projectors on [`hedgedhog/Qwen3.8-27B-GLA-g4-DFly2`](https://huggingface.co/hedgedhog/Qwen3.8-27B-GLA-g4-DFly2))*:
     ```bash
     MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 packages/q27fuse/tools/serve_q27.sh
     # Optional trained zero-KV DFly2-KV drafter (NVFP4-FP8 quantized, from hedgedhog/Qwen3.8-27B-GLA-g4-DFly2):
     hf download hedgedhog/Qwen3.8-27B-GLA-g4-DFly2 --local-dir ./Qwen3.8-27B-GLA-g4-DFly2
     MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 SPEC=dfly2 \
       Q27_DFLY2_CKPT=./Qwen3.8-27B-GLA-g4-DFly2/nvfp4_fp8 \
       packages/q27fuse/tools/serve_q27.sh
     ```
   - **Inkling-2-Mini** *(prebuilt FP8 dense / `GLA-g4` weights under `weights/inkling2-mini/`; trained `DFly2-KV` drafter at repo root plus `fp8_dense/` & `gla_g4/` on [`hedgedhog/Inkling-2-Mini-GLA-g4-DFly2`](https://huggingface.co/hedgedhog/Inkling-2-Mini-GLA-g4-DFly2))*:
     ```bash
     # Native DSpark7 drafter:
     python3 packages/inkling-v100/tools/prepare_dspark.py --model-dir /path/to/Inkling-2-Mini --out-dir ./dspark_draft
     MODEL_DIR=/path/to/Inkling-2-Mini DSPARK_DIR=./dspark_draft \
       INKLING_FP8_DENSE_PATH=weights/inkling2-mini/inkling2_fp8_dense_absmax.safetensors \
       packages/inkling-v100/tools/serve_inkling.sh

     # Or trained zero-KV DFly2-KV drafter (from hedgedhog/Inkling-2-Mini-GLA-g4-DFly2):
     hf download hedgedhog/Inkling-2-Mini-GLA-g4-DFly2 --local-dir ./Inkling-2-Mini-GLA-g4-DFly2
     MODEL_DIR=/path/to/Inkling-2-Mini DFLY2_DIR=./Inkling-2-Mini-GLA-g4-DFly2 \
       INKLING_FP8_DENSE_PATH=./Inkling-2-Mini-GLA-g4-DFly2/fp8_dense/inkling2_fp8_dense_absmax.safetensors \
       packages/inkling-v100/tools/serve_inkling.sh
     ```

See [docs/qwen3-27b.md](docs/qwen3-27b.md), [docs/inkling2-mini.md](docs/inkling2-mini.md), and [docs/v100-ops.md](docs/v100-ops.md) (V100 HBM2 unlock, card-to-card power-knee balancing, warm-VRAM idle governor, and ECC-off canary/scrub ops) for architecture notes, benchmark tables, and optional flags.

## License

[GNU General Public License v3.0](LICENSE)
