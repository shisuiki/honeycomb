# Honeycomb

![Honeycomb — Tiny local swarms on sm_70](docs/assets/honeycomb_splash.png)

A collection of optimized multi-kernels and model-specific serving packages for Volta (`sm_70`) — pairing trained zero-KV `DFly2-KV` speculative drafters with zero-calibration `TurboQuant K6V4` / tiered `TS-QJL2(K6V4)` KV compression and host-level V100 ops tooling on top of unmodified `1Cat-vLLM v1.5.4`.

- **Release**: [`v0.2.1`](https://github.com/shisuiki/honeycomb/releases/tag/v0.2.1) · [github.com/shisuiki/honeycomb](https://github.com/shisuiki/honeycomb)
- **Checkpoints & Drafters**: [`shisuiki/Qwen3.8-27B-GLA-g4-DFly2`](https://huggingface.co/shisuiki/Qwen3.8-27B-GLA-g4-DFly2) · [`shisuiki/Inkling-2-Mini-GLA-g4-DFly2`](https://huggingface.co/shisuiki/Inkling-2-Mini-GLA-g4-DFly2)
- **On-Policy Rollout Datasets**: [`hedgedhog/Qwen3.8-27B-OnPolicy-Targeted-250M`](https://huggingface.co/datasets/hedgedhog/Qwen3.8-27B-OnPolicy-Targeted-250M) · [`hedgedhog/Inkling-2-Mini-OnPolicy-500M`](https://huggingface.co/datasets/hedgedhog/Inkling-2-Mini-OnPolicy-500M)

## Packages

| Package | Model | Target Hardware / Runtime | Highlights | Docs |
|---|---|---|---|---|
| [`packages/q27fuse`](packages/q27fuse/) | `Qwen3.8-27B-NVFP4` (hybrid GDN + Full Attn) | 4× Tesla V100-SXM2 (`sm_70`), stock [`1Cat-vLLM v1.5.4`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4) | Zero-KV `DFly2-KV` preferred default (`256 tok/s` `S=16` agentic, `66.0%` APC hit, `4,913 tok/s` exact cold prefill), opt-in **`TurboQuant K6V4`** (`1.08M` GPU KV `+62.5%`, `1,876 tok/s` `C=16`, `ΔNLL=+0.00174`, `36/36` RULER @ `80K`), tiered **`TS-QJL2(K6V4)`** (`2.28M` GPU KV `3.41×` + mapped host-RAM `K6V4` mirror, `1,597 tok/s` `C=16`, `36/36` RULER @ `80K`), conservative `K8V4`, & packed `H_32` prefill | [Qwen3.8-27B](docs/qwen3-27b.md) |
| [`packages/inkling-v100`](packages/inkling-v100/) | `thinkingmachines/Inkling-2-Mini` (looped 128-expert MoE + DFly2-KV / DSpark7) | 4× Tesla V100-SXM2 (`sm_70`), stock [`1Cat-vLLM v1.5.4`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.4) | 15 zero-spill `sm_70` CUDA extensions, **`383–392 tok/s`** `S=16` `8K–32K` agentic (`2.46×` upstream, lossless `RingAPC` + native CPU KV offload), **`10.0K tok/s`** `1×8K` prefill, **`1,943 tok/s`** `C=32` FP8 KV + zero-KV `DFly2-KV`, opt-in **`TurboQuant K6V4`** (`1.75M` / `2.61M` w/ ELR, `36/36` RULER @ `80K`), tiered **`TS-QJL2(K6V4)`** (`2.59M` / `3.42M` w/ ELR, `36/36` RULER @ `80K`), & `K8V4` | [Inkling-2-Mini](docs/inkling2-mini.md) |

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
└── weights/               # Quantized auxiliary safetensors (Git LFS)
    ├── qwen3-27b/         # H_32 1-bit selection planes
    └── inkling2-mini/     # Offline absmax FP8 dense weights + DSpark config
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

   - **Qwen3.8-27B** *(trained zero-KV `DFly2-KV` drafter — root BF16 & `nvfp4_fp8/` — on [`shisuiki/Qwen3.8-27B-GLA-g4-DFly2`](https://huggingface.co/shisuiki/Qwen3.8-27B-GLA-g4-DFly2))*:
     ```bash
     hf download shisuiki/Qwen3.8-27B-GLA-g4-DFly2 --local-dir ./Qwen3.8-27B-DFly2

     # Preferred zero-KV DFly2-KV drafter (FP8 KV default):
     MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 \
       Q27_DFLY2_CKPT=./Qwen3.8-27B-DFly2/nvfp4_fp8 \
       packages/q27fuse/tools/serve_q27.sh

     # Opt-in TurboQuant K6V4 (1.08M GPU KV, +62.5%) or Tiered TS-QJL2(K6V4) (2.28M GPU KV, 3.41x):
     MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 \
       Q27_DFLY2_CKPT=./Qwen3.8-27B-DFly2/nvfp4_fp8 \
       Q27_K6V4=1 \
       packages/q27fuse/tools/serve_q27.sh
     ```
   - **Inkling-2-Mini** *(trained zero-KV `DFly2-KV` drafter at repo root + `fp8_dense/` on [`shisuiki/Inkling-2-Mini-GLA-g4-DFly2`](https://huggingface.co/shisuiki/Inkling-2-Mini-GLA-g4-DFly2))*:
     ```bash
     hf download shisuiki/Inkling-2-Mini-GLA-g4-DFly2 --local-dir ./Inkling-2-Mini-DFly2

     # Preferred zero-KV DFly2-KV drafter + RingAPC (FP8 KV default):
     MODEL_DIR=/path/to/Inkling-2-Mini DFLY2_DIR=./Inkling-2-Mini-DFly2 \
       INKLING_FP8_DENSE_PATH=./Inkling-2-Mini-DFly2/fp8_dense/inkling2_fp8_dense_absmax.safetensors \
       packages/inkling-v100/tools/serve_inkling.sh

     # Opt-in TurboQuant K6V4 (1.75M GPU KV) or Tiered TS-QJL2(K6V4) (2.59M GPU KV; 3.42M w/ ELR):
     MODEL_DIR=/path/to/Inkling-2-Mini DFLY2_DIR=./Inkling-2-Mini-DFly2 \
       INKLING_FP8_DENSE_PATH=./Inkling-2-Mini-DFly2/fp8_dense/inkling2_fp8_dense_absmax.safetensors \
       INKLING_K6V4=1 \
       packages/inkling-v100/tools/serve_inkling.sh
     ```

See [docs/qwen3-27b.md](docs/qwen3-27b.md), [docs/inkling2-mini.md](docs/inkling2-mini.md), and [docs/v100-ops.md](docs/v100-ops.md) (V100 HBM2 unlock, card-to-card power-knee balancing, warm-VRAM idle governor, and ECC-off canary/scrub ops) for architecture notes, benchmark tables, and optional flags.

## License

[GNU General Public License v3.0](LICENSE)
