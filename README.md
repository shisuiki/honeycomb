# Honeycomb

![Honeycomb — Tiny local swarms on sm_70](docs/assets/honeycomb_splash.png)

A collection of zero-spill multi-kernels and model-specific serving packages for Volta (`sm_70`) — pairing trained zero-KV `DFly2-KV` V2 speculative drafters with zero-calibration `TurboQuant K6V4` / tiered `TS-QJL2(K6V4)` KV compression and host-level `1053 MHz` HBM2 V100 ops tooling on top of unmodified [`1Cat-vLLM v1.5.5b`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.5b).

- **Changelog**: [`CHANGELOG.md`](CHANGELOG.md) · **Repository**: [github.com/shisuiki/honeycomb](https://github.com/shisuiki/honeycomb)
- **Checkpoints & Drafters**: [`shisuiki/Qwen3.8-27B-DFly2`](https://huggingface.co/shisuiki/Qwen3.8-27B-DFly2) · [`shisuiki/Inkling-2-Mini-DFly2`](https://huggingface.co/shisuiki/Inkling-2-Mini-DFly2)
- **On-Policy Rollout Datasets**: [`shisuiki/Qwen3.8-27B-OnPolicy-Targeted-250M`](https://huggingface.co/datasets/shisuiki/Qwen3.8-27B-OnPolicy-Targeted-250M) · [`shisuiki/Inkling-2-Mini-OnPolicy-500M`](https://huggingface.co/datasets/shisuiki/Inkling-2-Mini-OnPolicy-500M)

## Recommended Hardware Profile

LLM inference workloads are well-suited for boosted V100 HBM2 memory clocks when paired with our automated health-monitoring and memory-scrubbing stack. Honeycomb recommends running 4× Tesla V100-SXM2-16GB at **`1053 MHz` HBM2 (`NDIV=78`, `+20%` → `4.08 TB/s` aggregate)** with ECC disabled, TP-matched power limits (`v100_power_balance.py`), the warm-VRAM idle SM-clock governor (`v100-idle-governor`), and two-tier idle-gated canary + periodic full-VRAM scrub (`v100_health_guard.py` / `v100_mem_scrub.py`). See [docs/v100-ops.md](docs/v100-ops.md) for turnkey setup.

## Packages

| Package | Model | Target Hardware / Runtime | Highlights (`4× V100-SXM2`, `1053 MHz` HBM2, `1Cat-vLLM v1.5.5b`) | Docs |
|---|---|---|---|---|
| [`packages/q27fuse`](packages/q27fuse/) | `Qwen3.8-27B-NVFP4` (hybrid GDN + Full Attn) | 4× Tesla V100-SXM2 (`sm_70`), stock `1Cat-vLLM v1.5.5b` | Zero-KV `DFly2-KV` V2 (`W4-g32` + TP4 sentinel DirectPush + rotated 1-bit `draftscreen`, `0` spills): **`249.3 tok/s`** `S=16` agentic (`2.43×–2.64×` stock `v1.5.5b`), **`4,743 tok/s`** `1×8K` / **`4,427 tok/s`** `1×32K` exact cold prefill, **`1,275.7 tok/s`** `C=16` decode (`700.0K` FP8 KV); opt-in **`TurboQuant K6V4`** (`1,068.2K` KV @ `32K` / `1.08M` @ `131K`, **`1,074.0 tok/s`** `C=16` & **`974.5 tok/s`** `C=32`, `36/36` RULER @ `80K`), tiered **`TS-QJL2(K6V4)`** (`1.80M` KV @ `32K` / `2.28M` @ `131K` `3.41×` + mapped host-RAM `K6V4` mirror, `36/36` RULER @ `80K`), `K8V4`, & packed `H_32` prefill | [Qwen3.8-27B](docs/qwen3-27b.md) |
| [`packages/inkling-v100`](packages/inkling-v100/) | `thinkingmachines/Inkling-2-Mini` (looped 128-expert MoE + `DFly2-KV`) | 4× Tesla V100-SXM2 (`sm_70`), stock `1Cat-vLLM v1.5.5b` | **18 zero-spill `sm_70` CUDA extensions** (`DFly2-KV` V2 `W4-g32` + TP4 DirectPush + rotated 1-bit `9×H_256` draft screen, online `auto` FP8 QPN8 fused `qkv3`, NaN-sentinel `all_reduce_conv_mix`): **`412.0 tok/s`** `S=16` `8K–32K` agentic (`53.1 t/s/u`, `2.33×` stock `v1.5.5b` max, lossless `RingAPC` + native CPU KV offload), **`9,647 tok/s`** `1×4K` / **`9,168 tok/s`** `1×32K` prefill, **`2,199.4 tok/s`** `C=32` `20K` mixed decode (`774.7K` FP8 KV @ `32K` / `1.32M` @ `131K`); opt-in **`TurboQuant K6V4`** (`895.4K` @ `32K` / `1.75M` @ `131K` / `2.61M` w/ ELR, `1,813.7 tok/s` `C=32`, `36/36` RULER @ `80K`), tiered **`TS-QJL2(K6V4)`** (`1.06M` @ `32K` / `2.59M` @ `131K` / `3.42M` w/ ELR, `869.9 tok/s` `C=16`, `36/36` RULER @ `80K`), & `K8V4` | [Inkling-2-Mini](docs/inkling2-mini.md) |

Both Volta packages register via standard `vllm.general_plugins` entry points on top of **unmodified `1Cat-vLLM v1.5.5b`** and coexist cleanly in the same environment.

## Repository Layout

```text
honeycomb/
├── CHANGELOG.md           # Release history (Added / Removed / Fixed)
├── docs/                  # Centralized documentation & diagrams
│   ├── qwen3-27b.md
│   ├── inkling2-mini.md
│   ├── v100-ops.md        # Recommended 1053 MHz HBM2 unlock, power balancing, idle governor & ECC-off health ops
│   └── assets/
├── packages/              # Self-contained, model/runtime-independent packages
│   ├── q27fuse/           # Qwen3.8-27B sm_70 plugin, CUDA kernels, tools, tests
│   └── inkling-v100/      # Inkling-2-Mini sm_70 plugin, CUDA kernels, tools, tests
├── tools/
│   └── v100-ops/          # Card-to-card power sweep/balancer, idle SM governor, canary & VRAM scrub
└── weights/               # Quantized auxiliary safetensors (Git LFS)
    ├── qwen3-27b/         # H_32 1-bit selection planes
    └── inkling2-mini/     # Offline absmax FP8 dense weights (optional; `auto` mode quantizes online at load)
```

## Quick Start (Volta `sm_70` + `1Cat-vLLM v1.5.5b`)

1. *(Recommended)* Configure `1053 MHz` HBM2 clocks, TP-matched power limits, idle governor, and ECC-off health canary/scrub per [docs/v100-ops.md](docs/v100-ops.md).

2. Install stock [`1Cat-vLLM v1.5.5b`](https://github.com/1CatAI/1Cat-vLLM/releases/tag/v1.5.5b) (CUDA 12.8/12.9, Python 3.12):

   ```bash
   pip install https://github.com/1CatAI/1Cat-vLLM/releases/download/v1.5.5b/1cat_vllm-1.5.5%2Bcu128.b-cp312-cp312-linux_x86_64.whl
   ```

3. Clone Honeycomb and install either or both packages (editable, no build isolation):

   ```bash
   git clone https://github.com/shisuiki/honeycomb.git && cd honeycomb
   pip install --no-build-isolation --no-deps -e packages/q27fuse
   pip install --no-build-isolation --no-deps -e packages/inkling-v100
   ```

4. *(Optional)* Pre-compile the CUDA extensions ahead of first launch:

   ```bash
   packages/q27fuse/build.sh
   packages/inkling-v100/build.sh
   ```

5. Serve:

   - **Qwen3.8-27B** *(trained zero-KV `DFly2-KV` drafter — root BF16 & `nvfp4_fp8/` — on [`shisuiki/Qwen3.8-27B-DFly2`](https://huggingface.co/shisuiki/Qwen3.8-27B-DFly2))*:
     ```bash
     hf download shisuiki/Qwen3.8-27B-DFly2 --local-dir ./Qwen3.8-27B-DFly2

     # Zero-KV DFly2-KV V2 drafter (FP8 KV default):
     MODEL_DIR=/path/to/Qwen3.8-27B-NVFP4 \
       Q27_DFLY2_CKPT=./Qwen3.8-27B-DFly2/nvfp4_fp8 \
       packages/q27fuse/tools/serve_q27.sh

     # Opt-in TurboQuant K6V4 (1.07M–1.08M GPU KV) or Tiered TS-QJL2(K6V4) (Q27_TS_QJL2=1):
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

     # Opt-in TurboQuant K6V4 (895K @ 32K / 1.75M @ 131K) or Tiered TS-QJL2(K6V4) (2.59M / 3.42M w/ ELR):
     MODEL_DIR=/path/to/Inkling-2-Mini DFLY2_DIR=./Inkling-2-Mini-DFly2 \
       INKLING_K6V4=1 \
       packages/inkling-v100/tools/serve_inkling.sh
     ```

See [docs/qwen3-27b.md](docs/qwen3-27b.md), [docs/inkling2-mini.md](docs/inkling2-mini.md), and [docs/v100-ops.md](docs/v100-ops.md) for architecture notes, `1053 MHz` `v1.5.5b` benchmark tables, and optional flags.

## License

[GNU General Public License v3.0](LICENSE)
