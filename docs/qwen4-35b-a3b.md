# Qwen4-35B-A3B-NVFP4 (Q4S) on 4× Tesla V100-SXM2 (`q4sfuse`)

`packages/q4sfuse` is a `vllm.general_plugins` package for serving **Qwen4-35B-A3B-NVFP4** (`30` Gated DeltaNet layers + `10` QSA sparse-attention layers `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`, `256`-expert top-`8` NVFP4 MoE, `H = 2048`, `I = 512`, per-layer embeddings) on 4× Tesla V100-SXM2-16GB (`TP=4/EP=4`, `sm_70`, recommended `1053 MHz` HBM2 per [v100-ops.md](v100-ops.md)) running unmodified `1Cat-vLLM v1.6.0` (`0` site-package edits; completely inert for Qwen3.8-27B and Inkling-2-Mini).

## Overview

Layered cleanly on top of `1Cat-vLLM v1.6.0`'s native Qwen4MoE engine (sharded `H=2048` `HCX` LL AllReduce, `K=128` signed-INT8 `QPN8` GDN/QSA/`out_proj`, and native `HMMA` `D=256` QSA Page4 prefill):

- **EP4 Full-Width NVFP4 MoE (`Q4S_EP4=1`, default ON)** (`ep4_moe.py`, `q4s_ep4_moe_fused.cu`, `q4s_ep4_prefill.cu`, `q4s_ep4_route.cu`):
  - Replaces TP4 skinny (`I_local = 128`) with full-width EP4 (`64` experts/rank, `I = 512`), seamlessly wired into `v1.6.0`'s `enable_sm70_ll_partial_hc` (1-kernel TP4 LL `allreduce_combine_norm`), fused shared-expert path (`Q4S_EP4_FUSE_SHARED=1`), and sequence-parallel prefill (`Q4S_EP4_SKINNY_PREFILL=1`).
- **Native GPU-Resident OCP `NVFP4` QSA KV Cache + Indexer `chunk64` (`Q4S_NVFP4_KV=1`, default ON)** (`qsa_nvfp4.py`, `q4s_qsa_nvfp4.cu`):
  - Packs OCP NVFP4 (`E2M1` nibbles + group-16 `E4M3FN` scales + FP32 token `gscale`, `148 B/side/tok` = `296 B/tok/layer`) directly inside `v1.6.0`'s managed GPU KV pool, delivering **`1,108.9K` (`DFly2-KV`, `33.8× 32K`) – `1,196.7K` (`No-Spec`, `36.5× 32K`) live GPU KV tokens** (**`3.04×`** stock `FP16` KV / **`3.55×`** stock `MTP4` / **`7.23×`** stock `DFlash2`).
  - Zero-spill pure-ALU branchless `E2M1 → FP16x2` native `H=4` (`DCP=1`) / `H=8` (`DCP=2`) split-KV decode kernels, `~49 µs` transient block dequant onto `v1.6.0`'s `HMMA` `D=256` prefill kernels, and automatic `Q4S_QSA_INDEXER_CHUNK64=1` chunking eliminating the `M = 65..511` QSA shared-key scorer Triton fallback.
- **Lossless `BF16` Pinned-Host PLE (`Q4S_BF16_PLE=1`, default ON)** (`ple_bf16.py`):
  - Replaces the checkpoint's single-scale FP8 per-layer embedding table (`160M × 128`) with upstream `Qwen/Qwen4-35B-A3B` BF16 shards (`9.54 GiB/rank` in page-locked host RAM, `0 B` GPU VRAM) gathered over UVA via an opaque `sm_70` custom op for both prefill and decode.
- **Zero-KV `DFly2-KV` Speculative Drafter (`Q4S_DFLY2_CKPT=<dir>`)** (`dfly2.py`, `q4s_dfly2_ops.cu`, `q4s_dfly2_w4.cu`, `q4s_draft_screen.cu`, `q4s_tp4_dp.cu`):
  - 319M-parameter `γ = 7` (`block_size = 8`) block-diffusion + `AttentiveCorrection` drafter ([`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2)) reading target QSA layers `[27, 31, 35, 39]` directly on GPU HBM with **`0 B` draft KV** and **`0` extra indexer compute**.
  - Zero-spill `W4-g32` draft projections (`48.0 MB/GPU`), draft-only `W4-g32` `lm_head` (`71.5 MB/GPU`) + rotated 1-bit `8 × H_256` Stage C draft screen (`16.4 MB/GPU`, `keep=64`), TP4 sentinel DirectPush (`q4s_tp4_dp.cu`), and fused single-AR Stage C token+embed exchange with 100% exact target verification (`overall_tau = 3.16–3.21`).
- **Selective Host-UVA `INT8`/`FP16` `V`/`KV` Precision Recovery (`Q4S_REFINE=off|v|kv`, `Q4S_HOST_KV=int8|fp16`)**:
  - Optional single zero-duplication pinned Host-UVA slab (`288 B/tok/plane` group-32 `INT8` or `512 B/tok/plane` `FP16`, **`0 B` extra GPU VRAM**) with `O(1)` attention-mass sieve (`Q4S_REFINE_EPS=1e-3`, `Q4S_REFINE_MAX_K=256`). Full `fp16+kv` refinement raises acceptance to **`tau = 3.21`** while retaining **`74–82%`** of pure-GPU `S=16` throughput (`277.1–307.4 tok/s`).

## Benchmarks (`4× V100-SXM2-16GB`, `1053 MHz` HBM2, `8K–32K` Mixed KV, `1Cat-vLLM v1.6.0`)

Stock baselines run `1Cat-vLLM v1.6.0` (`GPU FP16 QSA KV`, `util=0.88`, `max_len=32768`, `max_seqs=8`). Honeycomb `q4sfuse` runs `1Cat-vLLM v1.6.0` on Group A (`1053 MHz` HBM2 `NDIV=78`, ECC off, bin-matched `250/228/242/233 W`, `util=0.86`, `max_len=32768`, `max_seqs=16`, `EP4 + NVFP4 QSA KV + BF16 PLE`):

| Engine / Mode (`1Cat-vLLM v1.6.0`, `1053 MHz`) | `tau` | Agentic `8K–32K` (`S=1 / 4 / 8 / 16` Out @ p50 t/s/u) | Cold Prefill (`1×4K / 1×8K / 1×16K / 1×32K`) | Concurrent Decode (`C=1 / 4 / 8 / 16`, sum req) | Served KV (`32K` Max Seq) | Notes |
|---|---:|---:|---:|---:|---:|---|
| Stock `1Cat-vLLM v1.6.0` (`No-Spec`, FP16 KV) | — | — | `6.08K / 13.20K / 12.57K /` **`15.19K`** | `161 / 214 / 342 / —` | `393.2K` (`12.0×`) | Stock FP16 QSA KV baseline (`max_seqs=8`) |
| Stock `1Cat-vLLM v1.6.0` (`DFlash2`, FP16 KV) | `2.75` | `124.7 @ 223 / — / OOM / OOM` | `8.34K / 11.68K / 12.73K / 14.09K` | `276 / 436 / OOM / —` | `153.4K` (`4.7×`) | Draft KV halves KV pool; OOMs `S≥8` & `C≥8` |
| Stock `1Cat-vLLM v1.6.0` (`MTP4`, FP16 KV) | `2.44` | `148.6 @ 260 / — / 169.7 @ 30 / —` | `10.10K /` **`13.28K / 14.25K`** `/ 14.63K` | `319 / 422 / 623 / —` | `312.0K` (`9.5×`) | `S=1` TTFT `2.08s`, `S=8` TTFT `7.89s` |
| **`Honeycomb NVFP4 (No-Spec)`** | — | `120.8 @ 174 /` **`274.6 @ 98 / 355.0 @ 73`** `/ 146.6 @ 11`† | **`12.21K`** `/ 12.95K / 14.02K / 14.84K` | `190 / 354 / 349 / 206`† | **`1,196.7K`** (`36.5×`) | **`3.04×`** stock KV; `S=8` `0.46s` TTFT; `1×4K` **`2.01×`** stock No-Spec |
| **`Honeycomb NVFP4 + DFly2-KV`** (`refine=off`) | `3.16` | **`192.4 @ 263`** `/ 255.6 @ 102 / 326.8 @ 62 /` **`375.8 @ 46`** | `8.54K / 11.74K / 13.77K / 14.31K` | `200 / 610* / 518 /` **`1,029`** | **`1,108.9K`** (`33.8×`) | **`2.21×`** stock MTP4 max (`3.55×` KV / `7.23×` DF2); `S=1` **`280 ms`** TTFT |
| **`Honeycomb + UVA INT8 KV`** (`int8+kv`) | `3.15` | `137.8 @ 189 / 214.2 @ 77 / 261.5 @ 49 /` **`307.4 @ 36`** | `10.71K / 12.40K / 13.03K / 13.55K` | `185 / 313 / 436 /` **`837`** | **`1,108.9K`** (`0 B` GPU) | `82%` of pure-GPU `S=16` throughput (`24.5 GB/s` 1-ch DRAM cap) |
| **`Honeycomb + UVA FP16 V`** (`fp16+v`) | `3.01` | `143.6 @ 191 / 225.8 @ 77 / 262.4 @ 48 / 283.7 @ 32` | `10.57K / 11.85K / 12.56K / 13.17K` | `216 / 376 / 438 /` **`805`** | **`1,108.9K`** (`0 B` GPU) | `4×128` short prefill peak (`3.94K tok/s`) |
| **`Honeycomb + UVA FP16 KV`** (`fp16+kv`) | **`3.21`** | `138.2 @ 196 / 212.4 @ 74 / 235.7 @ 44 / 277.1 @ 35` | `10.17K / 10.45K / 12.12K / 12.52K` | `597* / 440 / 421 /` **`714`** | **`1,108.9K`** (`0 B` GPU) | Highest acceptance (`tau=3.21`), full FP16 K+V selective recovery |

> **Notes:**
> - **† `NVFP4 (No-Spec)` at `S=16` / `C=16`**: `1Cat-vLLM v1.6.0`'s SM70 no-MTP CUDA graph policy only captures `capture_sizes=(1, 2, 4, 8)`, so `No-Spec` drops to eager execution at `B=16`. Enabling `DFly2-KV` activates full MTP graph shapes up to `B=256`.
> - **Decode metric (`*`)**: Because `out_len=192` (`C≤8`) completes faster than staggered `8K–28K` prefills on Q4S, the concurrent decode column reports `sum_req_decode_tok_s` (`out_len=192` for `C≤8`, `640` for `C=16`). Starred entries (`597*`, `610*`) reflect high speculative acceptance bursts on short 192-token greedy prompts.
> - **Host-UVA DRAM bandwidth**: Host-UVA refinement runs above were measured prior to enabling 4-channel BIOS DRAM interleaving (`24.5 GB/s` single-channel host DRAM cap).

![Qwen4-35B-A3B cross-framework performance card](assets/qwen4_35b_a3b_performance.png)

## Configuration Reference

| Env Var | Default | Description |
|---|---|---|
| `Q4S_FUSE` | `1` | Master switch (`0` disables `q4sfuse` plugin registration; inert for non-Q4S models). |
| `Q4S_EP4` | `1` | Full-width EP4 NVFP4 MoE (`64` experts/rank, `I=512`) fused into `v1.6.0` `HCX` LL AllReduce. |
| `Q4S_NVFP4_KV` | `1` | Native GPU-resident OCP `NVFP4` QSA KV cache (`296 B/tok/layer`, `3.04×` FP16 capacity); `0` falls back to `v1.6.0` FP16 KV. |
| `Q4S_QSA_INDEXER_CHUNK64` | `1` | Chunks `maybe_shared_key_topk` into `≤ 64`-row slices to eliminate the `M = 65..511` Triton fallback. |
| `Q4S_BF16_PLE` | `1` | Lossless `BF16` pinned-host PLE table (`9.54 GiB/rank`, `0 B` GPU VRAM); `0` uses checkpoint FP8 PLE. |
| `Q4S_BF16_PLE_DIR` | `/data/models/Qwen4-35B-A3B-BF16-PLE` | Directory containing upstream BF16 PLE safetensors shards. |
| `Q4S_DFLY2_CKPT` | `""` | Path to zero-KV `DFly2-KV` drafter checkpoint ([`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2)); empty runs clean No-Spec. |
| `Q4S_DFLY2_W4` | `1` | Online `W4-g32` (`INT4` group-32) draft projection kernels (`q4s_dfly2_w4.cu`, `0` spills). |
| `Q4S_DFLY2_W4_HEAD` | `1` | Draft-only `W4-g32` `lm_head` (`71.5 MB/GPU`, exact target verification). |
| `Q4S_DFLY2_SCREEN` | `1` | Rotated 1-bit `8 × H_256` Stage C draft screen (`Q4S_DFLY2_SCREEN_KEEP=64`). |
| `Q4S_DFLY2_DP` | `1` | TP4 sentinel DirectPush (`q4s_tp4_dp.cu`) + fused single-AR Stage C token+embed exchange (`Q4S_DFLY2_FUSE_EMB_AR=1`). |
| `Q4S_REFINE` | `off` | Selective Host-UVA precision-recovery mode on top of NVFP4 KV (`off`, `v`, or `kv`; alias `Q4S_NVFP4_HOST_REFINE`). |
| `Q4S_HOST_KV` | `""` | Unified Host-UVA slab precision (`int8` = `288 B/tok/plane`, `fp16` = `512 B/tok/plane`; or per-side `Q4S_HOST_K` / `Q4S_HOST_V`). |
| `Q4S_REFINE_EPS` | `0.001` | Minimum attention-mass sieve threshold for Host-UVA token refinement (`Q4S_NVFP4_REFINE_EPS`). |
| `Q4S_REFINE_MAX_K` | `256` | Maximum refined tokens per query head per layer (`Q4S_NVFP4_REFINE_MAX_K`). |
| `Q4S_FP8_DENSE` | `0` | Optional online FP8 dense override (default `0` on `v1.6.0`, which uses native `K=128` signed-INT8 `QPN8` + `HCX`). |

The trained zero-KV `DFly2-KV` drafter is hosted at [`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2). Launch helper: [`packages/q4sfuse/tools/serve_q4s.sh`](../packages/q4sfuse/tools/serve_q4s.sh).
