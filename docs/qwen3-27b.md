# Qwen3.8-27B-NVFP4 on 4× Tesla V100-SXM2 (`q27fuse`)

`packages/q27fuse` is a `vllm.general_plugins` package for serving **Qwen3.8-27B-NVFP4** (`48` Gated DeltaNet layers + `16` full-attention layers, `56` NVFP4 MLPs + `8` FP8 MLPs) on 4× Tesla V100-SXM2-16GB (`TP=4`, `sm_70`) running unmodified `1Cat-vLLM v1.5.3` / `v1.5.4`.

## Overview

- **Single-Copy `HMMA.884` Decode & MTP Verify (`Q27_FUSE=1`)**:
  - Replaces duplicate weight copies with a single `HMMA.884`-aligned NVFP4 layout (`mlp_fp4.cu`), single-pass QPN8 FP8 projections (`fp8_lin.cu`, `fp8_gdn_in.cu`), and a single-copy FP8 LM head with fused top-1 (`fp8_head.cu`).
  - Fuses GDN decode & MTP deferred-commit verify (`gdn_core.cu`, `gdn_verify.cu`, `gdn_decode.cu`) and split-KV FP8 verify attention (`attn_mq.cu`, `attn_dec.cu`).
  - Screens MTP draft proposals with a Walsh–Hadamard rotated 1-bit sign matrix (`draft_screen.cu`, 40 MB/rank) before exact FP8 rescoring, plus batch-adaptive speculation `Q27_SPEC_K` (`4@1,3@9,1@16,2@17,1@22` on `v1.5.4`).
- **Unified Exact Prefill (`Q27_ARN=1`, `Q27_SPF=1`, default ON)**:
  - Unified CUDA-graph-safe TP4 reduce-scatter + Gemma norm (`arn.cu`, single `45 MiB/rank` IPC pool, `M = 65..4608`, delegating eager `128..1024` sharded-residual prefills to `1Cat v1.5.4`'s zero-VRAM tiled ARN), direct-register short-M W4/W8 GEMMs (`mlp_short.cu`, `fp8_short.cu` covering `M=195` PIECEWISE MTP graphs), and microbench-tuned cuBLAS `algo 6` / `v1.5.4` FP8 prefill cutovers (`pf_gemm.cu`).
- **Opt-In Packed Long Prefill (`Q27_PF_PK=1`)**:
  - Online `H_32` Walsh–Hadamard rotation + `INT4 (1, 256)` 3-for-2 mantissa packing + `INT7` activations (`pk_h32.cu`), with optional BF16-guided 1-bit selection plane (`Q27_PF_H32_PLANE`) and a zero-sync device-gated `mod 2^32` Freivalds checksum guard.
- **Hybrid Prefix-Cache Eviction Fix (`Q27_APC_FIX=1`, default ON)** (`apc.py`):
  - Eliminates the multi-turn agentic `S≥12` KV eviction cliff on 16 GB V100 unified pools (`405–422` blocks): disables per-request Mamba decode-checkpoint double-buffering (`Q27_DECODE_CKPT=0`, freeing `6` blocks/req = `72–96` blocks at `S=12..16`), replaces `hit_count==0`-first eviction with pure LRU, deduplicates interior turn boundaries in `partial_prefix_stops`, consumes single-session turn-tail snapshots on hit (`_redirect_partial_hit`), and sizes `PartialPrefixCache.max_blocks` to `Q27_PARTIAL_CACHE_FRAC=0.70` with demand-driven reclamation. Lifts `S=1..16` overall prefix-cache hit rate to **`66.0%`** (out of ~66.7% theoretical 3-turn max), pushing `S=16` from `111 → 265 tok/s` (`MTP4`) and `105 → 256 tok/s` (`DFly2-KV`) with `18–23×` lower p50 TTFT (`565–680 ms`).
- **Opt-In Zero-KV-Cache `DFly2-KV` Drafter (`Q27_DFLY2_CKPT=<path>`)**:
  - Replaces the single-layer MTP drafter with a 3-layer block-parallel (`γ = 5`, `block_size = 6`) + sequential `AttentiveCorrection` drafter (`dfly2.py`, `dfly2_ops.cu`) reading target post-RoPE KV directly from Q27 layers `[47, 55, 63]` (**`0 B` draft KV**, zero draft prefill pass!).
  - Quantized offline via `packages/q27fuse/tools/quantize_dfly2.py` to `NVFP4-FP8` (`272.9 MB/GPU` TP4, NVFP4 MLPs on `mlp_fp4.cu`/`mlp_short.cu` + FP8 QPN8 projections on `fp8_lin.cu`/`fp8_short.cu`, `cos = 0.9990` / `logits cos = 0.99965` live vs BF16 reference across multi-page KV).
  - Incorporates merged Stage C `block_gate` (`hc_mega_proj`, `4736` cols) + merged `hc_out_proj` (`-15` kernels/step), **fused single-AR Stage C `(val, tok, hc_embed_norm(E(tok)))`** (`Q27_DFLY2_FUSE_EMB_AR=1`, `-4` TP4 AllReduces & `-12` kernels/step for `B≤8`), graph-pool AllReduce buffers (`0` non-IPC copies), FULL CUDA-graph capture per `(B_pad, K)` bucket (`Q27_SPEC_K="5@1,3@4,2@17"`), `draftscreen` top-1 screening, native `K = 5` (`tm = 6`) GDN verify (`gdn_verify.cu`), and **zero-retrain `GLA-g4` compatibility** (`gla_q_absorb` + `attn_gla_mq` LSE + fused `v_up` block merge).
- **Opt-In `K8V4` Paged KV Cache + Exact-FP8 Sinks/Recent (`Q27_K8V4=1`)**:
  - Zero-calibration `400 B/tok` paged KV (`1.28×` denser layout + `0.87 GiB` lower prefill profile peak → **`+36.1%–36.4%` live GPU KV capacity**, e.g. `642K → 876K` MTP4 / `667K → 907K` DFly2-KV) storing exact FP8 E4M3FN `K8` (`256 B`) + symmetric group-32 `INT4` `V4` (`128 B` + `16 B` FP16 scales) in a 16B-aligned per-block slab (`attn_k8v4_mq.cu`, **0 bytes register spill**, FULL CUDA-graph safe, works on both `MTP4` and `DFly2-KV` and across any fine-tune).
  - Opt-in **Exact-FP8 V Side-Pool** (`Q27_K8V4_SINKS=64 Q27_K8V4_RECENT=256`): keeps attention sink and recent-window 16-token tiles in exact FP8 E4M3FN with per-tile 64-bit K8 content signatures for safe eviction/prefix-reuse fallback, cutting live paged-KV `ΔNLL` **`4.2×`** (`+0.00117 → +0.00025..+0.00028`, `|Δlogp| = 0.0035`, `36/36` RULER up to `80.6K` tokens) while delivering **`+12%–44%` higher 8K decode throughput** at `C=8..32` (`2,367 tok/s` `MTP4 C=32`, `1,945 tok/s` `DFly2 C=16`).
- **Opt-In TP4-Native `GLA-g4` KV Compression (`Q27_GLA_CKPT=<path>`)**:
  - Compresses all 16 target full-attention layers and `mtp.layers.0` into 1 shared FP8 latent head per GPU (`384 B/tok` for `u320` [`1.33×`], `320 B/tok` for `u256` [`1.60×`], `256 B/tok` for `u192` [`2.00×`], zero cross-GPU replication), spliced directly into QPN8 `qkv_proj` with compressed hybrid Mamba/Attention page alignment (`Platform.update_block_size_for_backend`) and served by single-read shared-latent `HMMA.884` attention (`attn_gla_mq.cu`, 0 spills). Includes `packages/q27fuse/tools/distill_gla_g4.py` for 4-GPU sequential KL distillation.

## Cross-Framework Benchmarks (`4× V100-SXM2-16GB`, `8K–32K` Mixed KV, `1Cat-vLLM v1.5.4`)

| Framework / Mode | Agentic `8K–32K` (`S=1 / 8 / 12 / 16` Out @ Interactivity) | Cold Prefill (`1×128 / 4×128 / 1×8K / 1×16K / 1×32K`) | `8K–32K` Steady Decode (`C=1 / 8 / 12 / 16 / 24`) | Served KV (`32K` Max Seq) | Quality vs Exact NVFP4 (`24.6K` real docs) |
|---|---:|---:|---:|---:|---|
| `llama.cpp` (`UD-Q4_K_XL`, `TP4`, `q8_0`) | `39 @ 56 / 51 @ 13 / 52 @ 9 / 52 @ 7` | `402 / 477 / 1,768 / 1,877 / 1,834 tok/s` | `55 / 139 / 154 / 167 / — tok/s` | `524K` *(no-MTP)* | Size-matched GGUF (no NVFP4) |
| Stock `1Cat-vLLM v1.5.4` (`NVFP4`, `MTP4`) | `131 @ 236 / 210 @ 62 / 110 @ 11 / 110 @ 8` | `1,153 / 2,259 / 3,929 / 3,923 / 3,755 tok/s` | `251 / 1,043 / 1,137 / 812 / — tok/s` | `539K` (`16.5× 32K`) | Exact NVFP4 (`96.82%` top-1, `KLD=0.0485` vs BF16) |
| **`Honeycomb` Exact (`MTP4`, shortpf + APC fix)** | **`145 @ 253 / 241 @ 74 / 251 @ 57 / 265 @ 45`** | `1,534 / 2,599 / 4,769 / 4,642 / 4,469 tok/s` | **`271 / 1,155 / 1,250 / 1,742`** `/ — tok/s` | `603K` (`MTP4/MTP1`) / **`778K`** *(Target-Only)* | 100% greedy exact vs NVFP4 (`66.0%` APC hit) |
| **`Honeycomb` Exact + `DFly2-KV` (On-Policy, 0-KV)** | `132 @ 237 / 238 @ 72 / 248 @ 55 / 256 @ 44` | **`2,264 / 3,510 / 4,913 / 4,760 / 4,566 tok/s`** | `224 / 1,071 / 1,181 / 1,278 / — tok/s` | **`629K`** (`+17%` vs Stock, `~33K` avg/user @ `S=16`) | 100% exact verify (`NVFP4-FP8`, `273 MB/GPU`, `0 B` draft KV, `66.0%` hit) |
| **`Honeycomb` + `H_32`\* (1-bit plane, zero-sync)** | *(exact `<1K`)* | *(exact `<1K`)* / **`5,166 / 5,051 / 4,817 tok/s`** (`1.31×`) | *(same as Exact)* | `567K` (`+5%`) | `ΔNLL = +0.0158`, `KLD = 0.1125` |
| **`Honeycomb` + `GLA-g4 u256`\* (`MTP4` + APC fix)** | `121 @ 230 / 138 @ 53 / 133 @ 29 / 123 @ 17` | `1,391 / 2,826 / 4,322 / 3,689 / 3,120 tok/s` | `219 / 1,198 /` **`1,541 / 1,831 / 1,818 tok/s`** | `854K` (`MTP4`) / **`1.24M`** *(Target-Only, `~76K`/u @ `S=16`)* | `ΔNLL = +0.0325`, `KLD = 0.0511` (`66.0%` APC hit) |
| **`Honeycomb` + `GLA-g4 u256`\* + `DFly2-KV`** | `116 @ 209 /` **`141`** `@ 43 / 128 @ 25 / 121 @ 15` | **`2,368`** `/ 3,386 / 4,472 / 3,819 / 3,241 tok/s` | `145 /` **`1,227`** `/ 1,448 / 1,315 / 1,301 tok/s` | **`889K`** (`+65%` vs Stock, `~52K` avg/user @ `S=16`) | Zero-retrain GLA absorption (`ΔNLL = +0.0325`, `KLD = 0.0511`) |

> Note: `DFly2-KV` results above use the **On-Policy checkpoint (`step 956`, `2.0B` tokens)** with fused single-AR Stage C token+embed exchange and `0` non-IPC AllReduce copies. Combined with `q27fuse.apc`, `DFly2-KV` reaches **`97–99%` of `MTP4` across `S=8..16`** (`238 / 248 / 256` vs `241 / 251 / 265 tok/s`) with **lower p50 TTFT** (`362 / 476 / 565 ms` vs `495 / 641 / 680 ms`), sets Exact cold-prefill records across all 8 regimes (`1.55–1.96×` short prefill vs Stock `1Cat`), adds `+25.3K` (Exact) / `+35.1K` (GLA-u256) served KV, and works with `GLA-g4` zero-retrain (`1,227 tok/s @ C=8`, `1,448 @ C=12`, fits `C=24` at `1,301 tok/s`).

![Qwen3.8-27B cross-framework performance card](assets/qwen3_27b_performance.png)

![Volta sm_70 aggregate rooflines for Qwen3.8-27B](assets/qwen3_27b_rooflines.png)

## Live KV Compression Sweep (`4× V100-SXM2-16GB`, `util=0.85`, `max_len=131K`, `8K` Decode)

| Config (`Qwen3.8-27B-NVFP4`) | GPU KV Pool | 8K Decode `C=1 / 8 / 16 / 32` | Cold TTFT `4K / 16K` | Paged-KV `ΔNLL` / `\|Δlogp\|` / Non-Argmax | RULER `20K / 40K / 80K` |
|---|---:|---:|---:|---:|---:|
| `MTP4` FP8 Baseline (`1.00×`) | `642.3K` | `292 / 1,173 / 1,902 / 2,117 tok/s` | `865 / 3,479 ms` | `+0.00000 / 0.0000 / 0.16%` | `12 / 12 / 12` (`100%`) |
| **`MTP4` `K8V4` + Sinks(64)/Recent(256)** | **`876.1K` (`+36.4%`)** | **`281 / 1,550 / 2,353 / 2,367 tok/s`** | **`844`** `/ 4,194 ms` | **`+0.00025 / 0.0036 / 0.46%`** | **`12 / 12 / 12` (`100%`)** |
| `MTP4` Distilled `GLA-g4 u320` (`1.33×`) | `910.6K` (`+41.8%`) | `259 / 1,393 / 2,155 / 2,231 tok/s` | `850 / 4,226 ms` | `+0.01872 / 0.0409 / 2.83%` | `12 / 12 / 12` (`100%`) |
| `DFly2-KV` FP8 Baseline (`1.00×`) | `666.6K` | `208 / 1,101 / 1,349 / 1,321 tok/s` | `856 / 3,411 ms` | `+0.00000 / 0.0000 / 0.16%` | `12 / 12 / 12` (`100%`) |
| `DFly2-KV` `K8V4` plain (`H32=0`) | `907.2K` (`+36.1%`) | `187 / 1,570 / 1,969 / 1,714 tok/s` | `846 / 4,105 ms` | `+0.00117 / 0.0137 / 1.11%` | `12 / 12 / 12` (`100%`) |
| **`DFly2-KV` `K8V4` + Sinks(64)/Recent(256)** | **`907.2K` (`+36.1%`)** | **`191 / 1,521 / 1,945 / 1,736 tok/s`** | **`845`** `/ 4,114 ms` | **`+0.00028 / 0.0035 / 0.42%`** | **`12 / 12 / 12` (`100%`)** |
| `DFly2-KV` Fixed Zero-Retrain `GLA u320` | `945.1K` (`+41.8%`) | `199 / 1,070 / 1,619 / 1,623 tok/s` | `854 / 4,152 ms` | `+0.01697 / 0.0401 / 2.73%` | `12 / 12 / 12` (`100%`) |
| `DFly2-KV` Old `GLA-g4 u256` (`1.60×`) | `1,134.8K` (`+70.2%`) | `181 / 1,323 / 1,777 / 1,691 tok/s` | `852 / 4,147 ms` | `+0.04082 / 0.0732 / 3.87%` | `12 / 12 / 12` (`100%`) |

## Configuration Reference

| Env Var | Default | Description |
|---|---|---|
| `Q27_FUSE` | `0` | Master switch (`1` enables the plugin; `0` leaves `1Cat-vLLM` untouched). |
| `Q27_ARN` | `1` | Unified TP4 all-reduce + Gemma norm (`arn.cu`, `M = 65..4608`); `0` falls back to 1Cat. |
| `Q27_APC_FIX` | `1` | Hybrid `PartialPrefixCache` fix (`apc.py`: pure-LRU, turn-tail consume-on-hit, demand reclaim, `decode_ckpt=off`); `0` disables. |
| `Q27_PARTIAL_CACHE_FRAC` | `0.70` | Fraction of KV pool reserved for `PartialPrefixCache.max_blocks` (up from `0.40`). |
| `Q27_DECODE_CKPT` | `0` | Keep 1Cat's 6-block/req Mamba decode-checkpoint double-buffer (`1` restores default). |
| `Q27_SPEC_K` | `""` | Adaptive draft lengths by concurrency (`4@1,3@9,1@16,2@17,1@22` for MTP4; `5@1,3@4,2@17` for DFly2-KV). |
| `Q27_DFLY2_CKPT` | `""` | Opt-in DFly2-KV drafter directory or `.safetensors` (`NVFP4-FP8`, `FP8`, or `BF16`; requires `num_speculative_tokens=5`). |
| `Q27_DFLY2_HEAD` | `auto` | DFly2-KV Stage C top-1 head (`auto` uses `draftscreen` when enabled; `exact` forces `HeadCopy.top1`). |
| `Q27_DFLY2_FUSE_EMB_AR` | `1` | Fused single-AR Stage C `(val, tok, hc_embed_norm(E(tok)))` exchange (`B≤8`); `0` disables. |
| `Q27_SPF` | `1` | Exact short/agentic W4/W8 GEMMs (`mlp_short.cu`, `fp8_short.cu`); `0` disables. |
| `Q27_DS` | `1` | Rotated 1-bit draft screen (`draft_screen.cu`); `0` falls back to stock/exact draft head. |
| `Q27_PF_PK` | `0` | Opt-in packed `H_32` long-prefill MLP (`1`, plus optional `Q27_PF_H32_PLANE=weights/qwen3-27b/h32_planes` for 1-bit BF16 plane; unset uses zero-plane). |
| `Q27_K8V4` | `0` | Opt-in zero-calibration `K8V4` paged KV cache (`400 B/tok`, `+36%` live GPU KV, mutually exclusive with `Q27_GLA_CKPT`; works with `MTP4` and `DFly2-KV`). |
| `Q27_K8V4_H32` | `0` | Opt-in `H_32` Walsh–Hadamard V rotation for `K8V4` (`0` recommended on Q27 since V has low channel kurtosis). |
| `Q27_K8V4_SINKS` | `0` | Opt-in Exact-FP8 V side-pool sink token budget (`64` recommended; `0` disables). |
| `Q27_K8V4_RECENT` | `0` | Opt-in Exact-FP8 V side-pool recent window budget (`256` recommended; `0` disables). |
| `Q27_K8V4_MTP` | `1` | Also apply `K8V4` to `mtp.layers.0` for zero-padding `MTP4` hybrid alignment (`0` keeps `mtp0` FP8). |
| `Q27_GLA_CKPT` | `""` | Opt-in TP4-native `GLA-g4` projectors (`r=192 / 256 / 320`, `.safetensors` or `.pt`; zero-retrain compatible with `Q27_DFLY2_CKPT`). |
| `Q27_FUSE_BUILD` | `~/.cache/q27fuse/build` | Directory prefix for compiled CUDA extensions. |

Prebuilt LFS artifacts live under [`weights/qwen3-27b/`](../weights/qwen3-27b/) (`gla_g4_u256_qo_mtp.safetensors`, `gla_g4_u192_qo_mtp.safetensors`, `h32_planes/h32_planes_r{0..3}.safetensors`), and the trained `DFly2-KV` drafter (root BF16 `model.safetensors`, quantized `nvfp4_fp8/model.safetensors`) + `gla_g4/` projectors are hosted at [`hedgedhog/Qwen3.8-27B-GLA-g4-DFly2`](https://huggingface.co/hedgedhog/Qwen3.8-27B-GLA-g4-DFly2) (on-policy rollout corpus: [`hedgedhog/Qwen3.8-27B-OnPolicy-Targeted-250M`](https://huggingface.co/datasets/hedgedhog/Qwen3.8-27B-OnPolicy-Targeted-250M)). Launch helper: [`packages/q27fuse/tools/serve_q27.sh`](../packages/q27fuse/tools/serve_q27.sh).
