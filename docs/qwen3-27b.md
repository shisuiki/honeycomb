# Qwen3.8-27B-NVFP4 on 4× Tesla V100-SXM2 (`q27fuse`)

`packages/q27fuse` is a `vllm.general_plugins` package for serving **Qwen3.8-27B-NVFP4** (`48` Gated DeltaNet layers + `16` full-attention layers, `56` NVFP4 MLPs + `8` FP8 MLPs) on 4× Tesla V100-SXM2-16GB (`TP=4`, `sm_70`) running unmodified `1Cat-vLLM v1.5.3` / `v1.5.4`.

## Overview

- **Single-Copy `HMMA.884` Decode & Speculative Verify (`Q27_FUSE=1`)**:
  - Replaces duplicate weight copies with a single `HMMA.884`-aligned NVFP4 layout (`mlp_fp4.cu`), single-pass QPN8 FP8 projections (`fp8_lin.cu`, `fp8_gdn_in.cu`), and a single-copy FP8 LM head with fused top-1 (`fp8_head.cu`).
  - Fuses GDN decode & deferred-commit verify (`gdn_core.cu`, `gdn_verify.cu`, `gdn_decode.cu`) and split-KV FP8 verify attention (`attn_mq.cu`, `attn_dec.cu`).
  - Screens draft proposals with a Walsh–Hadamard rotated 1-bit sign matrix (`draft_screen.cu`, 40 MB/rank) before exact FP8 rescoring, plus batch-adaptive speculation `Q27_SPEC_K` (`5@1,3@4,2@17` for `DFly2-KV`; `4@1,3@9,1@16,2@17,1@22` for `MTP4` on `v1.5.4`).
- **Unified Exact Prefill (`Q27_ARN=1`, `Q27_SPF=1`, default ON)**:
  - Unified CUDA-graph-safe TP4 reduce-scatter + Gemma norm (`arn.cu`, single `45 MiB/rank` IPC pool, `M = 65..4608`, delegating eager `128..1024` sharded-residual prefills to `1Cat v1.5.4`'s zero-VRAM tiled ARN), direct-register short-M W4/W8 GEMMs (`mlp_short.cu`, `fp8_short.cu`), and microbench-tuned cuBLAS `algo 6` / `v1.5.4` FP8 prefill cutovers (`pf_gemm.cu`).
- **Opt-In Packed Long Prefill (`Q27_PF_PK=1`)**:
  - Online `H_32` Walsh–Hadamard rotation + `INT4 (1, 256)` 3-for-2 mantissa packing + `INT7` activations (`pk_h32.cu`), with optional BF16-guided 1-bit selection plane (`Q27_PF_H32_PLANE`) and a zero-sync device-gated `mod 2^32` Freivalds checksum guard.
- **Hybrid Prefix-Cache Eviction Fix (`Q27_APC_FIX=1`, default ON)** (`apc.py`):
  - Eliminates the multi-turn agentic `S≥12` KV eviction cliff on 16 GB V100 unified pools (`405–422` blocks): disables per-request Mamba decode-checkpoint double-buffering (`Q27_DECODE_CKPT=0`, freeing `6` blocks/req = `72–96` blocks at `S=12..16`), uses pure LRU eviction, deduplicates interior turn boundaries in `partial_prefix_stops`, consumes single-session turn-tail snapshots on hit (`_redirect_partial_hit`), and sizes `PartialPrefixCache.max_blocks` to `Q27_PARTIAL_CACHE_FRAC=0.70` with demand-driven reclamation. Lifts `S=1..16` overall prefix-cache hit rate to **`66.0%`** (out of ~66.7% theoretical 3-turn max), pushing `S=16` to **`256 tok/s` (`DFly2-KV`) / `265 tok/s` (`MTP4`)** with `18–23×` lower p50 TTFT (`565–680 ms`). Pairs cleanly with `--kv-offloading-backend native --kv-offloading-size 64` for ECC host-RAM prefix caching.
- **Zero-KV-Cache `DFly2-KV` Drafter (`SPEC=dfly2`, `Q27_DFLY2_CKPT=<path>`, preferred default)**:
  - 3-layer block-parallel (`γ = 5`, `block_size = 6`) + sequential `AttentiveCorrection` drafter (`dfly2.py`, `dfly2_ops.cu`) reading target post-RoPE KV directly from Q27 layers `[47, 55, 63]` (**`0 B` draft KV**, zero draft prefill pass!).
  - Quantized offline via `packages/q27fuse/tools/quantize_dfly2.py` to `NVFP4-FP8` (`272.9 MB/GPU` TP4, NVFP4 MLPs on `mlp_fp4.cu`/`mlp_short.cu` + FP8 QPN8 projections on `fp8_lin.cu`/`fp8_short.cu`, `cos = 0.9990` / `logits cos = 0.99965` live vs BF16 reference across multi-page KV).
  - Incorporates merged Stage C `block_gate` (`hc_mega_proj`, `4736` cols) + merged `hc_out_proj` (`-15` kernels/step), **fused single-AR Stage C `(val, tok, hc_embed_norm(E(tok)))`** (`Q27_DFLY2_FUSE_EMB_AR=1`, `-4` TP4 AllReduces & `-12` kernels/step for `B≤8`), graph-pool AllReduce buffers (`0` non-IPC copies), FULL CUDA-graph capture per `(B_pad, K)` bucket (`Q27_SPEC_K="5@1,3@4,2@17"`), `draftscreen` top-1 screening, native `K = 5` (`tm = 6`) GDN verify (`gdn_verify.cu`), and zero-retrain compatibility across FP8, `TurboQuant K6V4`, `TS-QJL2(K6V4)`, and `K8V4` target KV caches.
- **Opt-In Zero-Calibration KV Cache Compression (default OFF — FP8 KV remains untouched default)**:
  - **`TurboQuant K6V4` (`Q27_K6V4=1`, recommended KV compression option)**: `336 B/tok` (`1.524×` denser layout → **`1,083.1K` live GPU KV**, **`+62.5%`** vs FP8 with exact `bs=4096` hybrid Mamba/Attention alignment) combining full `H_256` randomized Hadamard rotation, 6-bit sphere Lloyd-Max `K6` + 4-bit sphere Lloyd-Max `V4`, zero-SMEM warp-shuffle LUTs (`__shfl_sync`, 0 bytes register spill across all kernels in `attn_k6v4_mq.cu`), and default **Exact-FP8 V Sinks/Recent side-pool** (`Q27_K6V4_SINKS=64 Q27_K6V4_RECENT=256`). Delivers **`+37%–39%` faster 8K decode** at `C=8..16` (`1,876 tok/s` `DFly2 C=16`), `ΔNLL = +0.00174`, `|Δlogp| = 0.0079`, and **`36/36 (100%)` RULER** up to `80.6K` tokens.
  - **Tiered Two-Stage `TS-QJL2(K6V4)` (`Q27_TS_QJL2=1`, high-capacity tiered KV option)**: stores a compact `144 B/tok` Stage-1 index in GPU VRAM (`2-bit` QJL key + `2-bit` coarse V background → **`2,275.0K` live GPU KV**, **`3.41×`** FP8, `bs=6144` aligned), backed by a **Tier-1 GPU Hot-Page `K6V4` 3-Zone Generation-Pinned LRU Cache** (`Q27_TS_HOT_MB=256`) and a **Tier-2 Zero-Copy Mapped Pinned Host-RAM `K6V4` Mirror** (`cudaHostAllocMapped`). Uses Volta `HMMA.884` Tensor Cores for Stage-1 page scoring (`attn_ts_qjl2_mq.cu`, 0 bytes register spill, zero CPU sync, FULL CUDA-graph safe) with runtime `Q27_TS_TOP_FRAC` (`0.125` or `0.25`) to upgrade top pages to `K6V4`. Achieves **`+13%–18%` higher `C=16` decode throughput than FP8** (`1,528–1,597 tok/s`), `ΔNLL = +0.00402`, `|Δlogp| = 0.0131`, and **`36/36 (100%)` RULER** up to `80.6K` tokens.
  - **`K8V4` + Exact-FP8 Sinks/Recent (`Q27_K8V4=1`, conservative near-lossless option)**: `400 B/tok` (`1.28×` denser layout → **`907.2K` live GPU KV**, **`+36.1%`** vs FP8) storing exact FP8 E4M3FN `K8` + symmetric group-32 `INT4` `V4` (`attn_k8v4_mq.cu`, 0 bytes spill), achieving `ΔNLL = +0.00028`, `|Δlogp| = 0.0035`, `1,945 tok/s` `DFly2 C=16`, and **`36/36 (100%)` RULER**.

## Live KV Compression Sweep (`4× V100-SXM2-16GB`, `DFly2-KV`, `util=0.85`, `max_len=131K`, `8K` Decode)

| Config (`Qwen3.8-27B-NVFP4`, `DFly2-KV`) | GPU KV Pool | 8K Decode `C=1 / 4 / 8 / 16 / 32` | Cold TTFT `4K / 16K` | Paged-KV `ΔNLL` / `\|Δlogp\|` / Non-Argmax | RULER `20K / 40K / 80K` |
|---|---:|---:|---:|---:|---:|
| `FP8 KV` Baseline (`1.00×`, default) | `666.6K` | `208 / 651 / 1,101 / 1,349 / 1,321 tok/s` | `856 / 3,411 ms` | `+0.00000 / 0.0000 / 0.16%` | `12 / 12 / 12` (`100%`) |
| **`TurboQuant K6V4`** (`+ S/R 64/256`) | **`1,083.1K` (`1.625×`)** | **`191 / 615 / 1,511 / 1,876 / 1,658 tok/s`** | **`848`** `/ 4,122 ms` | **`+0.00174 / 0.0079 / 0.85%`** | **`12 / 12 / 12` (`100%`)** |
| **`TS-QJL2(K6V4)`** (`top_frac=0.125`) | **`2,275.0K` (`3.41×`)** | **`199 / 588 / 1,026 / 1,528 / 1,282 tok/s`** | `866 / 4,306 ms` | **`+0.00403 / 0.0131 / 1.20%`** | **`12 / 12 / 12` (`100%`)** |
| **`TS-QJL2(K6V4)`** (`top_frac=0.25`) | **`2,275.0K` (`3.41×`)** | **`200 / 595 / 1,036 / 1,597 / 1,233 tok/s`** | `872 / 4,328 ms` | **`+0.00402 / 0.0131 / 1.17%`** | **`12 / 12 / 12` (`100%`)** |
| **`K8V4`** (`+ S/R 64/256`) | **`907.2K` (`1.36×`)** | **`191 / 630 / 1,521 / 1,945 / 1,736 tok/s`** | **`845`** `/ 4,114 ms` | **`+0.00028 / 0.0035 / 0.42%`** | **`12 / 12 / 12` (`100%`)** |

## v0.2.1 Concurrent Quality & Native 64 GiB CPU Offload Validation (`C=8` Reasoning / `C=3–4` Long-Ctx & Agentic, `util=0.84`, `max_len=131K`)

| Config (`Qwen3.8-27B-NVFP4`, `v0.2.1`) | GPU KV (+ Native Offload) | Decode `C=1 / 8 / 16` | Warm `8K / 32K` TTFT | GPQA (`C=8`, 120Q) | AIME 25/26 (`C=8`, 60Q) | RULER `32K/64K/96K` (`C=3`) | Extended Suite (`LCB / LB2 / Pi / Aider`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `MTP4 + FP8-KV` Baseline | `644K` + `64 GiB` | `261.8 / 885.3 / 1,397.2` | `~150 / ~300 ms` | `56.67%` | `63.33%` | `100.0%` (`18/18`) | `66.7% / 56.3% / 90% / 95%` |
| **`MTP4 + K8V4`** *(speed champion)* | **`876K` (`+36%`) + `64 GiB`** | **`264.8 / 851.3 / 1,444.1`** | **`145.6 / 279.3 ms`** | **`60.00%`** | **`65.00%`** | **`100.0%` (`18/18`)** | Exact FP8 K8 (`ΔNLL=+0.00028`) |
| **`MTP4 + TurboQuant K6V4`** *(balanced champion)* | **`1,045K` (`+62%`) + `64 GiB`** | `235.2 / 772.4 / 1,358.3` | `185.3 / 326.0 ms` | **`60.83%`** | **`71.67%`** | **`100.0%` (`18/18`)** | **`68.8% / 62.5% / 80% / 90%`** *(7-bench avg `76.25%`)* |
| **`DFly2-KV + TurboQuant K6V4`** *(0-KV drafter)* | **`1,087K` (`+69%`) + `64 GiB`** | `189.1 / 610.5 / 981.1` | `185.4 / 302.2 ms` | **`61.67%`** | **`65.00%`** | **`100.0%` (`18/18`)** | Zero draft KV, `4,176 tok/s` cold `8K` |
| **`MTP4 + TS-QJL2(K6V4)`** (`top_frac=0.125`) | **`2,205K` (`3.42×`) + Host `K6V4`** | **`246.7 / 874.6 / 1,483.9`** | **`125.8 / 295.5 ms`** | `54.17%` | `60.00%` | **`100.0%` (`18/18`)** | Highest `C=16` throughput & `3.42×` GPU KV |

## Cross-Framework Benchmarks (`4× V100-SXM2-16GB`, `8K–32K` Mixed KV, `1Cat-vLLM v1.5.4`)

| Framework / Mode | Agentic `8K–32K` (`S=1 / 8 / 12 / 16` Out @ Interactivity) | Cold Prefill (`1×128 / 4×128 / 1×8K / 1×16K / 1×32K`) | `8K–32K` Steady Decode (`C=1 / 8 / 12 / 16`) | Served KV (`32K` Max Seq) | Quality vs Exact NVFP4 (`24.6K` real docs) |
|---|---:|---:|---:|---:|---|
| `llama.cpp` (`UD-Q4_K_XL`, `TP4`, `q8_0`) | `39 @ 56 / 51 @ 13 / 52 @ 9 / 52 @ 7` | `402 / 477 / 1,768 / 1,877 / 1,834 tok/s` | `55 / 139 / 154 / 167 tok/s` | `524K` *(target-only)* | Size-matched GGUF |
| Stock `1Cat-vLLM v1.5.4` (`NVFP4`, `MTP4`) | `131 @ 236 / 210 @ 62 / 110 @ 11 / 110 @ 8` | `1,153 / 2,259 / 3,929 / 3,923 / 3,755 tok/s` | `251 / 1,043 / 1,137 / 812 tok/s` | `539K` (`16.5× 32K`) | Exact NVFP4 (`96.82%` top-1, `KLD=0.0485` vs BF16) |
| **`Honeycomb` Exact + `DFly2-KV` (On-Policy, 0-KV)** | `132 @ 237 / 238 @ 72 / 248 @ 55 / 256 @ 44` | **`2,264 / 3,510 / 4,913 / 4,760 / 4,566 tok/s`** | `224 / 1,071 / 1,181 / 1,278 tok/s` | **`629K`** (`+17%` vs Stock, `~33K` avg/user @ `S=16`) | 100% exact verify (`NVFP4-FP8`, `273 MB/GPU`, `0 B` draft KV, `66.0%` hit) |
| **`Honeycomb` Exact (`MTP4`, shortpf + APC fix)** | **`145 @ 253 / 241 @ 74 / 251 @ 57 / 265 @ 45`** | `1,534 / 2,599 / 4,769 / 4,642 / 4,469 tok/s` | **`271 / 1,155 / 1,250 / 1,742 tok/s`** | `603K` (`MTP4`) / **`778K`** *(Target-Only)* | 100% greedy exact vs NVFP4 (`66.0%` APC hit) |
| **`Honeycomb` + `H_32`\* (1-bit plane, zero-sync)** | *(exact `<1K`)* | *(exact `<1K`)* / **`5,166 / 5,051 / 4,817 tok/s`** (`1.31×`) | *(same as Exact)* | `567K` (`+5%`) | `ΔNLL = +0.0158`, `KLD = 0.1125` |

> Note: `DFly2-KV` results above use the **On-Policy checkpoint (`step 956`, `2.0B` tokens)** with fused single-AR Stage C token+embed exchange and `0` non-IPC AllReduce copies. Combined with `q27fuse.apc`, `DFly2-KV` reaches **`97–99%` of `MTP4` across `S=8..16`** (`238 / 248 / 256` tok/s) with **lower p50 TTFT** (`362 / 476 / 565 ms`), sets Exact cold-prefill records across all 8 regimes (`1.55–1.96×` short prefill vs Stock `1Cat`), adds `+25.3K` Exact served KV, and pairs zero-retrain with `TurboQuant K6V4` (`1.08M` GPU KV) and `TS-QJL2(K6V4)` (`2.28M` GPU KV).

![Qwen3.8-27B cross-framework performance card](assets/qwen3_27b_performance.png)

![Volta sm_70 aggregate rooflines for Qwen3.8-27B](assets/qwen3_27b_rooflines.png)

## Configuration Reference

| Env Var | Default | Description |
|---|---|---|
| `Q27_FUSE` | `0` | Master switch (`1` enables the plugin; `0` leaves `1Cat-vLLM` untouched). |
| `Q27_ARN` | `1` | Unified TP4 all-reduce + Gemma norm (`arn.cu`, `M = 65..4608`); `0` falls back to 1Cat. |
| `Q27_APC_FIX` | `1` | Hybrid `PartialPrefixCache` fix (`apc.py`: pure-LRU, turn-tail consume-on-hit, demand reclaim, `decode_ckpt=off`); `0` disables. |
| `Q27_PARTIAL_CACHE_FRAC` | `0.70` | Fraction of KV pool reserved for `PartialPrefixCache.max_blocks` (up from `0.40`). |
| `Q27_DECODE_CKPT` | `0` | Keep 1Cat's 6-block/req Mamba decode-checkpoint double-buffer (`1` restores default). |
| `Q27_SPEC_K` | `""` | Adaptive draft lengths by concurrency (`5@1,3@4,2@17` for `DFly2-KV`; `4@1,3@9,1@16,2@17,1@22` for `MTP4`). |
| `Q27_DFLY2_CKPT` | `""` | Preferred zero-KV `DFly2-KV` drafter directory or `.safetensors` (`NVFP4-FP8`, `FP8`, or `BF16`; requires `num_speculative_tokens=5`). |
| `Q27_DFLY2_HEAD` | `auto` | DFly2-KV Stage C top-1 head (`auto` uses `draftscreen` when enabled; `exact` forces `HeadCopy.top1`). |
| `Q27_DFLY2_FUSE_EMB_AR` | `1` | Fused single-AR Stage C `(val, tok, hc_embed_norm(E(tok)))` exchange (`B≤8`); `0` disables. |
| `Q27_SPF` | `1` | Exact short/agentic W4/W8 GEMMs (`mlp_short.cu`, `fp8_short.cu`); `0` disables. |
| `Q27_DS` | `1` | Rotated 1-bit draft screen (`draft_screen.cu`); `0` falls back to stock/exact draft head. |
| `Q27_PF_PK` | `0` | Opt-in packed `H_32` long-prefill MLP (`1`, plus optional `Q27_PF_H32_PLANE=weights/qwen3-27b/h32_planes` for 1-bit BF16 plane; unset uses zero-plane). |
| `Q27_K6V4` | `0` | Opt-in zero-calibration `TurboQuant K6V4` paged KV cache (`336 B/tok`, `1.625×` live GPU KV, `H_256` Hadamard + 6b/4b Lloyd-Max). |
| `Q27_K6V4_SINKS` | `64` | Exact-FP8 V side-pool sink token budget for `K6V4` (`0` disables). |
| `Q27_K6V4_RECENT` | `256` | Exact-FP8 V side-pool recent window budget for `K6V4` (`0` disables). |
| `Q27_TS_QJL2` | `0` | Opt-in Tiered Two-Stage `QJL2(K6V4)` KV cache (`144 B/tok` VRAM index, `3.41×` live GPU KV + GPU Hot-Page LRU + mapped Host-RAM `K6V4` mirror). |
| `Q27_TS_TOP_FRAC` | `0.125` | Runtime fraction of cold 16-token pages upgraded to `K6V4` in Stage-2 (`0.125` or `0.25`). |
| `Q27_TS_HOT_MB` | `256` | Tier-1 GPU Hot-Page `K6V4` LRU cache budget per TP rank (MiB). |
| `Q27_TS_SINKS` | `64` | Pinned Tier-1 Sink token budget for `TS-QJL2`. |
| `Q27_TS_RECENT` | `256` | Pinned Tier-1 Recent window budget for `TS-QJL2`. |
| `Q27_K8V4` | `0` | Opt-in zero-calibration `K8V4` paged KV cache (`400 B/tok`, `+36%` live GPU KV, fastest `C1/C16` decode; works with `MTP4`, `DFly2-KV`, and native CPU KV offload). |
| `Q27_K8V4_H32` | `0` | Opt-in `H_32` Walsh–Hadamard V rotation for `K8V4` (`0` recommended on Q27). |
| `Q27_K8V4_SINKS` | `64` | Exact-FP8 V side-pool sink token budget for `K8V4` (`0` disables). |
| `Q27_K8V4_RECENT` | `256` | Exact-FP8 V side-pool recent window budget for `K8V4` (`0` disables). |
| `Q27_FUSE_BUILD` | `~/.cache/q27fuse/build` | Directory prefix for compiled CUDA extensions. |

Prebuilt LFS artifacts live under [`weights/qwen3-27b/`](../weights/qwen3-27b/) (`h32_planes/h32_planes_r{0..3}.safetensors`), and the trained `DFly2-KV` drafter (root BF16 `model.safetensors`, quantized `nvfp4_fp8/model.safetensors`) is hosted at [`shisuiki/Qwen3.8-27B-GLA-g4-DFly2`](https://huggingface.co/shisuiki/Qwen3.8-27B-GLA-g4-DFly2) (on-policy rollout corpus: [`hedgedhog/Qwen3.8-27B-OnPolicy-Targeted-250M`](https://huggingface.co/datasets/hedgedhog/Qwen3.8-27B-OnPolicy-Targeted-250M)). Launch helper: [`packages/q27fuse/tools/serve_q27.sh`](../packages/q27fuse/tools/serve_q27.sh).
