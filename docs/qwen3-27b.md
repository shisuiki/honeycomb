# Qwen3.8-27B-NVFP4 on 4× Tesla V100-SXM2 (`q27fuse`)

`packages/q27fuse` is a `vllm.general_plugins` package for serving **Qwen3.8-27B-NVFP4** (`48` Gated DeltaNet layers + `16` full-attention layers, `56` NVFP4 MLPs + `8` FP8 MLPs) on 4× Tesla V100-SXM2-16GB (`TP=4`, `sm_70`, recommended `1053 MHz` HBM2 per [v100-ops.md](v100-ops.md)) running unmodified `1Cat-vLLM v1.6.0` (backward-compatible with `v1.5.5b`).

## Overview

- **Single-Copy `HMMA.884` Decode & Speculative Verify (`Q27_FUSE=1`)**:
  - Single `HMMA.884`-aligned NVFP4 MLP layout (`mlp_fp4.cu`), single-pass QPN8 FP8 projections (`fp8_lin.cu`, `fp8_gdn_in.cu`), and a single-copy FP8 LM head with fused top-1 (`fp8_head.cu`).
  - Fused GDN decode & deferred-commit verify (`gdn_core.cu`, `gdn_verify.cu`, `gdn_decode.cu`) and split-KV FP8 verify attention (`attn_mq.cu`, `attn_dec.cu`), plus step-tail fusions (`tail_ops.cu`, `tail_mamba.py`) and batch-adaptive speculation `Q27_SPEC_K` (`5@1,3@4,2@17`).
- **Zero-KV-Cache `DFly2-KV` V2 Drafter (`SPEC=dfly2`, `Q27_DFLY2_CKPT=<path>`, default)**:
  - 3-layer block-parallel (`γ = 5`, `block_size = 6`) + sequential `AttentiveCorrection` drafter (`dfly2.py`, `dfly2_ops.cu`, `dfly2_w4.cu`, `tp4_dp.cu`) reading target post-RoPE KV directly from Q27 layers `[47, 55, 63]` (**`0 B` draft KV**, zero draft prefill pass).
  - **Zero-Spill V2 Kernel Suite (`Q27_DFLY2_W4=1`, `Q27_DP=1`, default ON)**:
    - Online `W4-g32` (`INT4` group-32) quantization of `DFly2-KV` draft projections (`dfly2_w4.cu`, `w4_g32_gemm.cuh`, `0` bytes register spills), cutting draft weight bandwidth by `2×` and reclaiming `+6–8K` extra GPU KV tokens while lifting `overall_tau` (`2.436`). Target model verification remains 100% exact.
    - **TP4 Sentinel DirectPush (`tp4_dp.cu`, `tp4_dp.cuh`, `dp.py`)**: fused GEMM epilogue pushing partial sums directly over NVLink P2P with NaN-sentinel completion and fused receive+RMSNorm/residual (`recv_rmsnorm_res`), applied to `DFly2-KV` Stage A, Stage C, and high-batch Stage B (`N6 > 64`, eliminating the `B ≥ 12` concurrency cliff and adding `+6.7%` FP8 / `+11.4%` K6V4 at `C=16`).
    - **Hoisted Stage C `W_mega_h`**, **1×-payload Stage C fused token+embed exchange** (`Q27_DFLY2_FUSE_EMB_AR=1`, eliminating extra TP4 AllReduces), merged `hc_out_proj`, rotated 1-bit `draftscreen` top-1 head (`draft_screen.cu`, 40 MB/rank, reusing the unified QPN8 target LM head), graph-pool AllReduce buffers (`0` non-IPC copies), FULL CUDA-graph capture per `(B_pad, K)` bucket, native `K = 5` (`tm = 6`) GDN verify (`gdn_verify.cu`), and zero-retrain compatibility across FP8, `TurboQuant K6V4`, `TS-QJL2(K6V4)`, and `K8V4` target KV caches.
- **Unified Exact Prefill (`Q27_ARN=1`, `Q27_SPF=1`, default ON)**:
  - Unified CUDA-graph-safe TP4 reduce-scatter + Gemma norm (`arn.cu`, single `45 MiB/rank` IPC pool, `M = 65..4608`, delegating eager `128..1024` sharded-residual prefills to `1Cat`'s zero-VRAM tiled ARN), direct-register short-M W4/W8 GEMMs (`mlp_short.cu`, `fp8_short.cu`), and microbench-tuned cuBLAS `algo 6` FP8 prefill cutovers (`pf_gemm.cu`).
- **Opt-In Packed Long Prefill (`Q27_PF_PK=1`)**:
  - Online `H_32` Walsh–Hadamard rotation + `INT4 (1, 256)` 3-for-2 mantissa packing + `INT7` activations (`pk_h32.cu`), with optional BF16-guided 1-bit selection plane (`Q27_PF_H32_PLANE`) and a zero-sync device-gated `mod 2^32` Freivalds checksum guard.
- **Hybrid Prefix-Cache Manager (`Q27_APC_FIX=1`, default ON)** (`apc.py`):
  - Pure-LRU eviction, single-session turn-tail consume-on-hit (`_redirect_partial_hit`), deduplicated interior turn boundaries in `partial_prefix_stops`, `Q27_PARTIAL_CACHE_FRAC=0.70` with demand-driven reclamation, and compact Mamba state allocation (`Q27_DECODE_CKPT=0`). Sustains **`253.6 tok/s` (`44.8 t/s/u`, `640 ms` p50 TTFT)** at `S=16` on `v1.6.0` (`2.47×–2.68×` stock `1Cat-vLLM` throughput and **`21.6×–25.0×` lower p50 TTFT**). Pairs cleanly with `--kv-offloading-backend native --kv-offloading-size 64` for ECC host-RAM prefix caching.
- **Opt-In Zero-Calibration KV Cache Compression (default OFF — FP8 KV remains untouched default)**:
  - **`TurboQuant K6V4` (`Q27_K6V4=1`, recommended KV compression option)**: `336 B/tok` (`1.524×` denser layout → **`965.0K` @ `32K` (`v1.6.0`) / `1,083.1K` @ `131K` live GPU KV**) combining full `H_256` randomized Hadamard rotation, 6-bit sphere Lloyd-Max `K6` + 4-bit sphere Lloyd-Max `V4`, zero-SMEM warp-shuffle LUTs (`__shfl_sync`, `0` bytes spill in `attn_k6v4_mq.cu`), and default **Exact-FP8 V Sinks/Recent side-pool** (`Q27_K6V4_SINKS=64 Q27_K6V4_RECENT=256`). Delivers **`236.7 tok/s`** `S=16` agentic (`93.3%` of FP8, `616 ms` TTFT), **`1,087.7 tok/s`** `C=16` and **`993.0 tok/s`** `C=32` `20K` mixed decode, `ΔNLL = +0.00174`, `|Δlogp| = 0.0079`, and **`36/36 (100%)` RULER** up to `80.6K` tokens.
  - **Tiered Two-Stage `TS-QJL2` + Unified Host-Slab (`Q27_TS_QJL2=1`, high-capacity tiered KV option)**: stores a compact `144 B/tok` Stage-1 index in GPU VRAM (`2-bit` QJL key + `2-bit` coarse V background → **`1,589.2K` @ `32K` (`2.39×` stock) / `2,275.0K` @ `131K` (`3.41×` FP8)** live GPU KV), backed by a **Tier-1 GPU Hot-Page `K6V4` 3-Zone Generation-Pinned LRU Cache** (`Q27_TS_HOT_MB=512` default) and a **single zero-duplication Tier-2 Mapped Pinned Host-RAM Slab** (`cudaHostAllocMapped`: compact `k6v4` `336 B/tok` or raw unrotated group-32 `int8` / `fp16` `576–1,024 B/tok`) with decoupled 5-lever Stage-2b selective precision recovery (`Q27_TS_REFINE=off|v|kv`, `Q27_TS_HOST_KV=k6v4|int8|fp16`, `Q27_TS_REFINE_EPS`, `Q27_TS_REFINE_MAX_K`, `0` bytes spill, FULL CUDA-graph safe, `36/36` RULER @ `80.6K`).
  - **`K8V4` + Exact-FP8 Sinks/Recent (`Q27_K8V4=1`, conservative near-lossless option)**: `400 B/tok` (`1.28×` denser layout → **`907.2K` live GPU KV**, **`+36.1%`** vs FP8) storing exact FP8 E4M3FN `K8` + symmetric group-32 `INT4` `V4` (`attn_k8v4_mq.cu`, `0` bytes spill), achieving `ΔNLL = +0.00028`, `|Δlogp| = 0.0035`, `1,945 tok/s` `8K` `C=16` decode, and **`36/36 (100%)` RULER**.

## Benchmarks (`4× V100-SXM2-16GB`, `1053 MHz` HBM2, `8K–32K` Mixed KV, `1Cat-vLLM v1.6.0`)

Honeycomb entries below run `1Cat-vLLM v1.6.0` on Group A (`4× V100-SXM2-16GB`, `1053 MHz` HBM2 `NDIV=78`, ECC off, `250/228/242/233 W` bin-matched power limits, `util=0.88`, `max_len=32768`, `max_seqs=32`, `Q27_SPEC_K="5@1,3@4,2@17"`, `TS_TOP_FRAC=0.125`, `TS_HOT_MB=256`); stock `1Cat-vLLM` reference baselines run `v1.5.5b` on the same `1053 MHz` clock profile. Unified Host-Slab `TS-QJL2` (`int8+kv` / `fp16+kv`) runs were measured prior to enabling 4-channel BIOS DRAM interleaving (`24.5 GB/s` 1-ch host DRAM cap):

| Engine / Mode (`1053 MHz` HBM2) | `tau` | Agentic `8K–32K` (`S=1 / 4 / 8 / 16` Out @ p50 t/s/u) | Cold Prefill (`1×4K / 1×8K / 1×16K / 1×32K`) | `8K–32K` Steady Decode (`C=1 / 4 / 8 / 16 / 32`) | Served KV (`32K` Max Seq) | Notes |
|---|---:|---:|---:|---:|---:|---|
| Stock `1Cat-vLLM v1.5.5b` (`INT8` KV) | `3.25` | `135.5 @ 265 / 189.2 @ 115 / 208.9 @ 71 / 102.7 @ 7.9` | `4,259 / 4,131 / 4,026 / 3,854 tok/s` | `280.6 / 776.5 / 1,082.7 / 805.5 / OOM` | `655.4K` (`20.0×`) | Stock baseline (`S=16` p50 TTFT `13.8s`) |
| Stock `1Cat-vLLM v1.5.5b` (`FP8` KV) | `3.27` | `150.4 @ 307 / 190.3 @ 116 / 205.7 @ 66 / 94.5 @ 7.0` | `4,259 / 4,132 / 4,022 / 3,854 tok/s` | `266.7 / 867.3 /` **`1,103.1`** `/ 835.5 / OOM` | `665.8K` (`20.3×`) | Stock baseline (`S=16` p50 TTFT `16.0s`) |
| **`Honeycomb v1.6.0` `FP8` + `DFly2-KV`** | **`2.51`** | **`153.4 @ 286 / 213.2 @ 138 / 234.9 @ 81 / 253.6 @ 45`** | **`4,620 / 4,791 / 4,655 / 4,478 tok/s`** | `241.9 / 737.7 / 1,061.7 /` **`1,200.1`** `/ OOM` | **`700.0K`** (`21.4×`) | **`2.47×–2.68×`** stock `S=16` (`640 ms` TTFT), **`+16%`** `1×32K` prefill, **`+44%–49%`** `C=16` |
| **`Honeycomb v1.6.0` `TurboQuant K6V4`** | `2.31` | `139.6 @ 275 / 196.9 @ 119 / 226.2 @ 81 /` **`236.7 @ 39`** | `4,231 / 4,101 / 4,022 / 3,902 tok/s` | `239.1 /` **`789.9`** `/ 924.8 / 1,087.7 /` **`993.0`** | **`965.0K`** (`29.5×`) | **`1.45×`** KV (`1.63×` @ `131K`), **`93.3%`** of FP8 `S=16` (`616 ms` TTFT), **fits `C=32` (`993 tok/s`)** |
| **`Honeycomb v1.6.0` `TS-QJL2 (K6V4)`** | `2.32` | `120.4 @ 207 / 147.9 @ 81 / 156.5 @ 43 / 162.2 @ 23` | `4,502 / 4,299 / 4,072 / 3,769 tok/s` | `181.1 / 393.6 / 524.9 / 426.6 / 426.6` | **`1,589.2K`** (`48.5×`) | **`2.39×`** stock KV @ `32K` (`3.41×` / `2.28M` @ `131K`), `36/36` RULER @ `80K` |
| **`Honeycomb v1.6.0` `TS-QJL2 (INT8 KV)`** | `2.36` | `87.9 @ 133 / 122.5 @ 58 / 129.1 @ 29 / 131.9 @ 16` | `4,395 / 4,112 / 3,932 / 3,608 tok/s` | `121.0 / 319.3 / 358.7 / 309.3 / 361.8` | **`1,583.8K`** (`48.3×`) | Unified group-32 INT8 Host-Slab (`0 B` extra GPU VRAM), lifts `tau` (`2.31 → 2.36`) |
| **`Honeycomb v1.6.0` `TS-QJL2 (FP16 KV)`** | `2.34` | `76.8 @ 110 / 115.5 @ 57 / 103.6 @ 27 / 103.2 @ 10` | `4,343 / 4,114 / 3,848 / 3,534 tok/s` | `121.6 / 278.7 / 311.0 / 230.3 / 291.3` | **`1,583.8K`** (`48.3×`) | Full FP16 K+V selective Host-Slab recovery (pre-interleave `24.5 GB/s` DRAM cap) |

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

![Qwen3.8-27B cross-framework performance card](assets/qwen3_27b_performance.png)

![Volta sm_70 aggregate rooflines for Qwen3.8-27B](assets/qwen3_27b_rooflines.png)

## Configuration Reference

| Env Var | Default | Description |
|---|---|---|
| `Q27_FUSE` | `0` | Master switch (`1` enables the plugin; `0` leaves `1Cat-vLLM` untouched). |
| `Q27_DP` | `1` | TP4 sentinel DirectPush (`tp4_dp.cu`) for `DFly2-KV` Stage A, Stage C, and high-batch Stage B (`N6 > 64`). |
| `Q27_DFLY2_W4` | `1` | Online `W4-g32` (`INT4` group-32) draft projection kernels (`dfly2_w4.cu`, `0` spills) for `DFly2-KV`. |
| `Q27_ARN` | `1` | Unified TP4 all-reduce + Gemma norm (`arn.cu`, `M = 65..4608`); `0` falls back to 1Cat. |
| `Q27_APC_FIX` | `1` | Hybrid `PartialPrefixCache` manager (`apc.py`: pure-LRU, turn-tail consume-on-hit, demand reclaim, `decode_ckpt=off`); `0` disables. |
| `Q27_PARTIAL_CACHE_FRAC` | `0.70` | Fraction of KV pool reserved for `PartialPrefixCache.max_blocks`. |
| `Q27_DECODE_CKPT` | `0` | Per-request Mamba decode-checkpoint double-buffer (`0` frees `6` blocks/req for prefix caching). |
| `Q27_SPEC_K` | `""` | Adaptive draft lengths by concurrency (recommended: `5@1,3@4,2@17`). |
| `Q27_DFLY2_CKPT` | `""` | Zero-KV `DFly2-KV` drafter directory or `.safetensors` (`NVFP4-FP8`, `FP8`, or `BF16`; requires `num_speculative_tokens=5`). |
| `Q27_DFLY2_HEAD` | `auto` | DFly2-KV Stage C top-1 head (`auto` uses `draftscreen` when enabled; `exact` forces `HeadCopy.top1`). |
| `Q27_DFLY2_FUSE_EMB_AR` | `1` | Fused 1×-payload Stage C `(val, tok, hc_embed_norm(E(tok)))` exchange; `0` disables. |
| `Q27_SPF` | `1` | Exact short/agentic W4/W8 GEMMs (`mlp_short.cu`, `fp8_short.cu`); `0` disables. |
| `Q27_DS` | `1` | Rotated 1-bit draft screen (`draft_screen.cu`); `0` uses exact draft head. |
| `Q27_PF_PK` | `0` | Opt-in packed `H_32` long-prefill MLP (`1`, plus optional `Q27_PF_H32_PLANE=weights/qwen3-27b/h32_planes` for 1-bit BF16 plane; unset uses zero-plane). |
| `Q27_K6V4` | `0` | Opt-in zero-calibration `TurboQuant K6V4` paged KV cache (`336 B/tok`, `1.625×` live GPU KV, `H_256` Hadamard + 6b/4b Lloyd-Max). |
| `Q27_K6V4_SINKS` | `64` | Exact-FP8 V side-pool sink token budget for `K6V4` (`0` disables). |
| `Q27_K6V4_RECENT` | `256` | Exact-FP8 V side-pool recent window budget for `K6V4` (`0` disables). |
| `Q27_TS_QJL2` | `0` | Opt-in Tiered Two-Stage `QJL2` KV cache (`144 B/tok` VRAM index, `2.39×–3.41×` live GPU KV + GPU Hot-Page LRU + unified Host-Slab). |
| `Q27_TS_TOP_FRAC` | `0.125` | Runtime fraction of cold 16-token pages upgraded to `K6V4` in Stage-2 (`0.125` or `0.25`). |
| `Q27_TS_HOT_MB` | `512` | Tier-1 GPU Hot-Page `K6V4` LRU cache budget per TP rank (MiB). |
| `Q27_TS_HOST_KV` | `k6v4` | Unified Tier-2 Host-Slab precision (`k6v4`, `int8`, `i8f16`, `f16i8`, `fp16`; or per-side `Q27_TS_HOST_K` / `Q27_TS_HOST_V`). |
| `Q27_TS_REFINE` | `off` | Selective Stage-2b Host-UVA precision recovery mode (`off`, `v`, or `kv`; `0 B` extra GPU VRAM). |
| `Q27_TS_REFINE_EPS` | `0.001` | Minimum attention-mass sieve threshold for Stage-2b refinement (`Q27_TS_REFINE_MAX_K=256` token cap). |
| `Q27_TS_SINKS` | `64` | Pinned Tier-1 Sink token budget for `TS-QJL2`. |
| `Q27_TS_RECENT` | `256` | Pinned Tier-1 Recent window budget for `TS-QJL2`. |
| `Q27_K8V4` | `0` | Opt-in zero-calibration `K8V4` paged KV cache (`400 B/tok`, `+36%` live GPU KV, fastest `C1/C16` decode; works with `MTP4`, `DFly2-KV`, and native CPU KV offload). |
| `Q27_K8V4_H32` | `0` | Opt-in `H_32` Walsh–Hadamard V rotation for `K8V4` (`0` recommended on Q27). |
| `Q27_K8V4_SINKS` | `64` | Exact-FP8 V side-pool sink token budget for `K8V4` (`0` disables). |
| `Q27_K8V4_RECENT` | `256` | Exact-FP8 V side-pool recent window budget for `K8V4` (`0` disables). |
| `Q27_FUSE_BUILD` | `~/.cache/q27fuse/build` | Directory prefix for compiled CUDA extensions. |

Prebuilt LFS artifacts live under [`weights/qwen3-27b/`](../weights/qwen3-27b/) (`h32_planes/h32_planes_r{0..3}.safetensors`), and the trained `DFly2-KV` drafter (root BF16 `model.safetensors`, quantized `nvfp4_fp8/model.safetensors`) is hosted at [`shisuiki/Qwen3.8-27B-DFly2`](https://huggingface.co/shisuiki/Qwen3.8-27B-DFly2) (on-policy rollout corpus: [`shisuiki/Qwen3.8-27B-OnPolicy-Targeted-250M`](https://huggingface.co/datasets/shisuiki/Qwen3.8-27B-OnPolicy-Targeted-250M)). Launch helper: [`packages/q27fuse/tools/serve_q27.sh`](../packages/q27fuse/tools/serve_q27.sh).
