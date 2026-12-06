# Inkling-2-Mini on 4× Tesla V100-SXM2 (`inkling_v100`)

`packages/inkling-v100` is a `vllm.general_plugins` package for serving **`thinkingmachines/Inkling-2-Mini`** (`24` physical / `48` logical looped layers, 128-expert top-8 MoE with native NVFP4 `L0–19` and MXFP8 `L20–23`, 20 local SWA-1024 + 4 global sheared relative-bias attention layers, `W=4` short convolutions, FP32 AttnRes, and zero-KV **DFly2-KV** V2 7-token speculative drafting) on 4× Tesla V100-SXM2-16GB (`TP=4/EP=4`, `sm_70`, recommended `1053 MHz` HBM2 per [v100-ops.md](v100-ops.md)) running unmodified `1Cat-vLLM v1.6.0` (backward-compatible with `v1.5.5b`).

## Overview

- **18 Zero-Spill `sm_70` CUDA Extensions**:
  - `ep4_moe_fused.cu` (1-launch persistent 80-CTA × 1024-thread `M≤8` EP4 NVFP4 MoE, 64 regs / 0 spills / occupancy 1, `1.7×–5.6×` faster than 4-launch), `nvfp4_prefill_moe.cu` (`BM=8/16/32/64` for `M>8`, `chunk_cap=4096`, exact native NVFP4 with fused softcapped SiTU), `mlp_mxfp8_moe.cu` (exact in-place E8M0 MXFP8 MoE).
  - `fp8_dense.cu` (per-channel `absmax` E4M3FN QPN8 dense attention projections with **fused single-launch `fp8_qpn8_linear_qkv3`** across all 48 attention visits/step, saving `~30 µs` per projection / `-1.45 ms/step`, plus FP32-output `lm_head`; `INKLING_FP8_DENSE_PATH=auto` quantizes `qkvr` and `wo_ud` online at load with zero extra disk artifacts while `INKLING_FP8_TIERS=attn` keeps target `lm_head` exact FP16).
  - `attn_rel_pf_wmma.cu` (3-head-shared WMMA prefill with on-the-fly Tensor-Core `R @ rel_proj`, eliminating `rel_logits` VRAM and accelerating short/local prefill `1.34×–1.47×`), `attn_rel_pf.cu` (`2×8` `HMMA.884` sheared relative-bias prefill fallback), `attn_rel_dec2.cu` (short-SASS 1-launch fused `kv_conv_prologue + decode_attention`, `3.5×–5.7×` faster on local `C=1`, active `C≤8` local / `C≤1` global), `attn_rel_dec.cu` (high-`C` split-KV FP8/FP16 decode/verify, **94% HBM2 peak**).
  - Zero-spill opt-in compressed global-KV attention extensions: `attn_rel_k6v4.cu` (`TurboQuant K6V4` + Exact-FP8 Sinks/Recent + WMMA prefill + DFly2 ctx attn), `attn_rel_ts_qjl2.cu` (Tiered Two-Stage `QJL2(K6V4)` with `HMMA.884` Stage-1 scorer, 3-Zone Generation-Pinned Hot-Page LRU, mapped Host-RAM `K6V4` mirror, WMMA prefill, and DFly2 ctx attn), and `attn_rel_k8v4.cu` (`K8V4` + `H_32` V rotation + Exact-FP8 Sinks/Recent + WMMA prefill + DFly2 ctx attn).
  - `ep4_route.cu` (fused top-8 gate + EP4 grouping for `M>8`), `loop_blend.cu` (1-launch cooperative blend for `S*T≤8` + zero-copy strided `chunk=2048` multi-token for `S*T>8`), `all_reduce_conv_mix.cu` (**NaN-sentinel** 1-shot NVLink P2P AllReduce eliminating epoch synchronization + `W=4` conv + FP32 AttnRes + RMSNorm).
  - **`DFly2-KV` V2 Drafter Extensions (`dfly2_w4.cu`, `tp4_dp.cu`, `dfly2_screen.cu`, `dfly2_ops.cu`)**: zero-spill `W4-g32` draft projections (`2.0×–3.25×` faster than FP16), TP4 sentinel DirectPush (`w4_dp + recv_rmsnorm_res` and `w4_hc_dp + recv_add_slot_residual`), **rotated 1-bit `9 × H_256` Hadamard Stage C draft screen** (`dfly2_screen.cu`, exact W4 top-32 rerank, `100%` top-1 match, **`4.67×`** faster at `B=8`), and fused `stage_b_qkrv_prep_rel` / `stage_c_qkrv_silu_rel` (`20 µs → 8.0 µs`).
  - **Long-Prefill Fast Path**: 2-pass FP32 `attn_res`, zero-copy strided `chunk=2048` `loop_blend`, `chunk_cap=4096` MoE, and fused `fp8_qpn8_linear_qkv3` deliver **`10,071 / 10,137 / 10,024 / 9,504 tok/s`** at `1×4K / 1×8K / 1×16K / 1×32K` on `1Cat-vLLM v1.6.0` (beating stock `1Cat` across all four long-context lengths) while keeping full FP32 AttnRes precision.
- **Lossless `7.6×–16.7×` KV Capacity + Prefix Caching (`RingConv` + `RingAPC`)**:
  - Under `INKLING_RING_CONV=auto` (default), replaces 6 paged conv KV groups with a fixed 16-slot per-request FP16 ring buffer (`247.5 MiB/GPU`), yielding **`375.6K` Exact FP16 KV tokens (`7.6×` stock `49.2K`)** and **`823.8K` (`max_len=32K`, `v1.6.0`) – `1,324.6K` (`max_len=131K`) near-lossless FP8 KV tokens (`16.7×–26.9×` stock)** with `DFly2-KV` at `util=0.88`.
  - **RingAPC** automatically activates when `--enable-prefix-caching` is enabled with `RingConv`: captures bit-exact 3-tap conv checkpoints every `INKLING_RING_APC_STRIDE` tokens (default `512`) into a lazy-allocated pinned host-RAM LRU pool (`1.41 MiB/ckpt`, `0 B` extra GPU KV groups), aligns EngineCore prefix-cache hits & SWA replay windows (`INKLING_RING_APC_RETENTION`, default `4096`) to stride boundaries (with speculative lookahead awareness), delivering **`0.0` bit-exact diff**, **`430.4 tok/s` (`54.6 tok/s/user`, `324 ms` p50 TTFT)** `S=16` multi-user agentic throughput on `v1.6.0` (**`2.43×` stock peak**), and **4.4×** lower `S=2` p50 TTFT. Integrates natively with `--kv-offloading-backend native --kv-offloading-size <GiB>` via deferred commit-synchronized GPU↔CPU checkpoint slot aliasing, same-step `Scheduler.schedule()` pending-block guarding, and retention-aligned SWA offload pruning (`~41.3 KB/tok` across 4 GPUs; `64 GiB` RAM adds `524,288` CPU KV blocks ≈ `1.62M` extra cached tokens; verified `32/32` on 4× 8-way simultaneous 4.8K identical-prefix bursts, **`90%`** Pi Agentic Hard & **`90%`** Aider Polyglot with `0` API errors).
- **Zero-KV `DFly2-KV` V2 Speculative Decoding (`INKLING_SPEC_K="7@1,5@2,3@4"`)**:
  - Drop-in 3-layer block-parallel (`block_size=8`, `γ=7`) + sequential SWA-1024 `AttentiveCorrection` drafter (`dfly2.py`) sharing target epilogue KV directly from `L20 (SWA), L23 (Global), L22 (SWA)` (`0 B` draft KV, `0 B` draft conv state, zero draft prefill pass).
  - Optimized for Volta `sm_70` with **`0` bytes register spills** across 148 compiled kernel entry points and **`0` non-IPC CustomAllReduce copies**: `W4-g32` projections (`INKLING_DFLY2_W4=1`) + TP4 sentinel DirectPush, rotated 1-bit `9 × H_256` Hadamard Stage C draft screen (`INKLING_DFLY2_SCREEN=1`) + exact `W4` top-32 rerank (greedy `T=0`), software-pipelined `W4` (`INT4-g32`) draft-only `lm_head` (`65 MB/GPU`, probabilistic `T>0`), fused single-AR Stage C token + embedding exchange for `B≤8`, and fused `rel_proj` kernels. Runs inside dual FULL CUDA graphs for both greedy (`T=0`) and shard-local probabilistic (`T>0`) drafting/verification with 100% exact target verification, achieving `overall_tau = 2.559` (surpassing stock `1Cat`'s `2.485`) and **`2,347.7 tok/s`** `C=32` mixed `20K` decode.
- **Opt-In Composable Zero-Calibration Global-KV Compression (default OFF — FP8 KV remains untouched default)**:
  - **`TurboQuant K6V4` (`INKLING_K6V4=1`, recommended global KV compression option)**: `336 B/tok` (`1.524×` layout, exact `1.50×` `bs=64/96` hybrid SWA/Global alignment → **`952.1K` @ `32K` (`v1.6.0`) / `1,754.2K` @ `131K` GPU KV**) with full `H_128` randomized Hadamard rotation, 6-bit sphere Lloyd-Max `K6` + 4-bit sphere Lloyd-Max `V4`, zero-SMEM warp-shuffle LUTs (`attn_rel_k6v4.cu`, `0` bytes spill), and default Exact-FP8 V Sinks/Recent side-pool (`INKLING_K6V4_SINKS=64 INKLING_K6V4_RECENT=256`). Delivers **`377.4 tok/s`** `S=16` agentic, **`2,001.6 tok/s`** `C=32` `20K` mixed decode, **`|Δlogp| = 0.137`**, **`36/36 (100%)` RULER** up to `80.3K` tokens, and composes cleanly with `INKLING_ELR_GLOBAL_KV=1` to reach **`2,605.1K` GPU KV (`1.97×` FP8)** with **`36/36 (100%)` RULER**.
  - **Tiered Two-Stage `TS-QJL2` + Unified Host-Slab (`INKLING_TS_QJL2=1`, high-capacity tiered KV option)**: stores a `160 B/tok` Stage-1 index in GPU VRAM (`2-bit` QJL key + `2-bit` coarse V background, exact `3.00×` `bs=64/192` hybrid SWA/Global alignment → **`1,115.5K` @ `32K` (`22.7×` stock) / `2,587.3K` @ `131K` (`52.6×` stock)** GPU KV), backed by a **Tier-1 GPU Hot-Page `K6V4` 3-Zone Generation-Pinned LRU Cache** (`INKLING_TS_HOT_MB=384` default) and a **single zero-duplication Tier-2 Mapped Pinned Host-RAM Slab** (`k6v4` / group-32 `int8` / `fp16`, `0` bytes spill, FULL CUDA-graph safe) with decoupled 5-lever Stage-2b selective precision recovery (`INKLING_TS_REFINE=off|v|kv`, `INKLING_TS_HOST_KV=k6v4|int8|fp16`, **`+45–56 dB` attention SQNR** vs `20.6 dB` compact `k6v4`). Delivers **`348.0 tok/s`** `S=16` / **`1,170.5 tok/s`** `C=32` (`k6v4`), **`290.7 / 270.4 tok/s`** `S=16` and **`831.1 / 721.5 tok/s`** `C=32` (`int8+kv` / `fp16+kv`), and composes with `INKLING_ELR_GLOBAL_KV=1` to reach **`3,415.7K` GPU KV (`69.4×` stock)** with **`36/36 (100%)` RULER**.
  - **`K8V4` + `H_32` + Exact-FP8 Sinks/Recent (`INKLING_K8V4=1`, conservative near-lossless option)**: `400 B/tok` (`bs=64/80` → **`1,551.6K` GPU KV**, `+17.1%` total; **`2,374.9K`** with `ELR`) storing exact FP8 `K8` + symmetric group-32 `INT4` `V4` (`attn_rel_k8v4.cu`, `0` bytes spill), achieving `ΔNLL = +0.0015`, `|Δlogp| = 0.132`, `1,538–1,600 tok/s` `C=16`, and **`36/36 (100%)` RULER**.
  - **`INKLING_ELR_GLOBAL_KV=1`**: Optional ELR last-loop KV sharing on looped global layers `L11, L17`; composable with `INKLING_K6V4=1` (`2.61M` KV), `INKLING_TS_QJL2=1` (`3.42M` KV), or `INKLING_K8V4=1` (`2.37M` KV).

## Benchmarks (`4× V100-SXM2-16GB`, `1053 MHz` HBM2, `8K–32K` Mixed KV, `1Cat-vLLM v1.6.0`)

Honeycomb entries below run `1Cat-vLLM v1.6.0` on Group A (`4× V100-SXM2-16GB`, `1053 MHz` HBM2 `NDIV=78`, ECC off, `250/228/242/233 W` bin-matched power limits, `util=0.88`, `max_len=32768`, `max_seqs=32`, `INKLING_SPEC_K="7@1,5@2,3@4"`, `TS_TOP_FRAC=0.125`, `TS_HOT_MB=384`); stock `1Cat-vLLM` reference baseline runs `v1.5.5b` on the same `1053 MHz` clock profile. Unified Host-Slab `TS-QJL2` (`int8+kv` / `fp16+kv`) runs were measured prior to enabling 4-channel BIOS DRAM interleaving (`24.5 GB/s` 1-ch host DRAM cap):

| Engine / Mode (`1053 MHz` HBM2) | `tau` | Agentic `8K–32K` (`S=1 / 4 / 8 / 16` Out @ p50 t/s/u) | Cold Prefill (`1×4K / 1×8K / 1×16K / 1×32K`) | `8K–32K` Steady Decode (`C=1 / 4 / 8 / 16 / 32`) | Served KV (`32K` Max Seq) | Notes |
|---|---:|---:|---:|---:|---:|---|
| Stock `1Cat-vLLM v1.5.5b` (`TP4`, FP16 KV) | `2.49` | **`168.9 @ 249`** `/ OOM / OOM / OOM` (`S=2: 176.8`) | `9,485 / 10,018 / 9,592 / 9,219 tok/s` | **`578.8`** `/ OOM / OOM / OOM / OOM` (`C=2: 406`) | `49.2K` (`1.5×`) | `S=2` p50 TTFT `1,029 ms`; fits `C≤2`, `S≤2` |
| **`Honeycomb v1.6.0` FP8 + `DFly2-KV` (`RingAPC`)** | **`2.56`** | `114.8 @ 164 / 258.0 @ 117 /` **`329.1 @ 78 / 430.4 @ 55`** | **`10,071 / 10,137 / 10,024 / 9,504 tok/s`** | `420.9 / 537.3 / 932.1 /` **`1,510.4 / 2,347.7`** | **`823.8K`** (`16.7×`) | **`2.43×` stock peak** (`S=16` `324 ms` TTFT); beats stock at all 4 long prefills; **`2,348 tok/s`** @ `C=32` |
| **`Honeycomb v1.6.0` `TurboQuant K6V4`** | `2.54` | `131.7 @ 170 /` **`259.0 @ 103`** `/ 314.9 @ 72 /` **`377.4 @ 51`** | `9,578 / 9,188 / 8,799 / 7,990 tok/s` | `444.7 /` **`650.3 / 1,010.2`** `/ 1,367.2 /` **`2,001.6`** | **`952.1K`** (`19.3×`) | **`+15.6%`** KV vs FP8 (`+32.4%` @ `131K`), **`2,002 tok/s`** @ `C=32`, `36/36` RULER @ `80K` |
| **`Honeycomb v1.6.0` `TS-QJL2 (K6V4)`** | `2.50` | `117.8 @ 148 / 243.2 @ 94 / 298.3 @ 68 / 348.0 @ 42` | `9,198 / 8,849 / 8,649 / 8,070 tok/s` | `402.8 / 622.5 / 681.9 / 1,140.2 / 1,170.5` | **`1,115.5K`** (`22.7×`) | **`22.7×`** stock KV @ `32K` (`52.6×` / `69.4×` w/ ELR @ `131K`), `427 ms` `S=16` TTFT |
| **`Honeycomb v1.6.0` `TS-QJL2 (INT8 KV)`** | `2.49` | `100.3 @ 127 / 213.1 @ 80 / 254.1 @ 52 / 290.7 @ 32` | `8,859 / 8,629 / 8,434 / 7,826 tok/s` | `274.9 / 520.6 / 560.1 / 710.5 / 831.1` | **`1,108.5K`** (`22.5×`) | Unified group-32 INT8 Host-Slab (`0 B` extra GPU VRAM, `+45 dB` SQNR) |
| **`Honeycomb v1.6.0` `TS-QJL2 (FP16 KV)`** | `2.48` | `100.6 @ 123 / 215.8 @ 77 / 245.5 @ 50 / 270.4 @ 28` | `9,121 / 8,616 / 8,399 / 7,710 tok/s` | `317.3 / 500.3 / 507.4 / 637.8 / 721.5` | **`1,108.5K`** (`22.5×`) | Full FP16 K+V Host-Slab (`+56 dB` SQNR, pre-interleave `24.5 GB/s` DRAM cap) |

## Live KV Compression Sweep (`4× V100-SXM2-16GB`, `DFly2-KV + RingAPC`, `util=0.88`, `max_len=131K`)

| Config (`Inkling-2-Mini`, `DFly2-KV`) | GPU KV Pool | 8K Decode `C=1 / 4 / 8 / 16 / 32` | Cold TTFT `4K / 16K` | Paged-KV `ΔNLL` / `\|Δlogp\|` / Non-Argmax | RULER `20K / 40K / 80K` |
|---|---:|---:|---:|---:|---:|
| `FP8 KV` Baseline (`1.00×`, default) | `1,324.6K` | `250 / 565 / 931 / 1,427 / 1,826 tok/s` | `405 / 1,828 ms` | `+0.0000 / 0.000 / 28.61%` | `12 / 12 / 12` (`100%`) |
| **`TurboQuant K6V4`** (`+ S/R 64/256`, `bs=64/96`) | **`1,754.2K` (`+32.4%`)** | **`239 / 779 / 931 / 1,342 / 1,679 tok/s`** | `417 / 1,957 ms` | **`+0.0107 / 0.137 / 28.76%`** | **`12 / 12 / 12` (`100%`)** |
| **`TurboQuant K6V4 + ELR`** | **`2,605.1K` (`+96.7%`)** | `191 / 609 / 785 / 1,419 / 1,726 tok/s` | `421 / 1,991 ms` | `+0.0059 / 0.347 / 29.44%` | **`12 / 12 / 12` (`100%`)** |
| **`TS-QJL2(K6V4)`** (`top_frac=0.125`, `bs=64/192`) | **`2,587.3K` (`+95.3%`)** | `145 / 648 / 857 / 1,401 / 1,652 tok/s` | `632 / 4,980 ms` | **`+0.0233 / 0.159 / 29.10%`** | **`12 / 12 / 12` (`100%`)** |
| **`TS-QJL2(K6V4)`** (`top_frac=0.25`, `bs=64/192`) | **`2,587.3K` (`+95.3%`)** | `119 / 641 / 795 / 1,327 / 1,540 tok/s` | `638 / 4,925 ms` | **`+0.0233 / 0.159 / 29.10%`** | **`12 / 12 / 12` (`100%`)** |
| **`TS-QJL2(K6V4) + ELR`** (`top_frac=0.125`) | **`3,415.7K` (`+157.9%`)** | `199 / 637 / 848 / 1,342 / 1,679 tok/s` | `627 / 4,937 ms` | `-0.0135 / 0.347 / 28.71%` | **`12 / 12 / 12` (`100%`)** |
| **`K8V4 + H32`** (`bs=64/80`) | **`1,551.6K` (`+17.1%`)** | **`242 / 723 / 983 / 1,600 / 1,761 tok/s`** | `411 / 1,823 ms` | **`-0.0010 / 0.141 / 28.76%`** | **`12 / 12 / 12` (`100%`)** |
| **`K8V4 + H32 + Sinks(64)/Recent(256)`** | **`1,551.6K` (`+17.1%`)** | **`245 / 758 / 962 / 1,538 / 1,660 tok/s`** | `414 / 1,844 ms` | **`+0.0015 / 0.132 / 28.37%`** | **`12 / 12 / 12` (`100%`)** |
| **`K8V4 + H32 + S/R + ELR`** | **`2,374.9K` (`+79.3%`)** | `203 / 672 / 900 / 1,449 / 1,716 tok/s` | `414 / 1,841 ms` | `-0.0353 / 0.350 / 28.66%` | **`12 / 12 / 12` (`100%`)** |

![Inkling-2-Mini cross-framework performance card](assets/inkling2_mini_performance.png)

![Inkling-2-Mini Volta sm_70 empirical roofline and zero-spill register audit](assets/inkling2_mini_roofline.png)

## Tools & Configuration Reference

Prebuilt LFS artifacts live under [`weights/inkling2-mini/`](../weights/inkling2-mini/) (`inkling2_fp8_dense_absmax.safetensors`), and the trained `DFly2-KV` drafter (root `model.safetensors`) + `fp8_dense/` weights are hosted at [`shisuiki/Inkling-2-Mini-DFly2`](https://huggingface.co/shisuiki/Inkling-2-Mini-DFly2) (on-policy rollout corpus: [`shisuiki/Inkling-2-Mini-OnPolicy-500M`](https://huggingface.co/datasets/shisuiki/Inkling-2-Mini-OnPolicy-500M)).

Tools under [`packages/inkling-v100/tools/`](../packages/inkling-v100/tools/):
- `quantize_dense_fp8.py --model-dir <ckpt> --out-dir <dir> --mode absmax` — optional offline generator for `INKLING_FP8_DENSE_PATH` (`auto` mode quantizes attention projections online at load without an external file).
- `serve_inkling.sh` / `bench_inkling.py` — launch and benchmark helpers (`DFLY2_DIR=...`).

| Env Var | Default | Description |
|---|---|---|
| `INKLING_V100` | `1` | Master switch (`0` disables plugin registration). |
| `INKLING_DFLY2_CKPT` | `""` | Optional override path to a `DFly2-KV` drafter checkpoint (normally passed via `--speculative-config '{"method":"dflash","model":"<dir>",...}'` or `DFLY2_DIR`). |
| `INKLING_DFLY2_W4` | `1` | Online `W4-g32` (`INT4` group-32) draft projection kernels + TP4 sentinel DirectPush (`dfly2_w4.cu`, `tp4_dp.cu`, `0` spills). |
| `INKLING_DFLY2_SCREEN` | `1` | Rotated 1-bit `9 × H_256` Hadamard Stage C draft screen + exact W4 top-32 rerank (`dfly2_screen.cu`, `100%` top-1, `4.67×` at `B=8`). |
| `INKLING_DFLY2_LM_HEAD_DTYPE` | `w4` | Draft-only `lm_head` precision (`w4`: `INT4-g32`, `65 MB/GPU`, `82.5 µs @ M=1`, exact target verify; `fp8`; `target`). |
| `INKLING_DFLY2_FUSE_EMB_AR` | `1` | Fuses Stage C winning-token AllReduce with next-slot embedding lookup & normalization for `B≤8` (`-6` TP4 AllReduces/step). |
| `INKLING_FP8_DENSE_PATH` | `auto` | Online per-channel FP8 QPN8 attention quantization (`auto`, default; unlocks single-launch `fp8_qpn8_linear_qkv3`) or path to offline `.safetensors` (`""` = FP16 dense). |
| `INKLING_FP8_TIERS` | `attn` | Dense tiers quantized to FP8 (`attn` default keeps target `lm_head` exact FP16; also supports `attn,lm_head`). |
| `INKLING_SPEC_K` | `""` | Adaptive speculative verify width by concurrency for `DFly2-KV` (recommended: `7@1,5@2,3@4`). |
| `INKLING_MOE_CHUNK_CAP` | `4096` | Max tokens per prefill MoE dispatch chunk (default `4096` for max long-prefill throughput). |
| `INKLING_RING_CONV` | `auto` | Lossless per-request ring conv buffer (`auto`/`1` enables `RingConv`, plus `RingAPC` automatically when `--enable-prefix-caching` is on; `0` forces legacy paged conv). |
| `INKLING_RING_APC_STRIDE` | `512` | Token checkpoint stride for `RingAPC` prefix caching (rounded up to a multiple of `lcm_block_size`). |
| `INKLING_RING_APC_RETENTION` | `4096` | SWA replay-window retention interval in tokens for branching prefixes (`0` keeps prompt/reply tail windows only for max multi-session capacity). |
| `INKLING_RING_APC_MAX_SLOTS` | `3072` (`6144` w/ offload) | Max pinned host-RAM conv checkpoints per TP rank for `RingAPC` (lazy-allocated in 64-slot chunks, `1.41 MiB/ckpt`). |
| `INKLING_K6V4` | `0` | Opt-in zero-calibration global `TurboQuant K6V4` paged KV (`336 B/tok`, `bs=64/96`, `+32.4%` total / `+52.4%` global KV @ `131K`; composable with `ELR` for `2.61M` KV). |
| `INKLING_K6V4_SINKS` | `64` | Exact-FP8 V side-pool sink token budget for `K6V4` (`0` disables). |
| `INKLING_K6V4_RECENT` | `256` | Exact-FP8 V side-pool recent window budget for `K6V4` (`0` disables). |
| `INKLING_TS_QJL2` | `0` | Opt-in global Tiered Two-Stage `QJL2` KV (`160 B/tok` VRAM index, `bs=64/192`, `1.12M` @ `32K` / `2.59M` @ `131K` GPU KV + GPU Hot-Page LRU + unified Host-Slab; composable with `ELR` for `3.42M` KV). |
| `INKLING_TS_TOP_FRAC` | `0.125` | Runtime fraction of cold 16-token pages upgraded to `K6V4` in Stage-2 (`0.125` or `0.25`). |
| `INKLING_TS_HOT_MB` | `384` | Tier-1 GPU Hot-Page `K6V4` LRU cache budget per TP rank (MiB). |
| `INKLING_TS_HOST_KV` | `k6v4` | Unified Tier-2 Host-Slab precision (`k6v4`, `int8`, `i8f16`, `f16i8`, `fp16`; or per-side `INKLING_TS_HOST_K` / `INKLING_TS_HOST_V`). |
| `INKLING_TS_REFINE` | `off` | Selective Stage-2b Host-UVA precision recovery mode (`off`, `v`, or `kv`; `+45–56 dB` SQNR, `0 B` extra GPU VRAM). |
| `INKLING_TS_REFINE_EPS` | `0.001` | Minimum attention-mass sieve threshold for Stage-2b refinement (`INKLING_TS_REFINE_MAX_K=256` token cap). |
| `INKLING_TS_SINKS` | `64` | Pinned Tier-1 Sink token budget for `TS-QJL2`. |
| `INKLING_TS_RECENT` | `256` | Pinned Tier-1 Recent window budget for `TS-QJL2`. |
| `INKLING_K8V4` | `0` | Opt-in zero-calibration global `K8V4` paged KV (`400 B/tok`, `bs=64/80`, `+17.1%` total / `+25%` global KV; composable with `ELR` for `2.37M` KV). |
| `INKLING_K8V4_H32` | `1` | Online `H_32` Walsh–Hadamard V rotation for `K8V4` (`1` recommended for Inkling's V channel outliers). |
| `INKLING_K8V4_SINKS` | `64` | Exact-FP8 V side-pool sink token budget for `K8V4` (`0` disables). |
| `INKLING_K8V4_RECENT` | `256` | Exact-FP8 V side-pool recent window budget for `K8V4` (`0` disables). |
| `INKLING_ELR_GLOBAL_KV` | `0` | Opt-in ELR last-loop KV sharing on `L11, L17` (`1` enables; composable with `INKLING_K6V4=1`, `INKLING_TS_QJL2=1`, or `INKLING_K8V4=1` & `DFly2-KV`). |
| `INKLING_V100_EXT_DIR` | `<pkg>/_ext` | Directory for compiled CUDA extensions. |
