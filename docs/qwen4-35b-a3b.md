# Qwen4-35B-A3B (Q4S) — NVFP4 & GGUF Q8/Q6 on 4× Tesla V100-SXM2 (`q4sfuse`)

`packages/q4sfuse` is a `vllm.general_plugins` package for serving **Qwen4-35B-A3B** (`30` Gated DeltaNet layers + `10` QSA sparse-attention layers `{3, 7, 11, 15, 19, 23, 27, 31, 35, 39}`, `256`-expert top-`8` MoE, `H = 2048`, `I = 512`, per-layer embeddings) in **NVFP4** as well as **Unsloth GGUF (`UD-Q6_K_XL`, `Q8_0`, `UD-Q8_K_XL`)** on 4× Tesla V100-SXM2-16GB (`TP=4/EP=4`, `sm_70`, recommended `1053 MHz` HBM2 per [v100-ops.md](v100-ops.md)) running unmodified `1Cat-vLLM v1.6.1` (`0` site-package edits; completely inert for Qwen3.8-27B and Inkling-2-Mini).

## Overview

Layered cleanly on top of `1Cat-vLLM v1.6.1`'s native Qwen4MoE engine (sharded `H=2048` `HCX` LL AllReduce, `K=128` signed-INT8 `QPN8` GDN/QSA/`out_proj`, and native `HMMA` `D=256` QSA Page4 prefill):

- **EP4 Full-Width NVFP4 & GGUF MoE (`Q4S_EP4=1`, `Q4S_EP4_GGUF=1`, default ON)** (`ep4_moe.py`, `ep4_moe_gguf.py`, `q4s_ep4_moe_fused.cu`, `q4s_ep4_prefill.cu`, `q4s_ep4_gguf_moe.cu`, `q4s_ep4_gguf_prefill.cu`, `q4s_ep4_route.cu`):
  - Replaces TP4 skinny (`I_local = 128`) with full-width EP4 (`64` experts/rank, `I = 512`) for both **NVFP4** and **GGUF (`Q6_K` / `Q8_0` / mixed `UD-*`)**, wired directly into `v1.6.1`'s `enable_sm70_ll_partial_hc` (1-kernel TP4 LL `allreduce_combine_norm`), fused shared-expert execution, and sequence-parallel prefill.
  - **GGUF Q8_0 Dense & LM-Head Adapter (`Q4S_GGUF_ADAPTER=1`, `Q4S_GGUF_DENSE=1`)** (`gguf_adapter.py`, `gguf_dense.py`, `q4s_q8_0_dense.cu`): accelerates GDN/QSA projections and `lm_head` with zero-spill `sm_70` `Q8_0` GEMV + `HMMA` kernels (`M ≤ 256..1024`), lifting `UD-Q6_K_XL` / `UD-Q8_K_XL` prefill to **`14.2K–15.9K tok/s`** while delivering **`~2×` lower KLD** (`0.036–0.040`) than NVFP4 (`0.070`).
- **Native GPU-Resident OCP `NVFP4` QSA KV Cache + `52 KiB` SM-Split Async Host-UVA (`Q4S_NVFP4_KV=1`, default ON)** (`qsa_nvfp4.py`, `q4s_qsa_nvfp4.cu`):
  - Packs OCP NVFP4 (`E2M1` nibbles + group-16 `E4M3FN` scales + FP32 token `gscale`, `148 B/side/tok` = `296 B/tok/layer`) directly inside `v1.6.1`'s managed GPU KV pool: **`1.11M` GPU KV** on NVFP4 (**`2.89×`** stock `v1.6.1 MTP4` / `33.8× 32K`) and **`934.5K / 591.1K / 458.8K`** on `UD-Q6_K_XL / Q8_0 / UD-Q8_K_XL` (**`4.6×–5.5×`** stock `v1.6.1` GGUF).
  - Zero-spill pure-ALU branchless `E2M1 → FP16x2` native `H=4` / `H=8` split-KV decode kernels, transient block dequant onto `v1.6.1`'s `HMMA` `D=256` prefill kernels, automatic `Q4S_QSA_INDEXER_CHUNK64=1` chunking, and **Volta `52 KiB` SM-split async Host-UVA prefill slab writes** (`Q4S_UVA_SM_SPLIT=1`, `Q4S_UVA_AUX_SMEM=53248`, `Q4S_QSA_AUX_SMS=8`) overlapping PCIe/Host-DRAM slab writes against main-stream Tensor-Core prefill on disjoint SMs.
- **Precision-Configurable Pinned-Host PLE + `4×` Masked TP4 UVA Gather (`Q4S_PLE_PREC=auto`)** (`ple_bf16.py`, `q4s_ple_bf16.cu`):
  - Defaults to `auto`: **FP8 E4M3FN** pinned-host PLE for NVFP4 (`4.77 GiB/rank`, `0 B` GPU VRAM) and **Q8_0** for GGUF (`5.07 GiB/rank`), with explicit `fp8`, `q8_0`, `bf16` (lossless `9.54 GiB/rank`), or `off` overrides.
  - `4×` TP4 masked gather splits PCIe/Host-DRAM PLE reads across the 4 V100 ranks and exchanges over NVLink via `HCX`, cutting host-bus pressure by `4×`.
- **Zero-KV `DFly2-KV` Drafter + Adaptive `Q4S_SPEC_K` + Sparse Target (`Q4S_DFLY2_CKPT=<dir>`)** (`dfly2.py`, `spec_k.py`, `q4s_dfly2_ops.cu`, `q4s_dfly2_w4.cu`, `q4s_draft_screen.cu`, `q4s_tp4_dp.cu`):
  - 319M-param `γ = 7` (`block_size = 8`) block-diffusion + `AttentiveCorrection` drafter ([`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2)) reading target QSA layers `[27, 31, 35, 39]` with **`0 B` draft KV** and **`0` extra indexer compute**.
  - Captures FULL CUDA graphs across `B_pad ∈ {1, 2, 4, 8, 12, 16}` (eliminating the `B=8 → 9` padding cliff), supports concurrency-adaptive draft depth (`Q4S_SPEC_K="7@1,5@4,4@7"`) and `Q4S_SPARSE_TARGET=1` sparse verifier pruning, plus atomic `PartialPrefixCache` async CoW mirroring (`honeycomb-kv` compatible for 3-tier VRAM → Host DRAM → O_DIRECT Flash Ring offload).
- **Selective Host-UVA `INT8`/`FP16` `V`/`KV` Precision Recovery (`Q4S_REFINE=off|v|kv`, `Q4S_HOST_KV=int8|fp16`)**:
  - Single zero-duplication pinned Host-UVA slab (`288 B/tok/plane` group-32 `INT8` or `512 B/tok/plane` `FP16`, **`0 B` extra GPU VRAM**) with deduplicated `O(1)` attention-mass sieve (`Q4S_REFINE_EPS=1e-3`, `Q4S_REFINE_MAX_K=256`, `Q4S_REFINE_DEDUP=1`, `Q4S_QSA_SCORE_SIEVE=1`). With 4-channel host DRAM + `52 KiB` SM-split UVA, **`int8+kv` retains `90.9%`** (`423.2 tok/s`) and **`fp16+kv` retains `84.1%`** (`391.6 tok/s`) of pure-GPU `S=16` NVFP4 throughput — both beating stock `1Cat-vLLM v1.6.1 MTP4` (`390.8` max at `S=8`) at `2×` the user concurrency!

## Benchmarks — NVFP4 (`4× V100-SXM2-16GB`, `1053 MHz` HBM2, `8K–32K` Mixed KV, `1Cat-vLLM v1.6.1`)

Stock baseline runs `1Cat-vLLM v1.6.1` `MTP4` (`GPU FP16 QSA KV`, `util=0.88`, `max_len=32768`, `max_seqs=8`). Honeycomb `q4sfuse v0.3.1` runs `1Cat-vLLM v1.6.1` (`1053 MHz` HBM2 `NDIV=78`, ECC off, bin-matched `250/228/242/233 W`, `util=0.86`, `max_len=32768`, `max_seqs=16`, `Q4S_PLE_PREC=auto`, `Q4S_SPEC_K="7@1,5@4,4@7"`, `Q4S_SPARSE_TARGET=1`, `Q4S_UVA_SM_SPLIT=1`):

| Engine / Mode (`1Cat-vLLM v1.6.1`, `1053 MHz`) | `tau` | Agentic `8K–32K` (`S=1 / 4 / 8 / 16` Out @ p50 t/s/u) | Cold Prefill (`1×4K / 1×8K / 1×16K / 1×32K`) | Concurrent Decode (`C=1 / 4 / 8 / 16`, sum req) | Served KV (`32K` Max Seq) | Notes |
|---|---:|---:|---:|---:|---:|---|
| Stock `1Cat-vLLM v1.6.1` (`MTP4`, FP16 KV) | `2.42` | `187.2 @ 367 / 334.9 @ 147 / 390.8 @ 92 / —` | `11.51K / 15.37K /` **`17.29K / 16.86K`** | `422 / 740 /` **`978`** `/ —` | `383.6K` (`11.7×`) | `S=1` TTFT `1.58s`, `S=8` TTFT `1.28s` (`max_seqs=8`) |
| **`Honeycomb NVFP4 + DFly2-KV`** (`refine=off`) | `2.39` | **`206.4 @ 277 / 360.8 @ 140 / 436.1 @ 81 / 465.8 @ 46`** | **`14.20K`** `/ 15.36K / 16.73K / 16.41K` | `902* / 806* / 715 /` **`908`** | **`1,108.9K`** (`33.8×`) | **`+23.9%`** vs `v0.3.0b`; **`2.89×`** KV; `S=1` **`275 ms`** / `S=8` **`324 ms`** TTFT |
| **`Honeycomb + UVA INT8 KV`** (`int8+kv`) | `2.37` | `176.2 @ 229 / 314.9 @ 116 / 364.9 @ 70 /` **`423.2 @ 44`** | `13.63K / 15.39K / 16.10K / 15.93K` | `722* / 440 / 582 /` **`788`** | **`1,108.9K`** (`0 B` GPU) | **`90.9%`** of pure-GPU `S=16` (`+37.7%` vs `v0.3.0b`), beats `MTP4` max |
| **`Honeycomb + UVA FP16 V`** (`fp16+v`) | `2.38` | `191.5 @ 261 / 306.0 @ 109 / 362.3 @ 64 /` **`408.9 @ 42`** | `13.49K /` **`15.50K`** `/ 16.11K / 16.04K` | `218 / 542 / 605 /` **`848`** | **`1,108.9K`** (`0 B` GPU) | **`87.8%`** of pure-GPU `S=16` (`+44.1%` vs `v0.3.0b`) |
| **`Honeycomb + UVA FP16 KV`** (`fp16+kv`) | **`2.42`** | `182.9 @ 233 / 305.9 @ 110 / 356.1 @ 68 /` **`391.6 @ 38`** | `12.96K / 15.16K / 15.68K / 15.67K` | `708* / 288 / 626 /` **`865`** | **`1,108.9K`** (`0 B` GPU) | Full FP16 K+V recovery (**`+41.3%`** vs `v0.3.0b`), `84.1%` of pure-GPU |

> **Notes:**
> - **Adaptive `Q4S_SPEC_K="7@1,5@4,4@7"`**: Dynamically scales draft depth from `K=7` (`B≤3`) → `K=5` (`B=4..6`) → `K=4` (`B≥7`). Overall `tau` reflects the shorter average draft depth (`~2.4`) while lifting multi-user `S=8/S=16` agentic throughput by `+24%..+44%`.
> - **Decode metric (`*`)**: Concurrent decode reports `sum_req_decode_tok_s` (`out_len=192` for `C≤8`, `640` for `C=16`). Starred entries reflect high speculative acceptance bursts on short 192-token greedy prompts.

![Qwen4-35B-A3B NVFP4 cross-framework performance card](assets/qwen4_35b_a3b_performance.png)

## Benchmarks — GGUF Q8 & Q6 (`4× V100-SXM2-16GB`, `1053 MHz` HBM2, `1Cat-vLLM v1.6.1`)

All stock and Honeycomb GGUF entries run unmodified `1Cat-vLLM v1.6.1` (`util=0.86`, `max_len=32768`, `max_seqs=16`; Honeycomb enables `Q4S_GGUF_ADAPTER=1 Q4S_EP4_GGUF=1 Q4S_GGUF_DENSE=1 Q4S_NVFP4_KV=1 Q4S_PLE_PREC=auto Q4S_SPEC_K="7@1,5@4,4@7"` + zero-KV `DFly2-KV`):

| Engine / Quant (`1Cat-vLLM v1.6.1`, `1053 MHz`) | 8-Doc KLD | Agentic `8K–32K` (`S=1 / 4 / 8 / 16` Out @ p50 t/s/u) | Cold Prefill (`1×4K / 1×8K / 1×16K / 1×32K`) | Concurrent Decode (`C=1 / 4 / 8 / 16`, sum req) | Served KV (`32K` Max Seq) | Notes |
|---|---:|---:|---:|---:|---:|---|
| Stock `1Cat v1.6.1` `UD-Q6_K_XL` (No-Spec) | — | `77.3 @ 92 / 169.8 @ 58 / OOM / OOM` | `8.28K / 10.83K / 11.08K / 10.88K` | `96 / 211 / 280 / OOM` | `177.4K` (`5.4×`) | OOMs at `S≥8` & `C≥16` |
| Stock `1Cat v1.6.1` `Q8_0` (No-Spec) | — | `79.2 @ 92 / 117.7 @ 37 / OOM / OOM` | `8.51K / 10.86K / 11.04K / 10.91K` | `96 / 177 / OOM / OOM` | `107.1K` (`3.3×`) | OOMs at `S≥8` & `C≥8` |
| Stock `1Cat v1.6.1` `UD-Q8_K_XL` (No-Spec) | — | `82.5 @ 95 / 130.0 @ 45 / OOM / OOM` | `9.19K / 11.47K / 12.01K / 11.71K` | `100 / 220 / OOM / OOM` | `99.1K` (`3.0×`) | OOMs at `S≥8` & `C≥8` |
| **`Honeycomb UD-Q6_K_XL + DFly2-KV`** | `0.040` | **`214.3 @ 267 / 341.9 @ 130 / 392.8 @ 82 / 443.1 @ 45`** | `13.02K / 11.07K / 14.22K / 14.16K` | `227 / 593 / 519 /` **`1,025`** | **`934.5K`** (`28.5×`) | **`5.3×`** stock KV (**`84%`** of NVFP4); **`199 ms`** `S=1` TTFT; **`+42.9%`** `S=16` vs `v0.3.0b` |
| **`Honeycomb UD-Q6_K_XL + UVA INT8 KV`** | `<0.040` | `160.9 @ 200 / 291.0 @ 107 / 338.2 @ 66 /` **`388.3 @ 39`** | `12.34K / 13.23K / 13.80K / 13.71K` | `225 / 631 / 434 / 784` | **`934.5K`** (`0 B` GPU) | `87.6%` of pure-GPU `Q6_K_XL` `S=16` throughput |
| **`Honeycomb UD-Q6_K_XL + UVA FP16 KV`** | `<0.040` | `157.1 @ 198 / 278.8 @ 102 / 328.9 @ 62 /` **`374.3 @ 38`** | `12.19K / 13.04K / 13.43K / 13.38K` | `211 / 472 / 466 / 806` | **`934.5K`** (`0 B` GPU) | Full FP16 KV recovery (**`+38.6%`** vs `v0.3.0b`) |
| **`Honeycomb Q8_0 + DFly2-KV`** | `0.037` | `187.4 @ 245 / 334.7 @ 127 /` **`388.8 @ 76`** `/ 253.3 @ 33` | `13.76K / 14.75K / 15.34K / 15.39K` | `243 / 319 / 583 / 854` | **`591.1K`** (`18.0×`) | **`5.5×`** stock KV; `S=16` queues past `591K` KV |
| **`Honeycomb UD-Q8_K_XL + DFly2-KV`** | **`0.036`** | **`215.4 @ 292 / 341.6 @ 134 / 382.9 @ 69`** `/ 264.9 @ 34` | **`14.51K / 15.08K / 15.92K / 15.76K`** | `259 / 355 / 488 /` **`995`** | **`458.8K`** (`14.0×`) | **`4.6×`** stock KV; **`~2×` lower KLD** than NVFP4 (`0.070`); fastest GGUF prefill |
| **`Honeycomb UD-Q8_K_XL + UVA INT8 KV`** | `<0.036` | `165.7 @ 218 / 305.9 @ 107 / 217.5 @ 35 / 238.6 @ 31` | `13.54K / 14.15K / 14.82K / 14.61K` | `193 / 287 / 452 / 759` | **`458.8K`** (`0 B` GPU) | `0 B` extra GPU VRAM INT8 refinement |
| **`Honeycomb UD-Q8_K_XL + UVA FP16 KV`** | `<0.036` | `161.5 @ 210 / 296.8 @ 104 / 260.1 @ 43 / 227.1 @ 30` | `13.25K / 13.76K / 14.47K / 14.27K` | `176 / 287 / 458 / 789` | **`458.8K`** (`0 B` GPU) | Full FP16 KV refinement on highest-precision GGUF |

![Qwen4-35B-A3B GGUF Q8 & Q6 cross-framework performance card](assets/qwen4_35b_a3b_gguf_performance.png)

## Configuration Reference

| Env Var | Default | Description |
|---|---|---|
| `Q4S_FUSE` | `1` | Master switch (`0` disables `q4sfuse` plugin registration; inert for non-Q4S models). |
| `Q4S_EP4` | `1` | Full-width EP4 NVFP4 MoE (`64` experts/rank, `I=512`) fused into `v1.6.1` `HCX` LL AllReduce. |
| `Q4S_GGUF_ADAPTER` | `1` | Enables `q4sfuse` adapter & `v1.6.1` PLE prefetch guard for Qwen4-35B-A3B GGUF checkpoints. |
| `Q4S_EP4_GGUF` | `1` | Full-width EP4 GGUF (`Q6_K`/`Q8_0`/`UD-*`) MoE (`ep4_moe_gguf.py`, `q4s_ep4_gguf_moe.cu`, `q4s_ep4_gguf_prefill.cu`). |
| `Q4S_GGUF_DENSE` | `1` | Zero-spill `Q8_0` dense GEMV/`HMMA` kernels (`q4s_q8_0_dense.cu`) for GGUF attention, GDN, and `lm_head`. |
| `Q4S_NVFP4_KV` | `1` | Native GPU-resident OCP `NVFP4` QSA KV cache (`296 B/tok/layer`); `0` falls back to `v1.6.1` FP16 KV. |
| `Q4S_QSA_INDEXER_CHUNK64` | `1` | Chunks `maybe_shared_key_topk` into `≤ 64`-row slices to eliminate the `M = 65..511` Triton fallback. |
| `Q4S_PLE_PREC` | `auto` | Pinned-host PLE precision (`auto` → `fp8` on NVFP4 / `q8_0` on GGUF; explicit `fp8`, `q8_0`, `bf16`, `off`). |
| `Q4S_BF16_PLE_DIR` | `/data/models/Qwen4-35B-A3B-BF16-PLE` | Directory containing upstream BF16 PLE safetensors shards (used for `bf16` or online `fp8`/`q8_0` packing). |
| `Q4S_DFLY2_CKPT` | `""` | Path to zero-KV `DFly2-KV` drafter checkpoint ([`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2)); empty runs clean No-Spec. |
| `Q4S_SPEC_K` | `""` | Concurrency-adaptive draft depth schedule (recommended: `7@1,5@4,4@7`). |
| `Q4S_SPARSE_TARGET` | `1` | Enables sparse target verification pruning during speculative decode. |
| `Q4S_DFLY2_W4` | `1` | Online `W4-g32` (`INT4` group-32) draft projection kernels (`q4s_dfly2_w4.cu`, `0` spills). |
| `Q4S_DFLY2_W4_HEAD` | `1` | Draft-only `W4-g32` `lm_head` (`71.5 MB/GPU`, exact target verification). |
| `Q4S_DFLY2_SCREEN` | `1` | Rotated 1-bit `8 × H_256` Stage C draft screen (`Q4S_DFLY2_SCREEN_KEEP=64`). |
| `Q4S_DFLY2_DP` | `1` | TP4 sentinel DirectPush (`q4s_tp4_dp.cu`) + fused single-AR Stage C token+embed exchange (`Q4S_DFLY2_FUSE_EMB_AR=1`). |
| `Q4S_REFINE` | `off` | Selective Host-UVA precision-recovery mode on top of NVFP4 KV (`off`, `v`, or `kv`; alias `Q4S_NVFP4_HOST_REFINE`). |
| `Q4S_HOST_KV` | `""` | Unified Host-UVA slab precision (`int8` = `288 B/tok/plane`, `fp16` = `512 B/tok/plane`; or per-side `Q4S_HOST_K` / `Q4S_HOST_V`). |
| `Q4S_REFINE_EPS` | `0.001` | Minimum attention-mass sieve threshold for Host-UVA token refinement (`Q4S_REFINE_MAX_K=256`, `Q4S_REFINE_DEDUP=1`, `Q4S_QSA_SCORE_SIEVE=1`). |
| `Q4S_UVA_SM_SPLIT` | `1` | Enables Volta `52 KiB` SM-split async Host-UVA prefill slab writes & `4×` masked PLE (`Q4S_UVA_AUX_SMEM=53248`, `Q4S_QSA_AUX_SMS=8`, `Q4S_PLE_AUX_SMS=8`). |
| `Q4S_FP8_DENSE` | `0` | Optional online FP8 dense override (default `0` on `v1.6.1`, which uses native `K=128` signed-INT8 `QPN8` + `HCX`). |

The trained zero-KV `DFly2-KV` drafter is hosted at [`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2). For multi-session `S >> C` workloads, pair with [`packages/honeycomb-kv`](../packages/honeycomb-kv/) (`--kv-offloading-backend honeycomb_kv`) for 3-tier VRAM → Host DRAM → O_DIRECT Flash Ring offloading with atomic Host-UVA slab preservation, and [`tools/dp2_prefix_router.py`](../tools/dp2_prefix_router.py) + [`tools/vllm_aot_warmup.py`](../tools/vllm_aot_warmup.py) for DP=2 prefix-aware multi-board serving. Launch helper: [`packages/q4sfuse/tools/serve_q4s.sh`](../packages/q4sfuse/tools/serve_q4s.sh).
