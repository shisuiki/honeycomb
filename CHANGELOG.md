# Changelog

All notable changes to Honeycomb are documented in this file.

## [v0.3.1] — 2026-12-10

### Added
- **Qwen4-35B-A3B GGUF (`UD-Q6_K_XL`, `Q8_0`, `UD-Q8_K_XL`) first-class Volta `sm_70` serving stack in `packages/q4sfuse`**:
  - Full-width **EP4 GGUF MoE** (`ep4_moe_gguf.py`, `q4s_ep4_gguf_moe.cu`, `q4s_ep4_gguf_prefill.cu`) + zero-spill **`Q8_0` dense/LM-head GEMV & `HMMA` kernels** (`gguf_dense.py`, `q4s_q8_0_dense.cu`) + seamless `1Cat-vLLM v1.6.1` GGUF adapter (`gguf_adapter.py`).
  - Delivers **`~2×` lower KLD** (`0.036–0.040`) than NVFP4 (`0.070`), **`443.1 tok/s`** `S=16` (`199 ms` `S=1` TTFT), **`1,025 tok/s`** `C=16`, and **`934.5K` GPU KV (`5.3×` stock `v1.6.1`, `84%` of NVFP4)** on `UD-Q6_K_XL`; **`382.9 tok/s`** `S=8`, **`15.92K tok/s`** `1×16K` prefill, **`995 tok/s`** `C=16`, and **`458.8K` GPU KV (`4.6×` stock)** on `UD-Q8_K_XL`.
  - Added [`qwen4_35b_a3b_gguf_performance.png`](docs/assets/qwen4_35b_a3b_gguf_performance.png) and full GGUF benchmarks & configuration reference in [`docs/qwen4-35b-a3b.md`](docs/qwen4-35b-a3b.md).
- **`packages/honeycomb-kv`: 3-Tier Hybrid KV Cache Offloading Plugin (`VRAM → Pinned Host DRAM → Fixed-Size O_DIRECT Flash Ring`)**:
  - Plugs into `1Cat-vLLM`'s `OffloadingConnector` (`HoneycombTieredOffloadingSpec`) with atomic Host-UVA refinement slab preservation across evictions/restores for hybrid GDN+QSA and GDN+Full-Attn models (`100%` multi-needle recall, `>4×` returning-session TTFT reduction, `≥90%` external prefix hits on `S >> C` workloads).
- **Volta `52 KiB` SM-Split Async Host-UVA Prefill & `4×` TP4 Masked PLE Gather (`q4sfuse`)**:
  - Configurable pinned-host PLE precision (`Q4S_PLE_PREC=auto|fp8|q8_0|bf16|off`, defaulting to `fp8` on NVFP4 / `q8_0` on GGUF) with `4×` masked TP4 gather over NVLink `HCX`.
  - Disjoint-SM `52 KiB` SMEM async Host-UVA prefill slab writes (`Q4S_UVA_SM_SPLIT=1`, `Q4S_UVA_AUX_SMEM=53248`, `Q4S_QSA_AUX_SMS=8`) overlapping PCIe/Host-DRAM transfers with Tensor-Core prefill (`>40%` wall-time reduction in `229 W` power-capped SM-split microbenchmarks; lifts Q4S NVFP4 Host-UVA `S=16` retention to **`90.9%`** `int8+kv` / **`84.1%`** `fp16+kv`).
- **`1Cat-vLLM v1.6.1` Convex-Hull Swarm & Dynamic-Batching Optimizations**:
  - Added `B_pad=12` FULL CUDA graph bucket (eliminating the `B=8 → 9` step-time cliff), concurrency-adaptive `Q4S_SPEC_K="7@1,5@4,4@7"` (`spec_k.py`), `Q4S_SPARSE_TARGET=1` sparse verifier pruning, deduplicated score-sieve refinement (`Q4S_REFINE_DEDUP=1`, `Q4S_QSA_SCORE_SIEVE=1`), and DP=2 prefix-cache-aware serving & startup AOT Triton warmup tools ([`tools/dp2_prefix_router.py`](tools/dp2_prefix_router.py), [`tools/vllm_aot_warmup.py`](tools/vllm_aot_warmup.py)).
- **Unified `tests/` Architecture, Reference Trace Archive & GitHub Actions CI/CD**:
  - Consolidated CPU unit tests, Volta `sm_70` CUDA parity suites, microbenchmarks, multi-config sweep scripts (`tests/benchmarks/sweeps/sweep_v031_cards.sh`), and sanitized serving/benchmark traces (`tests/traces/`) with automated GitHub Actions CI (`ci.yml`), headless `sm_70` NVCC zero-spill audit (`sm70-cuda-build.yml`), V100 hardware dispatch (`v100-hardware-tests.yml`), and tagged wheel release CD (`release.yml`).
- **Full 28-Config `1Cat-vLLM v1.6.1` (`1053 MHz` HBM2, 4-ch DRAM) 4-Card Sweep & Refreshed Assets**:
  - **Qwen4-35B-A3B NVFP4**: **`465.8 tok/s`** `S=16` (`+23.9%` vs `v0.3.0b`), **`16.73K`** `1×16K` prefill, **`275 ms`** `S=1` / **`324 ms`** `S=8` TTFT, **`1.11M` GPU KV** (`2.89×` stock `v1.6.1 MTP4`); Host-UVA `int8+kv` **`423.2`** (`+37.7%`), `fp16+v` **`408.9`** (`+44.1%`), `fp16+kv` **`391.6 tok/s`** (`+41.3%`) — all beating stock `MTP4` max (`390.8` @ `S=8`) at `2×` users.
  - **Qwen3.8-27B**: **`258.2 tok/s`** `S=16` (`2.60×` stock `v1.6.1 FP8`), **`4,809 tok/s`** `1×8K` / **`4,496 tok/s`** `1×32K` prefill, **`1,197.5 tok/s`** `C=16` (`FP8`); `TurboQuant K6V4` **`247.2 tok/s`** `S=16` (`95.7%` of FP8) and **`1,024.6 tok/s`** `C=32`; `TS-QJL2` **`179.2 / 154.4 / 142.2 tok/s`** `S=16` (`+11%..+38%` vs `v0.3.0b`).
  - **Inkling-2-Mini**: **`431.4 tok/s`** `S=16` (`+10%–13%` across `S=1/4/8`, `303 ms` `S=8` TTFT), **`2,341.1 tok/s`** `C=32` (`FP8`, `836.4K` KV), **`379.2 tok/s`** `S=16` / **`1,956.1 tok/s`** `C=32` (`K6V4`), **`358.1 tok/s`** `S=16` (`TS-QJL2 K6V4`, `1.13M` KV).
  - Archived all 28 compact JSON baselines under [`tests/traces/card_results_v031/`](tests/traces/card_results_v031/) and regenerated [`honeycomb_splash.png`](docs/assets/honeycomb_splash.png) and all four performance cards; unified all four package versions to `0.3.1`.

### Fixed
- **Fixed `PartialPrefixCache` async CoW eviction race under dynamic batching (`q4sfuse`)**: eliminated simultaneous token collapse at `B ≥ 9..12` when 12+ concurrent agents shared near-identical prefixes.
- **Fixed CUDA-graph dangling scratch pointers on oversized eager batches (`q4sfuse`)**: prevents scratch buffer reallocation from invalidating captured graph addresses during mixed/oversized eager steps.
- **Guarded `1Cat-vLLM v1.6.1` SM70 PLE prefetch check for `Qwen4ExpPackedGGUFEmbedding` (`gguf_adapter.py`)**: avoids `AttributeError: weight_scale` when running stock GGUF with `Q4S_PLE_PREC=off`.

---

## [v0.3.0b] — 2026-12-05

### Added
- **`packages/q4sfuse` serving plugin for Qwen4-35B-A3B-NVFP4 (Q4S) on unmodified `1Cat-vLLM v1.6.0`** (11 zero-spill `sm_70` CUDA sources, `0` site-package edits, completely inert for non-Q4S models):
  - **EP4 NVFP4 MoE (`ep4_moe.py`, `q4s_ep4_moe_fused.cu`, `q4s_ep4_prefill.cu`, `q4s_ep4_route.cu`)**: replaces TP4 skinny (`I_local=128`) with full-width EP4 (`64` experts/rank, `I=512`), seamlessly wired into `v1.6.0`'s `HCX` LL AllReduce (`allreduce_combine_norm`) and sequence-parallel prefill.
  - **Native GPU-Resident OCP `NVFP4` QSA KV Cache (`qsa_nvfp4.py`, `q4s_qsa_nvfp4.cu`)**: packs `E2M1 + E4M3FN-g16 + FP32 gscale` (`148 B/side/tok`) directly inside `v1.6.0`'s managed GPU KV pool (**`1.11M` GPU KV**, `3.55×` stock `MTP4` / `3.04×` over FP16 KV + `DFly2-KV`) with transient block dequant onto `v1.6.0`'s HMMA `D=256` prefill kernels and native `H=4/H=8` NVFP4 decode.
  - **Lossless `BF16` Pinned-Host PLE (`ple_bf16.py`)**: replaces single-scale FP8 PLE with upstream `Qwen4-35B-A3B` BF16 shards (`9.54 GiB/rank` pinned host RAM, `0 B` GPU VRAM) gathered over UVA for prefill and decode.
  - **Zero-KV `DFly2-KV` Drafter (`dfly2.py`, `q4s_dfly2_ops.cu`, `q4s_dfly2_w4.cu`, `q4s_draft_screen.cu`, `q4s_tp4_dp.cu`)**: 319M-param `γ=7` (`block_size=8`) block-diffusion + `AttentiveCorrection` drafter ([`shisuiki/Qwen4-35B-A3B-DFly2`](https://huggingface.co/shisuiki/Qwen4-35B-A3B-DFly2)) reading target QSA layers `[27, 31, 35, 39]` with `0 B` draft KV and `0` extra indexer compute, delivering **`375.8 tok/s`** `S=16` agentic (`45.6 t/s/u`, `2.21×` stock MTP4 max), **`192.4 tok/s`** (`280 ms` p50 TTFT) at `S=1`, and **`1,029.3 tok/s`** `C=16` sum per-request decode (`tau=3.16`).
  - **Selective Host-UVA `INT8`/`FP16` `V`/`KV` Refinement (`Q4S_REFINE=off|v|kv`, `Q4S_HOST_KV=int8|fp16`)**: `0 B` extra GPU VRAM single host slab recovering `tau = 3.21` (`fp16+kv`) while retaining `74–82%` of pure-GPU `S=16` throughput (`277.1–307.4 tok/s`, even under a `24.5 GB/s` 1-channel host DRAM cap).
- **Unified Zero-Duplication Host-Slab & 5-Lever Stage-2b Precision Recovery across `q27fuse` and `inkling-v100`**:
  - Refactored `TS-QJL2` Tier-2 host storage to a single non-duplicated pinned Host-UVA slab (`k6v4` / group-32 `int8` / `fp16`) with decoupled `*_TS_REFINE=off|v|kv`, `*_TS_HOST_KV` / `*_TS_HOST_K` / `*_TS_HOST_V`, `*_TS_REFINE_EPS`, and `*_TS_REFINE_MAX_K` controls (`0` bytes register spills, `+45–56 dB` attention SQNR on Inkling-2-Mini).
- **`1Cat-vLLM v1.6.0` Full 3-Model Sweep, Documentation & Visual Assets**:
  - Validated all 3 packages across a 15-point `1Cat-vLLM v1.6.0` (`1053 MHz` HBM2, ECC-off) sweep: Inkling-2-Mini reaches **`430.4 tok/s`** `S=16` (`324 ms` TTFT), **`10,137 tok/s`** `1×8K` prefill, **`2,347.7 tok/s`** `C=32` (`FP8`) and **`2,001.6 tok/s`** `C=32` (`K6V4`); Qwen3.8-27B reaches **`253.6 tok/s`** `S=16`, **`4,791 tok/s`** `1×8K` prefill, **`993.0 tok/s`** `C=32` (`K6V4`), and **`1.59M`** `32K` KV (`TS-QJL2`).
  - Added [`docs/qwen4-35b-a3b.md`](docs/qwen4-35b-a3b.md) and regenerated the 3-model title card ([`honeycomb_splash.png`](docs/assets/honeycomb_splash.png)) and all three cross-framework performance cards.

### Removed
- **Redundant dual host-RAM mirror allocations in `TS-QJL2`** (`q27fuse/ts_qjl2.py`, `inkling_v100/ops/attn_rel_ts_qjl2_cuda.py`): consolidated into a single zero-duplication Host-Slab supporting `k6v4`, group-32 `int8`, and `fp16` precision recovery in-place.

### Fixed
- **Q4S QSA indexer `M = 65..511` medium-batch Triton fallback (`Q4S_QSA_INDEXER_CHUNK64=1`)**: chunks `maybe_shared_key_topk` into `≤ 64`-row slices when `contiguous_keys is None`, eliminating the `SM70 QSA shared-key scorer fallback` on mid-sized prefill and mixed batches.
- **Updated `q27fuse` & `inkling-v100` `v1.6.0` runtime integration & Host-Slab defaults**: raised default Tier-1 hot-cache budgets (`Q27_TS_HOT_MB=512`, `INKLING_TS_HOT_MB=384`) and synchronized documentation tables, environment variable references, and diagrams across all three model guides.

---

## [v0.3.0] — 2026-12-03

### Added
- **`1Cat-vLLM v1.5.5b` compatibility & boosted-clock (`1053 MHz` HBM2) reference baselines**:
  - Updated `q27fuse` and `inkling-v100` plugins for unmodified `1Cat-vLLM v1.5.5b` (`0` site-package edits).
  - Recommended `1053 MHz` HBM2 (`NDIV=78`, `+20%` bandwidth → `4.08 TB/s` across 4× V100) + ECC-off + bin-matched power limits + warm-VRAM idle governor + two-tier canary/scrub (`tools/v100-ops/`) as the default serving profile, with apples-to-apples `1053 MHz` `v1.5.5b` benchmarks for both models.
- **`DFly2-KV` V2 zero-spill Volta (`sm_70`) kernels (`q27fuse` & `inkling-v100`)**:
  - Online `W4-g32` (`INT4` group-32) draft projection extensions (`dfly2_w4.cu`, `w4_g32_gemm.cuh`) across both packages (`0` bytes register spills; `2.0×–3.25×` projection speedup, freeing `+6–8K` extra GPU KV tokens on Q27 while preserving exact target verification and lifting `overall_tau`).
  - TP4 NVLink P2P sentinel DirectPush extensions (`tp4_dp.cu`, `tp4_dp.cuh`, `q27fuse/dp.py`, `inkling_v100/ops/tp4_dp_cuda.py`) fusing GEMM epilogue peer writes with NaN-sentinel completion and fused receive+RMSNorm/residual (`+6.7%` FP8 / `+11.4%` K6V4 `C=16` on Q27).
  - Hoisted `W_mega_h` and 1×-payload Stage C fused embed exchange in `q27fuse/dfly2.py` (`+3.3%` `C=1`, `+6.7%` `C=16`, `700.0K` FP8 / `1,068.2K` K6V4 KV).
  - Rotated 1-bit `9 × H_256` Hadamard Stage C draft screen (`inkling_v100/csrc/dfly2_screen.cu`, exact W4 top-32 rerank, `0` spills, `100%` top-1 match, `4.67×` faster at `B=8`) and fused `stage_b_qkrv_prep_rel` / `stage_c_qkrv_silu_rel` (`20 µs → 8.0 µs`) in `inkling_v100/csrc/dfly2_ops.cu`.
- **Inkling-2-Mini serving kernel upgrades (`inkling-v100`, now 18 zero-spill extensions)**:
  - Fused single-launch `fp8_qpn8_linear_qkv3` in `fp8_dense.cu` (`-30 µs` per visit across 48 visits/step = `-1.45 ms/step`, bit-exact parity) with online `INKLING_FP8_DENSE_PATH=auto` default (`INKLING_FP8_TIERS=attn`, keeping target `lm_head` exact FP16 with zero external file required).
  - NaN-sentinel 1-shot NVLink P2P AllReduce in `all_reduce_conv_mix.cu` (`14.6 µs` at `T=1`, `15.8 µs` at `T=8`, CUDA-graph safe without epoch counter sync).
  - Lifts Inkling-2-Mini `FP8` `DFly2-KV` to `412.0 tok/s` `S=16` agentic (`53.1 t/s/u`, `2.33×` stock `v1.5.5b`), `9,647 tok/s` `1×4K` prefill, and `2,199.4 tok/s` `C=32` `20K` mixed decode (`tau=2.568`).

### Removed
- **Deprecated `MTP4` drafter hooks in `q27fuse`**: removed `tail_mtp.py`, `EagleSpeculator` hooks in `spec_k.py` and `tail.py` (`alias`, `noseed`, `nodec`, `dupg`), `MTPRefinedHead` patching in `draftscreen.py`, and the `SPEC=mtp4` branch in `tools/serve_q27.sh`.
- **Deprecated `DSpark7` drafter in `inkling-v100`**: removed `inkling_v100/dspark.py`, `inkling_v100/speculator.py`, `Inkling2DSparkConfig` in `configs.py`, `tools/prepare_dspark.py`, `weights/inkling2-mini/dspark_draft/`, and `DSPARK_DIR` in `tools/serve_inkling.sh`.

### Fixed
- Fixed `q27fuse` `Route B2` mixed prefill/decode across `ts_qjl2.py`, `k6v4.py`, and `k8v4.py` to read authoritative device `attn_metadata.seq_lens` rather than `v1.5.5b`'s async speculative `seq_lens_cpu` upper bound (preventing trailing uninitialized KV slice reads on draft rejections during concurrent prefill+decode).
- Fixed `TS-QJL2(K6V4)` Tier-1/Tier-2 cache coherence in `q27fuse/csrc/attn_ts_qjl2_mq.cu`, `q27fuse/ts_qjl2.py`, and `inkling_v100/csrc/attn_rel_ts_qjl2.cu`:
  - Eliminated cross-chunk unaligned partial sub-page stale hits by invalidating hot-cache entries in `prep_write` / `scatter_write` on prefill or `sub_off == 0` and delegating hot-slot allocation exclusively to `stage15` (keeping write-through on decode `sub_off = 1..15`).
  - Added async `PartialPrefixCache` CoW block mirroring (`ts_qjl2_copy_blocks` via `KVBlockZeroer.copy_block_ids`) to copy `host_k6v4[src -> dst]` and invalidate `hot_map[dst]` on partial prefix hits.
  - Added `O(1)` per-zone full-generation bailout (`hot_cursors[4..6]`), local `__ldcg` clock-hand scanning, and owner+signature pre-checking in `try_pin_hit` / `gather_dequant` / `pf_wmma` (`0` bytes register spills across all kernels).
- Fixed `q27fuse` hybrid target vs drafter DirectPush routing (`Q27_DP_MLP=0`, `Q27_DP_FP8=0` default; Stage B DirectPush gated to `N6 > 64`) to avoid low-`M` 4-peer `st.volatile` overhead on `H=5120` target layers.
- Fixed `inkling_v100/dfly2.py` `w4_linear_gated` padded-width argument (`_n_pad`), `recv_tok_only` batch argument (`B`), and `tp4_dp_cuda.py` idempotent init guard.
- Updated `packages/q27fuse/build.sh` and `packages/inkling-v100/build.sh` to AOT-build all V2 extensions (`dfly2_w4`, `tp4_dp`, `dfly2_screen`).

---

## [v0.2.0] — 2026-12-01

### Added
- **Zero-calibration `TurboQuant K6V4` paged KV cache (`attn_k6v4_mq.cu`, `attn_rel_k6v4.cu`)**: `336 B/tok` (`H_256` / `H_128` randomized Hadamard rotation, 6-bit Lloyd-Max `K6` + 4-bit Lloyd-Max `V4`, zero-SMEM warp-shuffle LUTs, `0` spills, default Exact-FP8 V sinks/recent side-pool) yielding `+62.5%` (`1.08M`) KV on Q27 and `+32.4%` (`1.75M` / `2.61M` w/ ELR) on Inkling with `36/36` RULER @ `80K`.
- **Tiered Two-Stage `TS-QJL2(K6V4)` KV cache & host-RAM offloading (`attn_ts_qjl2_mq.cu`, `attn_rel_ts_qjl2.cu`)**: `144–160 B/tok` GPU VRAM Stage-1 index (`3.41×` → `2.28M` Q27; `2.59M` / `3.42M` w/ ELR Inkling) + Tier-1 GPU Hot-Page `K6V4` LRU cache + Tier-2 zero-copy mapped pinned Host-RAM `K6V4` mirror (`cudaHostAllocMapped`, zero CPU sync, CUDA-graph safe, `36/36` RULER @ `80K`), plus native `--kv-offloading-backend native` integration with `RingAPC` and `q27fuse.apc`.
- **Zero-calibration `K8V4` paged KV cache (`attn_k8v4_mq.cu`, `attn_rel_k8v4.cu`)**: `400 B/tok` exact FP8 `K8` + symmetric group-32 `INT4` `V4` (+ optional `H_32` V rotation and Exact-FP8 Sinks/Recent).
- **Zero-KV `DFly2-KV` promoted to default drafter** for both Qwen3.8-27B and Inkling-2-Mini (0 B draft KV, zero draft prefill, fused single-AR Stage C token+embed exchange, draft-only `W4` `lm_head` on Inkling).
- **Faster prefill kernels**: WMMA relative-bias prefill (`attn_rel_pf_wmma.cu`), 2-pass FP32 `attn_res`, zero-copy strided `loop_blend`, `chunk_cap=4096` NVFP4 MoE prefill, and Q27 short/packed `H_32` prefill (`mlp_short.cu`, `fp8_short.cu`, `pk_h32.cu`).
- **Volta V100 ops & tuning utilities (`tools/v100-ops/`)**: HBM2 `1053 MHz` unlock workflow documentation (`docs/v100-ops.md`), card-to-card power-knee sweep & TP-matched power balancer (`v100_power_balance.py`), warm-VRAM idle SM-clock governor (`v100-idle-governor.c`), and two-tier ECC-off health canary + full-VRAM scrub (`v100_health_guard.py`, `v100_mem_scrub.py`).

### Removed
- Removed experimental `GLA-g4` (`attn_gla_mq.cu`, `attn_rel_gla.cu`, `gla.py`, calibration/distillation scripts, and LFS weights) in favor of zero-calibration `TurboQuant K6V4` and tiered `TS-QJL2(K6V4)`.

### Fixed
- Fixed `inkling-v100` `RingAPC` core tracker GPU/CPU offload slot double-counting (`b0f2259`).
- Fixed `q27fuse.apc` multi-turn `S≥12` hybrid prefix-cache eviction cliff via pure-LRU eviction, turn-tail consume-on-hit, demand reclamation, and `Q27_DECODE_CKPT=0`.
