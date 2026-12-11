# Honeycomb Reference Testbench Traces & Golden Baselines

Sanitized, lightweight (`< 1 MB` total) serving traces and benchmark JSON baselines verified automatically in CI by [`test_traces.py`](test_traces.py).

| Directory | Contents | Key Invariants Verified in CI |
|---|---|---|
| [`mccall_live_20261207T072400Z/`](mccall_live_20261207T072400Z/) | 12-agent collaborative Three.js live swarm trace (`meta.json`, 38× 10s windows in `vllm_timeline.jsonl`, Prometheus `metrics.prom`) | 0 preemptions, 120 requests, `78.9%` prefix hit, Prometheus conservation (`local_cache_hit + local_compute == prompt_tokens_total`), and the `B=7 → B=9..12` `B_pad=16` step-time cliff |
| [`tokenspeed_nvfp4/`](tokenspeed_nvfp4/) | Uncapped 4× V100 TP4/EP4 NVFP4 QSA community benchmark snapshot (`summary.json`, `metrics.prom`) | `1.58M` GPU KV capacity, 0 preemptions, exact `tau = accepted / drafts + 1 = 2.707` match vs Prometheus |
| [`convex_hull_v161/`](convex_hull_v161/) | 13 swarm-regime JSON runs comparing `1Cat-vLLM v1.6.0` vs `v1.6.1` across Q4S (`Q6_K_XL`, `Q8_K_XL`, `NVFP4`), Q27, and Inkling-2-Mini | Zero coherence failures (`bad == 0`), `>25%` `B=12` throughput gain from `v1.6.1` + adaptive `spec_k` |
| [`kv_offload_s_gg_c/`](kv_offload_s_gg_c/) | 6 `S >> C` multi-session tiered KV offload JSON runs (Q4S baseline/Tier-1 DRAM/Tier-2 Flash Ring/warm restart, Q27 baseline/Tier-2) | `100%` multi-needle recall (`40/40` Q4S, `28/28` Q27), 0 preemptions, `>4×` Round-2 TTFT reduction with Tier-1/Tier-2 offload (`≥90%` ext cache hits on Q4S) |
| [`v100_sm_split/`](v100_sm_split/) | Power-capped (`229 W`) vs uncapped (`300 W`) Volta `52 KiB` SM-splitting microbenchmarks & `q4sfuse` PLE/QSA Host-UVA overlap JSONs | Disjoint SMIDs, Exp 3C `>40%` wall-time win @ `229 W`, `q4sfuse` QSA prefill `8c + 52 KiB SMEM` beats `8c + 0 B SMEM` at `M=4096/8192` |
| [`card_results_v160/`](card_results_v160/) | 45 compact `v1.6.0` (`v0.3.0b`) 4-panel performance card baselines across Q4S, Q27, and Inkling-2-Mini | Schema validity and positive KV/panel metrics |
| [`card_results_v031/`](card_results_v031/) | 28 compact `v1.6.1` (`v0.3.1`) 4-panel performance card baselines across Q4S NVFP4, Q4S GGUF (`UD-Q6_K_XL` / `Q8_0` / `UD-Q8_K_XL`), Q27, and Inkling-2-Mini | Full 28-file completeness, schema validity, and headline `v0.3.1` throughput & KV capacity invariants |
