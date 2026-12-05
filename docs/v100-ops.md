# Volta (`sm_70`) V100 Hardware Tuning, Power Balancing & ECC-Off Health Ops

Practical host-level utilities under [`tools/v100-ops/`](../tools/v100-ops/) providing Honeycomb's **recommended default serving profile** for multi-GPU Tesla V100-SXM2 / PCIe nodes: `1053 MHz` HBM2 clock unlock via [`FBR-RAM-Downloader`](https://github.com/FBR-ROM/FBR-RAM-Downloader), ECC disabled, TP-matched power limits, warm-VRAM idle SM governance, and two-tier automated canary + full-VRAM scrubbing.

LLM inference workloads are memory-bandwidth-bound and tolerant of ECC-off operation when paired with automated golden-prompt canaries, periodic ECC host-RAM prefix-cache demotion, and multi-day full-VRAM scrubs. All Honeycomb `1Cat-vLLM v1.5.5b` reference benchmarks run on this `1053 MHz` profile.

---

## 1. HBM2 Clock Unlock (`1053 MHz`, +20% Bandwidth) & ECC Safety

Standard Tesla V100 cards cap HBM2 at `877.5 MHz` (`NDIV=65`, `~849 GB/s` STREAM Triad) while V100S silicon runs `1107 MHz` (`NDIV=82`). Raising V100-SXM2-16GB cards to `1053 MHz` (`NDIV=78`, `+20%` → **`~1,019 GB/s`** per card / **`4.08 TB/s`** across 4× V100) via `v100-unlock apply` is volatile (BAR0 `0x98BC98` only — never writes VBIOS/InfoROM).

> **Important (Volta Dynamic Page Retirement):** With ECC enabled, any Double-Bit Error (DBE) or repeated Single-Bit Errors (SBE) from an unstable HBM2 clock permanently retire 64 KiB pages into the GPU's non-volatile InfoROM (hard cap: 64 pages total). Before raising HBM2 clocks, disable ECC (`sudo nvidia-smi -e 0` + `sudo nvidia-smi -r` or reboot) and qualify every GPU under sustained full-VRAM load with [`v100_mem_scrub.py`](../tools/v100-ops/v100_mem_scrub.py). Because V100 HBM2 uses dedicated sideband ECC storage, disabling ECC does not change usable VRAM (`16,384 MiB`).

---

## 2. Card-to-Card Power-Knee Sweep & TP-Matched Power Balancing

[`tools/v100-ops/v100_power_balance.py`](../tools/v100-ops/v100_power_balance.py) sweeps uniform power limits simultaneously across all GPUs on both prefill-like FP16 Tensor Core GEMM and saturated decode-like MLP workloads, exposing per-card silicon binning and efficiency knees.

In tensor-parallel (`-tp 4`) serving, every AllReduce barrier waits on the **slowest** GPU. Rather than lowering the worst-binning card, `v100_power_balance.py balance --target-pl <W>` lowers the **faster-binning cards** to match the bottleneck card's throughput — saving watts and normalizing thermals with ~0% TP AllReduce loss:

```sh
# Read-only power-limit knee sweep (restores original limits on exit):
python3 tools/v100-ops/v100_power_balance.py sweep --enable-pm

# Sweep, compute bin-matched per-BDF power limits around 250 W, verify live,
# apply them, and generate /usr/local/sbin/v100-startup-tune.sh:
sudo python3 tools/v100-ops/v100_power_balance.py balance \
  --target-pl 250 --apply \
  --emit-script /usr/local/sbin/v100-startup-tune.sh
```

**Reference measurement on 4× V100-SXM2-16GB (`1053 MHz` HBM2):**
- Efficiency knee sits right at **`250 W`** (`0.320 TFLOPS/W`; below `240 W` the weakest bin drops sharply).
- Bin-matching (`244 / 250 / 232 / 250 W` = **`976 W`** vs `1,200 W` stock, **`-18.7%`** peak draw) aligns all 4 cards within **`0.85%`** on prefill (`80.2–80.9 TFLOPS`, `1138–1144 MHz`) and **`0.5%`** on decode (`878–883 GB/s`), saving `24 W` free over uniform `250 W` and cutting the hottest golden-bin card from `50 °C` to `41 °C`.
- **Note:** Persistence mode (`nvidia-smi -pm 1`) is required so `nvidia-smi -pl` does not reset between invocations (Ubuntu's default `nvidia-persistenced.service` passes `--no-persistence-mode`).

---

## 3. Warm-VRAM Idle SM-Clock Governor (`-59 W` Idle Savings)

Holding an open CUDA context (e.g. vLLM with `14 GiB`/GPU resident) forces NVIDIA's driver on V100 to pin SM clocks at `1312 MHz` (`~58.5 W/card`, `~232 W` total) even at 0% utilization.

[`tools/v100-ops/v100-idle-governor.c`](../tools/v100-ops/v100-idle-governor.c) is a tiny (~22 KB) NVML daemon that:
- Locks SM clocks to `135 MHz` (`nvmlDeviceSetGpuLockedClocks`) after `V100_IDLE_SEC=15` seconds of `0%` GPU & memory utilization across all GPUs, dropping 4× V100 warm-VRAM idle power from **`~232 W` → `~174 W`** (`-58 W`, matching cold-empty hardware floor) with VRAM 100% warm and `1053 MHz` HBM2 untouched.
- Wakes all GPUs **in parallel via pthreads** on any `util > 0%` (polled every `30 ms`) or `+5 W` per-card power rise (polled every `150 ms`), adding only ~`25–90 ms` TTFT on the first request after idle (`0 ms` once awake).
- Always unlocks clocks on exit/signal and via systemd `ExecStopPost=-/usr/bin/nvidia-smi -rgc`.

---

## 4. Two-Tier ECC-Off Health Canary, KV DRAM Demotion & Multi-Day Scrub

When running ECC off for multi-day uptime, [`tools/v100-ops/v100_health_guard.py`](../tools/v100-ops/v100_health_guard.py) + [`tools/v100-ops/v100_mem_scrub.py`](../tools/v100-ops/v100_mem_scrub.py) provide cheap statistical + full-memory protection via two systemd timers:

1. **Tier 1 — Sparse Idle-Gated Canary (`v100-health-canary.timer`, every 4 h, ~2–3 s):**
   - Strictly idle-gated on vLLM `/metrics` (`num_requests_running == 0` & `num_requests_waiting == 0`); skips cleanly if busy or if no server is listening on `VLLM_URL`.
   - Checks `journalctl -k` for new `NVRM: Xid`/`SXid` events and verifies hardware-metered HBM2 clocks (`v100-unlock status`).
   - **Configurable GPU KV Prefix-Cache Lifetime → ECC System DRAM Demotion (`KV_MAX_AGE_HOURS=24`):** When GPU KV cache age exceeds `KV_MAX_AGE_HOURS`, calls `POST /reset_prefix_cache?reset_external=false` while idle. This clears aged un-ECC'd GPU VRAM prefix blocks while keeping vLLM's 64 GiB **ECC-protected host system DRAM offload cache** (`--kv-offloading-backend native`) warm and intact so future hits re-hydrate pristine KV over PCIe. *(Requires `VLLM_SERVER_DEV_MODE=1`; only enable on private LAN / reverse-proxied endpoints that do not expose dev routers publicly.)*
   - Runs 4 diverse greedy+logprobs prompts (math, code, JSON, prose) + 1 fresh-nonce uncached KV prompt against golden references recorded on clean boot. Retries once on mismatch to separate transient glitches from persistent weight/KV/CUDA-graph corruption, escalating to Tier 2 scrub on persistent failure.

2. **Tier 2 — Multi-Day Idle-Gated Full-VRAM Scrub & Cold Re-Init (`v100-mem-scrub.timer`, every 4 days at `04:00`):**
   - Waits for continuous idle (`SCRUB_IDLE_HOLD_SEC=60`, deferring cleanly if busy) and **never disturbs unmanaged/manual GPU processes** (compares `nvidia-smi` compute PIDs against the managed systemd user service).
   - Stops the active managed vLLM service, runs `v100_mem_scrub.py` across all GPUs (~`14 GiB/GPU` solid/alternating/address-walking patterns + thermal soak + deterministic `4096³` FP16 Tensor Core GEMM SHA-256 check), then restarts vLLM to reload pristine weights and re-capture fresh CUDA graphs from disk.
   - Logs structured JSONL telemetry to `/var/log/v100-smi/health.jsonl` and critical alerts to `/var/log/v100-smi/events.log`. Clock rollback (`v100-unlock restore`) is **off by default** (`FALLBACK_TO_STOCK=0`); set `FALLBACK_TO_STOCK=1` in `/etc/default/v100-health` if you want automatic fallback on scrub error.

---

## Quick Install

```sh
sudo tools/v100-ops/install.sh
sudoedit /etc/default/v100-health          # tune KV_MAX_AGE_HOURS, VLLM_URL, VLLM_USER, etc.
systemctl list-timers 'v100-*'
```
