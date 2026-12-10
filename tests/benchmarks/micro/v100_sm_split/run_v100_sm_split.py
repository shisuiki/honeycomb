#!/usr/bin/env python3
"""Profiled Volta V100 Power-Capping & Spatial SM-Splitting Benchmark Suite.

Compiles bench_v100_sm_split.cu for sm_70 and runs 3 experiments modeled on
UW SyFi Lab ("The Missing Term in Speed of Light", Dec 2026) under real V100
power caps (e.g. 228 W daily bin-matched vs 300 W stock):

  Exp 1: MMA spike duration sweep (20/50/100/250/500 ms) — Random vs Zero data,
         measuring TFLOP/s, SM clock step-down, peak power, and recovery hangover.
  Exp 2: SM-count sweep (N = 32..80 SMs, 500 ms spike) — finds V100 power-knee SM count.
  Exp 3: Spatial SM-splitting colocation (exact 1 CTA/SM via 52 KiB dynamic SMEM,
         hardware-verified disjoint %smid sets):
           3A: HMMA + L2-resident GEMV (4 MiB < 6 MiB L2, SM/L2 clock domain)
           3B: HMMA + HBM2-streaming NVFP4-unpack GEMV (128 MiB >> 6 MiB L2, HBM2 clock domain)
           3C: HMMA + Host-UVA PCIe read (32 MiB mapped pinned host, PLE/refine-like)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import threading
import time
from typing import Any

import torch


class NVMLSampler:
    """5 ms background NVML sampler for instantaneous SM clock, power (W), and temp."""

    def __init__(self, nvml_gpu_index: int, interval_s: float = 0.005) -> None:
        self._lib = ctypes.CDLL("libnvidia-ml.so.1")
        assert self._lib.nvmlInit_v2() == 0
        self._handle = ctypes.c_void_p()
        assert self._lib.nvmlDeviceGetHandleByIndex_v2(
            ctypes.c_uint(nvml_gpu_index), ctypes.byref(self._handle)
        ) == 0
        self._interval = interval_s
        self._stop = False
        self._samples: list[tuple[float, int, float, int]] = []  # (t_s, sm_mhz, pwr_w, temp_c)
        self._thread: threading.Thread | None = None

    def read_once(self) -> tuple[int, float, int]:
        clk = ctypes.c_uint(0)
        pwr = ctypes.c_uint(0)
        tmp = ctypes.c_uint(0)
        self._lib.nvmlDeviceGetClockInfo(self._handle, ctypes.c_uint(1), ctypes.byref(clk))  # 1 = SM
        self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pwr))
        self._lib.nvmlDeviceGetTemperature(self._handle, ctypes.c_uint(0), ctypes.byref(tmp))
        return int(clk.value), float(pwr.value) / 1000.0, int(tmp.value)

    def start(self) -> None:
        self._samples = []
        self._stop = False
        t0 = time.perf_counter()

        def _loop() -> None:
            while not self._stop:
                c, p, t = self.read_once()
                self._samples.append((time.perf_counter() - t0, c, p, t))
                time.sleep(self._interval)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[tuple[float, int, float, int]]:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return list(self._samples)

    def shutdown(self) -> None:
        try:
            self._lib.nvmlShutdown()
        except Exception:
            pass


def compile_lib(cu_path: str, so_path: str) -> ctypes.CDLL:
    if (not os.path.exists(so_path)) or (os.path.getmtime(cu_path) > os.path.getmtime(so_path)):
        cmd = [
            "nvcc", "-O3", "-arch=sm_70", "--shared", "-Xcompiler", "-fPIC",
            cu_path, "-o", so_path,
        ]
        print("Compiling:", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(so_path)
    lib.hc_init_sm_split_attrs.restype = ctypes.c_int

    lib.hc_launch_mma_spike.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong, ctypes.c_void_p,
    ]
    lib.hc_launch_mma_fixed.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.hc_launch_l2_fixed.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.hc_launch_hbm_fixed.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.hc_launch_uva_fixed.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.hc_alloc_mapped_host.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
    ]
    lib.hc_free_mapped_host.argtypes = [ctypes.c_void_p]
    assert lib.hc_init_sm_split_attrs() == 0
    return lib


def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    n_sms_total = int(props.multi_processor_count)
    print(f"Device: {props.name} ({n_sms_total} SMs), NVML idx={args.nvml_gpu}, tag={args.tag}", flush=True)

    cu_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_v100_sm_split.cu")
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libv100_sm_split.so")
    lib = compile_lib(cu_path, so_path)
    nvml = NVMLSampler(args.nvml_gpu, interval_s=0.005)

    # Allocate random and zero FP16 tiles for MMA (16 warps x 256 elems = 4096 halfs)
    g = torch.Generator(device=dev).manual_seed(1234)
    a_rand = ((torch.rand((16 * 256,), device=dev, generator=g) * 0.5 + 0.5) *
              (torch.randint(0, 2, (16 * 256,), device=dev, generator=g).float() * 2.0 - 1.0)).half()
    b_rand = ((torch.rand((16 * 256,), device=dev, generator=g) * 0.5 + 0.5) *
              (torch.randint(0, 2, (16 * 256,), device=dev, generator=g).float() * 2.0 - 1.0)).half()
    a_zero = torch.zeros_like(a_rand)
    b_zero = torch.zeros_like(b_rand)

    # Partner buffers
    l2_n_f4 = 262144  # 4 MiB (fits inside V100 6 MiB L2)
    l2_buf_rand = torch.randn((l2_n_f4 * 4,), device=dev, dtype=torch.float32)
    l2_buf_zero = torch.zeros_like(l2_buf_rand)

    hbm_n_u4 = 8388608  # 128 MiB (>> 6 MiB L2)
    hbm_buf_rand = torch.randint(0, 2**31 - 1, (hbm_n_u4 * 4,), device=dev, dtype=torch.int32)
    hbm_buf_zero = torch.zeros_like(hbm_buf_rand)

    uva_n_f4 = 8388608  # 128 MiB mapped pinned host RAM (zero L2 aliasing across 80 SMs)
    uva_bytes = uva_n_f4 * 16
    uva_hp = ctypes.c_void_p()
    uva_dp = ctypes.c_void_p()
    assert lib.hc_alloc_mapped_host(ctypes.byref(uva_hp), ctypes.byref(uva_dp), uva_bytes) == 0
    ctypes.memset(uva_hp, 0x3D, uva_bytes)

    sink = torch.zeros((n_sms_total * 512,), device=dev, dtype=torch.float32)
    ops_t = torch.zeros((1,), device=dev, dtype=torch.int64)
    ctr_mma = torch.zeros((1,), device=dev, dtype=torch.int32)
    ctr_aux = torch.zeros((1,), device=dev, dtype=torch.int32)
    smids_mma = torch.full((n_sms_total,), -1, device=dev, dtype=torch.int32)
    smids_aux = torch.full((n_sms_total,), -1, device=dev, dtype=torch.int32)

    st_a = torch.cuda.Stream(device=dev)
    st_b = torch.cuda.Stream(device=dev)
    ev0 = torch.Event(enable_timing=True)
    ev1 = torch.Event(enable_timing=True)

    results: dict[str, Any] = {"tag": args.tag, "gpu": props.name, "n_sms": n_sms_total}

    try:
        # Warmup GPU to P0 max clock
        ops_t.zero_()
        lib.hc_launch_mma_spike(
            n_sms_total, a_zero.data_ptr(), b_zero.data_ptr(),
            sink.data_ptr(), ops_t.data_ptr(), smids_mma.data_ptr(),
            50_000_000, st_a.cuda_stream,
        )
        torch.cuda.synchronize()
        time.sleep(0.25)

        # =====================================================================
        # EXP 1: MMA Spike Duration Sweep (20, 50, 100, 250, 500 ms) + Recovery
        # =====================================================================
        print("\n=== EXP 1: V100 MMA Spike Duration Sweep (Random vs Zero, pre-boosted 1530 MHz) ===", flush=True)
        exp1 = []
        for dur_ms in (20, 50, 100, 250, 500):
            row: dict[str, Any] = {"dur_ms": dur_ms}
            for kind, (ta, tb) in (("zero", (a_zero, b_zero)), ("rand", (a_rand, b_rand))):
                # Pre-boost cleanly to P0 1530 MHz using a cool 16-SM zero kernel (<90W)
                # so the spike starts at full 1530 MHz (not cold 1312 MHz base clock).
                time.sleep(0.15)
                ops_t.zero_()
                assert lib.hc_launch_mma_spike(
                    16, a_zero.data_ptr(), b_zero.data_ptr(),
                    sink.data_ptr(), ops_t.data_ptr(), smids_mma.data_ptr(),
                    120_000_000, st_a.cuda_stream,
                ) == 0
                st_a.synchronize()
                ops_t.zero_()
                smids_mma.fill_(-1)
                nvml.start()
                t_start = time.perf_counter()
                with torch.cuda.stream(st_a):
                    ev0.record(st_a)
                    rc = lib.hc_launch_mma_spike(
                        n_sms_total, ta.data_ptr(), tb.data_ptr(),
                        sink.data_ptr(), ops_t.data_ptr(), smids_mma.data_ptr(),
                        int(dur_ms * 1_000_000), st_a.cuda_stream,
                    )
                    assert rc == 0
                    ev1.record(st_a)
                st_a.synchronize()
                spike_s = time.perf_counter() - t_start
                # Read spike WMMA op count BEFORE launching post-spike recovery kernel!
                actual_ms = ev0.elapsed_time(ev1)
                total_wmmas = int(ops_t.item())
                # Keep a cool 16-SM zero kernel running for 180 ms post-spike to measure
                # clock recovery hangover while staying in P0 (prevents idle drop to 1312 MHz)!
                assert lib.hc_launch_mma_spike(
                    16, a_zero.data_ptr(), b_zero.data_ptr(),
                    sink.data_ptr(), ops_t.data_ptr(), smids_mma.data_ptr(),
                    180_000_000, st_a.cuda_stream,
                ) == 0
                st_a.synchronize()
                samples = nvml.stop()

                # 1 WMMA 16x16x16 = 2 * 16 * 16 * 16 = 8192 FLOPs
                tflops = (total_wmmas * 8192.0) / (actual_ms * 1e-3) / 1e12

                in_spike = [s for s in samples if s[0] <= spike_s]
                post_spike = [s for s in samples if s[0] > spike_s]
                clk_min = min((s[1] for s in in_spike), default=0)
                clk_end = in_spike[-1][1] if in_spike else 0
                pwr_max = max((s[2] for s in in_spike), default=0.0)
                pwr_mean = statistics.mean(s[2] for s in in_spike) if in_spike else 0.0
                # Recovery time to >= 95% of 1530 MHz (1453 MHz) after spike end
                rec_ms = 0.0
                if clk_end < 1453:
                    rec_t = next((s[0] - spike_s for s in post_spike if s[1] >= 1453), 0.20)
                    rec_ms = rec_t * 1000.0

                row[kind] = {
                    "tflops": round(tflops, 2),
                    "actual_ms": round(actual_ms, 2),
                    "clk_min_mhz": clk_min,
                    "clk_end_mhz": clk_end,
                    "pwr_mean_w": round(pwr_mean, 1),
                    "pwr_max_w": round(pwr_max, 1),
                    "recovery_95pct_ms": round(rec_ms, 1),
                }
            loss_pct = 100.0 * (1.0 - row["rand"]["tflops"] / max(1e-6, row["zero"]["tflops"]))
            row["cap_loss_pct"] = round(loss_pct, 2)
            exp1.append(row)
            print(
                f"  T={dur_ms:3d}ms | zero={row['zero']['tflops']:6.2f} TF ({row['zero']['clk_min_mhz']}MHz, {row['zero']['pwr_max_w']:5.1f}W) | "
                f"rand={row['rand']['tflops']:6.2f} TF ({row['rand']['clk_min_mhz']}MHz, {row['rand']['pwr_max_w']:5.1f}W, rec={row['rand']['recovery_95pct_ms']:4.0f}ms) | "
                f"cap_loss={loss_pct:5.2f}%",
                flush=True,
            )
        results["exp1_spike_duration"] = exp1
        if args.only_exp1:
            return results

        # =====================================================================
        # EXP 2: SM-Count Sweep (32..80 SMs, 500 ms spike, Random data)
        # =====================================================================
        print("\n=== EXP 2: V100 SM-Count Power-Knee Sweep (500 ms Random MMA) ===", flush=True)
        exp2 = []
        for n_sm in (32, 40, 48, 56, 64, 72, 80):
            time.sleep(0.30)
            ops_t.zero_()
            smids_mma.fill_(-1)
            nvml.start()
            t_start = time.perf_counter()
            with torch.cuda.stream(st_a):
                ev0.record(st_a)
                assert lib.hc_launch_mma_spike(
                    n_sm, a_rand.data_ptr(), b_rand.data_ptr(),
                    sink.data_ptr(), ops_t.data_ptr(), smids_mma.data_ptr(),
                    500_000_000, st_a.cuda_stream,
                ) == 0
                ev1.record(st_a)
            st_a.synchronize()
            spike_s = time.perf_counter() - t_start
            samples = nvml.stop()
            actual_ms = ev0.elapsed_time(ev1)
            tflops = (int(ops_t.item()) * 8192.0) / (actual_ms * 1e-3) / 1e12
            unique_sms = len(set(smids_mma[:n_sm].cpu().tolist()))
            in_sp = [s for s in samples if 0.05 <= s[0] <= spike_s]
            clk_mean = statistics.mean(s[1] for s in in_sp) if in_sp else 0.0
            clk_min = min((s[1] for s in in_sp), default=0)
            pwr_mean = statistics.mean(s[2] for s in in_sp) if in_sp else 0.0
            pwr_max = max((s[2] for s in in_sp), default=0.0)
            entry = {
                "n_sms": n_sm,
                "unique_smids": unique_sms,
                "tflops": round(tflops, 2),
                "tflops_per_sm": round(tflops / n_sm, 3),
                "clk_mean_mhz": round(clk_mean, 1),
                "clk_min_mhz": clk_min,
                "pwr_mean_w": round(pwr_mean, 1),
                "pwr_max_w": round(pwr_max, 1),
            }
            exp2.append(entry)
            print(
                f"  SMs={n_sm:2d} (uniq={unique_sms:2d}) | {tflops:6.2f} TF ({tflops/n_sm:.3f} TF/SM) | "
                f"clk mean={clk_mean:6.1f} min={clk_min:4d} MHz | pwr mean={pwr_mean:5.1f} max={pwr_max:5.1f} W",
                flush=True,
            )
        results["exp2_sm_sweep"] = exp2

        # =====================================================================
        # EXP 3: Spatial SM-Splitting Colocation (Sequential 80->80 vs Split N / 80-N)
        #   Auto-calibrate MMA and each Partner so solo ≈ 180-220 ms on 80 SMs
        #   (using fixed tile counts if passed via --fixed-calib, or fresh calib).
        # =====================================================================
        target_solo_ms = 200.0
        mma_inner = 200
        # Calibrate MMA solo on 80 SMs (rand)
        ctr_mma.zero_()
        with torch.cuda.stream(st_a):
            ev0.record(st_a)
            assert lib.hc_launch_mma_fixed(
                n_sms_total, a_rand.data_ptr(), b_rand.data_ptr(),
                sink.data_ptr(), ctr_mma.data_ptr(), 320, mma_inner,
                smids_mma.data_ptr(), st_a.cuda_stream,
            ) == 0
            ev1.record(st_a)
        st_a.synchronize()
        cal_mma_ms = max(1.0, ev0.elapsed_time(ev1))
        mma_tiles = max(160, int(round(320 * (target_solo_ms / cal_mma_ms) / 80.0)) * 80)

        # Calibrate each partner solo on 80 SMs (rand) unless fixed in args
        def _calib_partner(pkind: str, probe_tiles: int, p_param: int) -> tuple[int, float]:
            ctr_aux.zero_()
            with torch.cuda.stream(st_a):
                ev0.record(st_a)
                if pkind == "l2":
                    assert lib.hc_launch_l2_fixed(
                        n_sms_total, l2_buf_rand.data_ptr(), l2_n_f4, sink.data_ptr(),
                        ctr_aux.data_ptr(), probe_tiles, p_param, smids_aux.data_ptr(), st_a.cuda_stream,
                    ) == 0
                elif pkind == "hbm":
                    assert lib.hc_launch_hbm_fixed(
                        n_sms_total, hbm_buf_rand.data_ptr(), hbm_n_u4, sink.data_ptr(),
                        ctr_aux.data_ptr(), probe_tiles, p_param, smids_aux.data_ptr(), st_a.cuda_stream,
                    ) == 0
                else:
                    assert lib.hc_launch_uva_fixed(
                        n_sms_total, uva_dp.value, uva_n_f4, sink.data_ptr(),
                        ctr_aux.data_ptr(), probe_tiles, p_param, smids_aux.data_ptr(), st_a.cuda_stream,
                    ) == 0
                ev1.record(st_a)
            st_a.synchronize()
            ms = max(0.5, ev0.elapsed_time(ev1))
            scaled = max(160, int(round(probe_tiles * (target_solo_ms / ms) / 80.0)) * 80)
            return scaled, ms

        if args.work_spec:
            ws = json.loads(args.work_spec)
            mma_tiles = int(ws["mma_tiles"])
            l2_tiles = int(ws["l2_tiles"])
            hbm_tiles = int(ws["hbm_tiles"])
            uva_tiles = int(ws["uva_tiles"])
            print(f"\nUsing fixed work spec: {ws}", flush=True)
        else:
            l2_tiles, l2_probe_ms = _calib_partner("l2", 16000, 256)
            hbm_tiles, hbm_probe_ms = _calib_partner("hbm", 16000, 32768)
            uva_tiles, uva_probe_ms = _calib_partner("uva", 1600, 16384)
            print(
                f"\nAuto-calibrated ~200ms solo work (rand, 80 SMs): "
                f"mma_tiles={mma_tiles} (probe={cal_mma_ms:.1f}ms), "
                f"l2_tiles={l2_tiles} (probe={l2_probe_ms:.1f}ms), "
                f"hbm_tiles={hbm_tiles} (probe={hbm_probe_ms:.1f}ms), "
                f"uva_tiles={uva_tiles} (probe={uva_probe_ms:.1f}ms)",
                flush=True,
            )

        results["work_spec"] = {
            "mma_tiles": mma_tiles, "mma_inner": mma_inner,
            "l2_tiles": l2_tiles, "hbm_tiles": hbm_tiles, "uva_tiles": uva_tiles,
        }

        partners = [
            ("3A_L2_GEMV", "l2", l2_tiles, 256),           # L2-resident (4 MiB < 6 MiB L2, __ldcg)
            ("3B_HBM2_NVFP4_GEMV", "hbm", hbm_tiles, 32768),  # HBM2-streaming (128 MiB, 512 KiB/tile)
            ("3C_HOST_UVA_PCIE", "uva", uva_tiles, 16384),    # Host-UVA PCIe (128 MiB pinned, 256 KiB/tile)
        ]

        exp3: dict[str, Any] = {}
        splits = [80, 76, 72, 64, 56, 48, 40, 32]  # 80 = Sequential baseline!

        for pname, pkind, p_tiles, p_param in partners:
            print(f"\n=== EXP {pname}: Sequential (80->80) vs Spatial SM-Split ===", flush=True)
            partner_res = []
            for data_mode in ("rand", "zero"):
                ta, tb = (a_rand, b_rand) if data_mode == "rand" else (a_zero, b_zero)
                l2b = l2_buf_rand if data_mode == "rand" else l2_buf_zero
                hbmb = hbm_buf_rand if data_mode == "rand" else hbm_buf_zero
                seq_ms_ref = None
                for n_mma in splits:
                    n_aux = n_sms_total - n_mma
                    # Run 3 trials and take median for clean measurement
                    trial_ms = []
                    trial_mma_ms = []
                    trial_aux_ms = []
                    clk_means = []
                    pwr_means = []
                    disjoint_ok = True
                    for trial in range(3):
                        time.sleep(0.18)
                        ctr_mma.zero_()
                        ctr_aux.zero_()
                        smids_mma.fill_(-1)
                        smids_aux.fill_(-1)
                        nvml.start()
                        t0_w = time.perf_counter()

                        if n_mma == n_sms_total:
                            # Sequential: MMA on all 80 SMs, THEN Partner on all 80 SMs
                            ev_mid = torch.Event(enable_timing=True)
                            with torch.cuda.stream(st_a):
                                ev0.record(st_a)
                                assert lib.hc_launch_mma_fixed(
                                    n_sms_total, ta.data_ptr(), tb.data_ptr(),
                                    sink.data_ptr(), ctr_mma.data_ptr(), mma_tiles, mma_inner,
                                    smids_mma.data_ptr(), st_a.cuda_stream,
                                ) == 0
                                ev_mid.record(st_a)
                                if pkind == "l2":
                                    assert lib.hc_launch_l2_fixed(
                                        n_sms_total, l2b.data_ptr(), l2_n_f4, sink.data_ptr(),
                                        ctr_aux.data_ptr(), p_tiles, p_param, smids_aux.data_ptr(), st_a.cuda_stream,
                                    ) == 0
                                elif pkind == "hbm":
                                    assert lib.hc_launch_hbm_fixed(
                                        n_sms_total, hbmb.data_ptr(), hbm_n_u4, sink.data_ptr(),
                                        ctr_aux.data_ptr(), p_tiles, p_param, smids_aux.data_ptr(), st_a.cuda_stream,
                                    ) == 0
                                else:
                                    assert lib.hc_launch_uva_fixed(
                                        n_sms_total, uva_dp.value, uva_n_f4, sink.data_ptr(),
                                        ctr_aux.data_ptr(), p_tiles, p_param, smids_aux.data_ptr(), st_a.cuda_stream,
                                    ) == 0
                                ev1.record(st_a)
                            st_a.synchronize()
                            ms = ev0.elapsed_time(ev1)
                            mma_ms = ev0.elapsed_time(ev_mid)
                            aux_ms = ev_mid.elapsed_time(ev1)
                        else:
                            # Spatial Colocation: MMA on N_mma SMs || Partner on (80 - N_mma) SMs!
                            ev_start = torch.Event(enable_timing=True)
                            ev_done_a = torch.Event(enable_timing=True)
                            ev_done_b = torch.Event(enable_timing=True)
                            ev_end = torch.Event(enable_timing=True)
                            ev_start.record(st_a)
                            st_b.wait_event(ev_start)
                            with torch.cuda.stream(st_a):
                                assert lib.hc_launch_mma_fixed(
                                    n_mma, ta.data_ptr(), tb.data_ptr(),
                                    sink.data_ptr(), ctr_mma.data_ptr(), mma_tiles, mma_inner,
                                    smids_mma.data_ptr(), st_a.cuda_stream,
                                ) == 0
                                ev_done_a.record(st_a)
                            with torch.cuda.stream(st_b):
                                if pkind == "l2":
                                    assert lib.hc_launch_l2_fixed(
                                        n_aux, l2b.data_ptr(), l2_n_f4, sink.data_ptr(),
                                        ctr_aux.data_ptr(), p_tiles, p_param, smids_aux.data_ptr(), st_b.cuda_stream,
                                    ) == 0
                                elif pkind == "hbm":
                                    assert lib.hc_launch_hbm_fixed(
                                        n_aux, hbmb.data_ptr(), hbm_n_u4, sink.data_ptr(),
                                        ctr_aux.data_ptr(), p_tiles, p_param, smids_aux.data_ptr(), st_b.cuda_stream,
                                    ) == 0
                                else:
                                    assert lib.hc_launch_uva_fixed(
                                        n_aux, uva_dp.value, uva_n_f4, sink.data_ptr(),
                                        ctr_aux.data_ptr(), p_tiles, p_param, smids_aux.data_ptr(), st_b.cuda_stream,
                                    ) == 0
                                ev_done_b.record(st_b)
                            st_a.wait_event(ev_done_b)
                            ev_end.record(st_a)
                            st_a.synchronize()
                            ms = ev_start.elapsed_time(ev_end)
                            mma_ms = ev_start.elapsed_time(ev_done_a)
                            aux_ms = ev_start.elapsed_time(ev_done_b)
                            if trial == 0:
                                s_m = set(smids_mma[:n_mma].cpu().tolist())
                                s_a = set(smids_aux[:n_aux].cpu().tolist())
                                disjoint_ok = (len(s_m) == n_mma and len(s_a) == n_aux and s_m.isdisjoint(s_a))

                        samples = nvml.stop()
                        dt_w = time.perf_counter() - t0_w
                        active_s = [s for s in samples if 0.02 <= s[0] <= max(0.03, dt_w - 0.01)]
                        trial_ms.append(ms)
                        trial_mma_ms.append(mma_ms)
                        trial_aux_ms.append(aux_ms)
                        if active_s:
                            clk_means.append(statistics.mean(s[1] for s in active_s))
                            pwr_means.append(statistics.mean(s[2] for s in active_s))

                    med_ms = statistics.median(trial_ms)
                    med_mma = statistics.median(trial_mma_ms)
                    med_aux = statistics.median(trial_aux_ms)
                    if n_mma == n_sms_total:
                        seq_ms_ref = med_ms
                    delta_pct = 100.0 * (med_ms - seq_ms_ref) / seq_ms_ref if seq_ms_ref else 0.0
                    c_mean = statistics.mean(clk_means) if clk_means else 0.0
                    p_mean = statistics.mean(pwr_means) if pwr_means else 0.0
                    rec = {
                        "data": data_mode,
                        "n_mma": n_mma,
                        "n_aux": n_aux,
                        "mode": "sequential" if n_mma == n_sms_total else "colocated",
                        "disjoint_smids": disjoint_ok,
                        "time_ms": round(med_ms, 2),
                        "mma_ms": round(med_mma, 2),
                        "aux_ms": round(med_aux, 2),
                        "delta_vs_seq_pct": round(delta_pct, 2),
                        "clk_mean_mhz": round(c_mean, 1),
                        "pwr_mean_w": round(p_mean, 1),
                    }
                    partner_res.append(rec)
                    lbl = "SEQ 80->80" if n_mma == n_sms_total else f"SPLIT {n_mma:2d}/{n_aux:2d}"
                    print(
                        f"  [{data_mode:4s}] {lbl} (disjoint={str(disjoint_ok):5s}) | "
                        f"tot={med_ms:6.1f}ms (mma={med_mma:5.1f} aux={med_aux:5.1f} | {delta_pct:+6.2f}%) | "
                        f"clk={c_mean:6.1f} MHz | pwr={p_mean:5.1f} W",
                        flush=True,
                    )
            exp3[pname] = partner_res
        results["exp3_colocation"] = exp3

    finally:
        lib.hc_free_mapped_host(uva_hp)
        nvml.shutdown()

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvml-gpu", type=int, default=5, help="Physical NVML GPU index matching CUDA_VISIBLE_DEVICES")
    ap.add_argument("--tag", default="228W")
    ap.add_argument("--work-spec", default="", help="Optional JSON string with fixed tile counts for apples-to-apples 228W vs 300W comparison")
    ap.add_argument("--only-exp1", action="store_true", help="Run only Exp 1 (spike duration + recovery hangover)")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    res = run_suite(args)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
