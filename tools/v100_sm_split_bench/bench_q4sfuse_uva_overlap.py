#!/usr/bin/env python3
"""Parity, CUDA-graph, and profiled Volta V100 speedup suite for q4sfuse SM-split UVA overlap.

Tests all three real q4sfuse Host-UVA optimizations on V100 (e.g. 229 W daily cap vs 300 W stock):
  1. PLE Host-UVA (`q4s_ple_uva`): 4x TP4 masked skip + SM-capped async Layer-0||Layer-1 overlap.
  2. QSA Prefill (`q4s_qsa_nvfp4`): SM-capped async Host-UVA `host_kv16` write overlapped with HMMA GEMM/Attn.
  3. QSA Decode/Verify FULL CUDA Graphs (`q4s_qsa_nvfp4`):
       - Async `host_slab_prep_write` overlapped behind Indexer + GPU prep_write + Stage-A NVFP4 attn.
       - `k_q4s_refine_prefetch_host` CTA sweep (8, 16, 32, 64, 256).
       - Pipelined half-batch `Stage A || Stage B Host-UVA Prefetch` (independent + shared-prefix swarms).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import sys
import threading
import time
from typing import Any

import torch


class NVMLSampler:
    def __init__(self, nvml_gpu_index: int, interval_s: float = 0.005) -> None:
        self._lib = ctypes.CDLL("libnvidia-ml.so.1")
        assert self._lib.nvmlInit_v2() == 0
        self._handle = ctypes.c_void_p()
        assert self._lib.nvmlDeviceGetHandleByIndex_v2(
            ctypes.c_uint(nvml_gpu_index), ctypes.byref(self._handle)
        ) == 0
        self._interval = interval_s
        self._stop = False
        self._samples: list[tuple[int, float]] = []
        self._thread: threading.Thread | None = None

    def read_once(self) -> tuple[int, float]:
        clk = ctypes.c_uint(0)
        pwr = ctypes.c_uint(0)
        self._lib.nvmlDeviceGetClockInfo(self._handle, ctypes.c_uint(1), ctypes.byref(clk))
        self._lib.nvmlDeviceGetPowerUsage(self._handle, ctypes.byref(pwr))
        return int(clk.value), float(pwr.value) / 1000.0

    def start(self) -> None:
        self._samples = []
        self._stop = False

        def _loop() -> None:
            while not self._stop:
                self._samples.append(self.read_once())
                time.sleep(self._interval)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> tuple[float, float]:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if not self._samples:
            return 0.0, 0.0
        return (
            round(statistics.mean(s[0] for s in self._samples), 1),
            round(statistics.mean(s[1] for s in self._samples), 1),
        )

    def shutdown(self) -> None:
        try:
            self._lib.nvmlShutdown()
        except Exception:
            pass


def time_cuda(fn, iters: int = 30, warmup: int = 6, nvml: NVMLSampler | None = None) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.Event(enable_timing=True)
    ev1 = torch.Event(enable_timing=True)
    if nvml is not None:
        nvml.start()
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    clk, pwr = nvml.stop() if nvml is not None else (0.0, 0.0)
    return ev0.elapsed_time(ev1) * 1000.0 / iters, clk, pwr  # (us/iter, clk_mhz, pwr_w)


def run_bench(args: argparse.Namespace) -> dict[str, Any]:
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"Device: {props.name} ({props.multi_processor_count} SMs), tag={args.tag}", flush=True)

    import q4sfuse.ple_bf16 as ple_mod
    import q4sfuse.qsa_nvfp4 as qsa_mod

    ple_ext = ple_mod.load_ple_uva_ext(force_rebuild=args.rebuild)
    qsa_ext = qsa_mod.nvfp4_ext()
    print(f"PLE kernel_info (regs, localBytes x5): {ple_ext.kernel_info()}", flush=True)

    nvml = NVMLSampler(args.nvml_gpu)
    out_data: dict[str, Any] = {"tag": args.tag, "gpu": props.name}

    try:
        # =====================================================================
        # 1. BIT-EXACT PARITY + CUDA-GRAPH VERIFICATION
        # =====================================================================
        print("\n=== 1. BIT-EXACT PARITY & CUDA-GRAPH TESTS ===", flush=True)
        torch.manual_seed(1234)

        # 1A. PLE masked gather parity across modes 0 (BF16), 1 (FP8_G32), 2 (Q8_0)
        n_tbl_rows = 65536
        # Use qsa_ext.alloc_mapped_pinned_u8 for zero-copy UVA host memory!
        tbl_u8 = qsa_ext.alloc_mapped_pinned_u8(n_tbl_rows * 256, 0)
        # Fill with random valid finite bytes (avoiding 0x7F/0xFF BF16/FP8 NaN bit patterns)
        tmp_rand = torch.randint(1, 120, (n_tbl_rows, 256), dtype=torch.uint8, device=dev)
        tbl_u8.view(n_tbl_rows, 256).copy_(tmp_rand)
        del tmp_rand
        torch.cuda.synchronize()

        n_rows_test = 4096
        ids_test = torch.randint(0, n_tbl_rows, (n_rows_test,), dtype=torch.int64, device=dev)
        mask_test = (torch.rand((n_rows_test,), device=dev) < 0.75)  # TP4: 75% out-of-shard!
        ids_masked = torch.where(mask_test, torch.zeros_like(ids_test), ids_test)
        for mode in (0, 1, 2):
            ref_out = torch.empty((n_rows_test, 128), dtype=torch.float16, device=dev)
            ple_ext.ple_uva_gather(int(tbl_u8.data_ptr()), ids_masked, ref_out, mode)
            ref_out.masked_fill_(mask_test.unsqueeze(-1), 0)
            for max_ctas in (0, 4, 8, 16):
                for smem_b in (0, 53248):
                    got = torch.full_like(ref_out, 1.0)
                    ple_ext.ple_uva_gather_ex(
                        int(tbl_u8.data_ptr()), ids_masked, got, mode, mask_test, max_ctas, smem_b
                    )
                    assert torch.equal(got.view(torch.int16), ref_out.view(torch.int16)), (
                        f"PLE parity fail mode={mode} ctas={max_ctas} smem={smem_b}"
                    )
        print("  [PASS] PLE masked + persistent SM-cap + 52KiB SMEM parity (BF16/FP8_G32/Q8_0): 100% BIT-EXACT", flush=True)

        # 1B. QSA Host-UVA slab write parity (kv_write & prep_write, INT8/INT8 and FP16/FP16)
        bs = 2048
        n_blks = 16
        m_test = 128
        kv_nv = torch.empty((n_blks, 2, bs, 144), dtype=torch.uint8, device=dev)
        kv_gs = torch.ones((n_blks, bs, 2), dtype=torch.float32, device=dev)
        k_t = torch.randn((m_test, 1, 256), dtype=torch.float16, device=dev) * 1.2
        v_t = torch.randn((m_test, 1, 256), dtype=torch.float16, device=dev) * 1.2
        slots_t = torch.randperm(n_blks * bs, dtype=torch.int64, device=dev)[:m_test]
        slots_t[-1] = -1  # verify padded slot=-1 skip!

        for hp_name, kp, vp, sb in (("int8/int8", 1, 1, 576), ("fp16/fp16", 2, 2, 1024)):
            slab_ref = qsa_ext.alloc_mapped_pinned_u8(n_blks * bs * sb, 0)
            slab_new = qsa_ext.alloc_mapped_pinned_u8(n_blks * bs * sb, 0)
            qsa_ext.q4s_nvfp4_kv_write(k_t, v_t, slots_t, kv_nv, kv_gs, None, None, None, slab_ref, 2, kp, vp)
            for ctas in (4, 8):
                for smem_b in (0, 53248):
                    slab_new.zero_()
                    qsa_ext.q4s_nvfp4_host_slab_write(k_t, v_t, slots_t, slab_new, bs, n_blks, kp, vp, ctas, smem_b)
                    torch.cuda.synchronize()
                    assert torch.equal(slab_ref, slab_new), f"host_slab_write mismatch {hp_name} ctas={ctas} smem={smem_b}"

            # prep_write parity
            raw_qkv = torch.randn((m_test, 5 * 512), dtype=torch.float16, device=dev)
            pos_t = torch.randint(0, 1024, (m_test,), dtype=torch.int64, device=dev)
            cs_t = torch.randn((1024, 64), dtype=torch.float32, device=dev) * 0.5
            qw_t = torch.randn((256,), dtype=torch.float16, device=dev) * 0.2
            kw_t = torch.randn((256,), dtype=torch.float16, device=dev) * 0.2
            oq_ref = torch.empty((m_test, 4, 256), dtype=torch.float16, device=dev)
            oq_new = torch.empty_like(oq_ref)
            slab_ref.zero_()
            slab_new.zero_()
            qsa_ext.q4s_nvfp4_prep_write(
                raw_qkv, pos_t, cs_t, qw_t, kw_t, 1e-6, oq_ref, slots_t, kv_nv, kv_gs,
                None, None, None, slab_ref, 2, kp, vp,
            )
            qsa_ext.q4s_nvfp4_prep_write(
                raw_qkv, pos_t, cs_t, qw_t, kw_t, 1e-6, oq_new, slots_t, kv_nv, kv_gs,
                None, None, None, None, 0, 0, 0,
            )
            qsa_ext.q4s_nvfp4_host_slab_prep_write(
                raw_qkv, pos_t, cs_t, kw_t, 1e-6, 4, slots_t, slab_new, bs, n_blks, kp, vp, 8, 53248,
            )
            torch.cuda.synchronize()
            assert torch.equal(oq_ref, oq_new), f"prep_write Q mismatch {hp_name}"
            assert torch.equal(slab_ref, slab_new), f"host_slab_prep_write mismatch {hp_name}"
        print("  [PASS] QSA host_slab_write & host_slab_prep_write (INT8/INT8 & FP16/FP16): 100% BIT-EXACT", flush=True)

        # 1C. QSA State Attend: Sequential vs Pipelined Stage-A||Stage-B + FULL CUDA Graph Capture!
        n_blks_ctx = 12  # 24,576 tokens
        L_ctx = 16384
        sb_i8 = 576
        kv_nv_c = torch.empty((n_blks_ctx, 2, bs, 144), dtype=torch.uint8, device=dev)
        kv_gs_c = torch.ones((n_blks_ctx, bs, 2), dtype=torch.float32, device=dev)
        slab_c = qsa_ext.alloc_mapped_pinned_u8(n_blks_ctx * bs * sb_i8, 0)
        # Populate 16384 tokens
        for b in range(L_ctx // bs):
            kb = torch.randn((bs, 1, 256), dtype=torch.float16, device=dev) * 0.7
            vb = torch.randn((bs, 1, 256), dtype=torch.float16, device=dev) * 0.7
            # Inject attention sinks on first 8 tokens so refine sieve keeps realistic ~25-40 tokens/row!
            if b == 0:
                kb[:8] *= 3.0
                vb[:8] *= 2.0
            sb_slots = torch.arange(b * bs, (b + 1) * bs, dtype=torch.int64, device=dev)
            qsa_ext.q4s_nvfp4_kv_write(kb, vb, sb_slots, kv_nv_c, kv_gs_c, None, None, None, slab_c, 2, 1, 1)
        torch.cuda.synchronize()

        st_obj = qsa_mod.Q4SNvFp4LayerState(
            layer_id=3, layer_name="bench_qsa", num_heads=4, head_dim=256,
            block_size=bs, num_phys_blocks=n_blks_ctx, gpu_blocks=n_blks_ctx,
            direct_mode=True, topk_width=2051, kv_nvfp4=kv_nv_c, kv_gscale=kv_gs_c,
            host_kv16=slab_c, host_kv16_planes=2, host_k_prec=1, host_v_prec=1,
            host_slot_bytes=sb_i8, host_refine_mode="kv", host_refine_k=True,
            host_refine_eps=0.001, host_refine_max_k=256,
        )
        # Pre-allocate workspaces outside capture
        qsa_mod._get_split_workspace(dev, 4)
        qsa_mod._get_refine_workspace(dev, 128, 4, 256)
        qsa_mod._get_refine_scores_workspace(dev, 128, 2051, 4)
        qsa_mod._get_refine_dedup_workspace(dev, sb_i8, slot_id=0)
        qsa_mod._get_refine_dedup_workspace(dev, sb_i8, slot_id=1)
        qsa_mod._get_uva_async_state(dev)

        M_cg = 64  # B=8, K=7 -> 8 requests x 8 spec tokens
        B_cg = 8
        q_cg = torch.randn((M_cg, 4, 256), dtype=torch.float16, device=dev) * 0.6
        gate_cg = torch.randn((M_cg, 4, 256), dtype=torch.float16, device=dev) * 0.5
        bt_cg = torch.arange(L_ctx // bs, dtype=torch.int32, device=dev).unsqueeze(0).expand(B_cg, -1).contiguous()
        lens_cg = torch.full((B_cg,), L_ctx, dtype=torch.int32, device=dev)
        req_cg = torch.arange(B_cg, dtype=torch.int32, device=dev).repeat_interleave(8)
        pos_cg = torch.full((M_cg,), L_ctx - 1, dtype=torch.int64, device=dev)
        # Realistic sparse top-k: first 4 blocks (sinks 0..15) + per-request random 508 blocks (shared across 8 spec tokens!)
        blk_sel_req = torch.randint(4, L_ctx // 4, (B_cg, 508), dtype=torch.int32, device=dev)
        sink_blks = torch.arange(4, dtype=torch.int32, device=dev).unsqueeze(0).expand(B_cg, -1)
        blk_all = torch.cat([sink_blks, blk_sel_req], dim=1)  # [B, 512]
        exp_req = (blk_all.unsqueeze(-1) * 4 + torch.arange(4, dtype=torch.int32, device=dev)).reshape(B_cg, 2048)
        idx_cg = torch.cat([exp_req, torch.full((B_cg, 3), -1, dtype=torch.int32, device=dev)], dim=1).repeat_interleave(8, dim=0).contiguous()

        out_seq = torch.empty((M_cg, 4, 256), dtype=torch.float16, device=dev)
        out_pipe = torch.empty_like(out_seq)
        os.environ["Q4S_QSA_PIPE_REFINE"] = "0"
        st_obj.attend(q_cg, idx_cg, bt_cg, req_cg, pos_cg, lens_cg, out_seq, gate=gate_cg)
        os.environ["Q4S_QSA_PIPE_REFINE"] = "1"
        os.environ["Q4S_QSA_AUX_SMS"] = "8"
        st_obj.attend(q_cg, idx_cg, bt_cg, req_cg, pos_cg, lens_cg, out_pipe, gate=gate_cg)
        torch.cuda.synchronize()
        pipe_diff = float((out_seq.float() - out_pipe.float()).abs().max().item())
        # Split-KV reduction count S(M=64)=16 vs S(M=32)=32 gives 1-ULP FP16 associativity (~5e-4)
        assert pipe_diff < 2e-3, f"Pipelined refine diff {pipe_diff} >= 2e-3"

        # FULL CUDA-graph capture of async_host_write_prep + pipelined attend!
        raw_qkv_cg = torch.randn((M_cg, 5 * 512), dtype=torch.float16, device=dev)
        slots_cg_w = torch.arange(L_ctx - M_cg, L_ctx, dtype=torch.int64, device=dev)
        oq_cg_buf = torch.empty((M_cg, 4, 256), dtype=torch.float16, device=dev)
        out_graph = torch.empty_like(out_seq)

        pos_cg_mod = (pos_cg % 1024).contiguous()

        def _graph_step():
            ev = st_obj.start_async_host_write_prep(raw_qkv_cg, pos_cg_mod, cs_t, kw_t, 1e-6, slots_cg_w)
            st_obj._pending_host_write_ev = ev
            st_obj.prep_write(raw_qkv_cg, pos_cg_mod, cs_t, qw_t, kw_t, 1e-6, oq_cg_buf, slots_cg_w, skip_host_slab=True)
            st_obj.attend(q_cg, idx_cg, bt_cg, req_cg, pos_cg, lens_cg, out_graph, gate=gate_cg)

        # Warmup on capture stream then capture FULL CUDA graph!
        cap_s = torch.cuda.Stream(device=dev)
        cap_s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(cap_s):
            _graph_step()
            _graph_step()
        torch.cuda.current_stream(dev).wait_stream(cap_s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=cap_s):
            _graph_step()
        out_graph.zero_()
        g.replay()
        torch.cuda.synchronize()
        # 1) Compare CUDA-graph replay vs eager pipelined (<2e-3 1-ULP atomic sieve order associativity)
        out_pipe_after = torch.empty_like(out_seq)
        st_obj.attend(q_cg, idx_cg, bt_cg, req_cg, pos_cg, lens_cg, out_pipe_after, gate=gate_cg)
        torch.cuda.synchronize()
        cg_exact_diff = float((out_graph.float() - out_pipe_after.float()).abs().max().item())
        assert cg_exact_diff < 2e-3, f"CUDA Graph vs eager pipe diff {cg_exact_diff} >= 2e-3"
        # 2) Compare vs eager sequential (<2e-3)
        os.environ["Q4S_QSA_PIPE_REFINE"] = "0"
        out_eager_after = torch.empty_like(out_seq)
        st_obj.attend(q_cg, idx_cg, bt_cg, req_cg, pos_cg, lens_cg, out_eager_after, gate=gate_cg)
        torch.cuda.synchronize()
        cg_seq_diff = float((out_graph.float() - out_eager_after.float()).abs().max().item())
        assert cg_seq_diff < 2e-3, f"CUDA Graph vs eager seq diff {cg_seq_diff} >= 2e-3"
        print(
            f"  [PASS] Pipelined Stage-A||Stage-B (vs seq max_err={pipe_diff:.6f}) & "
            f"FULL CUDA-Graph async_write+pipe replay (vs pipe={cg_exact_diff:.6f}, vs seq={cg_seq_diff:.6f})",
            flush=True,
        )

        # =====================================================================
        # 2. BENCH A: PLE Q8_0 Host-UVA + Layer-0 FP16 GEMM Overlap
        # =====================================================================
        print("\n=== 2. BENCH A: PLE Q8_0 Host-UVA (TP4 75% mask) + Layer-0 Tensor-Core GEMM ===", flush=True)
        w_gemm0 = torch.randn((2048, 4096), dtype=torch.float16, device=dev) * 0.02
        w_gemm1 = torch.randn((4096, 2048), dtype=torch.float16, device=dev) * 0.02
        aux_s = torch.cuda.Stream(device=dev)
        ev_s = torch.cuda.Event()
        ev_d = torch.cuda.Event()
        bench_a = []
        for M in (8, 32, 64, 128, 512, 2048, 4096):
            x_l0 = torch.randn((M, 2048), dtype=torch.float16, device=dev)
            n_r = M * 8  # 8 n-gram heads per token
            ids_m = torch.randint(0, n_tbl_rows, (n_r,), dtype=torch.int64, device=dev)
            msk_m = (torch.rand((n_r,), device=dev) < 0.75)
            ids_m_z = torch.where(msk_m, torch.zeros_like(ids_m), ids_m)
            ple_o = torch.empty((n_r, 128), dtype=torch.float16, device=dev)

            def _l0_compute():
                h = torch.mm(x_l0, w_gemm0)
                return torch.mm(h, w_gemm1)

            def _old_seq():
                _l0_compute()
                ple_ext.ple_uva_gather(int(tbl_u8.data_ptr()), ids_m_z, ple_o, 2)
                ple_o.masked_fill_(msk_m.unsqueeze(-1), 0)

            def _new_seq_masked():
                _l0_compute()
                ple_ext.ple_uva_gather_ex(int(tbl_u8.data_ptr()), ids_m_z, ple_o, 2, msk_m, 0, 0)

            def _make_async(ctas: int, smem_b: int):
                def _fn():
                    cur = torch.cuda.current_stream(dev)
                    ev_s.record(cur)
                    with torch.cuda.stream(aux_s):
                        aux_s.wait_event(ev_s)
                        ple_ext.ple_uva_gather_ex(int(tbl_u8.data_ptr()), ids_m_z, ple_o, 2, msk_m, ctas, smem_b)
                        ev_d.record(aux_s)
                    _l0_compute()
                    cur.wait_event(ev_d)
                return _fn

            iters = 80 if M <= 128 else (30 if M <= 2048 else 20)
            us_l0, _, _ = time_cuda(_l0_compute, iters=iters)
            us_ple_old, _, _ = time_cuda(lambda: (ple_ext.ple_uva_gather(int(tbl_u8.data_ptr()), ids_m_z, ple_o, 2), ple_o.masked_fill_(msk_m.unsqueeze(-1), 0)), iters=iters)
            us_ple_msk, _, _ = time_cuda(lambda: ple_ext.ple_uva_gather_ex(int(tbl_u8.data_ptr()), ids_m_z, ple_o, 2, msk_m, 0, 0), iters=iters)
            us_old_seq, clk_old, pwr_old = time_cuda(_old_seq, iters=iters, nvml=nvml)
            us_new_seq, _, _ = time_cuda(_new_seq_masked, iters=iters)
            us_a_unb, _, _ = time_cuda(_make_async(0, 0), iters=iters)
            us_a_8_0, clk_a8, pwr_a8 = time_cuda(_make_async(8, 0), iters=iters, nvml=nvml)
            us_a_8_52, clk_a8s, pwr_a8s = time_cuda(_make_async(8, 53248), iters=iters, nvml=nvml)
            us_a_4_0, _, _ = time_cuda(_make_async(4, 0), iters=iters)

            rec = {
                "M": M, "l0_gemm_us": round(us_l0, 1),
                "ple_old_us": round(us_ple_old, 1), "ple_masked_us": round(us_ple_msk, 1),
                "old_seq_us": round(us_old_seq, 1), "new_seq_us": round(us_new_seq, 1),
                "async_unb_us": round(us_a_unb, 1), "async_4cta_0sm_us": round(us_a_4_0, 1),
                "async_8cta_0sm_us": round(us_a_8_0, 1), "async_8cta_52k_us": round(us_a_8_52, 1),
                "gain_vs_old_pct": round(100.0 * (us_a_8_0 - us_old_seq) / us_old_seq, 2),
                "clk_old": clk_old, "pwr_old": pwr_old, "clk_a8": clk_a8, "pwr_a8": pwr_a8,
            }
            bench_a.append(rec)
            print(
                f"  M={M:4d} | ple_solo: {us_ple_old:6.1f}->{us_ple_msk:5.1f}us ({us_ple_old/max(1e-3,us_ple_msk):.2f}x) | "
                f"L0+PLE: old={us_old_seq:7.1f}us seq_msk={us_new_seq:7.1f}us "
                f"async[unb={us_a_unb:7.1f} 4c={us_a_4_0:7.1f} 8c={us_a_8_0:7.1f} 8c+52K={us_a_8_52:7.1f}us] "
                f"({rec['gain_vs_old_pct']:+5.2f}%) | clk={clk_old:.0f}->{clk_a8:.0f}MHz pwr={pwr_old:.0f}->{pwr_a8:.0f}W",
                flush=True,
            )
        out_data["bench_a_ple"] = bench_a

        # =====================================================================
        # 3. BENCH B: QSA Prefill Async SM-Split Host-UVA KV Slab Write (10 layers!)
        # =====================================================================
        print("\n=== 3. BENCH B: QSA Prefill Host-UVA Write Overlap (per layer & x10 layers) ===", flush=True)
        bench_b = []
        for M in (512, 2048, 4096, 8192):
            kp_t = torch.randn((M, 1, 256), dtype=torch.float16, device=dev)
            vp_t = torch.randn((M, 1, 256), dtype=torch.float16, device=dev)
            sl_t = torch.arange(M, dtype=torch.int64, device=dev)
            # Realistic QSA prefill compute: Q/K/V/O + HMMA attention proxy (~0.8-4.5 ms/layer)
            q_pf = torch.randn((M, 2048), dtype=torch.float16, device=dev)

            def _qsa_pf_compute():
                h = torch.mm(q_pf, w_gemm0)
                return torch.mm(h, w_gemm1)

            def _sync_pf():
                qsa_ext.q4s_nvfp4_kv_write(kp_t, vp_t, sl_t, kv_nv_c, kv_gs_c, None, None, None, slab_c, 2, 1, 1)
                _qsa_pf_compute()

            def _make_async_pf(ctas: int, smem_b: int):
                def _fn():
                    cur = torch.cuda.current_stream(dev)
                    ev_s.record(cur)
                    with torch.cuda.stream(aux_s):
                        aux_s.wait_event(ev_s)
                        qsa_ext.q4s_nvfp4_host_slab_write(kp_t, vp_t, sl_t, slab_c, bs, n_blks_ctx, 1, 1, ctas, smem_b)
                        ev_d.record(aux_s)
                    qsa_ext.q4s_nvfp4_kv_write(kp_t, vp_t, sl_t, kv_nv_c, kv_gs_c, None, None, None, None, 0, 0, 0)
                    _qsa_pf_compute()
                    cur.wait_event(ev_d)
                return _fn

            iters = 25 if M <= 2048 else 15
            us_wr_sync, _, _ = time_cuda(lambda: qsa_ext.q4s_nvfp4_kv_write(kp_t, vp_t, sl_t, kv_nv_c, kv_gs_c, None, None, None, slab_c, 2, 1, 1), iters=iters)
            us_wr_gpu, _, _ = time_cuda(lambda: qsa_ext.q4s_nvfp4_kv_write(kp_t, vp_t, sl_t, kv_nv_c, kv_gs_c, None, None, None, None, 0, 0, 0), iters=iters)
            us_sync, clk_s, pwr_s = time_cuda(_sync_pf, iters=iters, nvml=nvml)
            us_a4, _, _ = time_cuda(_make_async_pf(4, 0), iters=iters)
            us_a8, clk_a, pwr_a = time_cuda(_make_async_pf(8, 0), iters=iters, nvml=nvml)
            us_a8_52, clk_a52, pwr_a52 = time_cuda(_make_async_pf(8, 53248), iters=iters, nvml=nvml)
            us_a16, _, _ = time_cuda(_make_async_pf(16, 0), iters=iters)
            save_10l_ms = (us_sync - us_a8) * 10.0 / 1000.0
            rec = {
                "M": M, "wr_sync_us": round(us_wr_sync, 1), "wr_gpu_only_us": round(us_wr_gpu, 1),
                "total_sync_us": round(us_sync, 1),
                "async_4c_us": round(us_a4, 1), "async_8c_us": round(us_a8, 1),
                "async_8c_52k_us": round(us_a8_52, 1), "async_16c_us": round(us_a16, 1),
                "delta_8c_pct": round(100.0 * (us_a8 - us_sync) / us_sync, 2),
                "save_10layers_ms": round(save_10l_ms, 2),
                "clk_sync": clk_s, "pwr_sync": pwr_s, "clk_a8": clk_a, "pwr_a8": pwr_a,
            }
            bench_b.append(rec)
            print(
                f"  M={M:4d} | wr: {us_wr_sync:6.1f}->{us_wr_gpu:5.1f}us | "
                f"tot: sync={us_sync:7.1f}us async[4c={us_a4:7.1f} 8c={us_a8:7.1f} 8c+52K={us_a8_52:7.1f} 16c={us_a16:7.1f}us] "
                f"({rec['delta_8c_pct']:+5.2f}%, 10L save={save_10l_ms:+.2f}ms) | clk={clk_s:.0f}->{clk_a:.0f}MHz pwr={pwr_s:.0f}->{pwr_a:.0f}W",
                flush=True,
            )
        out_data["bench_b_qsa_prefill"] = bench_b

        # =====================================================================
        # 4. BENCH C: QSA Decode/Verify (M=8,32,64,96,128; L=16384; Refine=kv int8)
        #    Tests async_host_write, prefetch_ctas sweep, and pipelined Stage-A||B!
        # =====================================================================
        print("\n=== 4. BENCH C: QSA Decode/Verify (Q4S_REFINE=kv int8/int8, L=16384, x10 layers) ===", flush=True)
        bench_c = []
        for M, B, shared_frac in ((8, 1, 0.0), (32, 4, 0.0), (64, 8, 0.0), (64, 8, 0.5), (96, 12, 0.0), (96, 12, 0.5), (128, 16, 0.0)):
            q_d = torch.randn((M, 4, 256), dtype=torch.float16, device=dev) * 0.6
            g_d = torch.randn((M, 4, 256), dtype=torch.float16, device=dev) * 0.5
            rqkv_d = torch.randn((M, 5 * 512), dtype=torch.float16, device=dev)
            oq_d = torch.empty((M, 4, 256), dtype=torch.float16, device=dev)
            out_d = torch.empty((M, 4, 256), dtype=torch.float16, device=dev)
            bt_d = torch.arange(L_ctx // bs, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, -1).contiguous()
            ln_d = torch.full((B,), L_ctx, dtype=torch.int32, device=dev)
            rq_d = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(M // B)
            ps_d = torch.full((M,), L_ctx - 1, dtype=torch.int64, device=dev)
            ps_d_mod = (ps_d % 1024).contiguous()
            sl_d = torch.arange(L_ctx - M, L_ctx, dtype=torch.int64, device=dev)

            n_sh = int(508 * shared_frac)
            sh_blks = torch.randint(4, L_ctx // 4, (1, n_sh), dtype=torch.int32, device=dev).expand(B, -1) if n_sh > 0 else torch.empty((B, 0), dtype=torch.int32, device=dev)
            un_blks = torch.randint(4, L_ctx // 4, (B, 508 - n_sh), dtype=torch.int32, device=dev)
            sk_blks = torch.arange(4, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, -1)
            ba = torch.cat([sk_blks, sh_blks, un_blks], dim=1)
            ex = (ba.unsqueeze(-1) * 4 + torch.arange(4, dtype=torch.int32, device=dev)).reshape(B, 2048)
            ix_d = torch.cat([ex, torch.full((B, 3), -1, dtype=torch.int32, device=dev)], dim=1).repeat_interleave(M // B, dim=0).contiguous()

            # Measure full QSA layer step: (async or sync prep_write) + attend (seq vs pipe vs pf_ctas)
            def _run_cfg(async_wr: bool, pipe_ref: bool, pf_ctas: int, aux_sms: int = 8, smem_b: int = 0):
                os.environ["Q4S_QSA_PIPE_REFINE"] = "1" if pipe_ref else "0"
                os.environ["Q4S_REFINE_PREFETCH_CTAS"] = str(pf_ctas)
                os.environ["Q4S_QSA_AUX_SMS"] = str(aux_sms)
                os.environ["Q4S_UVA_AUX_SMEM"] = str(smem_b)

                def _step():
                    if async_wr:
                        ev = st_obj.start_async_host_write_prep(rqkv_d, ps_d_mod, cs_t, kw_t, 1e-6, sl_d)
                        st_obj._pending_host_write_ev = ev
                        st_obj.prep_write(rqkv_d, ps_d_mod, cs_t, qw_t, kw_t, 1e-6, oq_d, sl_d, skip_host_slab=True)
                    else:
                        st_obj._pending_host_write_ev = None
                        st_obj.prep_write(rqkv_d, ps_d_mod, cs_t, qw_t, kw_t, 1e-6, oq_d, sl_d, skip_host_slab=False)
                    st_obj.attend(q_d, ix_d, bt_d, rq_d, ps_d, ln_d, out_d, gate=g_d)

                # Capture in a CUDA graph to measure true zero-CPU-overhead replay!
                cs = torch.cuda.Stream(device=dev)
                cs.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(cs):
                    _step()
                    _step()
                torch.cuda.current_stream(dev).wait_stream(cs)
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg, stream=cs):
                    _step()
                return time_cuda(cg.replay, iters=60, warmup=8, nvml=nvml)

            us_base, c_b, p_b = _run_cfg(False, False, 256)
            us_aw8, c_aw, p_aw = _run_cfg(True, False, 256, aux_sms=8, smem_b=0)
            us_pf16, _, _ = _run_cfg(True, False, 16, aux_sms=8, smem_b=0)
            us_pf32, _, _ = _run_cfg(True, False, 32, aux_sms=8, smem_b=0)
            us_pipe8, c_p8, p_p8 = _run_cfg(True, True, 8, aux_sms=8, smem_b=0) if M >= 16 else (us_aw8, c_aw, p_aw)
            us_pipe16, _, _ = _run_cfg(True, True, 16, aux_sms=16, smem_b=0) if M >= 16 else (us_aw8, c_aw, p_aw)
            us_pipe8_52, _, _ = _run_cfg(True, True, 8, aux_sms=8, smem_b=53248) if M >= 16 else (us_aw8, c_aw, p_aw)

            best_us = min(us_aw8, us_pf16, us_pf32, us_pipe8, us_pipe16, us_pipe8_52)
            rec = {
                "M": M, "B": B, "shared_frac": shared_frac,
                "base_us": round(us_base, 1), "async_wr8_us": round(us_aw8, 1),
                "aw8_pf16_us": round(us_pf16, 1), "aw8_pf32_us": round(us_pf32, 1),
                "pipe8_0sm_us": round(us_pipe8, 1), "pipe16_0sm_us": round(us_pipe16, 1),
                "pipe8_52k_us": round(us_pipe8_52, 1),
                "aw_delta_pct": round(100.0 * (us_aw8 - us_base) / us_base, 2),
                "pipe8_delta_pct": round(100.0 * (us_pipe8 - us_base) / us_base, 2),
                "best_save_10l_ms": round((us_base - best_us) * 10.0 / 1000.0, 2),
                "clk_base": c_b, "pwr_base": p_b, "clk_pipe": c_p8, "pwr_pipe": p_p8,
            }
            bench_c.append(rec)
            print(
                f"  M={M:3d} B={B:2d} sh={shared_frac:.1f} | base={us_base:6.1f}us | "
                f"aw8={us_aw8:6.1f}({rec['aw_delta_pct']:+5.1f}%) pf16={us_pf16:6.1f} pf32={us_pf32:6.1f} | "
                f"pipe[8c={us_pipe8:6.1f}({rec['pipe8_delta_pct']:+5.1f}%) 16c={us_pipe16:6.1f} 8c+52K={us_pipe8_52:6.1f}] | "
                f"10L best={rec['best_save_10l_ms']:+.2f}ms | clk={c_b:.0f}->{c_p8:.0f}MHz pwr={p_b:.0f}->{p_p8:.0f}W",
                flush=True,
            )
        out_data["bench_c_qsa_decode"] = bench_c

    finally:
        nvml.shutdown()

    return out_data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvml-gpu", type=int, default=2)
    ap.add_argument("--tag", default="229W")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    res = run_bench(args)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
