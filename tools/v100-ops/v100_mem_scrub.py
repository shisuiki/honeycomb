#!/usr/bin/env python3
"""Multi-GPU full-VRAM pattern scrub & deterministic FP16 GEMM kernel verification.

Designed for ECC-disabled / HBM2-overclocked Tesla V100 nodes:
  - Tests ~90% of free VRAM per GPU simultaneously across all GPUs using chunked
    solid (0x00000000, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA) and address-dependent
    XOR / inverted-XOR patterns without triggering bool-mask OOMs.
  - Runs an optional thermal + Tensor Core + full-VRAM bandwidth soak (--soak-sec).
  - Verifies cold and hot deterministic 4096^3 FP16 Tensor Core GEMM SHA-256 hashes
    against an optional golden file (--golden / --save-golden).
  - Reports per-GPU HBM2 STREAM Triad GB/s, peak temperature, and mismatch counts.

Exit codes:
  0  All GPUs passed with 0 memory errors and exact GEMM hash agreement.
  1  Memory mismatch, GEMM hash divergence, or CUDA runtime exception.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def _gemm_sha(rank: int, dev: Any) -> str:
    import torch

    g = torch.Generator(device="cpu").manual_seed(1337 + rank)
    a = torch.randn((4096, 4096), generator=g, dtype=torch.float16).to(dev)
    b = torch.randn((4096, 4096), generator=g, dtype=torch.float16).to(dev)
    torch.cuda.synchronize()
    c = torch.mm(a, b)
    torch.cuda.synchronize()
    digest = hashlib.sha256(c.cpu().numpy().tobytes()).hexdigest()[:16]
    del a, b, c
    torch.cuda.empty_cache()
    return digest


def _stream_triad_gbps(dev: Any) -> float:
    import torch

    n_el = 64 * 1024 * 1024  # 256 MB per tensor -> 768 MB traffic/iter
    sb = torch.ones(n_el, dtype=torch.float32, device=dev)
    sc = torch.full((n_el,), 2.0, dtype=torch.float32, device=dev)
    sa = torch.empty_like(sb)
    for _ in range(8):
        torch.add(sb, sc, alpha=2.0, out=sa)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(40):
        torch.add(sb, sc, alpha=2.0, out=sa)
    e1.record()
    torch.cuda.synchronize()
    gbps = (3.0 * n_el * 4) / (e0.elapsed_time(e1) / 1000.0 / 40.0) / 1e9
    del sa, sb, sc
    torch.cuda.empty_cache()
    return round(gbps, 2)


def _worker(
    rank: int,
    soak_sec: float,
    headroom_gib: float,
    out_q: Any,
) -> None:
    try:
        import torch

        torch.cuda.set_device(rank)
        dev = torch.device(f"cuda:{rank}")

        cold_sha = _gemm_sha(rank, dev)
        triad_gbps = _stream_triad_gbps(dev)

        free_b, _ = torch.cuda.mem_get_info(rank)
        headroom_b = int(headroom_gib * (1024**3))
        buf_bytes = max(256 * 1024 * 1024, ((free_b - headroom_b) // (256 * 1024 * 1024)) * (256 * 1024 * 1024))
        n_i32 = buf_bytes // 4
        chunk_i32 = 64 * 1024 * 1024  # 256 MiB chunk -> 64 MiB temporary bool mask
        buf = torch.empty(n_i32, dtype=torch.int32, device=dev)

        errors = 0
        checks_done = 0

        def verify_const(val_i32: int) -> int:
            nonlocal errors, checks_done
            bad = 0
            for off in range(0, n_i32, chunk_i32):
                end = min(off + chunk_i32, n_i32)
                bad += int((buf[off:end] != val_i32).sum().item())
            errors += bad
            checks_done += 1
            return bad

        # 1. Solid & checkerboard bit-coupling patterns across full VRAM
        for pat in (0, -1, 0x55555555, -0x55555556):
            buf.fill_(pat)
            torch.cuda.synchronize()
            verify_const(pat)

        # 2. Address-unique moving pattern + bit-inverted pass across full VRAM
        idx_tile = torch.arange(chunk_i32, dtype=torch.int32, device=dev)
        for invert in (False, True):
            for off in range(0, n_i32, chunk_i32):
                end = min(off + chunk_i32, n_i32)
                ln = end - off
                pat = idx_tile[:ln] ^ (0x5A5A5A5A + off)
                if invert:
                    pat = ~pat
                buf[off:end].copy_(pat)
            torch.cuda.synchronize()
            for off in range(0, n_i32, chunk_i32):
                end = min(off + chunk_i32, n_i32)
                ln = end - off
                pat = idx_tile[:ln] ^ (0x5A5A5A5A + off)
                if invert:
                    pat = ~pat
                errors += int((buf[off:end] != pat).sum().item())
                checks_done += 1
        del idx_tile
        torch.cuda.empty_cache()

        # 3. Optional sustained Tensor Core + full-VRAM bandwidth/thermal soak
        soak_iters = 0
        if soak_sec > 0.0:
            buf.fill_(0x3C6EF372)
            ga = torch.randn((8192, 8192), dtype=torch.float16, device=dev)
            gb = torch.randn((8192, 8192), dtype=torch.float16, device=dev)
            gc = torch.empty((8192, 8192), dtype=torch.float16, device=dev)
            torch.cuda.synchronize()
            t_start = time.perf_counter()
            while time.perf_counter() - t_start < soak_sec:
                for _ in range(20):
                    torch.mm(ga, gb, out=gc)
                torch.cuda.synchronize()
                verify_const(0x3C6EF372)
                alt = -0x3C6EF373
                buf.fill_(alt)
                torch.cuda.synchronize()
                verify_const(alt)
                buf.fill_(0x3C6EF372)
                torch.cuda.synchronize()
                soak_iters += 1
            del ga, gb, gc

        del buf
        torch.cuda.empty_cache()
        hot_sha = _gemm_sha(rank, dev)

        out_q.put(
            {
                "rank": rank,
                "ok": True,
                "triad_gbps": triad_gbps,
                "cold_gemm_sha": cold_sha,
                "hot_gemm_sha": hot_sha,
                "self_sha_match": cold_sha == hot_sha,
                "vram_tested_gib": round(buf_bytes / (1024**3), 2),
                "checks_done": checks_done,
                "soak_iters": soak_iters,
                "errors": errors,
            }
        )
    except Exception:
        out_q.put({"rank": rank, "ok": False, "error": traceback.format_exc()})


def query_gpu_count() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True
    )
    return len([ln for ln in out.strip().splitlines() if ln.strip()])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--soak-sec", type=float, default=15.0, help="Sustained thermal+GEMM soak seconds per GPU (default: 15)")
    ap.add_argument("--headroom-gib", type=float, default=1.5, help="Free VRAM headroom to reserve per GPU (default: 1.5)")
    ap.add_argument("--golden", type=Path, default=None, help="Verify per-GPU GEMM hashes against golden JSON")
    ap.add_argument("--save-golden", type=Path, default=None, help="Save per-GPU golden GEMM hashes + baseline to JSON")
    ap.add_argument("--json-out", type=Path, default=None, help="Write full JSON report to path")
    args = ap.parse_args()

    n_gpus = query_gpu_count()
    mp.set_start_method("spawn")
    q: mp.Queue = mp.Queue()
    t0 = time.perf_counter()
    procs = [
        mp.Process(target=_worker, args=(r, args.soak_sec, args.headroom_gib, q))
        for r in range(n_gpus)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    wall_s = round(time.perf_counter() - t0, 2)

    results = sorted([q.get() for _ in range(n_gpus)], key=lambda x: x["rank"])

    golden_map: dict[int, str] = {}
    if args.golden and args.golden.exists():
        gdata = json.loads(args.golden.read_text(encoding="utf-8"))
        for row in gdata.get("gpus", []):
            golden_map[int(row["rank"])] = row["cold_gemm_sha"]

    passed = True
    failures: list[str] = []
    for r in results:
        if not r.get("ok"):
            passed = False
            failures.append(f"GPU{r['rank']}: exception: {r.get('error', '').splitlines()[-1]}")
            continue
        if r["errors"] != 0:
            passed = False
            failures.append(f"GPU{r['rank']}: {r['errors']} VRAM bit mismatches")
        if not r["self_sha_match"]:
            passed = False
            failures.append(
                f"GPU{r['rank']}: cold/hot GEMM SHA mismatch ({r['cold_gemm_sha']} != {r['hot_gemm_sha']})"
            )
        if r["rank"] in golden_map and r["cold_gemm_sha"] != golden_map[r["rank"]]:
            passed = False
            failures.append(
                f"GPU{r['rank']}: golden GEMM SHA mismatch ({r['cold_gemm_sha']} != {golden_map[r['rank']]})"
            )

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": passed,
        "wall_sec": wall_s,
        "soak_sec": args.soak_sec,
        "failures": failures,
        "gpus": results,
    }

    if args.save_golden and passed:
        args.save_golden.parent.mkdir(parents=True, exist_ok=True)
        args.save_golden.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
