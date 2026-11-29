#!/usr/bin/env python3
"""Card-to-card V100 power-limit knee sweep and TP-matched power balancing.

Measures per-GPU sustained FP16 prefill GEMM throughput (TFLOPS) and saturated
decode-like memory-bound MLP throughput (GB/s) simultaneously across all GPUs
while sweeping power limits. Exposes per-card silicon binning and optionally
computes/verifies/applies per-GPU PCI-BDF power limits so faster-bin GPUs match
the bottleneck GPU at a chosen power target (saving watts and normalizing thermals
with ~0% TP AllReduce loss).

Examples:
  # Sweep 150..300 W (restores original limits on exit):
  python3 v100_power_balance.py sweep

  # Sweep and compute + verify bin-matched power limits around 250 W:
  python3 v100_power_balance.py balance --target-pl 250

  # Compute, verify, apply live, and emit a startup tuning script:
  python3 v100_power_balance.py balance --target-pl 250 --apply \
      --emit-script /usr/local/sbin/v100-startup-tune.sh
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _sudo_prefix() -> list[str]:
    return [] if os.geteuid() == 0 else ["sudo"]


def query_gpus() -> list[dict[str, Any]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,pci.bus_id,name,persistence_mode,clocks.sm,clocks.mem,"
            "power.draw,power.limit,power.min_limit,power.max_limit,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in out.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        rows.append(
            {
                "gpu": int(p[0]),
                "bdf": p[1],
                "name": p[2],
                "pm": p[3],
                "sm_mhz": int(float(p[4])),
                "mem_mhz": int(float(p[5])),
                "power_w": float(p[6]),
                "limit_w": float(p[7]),
                "min_w": float(p[8]),
                "max_w": float(p[9]),
                "temp_c": int(float(p[10])),
            }
        )
    return rows


def set_persistence_mode(enable: bool = True) -> None:
    subprocess.check_call(
        [*_sudo_prefix(), "nvidia-smi", "-pm", "1" if enable else "0"],
        stdout=subprocess.DEVNULL,
    )


def set_power_limits(limits_by_bdf: dict[str, int]) -> None:
    for bdf, watts in limits_by_bdf.items():
        subprocess.check_call(
            [*_sudo_prefix(), "nvidia-smi", "-i", bdf, "-pl", str(int(round(watts)))],
            stdout=subprocess.DEVNULL,
        )


def _bench_worker(
    rank: int,
    kind: str,
    dur_s: float,
    start_barrier: Any,
    out_q: Any,
) -> None:
    import torch

    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")

    if kind == "prefill":
        m, k, n = 4096, 5120, 14336
        a = torch.randn((m, k), dtype=torch.float16, device=dev)
        b = torch.randn((k, n), dtype=torch.float16, device=dev)
        c = torch.empty((m, n), dtype=torch.float16, device=dev)
        flops = 2.0 * m * k * n
        for _ in range(10):
            torch.mm(a, b, out=c)
        torch.cuda.synchronize()
        start_barrier.wait()
        t0 = time.perf_counter()
        iters = 0
        while time.perf_counter() - t0 < dur_s:
            for _ in range(5):
                torch.mm(a, b, out=c)
            torch.cuda.synchronize()
            iters += 5
        dt = time.perf_counter() - t0
        out_q.put(
            {
                "gpu": rank,
                "tflops": round((iters * flops) / dt / 1e12, 2),
                "ms_per_iter": round(dt / iters * 1000.0, 3),
            }
        )
    elif kind == "decode":
        m, k, n = 8, 5120, 14336
        x = torch.randn((m, k), dtype=torch.float16, device=dev)
        w1 = torch.randn((k, n), dtype=torch.float16, device=dev)
        w2 = torch.randn((n, k), dtype=torch.float16, device=dev)
        h = torch.empty((m, n), dtype=torch.float16, device=dev)
        y = torch.empty((m, k), dtype=torch.float16, device=dev)
        bytes_per_iter = (k * n + n * k) * 2
        for _ in range(30):
            torch.mm(x, w1, out=h)
            torch.mm(h, w2, out=y)
        torch.cuda.synchronize()
        start_barrier.wait()
        t0 = time.perf_counter()
        iters = 0
        while time.perf_counter() - t0 < dur_s:
            for _ in range(20):
                torch.mm(x, w1, out=h)
                torch.mm(h, w2, out=y)
            torch.cuda.synchronize()
            iters += 20
        dt = time.perf_counter() - t0
        out_q.put(
            {
                "gpu": rank,
                "eff_gbps": round((iters * bytes_per_iter) / dt / 1e9, 1),
                "us_per_iter": round(dt / iters * 1e6, 1),
            }
        )
    else:
        raise ValueError(f"unknown workload kind: {kind}")


def measure_point(
    gpus: list[dict[str, Any]],
    limits_by_bdf: dict[str, int],
    kind: str,
    dur_s: float,
) -> list[dict[str, Any]]:
    set_power_limits(limits_by_bdf)
    n_gpus = len(gpus)
    q: mp.Queue = mp.Queue()
    bar = mp.Barrier(n_gpus)
    procs = [
        mp.Process(target=_bench_worker, args=(r, kind, dur_s, bar, q))
        for r in range(n_gpus)
    ]
    for p in procs:
        p.start()

    time.sleep(min(2.2, dur_s * 0.45))
    samples = []
    n_samples = max(3, int(dur_s / 0.8))
    for _ in range(n_samples):
        samples.append(query_gpus())
        time.sleep(0.5)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"worker exited with code {p.exitcode}")

    res = sorted([q.get() for _ in range(n_gpus)], key=lambda x: x["gpu"])
    for r in res:
        g = r["gpu"]
        r["bdf"] = gpus[g]["bdf"]
        r["limit_w"] = int(limits_by_bdf[gpus[g]["bdf"]])
        r["sm_mhz"] = round(sum(s[g]["sm_mhz"] for s in samples) / len(samples), 1)
        r["power_w"] = round(sum(s[g]["power_w"] for s in samples) / len(samples), 1)
        r["temp_c"] = max(s[g]["temp_c"] for s in samples)
    return res


def interpolate_power_for_tflops(
    curve: list[tuple[int, float]],
    target_tflops: float,
    min_w: int,
    max_w: int,
) -> int:
    """Piecewise-linear inverse interpolation of power limit (W) for target TFLOPS."""
    pts = sorted(curve, key=lambda x: x[0])
    if target_tflops <= pts[0][1]:
        return max(min_w, pts[0][0])
    if target_tflops >= pts[-1][1]:
        return min(max_w, pts[-1][0])
    for (w0, t0), (w1, t1) in zip(pts, pts[1:]):
        if t0 <= target_tflops <= t1 and t1 > t0:
            frac = (target_tflops - t0) / (t1 - t0)
            return int(round(w0 + frac * (w1 - w0)))
    return max(min_w, min(max_w, pts[-1][0]))


def compute_balanced_limits(
    gpus: list[dict[str, Any]],
    prefill_sweep: dict[int, list[dict[str, Any]]],
    target_pl: int,
    headroom_w: int = 0,
) -> tuple[dict[str, int], float]:
    """Match faster-bin GPUs down to the slowest GPU's throughput at target_pl."""
    n_gpus = len(gpus)
    curves: list[list[tuple[int, float]]] = [[] for _ in range(n_gpus)]
    for pl, rows in sorted(prefill_sweep.items()):
        for r in rows:
            curves[r["gpu"]].append((pl, r["tflops"]))

    # Find each GPU's throughput at target_pl (exact or interpolated)
    at_target = []
    for g in range(n_gpus):
        pts = sorted(curves[g])
        if target_pl in prefill_sweep:
            tf = prefill_sweep[target_pl][g]["tflops"]
        else:
            tf = pts[-1][1]
            for (w0, t0), (w1, t1) in zip(pts, pts[1:]):
                if w0 <= target_pl <= w1 and w1 > w0:
                    tf = t0 + (t1 - t0) * (target_pl - w0) / (w1 - w0)
                    break
        at_target.append(tf)

    bottleneck_tf = min(at_target)
    balanced: dict[str, int] = {}
    for g, info in enumerate(gpus):
        min_w = int(round(info["min_w"]))
        max_w = int(round(info["max_w"]))
        if at_target[g] <= bottleneck_tf + 0.05:
            w = min(max_w, max(min_w, target_pl))
        else:
            w = interpolate_power_for_tflops(curves[g], bottleneck_tf, min_w, max_w)
            w = min(target_pl, max(min_w, w + headroom_w))
        balanced[info["bdf"]] = w
    return balanced, bottleneck_tf


def print_sweep_table(
    prefill: dict[int, list[dict[str, Any]]],
    decode: dict[int, list[dict[str, Any]]],
) -> None:
    n_gpus = len(next(iter(prefill.values())))
    hdr = ["PL (W)", "Sum (W)"] + [f"GPU{i} TF (MHz)" for i in range(n_gpus)] + [
        "TP min TF",
        "TF/W",
        "Decode min GB/s",
    ]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "|".join(["---:"] * len(hdr)) + "|")
    for pl in sorted(prefill):
        rows = prefill[pl]
        min_tf = min(r["tflops"] for r in rows)
        eff = min_tf / pl
        dec_str = "—"
        if pl in decode:
            dec_min = min(r["eff_gbps"] for r in decode[pl])
            dec_str = f"{dec_min:.1f}"
        cells = [str(pl), str(pl * n_gpus)]
        for r in rows:
            cells.append(f"{r['tflops']:.1f} ({int(round(r['sm_mhz']))})")
        cells.extend([f"{min_tf:.1f}", f"{eff:.3f}", dec_str])
        print("| " + " | ".join(cells) + " |")


def emit_startup_script(
    path: Path,
    limits_by_bdf: dict[str, int],
    hbm_unlock_bin: str | None,
) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        "# Generated by v100_power_balance.py",
        "# 1. Enable persistence mode so power limits persist and idle GPUs can downclock.",
        "nvidia-smi -pm 1",
        "",
        f"# 2. Per-GPU bin-matched power limits ({sum(limits_by_bdf.values())} W total).",
    ]
    for bdf, w in limits_by_bdf.items():
        lines.append(f"nvidia-smi -i {bdf} -pl {w}")
    if hbm_unlock_bin:
        lines.extend(
            [
                "",
                "# 3. Apply live HBM2 memory clock unlock.",
                f"if [ -x {hbm_unlock_bin} ]; then",
                f"  {hbm_unlock_bin} apply",
                "fi",
            ]
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    os.chmod(path, 0o755)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("sweep", "balance"):
        sp = sub.add_parser(name)
        sp.add_argument(
            "--limits",
            default="150,175,200,225,250,275,300",
            help="Comma-separated uniform power limits (W) to sweep (default: 150..300)",
        )
        sp.add_argument("--prefill-sec", type=float, default=5.0, help="Seconds per prefill point")
        sp.add_argument("--decode-sec", type=float, default=4.0, help="Seconds per decode point (0 to skip)")
        sp.add_argument("--enable-pm", action="store_true", help="Enable persistence mode (-pm 1) if disabled")
        sp.add_argument("--json-out", type=Path, default=None, help="Write raw JSON results to path")
        if name == "balance":
            sp.add_argument("--target-pl", type=int, default=250, help="Bottleneck card power limit target in W (default: 250)")
            sp.add_argument("--headroom-w", type=int, default=1, help="Extra headroom W on matched faster bins (default: 1)")
            sp.add_argument("--apply", action="store_true", help="Keep balanced limits applied after verification")
            sp.add_argument("--emit-script", type=Path, default=None, help="Write executable startup script to path")
            sp.add_argument(
                "--hbm-unlock-bin",
                default="/usr/local/sbin/v100-unlock",
                help="Path to v100-unlock binary for --emit-script (empty string to omit)",
            )

    args = ap.parse_args()
    gpus = query_gpus()
    if not gpus:
        print("No NVIDIA GPUs detected.", file=sys.stderr)
        return 1

    orig_limits = {g["bdf"]: int(round(g["limit_w"])) for g in gpus}
    if any(g["pm"].lower() != "enabled" for g in gpus):
        if args.enable_pm or args.cmd == "balance":
            print("Persistence mode disabled; enabling `nvidia-smi -pm 1` so power limits stick...")
            set_persistence_mode(True)
        else:
            print(
                "WARNING: persistence mode is disabled; nvidia-smi -pl will reset between runs!\n"
                "Re-run with --enable-pm (or `sudo nvidia-smi -pm 1`).",
                file=sys.stderr,
            )
            return 2

    min_cap = max(int(round(g["min_w"])) for g in gpus)
    max_cap = min(int(round(g["max_w"])) for g in gpus)
    raw_limits = [int(x.strip()) for x in args.limits.split(",") if x.strip()]
    limits = sorted({max(min_cap, min(max_cap, w)) for w in raw_limits})
    if args.cmd == "balance" and args.target_pl not in limits and min_cap <= args.target_pl <= max_cap:
        limits = sorted(set(limits) | {args.target_pl})

    prefill_res: dict[int, list[dict[str, Any]]] = {}
    decode_res: dict[int, list[dict[str, Any]]] = {}
    balanced_res: dict[str, Any] = {}

    mp.set_start_method("spawn")
    try:
        for pl in limits:
            lmap = {g["bdf"]: pl for g in gpus}
            print(f"[sweep] prefill GEMM @ {pl} W...", flush=True)
            prefill_res[pl] = measure_point(gpus, lmap, "prefill", args.prefill_sec)
            if args.decode_sec > 0:
                print(f"[sweep] decode MLP   @ {pl} W...", flush=True)
                decode_res[pl] = measure_point(gpus, lmap, "decode", args.decode_sec)

        print("\n=== Power-Limit Knee Sweep ===")
        print_sweep_table(prefill_res, decode_res)

        if args.cmd == "balance":
            balanced_limits, target_tf = compute_balanced_limits(
                gpus, prefill_res, args.target_pl, headroom_w=args.headroom_w
            )
            uniform_sum = args.target_pl * len(gpus)
            bal_sum = sum(balanced_limits.values())
            print(
                f"\n=== Computed Bin-Matched Power Limits (target bottleneck ~{target_tf:.2f} TFLOPS @ {args.target_pl} W) ==="
            )
            for g in gpus:
                w = balanced_limits[g["bdf"]]
                print(f"  GPU {g['gpu']} ({g['bdf']}): {w} W (delta {w - args.target_pl:+d} W)")
            print(f"  Total cap: {bal_sum} W vs {uniform_sum} W uniform ({bal_sum - uniform_sum:+d} W free)")

            print("\n[verify] Measuring matched limits live...", flush=True)
            ver_prefill = measure_point(gpus, balanced_limits, "prefill", args.prefill_sec)
            ver_decode = (
                measure_point(gpus, balanced_limits, "decode", args.decode_sec)
                if args.decode_sec > 0
                else []
            )
            tfs = [r["tflops"] for r in ver_prefill]
            spread_pct = (max(tfs) - min(tfs)) / min(tfs) * 100.0
            print(
                f"  Verified prefill: min={min(tfs):.2f} max={max(tfs):.2f} TFLOPS "
                f"(spread {spread_pct:.2f}%)"
            )
            for r in ver_prefill:
                print(
                    f"    GPU {r['gpu']} ({r['bdf']}, {r['limit_w']} W): "
                    f"{r['tflops']:.2f} TF, {r['sm_mhz']:.0f} MHz, {r['power_w']:.1f} W, {r['temp_c']} C"
                )
            if ver_decode:
                gbs = [r["eff_gbps"] for r in ver_decode]
                dec_spread = (max(gbs) - min(gbs)) / min(gbs) * 100.0
                print(
                    f"  Verified decode : min={min(gbs):.1f} max={max(gbs):.1f} GB/s "
                    f"(spread {dec_spread:.2f}%)"
                )

            balanced_res = {
                "target_pl": args.target_pl,
                "limits_by_bdf": balanced_limits,
                "total_w": bal_sum,
                "verified_prefill": ver_prefill,
                "verified_decode": ver_decode,
            }

            if args.emit_script:
                emit_startup_script(
                    args.emit_script,
                    balanced_limits,
                    args.hbm_unlock_bin or None,
                )
                print(f"\nWrote startup script: {args.emit_script}")

            if args.apply:
                set_power_limits(balanced_limits)
                print("Applied bin-matched power limits live.")
    finally:
        if not (args.cmd == "balance" and args.apply):
            set_power_limits(orig_limits)

    if args.json_out:
        payload = {
            "gpus": gpus,
            "prefill": {str(k): v for k, v in prefill_res.items()},
            "decode": {str(k): v for k, v in decode_res.items()},
            "balanced": balanced_res,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
