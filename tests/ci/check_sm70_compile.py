#!/usr/bin/env python3
"""Headless Volta (sm_70) CUDA & C compilation + ptxas register-spill CI verifier.

Runs on any CPU-only Linux host with the CUDA Toolkit (`nvcc`) installed — no GPU
required! Supports parallel CI sharding via `--scope`:
  - `standalone`: compiles `tests/benchmarks/micro/v100_sm_split/bench_v100_sm_split.cu`
                  and `tools/v100-ops/v100-idle-governor.c` (with minimal NVML stub).
  - `q4sfuse`:    compiles all 13 `packages/q4sfuse/q4sfuse/csrc/*.cu` kernels.
  - `q27fuse`:    compiles all 23 `packages/q27fuse/q27fuse/csrc/*.cu` kernels.
  - `inkling-v100`: compiles all 18 `packages/inkling-v100/inkling_v100/csrc/*.cu` kernels.
  - `all`:        runs all four scopes sequentially.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

PTXAS_FN_RE = re.compile(r"Compiling entry function '([^']+)'")
PTXAS_MEM_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
PTXAS_REG_RE = re.compile(r"Used\s+(\d+)\s+registers")

# Kernels explicitly required to maintain strictly 0 spill stores and 0 spill loads on sm_70.
STRICT_ZERO_SPILL_FILES = {
    "bench_v100_sm_split.cu",
    "q4s_ple_uva.cu",
    "q4s_qsa_nvfp4.cu",
    "q4s_dfly2_ops.cu",
    "q4s_dfly2_w4.cu",
    "q4s_draft_screen.cu",
    "q4s_tp4_dp.cu",
    "q4s_ep4_route.cu",
    "q4s_ep4_moe_fused.cu",
    "q4s_ep4_gguf_fused.cu",
    "q4s_fp8_dense.cu",
    "q4s_q8_0_dense.cu",
}


@dataclass
class KernelReport:
    name: str
    regs: int
    stack_b: int
    spill_st_b: int
    spill_ld_b: int


def _parse_ptxas(output: str) -> list[KernelReport]:
    reports: list[KernelReport] = []
    cur_fn: str | None = None
    cur_stack = cur_st = cur_ld = 0
    for line in output.splitlines():
        m_fn = PTXAS_FN_RE.search(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            cur_stack = cur_st = cur_ld = 0
            continue
        m_mem = PTXAS_MEM_RE.search(line)
        if m_mem and cur_fn:
            cur_stack, cur_st, cur_ld = (int(m_mem.group(1)), int(m_mem.group(2)), int(m_mem.group(3)))
            continue
        m_reg = PTXAS_REG_RE.search(line)
        if m_reg and cur_fn:
            reports.append(
                KernelReport(
                    name=cur_fn,
                    regs=int(m_reg.group(1)),
                    stack_b=cur_stack,
                    spill_st_b=cur_st,
                    spill_ld_b=cur_ld,
                )
            )
            cur_fn = None
    return reports


def _find_nvcc() -> str:
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12.9/bin/nvcc", "/usr/local/cuda-12.8/bin/nvcc"):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError("nvcc not found in PATH or /usr/local/cuda*/bin")


def _torch_include_flags() -> tuple[list[str], str]:
    import sysconfig
    import torch
    from torch.utils.cpp_extension import include_paths

    try:
        inc_paths = include_paths(device_type="cuda")
    except TypeError:
        inc_paths = include_paths(cuda=True)
    flags = [f"-I{p}" for p in inc_paths]
    py_inc = sysconfig.get_path("include")
    if py_inc:
        flags.append(f"-I{py_inc}")
    # Match PyTorch C++ ABI & standard macros (PyTorch 2.10+ requires C++20)
    abi = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
    flags.append(f"-D_GLIBCXX_USE_CXX11_ABI={abi}")
    flags.append("-DTORCH_EXTENSION_NAME=hc_ci_check")
    flags.append("-DTORCH_API_INCLUDE_EXTENSION_H")
    std_flag = "-std=c++17"
    for p in inc_paths:
        aten_h = Path(p) / "ATen" / "ATen.h"
        if aten_h.is_file() and "C++20" in aten_h.read_text(errors="replace"):
            std_flag = "-std=c++20"
            break
    return flags, std_flag


def _compile_cu(
    nvcc: str,
    cu_path: Path,
    out_dir: Path,
    extra_flags: list[str],
    std_flag: str = "-std=c++17",
) -> tuple[Path, int, list[KernelReport], str]:
    obj_path = out_dir / f"{cu_path.stem}.o"
    cmd = [
        nvcc,
        "-O3",
        std_flag,
        "--use_fast_math",
        "-gencode=arch=compute_70,code=sm_70",
        "-Xptxas=-v",
        "-Xcompiler=-fPIC",
        f"-I{cu_path.parent}",
        *extra_flags,
        "-c",
        str(cu_path),
        "-o",
        str(obj_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    combined = proc.stdout + "\n" + proc.stderr
    reports = _parse_ptxas(combined)
    return cu_path, proc.returncode, reports, combined


def _check_idle_governor_c(out_dir: Path) -> None:
    cc = shutil.which("gcc") or shutil.which("cc")
    assert cc, "No C compiler (gcc/cc) found"
    src = REPO_ROOT / "tools" / "v100-ops" / "v100-idle-governor.c"
    stub_inc = out_dir / "nvml_stub"
    stub_inc.mkdir(parents=True, exist_ok=True)
    # Minimal NVML header stub covering the symbols referenced by v100-idle-governor.c
    (stub_inc / "nvml.h").write_text(
        """#ifndef NVML_STUB_H
#define NVML_STUB_H
typedef int nvmlReturn_t;
typedef void* nvmlDevice_t;
typedef struct { unsigned int gpu; unsigned int memory; } nvmlUtilization_t;
typedef enum { NVML_CLOCK_GRAPHICS = 0, NVML_CLOCK_SM = 1, NVML_CLOCK_MEM = 2 } nvmlClockType_t;
#define NVML_SUCCESS 0
#define NVML_ERROR_NOT_SUPPORTED 3
const char* nvmlErrorString(nvmlReturn_t);
nvmlReturn_t nvmlInit_v2(void);
nvmlReturn_t nvmlShutdown(void);
nvmlReturn_t nvmlDeviceGetCount_v2(unsigned int*);
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned int, nvmlDevice_t*);
nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t, char*, unsigned int);
nvmlReturn_t nvmlDeviceGetUtilizationRates(nvmlDevice_t, nvmlUtilization_t*);
nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t, nvmlClockType_t, unsigned int*);
nvmlReturn_t nvmlDeviceGetPowerUsage(nvmlDevice_t, unsigned int*);
nvmlReturn_t nvmlDeviceSetGpuLockedClocks(nvmlDevice_t, unsigned int, unsigned int);
nvmlReturn_t nvmlDeviceResetGpuLockedClocks(nvmlDevice_t);
nvmlReturn_t nvmlDeviceGetSupportedMemoryClocks(nvmlDevice_t, unsigned int*, unsigned int*);
nvmlReturn_t nvmlDeviceGetSupportedGraphicsClocks(nvmlDevice_t, unsigned int, unsigned int*, unsigned int*);
nvmlReturn_t nvmlDeviceSetApplicationsClocks(nvmlDevice_t, unsigned int, unsigned int);
nvmlReturn_t nvmlDeviceResetApplicationsClocks(nvmlDevice_t);
#endif
"""
    )
    obj = out_dir / "v100-idle-governor.o"
    proc = subprocess.run(
        [cc, "-O2", "-Wall", "-Wextra", f"-I{stub_inc}", "-c", str(src), "-o", str(obj)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout + proc.stderr, file=sys.stderr)
        raise SystemExit(f"FAIL: {src} failed C compilation")
    print(f"[PASS] C compile check: {src.relative_to(REPO_ROOT)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile sm_70 CUDA kernels and audit ptxas spills.")
    ap.add_argument(
        "--scope",
        choices=("standalone", "q4sfuse", "q27fuse", "inkling-v100", "all"),
        default="standalone",
    )
    ap.add_argument("-j", "--jobs", type=int, default=min(4, os.cpu_count() or 2))
    ap.add_argument("--strict-zero-spills", action="store_true", help="Fail if any strict kernel spills >0 B")
    args = ap.parse_args()

    nvcc = _find_nvcc()
    ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    print(f"Using {nvcc} ({ver})")

    scopes = ["standalone", "q4sfuse", "q27fuse", "inkling-v100"] if args.scope == "all" else [args.scope]
    failures: list[str] = []

    with tempfile.TemporaryDirectory(prefix="hc_sm70_ci_") as td:
        out_dir = Path(td)
        if "standalone" in scopes:
            _check_idle_governor_c(out_dir)

        cu_jobs: list[tuple[Path, list[str], str]] = []
        torch_flags: list[str] | None = None
        torch_std = "-std=c++17"

        if "standalone" in scopes:
            cu_jobs.append((REPO_ROOT / "tests/benchmarks/micro/v100_sm_split/bench_v100_sm_split.cu", [], "-std=c++17"))

        pkg_map = {
            "q4sfuse": REPO_ROOT / "packages/q4sfuse/q4sfuse/csrc",
            "q27fuse": REPO_ROOT / "packages/q27fuse/q27fuse/csrc",
            "inkling-v100": REPO_ROOT / "packages/inkling-v100/inkling_v100/csrc",
        }
        for s in scopes:
            if s in pkg_map:
                if torch_flags is None:
                    torch_flags, torch_std = _torch_include_flags()
                for cu in sorted(pkg_map[s].glob("*.cu")):
                    cu_jobs.append((cu, torch_flags, torch_std))

        print(f"Compiling {len(cu_jobs)} Volta sm_70 .cu file(s) with jobs={args.jobs} ({torch_std})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [pool.submit(_compile_cu, nvcc, cu, out_dir, fl, std) for cu, fl, std in cu_jobs]
            for fut in concurrent.futures.as_completed(futs):
                cu_path, rc, reports, log = fut.result()
                rel = cu_path.relative_to(REPO_ROOT)
                if rc != 0:
                    print(f"[FAIL] {rel} (rc={rc})\n{log}", file=sys.stderr, flush=True)
                    failures.append(f"{rel}: compile error")
                    continue
                max_regs = max((r.regs for r in reports), default=0)
                max_sp_st = max((r.spill_st_b for r in reports), default=0)
                max_sp_ld = max((r.spill_ld_b for r in reports), default=0)
                max_stk = max((r.stack_b for r in reports), default=0)
                status = "PASS"
                if args.strict_zero_spills and cu_path.name in STRICT_ZERO_SPILL_FILES and (max_sp_st > 0 or max_sp_ld > 0):
                    status = "FAIL(SPILL)"
                    failures.append(f"{rel}: spill_st={max_sp_st}B spill_ld={max_sp_ld}B")
                print(
                    f"[{status:11s}] {str(rel):58s} kernels={len(reports):2d} "
                    f"max_regs={max_regs:3d} stack={max_stk:4d}B spill_st={max_sp_st:4d}B spill_ld={max_sp_ld:4d}B",
                    flush=True,
                )

    if failures:
        print("\nFAILURES:\n  - " + "\n  - ".join(failures), file=sys.stderr)
        sys.exit(1)
    print(f"\nALL {len(cu_jobs)} sm_70 CUDA FILES COMPILED CLEANLY!")


if __name__ == "__main__":
    main()
