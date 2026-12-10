import os, time, ctypes, threading
import torch
import numpy as np

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
n_gpus = torch.cuda.device_count()
print(f"\nDetected {n_gpus} CUDA GPUs")
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    free_b, total_b = torch.cuda.mem_get_info(i)
    print(f"  GPU {i}: {props.name}  total={total_b/1024**2:.1f} MiB  free={free_b/1024**2:.1f} MiB")

# 1. Host DRAM bandwidth (multi-threaded torch copy on 256 MiB buffers)
def bench_host_dram(n_threads, mb=256, iters=20):
    torch.set_num_threads(n_threads)
    a = torch.empty(mb * 1024 * 1024 // 4, dtype=torch.float32)
    b = torch.empty_like(a)
    a.fill_(1.0); b.fill_(2.0)
    # Warmup
    b.copy_(a)
    t0 = time.perf_counter()
    for _ in range(iters):
        b.copy_(a)
    t1 = time.perf_counter()
    # Read + Write = 2 * mb MB
    gbps = (2.0 * mb / 1024.0) * iters / (t1 - t0)
    return gbps

print("\n=== 1. HOST DRAM BANDWIDTH (4x64GB DDR4-3200) ===")
for nt in (1, 4, 8, 12, 24):
    bw = bench_host_dram(nt, mb=256, iters=15)
    print(f"  threads={nt:2d}: copy R+W = {bw:6.1f} GB/s")

# 2. Per-GPU HBM2 bandwidth (128 MiB D2D copy => 256 MiB traffic, safe on GPUs 4-7!)
print("\n=== 2. PER-GPU HBM2 BANDWIDTH (ECC=On GPUs 0-3 vs ECC=Off GPUs 4-7) ===")
for i in range(n_gpus):
    with torch.cuda.device(i):
        a = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=f"cuda:{i}")
        b = torch.empty_like(a)
        a.fill_(1.0)
        for _ in range(5):
            b.copy_(a)
        torch.cuda.synchronize(i)
        t0 = time.perf_counter()
        iters = 80
        for _ in range(iters):
            b.copy_(a)
        torch.cuda.synchronize(i)
        dt = time.perf_counter() - t0
        bw = (2.0 * 128 / 1024.0) * iters / dt
        print(f"  GPU {i}: HBM2 D2D R+W = {bw:6.1f} GB/s")
        del a, b
        torch.cuda.empty_cache()

# 3. Single-GPU and Multi-GPU PCIe DMA (H2D, D2H, Bidir)
def bench_pcie_group(gpus, mode="h2d", mb=128, iters=40):
    # Pre-allocate pinned host + device buffers per GPU
    h_bufs = [torch.empty(mb * 1024 * 1024 // 4, dtype=torch.float32, pin_memory=True) for _ in gpus]
    d_bufs = [torch.empty(mb * 1024 * 1024 // 4, dtype=torch.float32, device=f"cuda:{g}") for g in gpus]
    if mode == "bidir":
        h_bufs2 = [torch.empty(mb * 1024 * 1024 // 4, dtype=torch.float32, pin_memory=True) for _ in gpus]
        d_bufs2 = [torch.empty(mb * 1024 * 1024 // 4, dtype=torch.float32, device=f"cuda:{g}") for g in gpus]
        s2 = [torch.cuda.Stream(device=f"cuda:{g}") for g in gpus]
    s1 = [torch.cuda.Stream(device=f"cuda:{g}") for g in gpus]
    for g in gpus:
        torch.cuda.synchronize(g)
    # Warmup
    for idx, g in enumerate(gpus):
        with torch.cuda.stream(s1[idx]):
            if mode == "h2d":
                d_bufs[idx].copy_(h_bufs[idx], non_blocking=True)
            elif mode == "d2h":
                h_bufs[idx].copy_(d_bufs[idx], non_blocking=True)
            else:
                d_bufs[idx].copy_(h_bufs[idx], non_blocking=True)
        if mode == "bidir":
            with torch.cuda.stream(s2[idx]):
                h_bufs2[idx].copy_(d_bufs2[idx], non_blocking=True)
    for g in gpus:
        torch.cuda.synchronize(g)

    t0 = time.perf_counter()
    for _ in range(iters):
        for idx, g in enumerate(gpus):
            with torch.cuda.stream(s1[idx]):
                if mode == "h2d":
                    d_bufs[idx].copy_(h_bufs[idx], non_blocking=True)
                elif mode == "d2h":
                    h_bufs[idx].copy_(d_bufs[idx], non_blocking=True)
                else:
                    d_bufs[idx].copy_(h_bufs[idx], non_blocking=True)
            if mode == "bidir":
                with torch.cuda.stream(s2[idx]):
                    h_bufs2[idx].copy_(d_bufs2[idx], non_blocking=True)
    for g in gpus:
        torch.cuda.synchronize(g)
    dt = time.perf_counter() - t0
    mult = 2.0 if mode == "bidir" else 1.0
    total_gb = len(gpus) * mult * (mb / 1024.0) * iters
    agg_gbps = total_gb / dt
    per_gpu = agg_gbps / len(gpus)
    del h_bufs, d_bufs
    if mode == "bidir":
        del h_bufs2, d_bufs2
    for g in gpus:
        with torch.cuda.device(g):
            torch.cuda.empty_cache()
    return agg_gbps, per_gpu

print("\n=== 3. PCIE DMA BANDWIDTH (Solo GPU, Group A 0-3, Group B 4-7, Dual 0-7 Simultaneous) ===")
for mode in ("h2d", "d2h", "bidir"):
    g0_agg, _ = bench_pcie_group([0], mode, mb=128, iters=30)
    g4_agg, _ = bench_pcie_group([4], mode, mb=128, iters=30)
    a_agg, a_pg = bench_pcie_group([0,1,2,3], mode, mb=128, iters=30)
    b_agg, b_pg = bench_pcie_group([4,5,6,7], mode, mb=128, iters=30)
    ab_agg, ab_pg = bench_pcie_group([0,1,2,3,4,5,6,7], mode, mb=128, iters=30)
    ratio = ab_agg / (a_agg + b_agg)
    print(f"  {mode.upper():5s} | GPU0={g0_agg:5.1f} GPU4={g4_agg:5.1f} | GrpA(0-3)={a_agg:5.1f} ({a_pg:4.1f}/gpu) | GrpB(4-7)={b_agg:5.1f} ({b_pg:4.1f}/gpu) | DUAL(0-7)={ab_agg:5.1f} GB/s ({ratio*100:5.1f}% of A+B)")

# 4. PCIe + Host DRAM simultaneously (simulating active CPU work + 8-GPU PCIe DMA)
print("\n=== 4. SIMULTANEOUS 8-GPU PCIE H2D + 8-THREAD CPU DRAM STREAM ===")
stop_flag = False
cpu_bw_res = []
def cpu_hammer():
    torch.set_num_threads(8)
    a = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32)
    b = torch.empty_like(a)
    a.fill_(1.0)
    cnt = 0
    t0 = time.perf_counter()
    while not stop_flag:
        b.copy_(a)
        cnt += 1
    dt = time.perf_counter() - t0
    cpu_bw_res.append((2.0 * 128 / 1024.0) * cnt / max(dt, 1e-6))

th = threading.Thread(target=cpu_hammer)
th.start()
time.sleep(0.2)
ab_h2d_under_cpu, _ = bench_pcie_group([0,1,2,3,4,5,6,7], "h2d", mb=128, iters=30)
stop_flag = True
th.join()
print(f"  8-GPU H2D under 8-thread CPU DRAM copy: PCIe={ab_h2d_under_cpu:5.1f} GB/s, CPU DRAM={cpu_bw_res[0]:5.1f} GB/s, Combined={ab_h2d_under_cpu+cpu_bw_res[0]:5.1f} GB/s")

# 5. NVLink P2P intra-group bandwidth (solo vs dual)
def bench_nvlink_pairs(pairs, mb=128, iters=40):
    bufs = []
    streams = []
    for src, dst in pairs:
        a = torch.empty(mb * 1024 * 1024 // 4, dtype=torch.float32, device=f"cuda:{src}")
        b = torch.empty(mb * 1024 * 1024 // 4, dtype=torch.float32, device=f"cuda:{dst}")
        bufs.append((a, b, src, dst))
        streams.append(torch.cuda.Stream(device=f"cuda:{dst}"))
    for a, b, src, dst in bufs:
        b.copy_(a)
    for _, _, src, dst in bufs:
        torch.cuda.synchronize(src); torch.cuda.synchronize(dst)
    t0 = time.perf_counter()
    for _ in range(iters):
        for (a, b, src, dst), st in zip(bufs, streams):
            with torch.cuda.stream(st):
                b.copy_(a, non_blocking=True)
    for _, _, src, dst in bufs:
        torch.cuda.synchronize(src); torch.cuda.synchronize(dst)
    dt = time.perf_counter() - t0
    gbps = len(pairs) * (mb / 1024.0) * iters / dt
    del bufs
    for g in set(x for p in pairs for x in p):
        with torch.cuda.device(g):
            torch.cuda.empty_cache()
    return gbps

print("\n=== 5. NVLINK P2P RING BANDWIDTH (Solo Group A, Solo Group B, Dual Simultaneous) ===")
ring_a = [(0,1),(1,2),(2,3),(3,0)]
ring_b = [(4,5),(5,6),(6,7),(7,4)]
nv_a = bench_nvlink_pairs(ring_a, mb=128, iters=40)
nv_b = bench_nvlink_pairs(ring_b, mb=128, iters=40)
nv_ab = bench_nvlink_pairs(ring_a + ring_b, mb=128, iters=40)
print(f"  NVLink ring | GrpA(0-3)={nv_a:6.1f} GB/s | GrpB(4-7)={nv_b:6.1f} GB/s | DUAL(0-7)={nv_ab:6.1f} GB/s ({nv_ab/(nv_a+nv_b)*100:5.1f}% of A+B)")

# 6. Host-UVA zero-copy random-gather kernel BW (matches TS-QJL2 / Q4S Host-UVA refinement!)
print("\n=== 6. HOST-UVA ZERO-COPY RANDOM PAGE READS (16KB chunks, matches TS-QJL2/Q4S Host Refinement) ===")
from torch.utils.cpp_extension import load_inline
uva_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void k_uva_gather(const float4* __restrict__ host_slab,
                             const int* __restrict__ page_ids,
                             float* __restrict__ out,
                             int n_pages, int vecs_per_page) {
    int p = blockIdx.x;
    if (p >= n_pages) return;
    int pid = page_ids[p];
    const float4* src = host_slab + (size_t)pid * vecs_per_page;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < vecs_per_page; i += blockDim.x) {
        float4 v = __ldg(src + i);
        acc += v.x + v.y + v.z + v.w;
    }
    if (threadIdx.x == 0) out[p] = acc;
}

torch::Tensor alloc_mapped_pinned_f32(int64_t numel) {
    void* ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&ptr, numel * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable);
    TORCH_CHECK(err == cudaSuccess, "cudaHostAlloc failed");
    memset(ptr, 0, numel * sizeof(float));
    return torch::from_blob(ptr, {numel}, [](void* p){ cudaFreeHost(p); },
                            torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));
}

void run_uva_gather(torch::Tensor host_slab, torch::Tensor page_ids, torch::Tensor out, int vecs_per_page) {
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, host_slab.data_ptr(), 0);
    TORCH_CHECK(err == cudaSuccess, "cudaHostGetDevicePointer failed");
    int n_pages = (int)page_ids.size(0);
    k_uva_gather<<<n_pages, 128>>>((const float4*)dev_ptr, page_ids.data_ptr<int>(), out.data_ptr<float>(), n_pages, vecs_per_page);
}
"""
uva_ext = load_inline(
    name="bench_uva_gather_v1",
    cpp_sources="",
    cuda_sources=uva_src,
    functions=["alloc_mapped_pinned_f32", "run_uva_gather"],
    extra_cuda_cflags=["-O3", "-arch=sm_70"],
    verbose=False,
)

# 256 MiB mapped pinned slab per GPU = 16384 pages of 16 KiB (1024 float4 per page)
def bench_uva_group(gpus, slab_mb=256, n_pages=4096, iters=30):
    vecs_per_page = 1024  # 16 KiB
    total_pages = (slab_mb * 1024 * 1024) // (vecs_per_page * 16)
    slabs = [uva_ext.alloc_mapped_pinned_f32(slab_mb * 1024 * 1024 // 4) for _ in gpus]
    pids = [torch.randint(0, total_pages, (n_pages,), dtype=torch.int32, device=f"cuda:{g}") for g in gpus]
    outs = [torch.empty((n_pages,), dtype=torch.float32, device=f"cuda:{g}") for g in gpus]
    streams = [torch.cuda.Stream(device=f"cuda:{g}") for g in gpus]
    for idx, g in enumerate(gpus):
        with torch.cuda.device(g), torch.cuda.stream(streams[idx]):
            uva_ext.run_uva_gather(slabs[idx], pids[idx], outs[idx], vecs_per_page)
    for g in gpus:
        torch.cuda.synchronize(g)
    t0 = time.perf_counter()
    for _ in range(iters):
        for idx, g in enumerate(gpus):
            with torch.cuda.device(g), torch.cuda.stream(streams[idx]):
                uva_ext.run_uva_gather(slabs[idx], pids[idx], outs[idx], vecs_per_page)
    for g in gpus:
        torch.cuda.synchronize(g)
    dt = time.perf_counter() - t0
    gb_total = len(gpus) * n_pages * 16384 * iters / (1024**3)
    agg = gb_total / dt
    del slabs, pids, outs
    for g in gpus:
        with torch.cuda.device(g):
            torch.cuda.empty_cache()
    return agg, agg / len(gpus)

u0, _ = bench_uva_group([0])
u4, _ = bench_uva_group([4])
ua, ua_pg = bench_uva_group([0,1,2,3])
ub, ub_pg = bench_uva_group([4,5,6,7])
uab, uab_pg = bench_uva_group([0,1,2,3,4,5,6,7])
print(f"  UVA 16KB gather | GPU0={u0:5.1f} GPU4={u4:5.1f} | GrpA(0-3)={ua:5.1f} ({ua_pg:4.1f}/gpu) | GrpB(4-7)={ub:5.1f} ({ub_pg:4.1f}/gpu) | DUAL(0-7)={uab:5.1f} GB/s ({uab/(ua+ub)*100:5.1f}% of A+B)")
