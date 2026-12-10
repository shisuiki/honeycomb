import os, time
import torch
from torch.utils.cpp_extension import load_inline

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
cpp_hdr = """
torch::Tensor alloc_mapped_pinned_f32(int64_t numel);
void run_uva_gather(torch::Tensor host_slab, torch::Tensor page_ids, torch::Tensor out, int vecs_per_page);
"""
uva_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstring>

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
    name="bench_uva_gather_v2",
    cpp_sources=cpp_hdr,
    cuda_sources=uva_src,
    functions=["alloc_mapped_pinned_f32", "run_uva_gather"],
    extra_cuda_cflags=["-O3", "-arch=sm_70"],
    verbose=False,
)

def bench_uva_group(gpus, slab_mb=256, n_pages=4096, page_kb=16, iters=25):
    vecs_per_page = (page_kb * 1024) // 16
    total_pages = (slab_mb * 1024 * 1024) // (page_kb * 1024)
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
    gb_total = len(gpus) * n_pages * (page_kb * 1024) * iters / (1024**3)
    agg = gb_total / dt
    del slabs, pids, outs
    for g in gpus:
        with torch.cuda.device(g):
            torch.cuda.empty_cache()
    return agg, agg / len(gpus)

for pkb, npg in ((1, 16384), (4, 8192), (16, 4096)):
    u0, _ = bench_uva_group([0], page_kb=pkb, n_pages=npg)
    u4, _ = bench_uva_group([4], page_kb=pkb, n_pages=npg)
    ua, ua_pg = bench_uva_group([0,1,2,3], page_kb=pkb, n_pages=npg)
    ub, ub_pg = bench_uva_group([4,5,6,7], page_kb=pkb, n_pages=npg)
    uab, uab_pg = bench_uva_group([0,1,2,3,4,5,6,7], page_kb=pkb, n_pages=npg)
    print(f"  UVA {pkb:2d}KB gather | GPU0={u0:5.1f} GPU4={u4:5.1f} | GrpA(0-3)={ua:5.1f} ({ua_pg:4.1f}/gpu) | GrpB(4-7)={ub:5.1f} ({ub_pg:4.1f}/gpu) | DUAL(0-7)={uab:5.1f} GB/s ({uab/(ua+ub)*100:5.1f}% of A+B)")
