// Volta V100 Power-Capping & Spatial SM-Splitting Microbenchmark
// Inspired by UW SyFi Lab ("The Missing Term in Speed of Light", Dec 2026).
//
// Uses dynamic shared memory >= 52 KiB per CTA (V100 max SMEM/SM = 96 KiB) to
// guarantee strictly 1 CTA per SM on sm_70 (80 SMs total), enabling exact,
// hardware-verified spatial SM partitioning across two concurrent streams
// without Hopper/Blackwell Green Contexts:
//   - stream_mma: N_mma SMs running FP16 Tensor-Core WMMA (16x16x16, FP32 acc)
//   - stream_aux: (80 - N_mma) SMs running one of three realistic partner loads:
//       (A) L2-resident FP16 GEMV / QSA Stage-A score-sieve (4 MiB < 6 MiB L2)
//       (B) HBM2-streaming NVFP4-style unpack+FMA GEMV (128 MiB >> 6 MiB L2)
//       (C) Host-UVA PCIe read (32 MiB mapped pinned RAM, PLE / refine-like)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

using namespace nvcuda;

// 52 KiB dynamic SMEM ensures 2 * 52 KiB = 104 KiB > 96 KiB V100 SM limit => 1 CTA/SM!
static constexpr int SMEM_PER_CTA = 53248;
static constexpr int CTA_THREADS = 512;  // 16 warps per SM (4 warps per Volta sub-core)
static constexpr int NUM_WARPS = CTA_THREADS / 32;

__device__ __forceinline__ unsigned int get_smid() {
    unsigned int ret;
    asm volatile("mov.u32 %0, %smid;" : "=r"(ret));
    return ret;
}

// ---------------------------------------------------------------------------
// 1. Timed MMA spike kernel (SyFi Figs 1-4): runs on `gridDim.x` SMs for `duration_ms`
//    Returns total WMMA ops completed across all CTAs in `out_ops`.
// ---------------------------------------------------------------------------
__global__ void k_mma_spike_timed(
    const half* __restrict__ a_in,
    const half* __restrict__ b_in,
    float* __restrict__ out_sink,
    unsigned long long* __restrict__ out_ops,
    unsigned int* __restrict__ out_smids,
    int target_cycles_lo,
    unsigned long long target_ns) {
    extern __shared__ unsigned char smem_raw[];
    half* smem_a = reinterpret_cast<half*>(smem_raw);
    half* smem_b = smem_a + NUM_WARPS * 256;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        out_smids[blockIdx.x] = get_smid();
    }

    // Load per-warp 16x16 tiles into SMEM once (zero global traffic during spike)
    for (int i = tid; i < NUM_WARPS * 256; i += CTA_THREADS) {
        smem_a[i] = a_in[i];
        smem_b[i] = b_in[i];
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1, fc2, fc3;

    wmma::load_matrix_sync(fa0, smem_a + warp * 256, 16);
    wmma::load_matrix_sync(fa1, smem_a + ((warp + 1) & (NUM_WARPS - 1)) * 256, 16);
    wmma::load_matrix_sync(fb0, smem_b + warp * 256, 16);
    wmma::load_matrix_sync(fb1, smem_b + ((warp + 1) & (NUM_WARPS - 1)) * 256, 16);
    wmma::fill_fragment(fc0, 0.0f);
    wmma::fill_fragment(fc1, 0.0f);
    wmma::fill_fragment(fc2, 0.0f);
    wmma::fill_fragment(fc3, 0.0f);

    unsigned long long t0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    unsigned long long iters = 0;

    while (true) {
        #pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            // Alternate both operands every instruction to maximize switching power (real GEMM behavior)
            wmma::mma_sync(fc0, fa0, fb0, fc0);
            wmma::mma_sync(fc3, fa1, fb1, fc3);
            wmma::mma_sync(fc1, fa0, fb1, fc1);
            wmma::mma_sync(fc2, fa1, fb0, fc2);
        }
        iters += 32;  // 32 WMMA 16x16x16 instructions per warp per loop
        unsigned long long now = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if ((now - t0) >= target_ns) break;
    }

    if (lane == 0) {
        atomicAdd(out_ops, iters);
    }
    // Prevent DCE
    float acc = fc0.x[0] + fc1.x[0] + fc2.x[0] + fc3.x[0];
    if (acc == 1.234567e30f) {
        out_sink[blockIdx.x * NUM_WARPS + warp] = acc;
    }
}

// ---------------------------------------------------------------------------
// 2. Work-conserving fixed-FLOP MMA kernel (for Sequential vs Colocated splits)
//    Claims chunks from `tile_ctr` until `total_tiles` is reached.
// ---------------------------------------------------------------------------
__global__ void k_mma_fixed_work(
    const half* __restrict__ a_in,
    const half* __restrict__ b_in,
    float* __restrict__ out_sink,
    int* __restrict__ tile_ctr,
    int total_tiles,
    int mmas_per_tile,
    unsigned int* __restrict__ out_smids) {
    extern __shared__ unsigned char smem_raw[];
    half* smem_a = reinterpret_cast<half*>(smem_raw);
    half* smem_b = smem_a + NUM_WARPS * 256;
    __shared__ int s_tile;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;

    if (tid == 0) {
        out_smids[blockIdx.x] = get_smid();
    }

    for (int i = tid; i < NUM_WARPS * 256; i += CTA_THREADS) {
        smem_a[i] = a_in[i];
        smem_b[i] = b_in[i];
    }
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1, fc2, fc3;

    wmma::load_matrix_sync(fa0, smem_a + warp * 256, 16);
    wmma::load_matrix_sync(fa1, smem_a + ((warp + 1) & (NUM_WARPS - 1)) * 256, 16);
    wmma::load_matrix_sync(fb0, smem_b + warp * 256, 16);
    wmma::load_matrix_sync(fb1, smem_b + ((warp + 1) & (NUM_WARPS - 1)) * 256, 16);
    wmma::fill_fragment(fc0, 0.0f);
    wmma::fill_fragment(fc1, 0.0f);
    wmma::fill_fragment(fc2, 0.0f);
    wmma::fill_fragment(fc3, 0.0f);

    while (true) {
        if (tid == 0) {
            s_tile = atomicAdd(tile_ctr, 1);
        }
        __syncthreads();
        if (s_tile >= total_tiles) break;

        for (int r = 0; r < mmas_per_tile; ++r) {
            #pragma unroll 4
            for (int k = 0; k < 4; ++k) {
                wmma::mma_sync(fc0, fa0, fb0, fc0);
                wmma::mma_sync(fc3, fa1, fb1, fc3);
                wmma::mma_sync(fc1, fa0, fb1, fc1);
                wmma::mma_sync(fc2, fa1, fb0, fc2);
            }
        }
    }

    float acc = fc0.x[0] + fc1.x[0] + fc2.x[0] + fc3.x[0];
    if (acc == 1.234567e30f) {
        out_sink[blockIdx.x * NUM_WARPS + warp] = acc;
    }
}

// ---------------------------------------------------------------------------
// 3A. Work-conserving L2-resident GEMV / QSA score-sieve partner (4 MiB < 6 MiB L2)
//     Each tile reads `vecs_per_tile` float4s (16 B each) from L2-resident buf.
// ---------------------------------------------------------------------------
__global__ void k_l2_gemv_fixed_work(
    const float4* __restrict__ l2_buf,
    int buf_n_float4,
    float* __restrict__ out_sink,
    int* __restrict__ tile_ctr,
    int total_tiles,
    int inner_passes,
    unsigned int* __restrict__ out_smids) {
    extern __shared__ unsigned char smem_raw[];
    __shared__ int s_tile;
    const int tid = threadIdx.x;
    if (tid == 0) {
        out_smids[blockIdx.x] = get_smid();
        // Touch smem so compiler keeps dynamic smem live
        smem_raw[0] = (unsigned char)(blockIdx.x & 0xFF);
    }

    const int mask = buf_n_float4 - 1;  // power of 2 (262144 float4 = 4 MiB)
    float acc0 = 0.0f, acc1 = 0.0f;

    while (true) {
        if (tid == 0) {
            s_tile = atomicAdd(tile_ctr, 1);
        }
        __syncthreads();
        if (s_tile >= total_tiles) break;

        int base = (s_tile * 4096 + tid) & mask;
        for (int p = 0; p < inner_passes; ++p) {
            int idx0 = (base + (p * 2) * CTA_THREADS) & mask;
            int idx1 = (base + (p * 2 + 1) * CTA_THREADS) & mask;
            // Cache in L2, bypass L1 so we truly measure L2 bandwidth (SM clock domain)
            float4 v0 = __ldcg(l2_buf + idx0);
            float4 v1 = __ldcg(l2_buf + idx1);
            acc0 = fmaf(v0.x, v1.x, acc0);
            acc1 = fmaf(v0.y, v1.y, acc1);
            acc0 = fmaf(v0.z, v1.z, acc0);
            acc1 = fmaf(v0.w, v1.w, acc1);
        }
    }

    if (acc0 + acc1 == 1.234567e30f) {
        out_sink[blockIdx.x * CTA_THREADS + tid] = acc0 + acc1;
    }
}

// ---------------------------------------------------------------------------
// 3B. Work-conserving HBM2-streaming NVFP4-unpack GEMV partner (128 MiB >> 6 MiB L2)
//     Each tile streams 512 KiB from HBM2 (128 MiB / 256 tiles) with nibble unpack+FMA.
// ---------------------------------------------------------------------------
__global__ void k_hbm_gemv_fixed_work(
    const uint4* __restrict__ hbm_buf,
    int buf_n_uint4,
    float* __restrict__ out_sink,
    int* __restrict__ tile_ctr,
    int total_tiles,
    int uint4_per_tile,
    unsigned int* __restrict__ out_smids) {
    extern __shared__ unsigned char smem_raw[];
    __shared__ int s_tile;
    const int tid = threadIdx.x;
    if (tid == 0) {
        out_smids[blockIdx.x] = get_smid();
        smem_raw[0] = (unsigned char)(blockIdx.x & 0xFF);
    }

    const int mask = buf_n_uint4 - 1;  // power of 2 (8,388,608 uint4 = 128 MiB)
    float acc = 0.0f;

    while (true) {
        if (tid == 0) {
            s_tile = atomicAdd(tile_ctr, 1);
        }
        __syncthreads();
        if (s_tile >= total_tiles) break;

        int start = (s_tile * uint4_per_tile) & mask;
        for (int off = tid; off < uint4_per_tile; off += CTA_THREADS) {
            uint4 w = __ldg(hbm_buf + ((start + off) & mask));
            // Lightweight NVFP4-style nibble unpack + FMA (HBM2-bandwidth bound)
            float f0 = (float)((int)(w.x & 0xF) - 8);
            float f1 = (float)((int)((w.x >> 4) & 0xF) - 8);
            float f2 = (float)((int)(w.y & 0xF) - 8);
            float f3 = (float)((int)((w.y >> 4) & 0xF) - 8);
            float f4 = (float)((int)(w.z & 0xF) - 8);
            float f5 = (float)((int)(w.w & 0xF) - 8);
            acc = fmaf(f0, f1, acc);
            acc = fmaf(f2, f3, acc);
            acc = fmaf(f4, f5, acc);
        }
    }

    if (acc == 1.234567e30f) {
        out_sink[blockIdx.x * CTA_THREADS + tid] = acc;
    }
}

// ---------------------------------------------------------------------------
// 3C. Work-conserving Host-UVA PCIe streaming partner (32 MiB mapped pinned host RAM)
//     Mirrors PLE UVA / Host-UVA refinement slab reads over PCIe 3.0 x16.
// ---------------------------------------------------------------------------
__global__ void k_uva_pcie_fixed_work(
    const float4* __restrict__ uva_buf,
    int buf_n_float4,
    float* __restrict__ out_sink,
    int* __restrict__ tile_ctr,
    int total_tiles,
    int float4_per_tile,
    unsigned int* __restrict__ out_smids) {
    extern __shared__ unsigned char smem_raw[];
    __shared__ int s_tile;
    const int tid = threadIdx.x;
    if (tid == 0) {
        out_smids[blockIdx.x] = get_smid();
        smem_raw[0] = (unsigned char)(blockIdx.x & 0xFF);
    }

    const int mask = buf_n_float4 - 1;  // power of 2 (8,388,608 float4 = 128 MiB mapped host)
    float acc = 0.0f;

    while (true) {
        if (tid == 0) {
            s_tile = atomicAdd(tile_ctr, 1);
        }
        __syncthreads();
        if (s_tile >= total_tiles) break;

        int start = (s_tile * float4_per_tile) & mask;
        for (int off = tid; off < float4_per_tile; off += CTA_THREADS) {
            float4 v = __ldcg(uva_buf + ((start + off) & mask));
            acc += (v.x + v.y + v.z + v.w);
        }
    }

    if (acc == 1.234567e30f) {
        out_sink[blockIdx.x * CTA_THREADS + tid] = acc;
    }
}

// ---------------------------------------------------------------------------
// C ABI exports for clean ctypes invocation from run_v100_sm_split.py
// ---------------------------------------------------------------------------
extern "C" {

int hc_init_sm_split_attrs() {
    cudaError_t e = cudaSuccess;
    e = cudaFuncSetAttribute(k_mma_spike_timed, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_PER_CTA);
    if (e != cudaSuccess) return (int)e;
    e = cudaFuncSetAttribute(k_mma_fixed_work, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_PER_CTA);
    if (e != cudaSuccess) return (int)e;
    e = cudaFuncSetAttribute(k_l2_gemv_fixed_work, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_PER_CTA);
    if (e != cudaSuccess) return (int)e;
    e = cudaFuncSetAttribute(k_hbm_gemv_fixed_work, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_PER_CTA);
    if (e != cudaSuccess) return (int)e;
    e = cudaFuncSetAttribute(k_uva_pcie_fixed_work, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_PER_CTA);
    return (int)e;
}

int hc_launch_mma_spike(
    int n_sms,
    const void* a_in,
    const void* b_in,
    void* out_sink,
    void* out_ops,
    void* out_smids,
    unsigned long long target_ns,
    void* stream_ptr) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_mma_spike_timed<<<n_sms, CTA_THREADS, SMEM_PER_CTA, st>>>(
        reinterpret_cast<const half*>(a_in),
        reinterpret_cast<const half*>(b_in),
        reinterpret_cast<float*>(out_sink),
        reinterpret_cast<unsigned long long*>(out_ops),
        reinterpret_cast<unsigned int*>(out_smids),
        0,
        target_ns);
    return (int)cudaGetLastError();
}

int hc_launch_mma_fixed(
    int n_sms,
    const void* a_in,
    const void* b_in,
    void* out_sink,
    void* tile_ctr,
    int total_tiles,
    int mmas_per_tile,
    void* out_smids,
    void* stream_ptr) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_mma_fixed_work<<<n_sms, CTA_THREADS, SMEM_PER_CTA, st>>>(
        reinterpret_cast<const half*>(a_in),
        reinterpret_cast<const half*>(b_in),
        reinterpret_cast<float*>(out_sink),
        reinterpret_cast<int*>(tile_ctr),
        total_tiles,
        mmas_per_tile,
        reinterpret_cast<unsigned int*>(out_smids));
    return (int)cudaGetLastError();
}

int hc_launch_l2_fixed(
    int n_sms,
    const void* l2_buf,
    int buf_n_float4,
    void* out_sink,
    void* tile_ctr,
    int total_tiles,
    int inner_passes,
    void* out_smids,
    void* stream_ptr) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_l2_gemv_fixed_work<<<n_sms, CTA_THREADS, SMEM_PER_CTA, st>>>(
        reinterpret_cast<const float4*>(l2_buf),
        buf_n_float4,
        reinterpret_cast<float*>(out_sink),
        reinterpret_cast<int*>(tile_ctr),
        total_tiles,
        inner_passes,
        reinterpret_cast<unsigned int*>(out_smids));
    return (int)cudaGetLastError();
}

int hc_launch_hbm_fixed(
    int n_sms,
    const void* hbm_buf,
    int buf_n_uint4,
    void* out_sink,
    void* tile_ctr,
    int total_tiles,
    int uint4_per_tile,
    void* out_smids,
    void* stream_ptr) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_hbm_gemv_fixed_work<<<n_sms, CTA_THREADS, SMEM_PER_CTA, st>>>(
        reinterpret_cast<const uint4*>(hbm_buf),
        buf_n_uint4,
        reinterpret_cast<float*>(out_sink),
        reinterpret_cast<int*>(tile_ctr),
        total_tiles,
        uint4_per_tile,
        reinterpret_cast<unsigned int*>(out_smids));
    return (int)cudaGetLastError();
}

int hc_launch_uva_fixed(
    int n_sms,
    const void* uva_buf,
    int buf_n_float4,
    void* out_sink,
    void* tile_ctr,
    int total_tiles,
    int float4_per_tile,
    void* out_smids,
    void* stream_ptr) {
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_uva_pcie_fixed_work<<<n_sms, CTA_THREADS, SMEM_PER_CTA, st>>>(
        reinterpret_cast<const float4*>(uva_buf),
        buf_n_float4,
        reinterpret_cast<float*>(out_sink),
        reinterpret_cast<int*>(tile_ctr),
        total_tiles,
        float4_per_tile,
        reinterpret_cast<unsigned int*>(out_smids));
    return (int)cudaGetLastError();
}

int hc_alloc_mapped_host(void** host_ptr_out, void** dev_ptr_out, size_t nbytes) {
    void* hp = nullptr;
    cudaError_t e = cudaHostAlloc(&hp, nbytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e != cudaSuccess) return (int)e;
    void* dp = nullptr;
    e = cudaHostGetDevicePointer(&dp, hp, 0);
    if (e != cudaSuccess) {
        cudaFreeHost(hp);
        return (int)e;
    }
    *host_ptr_out = hp;
    *dev_ptr_out = dp;
    return 0;
}

int hc_free_mapped_host(void* host_ptr) {
    return (int)cudaFreeHost(host_ptr);
}

}  // extern "C"
