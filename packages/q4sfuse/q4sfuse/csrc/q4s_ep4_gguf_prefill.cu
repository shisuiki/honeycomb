// SPDX-License-Identifier: Apache-2.0
// q4s_ep4_gguf_prefill.cu - Native Volta (sm_70) HMMA.884 GGUF (Q8_0 & Q6_K) prefill/batch MoE.
//
// Targets Unsloth Qwen4-35B-A3B-GGUF EP=4 layers (E_local=64, H=2048, I=512, N13=1024, top_k=8)
// across M = 1..4096 using the EXACT same split-plane tensors as `q4s_ep4_gguf_fused.cu`
// (zero duplicate weight storage, zero y13 HBM buffer, zero host sync on HMMA modes, 0 spills):
// 100%-coalesced 32-col HMMA-tiled split-plane weight layout (0 extra bytes vs raw GGUF):
//   - Q8_0 (type=8):  q_tiled [E_local, N/32, K/16, 32] uint4 + d_tiled [E_local, N/32, K/32, 32] f16
//   - Q6_K (type=14): ql_tiled [E_local, N/32, K/16, 32] uint2 + qh_tiled [E_local, N/32, K/16, 32] u32
//                     + sc_tiled [E_local, N/32, K/16, 32] i8  + d_tiled  [E_local, N/32, K/256, 32] f16
//
// Key Volta sm_70 architecture:
//   1. Branchless register-only B-fragment unpack directly from linear split-plane weights into
//      Volta `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`:
//        - Q8_0: `XOR 0x80808080` + 2 `PRMT` into `0x6400 | u8` -> `HSUB2 1152.0h` -> `HMUL2 d`
//        - Q6_K: bit-parallel `0x6400 | u6` -> `HSUB2 1056.0h` -> `HMUL2 (d * sc)`
//   2. Stacked [gate_0..I-1, up_0..I-1] W13 + exact FP32 SwiGLU * route_weight fusion with ZERO
//      `y13` HBM buffer across BM=8 (WK=4), BM=16, BM=32, and BM=64.
//   3. Zero-sync CUDA-graph-safe adaptive bucketed dispatch (BM=8, 2-bucket BM=16+8, 3-bucket
//      BM=64+32+16) + fast split-plane dequant + cuBLAS FP16 TN GEMM (mode=5) for large-M crossover
//      and verification.
//   4. Optional fused combine epilogue (`+ shared_out [* sigmoid(shared_gate_logits)]`, `scale_0125`,
//      and padded tail zeroing) for zero-copy HC sequence-parallel direct-to-RS-IPC prefill.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int MAX_DEVS = 32;
constexpr int MAX_E_LOCAL = 128;
constexpr int MAX_TOPK = 32;
constexpr int kQTypeQ8_0 = 8;
constexpr int kQTypeQ6_K = 14;

#define CUDA_CHECK(call)                                                                 \
  do {                                                                                   \
    cudaError_t _err = (call);                                                           \
    TORCH_CHECK(_err == cudaSuccess, "CUDA error: ", cudaGetErrorString(_err));          \
  } while (0)

#define CUBLAS_CHECK(call)                                                               \
  do {                                                                                   \
    cublasStatus_t _st = (call);                                                         \
    TORCH_CHECK(_st == CUBLAS_STATUS_SUCCESS, "cuBLAS error code: ", (int)_st);          \
  } while (0)

// ---------------------------------------------------------------------------
// Low-level Volta sm_70 HMMA.884 & branchless GGUF B-fragment unpackers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void mma884(
    float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned hsub2u(unsigned a, unsigned b) {
  const __half2 ha = *reinterpret_cast<const __half2*>(&a);
  const __half2 hb = *reinterpret_cast<const __half2*>(&b);
  const __half2 r = __hsub2(ha, hb);
  return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) {
  const __half2 ha = *reinterpret_cast<const __half2*>(&a);
  const __half2 hb = *reinterpret_cast<const __half2*>(&b);
  const __half2 r = __hmul2(ha, hb);
  return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ unsigned half_to_h2u(__half h) {
  const __half2 h2 = __half2half2(h);
  return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ unsigned f32_to_h2u(float f) {
  const __half2 h2 = __float2half2_rn(f);
  return *reinterpret_cast<const unsigned*>(&h2);
}

__device__ __forceinline__ uint4 ldg_u4_na(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ldg_u2_na(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned ldg_u32_na(const void* p) {
  unsigned v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
               : "=r"(v)
               : "l"(p));
  return v;
}

// Exact standard SwiGLU * route_weight in FP32 (sm_70-safe IEEE expf/__fdiv_rn, no softcap).
__device__ __forceinline__ float swiglu_weighted(float g, float u, float gamma) {
  const float sig = __fdiv_rn(1.0f, 1.0f + expf(-g));
  return ((g * sig) * u) * gamma;
}

// Zero-RAW-stall Q8_0 k=0..7 HMMA step:
//   w03 holds 4 signed int8s (k=0..3), w47 holds 4 signed int8s (k=4..7), d_h2 holds half2(d, d).
template <int RB>
__device__ __forceinline__ void mma_q8_k8(
    unsigned w03,
    unsigned w47,
    unsigned d_h2,
    const uint4 (&a)[RB],
    float (&acc)[RB][8]) {
  const unsigned wx0 = w03 ^ 0x80808080u;
  const unsigned b0 = hmul2u(hsub2u(__byte_perm(wx0, 0x64006400u, 0x5150), 0x64806480u), d_h2);
  const unsigned b1 = hmul2u(hsub2u(__byte_perm(wx0, 0x64006400u, 0x5352), 0x64806480u), d_h2);
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    mma884(acc[rb], a[rb].x, a[rb].y, b0, b1);
  }
  const unsigned wx1 = w47 ^ 0x80808080u;
  const unsigned b2 = hmul2u(hsub2u(__byte_perm(wx1, 0x64006400u, 0x5150), 0x64806480u), d_h2);
  const unsigned b3 = hmul2u(hsub2u(__byte_perm(wx1, 0x64006400u, 0x5352), 0x64806480u), d_h2);
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    mma884(acc[rb], a[rb].z, a[rb].w, b2, b3);
  }
}

// Zero-RAW-stall Q6_K k=0..7 HMMA step:
//   ql4 holds 4 linear ql bytes (8 low nibbles), qh2 holds 2 linear qh bytes (8 high 2-bits),
//   ds_h2 holds half2(float(d) * float(sc), ...).
template <int RB>
__device__ __forceinline__ void mma_q6_k8(
    unsigned ql4,
    unsigned qh2,
    unsigned ds_h2,
    const uint4 (&a)[RB],
    float (&acc)[RB][8]) {
  {
    const unsigned ql_b0 = ql4 & 0xFFu;
    const unsigned ql_b1 = (ql4 >> 8) & 0xFFu;
    const unsigned qh_b0 = qh2 & 0xFFu;
    const unsigned p01 = 0x64006400u | (ql_b0 & 0x0Fu) | ((ql_b0 & 0xF0u) << 12) |
                         ((qh_b0 & 0x03u) << 4) | ((qh_b0 & 0x0Cu) << 18);
    const unsigned p23 = 0x64006400u | (ql_b1 & 0x0Fu) | ((ql_b1 & 0xF0u) << 12) |
                         (qh_b0 & 0x30u) | ((qh_b0 & 0xC0u) << 14);
    const unsigned b0 = hmul2u(hsub2u(p01, 0x64206420u), ds_h2);
    const unsigned b1 = hmul2u(hsub2u(p23, 0x64206420u), ds_h2);
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
      mma884(acc[rb], a[rb].x, a[rb].y, b0, b1);
    }
  }
  {
    const unsigned ql_b2 = (ql4 >> 16) & 0xFFu;
    const unsigned ql_b3 = (ql4 >> 24) & 0xFFu;
    const unsigned qh_b1 = (qh2 >> 8) & 0xFFu;
    const unsigned p45 = 0x64006400u | (ql_b2 & 0x0Fu) | ((ql_b2 & 0xF0u) << 12) |
                         ((qh_b1 & 0x03u) << 4) | ((qh_b1 & 0x0Cu) << 18);
    const unsigned p67 = 0x64006400u | (ql_b3 & 0x0Fu) | ((ql_b3 & 0xF0u) << 12) |
                         (qh_b1 & 0x30u) | ((qh_b1 & 0xC0u) << 14);
    const unsigned b2 = hmul2u(hsub2u(p45, 0x64206420u), ds_h2);
    const unsigned b3 = hmul2u(hsub2u(p67, 0x64206420u), ds_h2);
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
      mma884(acc[rb], a[rb].z, a[rb].w, b2, b3);
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Zero-Sync Tile Builders (Single-BM, 2-Bucket, and Exact-Fit 3-Bucket)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
k_prepare_prefill_tiles_single(
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff,
    int32_t* __restrict__ inv_perm,
    int4* __restrict__ tile_desc,
    int32_t* __restrict__ tile_count,
    int max_g,
    int BM) {
  const int n_local = goff[max_g];
  if (inv_perm != nullptr) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n_local) {
      inv_perm[perm[idx]] = idx;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int nt = 0;
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int s1 = goff[g + 1];
      const int m = s1 - s0;
      if (m <= 0) continue;
      const int e = gids[g];
      for (int r0 = 0; r0 < m; r0 += BM) {
        const int rows = (m - r0 < BM) ? (m - r0) : BM;
        tile_desc[nt] = make_int4(e, s0 + r0, rows, 0);
        nt++;
      }
    }
    tile_count[0] = nt;
  }
}

__global__ void __launch_bounds__(256, 4)
k_prepare_small_tiles_2b(
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff,
    int32_t* __restrict__ inv_perm,
    int4* __restrict__ tiles_16,
    int4* __restrict__ tiles_8,
    int32_t* __restrict__ counts2,
    int max_g) {
  const int n_local = goff[max_g];
  if (inv_perm != nullptr) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n_local) {
      inv_perm[perm[idx]] = idx;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int n16 = 0, n8 = 0;
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int s1 = goff[g + 1];
      int rem = s1 - s0;
      if (rem <= 0) continue;
      const int e = gids[g];
      int cur = s0;
      while (rem > 8) {
        const int rows = (rem < 16) ? rem : 16;
        tiles_16[n16++] = make_int4(e, cur, rows, 0);
        cur += rows;
        rem -= rows;
      }
      if (rem > 0) {
        tiles_8[n8++] = make_int4(e, cur, rem, 0);
      }
    }
    counts2[0] = n16;
    counts2[1] = n8;
  }
}

__global__ void __launch_bounds__(256, 4)
k_prepare_prefill_tiles_multi(
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids,
    const int32_t* __restrict__ goff,
    int32_t* __restrict__ inv_perm,
    int4* __restrict__ tiles_64,
    int4* __restrict__ tiles_32,
    int4* __restrict__ tiles_16,
    int32_t* __restrict__ counts3,
    int max_g) {
  const int n_local = goff[max_g];
  if (inv_perm != nullptr) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < n_local) {
      inv_perm[perm[idx]] = idx;
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int n64 = 0, n32 = 0, n16 = 0;
    for (int g = 0; g < max_g; ++g) {
      const int s0 = goff[g];
      const int s1 = goff[g + 1];
      int rem = s1 - s0;
      if (rem <= 0) continue;
      const int e = gids[g];
      int cur = s0;
      while (rem > 32) {
        const int rows = (rem < 64) ? rem : 64;
        tiles_64[n64++] = make_int4(e, cur, rows, 0);
        cur += rows;
        rem -= rows;
      }
      if (rem > 16) {
        tiles_32[n32++] = make_int4(e, cur, rem, 0);
      } else if (rem > 0) {
        tiles_16[n16++] = make_int4(e, cur, rem, 0);
      }
    }
    counts3[0] = n64;
    counts3[1] = n32;
    counts3[2] = n16;
  }
}

// ---------------------------------------------------------------------------
// 2a. Zero-Syncthreads-K-Loop BM=8 HMMA.884 GGUF MoE Kernel (Stacked W13 / W2)
// ---------------------------------------------------------------------------
template <int QTYPE, int GATED, int DIRECT_IN, int WK>
__global__ void __launch_bounds__(32 * (GATED ? (2 * WK) : WK), GATED ? 4 : ((WK <= 4) ? 6 : 4))
k_q4s_gguf_hmma_bm8(
    const uint4* __restrict__ X_u4,
    const uint8_t* __restrict__ W_p0,
    const uint8_t* __restrict__ W_p1,
    const int8_t* __restrict__ W_p2,
    const __half* __restrict__ W_d,
    const int32_t* __restrict__ perm,
    const float* __restrict__ weights,
    const int4* __restrict__ tile_desc,
    const int32_t* __restrict__ tile_count,
    uint4* __restrict__ Y_u4,
    int N_full,
    int K,
    int topk,
    int scatter_out) {
  constexpr int NWARPS = GATED ? (2 * WK) : WK;
  const int tile_idx = blockIdx.y;
  if (tile_idx >= tile_count[0]) return;

  const int4 td = tile_desc[tile_idx];
  const int expert = td.x;
  const int s0_tile = td.y;
  const int rows = td.z;

  __shared__ uint4 sm_a[NWARPS][4][8];
  __shared__ float sm_red[NWARPS][8][32];
  union OutSmem {
    __half2 h2[8][16];
    uint4   u4[8][4];
  };
  __shared__ OutSmem sm_out;
  __shared__ int sh_xrow[8];
  __shared__ int sh_slot[8];
  __shared__ float sh_gamma[GATED ? 8 : 1];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gh = GATED ? (warp / WK) : 0;
  const int wk = GATED ? (warp - gh * WK) : warp;
  const int NT = N_full / 32;
  const int w_tile = GATED ? (blockIdx.x + gh * (NT >> 1)) : blockIdx.x;
  const int K_steps = K / 32;
  const int K8 = K / 8;

  if (tid < 8) {
    const int r_c = (tid < rows) ? tid : (rows - 1);
    const int row_sorted = s0_tile + r_c;
    const int sl = (!DIRECT_IN || GATED || scatter_out) ? perm[row_sorted] : 0;
    sh_slot[tid] = sl;
    sh_xrow[tid] = DIRECT_IN ? row_sorted : (sl / topk);
    if constexpr (GATED) {
      sh_gamma[tid] = weights[sl];
    }
  }
  __syncthreads();

  const int ks0 = (K_steps * wk) / WK;
  const int ks1 = (K_steps * (wk + 1)) / WK;
  const int my_row = sh_xrow[lane >> 2];
  const int my_jj = lane & 3;
  const int my_r_sw = (lane >> 2) ^ (my_jj << 1);
  const int rin = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int cgroups = K / 16;
  const size_t wt_idx =
      static_cast<size_t>(expert) * static_cast<size_t>(NT) + static_cast<size_t>(w_tile);
  const size_t cg_base = wt_idx * static_cast<size_t>(cgroups) * 32u + static_cast<size_t>(lane);

  float acc[1][8];
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[0][e] = 0.0f;

  if (ks0 < ks1) {
    uint4 a_stg = __ldg(X_u4 + static_cast<size_t>(my_row) * static_cast<size_t>(K8) +
                        static_cast<size_t>(ks0) * 4u + static_cast<size_t>(my_jj));
    sm_a[warp][my_jj][my_r_sw] = a_stg;
    __syncwarp();

    if constexpr (QTYPE == kQTypeQ8_0) {
      const uint4* wq_p = reinterpret_cast<const uint4*>(W_p0) + cg_base;
      const __half* wd_p =
          W_d + wt_idx * static_cast<size_t>(K_steps) * 32u + static_cast<size_t>(lane);

      uint4 w_cur = ldg_u4_na(wq_p + static_cast<size_t>(ks0) * 64u);
      __half d_cur = __ldg(wd_p + static_cast<size_t>(ks0) * 32u);

      for (int ks = ks0; ks < ks1; ++ks) {
        const bool has_next = (ks + 1 < ks1);
        if (has_next) {
          a_stg = __ldg(X_u4 + static_cast<size_t>(my_row) * static_cast<size_t>(K8) +
                        static_cast<size_t>(ks + 1) * 4u + static_cast<size_t>(my_jj));
        }
        const uint4 w_h1 = ldg_u4_na(wq_p + static_cast<size_t>(ks) * 64u + 32u);
        const unsigned d_h2 = half_to_h2u(d_cur);

        {
          uint4 af[1] = {sm_a[warp][0][rin]};
          mma_q8_k8<1>(w_cur.x, w_cur.y, d_h2, af, acc);
        }
        {
          uint4 af[1] = {sm_a[warp][1][rin ^ 2]};
          mma_q8_k8<1>(w_cur.z, w_cur.w, d_h2, af, acc);
        }

        if (has_next) {
          w_cur = ldg_u4_na(wq_p + static_cast<size_t>(ks + 1) * 64u);
          d_cur = __ldg(wd_p + static_cast<size_t>(ks + 1) * 32u);
        }

        {
          uint4 af[1] = {sm_a[warp][2][rin ^ 4]};
          mma_q8_k8<1>(w_h1.x, w_h1.y, d_h2, af, acc);
        }
        {
          uint4 af[1] = {sm_a[warp][3][rin ^ 6]};
          mma_q8_k8<1>(w_h1.z, w_h1.w, d_h2, af, acc);
        }

        if (has_next) {
          __syncwarp();
          sm_a[warp][my_jj][my_r_sw] = a_stg;
          __syncwarp();
        }
      }
    } else {
      const uint2* ql_p = reinterpret_cast<const uint2*>(W_p0) + cg_base;
      const unsigned* qh_p = reinterpret_cast<const unsigned*>(W_p1) + cg_base;
      const int8_t* sc_p = W_p2 + cg_base;
      const __half* wd_p =
          W_d + wt_idx * static_cast<size_t>(K / 256) * 32u + static_cast<size_t>(lane);

      float d_f = __half2float(__ldg(wd_p + static_cast<size_t>(ks0 >> 3) * 32u));
      uint2 ql_cur = ldg_u2_na(ql_p + static_cast<size_t>(ks0) * 64u);
      unsigned qh_cur = ldg_u32_na(qh_p + static_cast<size_t>(ks0) * 64u);
      int sc_cur = static_cast<int>(__ldg(sc_p + static_cast<size_t>(ks0) * 64u));

      for (int ks = ks0; ks < ks1; ++ks) {
        const bool has_next = (ks + 1 < ks1);
        if (has_next) {
          a_stg = __ldg(X_u4 + static_cast<size_t>(my_row) * static_cast<size_t>(K8) +
                        static_cast<size_t>(ks + 1) * 4u + static_cast<size_t>(my_jj));
        }
        const size_t g1 = static_cast<size_t>(ks) * 64u + 32u;
        const uint2 ql_h1 = ldg_u2_na(ql_p + g1);
        const unsigned qh_h1 = ldg_u32_na(qh_p + g1);
        const int sc_h1 = static_cast<int>(__ldg(sc_p + g1));

        const unsigned ds0 = f32_to_h2u(d_f * static_cast<float>(sc_cur));
        const unsigned ds1 = f32_to_h2u(d_f * static_cast<float>(sc_h1));

        {
          uint4 af[1] = {sm_a[warp][0][rin]};
          mma_q6_k8<1>(ql_cur.x, qh_cur & 0xFFFFu, ds0, af, acc);
        }
        {
          uint4 af[1] = {sm_a[warp][1][rin ^ 2]};
          mma_q6_k8<1>(ql_cur.y, qh_cur >> 16, ds0, af, acc);
        }

        if (has_next) {
          const size_t gn = static_cast<size_t>(ks + 1) * 64u;
          ql_cur = ldg_u2_na(ql_p + gn);
          qh_cur = ldg_u32_na(qh_p + gn);
          sc_cur = static_cast<int>(__ldg(sc_p + gn));
          if (((ks + 1) & 7) == 0) {
            d_f = __half2float(__ldg(wd_p + static_cast<size_t>((ks + 1) >> 3) * 32u));
          }
        }

        {
          uint4 af[1] = {sm_a[warp][2][rin ^ 4]};
          mma_q6_k8<1>(ql_h1.x, qh_h1 & 0xFFFFu, ds1, af, acc);
        }
        {
          uint4 af[1] = {sm_a[warp][3][rin ^ 6]};
          mma_q6_k8<1>(ql_h1.y, qh_h1 >> 16, ds1, af, acc);
        }

        if (has_next) {
          __syncwarp();
          sm_a[warp][my_jj][my_r_sw] = a_stg;
          __syncwarp();
        }
      }
    }
  }

#pragma unroll
  for (int e = 0; e < 8; ++e) {
    sm_red[warp][e][lane] = acc[0][e];
  }
  __syncthreads();

  if (warp == 0) {
    const int q = (lane >> 2) & 3;
    const int r_lo = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int r_hi = r_lo + 2;
    const int c_lo = q * 8 + (lane & 2);
    const int c2_lo = c_lo >> 1;
    const int c2_hi = (c_lo + 4) >> 1;

    if constexpr (GATED) {
      const float g_lo = sh_gamma[r_lo];
      const float g_hi = sh_gamma[r_hi];
      {
        float vg[4], vu[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float sg = sm_red[0][e][lane];
          float su = sm_red[WK][e][lane];
#pragma unroll
          for (int w = 1; w < WK; ++w) {
            sg += sm_red[w][e][lane];
            su += sm_red[WK + w][e][lane];
          }
          vg[e] = sg;
          vu[e] = su;
        }
        sm_out.h2[r_lo][c2_lo] = __floats2half2_rn(
            swiglu_weighted(vg[0], vu[0], g_lo), swiglu_weighted(vg[1], vu[1], g_lo));
        sm_out.h2[r_hi][c2_lo] = __floats2half2_rn(
            swiglu_weighted(vg[2], vu[2], g_hi), swiglu_weighted(vg[3], vu[3], g_hi));
      }
      {
        float vg[4], vu[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float sg = sm_red[0][e + 4][lane];
          float su = sm_red[WK][e + 4][lane];
#pragma unroll
          for (int w = 1; w < WK; ++w) {
            sg += sm_red[w][e + 4][lane];
            su += sm_red[WK + w][e + 4][lane];
          }
          vg[e] = sg;
          vu[e] = su;
        }
        sm_out.h2[r_lo][c2_hi] = __floats2half2_rn(
            swiglu_weighted(vg[0], vu[0], g_lo), swiglu_weighted(vg[1], vu[1], g_lo));
        sm_out.h2[r_hi][c2_hi] = __floats2half2_rn(
            swiglu_weighted(vg[2], vu[2], g_hi), swiglu_weighted(vg[3], vu[3], g_hi));
      }
      __syncwarp();

      const int I8 = (N_full / 2) / 8;
      const int col_base = blockIdx.x * 4;
      if (lane < rows * 4) {
        const int r = lane >> 2;
        const int c4 = lane & 3;
        if (col_base + c4 < I8) {
          Y_u4[static_cast<size_t>(s0_tile + r) * static_cast<size_t>(I8) + col_base + c4] =
              sm_out.u4[r][c4];
        }
      }
    } else {
      float v[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float sum = sm_red[0][e][lane];
#pragma unroll
        for (int w = 1; w < WK; ++w) sum += sm_red[w][e][lane];
        v[e] = sum;
      }
      sm_out.h2[r_lo][c2_lo] = __floats2half2_rn(v[0], v[1]);
      sm_out.h2[r_hi][c2_lo] = __floats2half2_rn(v[2], v[3]);
      sm_out.h2[r_lo][c2_hi] = __floats2half2_rn(v[4], v[5]);
      sm_out.h2[r_hi][c2_hi] = __floats2half2_rn(v[6], v[7]);
      __syncwarp();

      const int N8 = N_full / 8;
      const int col_base = blockIdx.x * 4;
      if (lane < rows * 4) {
        const int r = lane >> 2;
        const int c4 = lane & 3;
        if (col_base + c4 < N8) {
          const int dst_row = scatter_out ? sh_slot[r] : (s0_tile + r);
          Y_u4[static_cast<size_t>(dst_row) * static_cast<size_t>(N8) + col_base + c4] =
              sm_out.u4[r][c4];
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2b. Fused Large-M Volta HMMA.884 GGUF MoE Kernel (128 threads/CTA, BM=16/32/64)
// ---------------------------------------------------------------------------
template <int QTYPE, int BM, int GATED, int DIRECT_IN, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_q4s_gguf_hmma_bn64(
    const uint4* __restrict__ X_u4,
    const uint8_t* __restrict__ W_p0,
    const uint8_t* __restrict__ W_p1,
    const int8_t* __restrict__ W_p2,
    const __half* __restrict__ W_d,
    const int32_t* __restrict__ perm,
    const float* __restrict__ weights,
    const int4* __restrict__ tile_desc,
    const int32_t* __restrict__ tile_count,
    uint4* __restrict__ Y_u4,
    int N_full,
    int K,
    int topk,
    int scatter_out) {
  static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
  constexpr int NROW = 2;
  constexpr int NCOL = 2;
  constexpr int RB = BM / (8 * NROW);  // 1, 2, or 4
  constexpr int A_ITERS = (BM * 4 + 127) / 128;

  const int tile_idx = blockIdx.y;
  if (tile_idx >= tile_count[0]) return;

  const int4 td = tile_desc[tile_idx];
  const int expert = td.x;
  const int s0_tile = td.y;
  const int rows = td.z;

  union SmemUnion {
    uint4   a[2][4][BM];     // 128 * BM bytes
    float   f32[BM][32];     // 128 * BM bytes (GATED=1 epilogue)
    __half2 out_h2[BM][32];  // 128 * BM bytes (GATED=0 epilogue)
    uint4   out_u4[BM][8];   // 128 * BM bytes (GATED=0 stores)
  };
  __shared__ SmemUnion sm;
  __shared__ int sh_xrow[BM];
  __shared__ int sh_slot[BM];
  __shared__ float sh_gamma[GATED ? BM : 1];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = warp >> 1;
  const int gi = warp & 1;
  const int bx = blockIdx.x;
  const int NT = N_full / 32;
  const int w_tile = GATED ? (bx + gi * (NT >> 1)) : min(bx * NCOL + gi, NT - 1);
  const int K_steps = K / 32;
  const int K8 = K / 8;

  if (tid < BM) {
    const int r_c = (tid < rows) ? tid : (rows - 1);
    const int row_sorted = s0_tile + r_c;
    const int sl = (!DIRECT_IN || GATED || scatter_out) ? perm[row_sorted] : 0;
    sh_slot[tid] = sl;
    sh_xrow[tid] = DIRECT_IN ? row_sorted : (sl / topk);
    if constexpr (GATED) {
      sh_gamma[tid] = weights[sl];
    }
  }
  __syncthreads();

  const int warp_r0 = gr * (RB * 8);
  const bool warp_active = (warp_r0 < rows);

  int a_row_reg[A_ITERS];
#pragma unroll
  for (int q = 0; q < A_ITERS; ++q) {
    const int u = q * 128 + tid;
    if constexpr (BM >= 32) {
      a_row_reg[q] = sh_xrow[u >> 2];
    } else {
      a_row_reg[q] = (u < BM * 4) ? sh_xrow[u >> 2] : 0;
    }
  }

  const int cgroups = K / 16;
  const size_t wt_idx =
      static_cast<size_t>(expert) * static_cast<size_t>(NT) + static_cast<size_t>(w_tile);
  const size_t cg_base = wt_idx * static_cast<size_t>(cgroups) * 32u + static_cast<size_t>(lane);

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[rb][e] = 0.0f;
  }

  uint4 a_stg[A_ITERS];
  auto load_a_global = [&](int k_step) {
    const int jj = tid & 3;
    const size_t k_off = static_cast<size_t>(k_step) * 4u + static_cast<size_t>(jj);
#pragma unroll
    for (int q = 0; q < A_ITERS; ++q) {
      const int u = q * 128 + tid;
      if constexpr (BM >= 32) {
        a_stg[q] =
            __ldg(X_u4 + static_cast<size_t>(a_row_reg[q]) * static_cast<size_t>(K8) + k_off);
      } else {
        if (u < BM * 4) {
          a_stg[q] =
              __ldg(X_u4 + static_cast<size_t>(a_row_reg[q]) * static_cast<size_t>(K8) + k_off);
        }
      }
    }
  };

  auto store_a_smem = [&](int stage) {
    const int jj = tid & 3;
    const int sw = jj << 1;
#pragma unroll
    for (int q = 0; q < A_ITERS; ++q) {
      const int u = q * 128 + tid;
      if constexpr (BM >= 32) {
        sm.a[stage][jj][(u >> 2) ^ sw] = a_stg[q];
      } else {
        if (u < BM * 4) {
          sm.a[stage][jj][(u >> 2) ^ sw] = a_stg[q];
        }
      }
    }
  };

  const int rin = (lane & 3) + ((lane & 16) ? 4 : 0);

  if constexpr (QTYPE == kQTypeQ8_0) {
    const uint4* wq_p = reinterpret_cast<const uint4*>(W_p0) + cg_base;
    const __half* wd_p =
        W_d + wt_idx * static_cast<size_t>(K_steps) * 32u + static_cast<size_t>(lane);

    uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);
    __half d_cur = __float2half_rn(0.0f);

    load_a_global(0);
    if (warp_active) {
      w_cur = __ldg(wq_p);
      d_cur = __ldg(wd_p);
    }
    store_a_smem(0);
    __syncthreads();

    for (int k_step = 0; k_step < K_steps; ++k_step) {
      const int stage = k_step & 1;
      const int nxt_stage = stage ^ 1;
      const bool has_next = (k_step + 1 < K_steps);

      if (has_next) {
        load_a_global(k_step + 1);
      }
      if (warp_active) {
        const uint4 w_h1 = __ldg(wq_p + static_cast<size_t>(k_step) * 64u + 32u);
        const unsigned d_h2 = half_to_h2u(d_cur);

        {
          uint4 af[RB];
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][0][warp_r0 + rb * 8 + rin];
          mma_q8_k8<RB>(w_cur.x, w_cur.y, d_h2, af, acc);
        }
        {
          uint4 af[RB];
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][1][(warp_r0 + rb * 8 + rin) ^ 2];
          mma_q8_k8<RB>(w_cur.z, w_cur.w, d_h2, af, acc);
        }

        if (has_next) {
          w_cur = __ldg(wq_p + static_cast<size_t>(k_step + 1) * 64u);
          d_cur = __ldg(wd_p + static_cast<size_t>(k_step + 1) * 32u);
        }

        {
          uint4 af[RB];
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][2][(warp_r0 + rb * 8 + rin) ^ 4];
          mma_q8_k8<RB>(w_h1.x, w_h1.y, d_h2, af, acc);
        }
        {
          uint4 af[RB];
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][3][(warp_r0 + rb * 8 + rin) ^ 6];
          mma_q8_k8<RB>(w_h1.z, w_h1.w, d_h2, af, acc);
        }
      }

      if (has_next) {
        store_a_smem(nxt_stage);
        __syncthreads();
      }
    }
  } else {
    const uint2* ql_p = reinterpret_cast<const uint2*>(W_p0) + cg_base;
    const unsigned* qh_p = reinterpret_cast<const unsigned*>(W_p1) + cg_base;
    const int8_t* sc_p = W_p2 + cg_base;
    const __half* wd_p =
        W_d + wt_idx * static_cast<size_t>(K / 256) * 32u + static_cast<size_t>(lane);

    float d_f = 0.0f;
    uint2 ql_cur = make_uint2(0u, 0u);
    unsigned qh_cur = 0u;
    int sc_cur = 0;

    load_a_global(0);
    if (warp_active) {
      d_f = __half2float(__ldg(wd_p));
      ql_cur = __ldg(ql_p);
      qh_cur = __ldg(qh_p);
      sc_cur = static_cast<int>(__ldg(sc_p));
    }
    store_a_smem(0);
    __syncthreads();

    for (int k_step = 0; k_step < K_steps; ++k_step) {
      const int stage = k_step & 1;
      const int nxt_stage = stage ^ 1;
      const bool has_next = (k_step + 1 < K_steps);

      if (has_next) {
        load_a_global(k_step + 1);
      }
      if (warp_active) {
        const size_t g1 = static_cast<size_t>(k_step) * 64u + 32u;
        const uint2 ql_h1 = __ldg(ql_p + g1);
        const unsigned qh_h1 = __ldg(qh_p + g1);
        const int sc_h1 = static_cast<int>(__ldg(sc_p + g1));

        const unsigned ds0 = f32_to_h2u(d_f * static_cast<float>(sc_cur));
        const unsigned ds1 = f32_to_h2u(d_f * static_cast<float>(sc_h1));

        {
          uint4 af[RB];
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][0][warp_r0 + rb * 8 + rin];
          mma_q6_k8<RB>(ql_cur.x, qh_cur & 0xFFFFu, ds0, af, acc);
        }
        {
          uint4 af[RB];
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][1][(warp_r0 + rb * 8 + rin) ^ 2];
          mma_q6_k8<RB>(ql_cur.y, qh_cur >> 16, ds0, af, acc);
        }

        if (has_next) {
          const size_t gn = static_cast<size_t>(k_step + 1) * 64u;
          ql_cur = __ldg(ql_p + gn);
          qh_cur = __ldg(qh_p + gn);
          sc_cur = static_cast<int>(__ldg(sc_p + gn));
          if (((k_step + 1) & 7) == 0) {
            d_f = __half2float(__ldg(wd_p + static_cast<size_t>((k_step + 1) >> 3) * 32u));
          }
        }

        {
          uint4 af[RB];
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][2][(warp_r0 + rb * 8 + rin) ^ 4];
          mma_q6_k8<RB>(ql_h1.x, qh_h1 & 0xFFFFu, ds1, af, acc);
        }
        {
          uint4 af[RB];
#pragma unroll
          for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][3][(warp_r0 + rb * 8 + rin) ^ 6];
          mma_q6_k8<RB>(ql_h1.y, qh_h1 >> 16, ds1, af, acc);
        }
      }

      if (has_next) {
        store_a_smem(nxt_stage);
        __syncthreads();
      }
    }
  }

  __syncthreads();

  if constexpr (GATED) {
    const int q = (lane >> 2) & 3;
    const int r_in_8 = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c_lo = q * 8 + (lane & 2);
    const int c_hi = c_lo + 4;

    if (warp_active && gi == 1) {
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        const int r_lo = warp_r0 + rb * 8 + r_in_8;
        const int r_hi = r_lo + 2;
        sm.f32[r_lo][c_lo + 0] = acc[rb][0];
        sm.f32[r_lo][c_lo + 1] = acc[rb][1];
        sm.f32[r_hi][c_lo + 0] = acc[rb][2];
        sm.f32[r_hi][c_lo + 1] = acc[rb][3];
        sm.f32[r_lo][c_hi + 0] = acc[rb][4];
        sm.f32[r_lo][c_hi + 1] = acc[rb][5];
        sm.f32[r_hi][c_hi + 0] = acc[rb][6];
        sm.f32[r_hi][c_hi + 1] = acc[rb][7];
      }
    }
    __syncthreads();

    if (warp_active && gi == 0) {
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        const int r_lo = warp_r0 + rb * 8 + r_in_8;
        const int r_hi = r_lo + 2;
        const float gam_lo = sh_gamma[r_lo];
        const float gam_hi = sh_gamma[r_hi];
        sm.f32[r_lo][c_lo + 0] = swiglu_weighted(acc[rb][0], sm.f32[r_lo][c_lo + 0], gam_lo);
        sm.f32[r_lo][c_lo + 1] = swiglu_weighted(acc[rb][1], sm.f32[r_lo][c_lo + 1], gam_lo);
        sm.f32[r_hi][c_lo + 0] = swiglu_weighted(acc[rb][2], sm.f32[r_hi][c_lo + 0], gam_hi);
        sm.f32[r_hi][c_lo + 1] = swiglu_weighted(acc[rb][3], sm.f32[r_hi][c_lo + 1], gam_hi);
        sm.f32[r_lo][c_hi + 0] = swiglu_weighted(acc[rb][4], sm.f32[r_lo][c_hi + 0], gam_lo);
        sm.f32[r_lo][c_hi + 1] = swiglu_weighted(acc[rb][5], sm.f32[r_lo][c_hi + 1], gam_lo);
        sm.f32[r_hi][c_hi + 0] = swiglu_weighted(acc[rb][6], sm.f32[r_hi][c_hi + 0], gam_hi);
        sm.f32[r_hi][c_hi + 1] = swiglu_weighted(acc[rb][7], sm.f32[r_hi][c_hi + 1], gam_hi);
      }
    }
    __syncthreads();

    const int I8 = (N_full / 2) / 8;
    const int col_base = bx * 4;
    for (int u = tid; u < rows * 4; u += 128) {
      const int r = u >> 2;
      const int c4 = u & 3;
      if (col_base + c4 < I8) {
        const float* fp = &sm.f32[r][c4 * 8];
        const __half2 h01 = __floats2half2_rn(fp[0], fp[1]);
        const __half2 h23 = __floats2half2_rn(fp[2], fp[3]);
        const __half2 h45 = __floats2half2_rn(fp[4], fp[5]);
        const __half2 h67 = __floats2half2_rn(fp[6], fp[7]);
        uint4 o;
        o.x = *reinterpret_cast<const unsigned*>(&h01);
        o.y = *reinterpret_cast<const unsigned*>(&h23);
        o.z = *reinterpret_cast<const unsigned*>(&h45);
        o.w = *reinterpret_cast<const unsigned*>(&h67);
        Y_u4[static_cast<size_t>(s0_tile + r) * static_cast<size_t>(I8) + col_base + c4] = o;
      }
    }
  } else {
    if (warp_active) {
      const int q = (lane >> 2) & 3;
      const int r_in_8 = (lane & 1) + ((lane & 16) ? 4 : 0);
      const int c_lo = gi * 32 + q * 8 + (lane & 2);
      const int c2_lo = c_lo >> 1;
      const int c2_hi = (c_lo + 4) >> 1;
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        const int r_lo = warp_r0 + rb * 8 + r_in_8;
        const int r_hi = r_lo + 2;
        sm.out_h2[r_lo][c2_lo] = __floats2half2_rn(acc[rb][0], acc[rb][1]);
        sm.out_h2[r_hi][c2_lo] = __floats2half2_rn(acc[rb][2], acc[rb][3]);
        sm.out_h2[r_lo][c2_hi] = __floats2half2_rn(acc[rb][4], acc[rb][5]);
        sm.out_h2[r_hi][c2_hi] = __floats2half2_rn(acc[rb][6], acc[rb][7]);
      }
    }
    __syncthreads();

    const int N8 = N_full / 8;
    const int col_base = bx * 8;
    for (int u = tid; u < rows * 8; u += 128) {
      const int r = u >> 3;
      const int c8 = u & 7;
      if (col_base + c8 < N8) {
        const int dst_row = scatter_out ? sh_slot[r] : (s0_tile + r);
        Y_u4[static_cast<size_t>(dst_row) * static_cast<size_t>(N8) + col_base + c8] =
            sm.out_u4[r][c8];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Coalesced 32-Col HMMA-Tiled Dequantization Kernels (Q8_0 & Q6_K -> FP16 [N, K])
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(128, 8)
k_dequant_q8_0_tiled(
    const uint4* __restrict__ q_u4,    // [E, N/32, K/16, 32] uint4
    const __half* __restrict__ d_ptr,  // [E, N/32, K/32, 32] fp16
    int expert_idx,
    uint4* __restrict__ out_u4,        // [N, K/8] uint4 (row-major FP16)
    int tiles,
    int cgroups) {
  __shared__ uint4 smem[32][8];
  const int tile = blockIdx.x;
  const int cg_blk = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int cg = cg_blk * 4 + warp;

  const size_t tile_idx = static_cast<size_t>(expert_idx) * static_cast<size_t>(tiles) +
                          static_cast<size_t>(tile);
  const uint4 w16 = __ldg(q_u4 + (tile_idx * static_cast<size_t>(cgroups) + static_cast<size_t>(cg)) * 32u + lane);
  const float d = __half2float(
      __ldg(d_ptr + (tile_idx * static_cast<size_t>(cgroups >> 1) + static_cast<size_t>(cg >> 1)) * 32u + lane));

  auto pack2 = [&](unsigned b0, unsigned b1) -> unsigned {
    const __half2 h2 = __floats2half2_rn(
        static_cast<float>(static_cast<int8_t>(b0)) * d,
        static_cast<float>(static_cast<int8_t>(b1)) * d);
    return *reinterpret_cast<const unsigned*>(&h2);
  };
  uint4 v0, v1;
  v0.x = pack2((w16.x >>  0) & 0xFFu, (w16.x >>  8) & 0xFFu);
  v0.y = pack2((w16.x >> 16) & 0xFFu, (w16.x >> 24) & 0xFFu);
  v0.z = pack2((w16.y >>  0) & 0xFFu, (w16.y >>  8) & 0xFFu);
  v0.w = pack2((w16.y >> 16) & 0xFFu, (w16.y >> 24) & 0xFFu);
  v1.x = pack2((w16.z >>  0) & 0xFFu, (w16.z >>  8) & 0xFFu);
  v1.y = pack2((w16.z >> 16) & 0xFFu, (w16.z >> 24) & 0xFFu);
  v1.z = pack2((w16.w >>  0) & 0xFFu, (w16.w >>  8) & 0xFFu);
  v1.w = pack2((w16.w >> 16) & 0xFFu, (w16.w >> 24) & 0xFFu);

  const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int swiz = (col & 3) | ((col & 8) >> 1);
  smem[col][(2 * warp) ^ swiz] = v0;
  smem[col][(2 * warp + 1) ^ swiz] = v1;
  __syncthreads();

  const int c = tid & 7;
  const int r0 = tid >> 3;
  const int swiz_r = (r0 & 3) | ((r0 & 8) >> 1);
  const size_t K8 = static_cast<size_t>(cgroups) * 2u;
  const size_t base = static_cast<size_t>(tile * 32 + r0) * K8 +
                      static_cast<size_t>(cg_blk) * 8u + static_cast<size_t>(c);
  out_u4[base] = smem[r0][c ^ swiz_r];
  out_u4[base + static_cast<size_t>(16) * K8] = smem[r0 + 16][c ^ swiz_r];
}

__global__ void __launch_bounds__(128, 8)
k_dequant_q6_k_tiled(
    const uint2* __restrict__ ql_u2,      // [E, N/32, K/16, 32] uint2
    const unsigned* __restrict__ qh_u32,  // [E, N/32, K/16, 32] uint32
    const int8_t* __restrict__ sc_ptr,    // [E, N/32, K/16, 32] int8
    const __half* __restrict__ d_ptr,     // [E, N/32, K/256, 32] fp16
    int expert_idx,
    uint4* __restrict__ out_u4,           // [N, K/8] uint4 (row-major FP16)
    int tiles,
    int cgroups) {
  __shared__ uint4 smem[32][8];
  const int tile = blockIdx.x;
  const int cg_blk = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int cg = cg_blk * 4 + warp;

  const size_t tile_idx = static_cast<size_t>(expert_idx) * static_cast<size_t>(tiles) +
                          static_cast<size_t>(tile);
  const size_t idx = (tile_idx * static_cast<size_t>(cgroups) + static_cast<size_t>(cg)) * 32u + lane;
  const uint2 ql = __ldg(ql_u2 + idx);
  const unsigned qh = __ldg(qh_u32 + idx);
  const float ds = __half2float(
      __ldg(d_ptr + (tile_idx * static_cast<size_t>(cgroups >> 4) + static_cast<size_t>(cg >> 4)) * 32u + lane)) *
      static_cast<float>(__ldg(sc_ptr + idx));

  auto dec_q6_8 = [&](unsigned ql4, unsigned qh2) -> uint4 {
    const unsigned ql_b0 = ql4 & 0xFFu;
    const unsigned ql_b1 = (ql4 >> 8) & 0xFFu;
    const unsigned ql_b2 = (ql4 >> 16) & 0xFFu;
    const unsigned ql_b3 = (ql4 >> 24) & 0xFFu;
    const unsigned qh_b0 = qh2 & 0xFFu;
    const unsigned qh_b1 = (qh2 >> 8) & 0xFFu;
    auto p2 = [&](int q0, int q1) -> unsigned {
      const __half2 h2 = __floats2half2_rn(static_cast<float>(q0) * ds, static_cast<float>(q1) * ds);
      return *reinterpret_cast<const unsigned*>(&h2);
    };
    uint4 o;
    o.x = p2(static_cast<int>((ql_b0 & 0x0Fu) | ((qh_b0 & 0x03u) << 4)) - 32,
             static_cast<int>((ql_b0 >> 4)    | ((qh_b0 & 0x0Cu) << 2)) - 32);
    o.y = p2(static_cast<int>((ql_b1 & 0x0Fu) |  (qh_b0 & 0x30u)      ) - 32,
             static_cast<int>((ql_b1 >> 4)    | ((qh_b0 & 0xC0u) >> 2)) - 32);
    o.z = p2(static_cast<int>((ql_b2 & 0x0Fu) | ((qh_b1 & 0x03u) << 4)) - 32,
             static_cast<int>((ql_b2 >> 4)    | ((qh_b1 & 0x0Cu) << 2)) - 32);
    o.w = p2(static_cast<int>((ql_b3 & 0x0Fu) |  (qh_b1 & 0x30u)      ) - 32,
             static_cast<int>((ql_b3 >> 4)    | ((qh_b1 & 0xC0u) >> 2)) - 32);
    return o;
  };

  const uint4 v0 = dec_q6_8(ql.x, qh & 0xFFFFu);
  const uint4 v1 = dec_q6_8(ql.y, qh >> 16);

  const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int swiz = (col & 3) | ((col & 8) >> 1);
  smem[col][(2 * warp) ^ swiz] = v0;
  smem[col][(2 * warp + 1) ^ swiz] = v1;
  __syncthreads();

  const int c = tid & 7;
  const int r0 = tid >> 3;
  const int swiz_r = (r0 & 3) | ((r0 & 8) >> 1);
  const size_t K8 = static_cast<size_t>(cgroups) * 2u;
  const size_t base = static_cast<size_t>(tile * 32 + r0) * K8 +
                      static_cast<size_t>(cg_blk) * 8u + static_cast<size_t>(c);
  out_u4[base] = smem[r0][c ^ swiz_r];
  out_u4[base + static_cast<size_t>(16) * K8] = smem[r0 + 16][c ^ swiz_r];
}

inline void launch_gguf_dequant_expert(
    int qtype,
    const uint8_t* p0,
    const uint8_t* p1,
    const int8_t* p2,
    const __half* d,
    int expert_idx,
    __half* out,
    int N,
    int K,
    cudaStream_t stream) {
  const int tiles = N / 32;
  const int cgroups = K / 16;
  dim3 grid(tiles, cgroups / 4, 1);
  if (qtype == kQTypeQ8_0) {
    k_dequant_q8_0_tiled<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint4*>(p0), d, expert_idx,
        reinterpret_cast<uint4*>(out), tiles, cgroups);
  } else {
    k_dequant_q6_k_tiled<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint2*>(p0), reinterpret_cast<const unsigned*>(p1), p2, d,
        expert_idx, reinterpret_cast<uint4*>(out), tiles, cgroups);
  }
}

// ---------------------------------------------------------------------------
// 4. Routing Fallback, Gather, Stacked SwiGLU, Fused Combine (+ shared/RS-IPC), Scatter
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
k_route_ids_count(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ rank_buf,
    int32_t* __restrict__ counts,
    int S) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= S) return;
  const int el = ids[idx];
  rank_buf[idx] = (el >= 0) ? atomicAdd(&counts[el], 1) : -1;
}

__global__ void __launch_bounds__(64, 1)
k_route_ids_scan(
    int32_t* __restrict__ counts,
    int32_t* __restrict__ base,
    int32_t* __restrict__ gids,
    int32_t* __restrict__ goff,
    int E_local,
    int max_g) {
  if (threadIdx.x != 0) return;
  int n_active = 0;
  int off = 0;
  for (int e = 0; e < E_local; ++e) {
    const int c = counts[e];
    counts[e] = 0;
    base[e] = off;
    if (c > 0) {
      gids[n_active] = e;
      goff[n_active] = off;
      n_active++;
      off += c;
    }
  }
  for (int g = n_active; g < max_g; ++g) gids[g] = 0;
  for (int g = n_active; g <= max_g; ++g) goff[g] = off;
}

__global__ void __launch_bounds__(256, 4)
k_route_ids_scatter_perm(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ rank_buf,
    const int32_t* __restrict__ base,
    int32_t* __restrict__ perm,
    int S) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= S) return;
  const int el = ids[idx];
  if (el >= 0) {
    perm[base[el] + rank_buf[idx]] = idx;
  }
}

__global__ void __launch_bounds__(256, 4)
k_gather_tokens(
    const uint4* __restrict__ x_u4,
    const int32_t* __restrict__ perm,
    int32_t* __restrict__ inv_perm,
    uint4* __restrict__ x_sorted_u4,
    int n_local,
    int topk,
    int H8) {
  const int row = blockIdx.x;
  if (row >= n_local) return;
  const int slot = perm[row];
  if (threadIdx.x == 0 && inv_perm != nullptr) {
    inv_perm[slot] = row;
  }
  const int tok = slot / topk;
  const uint4* src = x_u4 + static_cast<size_t>(tok) * static_cast<size_t>(H8);
  uint4* dst = x_sorted_u4 + static_cast<size_t>(row) * static_cast<size_t>(H8);
  for (int c = threadIdx.x; c < H8; c += blockDim.x) {
    dst[c] = __ldg(src + c);
  }
}

__global__ void __launch_bounds__(256, 4)
k_swiglu_stacked_sorted(
    const uint4* __restrict__ y13_u4,
    const float* __restrict__ weights,
    const int32_t* __restrict__ perm,
    uint4* __restrict__ inter_u4,
    int n_rows,
    int I8) {
  const int row = blockIdx.x;
  if (row >= n_rows) return;
  const float gamma = __ldg(weights + perm[row]);
  const uint4* gate_src = y13_u4 + static_cast<size_t>(row) * static_cast<size_t>(2 * I8);
  const uint4* up_src = gate_src + static_cast<size_t>(I8);
  uint4* dst = inter_u4 + static_cast<size_t>(row) * static_cast<size_t>(I8);

  auto eval_h2 = [&](unsigned g_u, unsigned u_u) -> unsigned {
    const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&g_u));
    const float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&u_u));
    const __half2 r = __floats2half2_rn(
        swiglu_weighted(gf.x, uf.x, gamma),
        swiglu_weighted(gf.y, uf.y, gamma));
    return *reinterpret_cast<const unsigned*>(&r);
  };

  for (int c = threadIdx.x; c < I8; c += blockDim.x) {
    const uint4 gv = gate_src[c];
    const uint4 uv = up_src[c];
    uint4 o;
    o.x = eval_h2(gv.x, uv.x);
    o.y = eval_h2(gv.y, uv.y);
    o.z = eval_h2(gv.z, uv.z);
    o.w = eval_h2(gv.w, uv.w);
    dst[c] = o;
  }
}

// Atomic-free slot-order token combine with optional fused `shared_out`, deferred
// `sigmoid(shared_gate_logits)`, `scale_0125` (HC RS-IPC), and padded tail zeroing.
__global__ void __launch_bounds__(256, 4)
k_combine_from_sorted(
    const uint4* __restrict__ y2_u4,
    const int32_t* __restrict__ inv_perm,
    const uint4* __restrict__ shared_u4,
    const void* __restrict__ shared_gate_logits,
    int gate_is_f32,
    uint4* __restrict__ out_u4,
    int T,
    int padded_T,
    int topk,
    int H8,
    float out_scale) {
  __shared__ int sh_row[MAX_TOPK];
  const int tok = blockIdx.x;
  if (tok >= padded_T) return;

  if (tok >= T) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int c = threadIdx.x; c < H8; c += blockDim.x) {
      out_u4[static_cast<size_t>(tok) * static_cast<size_t>(H8) + c] = z;
    }
    return;
  }

  if (threadIdx.x < topk) {
    sh_row[threadIdx.x] = inv_perm[tok * topk + threadIdx.x];
  }
  __syncthreads();

  float sh_gate = 1.0f;
  if (shared_u4 != nullptr && shared_gate_logits != nullptr) {
    const float gl = gate_is_f32
                         ? __ldg(reinterpret_cast<const float*>(shared_gate_logits) + tok)
                         : __half2float(__ldg(reinterpret_cast<const __half*>(shared_gate_logits) + tok));
    sh_gate = __fdiv_rn(1.0f, 1.0f + expf(-gl));
  }

  for (int c = threadIdx.x; c < H8; c += blockDim.x) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int k = 0; k < topk; ++k) {
      const int r = sh_row[k];
      if (r >= 0) {
        const uint4 v = __ldg(y2_u4 + static_cast<size_t>(r) * static_cast<size_t>(H8) + c);
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f45 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f67 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        a0 += f01.x; a1 += f01.y;
        a2 += f23.x; a3 += f23.y;
        a4 += f45.x; a5 += f45.y;
        a6 += f67.x; a7 += f67.y;
      }
    }
    if (shared_u4 != nullptr) {
      const uint4 sv = __ldg(shared_u4 + static_cast<size_t>(tok) * static_cast<size_t>(H8) + c);
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
      const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
      const float2 s45 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
      const float2 s67 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
      a0 = __fmaf_rn(s01.x, sh_gate, a0); a1 = __fmaf_rn(s01.y, sh_gate, a1);
      a2 = __fmaf_rn(s23.x, sh_gate, a2); a3 = __fmaf_rn(s23.y, sh_gate, a3);
      a4 = __fmaf_rn(s45.x, sh_gate, a4); a5 = __fmaf_rn(s45.y, sh_gate, a5);
      a6 = __fmaf_rn(s67.x, sh_gate, a6); a7 = __fmaf_rn(s67.y, sh_gate, a7);
    }
    if (out_scale != 1.0f) {
      a0 *= out_scale; a1 *= out_scale; a2 *= out_scale; a3 *= out_scale;
      a4 *= out_scale; a5 *= out_scale; a6 *= out_scale; a7 *= out_scale;
    }
    const __half2 h01 = __floats2half2_rn(a0, a1);
    const __half2 h23 = __floats2half2_rn(a2, a3);
    const __half2 h45 = __floats2half2_rn(a4, a5);
    const __half2 h67 = __floats2half2_rn(a6, a7);
    uint4 o;
    o.x = *reinterpret_cast<const unsigned*>(&h01);
    o.y = *reinterpret_cast<const unsigned*>(&h23);
    o.z = *reinterpret_cast<const unsigned*>(&h45);
    o.w = *reinterpret_cast<const unsigned*>(&h67);
    out_u4[static_cast<size_t>(tok) * static_cast<size_t>(H8) + c] = o;
  }
}

__global__ void __launch_bounds__(256, 4)
k_scatter_rows(
    const uint4* __restrict__ y2_u4,
    const int32_t* __restrict__ perm,
    uint4* __restrict__ down_u4,
    int n_local,
    int H8) {
  const int row = blockIdx.x;
  if (row >= n_local) return;
  const int dst_row = perm[row];
  const uint4* src = y2_u4 + static_cast<size_t>(row) * static_cast<size_t>(H8);
  uint4* dst = down_u4 + static_cast<size_t>(dst_row) * static_cast<size_t>(H8);
  for (int c = threadIdx.x; c < H8; c += blockDim.x) {
    dst[c] = src[c];
  }
}

// ---------------------------------------------------------------------------
// 5. Helpers & Templated Dispatchers
// ---------------------------------------------------------------------------

struct DevState {
  bool inited = false;
  int32_t* h_meta_pinned = nullptr;
};

std::mutex g_dev_mu;
DevState g_dev_state[MAX_DEVS];

DevState& get_dev_state(int dev) {
  TORCH_CHECK(dev >= 0 && dev < MAX_DEVS, "Device index out of range: ", dev);
  std::lock_guard<std::mutex> lk(g_dev_mu);
  DevState& st = g_dev_state[dev];
  if (!st.inited) {
    CUDA_CHECK(cudaMallocHost(&st.h_meta_pinned, (2 * MAX_E_LOCAL + 2) * sizeof(int32_t)));
    st.inited = true;
  }
  return st;
}

inline int pick_row_threads(int n_vecs) {
  if (n_vecs <= 256 && (n_vecs % 32 == 0) && n_vecs > 0) return n_vecs;
  return 256;
}

inline void cublas_tn_gemm_f16(
    cublasHandle_t handle,
    const __half* a_row_mk,
    const __half* b_row_nk,
    __half* c_row_mn,
    int M,
    int N,
    int K) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  CUBLAS_CHECK(cublasGemmEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      N, M, K,
      &alpha,
      b_row_nk, CUDA_R_16F, K,
      a_row_mk, CUDA_R_16F, K,
      &beta,
      c_row_mn, CUDA_R_16F, N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

template <int GATED, int DIRECT_IN, int WK>
inline void dispatch_bm8(
    int qtype,
    dim3 grid,
    const uint4* X_u4,
    const uint8_t* W_p0,
    const uint8_t* W_p1,
    const int8_t* W_p2,
    const __half* W_d,
    const int32_t* perm,
    const float* weights,
    const int4* tile_desc,
    const int32_t* tile_count,
    uint4* Y_u4,
    int N_full,
    int K,
    int topk,
    int scatter_out,
    cudaStream_t stream) {
  const int threads = 32 * (GATED ? (2 * WK) : WK);
  if (qtype == kQTypeQ8_0) {
    k_q4s_gguf_hmma_bm8<kQTypeQ8_0, GATED, DIRECT_IN, WK><<<grid, threads, 0, stream>>>(
        X_u4, W_p0, W_p1, W_p2, W_d, perm, weights, tile_desc, tile_count, Y_u4,
        N_full, K, topk, scatter_out);
  } else {
    k_q4s_gguf_hmma_bm8<kQTypeQ6_K, GATED, DIRECT_IN, WK><<<grid, threads, 0, stream>>>(
        X_u4, W_p0, W_p1, W_p2, W_d, perm, weights, tile_desc, tile_count, Y_u4,
        N_full, K, topk, scatter_out);
  }
}

template <int BM, int GATED, int DIRECT_IN, int MIN_BLOCKS>
inline void dispatch_bn64(
    int qtype,
    dim3 grid,
    const uint4* X_u4,
    const uint8_t* W_p0,
    const uint8_t* W_p1,
    const int8_t* W_p2,
    const __half* W_d,
    const int32_t* perm,
    const float* weights,
    const int4* tile_desc,
    const int32_t* tile_count,
    uint4* Y_u4,
    int N_full,
    int K,
    int topk,
    int scatter_out,
    cudaStream_t stream) {
  if (qtype == kQTypeQ8_0) {
    k_q4s_gguf_hmma_bn64<kQTypeQ8_0, BM, GATED, DIRECT_IN, MIN_BLOCKS><<<grid, 128, 0, stream>>>(
        X_u4, W_p0, W_p1, W_p2, W_d, perm, weights, tile_desc, tile_count, Y_u4,
        N_full, K, topk, scatter_out);
  } else {
    k_q4s_gguf_hmma_bn64<kQTypeQ6_K, BM, GATED, DIRECT_IN, MIN_BLOCKS><<<grid, 128, 0, stream>>>(
        X_u4, W_p0, W_p1, W_p2, W_d, perm, weights, tile_desc, tile_count, Y_u4,
        N_full, K, topk, scatter_out);
  }
}

struct GgufWeightPtrs {
  int qtype;
  const uint8_t* p0;
  const uint8_t* p1;
  const int8_t* p2;
  const __half* d;
};

struct CombineEpilogue {
  const uint4* shared_u4;
  const void* shared_gate_logits;
  int gate_is_f32;
  int padded_T;
  float out_scale;
};

inline void launch_combine(
    const __half* y2_ptr,
    const int32_t* inv_perm_ptr,
    const CombineEpilogue& epi,
    __half* out_ptr,
    int T,
    int topk,
    int H,
    cudaStream_t stream) {
  const int H8 = H / 8;
  const int comb_th = pick_row_threads(H8);
  k_combine_from_sorted<<<epi.padded_T, comb_th, 0, stream>>>(
      reinterpret_cast<const uint4*>(y2_ptr),
      inv_perm_ptr,
      epi.shared_u4,
      epi.shared_gate_logits,
      epi.gate_is_f32,
      reinterpret_cast<uint4*>(out_ptr),
      T,
      epi.padded_T,
      topk,
      H8,
      epi.out_scale);
}

template <int BM, int MIN_BLOCKS>
void launch_hmma_single_bn64(
    const __half* x_ptr,
    const GgufWeightPtrs& w13,
    const GgufWeightPtrs& w2,
    const int32_t* perm_ptr,
    const int32_t* gids_ptr,
    const int32_t* goff_ptr,
    const float* wt_ptr,
    int32_t* inv_perm_ptr,
    int4* tile_desc_ptr,
    int32_t* tile_count_ptr,
    __half* inter_ptr,
    __half* y2_ptr,
    __half* out_ptr,
    const CombineEpilogue& epi,
    int T, int H, int I, int N13, int S, int max_g, int topk,
    bool combine,
    cudaStream_t stream) {
  const int max_tiles = std::min(S, S / BM + max_g);
  const int prep_blocks = std::max(1, (S + 255) / 256);
  if (combine) {
    CUDA_CHECK(cudaMemsetAsync(inv_perm_ptr, 0xFF, static_cast<size_t>(S) * sizeof(int32_t), stream));
  }
  k_prepare_prefill_tiles_single<<<prep_blocks, 256, 0, stream>>>(
      perm_ptr, gids_ptr, goff_ptr, combine ? inv_perm_ptr : nullptr,
      tile_desc_ptr, tile_count_ptr, max_g, BM);

  dispatch_bn64<BM, 1, 0, MIN_BLOCKS>(
      w13.qtype, dim3(I / 32, max_tiles, 1),
      reinterpret_cast<const uint4*>(x_ptr), w13.p0, w13.p1, w13.p2, w13.d,
      perm_ptr, wt_ptr, tile_desc_ptr, tile_count_ptr,
      reinterpret_cast<uint4*>(inter_ptr), N13, H, topk, 0, stream);

  __half* w2_dst = combine ? y2_ptr : out_ptr;
  dispatch_bn64<BM, 0, 1, MIN_BLOCKS>(
      w2.qtype, dim3((H + 63) / 64, max_tiles, 1),
      reinterpret_cast<const uint4*>(inter_ptr), w2.p0, w2.p1, w2.p2, w2.d,
      perm_ptr, wt_ptr, tile_desc_ptr, tile_count_ptr,
      reinterpret_cast<uint4*>(w2_dst), H, I, topk, combine ? 0 : 1, stream);

  if (combine) {
    launch_combine(y2_ptr, inv_perm_ptr, epi, out_ptr, T, topk, H, stream);
  }
}

template <int WK>
void launch_hmma_single_bm8(
    const __half* x_ptr,
    const GgufWeightPtrs& w13,
    const GgufWeightPtrs& w2,
    const int32_t* perm_ptr,
    const int32_t* gids_ptr,
    const int32_t* goff_ptr,
    const float* wt_ptr,
    int32_t* inv_perm_ptr,
    int4* tile_desc_ptr,
    int32_t* tile_count_ptr,
    __half* inter_ptr,
    __half* y2_ptr,
    __half* out_ptr,
    const CombineEpilogue& epi,
    int T, int H, int I, int N13, int S, int max_g, int topk,
    bool combine,
    cudaStream_t stream) {
  const int max_tiles = std::min(S, S / 8 + max_g);
  const int prep_blocks = std::max(1, (S + 255) / 256);
  if (combine) {
    CUDA_CHECK(cudaMemsetAsync(inv_perm_ptr, 0xFF, static_cast<size_t>(S) * sizeof(int32_t), stream));
  }
  k_prepare_prefill_tiles_single<<<prep_blocks, 256, 0, stream>>>(
      perm_ptr, gids_ptr, goff_ptr, combine ? inv_perm_ptr : nullptr,
      tile_desc_ptr, tile_count_ptr, max_g, 8);

  dispatch_bm8<1, 0, WK>(
      w13.qtype, dim3(I / 32, max_tiles, 1),
      reinterpret_cast<const uint4*>(x_ptr), w13.p0, w13.p1, w13.p2, w13.d,
      perm_ptr, wt_ptr, tile_desc_ptr, tile_count_ptr,
      reinterpret_cast<uint4*>(inter_ptr), N13, H, topk, 0, stream);

  __half* w2_dst = combine ? y2_ptr : out_ptr;
  dispatch_bm8<0, 1, WK>(
      w2.qtype, dim3(H / 32, max_tiles, 1),
      reinterpret_cast<const uint4*>(inter_ptr), w2.p0, w2.p1, w2.p2, w2.d,
      perm_ptr, wt_ptr, tile_desc_ptr, tile_count_ptr,
      reinterpret_cast<uint4*>(w2_dst), H, I, topk, combine ? 0 : 1, stream);

  if (combine) {
    launch_combine(y2_ptr, inv_perm_ptr, epi, out_ptr, T, topk, H, stream);
  }
}

void launch_hmma_small_2b(
    const __half* x_ptr,
    const GgufWeightPtrs& w13,
    const GgufWeightPtrs& w2,
    const int32_t* perm_ptr,
    const int32_t* gids_ptr,
    const int32_t* goff_ptr,
    const float* wt_ptr,
    int32_t* inv_perm_ptr,
    int4* tile_desc_base,
    int32_t* counts2,
    __half* inter_ptr,
    __half* y2_ptr,
    __half* out_ptr,
    const CombineEpilogue& epi,
    int T, int H, int I, int N13, int S, int max_g, int topk,
    bool combine,
    cudaStream_t stream) {
  const int max_16 = std::min(S, S / 9 + 1);
  const int max_8 = max_g;
  int4* tiles_16 = tile_desc_base;
  int4* tiles_8 = tiles_16 + max_16;
  const int prep_blocks = std::max(1, (S + 255) / 256);
  if (combine) {
    CUDA_CHECK(cudaMemsetAsync(inv_perm_ptr, 0xFF, static_cast<size_t>(S) * sizeof(int32_t), stream));
  }
  k_prepare_small_tiles_2b<<<prep_blocks, 256, 0, stream>>>(
      perm_ptr, gids_ptr, goff_ptr, combine ? inv_perm_ptr : nullptr,
      tiles_16, tiles_8, counts2, max_g);

  const int gx13 = I / 32;
  if (max_16 > 0) {
    dispatch_bn64<16, 1, 0, 6>(
        w13.qtype, dim3(gx13, max_16, 1),
        reinterpret_cast<const uint4*>(x_ptr), w13.p0, w13.p1, w13.p2, w13.d,
        perm_ptr, wt_ptr, tiles_16, counts2 + 0,
        reinterpret_cast<uint4*>(inter_ptr), N13, H, topk, 0, stream);
  }
  dispatch_bm8<1, 0, 4>(
      w13.qtype, dim3(gx13, max_8, 1),
      reinterpret_cast<const uint4*>(x_ptr), w13.p0, w13.p1, w13.p2, w13.d,
      perm_ptr, wt_ptr, tiles_8, counts2 + 1,
      reinterpret_cast<uint4*>(inter_ptr), N13, H, topk, 0, stream);

  __half* w2_dst = combine ? y2_ptr : out_ptr;
  const int scat = combine ? 0 : 1;
  if (max_16 > 0) {
    dispatch_bn64<16, 0, 1, 6>(
        w2.qtype, dim3((H + 63) / 64, max_16, 1),
        reinterpret_cast<const uint4*>(inter_ptr), w2.p0, w2.p1, w2.p2, w2.d,
        perm_ptr, wt_ptr, tiles_16, counts2 + 0,
        reinterpret_cast<uint4*>(w2_dst), H, I, topk, scat, stream);
  }
  dispatch_bm8<0, 1, 4>(
      w2.qtype, dim3(H / 32, max_8, 1),
      reinterpret_cast<const uint4*>(inter_ptr), w2.p0, w2.p1, w2.p2, w2.d,
      perm_ptr, wt_ptr, tiles_8, counts2 + 1,
      reinterpret_cast<uint4*>(w2_dst), H, I, topk, scat, stream);

  if (combine) {
    launch_combine(y2_ptr, inv_perm_ptr, epi, out_ptr, T, topk, H, stream);
  }
}

void launch_hmma_exact_fit_multi(
    const __half* x_ptr,
    const GgufWeightPtrs& w13,
    const GgufWeightPtrs& w2,
    const int32_t* perm_ptr,
    const int32_t* gids_ptr,
    const int32_t* goff_ptr,
    const float* wt_ptr,
    int32_t* inv_perm_ptr,
    int4* tile_desc_base,
    int32_t* counts3,
    __half* inter_ptr,
    __half* y2_ptr,
    __half* out_ptr,
    const CombineEpilogue& epi,
    int T, int H, int I, int N13, int S, int max_g, int topk,
    bool combine,
    cudaStream_t stream) {
  const int max_64 = std::min(S, S / 33 + 1);
  const int max_32 = max_g;
  const int max_16 = max_g;
  int4* tiles_64 = tile_desc_base;
  int4* tiles_32 = tiles_64 + max_64;
  int4* tiles_16 = tiles_32 + max_32;

  const int prep_blocks = std::max(1, (S + 255) / 256);
  if (combine) {
    CUDA_CHECK(cudaMemsetAsync(inv_perm_ptr, 0xFF, static_cast<size_t>(S) * sizeof(int32_t), stream));
  }
  k_prepare_prefill_tiles_multi<<<prep_blocks, 256, 0, stream>>>(
      perm_ptr, gids_ptr, goff_ptr, combine ? inv_perm_ptr : nullptr,
      tiles_64, tiles_32, tiles_16, counts3, max_g);

  const int gx13 = I / 32;
  if (max_64 > 0) {
    dispatch_bn64<64, 1, 0, 4>(
        w13.qtype, dim3(gx13, max_64, 1),
        reinterpret_cast<const uint4*>(x_ptr), w13.p0, w13.p1, w13.p2, w13.d,
        perm_ptr, wt_ptr, tiles_64, counts3 + 0,
        reinterpret_cast<uint4*>(inter_ptr), N13, H, topk, 0, stream);
  }
  dispatch_bn64<32, 1, 0, 5>(
      w13.qtype, dim3(gx13, max_32, 1),
      reinterpret_cast<const uint4*>(x_ptr), w13.p0, w13.p1, w13.p2, w13.d,
      perm_ptr, wt_ptr, tiles_32, counts3 + 1,
      reinterpret_cast<uint4*>(inter_ptr), N13, H, topk, 0, stream);
  dispatch_bn64<16, 1, 0, 6>(
      w13.qtype, dim3(gx13, max_16, 1),
      reinterpret_cast<const uint4*>(x_ptr), w13.p0, w13.p1, w13.p2, w13.d,
      perm_ptr, wt_ptr, tiles_16, counts3 + 2,
      reinterpret_cast<uint4*>(inter_ptr), N13, H, topk, 0, stream);

  __half* w2_dst = combine ? y2_ptr : out_ptr;
  const int scat = combine ? 0 : 1;
  const int gx2 = (H + 63) / 64;
  if (max_64 > 0) {
    dispatch_bn64<64, 0, 1, 4>(
        w2.qtype, dim3(gx2, max_64, 1),
        reinterpret_cast<const uint4*>(inter_ptr), w2.p0, w2.p1, w2.p2, w2.d,
        perm_ptr, wt_ptr, tiles_64, counts3 + 0,
        reinterpret_cast<uint4*>(w2_dst), H, I, topk, scat, stream);
  }
  dispatch_bn64<32, 0, 1, 5>(
      w2.qtype, dim3(gx2, max_32, 1),
      reinterpret_cast<const uint4*>(inter_ptr), w2.p0, w2.p1, w2.p2, w2.d,
      perm_ptr, wt_ptr, tiles_32, counts3 + 1,
      reinterpret_cast<uint4*>(w2_dst), H, I, topk, scat, stream);
  dispatch_bn64<16, 0, 1, 6>(
      w2.qtype, dim3(gx2, max_16, 1),
      reinterpret_cast<const uint4*>(inter_ptr), w2.p0, w2.p1, w2.p2, w2.d,
      perm_ptr, wt_ptr, tiles_16, counts3 + 2,
      reinterpret_cast<uint4*>(w2_dst), H, I, topk, scat, stream);

  if (combine) {
    launch_combine(y2_ptr, inv_perm_ptr, epi, out_ptr, T, topk, H, stream);
  }
}

GgufWeightPtrs extract_weight_ptrs(
    int qtype,
    const torch::Tensor& p0,
    const c10::optional<torch::Tensor>& p1,
    const c10::optional<torch::Tensor>& p2,
    const torch::Tensor& d,
    int E, int N, int K,
    const char* tag) {
  GgufWeightPtrs out{qtype, nullptr, nullptr, nullptr, nullptr};
  const auto dev = d.device();
  TORCH_CHECK(d.is_cuda() && d.is_contiguous() && d.scalar_type() == torch::kFloat16,
              tag, ": d must be CUDA contiguous float16");
  out.d = reinterpret_cast<const __half*>(d.data_ptr<at::Half>());
  if (qtype == kQTypeQ8_0) {
    TORCH_CHECK(p0.is_cuda() && p0.device() == dev && p0.is_contiguous() &&
                    p0.scalar_type() == torch::kInt8 &&
                    p0.numel() == static_cast<int64_t>(E) * N * K,
                tag, ": Q8_0 q mismatch");
    TORCH_CHECK(d.numel() == static_cast<int64_t>(E) * N * (K / 32), tag, ": Q8_0 d mismatch");
    out.p0 = reinterpret_cast<const uint8_t*>(p0.data_ptr<int8_t>());
  } else if (qtype == kQTypeQ6_K) {
    TORCH_CHECK(p0.is_cuda() && p0.device() == dev && p0.is_contiguous() &&
                    p0.scalar_type() == torch::kUInt8 &&
                    p0.numel() == static_cast<int64_t>(E) * N * (K / 2),
                tag, ": Q6_K ql mismatch");
    TORCH_CHECK(p1.has_value() && p1.value().defined() && p2.has_value() && p2.value().defined(),
                tag, ": Q6_K requires qh and sc");
    const auto& qh = p1.value();
    const auto& sc = p2.value();
    TORCH_CHECK(qh.is_cuda() && qh.device() == dev && qh.is_contiguous() &&
                    qh.scalar_type() == torch::kUInt8 &&
                    qh.numel() == static_cast<int64_t>(E) * N * (K / 4),
                tag, ": Q6_K qh mismatch");
    TORCH_CHECK(sc.is_cuda() && sc.device() == dev && sc.is_contiguous() &&
                    sc.scalar_type() == torch::kInt8 &&
                    sc.numel() == static_cast<int64_t>(E) * N * (K / 16),
                tag, ": Q6_K sc mismatch");
    TORCH_CHECK(d.numel() == static_cast<int64_t>(E) * N * (K / 256), tag, ": Q6_K d mismatch");
    out.p0 = p0.data_ptr<uint8_t>();
    out.p1 = qh.data_ptr<uint8_t>();
    out.p2 = sc.data_ptr<int8_t>();
  } else {
    TORCH_CHECK(false, tag, ": unsupported qtype ", qtype);
  }
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Exported Python bindings
// ---------------------------------------------------------------------------

void q4s_gguf_dequant_expert(
    int64_t qtype,
    torch::Tensor p0,
    c10::optional<torch::Tensor> p1,
    c10::optional<torch::Tensor> p2,
    torch::Tensor d,
    int64_t expert_idx,
    torch::Tensor out) {
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kFloat16 &&
              out.dim() == 2);
  const int N = static_cast<int>(out.size(0));
  const int K = static_cast<int>(out.size(1));
  const int E = static_cast<int>(d.size(0));
  TORCH_CHECK(expert_idx >= 0 && expert_idx < E, "expert_idx out of range");
  TORCH_CHECK(K % (qtype == kQTypeQ6_K ? 256 : 32) == 0, "K alignment mismatch");
  const auto wp = extract_weight_ptrs(
      static_cast<int>(qtype), p0, p1, p2, d, E, N, K, "q4s_gguf_dequant_expert");

  const at::cuda::CUDAGuard guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_gguf_dequant_expert(
      wp.qtype, wp.p0, wp.p1, wp.p2, wp.d, static_cast<int>(expert_idx),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), N, K, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void q4s_gguf_route_from_ids(
    torch::Tensor ids,
    torch::Tensor perm,
    torch::Tensor gids,
    torch::Tensor goff,
    torch::Tensor scratch_counts,
    torch::Tensor scratch_base,
    torch::Tensor scratch_rank,
    int64_t E_local) {
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == torch::kInt32);
  const int S = static_cast<int>(ids.numel());
  if (S == 0) return;
  TORCH_CHECK(E_local > 0 && E_local <= MAX_E_LOCAL);
  const int max_g = std::min(S, static_cast<int>(E_local));

  const at::cuda::CUDAGuard guard(ids.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int blocks = (S + 255) / 256;
  k_route_ids_count<<<blocks, 256, 0, stream>>>(
      ids.data_ptr<int32_t>(), scratch_rank.data_ptr<int32_t>(),
      scratch_counts.data_ptr<int32_t>(), S);
  k_route_ids_scan<<<1, 64, 0, stream>>>(
      scratch_counts.data_ptr<int32_t>(), scratch_base.data_ptr<int32_t>(),
      gids.data_ptr<int32_t>(), goff.data_ptr<int32_t>(), static_cast<int>(E_local), max_g);
  k_route_ids_scatter_perm<<<blocks, 256, 0, stream>>>(
      ids.data_ptr<int32_t>(), scratch_rank.data_ptr<int32_t>(), scratch_base.data_ptr<int32_t>(),
      perm.data_ptr<int32_t>(), S);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<std::tuple<std::string, int64_t, int64_t, int64_t>> q4s_ep4_gguf_prefill_kernel_info(
    int64_t device_index) {
  const at::cuda::CUDAGuard guard(static_cast<int>(device_index));
  std::vector<std::tuple<std::string, int64_t, int64_t, int64_t>> out;
  auto add = [&](const char* name, const void* fn) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
    out.emplace_back(name, static_cast<int64_t>(attr.numRegs),
                     static_cast<int64_t>(attr.sharedSizeBytes),
                     static_cast<int64_t>(attr.localSizeBytes));
  };
  add("q8_bm8_w13",  (const void*)k_q4s_gguf_hmma_bm8<kQTypeQ8_0, 1, 0, 4>);
  add("q8_bm8_w2",   (const void*)k_q4s_gguf_hmma_bm8<kQTypeQ8_0, 0, 1, 4>);
  add("q8_bm16_w13", (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ8_0, 16, 1, 0, 6>);
  add("q8_bm16_w2",  (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ8_0, 16, 0, 1, 6>);
  add("q8_bm32_w13", (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ8_0, 32, 1, 0, 5>);
  add("q8_bm32_w2",  (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ8_0, 32, 0, 1, 5>);
  add("q8_bm64_w13", (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ8_0, 64, 1, 0, 4>);
  add("q8_bm64_w2",  (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ8_0, 64, 0, 1, 4>);
  add("q6_bm8_w13",  (const void*)k_q4s_gguf_hmma_bm8<kQTypeQ6_K, 1, 0, 4>);
  add("q6_bm8_w2",   (const void*)k_q4s_gguf_hmma_bm8<kQTypeQ6_K, 0, 1, 4>);
  add("q6_bm16_w13", (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ6_K, 16, 1, 0, 6>);
  add("q6_bm16_w2",  (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ6_K, 16, 0, 1, 6>);
  add("q6_bm32_w13", (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ6_K, 32, 1, 0, 5>);
  add("q6_bm32_w2",  (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ6_K, 32, 0, 1, 5>);
  add("q6_bm64_w13", (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ6_K, 64, 1, 0, 4>);
  add("q6_bm64_w2",  (const void*)k_q4s_gguf_hmma_bn64<kQTypeQ6_K, 64, 0, 1, 4>);
  add("dequant_q8",  (const void*)k_dequant_q8_0_tiled);
  add("dequant_q6",  (const void*)k_dequant_q6_k_tiled);
  add("combine",     (const void*)k_combine_from_sorted);
  return out;
}

// Main Q4S EP=4 GGUF prefill/batch MoE runner.
// Modes:
//   0 (default): V100-tuned zero-sync HMMA.884 auto-dispatch for E_local=64, H=2048, I=512:
//                  Q8_0: T<=192 -> BM=8; T<=448 -> BM=16; T<=1280 -> BM=32; T>1280 -> BM=64
//                  Q6_K: T<=256 -> BM=8; T<=448 -> BM=32; T>448   -> BM=64
//   1:           Single-BM HMMA.884 BM=16
//   2:           Single-BM HMMA.884 BM=32
//   3:           Single-BM HMMA.884 BM=64
//   4:           Exact-fit 3-bucket HMMA.884 (BM=64 + BM=32 + BM=16)
//   5:           Split-plane dequant + FP16 cuBLAS TN GEMM two-phase path
//   6:           Single-BM HMMA.884 BM=8 (WK=4)
//   7:           2-bucket HMMA.884 (BM=16 + BM=8)
void q4s_ep4_gguf_prefill_moe_forward(
    torch::Tensor x,
    int64_t w13_type,
    torch::Tensor w13_p0,
    c10::optional<torch::Tensor> w13_p1,
    c10::optional<torch::Tensor> w13_p2,
    torch::Tensor w13_d,
    int64_t w2_type,
    torch::Tensor w2_p0,
    c10::optional<torch::Tensor> w2_p1,
    c10::optional<torch::Tensor> w2_p2,
    torch::Tensor w2_d,
    torch::Tensor perm,
    torch::Tensor gids,
    torch::Tensor goff,
    torch::Tensor weights,
    torch::Tensor w_buf0,
    torch::Tensor tile_desc_buf,
    torch::Tensor tile_count_buf,
    torch::Tensor inter_scratch,
    torch::Tensor y2_scratch,
    torch::Tensor inv_perm_scratch,
    torch::Tensor out,
    c10::optional<torch::Tensor> shared_out,
    c10::optional<torch::Tensor> shared_gate_logits,
    int64_t topk,
    bool combine,
    bool scale_0125,
    int64_t mode) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat16 && x.dim() == 2);
  TORCH_CHECK(perm.is_cuda() && perm.is_contiguous() && perm.scalar_type() == torch::kInt32);
  TORCH_CHECK(gids.is_cuda() && gids.is_contiguous() && gids.scalar_type() == torch::kInt32);
  TORCH_CHECK(goff.is_cuda() && goff.is_contiguous() && goff.scalar_type() == torch::kInt32);
  TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.scalar_type() == torch::kFloat32);
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kFloat16);

  const int T = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  if (T == 0) return;

  const int E = static_cast<int>(w2_d.size(0));
  const int N13 = static_cast<int>(w13_d.size(1));
  const int I = N13 / 2;
  const int S = T * static_cast<int>(topk);
  const int max_g = std::min(S, E);

  TORCH_CHECK(E > 0 && E <= MAX_E_LOCAL, "E out of range: ", E);
  TORCH_CHECK(topk > 0 && topk <= MAX_TOPK, "topk out of range: ", topk);
  TORCH_CHECK(H % 256 == 0 && I % 256 == 0 && N13 % 64 == 0,
              "Expected H % 256 == 0, I % 256 == 0, N13 % 64 == 0");

  const auto w13 = extract_weight_ptrs(
      static_cast<int>(w13_type), w13_p0, w13_p1, w13_p2, w13_d, E, N13, H, "gguf_prefill_w13");
  const auto w2 = extract_weight_ptrs(
      static_cast<int>(w2_type), w2_p0, w2_p1, w2_p2, w2_d, E, H, I, "gguf_prefill_w2");

  const int padded_T = combine ? static_cast<int>(out.size(0)) : T;
  TORCH_CHECK(!combine || (padded_T >= T && out.size(1) == H), "out shape mismatch for combine");

  CombineEpilogue epi{nullptr, nullptr, 0, padded_T, scale_0125 ? 0.125f : 1.0f};
  if (shared_out.has_value() && shared_out.value().defined() && shared_out.value().numel() > 0) {
    const auto& sh = shared_out.value();
    TORCH_CHECK(sh.is_cuda() && sh.is_contiguous() && sh.scalar_type() == torch::kFloat16 &&
                    sh.dim() == 2 && sh.size(0) == T && sh.size(1) == H,
                "shared_out must be CUDA contiguous FP16 [T, H]");
    epi.shared_u4 = reinterpret_cast<const uint4*>(sh.data_ptr<at::Half>());
    if (shared_gate_logits.has_value() && shared_gate_logits.value().defined() &&
        shared_gate_logits.value().numel() > 0) {
      const auto& gl = shared_gate_logits.value();
      TORCH_CHECK(gl.is_cuda() && gl.is_contiguous() && gl.numel() >= T,
                  "shared_gate_logits must be CUDA contiguous [>=T]");
      if (gl.scalar_type() == torch::kFloat32) {
        epi.shared_gate_logits = gl.data_ptr<float>();
        epi.gate_is_f32 = 1;
      } else {
        TORCH_CHECK(gl.scalar_type() == torch::kFloat16,
                    "shared_gate_logits must be float16 or float32");
        epi.shared_gate_logits = gl.data_ptr<at::Half>();
        epi.gate_is_f32 = 0;
      }
    }
  }

  const at::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int32_t* perm_ptr = perm.data_ptr<int32_t>();
  const int32_t* gids_ptr = gids.data_ptr<int32_t>();
  const int32_t* goff_ptr = goff.data_ptr<int32_t>();
  const float* wt_ptr = weights.data_ptr<float>();

  int eff_mode = static_cast<int>(mode);
  if (eff_mode == 0) {
    if (w13_type == kQTypeQ6_K || w2_type == kQTypeQ6_K) {
      // V100-measured optimal Q6_K dispatch (E_local=64, H=2048, I=512):
      //   T <= 256: BM=8 (WK=4); T <= 448: BM=32; T > 448: BM=64.
      eff_mode = (T <= 256) ? 6 : ((T <= 448) ? 2 : 3);
    } else {
      // V100-measured optimal Q8_0 dispatch (E_local=64, H=2048, I=512):
      //   T <= 192: BM=8 (WK=4); T <= 448: BM=16; T <= 1280: BM=32; T > 1280: BM=64.
      eff_mode = (T <= 192) ? 6 : ((T <= 448) ? 1 : ((T <= 1280) ? 2 : 3));
    }
  }

  if (eff_mode != 5) {
    TORCH_CHECK(tile_count_buf.numel() >= 4, "tile_count_buf too small");
    TORCH_CHECK(inter_scratch.numel() >= static_cast<int64_t>(S) * I, "inter_scratch too small");
    if (combine) {
      TORCH_CHECK(y2_scratch.numel() >= static_cast<int64_t>(S) * H, "y2_scratch too small");
      TORCH_CHECK(inv_perm_scratch.numel() >= S, "inv_perm_scratch too small");
    }

    const __half* x_h = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    __half* inter_h = reinterpret_cast<__half*>(inter_scratch.data_ptr<at::Half>());
    __half* y2_h = combine ? reinterpret_cast<__half*>(y2_scratch.data_ptr<at::Half>()) : nullptr;
    __half* out_h = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    int32_t* inv_perm_ptr = combine ? inv_perm_scratch.data_ptr<int32_t>() : nullptr;
    int4* tile_desc_ptr = reinterpret_cast<int4*>(tile_desc_buf.data_ptr<int32_t>());
    int32_t* tile_count_ptr = tile_count_buf.data_ptr<int32_t>();

    if (eff_mode == 6) {
      const int need_tiles = std::min(S, S / 8 + max_g);
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4,
                  "tile_desc_buf too small for BM=8");
      launch_hmma_single_bm8<4>(
          x_h, w13, w2, perm_ptr, gids_ptr, goff_ptr, wt_ptr,
          inv_perm_ptr, tile_desc_ptr, tile_count_ptr, inter_h, y2_h, out_h, epi,
          T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else if (eff_mode == 7) {
      const int need_tiles = std::min(S, S / 9 + 1) + max_g;
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4,
                  "tile_desc_buf too small for 2-bucket");
      launch_hmma_small_2b(
          x_h, w13, w2, perm_ptr, gids_ptr, goff_ptr, wt_ptr,
          inv_perm_ptr, tile_desc_ptr, tile_count_ptr, inter_h, y2_h, out_h, epi,
          T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else if (eff_mode == 4) {
      const int need_tiles = std::min(S, S / 33 + 1) + 2 * max_g;
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4,
                  "tile_desc_buf too small for 3-bucket");
      launch_hmma_exact_fit_multi(
          x_h, w13, w2, perm_ptr, gids_ptr, goff_ptr, wt_ptr,
          inv_perm_ptr, tile_desc_ptr, tile_count_ptr, inter_h, y2_h, out_h, epi,
          T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else if (eff_mode == 1) {
      const int need_tiles = std::min(S, S / 16 + max_g);
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4);
      launch_hmma_single_bn64<16, 6>(
          x_h, w13, w2, perm_ptr, gids_ptr, goff_ptr, wt_ptr,
          inv_perm_ptr, tile_desc_ptr, tile_count_ptr, inter_h, y2_h, out_h, epi,
          T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else if (eff_mode == 2) {
      const int need_tiles = std::min(S, S / 32 + max_g);
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4);
      launch_hmma_single_bn64<32, 5>(
          x_h, w13, w2, perm_ptr, gids_ptr, goff_ptr, wt_ptr,
          inv_perm_ptr, tile_desc_ptr, tile_count_ptr, inter_h, y2_h, out_h, epi,
          T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else {
      const int need_tiles = std::min(S, S / 64 + max_g);
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4);
      launch_hmma_single_bn64<64, 4>(
          x_h, w13, w2, perm_ptr, gids_ptr, goff_ptr, wt_ptr,
          inv_perm_ptr, tile_desc_ptr, tile_count_ptr, inter_h, y2_h, out_h, epi,
          T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Mode 5: Fast split-plane dequant + cuBLAS FP16 TN GEMM two-phase path.
  TORCH_CHECK(w_buf0.is_cuda() && w_buf0.is_contiguous() && w_buf0.scalar_type() == torch::kFloat16);
  TORCH_CHECK(w_buf0.numel() >= static_cast<int64_t>(N13) * H, "w_buf0 too small");

  const int dev = x.device().index();
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  DevState& st = get_dev_state(dev);

  int32_t* h_gids = st.h_meta_pinned;
  int32_t* h_goff = st.h_meta_pinned + MAX_E_LOCAL;
  CUDA_CHECK(cudaMemcpyAsync(h_gids, gids_ptr, max_g * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_goff, goff_ptr, (max_g + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  int act_e[MAX_E_LOCAL];
  int act_off[MAX_E_LOCAL];
  int act_m[MAX_E_LOCAL];
  int n_act = 0;
  const int n_local = h_goff[max_g];
  for (int g = 0; g < max_g; ++g) {
    const int m = h_goff[g + 1] - h_goff[g];
    if (m > 0) {
      act_e[n_act] = h_gids[g];
      act_off[n_act] = h_goff[g];
      act_m[n_act] = m;
      n_act++;
    }
  }
  if (n_act == 0 || n_local == 0) {
    if (combine) {
      if (epi.shared_u4 != nullptr) {
        TORCH_CHECK(inv_perm_scratch.numel() >= S);
        int32_t* inv_perm_ptr = inv_perm_scratch.data_ptr<int32_t>();
        CUDA_CHECK(cudaMemsetAsync(inv_perm_ptr, 0xFF, static_cast<size_t>(S) * sizeof(int32_t), stream));
        launch_combine(
            reinterpret_cast<const __half*>(y2_scratch.data_ptr<at::Half>()),
            inv_perm_ptr, epi, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            T, static_cast<int>(topk), H, stream);
      } else {
        CUDA_CHECK(cudaMemsetAsync(
            out.data_ptr<at::Half>(), 0, static_cast<size_t>(padded_T) * H * sizeof(at::Half), stream));
      }
    }
    return;
  }

  auto opts_f16 = x.options();
  torch::Tensor x_sorted = torch::empty({n_local, H}, opts_f16);
  torch::Tensor y13_sorted = torch::empty({n_local, N13}, opts_f16);
  torch::Tensor inter_sorted = torch::empty({n_local, I}, opts_f16);
  torch::Tensor y2_sorted = torch::empty({n_local, H}, opts_f16);
  int32_t* inv_perm_ptr = nullptr;
  torch::Tensor inv_perm_local;
  if (combine) {
    if (inv_perm_scratch.numel() >= S) {
      inv_perm_ptr = inv_perm_scratch.data_ptr<int32_t>();
    } else {
      inv_perm_local = torch::empty({S}, perm.options());
      inv_perm_ptr = inv_perm_local.data_ptr<int32_t>();
    }
    CUDA_CHECK(cudaMemsetAsync(inv_perm_ptr, 0xFF, static_cast<size_t>(S) * sizeof(int32_t), stream));
  }

  __half* x_sorted_h = reinterpret_cast<__half*>(x_sorted.data_ptr<at::Half>());
  __half* y13_h = reinterpret_cast<__half*>(y13_sorted.data_ptr<at::Half>());
  __half* inter_h = reinterpret_cast<__half*>(inter_sorted.data_ptr<at::Half>());
  __half* y2_h = reinterpret_cast<__half*>(y2_sorted.data_ptr<at::Half>());
  __half* wb0 = reinterpret_cast<__half*>(w_buf0.data_ptr<at::Half>());

  const int H8 = H / 8;
  const int I8 = I / 8;
  const int gather_th = pick_row_threads(H8);
  const int swiglu_th = pick_row_threads(I8);

  k_gather_tokens<<<n_local, gather_th, 0, stream>>>(
      reinterpret_cast<const uint4*>(x.data_ptr<at::Half>()),
      perm_ptr, inv_perm_ptr, reinterpret_cast<uint4*>(x_sorted_h),
      n_local, static_cast<int>(topk), H8);

  for (int g = 0; g < n_act; ++g) {
    launch_gguf_dequant_expert(
        w13.qtype, w13.p0, w13.p1, w13.p2, w13.d, act_e[g], wb0, N13, H, stream);
    cublas_tn_gemm_f16(
        handle, x_sorted_h + static_cast<size_t>(act_off[g]) * H, wb0,
        y13_h + static_cast<size_t>(act_off[g]) * N13, act_m[g], N13, H);
  }

  k_swiglu_stacked_sorted<<<n_local, swiglu_th, 0, stream>>>(
      reinterpret_cast<const uint4*>(y13_h), wt_ptr, perm_ptr,
      reinterpret_cast<uint4*>(inter_h), n_local, I8);

  for (int g = 0; g < n_act; ++g) {
    launch_gguf_dequant_expert(
        w2.qtype, w2.p0, w2.p1, w2.p2, w2.d, act_e[g], wb0, H, I, stream);
    cublas_tn_gemm_f16(
        handle, inter_h + static_cast<size_t>(act_off[g]) * I, wb0,
        y2_h + static_cast<size_t>(act_off[g]) * H, act_m[g], H, I);
  }

  if (combine) {
    launch_combine(y2_h, inv_perm_ptr, epi, reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
                   T, static_cast<int>(topk), H, stream);
  } else {
    k_scatter_rows<<<n_local, gather_th, 0, stream>>>(
        reinterpret_cast<const uint4*>(y2_h), perm_ptr,
        reinterpret_cast<uint4*>(out.data_ptr<at::Half>()), n_local, H8);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("q4s_gguf_dequant_expert", &q4s_gguf_dequant_expert,
        "Bit-exact Volta sm_70 split-plane GGUF (Q8_0 / Q6_K) -> FP16 [N, K] dequantization");
  m.def("q4s_gguf_route_from_ids", &q4s_gguf_route_from_ids,
        "Fast CUDA EP=4 routing (ids -> perm, gids, goff) for prefill MoE");
  m.def("q4s_ep4_gguf_prefill_kernel_info", &q4s_ep4_gguf_prefill_kernel_info,
        "Return [(name, numRegs, staticSmem, localBytes), ...] for all GGUF prefill kernels");
  m.def("q4s_ep4_gguf_prefill_moe_forward", &q4s_ep4_gguf_prefill_moe_forward,
        "Native Volta sm_70 HMMA.884 GGUF (Q8_0 / Q6_K) EP=4 prefill/batch MoE + fused combine");
}
