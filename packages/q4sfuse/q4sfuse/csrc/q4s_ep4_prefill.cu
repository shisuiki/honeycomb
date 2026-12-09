// SPDX-License-Identifier: Apache-2.0
// q4s_ep4_prefill.cu - Exact native NVFP4 (E2M1 x E4M3FN x FP32 global) prefill/batch MoE for Volta (sm_70).
//
// Targets Qwen4-35B-A3B-NVFP4 (Q4S) EP=4 NVFP4 layers (L0..39: E_local=64, H=2048, I=512, topk=8)
// across M = 9..4096 (and any M >= 1) with 100% exact native NVFP4 math, stacked [gate_0..511, up_0..511]
// W13 layout, register/SMEM-fused exact FP32 SwiGLU * route_weight (no softcap, zero y13 HBM buffer),
// zero extra permanent weight copies, zero host synchronization, and zero register spills.
//
// Key Volta sm_70 architecture:
//   1. Exact zero-rounding, branchless FP16 B-fragment decode directly from in-place QPN layout:
//        e2m1(c) * 2^-14    (2 ALU ops per fp16x2 pair: exact for all 16 codes incl. +/-0.5)
//        * (e4m3(s) * 2^+7) (4-op branchless unpack: (f8->f16*2^-8) * 32768.0h, exact for all
//                            254 finite E4M3FN normals & subnormals; 0x7F/0xFF NaN -> 0.0)
//        = e2m1(c) * e4m3(s) * 2^-7 (bit-exact in FP16 for all 4,064 (E4M3FN, E2M1) pairs)
//        with FP32 epilogue scale `g_t[e] * 128.0f` (supports distinct gate & up global scales).
//   2. Stacked [gate, up] W13 + exact FP32 SwiGLU fusion with ZERO y13 HBM buffer and ZERO extra SMEM:
//        - BM=8: 2*WK warps (WK=4 -> 8 warps = 256 threads/CTA): warps 0..3 compute gate tile `bx`,
//          warps 4..7 compute up tile `bx + I/32`; warp 0 reduces both, fuses `silu(g)*u*gamma`,
//          and writes FP16 `inter [n_local, I]` via coalesced uint4 stores.
//        - BM=16/32/64: 4 warps (NROW=2 x NCOL=2 = 128 threads/CTA): `gi=0` computes gate tile `bx`,
//          `gi=1` computes up tile `bx + I/32` sharing the exact same SMEM A-tile; epilogue reuses
//          the exact same `128 * BM` byte union as `float f32[BM][32]` (gi=1 writes up, gi=0 reads up
//          and writes `swiglu_weighted(g, u, gamma)` in place, all 128 threads store coalesced uint4s).
//   3. Zero-RAW-stall HMMA.884 scheduling + half-staggered weight prefetching (zero register spills
//      across all BM=8/16/32/64 specializations).
//   4. Zero-sync CUDA-graph-safe dispatch across all M = 1..4096+:
//        - Auto mode (mode 0): T<=128 -> BM=8 (WK=4); T<=384 -> 2-bucket (BM=16 + BM=8);
//          T>384 -> exact-fit 3-bucket (BM=64 + BM=32 + BM=16).
//   5. Bit-exact QPN Dequantization (`q4s_nvfp4_qpn_dequant_expert` / `_batch`) + cuBLAS FP16
//      reference path (mode 5) for verification and ablation.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>

namespace {

constexpr int MAX_DEVS = 32;
constexpr int MAX_E_LOCAL = 128;
constexpr int MAX_TOPK = 32;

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

// Exact Volta HMMA.884 (row.col, FP16xFP16 -> FP32 accumulate).
__device__ __forceinline__ void mma884(
    float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) {
  const __half2 ha = *reinterpret_cast<const __half2*>(&a);
  const __half2 hb = *reinterpret_cast<const __half2*>(&b);
  const __half2 r = __hmul2(ha, hb);
  return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ uint2 ldg_u2_na(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

// Exact OCP FP8 E4M3FN byte -> FP32 in pure register ALU (zero constant-cache serialization).
__device__ __forceinline__ float e4m3_to_f32(unsigned u) {
  const unsigned abs_u = u & 0x7Fu;
  if (abs_u == 0x7Fu) return 0.0f;
  const unsigned sign = (u & 0x80u) << 24;
  if ((abs_u & 0x78u) == 0u) {
    const float mag = static_cast<float>(abs_u) * (1.0f / 512.0f);
    return __uint_as_float(__float_as_uint(mag) | sign);
  }
  return __uint_as_float(sign | ((abs_u << 20) + 0x3C000000u));
}

// Branchless 4-op OCP FP8 E4M3FN byte -> FP16x2 holding exact `e4m3(u) * 2^7`.
__device__ __forceinline__ unsigned e4m3_to_f16x2_mul128(unsigned u) {
  const unsigned abs_u = u & 0x7Fu;
  unsigned h = ((u & 0x80u) << 8) | (abs_u << 7);
  h = (abs_u == 0x7Fu) ? 0u : h;
  return hmul2u(h | (h << 16), 0x78007800u);
}

// Exact E2M1 4-bit code (0..15) -> FP32 in register ALU (used for dequant LUT).
__device__ __forceinline__ float e2m1_from_u4(unsigned c) {
  const unsigned mag = c & 7u;
  unsigned bits = (mag < 2u) ? (mag ? 0x3F000000u : 0u) : (0x3F000000u + (mag << 22));
  bits |= (c & 8u) << 28;
  return __uint_as_float(bits);
}

// Exact standard SwiGLU * route_weight in FP32 (sm_70-safe IEEE expf/__fdiv_rn, no softcap).
__device__ __forceinline__ float swiglu_weighted(float g, float u, float gamma) {
  const float sig = __fdiv_rn(1.0f, 1.0f + expf(-g));
  return ((g * sig) * u) * gamma;
}

// Zero-RAW-stall QPN k=0..7 step: runs k=0..3 across all RB accumulators FIRST,
// then unpacks b2,b3 and runs k=4..7 across all RB accumulators.
template <int RB>
__device__ __forceinline__ void mma_qpn_k8_cb1(
    unsigned wx,
    unsigned sc_h2,
    const uint4 (&a)[RB],
    float (&acc)[RB][8]) {
  const unsigned b0 = hmul2u(((wx << 12) & 0x80008000u) | ((wx << 9) & 0x0E000E00u), sc_h2);
  const unsigned b1 = hmul2u(((wx <<  8) & 0x80008000u) | ((wx << 5) & 0x0E000E00u), sc_h2);
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    mma884(acc[rb], a[rb].x, a[rb].y, b0, b1);
  }
  const unsigned b2 = hmul2u(((wx <<  4) & 0x80008000u) | ((wx << 1) & 0x0E000E00u), sc_h2);
  const unsigned b3 = hmul2u((wx         & 0x80008000u) | ((wx >> 3) & 0x0E000E00u), sc_h2);
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    mma884(acc[rb], a[rb].z, a[rb].w, b2, b3);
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

// 2-bucket exact-fit splitter for medium batches:
//   - While rem > 8: emit BM=16 tile (rows in 9..16)
//   - Else if rem > 0: emit BM=8 tile (rows in 1..8)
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

// Exact-fit 3-bucket splitter for large prefill batches:
//   - While rem > 32: emit BM=64 tile (rows in 33..64 -> both row-warps active)
//   - Else if rem > 16: emit BM=32 tile (rows in 17..32 -> both row-warps active)
//   - Else if rem > 0:  emit BM=16 tile (rows in 1..16)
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
// 2a. Zero-Syncthreads-K-Loop BM=8 Coalesced NVFP4 MoE Kernel (Stacked W13 / W2)
// ---------------------------------------------------------------------------
// - GATED=1 (W13): 2*WK warps (WK=4 -> 256 threads/CTA, 4 CTAs/SM, 0 spills):
//     warps 0..WK-1 compute gate tile `bx`, warps WK..2*WK-1 compute up tile `bx + NT/2`.
//     Warp 0 reduces both halves, fuses `silu(g) * u * route_weight`, and writes 32 FP16
//     intermediate cols via 4 coalesced uint4 stores/row (grid.x = I / 32 = 16).
// - GATED=0 (W2): WK warps (WK=4 -> 128 threads/CTA, 8 CTAs/SM, 0 spills):
//     computes one 32-col output tile `bx` (grid.x = H / 32 = 64).
template <int GATED, int DIRECT_IN, int WK>
__global__ void __launch_bounds__(32 * (GATED ? (2 * WK) : WK), GATED ? 4 : ((WK <= 4) ? 8 : 5))
k_q4s_hmma_bm8(
    const uint4* __restrict__ X_u4,
    const uint2* __restrict__ W_qpn_u2,
    const uint8_t* __restrict__ S_qpn,
    const float* __restrict__ g_t,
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
    __half2 h2[8][16];  // 8 rows x 32 halfs (16 half2s) = 512 B
    uint4   u4[8][4];   // 8 rows x 4 uint4s = 512 B
  };
  __shared__ OutSmem sm_out;
  __shared__ int sh_xrow[8];
  __shared__ int sh_slot[8];
  __shared__ float sh_gamma[GATED ? 8 : 1];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gh = GATED ? (warp / WK) : 0;      // 0 = gate (or W2), 1 = up
  const int wk = GATED ? (warp - gh * WK) : warp;
  const int NT = N_full / 32;
  const int w_tile = GATED ? (blockIdx.x + gh * (NT >> 1)) : blockIdx.x;
  const int cgroups = K / 16;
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

  const size_t w_base =
      (static_cast<size_t>(expert) * static_cast<size_t>(NT) + static_cast<size_t>(w_tile)) *
          static_cast<size_t>(cgroups) * 32u +
      static_cast<size_t>(lane);
  const uint2* wp = W_qpn_u2 + w_base;
  const uint8_t* sp = S_qpn + w_base;

  float acc[1][8];
#pragma unroll
  for (int e = 0; e < 8; ++e) acc[0][e] = 0.0f;

  if (ks0 < ks1) {
    uint4 a_stg = __ldg(X_u4 + static_cast<size_t>(my_row) * static_cast<size_t>(K8) +
                        static_cast<size_t>(ks0) * 4u + static_cast<size_t>(my_jj));
    uint2 w_cur = ldg_u2_na(wp + static_cast<size_t>(ks0) * 64u);
    unsigned s_cur = static_cast<unsigned>(__ldg(sp + static_cast<size_t>(ks0) * 64u));
    sm_a[warp][my_jj][my_r_sw] = a_stg;
    __syncwarp();

    for (int ks = ks0; ks < ks1; ++ks) {
      const bool has_next = (ks + 1 < ks1);
      if (has_next) {
        a_stg = __ldg(X_u4 + static_cast<size_t>(my_row) * static_cast<size_t>(K8) +
                      static_cast<size_t>(ks + 1) * 4u + static_cast<size_t>(my_jj));
      }
      const size_t cg1_off = static_cast<size_t>(ks) * 64u + 32u;
      const uint2 w_h1 = ldg_u2_na(wp + cg1_off);
      const unsigned s_h1 = static_cast<unsigned>(__ldg(sp + cg1_off));

      const unsigned sc0 = e4m3_to_f16x2_mul128(s_cur);
      {
        uint4 af[1] = {sm_a[warp][0][rin]};
        mma_qpn_k8_cb1<1>(w_cur.x, sc0, af, acc);
      }
      {
        uint4 af[1] = {sm_a[warp][1][rin ^ 2]};
        mma_qpn_k8_cb1<1>(w_cur.y, sc0, af, acc);
      }

      if (has_next) {
        const size_t nxt_off = static_cast<size_t>(ks + 1) * 64u;
        w_cur = ldg_u2_na(wp + nxt_off);
        s_cur = static_cast<unsigned>(__ldg(sp + nxt_off));
      }

      const unsigned sc1 = e4m3_to_f16x2_mul128(s_h1);
      {
        uint4 af[1] = {sm_a[warp][2][rin ^ 4]};
        mma_qpn_k8_cb1<1>(w_h1.x, sc1, af, acc);
      }
      {
        uint4 af[1] = {sm_a[warp][3][rin ^ 6]};
        mma_qpn_k8_cb1<1>(w_h1.y, sc1, af, acc);
      }

      if (has_next) {
        __syncwarp();
        sm_a[warp][my_jj][my_r_sw] = a_stg;
        __syncwarp();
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
      const float gs_g = __ldg(g_t + 2 * expert + 0) * 128.0f;
      const float gs_u = __ldg(g_t + 2 * expert + 1) * 128.0f;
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
            swiglu_weighted(vg[0] * gs_g, vu[0] * gs_u, g_lo),
            swiglu_weighted(vg[1] * gs_g, vu[1] * gs_u, g_lo));
        sm_out.h2[r_hi][c2_lo] = __floats2half2_rn(
            swiglu_weighted(vg[2] * gs_g, vu[2] * gs_u, g_hi),
            swiglu_weighted(vg[3] * gs_g, vu[3] * gs_u, g_hi));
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
            swiglu_weighted(vg[0] * gs_g, vu[0] * gs_u, g_lo),
            swiglu_weighted(vg[1] * gs_g, vu[1] * gs_u, g_lo));
        sm_out.h2[r_hi][c2_hi] = __floats2half2_rn(
            swiglu_weighted(vg[2] * gs_g, vu[2] * gs_u, g_hi),
            swiglu_weighted(vg[3] * gs_g, vu[3] * gs_u, g_hi));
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
      const float gs = __ldg(g_t + expert) * 128.0f;
      sm_out.h2[r_lo][c2_lo] = __floats2half2_rn(v[0] * gs, v[1] * gs);
      sm_out.h2[r_hi][c2_lo] = __floats2half2_rn(v[2] * gs, v[3] * gs);
      sm_out.h2[r_lo][c2_hi] = __floats2half2_rn(v[4] * gs, v[5] * gs);
      sm_out.h2[r_hi][c2_hi] = __floats2half2_rn(v[6] * gs, v[7] * gs);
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
// 2b. Fused Large-M Volta HMMA.884 QPN NVFP4 MoE Kernel (128 threads/CTA)
// ---------------------------------------------------------------------------
// - GATED=1 (W13, grid.x = I / 32 = 16): gi=0 computes gate tile `bx`, gi=1 computes up tile
//   `bx + NT/2` sharing the exact same SMEM A-tile; epilogue reuses the 128*BM byte union as
//   `float f32[BM][32]` (zero extra SMEM, zero extra regs, <=96 regs on BM=64 -> 5 CTAs/SM, 0 spills).
// - GATED=0 (W2, grid.x = H / 64 = 32): gi=0 computes tile `2*bx`, gi=1 computes tile `2*bx + 1`.
template <int BM, int GATED, int DIRECT_IN, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_q4s_hmma_bn64(
    const uint4* __restrict__ X_u4,
    const uint2* __restrict__ W_qpn_u2,
    const uint8_t* __restrict__ S_qpn,
    const float* __restrict__ g_t,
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
  const int cgroups = K / 16;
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

  const size_t w_base =
      (static_cast<size_t>(expert) * static_cast<size_t>(NT) + static_cast<size_t>(w_tile)) *
          static_cast<size_t>(cgroups) * 32u +
      static_cast<size_t>(lane);
  const uint2* wp = W_qpn_u2 + w_base;
  const uint8_t* sp = S_qpn + w_base;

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

  // Half-staggered weight pipeline: only 2 uint2s + 2 u8s live at once (<=96 regs on BM=64).
  uint2 w_cur = make_uint2(0, 0);
  unsigned s_cur = 0u;

  load_a_global(0);
  if (warp_active) {
    w_cur = __ldg(wp);
    s_cur = static_cast<unsigned>(__ldg(sp));
  }
  store_a_smem(0);
  __syncthreads();

  const int rin = (lane & 3) + ((lane & 16) ? 4 : 0);

  for (int k_step = 0; k_step < K_steps; ++k_step) {
    const int stage = k_step & 1;
    const int nxt_stage = stage ^ 1;
    const bool has_next = (k_step + 1 < K_steps);

    if (has_next) {
      load_a_global(k_step + 1);
    }
    uint2 w_h1 = make_uint2(0, 0);
    unsigned s_h1 = 0u;
    if (warp_active) {
      const size_t cg1_off = static_cast<size_t>(k_step) * 64u + 32u;
      w_h1 = __ldg(wp + cg1_off);
      s_h1 = static_cast<unsigned>(__ldg(sp + cg1_off));

      const unsigned sc0 = e4m3_to_f16x2_mul128(s_cur);
      {
        uint4 af[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][0][warp_r0 + rb * 8 + rin];
        mma_qpn_k8_cb1<RB>(w_cur.x, sc0, af, acc);
      }
      {
        uint4 af[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][1][(warp_r0 + rb * 8 + rin) ^ 2];
        mma_qpn_k8_cb1<RB>(w_cur.y, sc0, af, acc);
      }

      if (has_next) {
        const size_t nxt_off = static_cast<size_t>(k_step + 1) * 64u;
        w_cur = __ldg(wp + nxt_off);
        s_cur = static_cast<unsigned>(__ldg(sp + nxt_off));
      }

      const unsigned sc1 = e4m3_to_f16x2_mul128(s_h1);
      {
        uint4 af[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][2][(warp_r0 + rb * 8 + rin) ^ 4];
        mma_qpn_k8_cb1<RB>(w_h1.x, sc1, af, acc);
      }
      {
        uint4 af[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) af[rb] = sm.a[stage][3][(warp_r0 + rb * 8 + rin) ^ 6];
        mma_qpn_k8_cb1<RB>(w_h1.y, sc1, af, acc);
      }
    }

    if (has_next) {
      store_a_smem(nxt_stage);
      __syncthreads();
    }
  }

  __syncthreads();

  if constexpr (GATED) {
    const int q = (lane >> 2) & 3;
    const int r_in_8 = (lane & 1) + ((lane & 16) ? 4 : 0);
    const int c_lo = q * 8 + (lane & 2);
    const int c_hi = c_lo + 4;

    // Step 1: up warps (gi == 1) write scaled FP32 up values into sm.f32[BM][32].
    if (warp_active && gi == 1) {
      const float gs_u = __ldg(g_t + 2 * expert + 1) * 128.0f;
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        const int r_lo = warp_r0 + rb * 8 + r_in_8;
        const int r_hi = r_lo + 2;
        sm.f32[r_lo][c_lo + 0] = acc[rb][0] * gs_u;
        sm.f32[r_lo][c_lo + 1] = acc[rb][1] * gs_u;
        sm.f32[r_hi][c_lo + 0] = acc[rb][2] * gs_u;
        sm.f32[r_hi][c_lo + 1] = acc[rb][3] * gs_u;
        sm.f32[r_lo][c_hi + 0] = acc[rb][4] * gs_u;
        sm.f32[r_lo][c_hi + 1] = acc[rb][5] * gs_u;
        sm.f32[r_hi][c_hi + 0] = acc[rb][6] * gs_u;
        sm.f32[r_hi][c_hi + 1] = acc[rb][7] * gs_u;
      }
    }
    __syncthreads();

    // Step 2: gate warps (gi == 0) read up from disjoint (r, c), fuse SwiGLU * gamma in-place.
    if (warp_active && gi == 0) {
      const float gs_g = __ldg(g_t + 2 * expert + 0) * 128.0f;
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        const int r_lo = warp_r0 + rb * 8 + r_in_8;
        const int r_hi = r_lo + 2;
        const float gam_lo = sh_gamma[r_lo];
        const float gam_hi = sh_gamma[r_hi];
        sm.f32[r_lo][c_lo + 0] = swiglu_weighted(acc[rb][0] * gs_g, sm.f32[r_lo][c_lo + 0], gam_lo);
        sm.f32[r_lo][c_lo + 1] = swiglu_weighted(acc[rb][1] * gs_g, sm.f32[r_lo][c_lo + 1], gam_lo);
        sm.f32[r_hi][c_lo + 0] = swiglu_weighted(acc[rb][2] * gs_g, sm.f32[r_hi][c_lo + 0], gam_hi);
        sm.f32[r_hi][c_lo + 1] = swiglu_weighted(acc[rb][3] * gs_g, sm.f32[r_hi][c_lo + 1], gam_hi);
        sm.f32[r_lo][c_hi + 0] = swiglu_weighted(acc[rb][4] * gs_g, sm.f32[r_lo][c_hi + 0], gam_lo);
        sm.f32[r_lo][c_hi + 1] = swiglu_weighted(acc[rb][5] * gs_g, sm.f32[r_lo][c_hi + 1], gam_lo);
        sm.f32[r_hi][c_hi + 0] = swiglu_weighted(acc[rb][6] * gs_g, sm.f32[r_hi][c_hi + 0], gam_hi);
        sm.f32[r_hi][c_hi + 1] = swiglu_weighted(acc[rb][7] * gs_g, sm.f32[r_hi][c_hi + 1], gam_hi);
      }
    }
    __syncthreads();

    // Step 3: all 128 threads convert FP32 -> FP16x8 and issue coalesced uint4 stores.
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
      const float gs = __ldg(g_t + expert) * 128.0f;
      const int q = (lane >> 2) & 3;
      const int r_in_8 = (lane & 1) + ((lane & 16) ? 4 : 0);
      const int c_lo = gi * 32 + q * 8 + (lane & 2);
      const int c2_lo = c_lo >> 1;
      const int c2_hi = (c_lo + 4) >> 1;
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
        const int r_lo = warp_r0 + rb * 8 + r_in_8;
        const int r_hi = r_lo + 2;
        sm.out_h2[r_lo][c2_lo] = __floats2half2_rn(acc[rb][0] * gs, acc[rb][1] * gs);
        sm.out_h2[r_hi][c2_lo] = __floats2half2_rn(acc[rb][2] * gs, acc[rb][3] * gs);
        sm.out_h2[r_lo][c2_hi] = __floats2half2_rn(acc[rb][4] * gs, acc[rb][5] * gs);
        sm.out_h2[r_hi][c2_hi] = __floats2half2_rn(acc[rb][6] * gs, acc[rb][7] * gs);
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
// 3. Exact QPN NVFP4 -> FP16 [N, K] row-major dequantization kernels
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128, 8)
k_q4s_qpn_dequant_smem(
    const uint2* __restrict__ w_qpn_u2,
    const uint8_t* __restrict__ s_qpn,
    const float* __restrict__ g_t,
    const int32_t* __restrict__ expert_ids,
    int expert_idx,
    uint4* __restrict__ out_u4,
    int tiles,
    int cgroups,
    int g_stride) {
  __shared__ uint4 smem[32][8];

  const int tile = blockIdx.x;
  const int cg_blk = blockIdx.y;
  const int bidx = blockIdx.z;
  const int e = (expert_ids != nullptr) ? expert_ids[bidx] : expert_idx;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int cg = cg_blk * 4 + warp;

  const size_t expert_elems = static_cast<size_t>(tiles) * static_cast<size_t>(cgroups) * 32u;
  const size_t idx =
      static_cast<size_t>(e) * expert_elems +
      (static_cast<size_t>(tile) * static_cast<size_t>(cgroups) + static_cast<size_t>(cg)) * 32u +
      static_cast<size_t>(lane);

  const uint2 w8 = __ldg(w_qpn_u2 + idx);
  const unsigned s8 = static_cast<unsigned>(__ldg(s_qpn + idx));
  const float g_val =
      (g_stride == 2) ? __ldg(g_t + 2 * e + ((tile >= (tiles >> 1)) ? 1 : 0)) : __ldg(g_t + e);
  const float scale = e4m3_to_f32(s8) * g_val;
  const float e2m1_lane = e2m1_from_u4(static_cast<unsigned>(lane & 15));

  auto dec_pair = [&](unsigned lo_nib, unsigned hi_nib) -> unsigned {
    const float f0 = __shfl_sync(0xFFFFFFFFu, e2m1_lane, static_cast<int>(lo_nib), 16) * scale;
    const float f1 = __shfl_sync(0xFFFFFFFFu, e2m1_lane, static_cast<int>(hi_nib), 16) * scale;
    const __half2 h2 = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const unsigned*>(&h2);
  };

  uint4 v0, v1;
  v0.x = dec_pair((w8.x >>  0) & 0xFu, (w8.x >> 16) & 0xFu);
  v0.y = dec_pair((w8.x >>  4) & 0xFu, (w8.x >> 20) & 0xFu);
  v0.z = dec_pair((w8.x >>  8) & 0xFu, (w8.x >> 24) & 0xFu);
  v0.w = dec_pair((w8.x >> 12) & 0xFu, (w8.x >> 28) & 0xFu);

  v1.x = dec_pair((w8.y >>  0) & 0xFu, (w8.y >> 16) & 0xFu);
  v1.y = dec_pair((w8.y >>  4) & 0xFu, (w8.y >> 20) & 0xFu);
  v1.z = dec_pair((w8.y >>  8) & 0xFu, (w8.y >> 24) & 0xFu);
  v1.w = dec_pair((w8.y >> 12) & 0xFu, (w8.y >> 28) & 0xFu);

  const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const int swiz = (col & 3) | ((col & 8) >> 1);
  smem[col][(2 * warp) ^ swiz] = v0;
  smem[col][(2 * warp + 1) ^ swiz] = v1;

  __syncthreads();

  const int c = tid & 7;
  const int r0 = tid >> 3;
  const int swiz_r = (r0 & 3) | ((r0 & 8) >> 1);
  const size_t K8 = static_cast<size_t>(cgroups) * 2u;
  const size_t out_expert_off = static_cast<size_t>(bidx) * static_cast<size_t>(tiles) * 32u * K8;
  const size_t base = out_expert_off +
                      static_cast<size_t>(tile * 32 + r0) * K8 +
                      static_cast<size_t>(cg_blk) * 8u + static_cast<size_t>(c);

  out_u4[base] = smem[r0][c ^ swiz_r];
  out_u4[base + static_cast<size_t>(16) * K8] = smem[r0 + 16][c ^ swiz_r];
}

__global__ void __launch_bounds__(256, 4)
k_q4s_qpn_dequant_direct(
    const uint2* __restrict__ w_qpn_u2,
    const uint8_t* __restrict__ s_qpn,
    const float* __restrict__ g_t,
    const int32_t* __restrict__ expert_ids,
    int expert_idx,
    uint4* __restrict__ out_u4,
    int tiles,
    int cgroups,
    int g_stride) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int total_warps = tiles * cgroups;
  if (warp_global >= total_warps) return;

  const int tile = warp_global / cgroups;
  const int cg = warp_global - tile * cgroups;
  const int bidx = blockIdx.z;
  const int e = (expert_ids != nullptr) ? expert_ids[bidx] : expert_idx;
  const int lane = threadIdx.x & 31;

  const size_t expert_elems = static_cast<size_t>(total_warps) * 32u;
  const size_t idx = static_cast<size_t>(e) * expert_elems +
                     static_cast<size_t>(warp_global) * 32u + static_cast<size_t>(lane);

  const uint2 w8 = __ldg(w_qpn_u2 + idx);
  const unsigned s8 = static_cast<unsigned>(__ldg(s_qpn + idx));
  const float g_val =
      (g_stride == 2) ? __ldg(g_t + 2 * e + ((tile >= (tiles >> 1)) ? 1 : 0)) : __ldg(g_t + e);
  const float scale = e4m3_to_f32(s8) * g_val;
  const float e2m1_lane = e2m1_from_u4(static_cast<unsigned>(lane & 15));

  auto dec_pair = [&](unsigned lo_nib, unsigned hi_nib) -> unsigned {
    const float f0 = __shfl_sync(0xFFFFFFFFu, e2m1_lane, static_cast<int>(lo_nib), 16) * scale;
    const float f1 = __shfl_sync(0xFFFFFFFFu, e2m1_lane, static_cast<int>(hi_nib), 16) * scale;
    const __half2 h2 = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const unsigned*>(&h2);
  };

  uint4 v0, v1;
  v0.x = dec_pair((w8.x >>  0) & 0xFu, (w8.x >> 16) & 0xFu);
  v0.y = dec_pair((w8.x >>  4) & 0xFu, (w8.x >> 20) & 0xFu);
  v0.z = dec_pair((w8.x >>  8) & 0xFu, (w8.x >> 24) & 0xFu);
  v0.w = dec_pair((w8.x >> 12) & 0xFu, (w8.x >> 28) & 0xFu);

  v1.x = dec_pair((w8.y >>  0) & 0xFu, (w8.y >> 16) & 0xFu);
  v1.y = dec_pair((w8.y >>  4) & 0xFu, (w8.y >> 20) & 0xFu);
  v1.z = dec_pair((w8.y >>  8) & 0xFu, (w8.y >> 24) & 0xFu);
  v1.w = dec_pair((w8.y >> 12) & 0xFu, (w8.y >> 28) & 0xFu);

  const int col = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const size_t K8 = static_cast<size_t>(cgroups) * 2u;
  const size_t out_expert_off = static_cast<size_t>(bidx) * static_cast<size_t>(tiles) * 32u * K8;
  const size_t dst =
      out_expert_off + static_cast<size_t>(tile * 32 + col) * K8 + static_cast<size_t>(cg) * 2u;
  out_u4[dst] = v0;
  out_u4[dst + 1] = v1;
}

inline void launch_q4s_qpn_dequant(
    const uint8_t* w_qpn,
    const uint8_t* s_qpn,
    const float* g_t,
    int g_stride,
    const int32_t* expert_ids,
    int expert_idx,
    int batch_size,
    __half* out,
    int N,
    int K,
    bool use_direct,
    cudaStream_t stream) {
  const int tiles = N / 32;
  const int cgroups = K / 16;
  const uint2* w_u2 = reinterpret_cast<const uint2*>(w_qpn);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);
  if (!use_direct && (cgroups % 4 == 0)) {
    dim3 grid(tiles, cgroups / 4, batch_size);
    k_q4s_qpn_dequant_smem<<<grid, 128, 0, stream>>>(
        w_u2, s_qpn, g_t, expert_ids, expert_idx, out_u4, tiles, cgroups, g_stride);
  } else {
    const int total_warps = tiles * cgroups;
    dim3 grid((total_warps + 7) / 8, 1, batch_size);
    k_q4s_qpn_dequant_direct<<<grid, 256, 0, stream>>>(
        w_u2, s_qpn, g_t, expert_ids, expert_idx, out_u4, tiles, cgroups, g_stride);
  }
}

// ---------------------------------------------------------------------------
// 4. Routing Fallback, Gather, Stacked SwiGLU, Atomic-Free Combine, Scatter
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

// Stacked SwiGLU for mode 5 reference: y13 [n_rows, 2*I] = [gate_0..I-1, up_0..I-1] -> inter [n_rows, I].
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

__global__ void __launch_bounds__(256, 4)
k_combine_from_sorted(
    const uint4* __restrict__ y2_u4,
    const int32_t* __restrict__ inv_perm,
    const uint4* __restrict__ shared_u4,
    uint4* __restrict__ out_u4,
    int T,
    int topk,
    int H8) {
  __shared__ int sh_row[MAX_TOPK];
  const int tok = blockIdx.x;
  if (tok >= T) return;

  if (threadIdx.x < topk) {
    sh_row[threadIdx.x] = inv_perm[tok * topk + threadIdx.x];
  }
  __syncthreads();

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
      a0 += s01.x; a1 += s01.y;
      a2 += s23.x; a3 += s23.y;
      a4 += s45.x; a5 += s45.y;
      a6 += s67.x; a7 += s67.y;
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
// 5. Helpers & Launch Wrappers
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

template <int BM, int MIN_BLOCKS>
void launch_hmma_single_bn64(
    const __half* x_ptr,
    const uint8_t* w13_ptr,
    const uint8_t* s13_ptr,
    const float* g13_ptr,
    const uint8_t* w2_ptr,
    const uint8_t* s2_ptr,
    const float* g2_ptr,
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
    const uint4* shared_u4,
    int T,
    int H,
    int I,
    int N13,
    int S,
    int max_g,
    int topk,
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

  const dim3 grid13(I / 32, max_tiles, 1);
  k_q4s_hmma_bn64<BM, 1, 0, MIN_BLOCKS><<<grid13, 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_ptr),
      reinterpret_cast<const uint2*>(w13_ptr),
      s13_ptr, g13_ptr, perm_ptr, wt_ptr, tile_desc_ptr, tile_count_ptr,
      reinterpret_cast<uint4*>(inter_ptr), N13, H, topk, 0);

  const dim3 grid2((H + 63) / 64, max_tiles, 1);
  __half* w2_dst = combine ? y2_ptr : out_ptr;
  k_q4s_hmma_bn64<BM, 0, 1, MIN_BLOCKS><<<grid2, 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(inter_ptr),
      reinterpret_cast<const uint2*>(w2_ptr),
      s2_ptr, g2_ptr, perm_ptr, wt_ptr, tile_desc_ptr, tile_count_ptr,
      reinterpret_cast<uint4*>(w2_dst), H, I, topk, combine ? 0 : 1);

  if (combine) {
    const int H8 = H / 8;
    const int comb_th = pick_row_threads(H8);
    k_combine_from_sorted<<<T, comb_th, 0, stream>>>(
        reinterpret_cast<const uint4*>(y2_ptr), inv_perm_ptr,
        shared_u4, reinterpret_cast<uint4*>(out_ptr), T, topk, H8);
  }
}

template <int WK>
void launch_hmma_single_bm8(
    const __half* x_ptr,
    const uint8_t* w13_ptr,
    const uint8_t* s13_ptr,
    const float* g13_ptr,
    const uint8_t* w2_ptr,
    const uint8_t* s2_ptr,
    const float* g2_ptr,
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
    const uint4* shared_u4,
    int T,
    int H,
    int I,
    int N13,
    int S,
    int max_g,
    int topk,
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

  const dim3 grid13(I / 32, max_tiles, 1);
  k_q4s_hmma_bm8<1, 0, WK><<<grid13, 32 * 2 * WK, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_ptr),
      reinterpret_cast<const uint2*>(w13_ptr),
      s13_ptr, g13_ptr, perm_ptr, wt_ptr, tile_desc_ptr, tile_count_ptr,
      reinterpret_cast<uint4*>(inter_ptr), N13, H, topk, 0);

  const dim3 grid2(H / 32, max_tiles, 1);
  __half* w2_dst = combine ? y2_ptr : out_ptr;
  k_q4s_hmma_bm8<0, 1, WK><<<grid2, 32 * WK, 0, stream>>>(
      reinterpret_cast<const uint4*>(inter_ptr),
      reinterpret_cast<const uint2*>(w2_ptr),
      s2_ptr, g2_ptr, perm_ptr, wt_ptr, tile_desc_ptr, tile_count_ptr,
      reinterpret_cast<uint4*>(w2_dst), H, I, topk, combine ? 0 : 1);

  if (combine) {
    const int H8 = H / 8;
    const int comb_th = pick_row_threads(H8);
    k_combine_from_sorted<<<T, comb_th, 0, stream>>>(
        reinterpret_cast<const uint4*>(y2_ptr), inv_perm_ptr,
        shared_u4, reinterpret_cast<uint4*>(out_ptr), T, topk, H8);
  }
}

void launch_hmma_small_2b(
    const __half* x_ptr,
    const uint8_t* w13_ptr,
    const uint8_t* s13_ptr,
    const float* g13_ptr,
    const uint8_t* w2_ptr,
    const uint8_t* s2_ptr,
    const float* g2_ptr,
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
    const uint4* shared_u4,
    int T,
    int H,
    int I,
    int N13,
    int S,
    int max_g,
    int topk,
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
    k_q4s_hmma_bn64<16, 1, 0, 8><<<dim3(gx13, max_16, 1), 128, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_ptr), reinterpret_cast<const uint2*>(w13_ptr), s13_ptr,
        g13_ptr, perm_ptr, wt_ptr, tiles_16, counts2 + 0, reinterpret_cast<uint4*>(inter_ptr),
        N13, H, topk, 0);
  }
  k_q4s_hmma_bm8<1, 0, 4><<<dim3(gx13, max_8, 1), 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_ptr), reinterpret_cast<const uint2*>(w13_ptr), s13_ptr,
      g13_ptr, perm_ptr, wt_ptr, tiles_8, counts2 + 1, reinterpret_cast<uint4*>(inter_ptr),
      N13, H, topk, 0);

  __half* w2_dst = combine ? y2_ptr : out_ptr;
  const int scat = combine ? 0 : 1;
  if (max_16 > 0) {
    k_q4s_hmma_bn64<16, 0, 1, 8><<<dim3((H + 63) / 64, max_16, 1), 128, 0, stream>>>(
        reinterpret_cast<const uint4*>(inter_ptr), reinterpret_cast<const uint2*>(w2_ptr), s2_ptr,
        g2_ptr, perm_ptr, wt_ptr, tiles_16, counts2 + 0, reinterpret_cast<uint4*>(w2_dst),
        H, I, topk, scat);
  }
  k_q4s_hmma_bm8<0, 1, 4><<<dim3(H / 32, max_8, 1), 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(inter_ptr), reinterpret_cast<const uint2*>(w2_ptr), s2_ptr,
      g2_ptr, perm_ptr, wt_ptr, tiles_8, counts2 + 1, reinterpret_cast<uint4*>(w2_dst),
      H, I, topk, scat);

  if (combine) {
    const int H8 = H / 8;
    const int comb_th = pick_row_threads(H8);
    k_combine_from_sorted<<<T, comb_th, 0, stream>>>(
        reinterpret_cast<const uint4*>(y2_ptr), inv_perm_ptr,
        shared_u4, reinterpret_cast<uint4*>(out_ptr), T, topk, H8);
  }
}

void launch_hmma_exact_fit_multi(
    const __half* x_ptr,
    const uint8_t* w13_ptr,
    const uint8_t* s13_ptr,
    const float* g13_ptr,
    const uint8_t* w2_ptr,
    const uint8_t* s2_ptr,
    const float* g2_ptr,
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
    const uint4* shared_u4,
    int T,
    int H,
    int I,
    int N13,
    int S,
    int max_g,
    int topk,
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

  // W13 + fused stacked SwiGLU across all 3 exact-fit buckets
  const int gx13 = I / 32;
  if (max_64 > 0) {
    k_q4s_hmma_bn64<64, 1, 0, 5><<<dim3(gx13, max_64, 1), 128, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_ptr), reinterpret_cast<const uint2*>(w13_ptr), s13_ptr,
        g13_ptr, perm_ptr, wt_ptr, tiles_64, counts3 + 0, reinterpret_cast<uint4*>(inter_ptr),
        N13, H, topk, 0);
  }
  k_q4s_hmma_bn64<32, 1, 0, 6><<<dim3(gx13, max_32, 1), 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_ptr), reinterpret_cast<const uint2*>(w13_ptr), s13_ptr,
      g13_ptr, perm_ptr, wt_ptr, tiles_32, counts3 + 1, reinterpret_cast<uint4*>(inter_ptr),
      N13, H, topk, 0);
  k_q4s_hmma_bn64<16, 1, 0, 8><<<dim3(gx13, max_16, 1), 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_ptr), reinterpret_cast<const uint2*>(w13_ptr), s13_ptr,
      g13_ptr, perm_ptr, wt_ptr, tiles_16, counts3 + 2, reinterpret_cast<uint4*>(inter_ptr),
      N13, H, topk, 0);

  // W2 down projection across all 3 exact-fit buckets
  __half* w2_dst = combine ? y2_ptr : out_ptr;
  const int scat = combine ? 0 : 1;
  const int gx2 = (H + 63) / 64;
  if (max_64 > 0) {
    k_q4s_hmma_bn64<64, 0, 1, 5><<<dim3(gx2, max_64, 1), 128, 0, stream>>>(
        reinterpret_cast<const uint4*>(inter_ptr), reinterpret_cast<const uint2*>(w2_ptr), s2_ptr,
        g2_ptr, perm_ptr, wt_ptr, tiles_64, counts3 + 0, reinterpret_cast<uint4*>(w2_dst),
        H, I, topk, scat);
  }
  k_q4s_hmma_bn64<32, 0, 1, 6><<<dim3(gx2, max_32, 1), 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(inter_ptr), reinterpret_cast<const uint2*>(w2_ptr), s2_ptr,
      g2_ptr, perm_ptr, wt_ptr, tiles_32, counts3 + 1, reinterpret_cast<uint4*>(w2_dst),
      H, I, topk, scat);
  k_q4s_hmma_bn64<16, 0, 1, 8><<<dim3(gx2, max_16, 1), 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(inter_ptr), reinterpret_cast<const uint2*>(w2_ptr), s2_ptr,
      g2_ptr, perm_ptr, wt_ptr, tiles_16, counts3 + 2, reinterpret_cast<uint4*>(w2_dst),
      H, I, topk, scat);

  if (combine) {
    const int H8 = H / 8;
    const int comb_th = pick_row_threads(H8);
    k_combine_from_sorted<<<T, comb_th, 0, stream>>>(
        reinterpret_cast<const uint4*>(y2_ptr), inv_perm_ptr,
        shared_u4, reinterpret_cast<uint4*>(out_ptr), T, topk, H8);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Exported Python bindings
// ---------------------------------------------------------------------------

void q4s_nvfp4_qpn_dequant_expert(
    torch::Tensor w_qpn,
    torch::Tensor s_qpn,
    torch::Tensor g_t,
    int64_t expert_idx,
    torch::Tensor out,
    bool use_direct) {
  TORCH_CHECK(w_qpn.is_cuda() && w_qpn.is_contiguous() && w_qpn.scalar_type() == torch::kUInt8);
  TORCH_CHECK(s_qpn.is_cuda() && s_qpn.is_contiguous() && s_qpn.scalar_type() == torch::kUInt8);
  TORCH_CHECK(g_t.is_cuda() && g_t.is_contiguous() && g_t.scalar_type() == torch::kFloat32);
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kFloat16 &&
              out.dim() == 2);

  const int N = static_cast<int>(out.size(0));
  const int K = static_cast<int>(out.size(1));
  const int g_stride = (g_t.dim() == 2 && g_t.size(1) == 2) ? 2 : 1;
  const int E = static_cast<int>(g_t.numel()) / g_stride;
  TORCH_CHECK(expert_idx >= 0 && expert_idx < E, "expert_idx out of range");
  TORCH_CHECK(N % 32 == 0 && K % 16 == 0, "Expected N % 32 == 0 and K % 16 == 0");
  TORCH_CHECK(w_qpn.numel() == static_cast<int64_t>(E) * N * (K / 2), "w_qpn numel mismatch");
  TORCH_CHECK(s_qpn.numel() == static_cast<int64_t>(E) * N * (K / 16), "s_qpn numel mismatch");

  const at::cuda::CUDAGuard guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_q4s_qpn_dequant(
      w_qpn.data_ptr<uint8_t>(), s_qpn.data_ptr<uint8_t>(), g_t.data_ptr<float>(), g_stride,
      nullptr, static_cast<int>(expert_idx), 1,
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), N, K, use_direct, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void q4s_nvfp4_qpn_dequant_batch(
    torch::Tensor w_qpn,
    torch::Tensor s_qpn,
    torch::Tensor g_t,
    torch::Tensor expert_ids_dev,
    int64_t n_experts,
    torch::Tensor out_buf,
    bool use_direct) {
  TORCH_CHECK(w_qpn.is_cuda() && w_qpn.is_contiguous() && w_qpn.scalar_type() == torch::kUInt8);
  TORCH_CHECK(s_qpn.is_cuda() && s_qpn.is_contiguous() && s_qpn.scalar_type() == torch::kUInt8);
  TORCH_CHECK(g_t.is_cuda() && g_t.is_contiguous() && g_t.scalar_type() == torch::kFloat32);
  TORCH_CHECK(expert_ids_dev.is_cuda() && expert_ids_dev.is_contiguous() &&
              expert_ids_dev.scalar_type() == torch::kInt32);
  TORCH_CHECK(out_buf.is_cuda() && out_buf.is_contiguous() &&
              out_buf.scalar_type() == torch::kFloat16 && out_buf.dim() == 3);
  if (n_experts <= 0) return;

  const int N = static_cast<int>(out_buf.size(1));
  const int K = static_cast<int>(out_buf.size(2));
  const int g_stride = (g_t.dim() == 2 && g_t.size(1) == 2) ? 2 : 1;
  const int E = static_cast<int>(g_t.numel()) / g_stride;
  TORCH_CHECK(out_buf.size(0) >= n_experts && expert_ids_dev.numel() >= n_experts);
  TORCH_CHECK(N % 32 == 0 && K % 16 == 0, "Expected N % 32 == 0 and K % 16 == 0");
  TORCH_CHECK(w_qpn.numel() == static_cast<int64_t>(E) * N * (K / 2), "w_qpn numel mismatch");
  TORCH_CHECK(s_qpn.numel() == static_cast<int64_t>(E) * N * (K / 16), "s_qpn numel mismatch");

  const at::cuda::CUDAGuard guard(out_buf.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  launch_q4s_qpn_dequant(
      w_qpn.data_ptr<uint8_t>(), s_qpn.data_ptr<uint8_t>(), g_t.data_ptr<float>(), g_stride,
      expert_ids_dev.data_ptr<int32_t>(), 0, static_cast<int>(n_experts),
      reinterpret_cast<__half*>(out_buf.data_ptr<at::Half>()), N, K, use_direct, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void q4s_nvfp4_route_from_ids(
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

// Main Q4S EP=4 prefill/batch MoE runner.
// Modes:
//   0 (default): Optimal zero-sync HMMA.884 auto-dispatch for E_local=64, H=2048, I=512:
//                  T <= 128: single BM=8 (WK=4)
//                  T <= 384: 2-bucket (BM=16 + BM=8)
//                  T >  384: exact-fit 3-bucket (BM=64 + BM=32 + BM=16)
//   1:           Single-BM HMMA.884 BM=16
//   2:           Single-BM HMMA.884 BM=32
//   3:           Single-BM HMMA.884 BM=64
//   4:           Forced exact-fit 3-bucket HMMA.884 (BM=64 + BM=32 + BM=16)
//   5:           Dequant + FP16 cuBLAS TN GEMM two-phase (reference / ablation)
//   6:           Single-BM HMMA.884 BM=8 (WK=4)
//   7:           Forced 2-bucket HMMA.884 (BM=16 + BM=8)
void q4s_ep4_prefill_moe_forward(
    torch::Tensor x,
    torch::Tensor w13_qpn,
    torch::Tensor s13_qpn,
    torch::Tensor g13_t,
    torch::Tensor w2_qpn,
    torch::Tensor s2_qpn,
    torch::Tensor g2_t,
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
    int64_t topk,
    bool combine,
    int64_t mode,
    bool use_direct_dequant,
    c10::optional<torch::Tensor> shared_out = c10::nullopt) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat16 && x.dim() == 2);
  TORCH_CHECK(w13_qpn.is_cuda() && w13_qpn.is_contiguous() && w13_qpn.scalar_type() == torch::kUInt8);
  TORCH_CHECK(s13_qpn.is_cuda() && s13_qpn.is_contiguous() && s13_qpn.scalar_type() == torch::kUInt8);
  TORCH_CHECK(g13_t.is_cuda() && g13_t.is_contiguous() && g13_t.scalar_type() == torch::kFloat32);
  TORCH_CHECK(w2_qpn.is_cuda() && w2_qpn.is_contiguous() && w2_qpn.scalar_type() == torch::kUInt8);
  TORCH_CHECK(s2_qpn.is_cuda() && s2_qpn.is_contiguous() && s2_qpn.scalar_type() == torch::kUInt8);
  TORCH_CHECK(g2_t.is_cuda() && g2_t.is_contiguous() && g2_t.scalar_type() == torch::kFloat32);
  TORCH_CHECK(perm.is_cuda() && perm.is_contiguous() && perm.scalar_type() == torch::kInt32);
  TORCH_CHECK(gids.is_cuda() && gids.is_contiguous() && gids.scalar_type() == torch::kInt32);
  TORCH_CHECK(goff.is_cuda() && goff.is_contiguous() && goff.scalar_type() == torch::kInt32);
  TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.scalar_type() == torch::kFloat32);
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kFloat16);

  const int T = static_cast<int>(x.size(0));
  const int H = static_cast<int>(x.size(1));
  if (T == 0) return;

  const int E = static_cast<int>(g2_t.numel());
  TORCH_CHECK(g13_t.numel() == static_cast<int64_t>(E) * 2,
              "q4s_ep4_prefill: g13_t must have shape [E_local, 2]");
  const int N13 = static_cast<int>(w13_qpn.numel() / (static_cast<int64_t>(E) * (H / 2)));
  const int I = N13 / 2;
  const int S = T * static_cast<int>(topk);
  const int max_g = std::min(S, E);

  TORCH_CHECK(E > 0 && E <= MAX_E_LOCAL, "E out of range: ", E);
  TORCH_CHECK(topk > 0 && topk <= MAX_TOPK, "topk out of range: ", topk);
  TORCH_CHECK(H % 64 == 0 && I % 64 == 0 && N13 % 64 == 0,
              "Expected H % 64 == 0, I % 64 == 0, N13 % 64 == 0");

  const uint4* shared_u4 = nullptr;
  if (shared_out.has_value() && shared_out->defined() && shared_out->numel() > 0) {
    const auto& sh = *shared_out;
    TORCH_CHECK(sh.is_cuda() && sh.is_contiguous() && sh.scalar_type() == torch::kFloat16 &&
                    sh.dim() == 2 && sh.size(0) == T && sh.size(1) == H,
                "q4s_ep4_prefill: shared_out must be CUDA contiguous FP16 [T, H]");
    shared_u4 = reinterpret_cast<const uint4*>(sh.data_ptr<at::Half>());
  }

  const at::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const uint8_t* w13_ptr = w13_qpn.data_ptr<uint8_t>();
  const uint8_t* s13_ptr = s13_qpn.data_ptr<uint8_t>();
  const float* g13_ptr = g13_t.data_ptr<float>();
  const uint8_t* w2_ptr = w2_qpn.data_ptr<uint8_t>();
  const uint8_t* s2_ptr = s2_qpn.data_ptr<uint8_t>();
  const float* g2_ptr = g2_t.data_ptr<float>();
  const int32_t* perm_ptr = perm.data_ptr<int32_t>();
  const int32_t* gids_ptr = gids.data_ptr<int32_t>();
  const int32_t* goff_ptr = goff.data_ptr<int32_t>();
  const float* wt_ptr = weights.data_ptr<float>();

  if ((mode >= 0 && mode <= 4) || mode == 6 || mode == 7) {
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

    int eff_mode = static_cast<int>(mode);
    if (eff_mode == 0) {
      eff_mode = (T <= 128) ? 6 : ((T <= 384) ? 7 : 4);
    }

    if (eff_mode == 6) {
      const int need_tiles = std::min(S, S / 8 + max_g);
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4,
                  "tile_desc_buf too small for BM=8");
      launch_hmma_single_bm8<4>(
          x_h, w13_ptr, s13_ptr, g13_ptr, w2_ptr, s2_ptr, g2_ptr,
          perm_ptr, gids_ptr, goff_ptr, wt_ptr, inv_perm_ptr, tile_desc_ptr, tile_count_ptr,
          inter_h, y2_h, out_h, shared_u4, T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else if (eff_mode == 7) {
      const int need_tiles = std::min(S, S / 9 + 1) + max_g;
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4,
                  "tile_desc_buf too small for 2-bucket");
      launch_hmma_small_2b(
          x_h, w13_ptr, s13_ptr, g13_ptr, w2_ptr, s2_ptr, g2_ptr,
          perm_ptr, gids_ptr, goff_ptr, wt_ptr, inv_perm_ptr, tile_desc_ptr, tile_count_ptr,
          inter_h, y2_h, out_h, shared_u4, T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else if (eff_mode == 4) {
      const int need_tiles = std::min(S, S / 33 + 1) + 2 * max_g;
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4,
                  "tile_desc_buf too small for 3-bucket");
      launch_hmma_exact_fit_multi(
          x_h, w13_ptr, s13_ptr, g13_ptr, w2_ptr, s2_ptr, g2_ptr,
          perm_ptr, gids_ptr, goff_ptr, wt_ptr, inv_perm_ptr, tile_desc_ptr, tile_count_ptr,
          inter_h, y2_h, out_h, shared_u4, T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else if (eff_mode == 1) {
      const int need_tiles = std::min(S, S / 16 + max_g);
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4,
                  "tile_desc_buf too small for BM=16");
      launch_hmma_single_bn64<16, 8>(
          x_h, w13_ptr, s13_ptr, g13_ptr, w2_ptr, s2_ptr, g2_ptr,
          perm_ptr, gids_ptr, goff_ptr, wt_ptr, inv_perm_ptr, tile_desc_ptr, tile_count_ptr,
          inter_h, y2_h, out_h, shared_u4, T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else if (eff_mode == 2) {
      const int need_tiles = std::min(S, S / 32 + max_g);
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4,
                  "tile_desc_buf too small for BM=32");
      launch_hmma_single_bn64<32, 6>(
          x_h, w13_ptr, s13_ptr, g13_ptr, w2_ptr, s2_ptr, g2_ptr,
          perm_ptr, gids_ptr, goff_ptr, wt_ptr, inv_perm_ptr, tile_desc_ptr, tile_count_ptr,
          inter_h, y2_h, out_h, shared_u4, T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    } else {
      const int need_tiles = std::min(S, S / 64 + max_g);
      TORCH_CHECK(tile_desc_buf.numel() >= static_cast<int64_t>(need_tiles) * 4,
                  "tile_desc_buf too small for BM=64");
      launch_hmma_single_bn64<64, 5>(
          x_h, w13_ptr, s13_ptr, g13_ptr, w2_ptr, s2_ptr, g2_ptr,
          perm_ptr, gids_ptr, goff_ptr, wt_ptr, inv_perm_ptr, tile_desc_ptr, tile_count_ptr,
          inter_h, y2_h, out_h, shared_u4, T, H, I, N13, S, max_g, static_cast<int>(topk), combine, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  // Mode 5: Reference dequant + FP16 cuBLAS TN GEMM two-phase path (stacked SwiGLU).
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
      if (shared_u4 != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(
            out.data_ptr<at::Half>(), shared_u4, static_cast<size_t>(T) * H * sizeof(at::Half),
            cudaMemcpyDeviceToDevice, stream));
      } else {
        CUDA_CHECK(cudaMemsetAsync(
            out.data_ptr<at::Half>(), 0, static_cast<size_t>(T) * H * sizeof(at::Half), stream));
      }
    }
    return;
  }

  auto opts_f16 = x.options();
  auto opts_i32 = perm.options();
  torch::Tensor x_sorted = torch::empty({n_local, H}, opts_f16);
  torch::Tensor y13_sorted = torch::empty({n_local, N13}, opts_f16);
  torch::Tensor inter_sorted = torch::empty({n_local, I}, opts_f16);
  torch::Tensor y2_sorted = torch::empty({n_local, H}, opts_f16);
  torch::Tensor inv_perm;
  int32_t* inv_perm_ptr = nullptr;
  if (combine) {
    inv_perm = torch::empty({S}, opts_i32);
    inv_perm_ptr = inv_perm.data_ptr<int32_t>();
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
    launch_q4s_qpn_dequant(
        w13_ptr, s13_ptr, g13_ptr, 2, nullptr, act_e[g], 1, wb0, N13, H,
        use_direct_dequant, stream);
    cublas_tn_gemm_f16(
        handle, x_sorted_h + static_cast<size_t>(act_off[g]) * H, wb0,
        y13_h + static_cast<size_t>(act_off[g]) * N13, act_m[g], N13, H);
  }

  k_swiglu_stacked_sorted<<<n_local, swiglu_th, 0, stream>>>(
      reinterpret_cast<const uint4*>(y13_h), wt_ptr, perm_ptr,
      reinterpret_cast<uint4*>(inter_h), n_local, I8);

  for (int g = 0; g < n_act; ++g) {
    launch_q4s_qpn_dequant(
        w2_ptr, s2_ptr, g2_ptr, 1, nullptr, act_e[g], 1, wb0, H, I,
        use_direct_dequant, stream);
    cublas_tn_gemm_f16(
        handle, inter_h + static_cast<size_t>(act_off[g]) * I, wb0,
        y2_h + static_cast<size_t>(act_off[g]) * H, act_m[g], H, I);
  }

  if (combine) {
    k_combine_from_sorted<<<T, gather_th, 0, stream>>>(
        reinterpret_cast<const uint4*>(y2_h), inv_perm_ptr,
        shared_u4, reinterpret_cast<uint4*>(out.data_ptr<at::Half>()), T, static_cast<int>(topk), H8);
  } else {
    k_scatter_rows<<<n_local, gather_th, 0, stream>>>(
        reinterpret_cast<const uint4*>(y2_h), perm_ptr,
        reinterpret_cast<uint4*>(out.data_ptr<at::Half>()), n_local, H8);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("q4s_nvfp4_qpn_dequant_expert", &q4s_nvfp4_qpn_dequant_expert,
        "Bit-exact Volta sm_70 QPN NVFP4 -> FP16 [N, K] dequantization (single expert)");
  m.def("q4s_nvfp4_qpn_dequant_batch", &q4s_nvfp4_qpn_dequant_batch,
        "Bit-exact Volta sm_70 QPN NVFP4 -> FP16 [B, N, K] batched dequantization");
  m.def("q4s_nvfp4_route_from_ids", &q4s_nvfp4_route_from_ids,
        "Fast CUDA EP=4 routing (ids -> perm, gids, goff) for prefill MoE");
  m.def("q4s_ep4_prefill_moe_forward", &q4s_ep4_prefill_moe_forward,
        "Exact native NVFP4 prefill/batch MoE: fused Volta HMMA.884 + stacked SwiGLU + combine (zero sync)",
        py::arg("x"), py::arg("w13_qpn"), py::arg("s13_qpn"), py::arg("g13_t"),
        py::arg("w2_qpn"), py::arg("s2_qpn"), py::arg("g2_t"),
        py::arg("perm"), py::arg("gids"), py::arg("goff"), py::arg("weights"),
        py::arg("w_buf0"), py::arg("tile_desc_buf"), py::arg("tile_count_buf"),
        py::arg("inter_scratch"), py::arg("y2_scratch"), py::arg("inv_perm_scratch"),
        py::arg("out"), py::arg("topk"), py::arg("combine"), py::arg("mode"),
        py::arg("use_direct_dequant"), py::arg("shared_out") = c10::nullopt);
}
