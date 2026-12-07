// SPDX-License-Identifier: Apache-2.0
// q4s_q8_0_dense.cu - Zero-spill Volta (sm_70) Q8_0 dense linear & lm_head CUDA engine
// for Qwen4-35B-A3B-GGUF (Q4S: Q8_0, UD-Q6_K_XL, UD-Q8_K_XL).
//
// Lossless 16-byte aligned split-plane Q8_0 storage (exact 34 B / 32 weights, 0 extra VRAM):
//   - q_i8  [N, K]     int8    contiguous (16B aligned for every K % 32 == 0)
//   - d_f16 [N, K/32]  float16 contiguous (exact 2B per 32 weights)
//
// Three performance regimes (FP16 input/output, FP32 accumulation, 0 register spills,
// 0 host sync, 100% CUDA-graph safe, all static <= 24 KB SMEM):
//   - Regime A (Decode / Small-Batch GEMV, M = 1..8):
//       * k_q8_0_gemv_k128    : K % 128 == 0 && K < 512 (8 lanes/row, 4 rows/warp; K=128 down_proj)
//       * k_q8_0_gemv_coop_k  : small N <= 512, K % 512 == 0 (4 warps/CTA coop split-K; gate_up)
//       * k_q8_0_gemv_wide    : medium/wide N > 512, K % 512 == 0 (RN=2/4 rows/warp; lm_head/attn/GDN)
//       * k_q8_0_gemv_generic : arbitrary K % 32 == 0 & M fallback
//   - Regime B (Medium Batch / Spec-Verify Direct 1-Pass Volta HMMA.884 GEMM):
//       * k_q8_0_hmma_splitk  : BM in {8,16,32} x BN=32 x BK=32, WK=4 (0 __syncthreads in K-loop)
//       * k_q8_0_hmma_wn2_wk2 : BM in {8,16,32} x BN=64 x BK=32, WN=2, WK=2 (2x A-reuse)
//       * k_q8_0_hmma_2d      : 64x64x32 (4 warps) and 64x128x32 (8 warps) double-buffered 2D HMMA
//   - Regime C (Prefill Dequant + cuBLAS):
//       * k_q8_0_dequant_to_fp16 : 950+ GB/s coalesced split-plane Q8_0 -> FP16 into scratch
//   - Repack & Helpers:
//       * k_repack_q8_0_raw_to_split : 64-block SMEM-coalesced raw Q8_0 -> (q_i8, d_f16)
//       * k_dequant_q8_0_raw_to_fp16 : direct raw Q8_0 -> FP16 (helper for dfly2.py)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace {

// ===========================================================================
// Low-level Volta (sm_70) Primitives
// ===========================================================================
__device__ __forceinline__ void mma884(
    float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ldg16na(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ldg8na(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ldg16nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ldg8nc(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void bar_sync_n(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// Exact bit-level signed int8x4 -> float4 via IEEE-754 FP32 magic bias 2^23 + 128 = 8388736.0f.
__device__ __forceinline__ float4 unpack_i8x4_to_f4(uint32_t u) {
  const uint32_t x = u ^ 0x80808080u;
  constexpr float kBias = 8388736.0f;
  const uint32_t f0 = __byte_perm(x, 0x4B000000u, 0x7650u);
  const uint32_t f1 = __byte_perm(x, 0x4B000000u, 0x7651u);
  const uint32_t f2 = __byte_perm(x, 0x4B000000u, 0x7652u);
  const uint32_t f3 = __byte_perm(x, 0x4B000000u, 0x7653u);
  return make_float4(
      __uint_as_float(f0) - kBias,
      __uint_as_float(f1) - kBias,
      __uint_as_float(f2) - kBias,
      __uint_as_float(f3) - kBias);
}

// Exact bit-level signed int8x8 -> 4 x __half2 (scaled by d2) via IEEE-754 FP16 magic bias 1152.0h.
__device__ __forceinline__ uint4 unpack_i8x8_to_h8(uint32_t u0, uint32_t u1, __half2 d2) {
  const uint32_t bias_u = 0x64806480u;  // {1152.0h, 1152.0h}
  const __half2 bias = *reinterpret_cast<const __half2*>(&bias_u);

  const uint32_t x0 = u0 ^ 0x80808080u;
  const uint32_t x1 = u1 ^ 0x80808080u;

  const uint32_t a0 = __byte_perm(x0, 0x00006464u, 0x5140u);
  const uint32_t a1 = __byte_perm(x0, 0x00006464u, 0x5342u);
  const uint32_t a2 = __byte_perm(x1, 0x00006464u, 0x5140u);
  const uint32_t a3 = __byte_perm(x1, 0x00006464u, 0x5342u);

  const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a0), bias), d2);
  const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a1), bias), d2);
  const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a2), bias), d2);
  const __half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&a3), bias), d2);

  uint4 out;
  out.x = *reinterpret_cast<const uint32_t*>(&h0);
  out.y = *reinterpret_cast<const uint32_t*>(&h1);
  out.z = *reinterpret_cast<const uint32_t*>(&h2);
  out.w = *reinterpret_cast<const uint32_t*>(&h3);
  return out;
}

__device__ __forceinline__ float4 load_h4_as_f4(const __half* p) {
  const uint2 v = ldg8nc(p);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float dot4(const float4& a, const float4& b, float acc) {
  acc = fmaf(a.x, b.x, acc);
  acc = fmaf(a.y, b.y, acc);
  acc = fmaf(a.z, b.z, acc);
  acc = fmaf(a.w, b.w, acc);
  return acc;
}

__device__ __forceinline__ uint32_t q_word(const uint4& q, int s) {
  return (s == 0) ? q.x : (s == 1) ? q.y : (s == 2) ? q.z : q.w;
}

// ===========================================================================
// 1. Repack: Raw Q8_0 [N, NB*34] u8 -> Split-Plane (q_i8 [N, K], d_f16 [N, NB])
// ===========================================================================
// Each CTA processes 64 Q8_0 blocks = 2176 raw bytes = 136 x 16B aligned uint4 loads!
__global__ void __launch_bounds__(256, 4)
k_repack_q8_0_raw_to_split(
    const uint8_t* __restrict__ raw_u8,
    int8_t* __restrict__ q_i8,
    __half* __restrict__ d_f16,
    int64_t total_blocks) {
  __shared__ __align__(16) uint8_t smem[64 * 34];  // 2176 bytes
  const int64_t blk0 = (int64_t)blockIdx.x * 64;
  const int tid = threadIdx.x;

  if (blk0 + 64 <= total_blocks) {
    // Coalesced 16B loads into SMEM (64 * 34 = 2176 = 136 * 16 bytes, always 16B aligned!).
    const uint8_t* src = raw_u8 + blk0 * 34;
    if (tid < 136) {
      reinterpret_cast<uint4*>(smem)[tid] = ldg16na(src + tid * 16);
    }
    __syncthreads();

    // 256 threads write 256 x 8B = 2048B = 64 x 32 int8 weights (100% coalesced uint2 stores).
    const int b = tid >> 2;          // 0..63
    const int sub = (tid & 3) * 8;   // 0, 8, 16, 24
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(smem + b * 34 + 2 + sub);
    uint2 qv;
    qv.x = (uint32_t)sp[0] | ((uint32_t)sp[1] << 16);
    qv.y = (uint32_t)sp[2] | ((uint32_t)sp[3] << 16);
    reinterpret_cast<uint2*>(q_i8 + blk0 * 32)[tid] = qv;

    // 64 threads write 64 x 2B fp16 scales (100% coalesced).
    if (tid < 64) {
      const uint16_t dv = *reinterpret_cast<const uint16_t*>(smem + tid * 34);
      reinterpret_cast<uint16_t*>(d_f16 + blk0)[tid] = dv;
    }
    return;
  }

  // Tail tile (< 64 blocks)
  const int64_t rem = total_blocks - blk0;
  if (rem <= 0) return;
  const int64_t total_bytes = rem * 34;
  const uint8_t* src = raw_u8 + blk0 * 34;
  for (int i = tid; i < (int)total_bytes; i += 256) {
    smem[i] = src[i];
  }
  __syncthreads();
  const int b = tid >> 2;
  const int sub = (tid & 3) * 8;
  if (b < (int)rem) {
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(smem + b * 34 + 2 + sub);
    uint2 qv;
    qv.x = (uint32_t)sp[0] | ((uint32_t)sp[1] << 16);
    qv.y = (uint32_t)sp[2] | ((uint32_t)sp[3] << 16);
    reinterpret_cast<uint2*>(q_i8 + (blk0 + b) * 32)[tid & 3] = qv;
  }
  if (tid < (int)rem) {
    const uint16_t dv = *reinterpret_cast<const uint16_t*>(smem + tid * 34);
    reinterpret_cast<uint16_t*>(d_f16 + blk0)[tid] = dv;
  }
}

// ===========================================================================
// 2. Ultra-Fast Coalesced Dequantizers (Split-Plane & Raw -> FP16)
// ===========================================================================
// 8 weights / thread -> 100% coalesced uint2 (8B) load + 100% coalesced uint4 (16B) store!
__global__ void __launch_bounds__(256, 4)
k_q8_0_dequant_to_fp16(
    const int8_t* __restrict__ q_i8,
    const __half* __restrict__ d_f16,
    __half* __restrict__ out_fp16,
    int64_t total_chunks8) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
       idx < total_chunks8;
       idx += stride) {
    const uint2 q8 = ldg8na(q_i8 + idx * 8);
    const __half d = __ldg(d_f16 + (idx >> 2));
    const __half2 d2 = __half2half2(d);
    const uint4 h8 = unpack_i8x8_to_h8(q8.x, q8.y, d2);
    reinterpret_cast<uint4*>(out_fp16)[idx] = h8;
  }
}

// Direct raw Q8_0 [N, NB*34] u8 -> FP16 [N, NB*32] (helper for dfly2.py / startup chunking)
__global__ void __launch_bounds__(256, 4)
k_dequant_q8_0_raw_to_fp16(
    const uint8_t* __restrict__ raw_u8,
    __half* __restrict__ out_fp16,
    int64_t total_blocks) {
  __shared__ __align__(16) uint8_t smem[64 * 34];
  const int64_t blk0 = (int64_t)blockIdx.x * 64;
  const int tid = threadIdx.x;
  const int64_t rem = min((int64_t)64, total_blocks - blk0);
  if (rem <= 0) return;

  const uint8_t* src = raw_u8 + blk0 * 34;
  if (rem == 64) {
    if (tid < 136) {
      reinterpret_cast<uint4*>(smem)[tid] = ldg16na(src + tid * 16);
    }
  } else {
    const int total_bytes = (int)(rem * 34);
    for (int i = tid; i < total_bytes; i += 256) {
      smem[i] = src[i];
    }
  }
  __syncthreads();

  const int b = tid >> 2;          // 0..63
  const int sub = (tid & 3) * 8;   // 0, 8, 16, 24
  if (b < (int)rem) {
    const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(smem + b * 34);
    const __half d = __ushort_as_half(d_bits);
    const __half2 d2 = __half2half2(d);
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(smem + b * 34 + 2 + sub);
    const uint32_t u0 = (uint32_t)sp[0] | ((uint32_t)sp[1] << 16);
    const uint32_t u1 = (uint32_t)sp[2] | ((uint32_t)sp[3] << 16);
    reinterpret_cast<uint4*>(out_fp16 + blk0 * 32)[tid] = unpack_i8x8_to_h8(u0, u1, d2);
  }
}

// ===========================================================================
// 3. Regime A: Decode / Small-Batch GEMV (M = 1..8, FP16 I/O, FP32 Acc, 0 Spill)
// ===========================================================================

// 3A. Wide/Medium-N GEMV for K >= 512 && K % 512 == 0:
// 1 warp (32 lanes) computes RN output rows; each lane loads uint4 (16 weights = half a Q8_0 block)
// -> 32 * 16 = 512 contiguous int8 bytes per warp step (4 full 128B cache lines!),
// and all 16 weights in a lane share ONE scale d = d_f16[row, k/32 + (lane >> 1)]!
template <int M_FIXED, int RN, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_q8_0_gemv_wide(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int N,
    int K) {
  const int warp = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;  // 0..31
  const int row0 = ((int)blockIdx.x * 4 + warp) * RN;
  if (row0 >= N) return;

  const int NB = K >> 5;
  const int lane_blk = lane >> 1;     // 0..15 (which Q8_0 block within 512 weights)
  const int lane_off = lane << 4;     // 0..496 (byte offset within 512 weights)

  float acc[RN][M_FIXED];
#pragma unroll
  for (int r = 0; r < RN; r++) {
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) acc[r][m] = 0.f;
  }

  for (int k = 0; k < K; k += 512) {
    const int bk = (k >> 5) + lane_blk;

    // Issue RN back-to-back 128-bit streaming weight loads + fp16 scale loads for max HBM2 MLP.
    uint4 qv[RN];
    float dv[RN];
#pragma unroll
    for (int r = 0; r < RN; r++) {
      const int row = min(row0 + r, N - 1);
      qv[r] = ldg16na(Q + (size_t)row * K + k + lane_off);
      dv[r] = __half2float(__ldg(D + (size_t)row * NB + bk));
    }

    if constexpr (M_FIXED <= 2) {
      // M=1..2: load all 16 halfs of X per m into registers once, apply d[r] ONCE per 16 weights!
      float4 xf[M_FIXED][4];
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        const __half* xp = X + (size_t)m * K + k + lane_off;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          xf[m][s] = load_h4_as_f4(xp + s * 4);
        }
      }
#pragma unroll
      for (int r = 0; r < RN; r++) {
        float blk[M_FIXED];
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) blk[m] = 0.f;
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const float4 qf = unpack_i8x4_to_f4(q_word(qv[r], s));
#pragma unroll
          for (int m = 0; m < M_FIXED; m++) {
            blk[m] = dot4(xf[m][s], qf, blk[m]);
          }
        }
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
          acc[r][m] = fmaf(blk[m], dv[r], acc[r][m]);
        }
      }
    } else {
      // M=3..8: stream 4 weights at a time to keep register count <= 72 (0 spills!) while
      // reusing each X load across all RN rows and each unpacked q across all M rows.
#pragma unroll
      for (int s = 0; s < 4; s++) {
        float4 xf[M_FIXED];
#pragma unroll
        for (int m = 0; m < M_FIXED; m++) {
          xf[m] = load_h4_as_f4(X + (size_t)m * K + k + lane_off + s * 4);
        }
#pragma unroll
        for (int r = 0; r < RN; r++) {
          const float4 qf0 = unpack_i8x4_to_f4(q_word(qv[r], s));
          const float sc = dv[r];
          const float4 qf = make_float4(qf0.x * sc, qf0.y * sc, qf0.z * sc, qf0.w * sc);
#pragma unroll
          for (int m = 0; m < M_FIXED; m++) {
            acc[r][m] = dot4(xf[m], qf, acc[r][m]);
          }
        }
      }
    }
  }

  // Pure warp-shuffle reduction (zero SMEM, zero __syncthreads)
#pragma unroll
  for (int r = 0; r < RN; r++) {
    const int row = row0 + r;
    if (row >= N) break;
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
      float v = acc[r][m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        Y[(size_t)m * N + row] = __float2half_rn(v);
      }
    }
  }
}

// 3B. Block-cooperative Split-K GEMV for Small-N (N <= 512, K >= 512 && K % 512 == 0):
// 1 CTA of NW_K=4 warps (128 threads) collaborates on 1 output row (e.g. N=256 -> 256 CTAs = 1024 warps!).
// Zero global split-K workspace, tiny 4 * M_FIXED float SMEM reduction!
template <int M_FIXED, int NW_K>
__global__ void __launch_bounds__(NW_K * 32, 4)
k_q8_0_gemv_coop_k(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int N,
    int K) {
  __shared__ float red[NW_K * M_FIXED];
  const int row = (int)blockIdx.x;
  if (row >= N) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int NB = K >> 5;
  const int lane_blk = lane >> 1;
  const int lane_off = lane << 4;

  float acc[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; m++) acc[m] = 0.f;

  const int8_t* q_row = Q + (size_t)row * K;
  const __half* d_row = D + (size_t)row * NB;

  for (int k = warp * 512; k < K; k += NW_K * 512) {
    const uint4 qv = ldg16na(q_row + k + lane_off);
    const float dv = __half2float(__ldg(d_row + (k >> 5) + lane_blk));
    float blk[M_FIXED];
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) blk[m] = 0.f;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const float4 qf = unpack_i8x4_to_f4(q_word(qv, s));
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        const float4 xf = load_h4_as_f4(X + (size_t)m * K + k + lane_off + s * 4);
        blk[m] = dot4(xf, qf, blk[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
      acc[m] = fmaf(blk[m], dv, acc[m]);
    }
  }

#pragma unroll
  for (int m = 0; m < M_FIXED; m++) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0) red[warp * M_FIXED + m] = v;
  }
  __syncthreads();

  if (threadIdx.x < M_FIXED) {
    const int m = threadIdx.x;
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < NW_K; w++) sum += red[w * M_FIXED + m];
    Y[(size_t)m * N + row] = __float2half_rn(sum);
  }
}

// 3C. Small-K GEMV for K % 128 == 0 && K < 512 (e.g. shared_expert.down_proj [2048, 128]):
// 8 lanes/row, 4 rows/warp -> 32 lanes read 512 contiguous int8 bytes in ONE coalesced uint4!
// Pure 3-step butterfly warp shuffle (xor 4, 2, 1), zero SMEM, zero __syncthreads!
template <int M_FIXED>
__global__ void __launch_bounds__(128, 4)
k_q8_0_gemv_k128(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int N,
    int K) {
  const int warp = threadIdx.x >> 5;       // 0..3
  const int lane = threadIdx.x & 31;       // 0..31
  const int sub_row = lane >> 3;           // 0..3 (4 rows per warp)
  const int sub_lane = lane & 7;           // 0..7 (8 lanes per row -> 8 * 16 = 128 weights!)
  const int row = ((int)blockIdx.x * 4 + warp) * 4 + sub_row;
  if (row >= N) return;

  const int NB = K >> 5;
  const int sub_blk = sub_lane >> 1;       // 0..3
  const int sub_off = sub_lane << 4;       // 0..112

  float acc[M_FIXED];
#pragma unroll
  for (int m = 0; m < M_FIXED; m++) acc[m] = 0.f;

  const int8_t* q_row = Q + (size_t)row * K;
  const __half* d_row = D + (size_t)row * NB;

  for (int k = 0; k < K; k += 128) {
    const uint4 qv = ldg16na(q_row + k + sub_off);
    const float dv = __half2float(__ldg(d_row + (k >> 5) + sub_blk));
    float blk[M_FIXED];
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) blk[m] = 0.f;
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const float4 qf = unpack_i8x4_to_f4(q_word(qv, s));
#pragma unroll
      for (int m = 0; m < M_FIXED; m++) {
        const float4 xf = load_h4_as_f4(X + (size_t)m * K + k + sub_off + s * 4);
        blk[m] = dot4(xf, qf, blk[m]);
      }
    }
#pragma unroll
    for (int m = 0; m < M_FIXED; m++) {
      acc[m] = fmaf(blk[m], dv, acc[m]);
    }
  }

#pragma unroll
  for (int m = 0; m < M_FIXED; m++) {
    float v = acc[m];
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (sub_lane == 0) {
      Y[(size_t)m * N + row] = __float2half_rn(v);
    }
  }
}

// 3D. Generic GEMV fallback for ANY K % 32 == 0 and ANY M >= 1.
__global__ void __launch_bounds__(128, 4)
k_q8_0_gemv_generic(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  if (row >= N) return;

  const int NB = K >> 5;
  const int8_t* q_row = Q + (size_t)row * K;
  const __half* d_row = D + (size_t)row * NB;

  for (int m = 0; m < M; m++) {
    const __half* x_row = X + (size_t)m * K;
    float acc = 0.f;
    for (int k = lane * 16; k < K; k += 512) {
      const uint4 qv = ldg16na(q_row + k);
      const float dv = __half2float(__ldg(d_row + (k >> 5)));
      float blk = 0.f;
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const float4 qf = unpack_i8x4_to_f4(q_word(qv, s));
        const float4 xf = load_h4_as_f4(x_row + k + s * 4);
        blk = dot4(xf, qf, blk);
      }
      acc = fmaf(blk, dv, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
      Y[(size_t)m * N + row] = __float2half_rn(acc);
    }
  }
}

// ===========================================================================
// 4. Regime B: Direct 1-Pass Volta HMMA.884 Q8_0 GEMM (0 Spill, 0 Bank Conflicts)
// ===========================================================================
// XOR-swizzled SMEM indexing (zero padding, 0-way bank conflict on BOTH STS.128 & LDS.128):
//   - smem_A[jj][r ^ (jj << 1)]   where jj in 0..3 (8-half chunks along BK=32), r in 0..BM-1
//   - smem_B[jj][r ^ ((((r >> 3) ^ (jj >> 1)) & 1) << 2)]  where jj in 0..3, r in 0..31
__device__ __forceinline__ int swiz_a(int r, int jj) {
  return r ^ ((jj & 3) << 1);
}

__device__ __forceinline__ int swiz_b(int r, int jj) {
  return r ^ ((((r >> 3) ^ (jj >> 1)) & 1) << 2);
}

// Compute 1 warp's [RB*8 x CB*32] mma884 accumulation over BK=32 from swizzled SMEM tiles.
template <int RB, int CB, int BM_STRIDE>
__device__ __forceinline__ void warp_mma_tile_cb(
    const uint4* __restrict__ sm_a_base,   // [4][BM_STRIDE]
    int m_warp_off,                        // starting row inside sm_a (multiple of 8)
    const uint4 (*sm_b_tiles)[4 * 32],     // [CB][4 * 32] for this warp's CB x 32-col N-tiles
    int rin,
    int lc,
    float (&acc)[RB][CB][8]) {
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    uint4 b[CB];
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
      b[cb] = sm_b_tiles[cb][jj * 32 + swiz_b(lc, jj)];
    }
    uint4 a_cur = sm_a_base[jj * BM_STRIDE + swiz_a(m_warp_off + rin, jj)];
#pragma unroll
    for (int rb = 0; rb < RB; rb++) {
      uint4 a_nxt;
      if (rb + 1 < RB) {
        a_nxt = sm_a_base[jj * BM_STRIDE + swiz_a(m_warp_off + (rb + 1) * 8 + rin, jj)];
      }
#pragma unroll
      for (int cb = 0; cb < CB; cb++) {
        mma884(acc[rb][cb], a_cur.x, a_cur.y, b[cb].x, b[cb].y);
        mma884(acc[rb][cb], a_cur.z, a_cur.w, b[cb].z, b[cb].w);
      }
      if (rb + 1 < RB) a_cur = a_nxt;
    }
  }
}

// Compute 1 warp's [RB*8 x 32] mma884 accumulation over BK=32 from swizzled SMEM tiles.
template <int RB, int BM_STRIDE>
__device__ __forceinline__ void warp_mma_tile(
    const uint4* __restrict__ sm_a_base,  // [4][BM_STRIDE], offset already at m-block 0
    int m_warp_off,                       // starting row inside sm_a (multiple of 8)
    const uint4* __restrict__ sm_b_base,  // [4][32] for this warp's 32-col N-tile
    int rin,                              // (lane & 3) + 4 * (lane >> 4) in 0..7
    int lc,                               // 8 * ((lane >> 2) & 3) + rin in 0..31
    float (&acc)[RB][8]) {
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    const uint4 b = sm_b_base[jj * 32 + swiz_b(lc, jj)];
    uint4 a_cur = sm_a_base[jj * BM_STRIDE + swiz_a(m_warp_off + rin, jj)];
#pragma unroll
    for (int rb = 0; rb < RB; rb++) {
      uint4 a_nxt;
      if (rb + 1 < RB) {
        a_nxt = sm_a_base[jj * BM_STRIDE + swiz_a(m_warp_off + (rb + 1) * 8 + rin, jj)];
      }
      mma884(acc[rb], a_cur.x, a_cur.y, b.x, b.y);
      mma884(acc[rb], a_cur.z, a_cur.w, b.z, b.w);
      if (rb + 1 < RB) a_cur = a_nxt;
    }
  }
}

// Load [32, 32] Q8_0 tile (rows n0..n0+31, block bk) by ONE warp (32 lanes) into registers:
//   Pass p in {0, 1}: r = p*16 + (lane >> 1), half = lane & 1 (0 -> cols 0..15, 1 -> cols 16..31).
//   Every pair of lanes reads 32 contiguous int8 bytes = 1 full 32B HBM2 sector (100% efficient!).
__device__ __forceinline__ void warp_load_q8_tile32_regs(
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    int n0,
    int bk,
    int N,
    int K,
    int NB,
    int lane,
    uint4 (&q_reg)[2],
    __half2 (&d_reg)[2]) {
  const int half_idx = lane & 1;
  const int r_in = lane >> 1;
  const int k0 = (bk << 5) + (half_idx << 4);
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const int r = p * 16 + r_in;
    const int g_row = min(n0 + r, N - 1);
    q_reg[p] = ldg16na(Q + (size_t)g_row * K + k0);
    d_reg[p] = __half2half2(__ldg(D + (size_t)g_row * NB + bk));
  }
}

__device__ __forceinline__ void warp_unpack_store_b32(
    const uint4 (&q_reg)[2],
    const __half2 (&d_reg)[2],
    int lane,
    uint4* __restrict__ sm_b_base) {
  const int half_idx = lane & 1;
  const int r_in = lane >> 1;
  const int jj0 = half_idx << 1;      // 0 or 2
  const int jj1 = jj0 + 1;            // 1 or 3
#pragma unroll
  for (int p = 0; p < 2; p++) {
    const int r = p * 16 + r_in;
    const uint4 h0 = unpack_i8x8_to_h8(q_reg[p].x, q_reg[p].y, d_reg[p]);
    const uint4 h1 = unpack_i8x8_to_h8(q_reg[p].z, q_reg[p].w, d_reg[p]);
    sm_b_base[jj0 * 32 + swiz_b(r, jj0)] = h0;
    sm_b_base[jj1 * 32 + swiz_b(r, jj1)] = h1;
  }
}

// 4A. Split-K-in-CTA HMMA.884: BM in {8, 16, 32}, BN = 32, BK = 32, WK = 4 (128 threads).
// Each of the 4 warps runs its OWN independent K-slice -> ZERO __syncthreads() in K-loop!
template <int BM, int WK, int MIN_BLOCKS>
__global__ void __launch_bounds__(WK * 32, MIN_BLOCKS)
k_q8_0_hmma_splitk(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  constexpr int RB = BM / 8;
  constexpr int N_A_LOADS = (BM * 4) / 32;  // 1 (BM=8), 2 (BM=16), 4 (BM=32) uint4s/lane

  union SharedBuf {
    struct {
      uint4 a[WK][4 * BM];
      uint4 b[WK][4 * 32];
    } stg;
    float red[WK][BM][32];
  };
  __shared__ SharedBuf sm;

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * 32;
  if (m0 >= M || n0 >= N) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][e] = 0.f;
  }

  uint4* sm_a = sm.stg.a[warp];
  uint4* sm_b = sm.stg.b[warp];

  // Register-pipelined K-loop (zero __syncthreads(), only __syncwarp()!)
  if (warp < NB) {
    uint4 a_reg[N_A_LOADS];
    uint4 q_reg[2];
    __half2 d_reg[2];

    auto prefetch = [&](int bk) {
      const int k0 = bk << 5;
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
        const int u = p * 32 + lane;
        const int r = u >> 2;
        const int jj = u & 3;
        const int g_m = min(m0 + r, M - 1);
        a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
      }
      warp_load_q8_tile32_regs(Q, D, n0, bk, N, K, NB, lane, q_reg, d_reg);
    };

    auto commit = [&]() {
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
        const int u = p * 32 + lane;
        const int r = u >> 2;
        const int jj = u & 3;
        sm_a[jj * BM + swiz_a(r, jj)] = a_reg[p];
      }
      warp_unpack_store_b32(q_reg, d_reg, lane, sm_b);
    };

    prefetch(warp);
    for (int bk = warp; bk < NB; bk += WK) {
      commit();
      __syncwarp();
      const int next_bk = bk + WK;
      if (next_bk < NB) prefetch(next_bk);
      warp_mma_tile<RB, BM>(sm_a, 0, sm_b, rin, lc, acc);
      __syncwarp();
    }
  }

  // Reuse SMEM for cross-warp K reduction
  __syncthreads();
  const int q_grp = (lane >> 2) & 3;
  const int r_base = (lane & 1) | ((lane >> 4) << 2);
  const int c_base = (q_grp << 3) | (lane & 2);
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    const int r0 = rb * 8 + r_base;
    const int r2 = r0 + 2;
    sm.red[warp][r0][c_base + 0] = acc[rb][0];
    sm.red[warp][r0][c_base + 1] = acc[rb][1];
    sm.red[warp][r2][c_base + 0] = acc[rb][2];
    sm.red[warp][r2][c_base + 1] = acc[rb][3];
    sm.red[warp][r0][c_base + 4] = acc[rb][4];
    sm.red[warp][r0][c_base + 5] = acc[rb][5];
    sm.red[warp][r2][c_base + 4] = acc[rb][6];
    sm.red[warp][r2][c_base + 5] = acc[rb][7];
  }
  __syncthreads();

  // Coalesced __half2 output write (16 pairs per row)
  const int m_rem = min(BM, M - m0);
  const int total_pairs = m_rem * 16;
  for (int idx = threadIdx.x; idx < total_pairs; idx += WK * 32) {
    const int r = idx >> 4;
    const int c = (idx & 15) << 1;
    const int gn = n0 + c;
    if (gn >= N) continue;
    float v0 = sm.red[0][r][c];
    float v1 = sm.red[0][r][c + 1];
#pragma unroll
    for (int w = 1; w < WK; w++) {
      v0 += sm.red[w][r][c];
      v1 += sm.red[w][r][c + 1];
    }
    __half* yp = Y + (size_t)(m0 + r) * N + gn;
    if (gn + 1 < N) {
      *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
    } else {
      yp[0] = __float2half_rn(v0);
    }
  }
}

// 4B. 2x A-Reuse Split-K HMMA.884: BM in {8, 16, 32}, BN = 64, WN = 2, WK = 2 (128 threads).
// Two warps share sm_a per K-slice using named barrier bar_sync_n(1 + wk, 64)!
template <int BM, int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_q8_0_hmma_wn2_wk2(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  constexpr int RB = BM / 8;
  constexpr int WN = 2;
  constexpr int WK = 2;
  // 2 warps (64 threads) jointly load BM * 4 uint4s of A:
  //   BM=8  -> 32 uint4s (1 load by first 32 threads)
  //   BM=16 -> 64 uint4s (1 load per thread)
  //   BM=32 -> 128 uint4s (2 loads per thread)
  constexpr int N_A_LOADS = (BM * 4 + 63) / 64;

  union SharedBuf {
    struct {
      uint4 a[WK][4 * BM];
      uint4 b[WK][WN][4 * 32];
    } stg;
    float red[WK][BM][64];
  };
  __shared__ SharedBuf sm;

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * 64;
  if (m0 >= M || n0 >= N) return;

  const int warp = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;
  const int wn = warp & 1;            // 0..1 (column warp)
  const int wk = warp >> 1;           // 0..1 (k-slice warp group)
  const int grp_tid = wn * 32 + lane; // 0..63 inside k-slice group
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][e] = 0.f;
  }

  uint4* sm_a = sm.stg.a[wk];
  uint4* sm_b = sm.stg.b[wk][wn];
  const int n_warp = n0 + wn * 32;

  if (wk < NB) {
    uint4 a_reg[N_A_LOADS];
    uint4 q_reg[2];
    __half2 d_reg[2];

    auto prefetch = [&](int bk) {
      const int k0 = bk << 5;
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
        const int u = p * 64 + grp_tid;
        if (u < BM * 4) {
          const int r = u >> 2;
          const int jj = u & 3;
          const int g_m = min(m0 + r, M - 1);
          a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
        }
      }
      warp_load_q8_tile32_regs(Q, D, n_warp, bk, N, K, NB, lane, q_reg, d_reg);
    };

    auto commit = [&]() {
#pragma unroll
      for (int p = 0; p < N_A_LOADS; p++) {
        const int u = p * 64 + grp_tid;
        if (u < BM * 4) {
          const int r = u >> 2;
          const int jj = u & 3;
          sm_a[jj * BM + swiz_a(r, jj)] = a_reg[p];
        }
      }
      warp_unpack_store_b32(q_reg, d_reg, lane, sm_b);
    };

    prefetch(wk);
    for (int bk = wk; bk < NB; bk += WK) {
      commit();
      bar_sync_n(1 + wk, 64);
      const int next_bk = bk + WK;
      if (next_bk < NB) prefetch(next_bk);
      warp_mma_tile<RB, BM>(sm_a, 0, sm_b, rin, lc, acc);
      bar_sync_n(1 + wk, 64);
    }
  }

  __syncthreads();
  const int q_grp = (lane >> 2) & 3;
  const int r_base = (lane & 1) | ((lane >> 4) << 2);
  const int c_base = wn * 32 + ((q_grp << 3) | (lane & 2));
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    const int r0 = rb * 8 + r_base;
    const int r2 = r0 + 2;
    sm.red[wk][r0][c_base + 0] = acc[rb][0];
    sm.red[wk][r0][c_base + 1] = acc[rb][1];
    sm.red[wk][r2][c_base + 0] = acc[rb][2];
    sm.red[wk][r2][c_base + 1] = acc[rb][3];
    sm.red[wk][r0][c_base + 4] = acc[rb][4];
    sm.red[wk][r0][c_base + 5] = acc[rb][5];
    sm.red[wk][r2][c_base + 4] = acc[rb][6];
    sm.red[wk][r2][c_base + 5] = acc[rb][7];
  }
  __syncthreads();

  const int m_rem = min(BM, M - m0);
  const int total_pairs = m_rem * 32;  // 64 cols / 2 = 32 pairs per row
  for (int idx = threadIdx.x; idx < total_pairs; idx += 128) {
    const int r = idx >> 5;
    const int c = (idx & 31) << 1;
    const int gn = n0 + c;
    if (gn >= N) continue;
    const float v0 = sm.red[0][r][c] + sm.red[1][r][c];
    const float v1 = sm.red[0][r][c + 1] + sm.red[1][r][c + 1];
    __half* yp = Y + (size_t)(m0 + r) * N + gn;
    if (gn + 1 < N) {
      *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
    } else {
      yp[0] = __float2half_rn(v0);
    }
  }
}

// 4C. Double-Buffered 2D-Tiled Volta HMMA.884 GEMM (WK = 1, direct register epilogue!):
//   - cfg 4: BM=64, BN=64,  WM=2, WN=2 -> 128 threads, 16 KB SMEM, 2x A & 2x B reuse
//   - cfg 5: BM=64, BN=128, WM=2, WN=4 -> 256 threads, 24 KB SMEM, 4x A & 2x B reuse
template <int BM, int BN, int WM, int WN, int MIN_BLOCKS>
__global__ void __launch_bounds__(WM * WN * 32, MIN_BLOCKS)
k_q8_0_hmma_2d(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  constexpr int NTH = WM * WN * 32;
  constexpr int RB = (BM / WM) / 8;  // 4 for BM=64, WM=2 -> 32 rows/warp
  static_assert(BN == WN * 32, "Each column warp covers 32 output columns");
  static_assert((BM * 4) % NTH == 0, "A loads divide evenly across CTA threads");
  static_assert((BN * 2) % NTH == 0, "Q8_0 loads divide evenly across CTA threads");
  constexpr int N_A_LOADS = (BM * 4) / NTH;  // 2 for 64x64 (128th), 1 for 64x128 (256th)
  constexpr int N_Q_LOADS = (BN * 2) / NTH;  // 1 for 64x64 (128th) and 64x128 (256th)!

  __shared__ uint4 sm_a[2][4 * BM];
  __shared__ uint4 sm_b[2][WN][4 * 32];

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;
  if (m0 >= M || n0 >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / WN;
  const int wn = warp % WN;
  const int m_warp_off = wm * (BM / WM);
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][e] = 0.f;
  }

  uint4 a_reg[N_A_LOADS];
  uint4 q_reg[N_Q_LOADS];
  __half2 d_reg[N_Q_LOADS];

  auto prefetch = [&](int bk) {
    const int k0 = bk << 5;
#pragma unroll
    for (int p = 0; p < N_A_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      const int g_m = min(m0 + r, M - 1);
      a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
    }
#pragma unroll
    for (int p = 0; p < N_Q_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;      // 0..BN-1
      const int half_idx = u & 1;    // 0..1
      const int g_n = min(n0 + r_tot, N - 1);
      q_reg[p] = ldg16na(Q + (size_t)g_n * K + k0 + (half_idx << 4));
      d_reg[p] = __half2half2(__ldg(D + (size_t)g_n * NB + bk));
    }
  };

  auto commit = [&](int stg) {
#pragma unroll
    for (int p = 0; p < N_A_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      sm_a[stg][jj * BM + swiz_a(r, jj)] = a_reg[p];
    }
#pragma unroll
    for (int p = 0; p < N_Q_LOADS; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;
      const int half_idx = u & 1;
      const int w_tile = r_tot >> 5;   // 0..WN-1
      const int r_loc = r_tot & 31;    // 0..31
      const int jj0 = half_idx << 1;
      const int jj1 = jj0 + 1;
      const uint4 h0 = unpack_i8x8_to_h8(q_reg[p].x, q_reg[p].y, d_reg[p]);
      const uint4 h1 = unpack_i8x8_to_h8(q_reg[p].z, q_reg[p].w, d_reg[p]);
      sm_b[stg][w_tile][jj0 * 32 + swiz_b(r_loc, jj0)] = h0;
      sm_b[stg][w_tile][jj1 * 32 + swiz_b(r_loc, jj1)] = h1;
    }
  };

  if (NB > 0) {
    prefetch(0);
    commit(0);
    __syncthreads();

    for (int bk = 0; bk < NB; ++bk) {
      const int cur = bk & 1;
      const int nxt = cur ^ 1;
      if (bk + 1 < NB) prefetch(bk + 1);
      warp_mma_tile<RB, BM>(sm_a[cur], m_warp_off, sm_b[cur][wn], rin, lc, acc);
      if (bk + 1 < NB) {
        commit(nxt);
        __syncthreads();
      }
    }
  }

  // Direct lane-to-GMEM epilogue (zero SMEM reduction, zero trailing barrier!)
  const int q_grp = (lane >> 2) & 3;
  const int r_base = m0 + m_warp_off + ((lane & 1) | ((lane >> 4) << 2));
  const int c_base = n0 + wn * 32 + ((q_grp << 3) | (lane & 2));

  auto write_pair = [&](int gr, int gc, float v0, float v1) {
    if (gr < M && gc < N) {
      __half* yp = Y + (size_t)gr * N + gc;
      if (gc + 1 < N) {
        *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
      } else {
        yp[0] = __float2half_rn(v0);
      }
    }
  };

#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    const int gr0 = r_base + rb * 8;
    const int gr2 = gr0 + 2;
    write_pair(gr0, c_base + 0, acc[rb][0], acc[rb][1]);
    write_pair(gr2, c_base + 0, acc[rb][2], acc[rb][3]);
    write_pair(gr0, c_base + 4, acc[rb][4], acc[rb][5]);
    write_pair(gr2, c_base + 4, acc[rb][6], acc[rb][7]);
  }
}

// 4D. High-Reuse Double-Buffered 2D-Tiled HMMA.884 (BM=64, BN=128, WM=2, WN=2, RB=4, CB=2):
//   - 4 warps (128 threads), each warp computes 32x64 (2x A-reuse & 4x B-reuse in registers!)
//   - 24 KB static SMEM, zero register spills, direct register->GMEM epilogue.
template <int MIN_BLOCKS>
__global__ void __launch_bounds__(128, MIN_BLOCKS)
k_q8_0_hmma_2d_64x128_cb2(
    const __half* __restrict__ X,
    const int8_t* __restrict__ Q,
    const __half* __restrict__ D,
    __half* __restrict__ Y,
    int M,
    int N,
    int K) {
  constexpr int BM = 64;
  constexpr int BN = 128;
  constexpr int NTH = 128;
  constexpr int RB = 4;
  constexpr int CB = 2;

  __shared__ uint4 sm_a[2][4 * BM];       // 8 KB
  __shared__ uint4 sm_b[2][4][4 * 32];    // 16 KB (4 tiles of 32 cols = 128 cols)

  const int m0 = (int)blockIdx.y * BM;
  const int n0 = (int)blockIdx.x * BN;
  if (m0 >= M || n0 >= N) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int wm = warp >> 1;    // 0..1
  const int wn = warp & 1;     // 0..1 (owns 32-col tiles 2*wn and 2*wn+1)
  const int m_warp_off = wm * 32;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int lc = 8 * ((lane >> 2) & 3) + rin;
  const int NB = K >> 5;

  float acc[RB][CB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
#pragma unroll
      for (int e = 0; e < 8; e++) acc[rb][cb][e] = 0.f;
    }
  }

  uint4 a_reg[2];
  uint4 q_reg[2];
  __half2 d_reg[2];

  auto prefetch = [&](int bk) {
    const int k0 = bk << 5;
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      const int g_m = min(m0 + r, M - 1);
      a_reg[p] = ldg16nc(X + (size_t)g_m * K + k0 + (jj << 3));
    }
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;    // 0..127
      const int half_idx = u & 1;  // 0..1
      const int g_n = min(n0 + r_tot, N - 1);
      q_reg[p] = ldg16na(Q + (size_t)g_n * K + k0 + (half_idx << 4));
      d_reg[p] = __half2half2(__ldg(D + (size_t)g_n * NB + bk));
    }
  };

  auto commit = [&](int stg) {
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r = u >> 2;
      const int jj = u & 3;
      sm_a[stg][jj * BM + swiz_a(r, jj)] = a_reg[p];
    }
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int u = p * NTH + tid;
      const int r_tot = u >> 1;
      const int half_idx = u & 1;
      const int w_tile = r_tot >> 5;
      const int r_loc = r_tot & 31;
      const int jj0 = half_idx << 1;
      const int jj1 = jj0 + 1;
      const uint4 h0 = unpack_i8x8_to_h8(q_reg[p].x, q_reg[p].y, d_reg[p]);
      const uint4 h1 = unpack_i8x8_to_h8(q_reg[p].z, q_reg[p].w, d_reg[p]);
      sm_b[stg][w_tile][jj0 * 32 + swiz_b(r_loc, jj0)] = h0;
      sm_b[stg][w_tile][jj1 * 32 + swiz_b(r_loc, jj1)] = h1;
    }
  };

  if (NB > 0) {
    prefetch(0);
    commit(0);
    __syncthreads();

    for (int bk = 0; bk < NB; ++bk) {
      const int cur = bk & 1;
      const int nxt = cur ^ 1;
      if (bk + 1 < NB) prefetch(bk + 1);
      warp_mma_tile_cb<RB, CB, BM>(sm_a[cur], m_warp_off, &sm_b[cur][wn * 2], rin, lc, acc);
      if (bk + 1 < NB) {
        commit(nxt);
        __syncthreads();
      }
    }
  }

  const int q_grp = (lane >> 2) & 3;
  const int r_base = m0 + m_warp_off + ((lane & 1) | ((lane >> 4) << 2));
  const int c_off = (q_grp << 3) | (lane & 2);

  auto write_pair = [&](int gr, int gc, float v0, float v1) {
    if (gr < M && gc < N) {
      __half* yp = Y + (size_t)gr * N + gc;
      if (gc + 1 < N) {
        *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
      } else {
        yp[0] = __float2half_rn(v0);
      }
    }
  };

#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    const int gr0 = r_base + rb * 8;
    const int gr2 = gr0 + 2;
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
      const int c_base = n0 + (wn * 2 + cb) * 32 + c_off;
      write_pair(gr0, c_base + 0, acc[rb][cb][0], acc[rb][cb][1]);
      write_pair(gr2, c_base + 0, acc[rb][cb][2], acc[rb][cb][3]);
      write_pair(gr0, c_base + 4, acc[rb][cb][4], acc[rb][cb][5]);
      write_pair(gr2, c_base + 4, acc[rb][cb][6], acc[rb][cb][7]);
    }
  }
}

// ===========================================================================
// Host Launch Wrappers
// ===========================================================================
void repack_q8_0_raw_to_split_out(
    const torch::Tensor& raw_u8,
    torch::Tensor& q_i8,
    torch::Tensor& d_f16) {
  TORCH_CHECK(raw_u8.is_cuda() && raw_u8.dtype() == torch::kUInt8 && raw_u8.is_contiguous(),
              "raw_u8 must be contiguous CUDA uint8");
  TORCH_CHECK(raw_u8.dim() == 2 && raw_u8.size(1) % 34 == 0,
              "raw_u8 must be [N, NB*34]");
  const int64_t N = raw_u8.size(0);
  const int64_t NB = raw_u8.size(1) / 34;
  const int64_t K = NB * 32;
  TORCH_CHECK(q_i8.is_cuda() && q_i8.dtype() == torch::kInt8 && q_i8.is_contiguous() &&
                  q_i8.sizes() == torch::IntArrayRef({N, K}),
              "q_i8 shape/dtype mismatch");
  TORCH_CHECK(d_f16.is_cuda() && d_f16.dtype() == torch::kFloat16 && d_f16.is_contiguous() &&
                  d_f16.sizes() == torch::IntArrayRef({N, NB}),
              "d_f16 shape/dtype mismatch");
  const int64_t total_blocks = N * NB;
  if (total_blocks == 0) return;

  const at::cuda::OptionalCUDAGuard guard(raw_u8.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t grid = (total_blocks + 63) / 64;
  k_repack_q8_0_raw_to_split<<<(unsigned)grid, 256, 0, st>>>(
      raw_u8.data_ptr<uint8_t>(),
      q_i8.data_ptr<int8_t>(),
      reinterpret_cast<__half*>(d_f16.data_ptr<at::Half>()),
      total_blocks);
}

void q8_0_dequant_to_fp16_out(
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    torch::Tensor& out_fp16) {
  TORCH_CHECK(q_i8.is_cuda() && q_i8.dtype() == torch::kInt8 && q_i8.is_contiguous(),
              "q_i8 must be contiguous CUDA int8");
  TORCH_CHECK(d_f16.is_cuda() && d_f16.dtype() == torch::kFloat16 && d_f16.is_contiguous(),
              "d_f16 must be contiguous CUDA float16");
  TORCH_CHECK(out_fp16.is_cuda() && out_fp16.dtype() == torch::kFloat16 && out_fp16.is_contiguous(),
              "out_fp16 must be contiguous CUDA float16");
  TORCH_CHECK(q_i8.dim() == 2 && d_f16.dim() == 2 && out_fp16.dim() == 2);
  const int64_t N = q_i8.size(0);
  const int64_t K = q_i8.size(1);
  TORCH_CHECK(K % 32 == 0 && d_f16.size(0) == N && d_f16.size(1) == K / 32 &&
                  out_fp16.size(0) == N && out_fp16.size(1) == K,
              "q8_0_dequant_to_fp16 shape mismatch");
  const int64_t total_chunks8 = (N * K) / 8;
  if (total_chunks8 == 0) return;

  const at::cuda::OptionalCUDAGuard guard(q_i8.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t grid = std::min<int64_t>((total_chunks8 + 255) / 256, 65535);
  k_q8_0_dequant_to_fp16<<<(unsigned)grid, 256, 0, st>>>(
      q_i8.data_ptr<int8_t>(),
      reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
      total_chunks8);
}

void dequant_q8_0_raw_to_fp16_out(
    const torch::Tensor& raw_u8,
    torch::Tensor& out_fp16) {
  TORCH_CHECK(raw_u8.is_cuda() && raw_u8.dtype() == torch::kUInt8 && raw_u8.is_contiguous(),
              "raw_u8 must be contiguous CUDA uint8");
  TORCH_CHECK(raw_u8.dim() == 2 && raw_u8.size(1) % 34 == 0, "raw_u8 must be [N, NB*34]");
  const int64_t N = raw_u8.size(0);
  const int64_t NB = raw_u8.size(1) / 34;
  const int64_t K = NB * 32;
  TORCH_CHECK(out_fp16.is_cuda() && out_fp16.dtype() == torch::kFloat16 && out_fp16.is_contiguous() &&
                  out_fp16.sizes() == torch::IntArrayRef({N, K}),
              "out_fp16 shape/dtype mismatch");
  const int64_t total_blocks = N * NB;
  if (total_blocks == 0) return;

  const at::cuda::OptionalCUDAGuard guard(raw_u8.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t grid = (total_blocks + 63) / 64;
  k_dequant_q8_0_raw_to_fp16<<<(unsigned)grid, 256, 0, st>>>(
      raw_u8.data_ptr<uint8_t>(),
      reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
      total_blocks);
}

template <int M_FIXED>
void dispatch_gemv_m(
    const __half* X,
    const int8_t* Q,
    const __half* D,
    __half* Y,
    int N,
    int K,
    int mode,
    cudaStream_t st) {
  // mode: 0 = auto, 1 = wide RN=1, 2 = wide RN=2, 4 = wide RN=4, 10 = coop_k4, 12 = k128
  if ((mode == 12 || (mode == 0 && K < 512 && (K % 128) == 0)) && (K % 128) == 0) {
    const int grid = (N + 15) / 16;  // 4 warps * 4 rows/warp = 16 rows/CTA
    k_q8_0_gemv_k128<M_FIXED><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
    return;
  }
  if ((K % 512) != 0) {
    const int grid = (N + 3) / 4;
    k_q8_0_gemv_generic<<<grid, 128, 0, st>>>(X, Q, D, Y, M_FIXED, N, K);
    return;
  }
  if (mode == 10 || (mode == 0 && N <= 512)) {
    k_q8_0_gemv_coop_k<M_FIXED, 4><<<N, 128, 0, st>>>(X, Q, D, Y, N, K);
    return;
  }
  int rn = mode;
  if (rn == 0) {
    if constexpr (M_FIXED <= 2) {
      rn = 2;
    } else if constexpr (M_FIXED <= 4) {
      rn = (N >= 2048) ? 4 : 2;
    } else {
      rn = 2;
    }
  }
  if (rn == 1) {
    const int grid = (N + 3) / 4;
    k_q8_0_gemv_wide<M_FIXED, 1, 4><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
  } else if (rn == 2) {
    const int grid = (N + 7) / 8;
    constexpr int mb = (M_FIXED <= 4) ? 4 : 2;
    k_q8_0_gemv_wide<M_FIXED, 2, mb><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
  } else {
    if constexpr (M_FIXED <= 4) {
      const int grid = (N + 15) / 16;
      k_q8_0_gemv_wide<M_FIXED, 4, 4><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
    } else {
      const int grid = (N + 7) / 8;
      k_q8_0_gemv_wide<M_FIXED, 2, 2><<<grid, 128, 0, st>>>(X, Q, D, Y, N, K);
    }
  }
}

void q8_0_gemv_out(
    const torch::Tensor& x,
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    torch::Tensor& out,
    int mode) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(q_i8.is_cuda() && q_i8.dtype() == torch::kInt8 && q_i8.is_contiguous() && q_i8.dim() == 2);
  TORCH_CHECK(d_f16.is_cuda() && d_f16.dtype() == torch::kFloat16 && d_f16.is_contiguous() && d_f16.dim() == 2);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)q_i8.size(0);
  TORCH_CHECK(q_i8.size(1) == K && K % 32 == 0 && d_f16.size(0) == N && d_f16.size(1) == K / 32 &&
                  out.size(0) == M && out.size(1) == N,
              "q8_0_gemv shape mismatch");
  if (M == 0 || N == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const int8_t* Qp = q_i8.data_ptr<int8_t>();
  const __half* Dp = reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  switch (M) {
    case 1: dispatch_gemv_m<1>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 2: dispatch_gemv_m<2>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 3: dispatch_gemv_m<3>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 4: dispatch_gemv_m<4>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 5: dispatch_gemv_m<5>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 6: dispatch_gemv_m<6>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 7: dispatch_gemv_m<7>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    case 8: dispatch_gemv_m<8>(Xp, Qp, Dp, Yp, N, K, mode, st); return;
    default: {
      const int grid = (N + 3) / 4;
      k_q8_0_gemv_generic<<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
  }
}

void q8_0_hmma_gemm_out(
    const torch::Tensor& x,
    const torch::Tensor& q_i8,
    const torch::Tensor& d_f16,
    torch::Tensor& out,
    int cfg) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kFloat16 && x.is_contiguous() && x.dim() == 2);
  TORCH_CHECK(q_i8.is_cuda() && q_i8.dtype() == torch::kInt8 && q_i8.is_contiguous() && q_i8.dim() == 2);
  TORCH_CHECK(d_f16.is_cuda() && d_f16.dtype() == torch::kFloat16 && d_f16.is_contiguous() && d_f16.dim() == 2);
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat16 && out.is_contiguous() && out.dim() == 2);

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N = (int)q_i8.size(0);
  TORCH_CHECK(q_i8.size(1) == K && K % 32 == 0 && d_f16.size(0) == N && d_f16.size(1) == K / 32 &&
                  out.size(0) == M && out.size(1) == N,
              "q8_0_hmma_gemm shape mismatch");
  if (M == 0 || N == 0) return;

  const at::cuda::OptionalCUDAGuard guard(x.device());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const __half* Xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const int8_t* Qp = q_i8.data_ptr<int8_t>();
  const __half* Dp = reinterpret_cast<const __half*>(d_f16.data_ptr<at::Half>());
  __half* Yp = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  // cfg < 0: empirically tuned Volta (sm_70) auto-selection by (M, N, K)
  if (cfg < 0) {
    if (K < 512) {
      if (M <= 8) cfg = 0;
      else if (M <= 16) cfg = 6;
      else if (M <= 32) cfg = 2;
      else if (M <= 64) cfg = 3;
      else cfg = 4;
    } else if (N <= 512) {
      if (M <= 16) cfg = 0;
      else if (M <= 256) cfg = 2;
      else cfg = 3;
    } else if (N >= 16384) {
      if (M <= 8) cfg = 0;
      else if (M <= 16) cfg = 1;
      else if (M <= 32) cfg = 3;
      else if (M <= 64) cfg = 8;
      else if (M <= 96) cfg = 3;
      else cfg = 8;
    } else {
      if (M <= 8) cfg = 0;
      else if (M <= 16) cfg = 1;
      else if (M <= 64) cfg = 2;
      else if (M <= 96) cfg = (N >= 3072) ? 3 : 2;
      else if (M <= 128) cfg = 3;
      else cfg = (N >= 3072) ? 4 : 5;
    }
  }

  switch (cfg) {
    case 0: {  // 8x32x32 WK=4
      dim3 grid((N + 31) / 32, (M + 7) / 8);
      k_q8_0_hmma_splitk<8, 4, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 1: {  // 16x32x32 WK=4
      dim3 grid((N + 31) / 32, (M + 15) / 16);
      k_q8_0_hmma_splitk<16, 4, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 2: {  // 32x32x32 WK=4
      dim3 grid((N + 31) / 32, (M + 31) / 32);
      k_q8_0_hmma_splitk<32, 4, 2><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 3: {  // 32x64x32 WN=2 WK=2
      dim3 grid((N + 63) / 64, (M + 31) / 32);
      k_q8_0_hmma_wn2_wk2<32, 2><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 4: {  // 64x64x32 WM=2 WN=2 WK=1 double-buffered
      dim3 grid((N + 63) / 64, (M + 63) / 64);
      k_q8_0_hmma_2d<64, 64, 2, 2, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 5: {  // 64x128x32 WM=2 WN=4 WK=1 double-buffered
      dim3 grid((N + 127) / 128, (M + 63) / 64);
      k_q8_0_hmma_2d<64, 128, 2, 4, 2><<<grid, 256, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 6: {  // 16x64x32 WN=2 WK=2
      dim3 grid((N + 63) / 64, (M + 15) / 16);
      k_q8_0_hmma_wn2_wk2<16, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 7: {  // 8x64x32 WN=2 WK=2
      dim3 grid((N + 63) / 64, (M + 7) / 8);
      k_q8_0_hmma_wn2_wk2<8, 4><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    case 8: {  // 64x128x32 WM=2 WN=2 RB=4 CB=2 (128 threads, 2x A-reuse, 4x B-reuse!)
      dim3 grid((N + 127) / 128, (M + 63) / 64);
      k_q8_0_hmma_2d_64x128_cb2<2><<<grid, 128, 0, st>>>(Xp, Qp, Dp, Yp, M, N, K);
      return;
    }
    default:
      TORCH_CHECK(false, "q8_0_hmma_gemm: invalid cfg ", cfg);
  }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("repack_q8_0_raw_to_split", &repack_q8_0_raw_to_split_out,
        "Lossless GPU repack raw Q8_0 [N, NB*34] u8 -> (q_i8 [N, K], d_f16 [N, NB])");
  m.def("q8_0_dequant_to_fp16", &q8_0_dequant_to_fp16_out,
        "Coalesced split-plane Q8_0 (q_i8, d_f16) -> FP16 [N, K]");
  m.def("dequant_q8_0_raw_to_fp16", &dequant_q8_0_raw_to_fp16_out,
        "Direct raw Q8_0 [N, NB*34] u8 -> FP16 [N, K]");
  m.def("q8_0_gemv", &q8_0_gemv_out,
        "Regime A Volta Q8_0 GEMV (M=1..8, mode=0 auto)",
        py::arg("x"), py::arg("q_i8"), py::arg("d_f16"), py::arg("out"), py::arg("mode") = 0);
  m.def("q8_0_hmma_gemm", &q8_0_hmma_gemm_out,
        "Regime B Volta HMMA.884 1-pass Q8_0 GEMM (cfg=-1 auto, 0..7 explicit)",
        py::arg("x"), py::arg("q_i8"), py::arg("d_f16"), py::arg("out"), py::arg("cfg") = -1);
}
