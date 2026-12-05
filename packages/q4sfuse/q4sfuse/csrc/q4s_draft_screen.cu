// SPDX-License-Identifier: Apache-2.0
// q4s_draft_screen.cu - Zero-spill Volta (sm_70) rotated 1-bit Hadamard draft LM-head screen +
// exact W4-g32 top-KEEP rerank + full W4-g32 LM-head GEMV/top-1 for Q4S DFly2-KV
// (H = 2048 = 8 x H_256, V_local = 62080 <= 65535 on TP4).
//
// Per TP4 rank (V_local = 62080, padded to multiple of 8):
//   - 1-bit sign codes: 62080 * 2048 / 8 = 15.89 MB/GPU (+ 0.50 MB rowf/rowpb = 16.39 MB/GPU)
//   - W4-g32 lm_head:   62080 * (8 * 32 * 4 + 64 * 2) = 71.52 MB/GPU (reused for rerank + exact fallback!)
//   - Rotation: q' = blockdiag_8(H_256 D_b) x / 16 (in-kernel FP32 warp butterflies)
//   - Screen pass:
//       B <= 2: k_screen_pc (4-bit plane popcount, ~18 us)
//       B >= 3: k_screen_mma (Volta HMMA.884 +-1 FP16 Tensor Cores, ~24 us for B=8!)
//   - Merge + exact W4-g32 rerank: k_merge_rerank_w4 (top-64 exact W4 dot -> pairs [B, 2] fp32)
//   - Also provides exact `w4_lm_head_top1`, `w4_lm_head_logits`, and GPU `prepack_lm_head_w4`.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int HD = 2048;
constexpr int NG = 8;       // 8 groups of 256 coords (8 * 256 = 2048)
constexpr int QS = 2064;    // smem row stride in halves (4128 B; /4 = 1032 = 8 mod 32: conflict-free)
constexpr int MAXQ = 8;     // query columns per MMA CTA
constexpr int TMAX = 32;    // rows per CTA <= 32 * 32 = 1024 (62080 / 80 SMs = 776 <= 1024)
constexpr int NPW = 64;     // plane words (uint4) per query row: NG * 2 * 4 = 64
constexpr unsigned FULL = 0xffffffffu;

union U32H2 { uint32_t u; __half2 h; };

__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) {
  U32H2 x; x.u = u; return x.h;
}

__device__ __forceinline__ uint32_t h2_as_u32(__half2 h) {
  U32H2 x; x.h = h; return x.u;
}

__device__ __forceinline__ void mma16(uint32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f16.f16.f16.f16 {%0,%1,%2,%3}, {%4,%5}, {%6,%7}, {%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 ld_stream_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned ldg_u32_na(const uint32_t* p) {
  unsigned v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint32_t ord16(__half h) {
  const uint32_t b = __half_as_ushort(h);
  uint32_t o = (b & 0x8000u) ? (~b & 0xFFFFu) : (b ^ 0x8000u);
  if ((b & 0x7FFFu) == 0) o = 0x8000u;
  if ((b & 0x7C00u) == 0x7C00u && (b & 0x03FFu)) o = 0x0000u;  // NaN lowest (never selected)
  return o;
}

__device__ __forceinline__ uint32_t pm1(uint32_t t, uint32_t one) {
  uint32_t d;
  asm("lop3.b32 %0, %1, 0x80008000, %2, 0xEA;\n" : "=r"(d) : "r"(t), "r"(one));
  return d;
}

// One warp computes one 256-block of one query row (8 elements per lane = 1 uint4).
// dbits: 8 uint32 words covering the 256 sign bits of this block.
__device__ __forceinline__ void fwht_256(
    const __half* __restrict__ xr,
    const uint32_t* __restrict__ dbits,
    __half* __restrict__ out,
    int lane,
    float& mn,
    float& mx) {
  const uint4 raw = *reinterpret_cast<const uint4*>(xr + 8 * lane);
  const uint32_t d = (dbits[lane >> 2] >> ((lane & 3) * 8)) & 0xFFu;
  float v[8];
  const float2 f0 = __half22float2(u32_as_h2(raw.x));
  const float2 f1 = __half22float2(u32_as_h2(raw.y));
  const float2 f2 = __half22float2(u32_as_h2(raw.z));
  const float2 f3 = __half22float2(u32_as_h2(raw.w));
  v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
  v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;

#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = ((d >> i) & 1u) ? -v[i] : v[i];

  // Local 8-point FWHT (3 stages)
#pragma unroll
  for (int s = 1; s < 8; s <<= 1) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (!(i & s)) {
        const float a = v[i], b = v[i | s];
        v[i] = a + b;
        v[i | s] = a - b;
      }
    }
  }
  // Warp 32-lane FWHT (5 stages)
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    const bool hi = (lane & s) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float p = __shfl_xor_sync(FULL, v[i], s);
      v[i] = hi ? (p - v[i]) : (v[i] + p);
    }
  }

  float lo = INFINITY, hi = -INFINITY;
  uint32_t ow[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const __half2 h2 = __floats2half2_rn(v[2 * t] * (1.f / 16.f), v[2 * t + 1] * (1.f / 16.f));
    ow[t] = h2_as_u32(h2);
    const float2 f = __half22float2(h2);
    lo = fminf(lo, fminf(f.x, f.y));
    hi = fmaxf(hi, fmaxf(f.x, f.y));
  }
  *reinterpret_cast<uint4*>(out + 8 * lane) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
#pragma unroll
  for (int ofs = 16; ofs; ofs >>= 1) {
    lo = fminf(lo, __shfl_xor_sync(FULL, lo, ofs));
    hi = fmaxf(hi, __shfl_xor_sync(FULL, hi, ofs));
  }
  mn = lo;
  mx = hi;
}

template <int U>
__device__ __forceinline__ void preload_u2(
    const uint2* __restrict__ codes, int u, int lane, uint2 (&cur)[U], uint2 (&nxt)[U]) {
#pragma unroll
  for (int k = 0; k < U; ++k) {
    const uint2* p = codes + (size_t)(u + k) * NG * 32 + lane;
    cur[k] = ld_stream_u2(p);
    nxt[k] = ld_stream_u2(p + 32);
  }
}

// ----------------------------------------------------------------------------- MMA main loop (NG=8, 256-k)
template <int U>
__device__ __forceinline__ void units_mma(
    const uint2* __restrict__ codes, int u, int ub, const __half* __restrict__ bq,
    const float* __restrict__ rowf, uint16_t* __restrict__ sk, int rw, int nq,
    int lane, uint32_t one, uint2 (&cur)[U], uint2 (&nxt)[U]) {
  const uint2* cp[U];
#pragma unroll
  for (int k = 0; k < U; ++k) cp[k] = codes + (size_t)(u + k) * NG * 32 + lane;
  float acc[U][8];
#pragma unroll
  for (int k = 0; k < U; ++k)
#pragma unroll
    for (int c = 0; c < 8; ++c) acc[k][c] = 0.f;
#pragma unroll 1
  for (int g = 0; g < NG; ++g) {
    uint2 nn[U];
    const int gn = min(g + 2, NG - 1);
#pragma unroll
    for (int k = 0; k < U; ++k) nn[k] = ld_stream_u2(cp[k] + gn * 32);
    const __half* bg = bq + 256 * g;
    uint32_t h[U][4];
#pragma unroll
    for (int k = 0; k < U; ++k) h[k][0] = h[k][1] = h[k][2] = h[k][3] = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint2 b = *reinterpret_cast<const uint2*>(bg + 16 * i);
      const int m = 2 * (i & 7);
#pragma unroll
      for (int k = 0; k < U; ++k) {
        const uint32_t w = (i < 8) ? cur[k].x : cur[k].y;
        mma16(h[k], pm1(w << (15 - m), one), pm1(w << (14 - m), one), b.x, b.y);
      }
    }
#pragma unroll
    for (int k = 0; k < U; ++k)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float2 f = __half22float2(u32_as_h2(h[k][c]));
        acc[k][2 * c] += f.x;
        acc[k][2 * c + 1] += f.y;
      }
#pragma unroll
    for (int k = 0; k < U; ++k) {
      cur[k] = nxt[k];
      nxt[k] = nn[k];
    }
  }
#pragma unroll
  for (int k = 0; k < U; ++k)
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      acc[k][c] += __shfl_xor_sync(FULL, acc[k][c], 4);
      acc[k][c] += __shfl_xor_sync(FULL, acc[k][c], 8);
    }
  if ((lane & 12) == 0) {
    const int row = (lane & 3) + 4 * (lane >> 4);
#pragma unroll
    for (int k = 0; k < U; ++k) {
      const int base = 8 * (u + k);
      const float f = rowf[base + row];
#pragma unroll
      for (int c = 0; c < 8; ++c)
        if (c < nq) sk[c * rw + base - 8 * ub + row] = (uint16_t)ord16(__float2half_rn(acc[k][c] * f));
    }
  }
}

// ----------------------------------------------------------------------------- Popcount main loop (NG=8, 256-k)
template <int U, int NQ>
__device__ __forceinline__ void units_pc(
    const uint2* __restrict__ codes, int u, int ub, const uint4* __restrict__ planes,
    const float* __restrict__ qa, const float* __restrict__ rowf,
    const float* __restrict__ rowpb, uint16_t* __restrict__ sk, int rw, int lane,
    uint2 (&cur)[U], uint2 (&nxt)[U]) {
  const int q = (lane >> 2) & 3;
  const uint2* cp[U];
#pragma unroll
  for (int k = 0; k < U; ++k) cp[k] = codes + (size_t)(u + k) * NG * 32 + lane;
  int acc[U][NQ];
#pragma unroll
  for (int k = 0; k < U; ++k)
#pragma unroll
    for (int r = 0; r < NQ; ++r) acc[k][r] = 0;
#pragma unroll 1
  for (int g = 0; g < NG; ++g) {
    uint2 nn[U];
    const int gn = min(g + 2, NG - 1);
#pragma unroll
    for (int k = 0; k < U; ++k) nn[k] = ld_stream_u2(cp[k] + gn * 32);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int r = 0; r < NQ; ++r) {
        const uint4 P = planes[r * NPW + (2 * g + t) * 4 + q];
#pragma unroll
        for (int k = 0; k < U; ++k) {
          const uint32_t w = (t == 0) ? cur[k].x : cur[k].y;
          acc[k][r] += __popc(w & P.x) + (__popc(w & P.y) << 1) + (__popc(w & P.z) << 2) + (__popc(w & P.w) << 3);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < U; ++k) {
      cur[k] = nxt[k];
      nxt[k] = nn[k];
    }
  }
#pragma unroll
  for (int k = 0; k < U; ++k)
#pragma unroll
    for (int r = 0; r < NQ; ++r) {
      acc[k][r] += __shfl_xor_sync(FULL, acc[k][r], 4);
      acc[k][r] += __shfl_xor_sync(FULL, acc[k][r], 8);
    }
  if ((lane & 12) == 0) {
    const int row = (lane & 3) + 4 * (lane >> 4);
#pragma unroll
    for (int k = 0; k < U; ++k) {
      const int base = 8 * (u + k);
      const float f = rowf[base + row], pb = rowpb[base + row];
#pragma unroll
      for (int r = 0; r < NQ; ++r) {
        const float s = qa[4 * r + 1] * (qa[4 * r + 2] - 2.f * (float)acc[k][r]) + qa[4 * r] * ((float)HD - 2.f * pb);
        sk[r * rw + base - 8 * ub + row] = (uint16_t)ord16(__float2half_rn(s * f));
      }
    }
  }
}

template <int NC>
__device__ __forceinline__ void select_top(
    const uint16_t* __restrict__ s, int rows, int id0, int v_valid, uint32_t* __restrict__ out, int lane) {
  uint32_t kk[TMAX];
#pragma unroll
  for (int t = 0; t < TMAX; ++t) {
    const int idx = lane + 32 * t;
    const int gid = id0 + idx;
    kk[t] = (idx < rows && gid < v_valid) ? (((uint32_t)s[idx] << 16) | (65535u - (uint32_t)gid)) : 0u;
  }
#pragma unroll 1
  for (int j = 0; j < NC; ++j) {
    uint32_t m = 0u;
#pragma unroll
    for (int t = 0; t < TMAX; ++t) m = max(m, kk[t]);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(FULL, m, o));
#pragma unroll
    for (int t = 0; t < TMAX; ++t) kk[t] = (kk[t] == m) ? 0u : kk[t];
    if (lane == 0) out[j] = m;
  }
}

// ----------------------------------------------------------------------------- Screen Kernels
template <int W, int NC>
__global__ void __launch_bounds__(W * 32, 1)
k_screen_mma(
    const __half* __restrict__ x,
    int R,
    const uint32_t* __restrict__ dbits,
    const uint2* __restrict__ codes,
    const float* __restrict__ rowf,
    uint32_t* __restrict__ cand,
    int V_pad,
    int V_valid) {
  extern __shared__ __align__(16) unsigned char smem[];
  __half* qs = reinterpret_cast<__half*>(smem);
  const int q0 = blockIdx.y * MAXQ;
  const int nq = min(MAXQ, R - q0);
  const int units = V_pad >> 3;
  const int ub = (int)((long)blockIdx.x * units / gridDim.x);
  const int ue = (int)((long)(blockIdx.x + 1) * units / gridDim.x);
  const int rows = (ue - ub) * 8;
  const int rw = (rows + 31) & ~31;
  uint16_t* sk = reinterpret_cast<uint16_t*>(smem + (size_t)MAXQ * QS * 2);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nu = ue - ub;
  const int wb = ub + warp * nu / W;
  const int we = ub + (warp + 1) * nu / W;

  uint2 c0[2], c1[2];
  if (we - wb >= 2) preload_u2<2>(codes, wb, lane, c0, c1);

  for (int t = warp; t < nq * NG; t += W) {
    const int r = t / NG, b = t - r * NG;
    float mn, mx;
    fwht_256(x + (size_t)(q0 + r) * HD + b * 256, dbits + b * 8, qs + r * QS + b * 256, lane, mn, mx);
  }
  for (int i = threadIdx.x; i < (MAXQ - nq) * (HD / 8); i += W * 32) {
    *reinterpret_cast<uint4*>(qs + (nq + i / (HD / 8)) * QS + 8 * (i % (HD / 8))) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();

  const int q = (lane >> 2) & 3, n = (lane & 3) + 4 * (lane >> 4);
  const __half* bq = qs + n * QS + 4 * q;
  uint32_t one;
  asm volatile("mov.b32 %0, 0x3C003C00;\n" : "=r"(one));
  int u = wb;
  for (; u + 2 <= we; u += 2) {
    if (u != wb) preload_u2<2>(codes, u, lane, c0, c1);
    units_mma<2>(codes, u, ub, bq, rowf, sk, rw, nq, lane, one, c0, c1);
  }
  if (u < we) {
    uint2 d0[1], d1[1];
    preload_u2<1>(codes, u, lane, d0, d1);
    units_mma<1>(codes, u, ub, bq, rowf, sk, rw, nq, lane, one, d0, d1);
  }
  __syncthreads();
  for (int c = warp; c < nq; c += W) {
    select_top<NC>(sk + c * rw, rows, 8 * ub, V_valid, cand + ((size_t)(q0 + c) * gridDim.x + blockIdx.x) * NC, lane);
  }
}

template <int W, int NC, int NQ>
__global__ void __launch_bounds__(W * 32, 2)
k_screen_pc(
    const __half* __restrict__ x,
    const uint32_t* __restrict__ dbits,
    const uint2* __restrict__ codes,
    const float* __restrict__ rowf,
    const float* __restrict__ rowpb,
    uint32_t* __restrict__ cand,
    int V_pad,
    int V_valid) {
  extern __shared__ __align__(16) unsigned char smem[];
  __half* qs = reinterpret_cast<__half*>(smem);
  uint4* planes = reinterpret_cast<uint4*>(smem + (size_t)NQ * QS * 2);
  __shared__ float mm[NQ][NG][2];
  __shared__ float qa[NQ][4];
  __shared__ int su[NQ];

  const int units = V_pad >> 3;
  const int ub = (int)((long)blockIdx.x * units / gridDim.x);
  const int ue = (int)((long)(blockIdx.x + 1) * units / gridDim.x);
  const int rows = (ue - ub) * 8;
  const int rw = (rows + 31) & ~31;
  uint16_t* sk = reinterpret_cast<uint16_t*>(planes + NQ * NPW);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nu = ue - ub;
  const int wb = ub + warp * nu / W;
  const int we = ub + (warp + 1) * nu / W;

  uint2 c0[2], c1[2];
  if (we - wb >= 2) preload_u2<2>(codes, wb, lane, c0, c1);
  if (threadIdx.x < NQ) su[threadIdx.x] = 0;

  for (int t = warp; t < NQ * NG; t += W) {
    const int r = t / NG, b = t - r * NG;
    float mn, mx;
    fwht_256(x + (size_t)r * HD + b * 256, dbits + b * 8, qs + r * QS + b * 256, lane, mn, mx);
    if (lane == 0) {
      mm[r][b][0] = mn;
      mm[r][b][1] = mx;
    }
  }
  __syncthreads();
  if (threadIdx.x < NQ) {
    const int r = threadIdx.x;
    float lo = mm[r][0][0], hi = mm[r][0][1];
#pragma unroll
    for (int b = 1; b < NG; ++b) {
      lo = fminf(lo, mm[r][b][0]);
      hi = fmaxf(hi, mm[r][b][1]);
    }
    qa[r][0] = lo;
    qa[r][1] = fmaxf(hi - lo, 1e-20f) / 15.f;
  }
  __syncthreads();

  {
    const int m = lane & 15, hb = lane >> 4;
    for (int wi = warp; wi < NQ * NPW; wi += W) {
      const int r = wi / NPW;
      const int rem = wi - r * NPW;
      const int q = rem & 3;
      const int gt = rem >> 2;
      const int g = gt >> 1;
      const int t = gt & 1;
      const int k = 256 * g + 16 * (8 * t + (m >> 1)) + 4 * q + 2 * (m & 1) + hb;
      const float lo = qa[r][0];
      const float inv_d = 1.f / qa[r][1];
      const float qv = __half2float(qs[r * QS + k]);
      int u = __float2int_rn((qv - lo) * inv_d);
      u = max(0, min(15, u));
      uint4 pw;
      pw.x = __ballot_sync(FULL, (u & 1) != 0);
      pw.y = __ballot_sync(FULL, (u & 2) != 0);
      pw.z = __ballot_sync(FULL, (u & 4) != 0);
      pw.w = __ballot_sync(FULL, (u & 8) != 0);
      int s = u;
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
      if (lane == 0) {
        planes[wi] = pw;
        atomicAdd(&su[r], s);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < NQ) qa[threadIdx.x][2] = (float)su[threadIdx.x];
  __syncthreads();

  int u = wb;
  for (; u + 2 <= we; u += 2) {
    if (u != wb) preload_u2<2>(codes, u, lane, c0, c1);
    units_pc<2, NQ>(codes, u, ub, planes, &qa[0][0], rowf, rowpb, sk, rw, lane, c0, c1);
  }
  if (u < we) {
    uint2 d0[1], d1[1];
    preload_u2<1>(codes, u, lane, d0, d1);
    units_pc<1, NQ>(codes, u, ub, planes, &qa[0][0], rowf, rowpb, sk, rw, lane, d0, d1);
  }
  __syncthreads();
  for (int c = warp; c < NQ; c += W) {
    select_top<NC>(sk + c * rw, rows, 8 * ub, V_valid, cand + ((size_t)c * gridDim.x + blockIdx.x) * NC, lane);
  }
}

// Shared W4-g32 row dot product for H = 2048 (8 chunks x 256 dims = 8 regs/iter, zero spills!)
__device__ __forceinline__ float w4_row_dot_2048(
    const __half* __restrict__ s_x,
    const uint32_t* __restrict__ packed,   // [V, 8, 32] int32
    const __half* __restrict__ scales,     // [V, 64] fp16
    int n,
    int lane,
    __half2 c1032) {
  const uint32_t* wp = packed + (size_t)n * (8 * 32) + lane;
  const __half* sp = scales + (size_t)n * 64;
  float acc = 0.f;
  unsigned q_cur = ldg_u32_na(wp);
  __half sc_cur = __ldg(sp + (lane >> 2));
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    unsigned q_nxt = 0u;
    __half sc_nxt = sc_cur;
    if (it + 1 < 8) {
      q_nxt = ldg_u32_na(wp + (it + 1) * 32);
      sc_nxt = __ldg(sp + (it + 1) * 8 + (lane >> 2));
    }
    const unsigned q = q_cur;
    const float sc = __half2float(sc_cur);
    const __half2 w0 = __hsub2(u32_as_h2((q & 0x000F000Fu) | 0x64006400u), c1032);
    const __half2 w1 = __hsub2(u32_as_h2(((q >> 4) & 0x000F000Fu) | 0x64006400u), c1032);
    const __half2 w2 = __hsub2(u32_as_h2(((q >> 8) & 0x000F000Fu) | 0x64006400u), c1032);
    const __half2 w3 = __hsub2(u32_as_h2(((q >> 12) & 0x000F000Fu) | 0x64006400u), c1032);
    const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[it * 256 + lane * 8]);
    __half2 p = __hmul2(w0, u32_as_h2(xv.x));
    p = __hfma2(w1, u32_as_h2(xv.y), p);
    p = __hfma2(w2, u32_as_h2(xv.z), p);
    p = __hfma2(w3, u32_as_h2(xv.w), p);
    const float2 pf = __half22float2(p);
    acc = fmaf(pf.x + pf.y, sc, acc);
    q_cur = q_nxt;
    sc_cur = sc_nxt;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(FULL, acc, o);
  return acc;
}

// ----------------------------------------------------------------------------- Merge + Exact W4-g32 Rerank
// Grid: (B,), Block: 256 threads (8 warps) -> outputs pairs [B, 2] fp32 (best_val, float(id_base + best_id))
template <int KEEP, int MAX_PER_LANE>
__global__ void __launch_bounds__(256)
k_merge_rerank_w4(
    const uint32_t* __restrict__ cand,     // [B, n_cand]
    const __half* __restrict__ x,          // [B, 2048]
    const uint32_t* __restrict__ packed,   // [V, 8, 32] int32
    const __half* __restrict__ scales,     // [V, 64] fp16
    float* __restrict__ pairs,             // [B, 2] fp32
    int n_cand,
    int v_valid,
    int id_base) {
  __shared__ __align__(16) __half s_x[HD];
  __shared__ int s_ids[KEEP];
  __shared__ float s_wv[8];
  __shared__ int s_wi[8];

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (warp == 0) {
    const uint32_t* cb = cand + (size_t)b * n_cand;
    uint32_t kk[MAX_PER_LANE];
#pragma unroll
    for (int t = 0; t < MAX_PER_LANE; ++t) {
      const int idx = lane + 32 * t;
      kk[t] = (idx < n_cand) ? cb[idx] : 0u;
    }
#pragma unroll 1
    for (int j = 0; j < KEEP; ++j) {
      uint32_t m = 0u;
#pragma unroll
      for (int t = 0; t < MAX_PER_LANE; ++t) m = max(m, kk[t]);
#pragma unroll
      for (int o = 16; o; o >>= 1) m = max(m, __shfl_xor_sync(FULL, m, o));
#pragma unroll
      for (int t = 0; t < MAX_PER_LANE; ++t) kk[t] = (kk[t] == m) ? 0u : kk[t];
      if (lane == 0) s_ids[j] = (int)(65535u - (m & 0xFFFFu));
    }
  } else {
    const int stid = tid - 32;
    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)b * HD);
    uint4* dst = reinterpret_cast<uint4*>(s_x);
    for (int i = stid; i < HD / 8; i += 224) dst[i] = src[i];
  }
  __syncthreads();

  const __half2 c1032 = __floats2half2_rn(1032.f, 1032.f);
  float best_v = -INFINITY;
  int best_id = 0;

  for (int idx = warp; idx < KEEP; idx += 8) {
    const int n = s_ids[idx];
    if (n < 0 || n >= v_valid) continue;
    const float acc = w4_row_dot_2048(s_x, packed, scales, n, lane, c1032);
    if (lane == 0) {
      if (acc > best_v || (acc == best_v && (best_v == -INFINITY || n < best_id))) {
        best_v = acc;
        best_id = n;
      }
    }
  }
  if (lane == 0) {
    s_wv[warp] = best_v;
    s_wi[warp] = best_id;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_wv[lane] : -INFINITY;
    int id = (lane < 8) ? s_wi[lane] : 0;
#pragma unroll
    for (int o = 4; o; o >>= 1) {
      const float ov = __shfl_xor_sync(FULL, v, o);
      const int oid = __shfl_xor_sync(FULL, id, o);
      if (ov > v || (ov == v && oid < id)) {
        v = ov;
        id = oid;
      }
    }
    if (lane == 0) {
      pairs[2 * b] = v;
      pairs[2 * b + 1] = (float)(id_base + id);
    }
  }
}

// ----------------------------------------------------------------------------- Exact Full W4-g32 LM-Head Top-1
__global__ void __launch_bounds__(256, 4)
k_w4_lm_head_top1_partial(
    const __half* __restrict__ x,          // [B, 2048] fp16
    const uint32_t* __restrict__ packed,   // [V, 8, 32] int32
    const __half* __restrict__ scales,     // [V, 64] fp16
    float* __restrict__ part_v,            // [B, G] fp32
    int32_t* __restrict__ part_i,          // [B, G] int32
    int v_valid) {
  __shared__ __align__(16) __half s_x[HD];
  __shared__ float s_wv[8];
  __shared__ int s_wi[8];

  const int g = blockIdx.x;
  const int b = blockIdx.y;
  const int G = gridDim.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  reinterpret_cast<uint4*>(s_x)[tid] = reinterpret_cast<const uint4*>(x + (size_t)b * HD)[tid];
  __syncthreads();

  const int r0 = (int)((int64_t)g * v_valid / G);
  const int r1 = (int)((int64_t)(g + 1) * v_valid / G);
  const __half2 c1032 = __floats2half2_rn(1032.f, 1032.f);
  float best_v = -INFINITY;
  int best_id = r0;

  for (int n = r0 + warp; n < r1; n += 8) {
    const float acc = w4_row_dot_2048(s_x, packed, scales, n, lane, c1032);
    if (lane == 0) {
      if (acc > best_v || (acc == best_v && (best_v == -INFINITY || n < best_id))) {
        best_v = acc;
        best_id = n;
      }
    }
  }
  if (lane == 0) {
    s_wv[warp] = best_v;
    s_wi[warp] = best_id;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? s_wv[lane] : -INFINITY;
    int id = (lane < 8) ? s_wi[lane] : 0;
#pragma unroll
    for (int o = 4; o; o >>= 1) {
      const float ov = __shfl_xor_sync(FULL, v, o);
      const int oid = __shfl_xor_sync(FULL, id, o);
      if (ov > v || (ov == v && oid < id)) {
        v = ov;
        id = oid;
      }
    }
    if (lane == 0) {
      part_v[(size_t)b * G + g] = v;
      part_i[(size_t)b * G + g] = id;
    }
  }
}

__global__ void __launch_bounds__(128)
k_w4_lm_head_top1_reduce(
    const float* __restrict__ part_v,      // [B, G] fp32
    const int32_t* __restrict__ part_i,    // [B, G] int32
    float* __restrict__ pairs,             // [B, 2] fp32
    int G,
    int id_base) {
  __shared__ float s_wv[4];
  __shared__ int s_wi[4];
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float v = -INFINITY;
  int id = 0;
  for (int i = tid; i < G; i += 128) {
    const float cv = part_v[(size_t)b * G + i];
    const int ci = part_i[(size_t)b * G + i];
    if (cv > v || (cv == v && (v == -INFINITY || ci < id))) {
      v = cv;
      id = ci;
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(FULL, v, o);
    const int oid = __shfl_xor_sync(FULL, id, o);
    if (ov > v || (ov == v && oid < id)) {
      v = ov;
      id = oid;
    }
  }
  if (lane == 0) {
    s_wv[warp] = v;
    s_wi[warp] = id;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 4) ? s_wv[lane] : -INFINITY;
    int bi = (lane < 4) ? s_wi[lane] : 0;
#pragma unroll
    for (int o = 2; o; o >>= 1) {
      const float ov = __shfl_xor_sync(FULL, bv, o);
      const int oid = __shfl_xor_sync(FULL, bi, o);
      if (ov > bv || (ov == bv && oid < bi)) {
        bv = ov;
        bi = oid;
      }
    }
    if (lane == 0) {
      pairs[2 * b] = bv;
      pairs[2 * b + 1] = (float)(id_base + bi);
    }
  }
}

// Exact W4-g32 LM-Head Logits [B, V_valid] FP32 (for probabilistic T > 0 drafting)
__global__ void __launch_bounds__(256, 4)
k_w4_lm_head_logits(
    const __half* __restrict__ x,          // [B, 2048] fp16
    const uint32_t* __restrict__ packed,   // [V, 8, 32] int32
    const __half* __restrict__ scales,     // [V, 64] fp16
    float* __restrict__ logits,            // [B, V] fp32
    int v_valid) {
  __shared__ __align__(16) __half s_x[HD];
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  reinterpret_cast<uint4*>(s_x)[tid] = reinterpret_cast<const uint4*>(x + (size_t)b * HD)[tid];
  __syncthreads();

  const int n = blockIdx.x * 8 + warp;
  if (n >= v_valid) return;
  const __half2 c1032 = __floats2half2_rn(1032.f, 1032.f);
  const float acc = w4_row_dot_2048(s_x, packed, scales, n, lane, c1032);
  if (lane == 0) logits[(size_t)b * v_valid + n] = acc;
}

// Fast GPU prepack of FP16 LM-head [N, 2048] -> packed [N, 8, 32] int32 + scales [N, 64] fp16
__global__ void __launch_bounds__(256)
k_prepack_lm_head_w4(
    const __half* __restrict__ W,          // [N, 2048] fp16
    uint32_t* __restrict__ packed,         // [N, 8, 32] int32
    __half* __restrict__ scales,           // [N, 64] fp16
    int N) {
  // 1 block = 1 row, 64 threads? Better: 256 threads = 64 groups of 32 x 4 threads/group!
  const int row = blockIdx.x;
  if (row >= N) return;
  const int tid = threadIdx.x;
  const int grp = tid >> 2;        // 0..63 (which 32-elem group)
  const int sub = tid & 3;         // 0..3  (8 elems per thread -> 1 packed uint32!)
  const int it = grp >> 3;         // 0..7  (which 256-elem chunk)
  const int lane = ((grp & 7) << 2) | sub;  // 0..31 (matches lane in w4_row_dot_2048!)

  const __half* src = W + (size_t)row * HD + grp * 32 + sub * 8;
  float v[8];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    v[i] = __half2float(src[i]);
    amax = fmaxf(amax, fabsf(v[i]));
  }
  // 4-thread reduction within each group of 32 (lanes 4k..4k+3 share warp!)
  amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 2));
  const __half sc_h = __float2half_rn(fmaxf(amax / 7.0f, 1e-12f));
  const float inv_sc = 1.0f / __half2float(sc_h);
  if (sub == 0) scales[(size_t)row * 64 + grp] = sc_h;

  uint32_t q = 0u;
#pragma unroll
  for (int pp = 0; pp < 4; pp++) {
    int q0 = max(-8, min(7, __float2int_rn(v[2 * pp] * inv_sc))) + 8;
    int q1 = max(-8, min(7, __float2int_rn(v[2 * pp + 1] * inv_sc))) + 8;
    q |= ((uint32_t)q0 << (4 * pp)) | ((uint32_t)q1 << (16 + 4 * pp));
  }
  packed[((size_t)row * 8 + it) * 32 + lane] = q;
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> prepack_lm_head_w4(torch::Tensor w_fp16) {
  TORCH_CHECK(w_fp16.is_cuda() && w_fp16.dtype() == torch::kHalf && w_fp16.dim() == 2
              && w_fp16.size(1) == HD && w_fp16.is_contiguous());
  const int N = (int)w_fp16.size(0);
  const at::cuda::CUDAGuard guard(w_fp16.device());
  auto packed = torch::empty({N, 8, 32}, w_fp16.options().dtype(torch::kInt32));
  auto scales = torch::empty({N, 64}, w_fp16.options().dtype(torch::kHalf));
  if (N > 0) {
    k_prepack_lm_head_w4<<<(unsigned)N, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(w_fp16.data_ptr<at::Half>()),
        reinterpret_cast<uint32_t*>(packed.data_ptr<int32_t>()),
        reinterpret_cast<__half*>(scales.data_ptr<at::Half>()), N);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  }
  return {packed, scales};
}

void screen_rerank_w4(
    torch::Tensor x,         // [B, 2048] fp16
    torch::Tensor dbits,     // [64] int32
    torch::Tensor codes,     // [V_pad/8, 8, 32, 2] int32
    torch::Tensor rowf,      // [V_pad] fp32
    torch::Tensor rowpb,     // [V_pad] fp32
    torch::Tensor cand,      // [B, G * 8] int32 (scratch)
    torch::Tensor w4_packed, // [V_valid, 8, 32] int32
    torch::Tensor w4_scales, // [V_valid, 64] fp16
    torch::Tensor pairs,     // [B, 2] fp32
    int64_t v_valid,
    int64_t id_base,
    int64_t n_ctas,
    int64_t keep) {
  const int B = (int)x.size(0);
  if (B <= 0) return;
  const int V_pad = (int)rowf.size(0);
  TORCH_CHECK(v_valid > 0 && v_valid <= 65535, "q4s_draft_screen: v_valid must be in 1..65535, got ", v_valid);
  const int G_base = (int)n_ctas;
  const int G_pc = (B <= 2) ? (G_base * 2) : G_base;
  constexpr int W_MMA = 12;
  constexpr int W_PC = 8;
  constexpr int NC_PC = 4;
  constexpr int NC_MMA = 8;
  const int G = (B <= 2) ? G_pc : G_base;
  const int NC_USE = (B <= 2) ? NC_PC : NC_MMA;
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous() && x.size(1) == HD);
  TORCH_CHECK(G > 0 && G * NC_USE <= 1024 && cand.numel() >= (int64_t)B * G * NC_USE);
  const int units = V_pad >> 3;
  const int max_rows = ((units + G - 1) / G) * 8;
  const int rw = (max_rows + 31) & ~31;
  TORCH_CHECK(rw <= 32 * TMAX, "q4s_draft_screen: too many rows per CTA: ", rw);

  const at::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const auto* dp = reinterpret_cast<const uint32_t*>(dbits.data_ptr<int32_t>());
  const auto* cp = reinterpret_cast<const uint2*>(codes.data_ptr<int32_t>());
  const float* rfp = rowf.data_ptr<float>();
  const float* rpp = rowpb.data_ptr<float>();
  auto* candp = reinterpret_cast<uint32_t*>(cand.data_ptr<int32_t>());

  if (B == 1) {
    const int smem = (int)(1 * QS * 2 + 1 * NPW * sizeof(uint4) + 1 * rw * 2);
    k_screen_pc<W_PC, NC_PC, 1><<<G, W_PC * 32, smem, stream>>>(xp, dp, cp, rfp, rpp, candp, V_pad, (int)v_valid);
  } else if (B == 2) {
    const int smem = (int)(2 * QS * 2 + 2 * NPW * sizeof(uint4) + 2 * rw * 2);
    k_screen_pc<W_PC, NC_PC, 2><<<G, W_PC * 32, smem, stream>>>(xp, dp, cp, rfp, rpp, candp, V_pad, (int)v_valid);
  } else {
    const int smem = (int)(MAXQ * QS * 2 + MAXQ * rw * 2);
    static bool attr_set = false;
    if (!attr_set && smem > 48 * 1024) {
      cudaFuncSetAttribute(k_screen_mma<W_MMA, NC_MMA>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      attr_set = true;
    }
    dim3 grid(G, (B + MAXQ - 1) / MAXQ);
    k_screen_mma<W_MMA, NC_MMA><<<grid, W_MMA * 32, smem, stream>>>(xp, B, dp, cp, rfp, candp, V_pad, (int)v_valid);
  }

  const int n_cand = G * NC_USE;
  const auto* wp = reinterpret_cast<const uint32_t*>(w4_packed.data_ptr<int32_t>());
  const auto* sp = reinterpret_cast<const __half*>(w4_scales.data_ptr<at::Half>());
  float* pp = pairs.data_ptr<float>();
  if (keep <= 32) {
    if (n_cand <= 640) {
      k_merge_rerank_w4<32, 20><<<B, 256, 0, stream>>>(candp, xp, wp, sp, pp, n_cand, (int)v_valid, (int)id_base);
    } else {
      k_merge_rerank_w4<32, 32><<<B, 256, 0, stream>>>(candp, xp, wp, sp, pp, n_cand, (int)v_valid, (int)id_base);
    }
  } else {
    if (n_cand <= 640) {
      k_merge_rerank_w4<64, 20><<<B, 256, 0, stream>>>(candp, xp, wp, sp, pp, n_cand, (int)v_valid, (int)id_base);
    } else {
      k_merge_rerank_w4<64, 32><<<B, 256, 0, stream>>>(candp, xp, wp, sp, pp, n_cand, (int)v_valid, (int)id_base);
    }
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void w4_lm_head_top1(
    torch::Tensor x,         // [B, 2048] fp16
    torch::Tensor w4_packed, // [V_valid, 8, 32] int32
    torch::Tensor w4_scales, // [V_valid, 64] fp16
    torch::Tensor ws_v,      // [>= B * G] fp32
    torch::Tensor ws_i,      // [>= B * G] int32
    torch::Tensor pairs,     // [B, 2] fp32
    int64_t v_valid,
    int64_t id_base,
    int64_t n_ctas) {
  const int B = (int)x.size(0);
  if (B <= 0) return;
  const int G = std::max(1, std::min((int)n_ctas, (int)v_valid));
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous() && x.size(1) == HD);
  TORCH_CHECK(ws_v.numel() >= (int64_t)B * G && ws_i.numel() >= (int64_t)B * G);
  const at::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  k_w4_lm_head_top1_partial<<<dim3((unsigned)G, (unsigned)B), 256, 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const uint32_t*>(w4_packed.data_ptr<int32_t>()),
      reinterpret_cast<const __half*>(w4_scales.data_ptr<at::Half>()),
      ws_v.data_ptr<float>(), ws_i.data_ptr<int32_t>(), (int)v_valid);
  k_w4_lm_head_top1_reduce<<<(unsigned)B, 128, 0, stream>>>(
      ws_v.data_ptr<float>(), ws_i.data_ptr<int32_t>(), pairs.data_ptr<float>(), G, (int)id_base);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void w4_lm_head_logits(
    torch::Tensor x,         // [B, 2048] fp16
    torch::Tensor w4_packed, // [V_valid, 8, 32] int32
    torch::Tensor w4_scales, // [V_valid, 64] fp16
    torch::Tensor logits) {  // [B, V_valid] fp32
  const int B = (int)x.size(0);
  const int v_valid = (int)w4_packed.size(0);
  if (B <= 0 || v_valid <= 0) return;
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.is_contiguous() && x.size(1) == HD);
  TORCH_CHECK(logits.size(0) == B && logits.size(1) == v_valid && logits.dtype() == torch::kFloat && logits.is_contiguous());
  const at::cuda::CUDAGuard guard(x.device());
  dim3 grid((unsigned)((v_valid + 7) / 8), (unsigned)B);
  k_w4_lm_head_logits<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const uint32_t*>(w4_packed.data_ptr<int32_t>()),
      reinterpret_cast<const __half*>(w4_scales.data_ptr<at::Half>()),
      logits.data_ptr<float>(), v_valid);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prepack_lm_head_w4", &prepack_lm_head_w4,
        "GPU prepack FP16 lm_head [N, 2048] -> W4-g32 packed [N, 8, 32] + scales [N, 64]");
  m.def("screen_rerank_w4", &screen_rerank_w4,
        py::arg("x"), py::arg("dbits"), py::arg("codes"), py::arg("rowf"), py::arg("rowpb"),
        py::arg("cand"), py::arg("w4_packed"), py::arg("w4_scales"), py::arg("pairs"),
        py::arg("v_valid"), py::arg("id_base"), py::arg("n_ctas") = 80, py::arg("keep") = 64);
  m.def("w4_lm_head_top1", &w4_lm_head_top1,
        py::arg("x"), py::arg("w4_packed"), py::arg("w4_scales"),
        py::arg("ws_v"), py::arg("ws_i"), py::arg("pairs"),
        py::arg("v_valid"), py::arg("id_base"), py::arg("n_ctas") = 80);
  m.def("w4_lm_head_logits", &w4_lm_head_logits);
}
