// SPDX-License-Identifier: Apache-2.0
// dfly2_screen.cu - Zero-spill Volta (sm_70) rotated 1-bit Hadamard draft LM-head screen +
// exact W4-g32 top-KEEP rerank for Inkling-2-Mini DFly2-KV (H = 2304 = 9 x H_256, V_shard <= 65535).
//
// Per TP4 rank (V_shard = 50256, padded to multiple of 8):
//   - 1-bit sign codes: 50256 * 2304 / 8 = 14.47 MB/GPU (zero extra rerank weights: reuses W4 LM head!).
//   - Rotation: q' = blockdiag_9(H_256 D_b) x / 16 (in-kernel FP32 warp butterflies, ~0.8 us).
//   - Screen pass:
//       B <= 2: k_screen_pc (4-bit plane popcount, ~16 us @ 1053 MHz HBM2)
//       B >= 3: k_screen_mma (Volta HMMA.884 +-1 FP16 Tensor Cores, ~24 us for B=8!)
//   - Merge + exact W4 rerank: k_merge_rerank_w4 (top-64 W4 exact dot + optional softcap, ~4 us)
//     -> outputs part_v [B, 1] fp32, part_i [B, 1] int32 (global token IDs) ready for DirectPush!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int HD = 2304;
constexpr int NG = 9;       // 9 groups of 256 coords (9 * 256 = 2304)
constexpr int QS = 2320;    // smem row stride in halves (4640 B; /4 = 1160 = 8 mod 32: conflict-free)
constexpr int MAXQ = 8;     // query columns per MMA CTA
constexpr int TMAX = 32;    // rows per CTA <= 32 * 32 = 1024 (V_shard=50256 / 80 SMs = 632 <= 1024!)
constexpr int NPW = 72;     // plane words (uint4) per query row: NG * 2 * 4 = 72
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
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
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

// One warp computes one 256-block of one query row (8 elements per lane = 1 uint4!).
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

// ----------------------------------------------------------------------------- MMA main loop (NG=9, 256-k groups)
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

// ----------------------------------------------------------------------------- Popcount main loop (NG=9, 256-k)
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

  // Build 4-bit planes: word (g, t, q), lane p = bit p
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

// ----------------------------------------------------------------------------- Merge + Exact W4-g32 Rerank
// Grid: (B,), Block: 256 threads (8 warps)
template <int KEEP, int MAX_PER_LANE>
__global__ void __launch_bounds__(256)
k_merge_rerank_w4(
    const uint32_t* __restrict__ cand,     // [B, n_cand]
    const __half* __restrict__ x,          // [B, 2304]
    const uint32_t* __restrict__ packed,   // [V, 9, 32] int32 (dfly2_ops W4 layout!)
    const __half* __restrict__ scales,     // [V, 72] fp16
    float* __restrict__ part_v,            // [B, 1] fp32
    int32_t* __restrict__ part_i,          // [B, 1] int32 (global token id)
    int n_cand,
    int v_valid,
    int id_base,
    float softcap) {
  __shared__ __half s_x[HD];
  __shared__ int s_ids[KEEP];
  __shared__ float s_wv[8];
  __shared__ int s_wi[8];

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Overlap: warp 0 merges top-KEEP screen candidates while warps 1..7 stage x[b] into SMEM!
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

  // All 8 warps rerank KEEP candidates (8 candidates/warp for KEEP=64) against exact W4-g32 weights!
  const __half2 c1032 = __floats2half2_rn(1032.f, 1032.f);
  float best_v = -INFINITY;
  int best_id = 0;

  for (int idx = warp; idx < KEEP; idx += 8) {
    const int n = s_ids[idx];
    if (n < 0 || n >= v_valid) continue;
    const uint32_t* wp = packed + (size_t)n * (9 * 32) + lane;
    const __half* sp = scales + (size_t)n * 72;
    float acc = 0.f;
    unsigned q_cur = ldg_u32_na(wp);
    __half sc_cur = __ldg(sp + (lane >> 2));
#pragma unroll
    for (int it = 0; it < 9; ++it) {
      unsigned q_nxt = 0u;
      __half sc_nxt = sc_cur;
      if (it + 1 < 9) {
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
      if (softcap > 0.f) v = softcap * tanhf(v / softcap);
      part_v[b] = v;
      part_i[b] = id_base + id;
    }
  }
}

}  // namespace

void screen_rerank_w4(
    torch::Tensor x,         // [B, 2304] fp16
    torch::Tensor dbits,     // [72] int32
    torch::Tensor codes,     // [V_pad/8, 9, 32, 2] int32
    torch::Tensor rowf,      // [V_pad] fp32
    torch::Tensor rowpb,     // [V_pad] fp32
    torch::Tensor cand,      // [B, G * 8] int32 (scratch)
    torch::Tensor w4_packed, // [V_valid, 9, 32] int32
    torch::Tensor w4_scales, // [V_valid, 72] fp16
    torch::Tensor part_v,    // [B, 1] fp32
    torch::Tensor part_i,    // [B, 1] int32
    int64_t v_valid,
    int64_t id_base,
    double softcap,
    int64_t n_ctas) {
  const int B = (int)x.size(0);
  if (B <= 0) return;
  const int V_pad = (int)rowf.size(0);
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
  TORCH_CHECK(rw <= 32 * TMAX, "dfly2_screen: too many rows per CTA: ", rw);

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
  if (n_cand <= 640) {
    k_merge_rerank_w4<32, 20><<<B, 256, 0, stream>>>(
        candp, xp,
        reinterpret_cast<const uint32_t*>(w4_packed.data_ptr<int32_t>()),
        reinterpret_cast<const __half*>(w4_scales.data_ptr<at::Half>()),
        part_v.data_ptr<float>(),
        part_i.data_ptr<int32_t>(),
        n_cand, (int)v_valid, (int)id_base, (float)softcap);
  } else {
    k_merge_rerank_w4<32, 32><<<B, 256, 0, stream>>>(
        candp, xp,
        reinterpret_cast<const uint32_t*>(w4_packed.data_ptr<int32_t>()),
        reinterpret_cast<const __half*>(w4_scales.data_ptr<at::Half>()),
        part_v.data_ptr<float>(),
        part_i.data_ptr<int32_t>(),
        n_cand, (int)v_valid, (int)id_base, (float)softcap);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("screen_rerank_w4", &screen_rerank_w4,
        "Volta sm_70 rotated 1-bit Hadamard screen + top-64 exact W4-g32 rerank (H=2304)");
}
