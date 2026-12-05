// SPDX-License-Identifier: Apache-2.0
// q4s_w4_g32_gemm.cuh - Unified zero-spill Volta (sm_70) Symmetric INT4-g32 HMMA.884 GEMM/GEMV header
// for Q4S DFly2-KV (H=2048, I_local=1536, I_hc_local=512, BLK=8).
//
// Shared layout `[N_pad / 32][K / 32][576]` bytes:
//   - 512 B codes: 32 lanes x 16 B (`uint4` = 4 x `uint32_t`). Lane `l` owns mma B-fragment column
//     `lc = 8 * ((l >> 2) & 3) + (l & 3) + 4 * (l >> 4)` and 32 k-elements (`jj = 0..3`, 8 k/word):
//       low  16 bits of word jj: u[8*jj + 0], u[8*jj + 2], u[8*jj + 4], u[8*jj + 6] (4 bits each)
//       high 16 bits of word jj: u[8*jj + 1], u[8*jj + 3], u[8*jj + 5], u[8*jj + 7] (4 bits each)
//     where u = q + 8 in [0..15] (signed q in [-8..+7]).
//   - 64 B scales: 32 lanes x 2 B FP16 per-32-element group scale.
//
// Supports M = 1..256 in a SINGLE launch via 2D grid (N / (32*CB*NCOL), ceil(M / R8)),
// with 4 compile-time epilogues (0 runtime branches, 0 bytes register spills on sm_70):
//   - EPI 0: row-major FP16 [M, N]
//   - EPI 1: row-major FP16 + bias matrix [M, N] (Y[r, c] = acc + Bias[r, c])
//   - EPI 2: gated silu(gate) * up -> row-major FP16 [M, N / 2] (paired 16-gate/16-up tile prepack)
//   - EPI 3: Sentinel DirectPush -> pushes 16-byte uint4s straight to TP4 NVLink mailbox!
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace q4sw4 {

constexpr int CHUNK = 576;

__device__ __forceinline__ void mma884(float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ldg16na(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned ldg2na(const void* p) {
  unsigned short v;
  asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 lda16(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ void bar_sync_n(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// Fast magic-FP16 INT4 dequant for code pair P in {0, 1, 2, 3}:
//   ((w >> 4P) & 0x000F000F) | 0x64006400 -> fp16x2 (1024 + u_even, 1024 + u_odd)
//   hsub2(..., 0x64086408) -> fp16x2 (q_even, q_odd) in [-8..+7]
//   hmul2(..., s2) -> fp16x2 (q_even * sc, q_odd * sc)
template <int P>
__device__ __forceinline__ unsigned dq_pair(unsigned w, unsigned s2) {
  const unsigned sh = (P == 0) ? w : (w >> (4 * P));
  const unsigned raw = (sh & 0x000F000Fu) | 0x64006400u;
  const unsigned c1032 = 0x64086408u;
  const __half2 q = __hsub2(*reinterpret_cast<const __half2*>(&raw),
                            *reinterpret_cast<const __half2*>(&c1032));
  const __half2 r = __hmul2(q, *reinterpret_cast<const __half2*>(&s2));
  return *reinterpret_cast<const unsigned*>(&r);
}

template <int RB, int CB, class AGet>
__device__ __forceinline__ void chunk_math(
    const uint4 (&w)[CB], const unsigned (&sv)[CB], AGet aget, float (&acc)[RB][CB][8]) {
  unsigned s2[CB];
#pragma unroll
  for (int cb = 0; cb < CB; cb++) s2[cb] = sv[cb] | (sv[cb] << 16);
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    uint4 a[RB];
#pragma unroll
    for (int rb = 0; rb < RB; rb++) a[rb] = aget(jj, rb);
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int cb = 0; cb < CB; cb++) {
        const unsigned wd = jj == 0 ? w[cb].x : jj == 1 ? w[cb].y : jj == 2 ? w[cb].z : w[cb].w;
        const unsigned b0 = h ? dq_pair<2>(wd, s2[cb]) : dq_pair<0>(wd, s2[cb]);
        const unsigned b1 = h ? dq_pair<3>(wd, s2[cb]) : dq_pair<1>(wd, s2[cb]);
#pragma unroll
        for (int rb = 0; rb < RB; rb++)
          mma884(acc[rb][cb], h ? a[rb].z : a[rb].x, h ? a[rb].w : a[rb].y, b0, b1);
      }
  }
}

template <int RB, int CB, int WK, int NCOL, int NROW>
struct KP {
  static constexpr int NCW = WK * NCOL * NROW;
  static constexpr int RBT = RB * NROW;
  static constexpr int R8 = RBT * 8;
  static constexpr int NR = RB * CB * 8;
  static constexpr int TS = NROW * NR * 32;
  static constexpr int AB = RBT * 512;
  static constexpr int REDB = NCOL * TS * 4 * WK;  // parallel k-slice reduction (PR=1)
  static constexpr int RING = WK * 2 * AB;
  static constexpr int SMEM = REDB > RING ? REDB : RING;
  static constexpr int NTH = 32 * NCW;
};

// Prepack dense FP16 weight [N_orig, K] -> padded W4-g32 [N_pad / 32][K / 32][576].
// Rows >= N_orig are zero-filled. When gated=1, tile p holds 16 gate rows [16p..16p+15]
// then 16 up rows [N_orig/2 + 16p .. N_orig/2 + 16p + 15] (N_orig must be multiple of 32).
__global__ void k_prepack_fp16_w4(
    const __half* __restrict__ W, uint8_t* __restrict__ out,
    int N_orig, int N_pad, int K, int gated) {
  const int NC = K / 32;
  const long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (long long)(N_pad / 32) * NC * 32) return;
  const int l = gid & 31, c = (gid >> 5) % NC, p = (int)((gid >> 5) / NC);
  const int q = (l >> 2) & 3, cB = (l & 3) + 4 * (l >> 4), lc = 8 * q + cB;
  const int nrow = gated
      ? (lc < 16 ? 16 * p + lc : (N_orig / 2) + 16 * p + lc - 16)
      : (32 * p + lc);

  uint8_t* o = out + ((size_t)p * NC + c) * CHUNK;
  if (nrow >= N_orig) {
    *reinterpret_cast<uint4*>(o + l * 16) = make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
    *reinterpret_cast<__half*>(o + 512 + 2 * l) = __float2half_rn(0.f);
    return;
  }

  const __half* rowp = W + (size_t)nrow * K + 32 * c;
  float vals[32];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    vals[i] = __half2float(rowp[i]);
    amax = fmaxf(amax, fabsf(vals[i]));
  }
  const __half sc_h = __float2half_rn(fmaxf(amax / 7.0f, 1e-12f));
  const float inv_sc = 1.0f / __half2float(sc_h);

  uint32_t wv[4];
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    uint32_t w = 0u;
#pragma unroll
    for (int pp = 0; pp < 4; pp++) {
      int q0 = __float2int_rn(vals[8 * jj + 2 * pp] * inv_sc);
      int q1 = __float2int_rn(vals[8 * jj + 2 * pp + 1] * inv_sc);
      q0 = max(-8, min(7, q0)) + 8;
      q1 = max(-8, min(7, q1)) + 8;
      w |= ((uint32_t)q0 << (4 * pp)) | ((uint32_t)q1 << (16 + 4 * pp));
    }
    wv[jj] = w;
  }
  *reinterpret_cast<uint4*>(o + l * 16) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
  *reinterpret_cast<__half*>(o + 512 + 2 * l) = sc_h;
}

// Unified MODE 4 staged W4-g32 GEMM/GEMV core.
// Supports arbitrary M via 2D grid (N_pad / (32*CB*NCOL), ceil(M / R8)).
// Epilogue functor `epi_fn(rv, ridx, row0, rows, xr)` writes plain/bias/gated/DirectPush!
template <int RB, int CB, int WK, int NCOL, int NROW, class EpiFn>
__device__ __forceinline__ void w4_tile_core(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ X,
    int M, int N_pad, int K,
    int zero,
    uint8_t* sm,
    EpiFn epi_fn) {
  using P = KP<RB, CB, WK, NCOL, NROW>;
  constexpr int NCW = P::NCW, RBT = P::RBT, R8 = P::R8, NR = P::NR, TS = P::TS, AB = P::AB;
  constexpr int G = NCOL * NROW, NPC = RBT / G;
  static_assert(WK <= 14 && (RB * NROW) % (NCOL * NROW) == 0, "MODE 4 barriers/pieces");

  float* red = reinterpret_cast<float*>(sm);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int NC = K / 32;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int wk = warp % WK, gi = (warp / WK) % NCOL, gr = warp / (WK * NCOL);
  const int t = blockIdx.x * NCOL + gi;
  const int row0 = blockIdx.y * R8;
  const int m_rem = M - row0;
  if (m_rem <= 0) return;

  const int s0 = NC * wk / WK, n = NC * (wk + 1) / WK - s0;
  const unsigned zmask = (unsigned)zero;
  const uint8_t* wp = W + ((size_t)t * CB * NC + s0) * CHUNK;
  const __half* Xp = X + (size_t)row0 * K;

  float acc[RB][CB][8];
#pragma unroll
  for (int i = 0; i < RB; i++)
#pragma unroll
    for (int j = 0; j < CB; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) acc[i][j][e] = 0.f;

  unsigned xr = 0;
  auto ldw = [&](uint4 (&w)[CB], unsigned (&sv)[CB], int i, unsigned dep) {
    const uint8_t* pw = wp + (size_t)i * CHUNK + dep;
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
      w[cb] = ldg16na(pw + (size_t)cb * NC * CHUNK + lane * 16);
      sv[cb] = ldg2na(pw + (size_t)cb * NC * CHUNK + 512 + lane * 2);
    }
  };

  const int gidx = gr * NCOL + gi;
  uint8_t* abuf = sm + (size_t)wk * 2 * AB;
  uint4 wA[CB], wB[CB], stg[NPC];
  unsigned sA[CB], sB[CB];
  auto slice_bar = [&]() { if (G > 1) bar_sync_n(1 + wk, G * 32); else __syncwarp(); };
  auto ldx = [&](int i, unsigned dep) {
    const int ch = s0 + i;
#pragma unroll
    for (int q = 0; q < NPC; q++) {
      const int u = (q * G + gidx) * 32 + lane;
      const int row = min(u >> 2, m_rem - 1), jj = u & 3;
      stg[q] = lda16(reinterpret_cast<const uint8_t*>(Xp + (size_t)row * K + ch * 32 + jj * 8) + dep);
    }
  };
  auto stx = [&](int i) {
    uint8_t* pb = abuf + (i & 1) * AB;
#pragma unroll
    for (int q = 0; q < NPC; q++) {
      const int u = (q * G + gidx) * 32 + lane;
      const int f = (u & 3) * R8 + (u >> 2);
      *reinterpret_cast<uint4*>(pb + f * 16) = stg[q];
    }
  };
  auto touch = [&](const uint4 (&w)[CB], const unsigned (&sv)[CB]) {
    unsigned x = __float_as_uint(acc[RB - 1][CB - 1][7]);
#pragma unroll
    for (int cb = 0; cb < CB; cb++) x ^= w[cb].x ^ sv[cb];
#pragma unroll
    for (int q = 0; q < NPC; q++) x ^= stg[q].x;
    xr ^= x;
    return x & zmask;
  };
  auto step = [&](const uint4 (&wc)[CB], const unsigned (&sc)[CB],
                  uint4 (&wn)[CB], unsigned (&sn)[CB], int i, unsigned& dep) {
    const int inx = min(i + 1, n - 1);
    ldw(wn, sn, inx, dep);
    ldx(inx, dep);
    const uint8_t* ap = abuf + (i & 1) * AB + (gr * RB * 8 + rin) * 16;
    chunk_math<RB, CB>(
        wc, sc, [&](int jj, int rb) { return *reinterpret_cast<const uint4*>(ap + (jj * R8 + rb * 8) * 16); }, acc);
    dep = touch(wn, sn);
    stx(i + 1);
    slice_bar();
  };

  if (n > 0) {
    ldw(wA, sA, 0, 0u);
    ldx(0, 0u);
    unsigned dep = touch(wA, sA);
    stx(0);
    slice_bar();
    int i = 0;
    for (; i + 2 <= n; i += 2) {
      step(wA, sA, wB, sB, i, dep);
      step(wB, sB, wA, sA, i + 1, dep);
    }
    if (i < n) step(wA, sA, wB, sB, i, dep);
  }
  bar_sync_n(15, NCW * 32);

  // Parallel k-slice reduction in shared memory
  constexpr int SLAB = NCOL * TS;
  float* rt = red + wk * SLAB + (gi * NROW + gr) * NR * 32;
#pragma unroll
  for (int i = 0; i < RB; i++)
#pragma unroll
    for (int j = 0; j < CB; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) rt[((i * CB + j) * 8 + e) * 32 + lane] = acc[i][j][e];
  bar_sync_n(15, NCW * 32);

  auto rv = [&](int idx) {
    float v = red[idx];
#pragma unroll
    for (int w = 1; w < WK; w++) v += red[w * SLAB + idx];
    return v;
  };
  auto ridx = [&](int c, int row, int col) {
    const int grr = row / (RB * 8), lrow = row % (RB * 8), rb = lrow >> 3, r8 = lrow & 7;
    const int cb = col >> 5, cc = col & 31, q = cc >> 3, cq = cc & 7;
    const int l = (r8 & 1) | (cq & 2) | (q << 2) | (((r8 >> 2) & 1) << 4);
    const int e = (r8 & 2) | (cq & 4) | (cq & 1);
    return (c * NROW + grr) * NR * 32 + ((rb * CB + cb) * 8 + e) * 32 + l;
  };

  epi_fn(rv, ridx, row0, min(m_rem, R8), xr);
}

}  // namespace q4sw4
