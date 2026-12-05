// SPDX-License-Identifier: Apache-2.0
// q4s_fp8_dense.cu - Zero-spill Volta (sm_70) OCP FP8 E4M3FN (per-channel scale) W8A16
// HMMA.884 kernels for Qwen4-35B-A3B (Q4S) dense & HyperConnection projections on 1Cat's
// in-place QPN8 layout ([K, N_pad] u8 + [N_pad] fp16 s16 = scale*256 + [N_pad] fp32 s32).
//
// Kernels provided:
//   1. q4s_fp8_linear        : Single-pass HMMA.884 M=1..64 (FP16 or FP32 out, N_out <= N_pad),
//                              including WK<=4 configs for small-K (K=128 shared down_proj).
//   2. q4s_fp8_prefill2d     : Single-pass 2D-tiled HMMA.884 M>64 linear & split output
//                              (zero DRAM dequant round-trip, zero register spills).
//   3. q4s_fp8_gdn_input_split: 1-launch fused QPN8 qkv|z [M,2048]+[M,1024] + FP16 b|a [M,8]+[M,8]
//                              for M=1..64, plus coalesced q4s_fp16_ba_split for M=65..256.
//   4. q4s_fp8_qsa_input     : 1-launch fused packed QPN8 qkv|idx_qk [M,2560|3072]+[M,640] (M=1..64).
//   5. q4s_fp8_hc_down_silu  : Split-K (SK=8) QPN8 HC down (8192->260|256, pad 288|256) +
//                              deterministic L2 reduce + exact FP16 boundary + silu(v/4) & inj split.
//   6. q4s_fp8_hc_up_mix     : 1-launch branch-parallel QPN8 HC up (256->8192) + exact FP16 gate
//                              boundary + 0.25*sum_{b=0..3} sigmoid(gate[b])*x[b] for M=1..256
//                              (zero [M, 8192] gate tensor DRAM traffic!).
//   7. q4s_fp8_dequant_qpn8  : Coalesced QPN8 [K, N_pad] u8 -> row-major [N_out, K] FP16 unpacker
//                              into reusable scratch for M>64/M>1024 cuBLAS prefill.
//   8. q4s_fp8_pack_qpn8     : Exact QPN8 packer fallback matching fp8_qpn8_prepare_sm70.
//
// Call init(device_index) once per device outside CUDA graph capture to pre-configure SMEM carveouts.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace {

constexpr int CH8 = 1024;  // bytes per (32-column tile, 32-k chunk) in QPN8 layout
constexpr int MAX_DEVS = 32;

inline bool is_aligned(const torch::Tensor& t, size_t align) {
  return t.numel() == 0 || (reinterpret_cast<uintptr_t>(t.data_ptr()) & (align - 1u)) == 0u;
}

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

__device__ __forceinline__ uint4 ldg16nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 lda16(const void* p) {
  return __ldg(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ void bar_sync_n(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

// Bytes 0 and 2 of p (OCP FP8 E4M3FN) -> fp16x2 = exact E4M3FN * 2^-8.
__device__ __forceinline__ unsigned f8x2(unsigned p) {
  return ((p << 8) & 0x80008000u) | ((p << 7) & 0x3F803F80u);
}

__device__ __forceinline__ __half2 scale_f8x2_fp32(unsigned p, float sc) {
  const __half2 h = *reinterpret_cast<const __half2*>(&p);
  const float2 f = __half22float2(h);
  return __floats2half2_rn(f.x * sc, f.y * sc);
}

__device__ __forceinline__ void h8f(const uint4& u, float* f) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

template <class KernelFn>
void configure_smem_once(KernelFn fn, int nth, int smem, int dev, cudaStream_t st,
                         std::once_flag (&flags)[MAX_DEVS]) {
  TORCH_CHECK(dev >= 0 && dev < MAX_DEVS, "q4s_fp8_dense: device index out of range [0, 32)");
  std::call_once(flags[dev], [&]() {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    TORCH_CHECK(cudaStreamIsCapturing(st, &cap) == cudaSuccess);
    TORCH_CHECK(cap == cudaStreamCaptureStatusNone,
                "q4s_fp8_dense: call init() before CUDA graph capture");
    TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess);
    TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess);
    int occ = 0;
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, nth, smem) == cudaSuccess);
    const int pct = std::min(100, (int)((100LL * std::max(occ, 1) * smem + 98303) / 98304));
    TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct) == cudaSuccess);
  });
}

// ===========================================================================
// 1. Single-pass M=1..64 HMMA.884 QPN8 W8A16 tile (linear / split / GDN+ba)
// ===========================================================================
template <int RB, int CB, int WK, int NCOL, int NROW, int PR>
struct KP8 {
  static constexpr int NCW = WK * NCOL * NROW;
  static constexpr int RBT = RB * NROW;
  static constexpr int R8 = RBT * 8;
  static constexpr int NR = RB * CB * 8;
  static constexpr int TS = NROW * NR * 32;
  static constexpr int AB = RBT * 512;
  static constexpr int REDB = NCOL * TS * 4 * (PR ? WK : 1);
  static constexpr int RING = WK * 2 * AB;
  static constexpr int SMEM = REDB > RING ? REDB : RING;
  static constexpr int NTH = 32 * NCW;
};

template <int RB, int CB, class AGet>
__device__ __forceinline__ void chunk8_episcale(
    const uint4 (&w)[CB][2], AGet aget, float (&acc)[RB][CB][8]) {
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    uint4 a[RB];
#pragma unroll
    for (int rb = 0; rb < RB; rb++) a[rb] = aget(jj, rb);
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
      const uint4& g = w[cb][jj >> 1];
      const unsigned qx = (jj & 1) ? g.z : g.x;
      const unsigned qy = (jj & 1) ? g.w : g.y;
      const unsigned p0 = f8x2(__byte_perm(qx, qy, 0x0400));
      const unsigned p1 = f8x2(__byte_perm(qx, qy, 0x0501));
      const unsigned p2 = f8x2(__byte_perm(qx, qy, 0x0602));
      const unsigned p3 = f8x2(__byte_perm(qx, qy, 0x0703));
#pragma unroll
      for (int rb = 0; rb < RB; rb++) {
        mma884(acc[rb][cb], a[rb].x, a[rb].y, p0, p1);
      }
#pragma unroll
      for (int rb = 0; rb < RB; rb++) {
        mma884(acc[rb][cb], a[rb].z, a[rb].w, p2, p3);
      }
    }
  }
}

template <int RB, int CB, int WK, int NCOL, int NROW, int PR, int OUT_F32, int SPLIT_OUT>
__device__ __forceinline__ void fp8_tile_core(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ X,
    const __half* __restrict__ S16,
    const float* __restrict__ S32,
    void* __restrict__ Y_raw,
    __half* __restrict__ Y2,
    int split_col,
    int M,
    int N_out,
    int K,
    int bx,
    uint8_t* sm,
    int zero) {
  using P = KP8<RB, CB, WK, NCOL, NROW, PR>;
  static_assert(WK <= 14 && (RB * NROW) % (NCOL * NROW) == 0,
                "named barriers 1..WK, whole staging pieces");
  constexpr int NCW = P::NCW;
  constexpr int R8 = P::R8;
  constexpr int NR = P::NR;
  constexpr int AB = P::AB;
  constexpr int G = NCOL * NROW;
  constexpr int NPC = P::RBT / G;

  float* red = reinterpret_cast<float*>(sm);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int NC = K / 32;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int wk = warp % WK;
  const int gi = (warp / WK) % NCOL;
  const int gr = warp / (WK * NCOL);
  const int t = bx * NCOL + gi;
  const int s0 = NC * wk / WK;
  const int n = NC * (wk + 1) / WK - s0;
  const unsigned zmask = (unsigned)zero;

  const uint8_t* wp = W + ((size_t)t * CB * NC + s0) * CH8 + lane * 16;
  const size_t cbs = (size_t)NC * CH8;

  float acc[RB][CB][8];
#pragma unroll
  for (int i = 0; i < RB; i++)
#pragma unroll
    for (int j = 0; j < CB; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) acc[i][j][e] = 0.f;

  unsigned xr = 0;
  auto ldw = [&](uint4 (&w)[CB][2], int i, unsigned dep) {
    const uint8_t* pw = wp + (size_t)i * CH8 + dep;
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
      w[cb][0] = ldg16na(pw + cb * cbs);
      w[cb][1] = ldg16na(pw + cb * cbs + 512);
    }
  };

  const int gidx = gr * NCOL + gi;
  uint8_t* abuf = sm + (size_t)wk * 2 * AB;
  uint4 wA[CB][2], wB[CB][2], stg[NPC];
  auto slice_bar = [&]() {
    if (G > 1)
      bar_sync_n(1 + wk, G * 32);
    else
      __syncwarp();
  };
  auto ldx = [&](int i, unsigned dep) {
    const int ch = s0 + i;
#pragma unroll
    for (int q = 0; q < NPC; q++) {
      const int u = (q * G + gidx) * 32 + lane;
      const int row = min(u >> 2, M - 1);
      const int jj = u & 3;
      stg[q] = lda16(reinterpret_cast<const uint8_t*>(X + (size_t)row * K + ch * 32 + jj * 8) + dep);
    }
  };
  auto stx = [&](int i) {
    uint8_t* pb = abuf + (i & 1) * AB;
#pragma unroll
    for (int q = 0; q < NPC; q++) {
      const int u = (q * G + gidx) * 32 + lane;
      *reinterpret_cast<uint4*>(pb + ((u & 3) * R8 + (u >> 2)) * 16) = stg[q];
    }
  };
  auto touch = [&](const uint4 (&w)[CB][2]) {
    unsigned x = __float_as_uint(acc[RB - 1][CB - 1][7]);
#pragma unroll
    for (int cb = 0; cb < CB; cb++) x ^= w[cb][0].x ^ w[cb][1].x;
#pragma unroll
    for (int q = 0; q < NPC; q++) x ^= stg[q].x;
    xr ^= x;
    return x & zmask;
  };
  auto step = [&](const uint4 (&wc)[CB][2], uint4 (&wn)[CB][2], int i, unsigned& dep) {
    const int inx = min(i + 1, n - 1);
    ldw(wn, inx, dep);
    ldx(inx, dep);
    const uint8_t* ap = abuf + (i & 1) * AB + (gr * RB * 8 + rin) * 16;
    chunk8_episcale<RB, CB>(
        wc,
        [&](int jj, int rb) {
          return *reinterpret_cast<const uint4*>(ap + (jj * R8 + rb * 8) * 16);
        },
        acc);
    dep = touch(wn);
    stx(i + 1);
    slice_bar();
  };

  if (n > 0) {
    ldw(wA, 0, 0u);
    ldx(0, 0u);
    unsigned dep = touch(wA);
    stx(0);
    slice_bar();
    int i = 0;
    for (; i + 2 <= n; i += 2) {
      step(wA, wB, i, dep);
      step(wB, wA, i + 1, dep);
    }
    if (i < n) step(wA, wB, i, dep);
  }
  bar_sync_n(15, NCW * 32);
  if (xr == 0x9E3779B9u && zero == 1) {
    if constexpr (OUT_F32)
      reinterpret_cast<float*>(Y_raw)[0] = 0.f;
    else
      reinterpret_cast<__half*>(Y_raw)[0] = __float2half(0.f);
  }

  constexpr int SLAB = NCOL * P::TS;
  if constexpr (PR) {
    float* rt = red + wk * SLAB + (gi * NROW + gr) * NR * 32;
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
      for (int j = 0; j < CB; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) rt[((i * CB + j) * 8 + e) * 32 + lane] = acc[i][j][e];
    bar_sync_n(15, NCW * 32);
  } else {
    float* rt = red + (gi * NROW + gr) * NR * 32;
    for (int w = 0; w < WK; w++) {
      if (wk == w)
#pragma unroll
        for (int i = 0; i < RB; i++)
#pragma unroll
          for (int j = 0; j < CB; j++)
#pragma unroll
            for (int e = 0; e < 8; e++) {
              float& r = rt[((i * CB + j) * 8 + e) * 32 + lane];
              r = w ? r + acc[i][j][e] : acc[i][j][e];
            }
      bar_sync_n(15, NCW * 32);
    }
  }

  auto rv = [&](int idx) {
    float v = red[idx];
    if constexpr (PR) {
#pragma unroll
      for (int w = 1; w < WK; w++) v += red[w * SLAB + idx];
    }
    return v;
  };
  auto ridx = [&](int c, int row, int col) {
    const int grr = row / (RB * 8);
    const int lrow = row % (RB * 8);
    const int rb = lrow >> 3;
    const int r8 = lrow & 7;
    const int cb = col >> 5;
    const int cc = col & 31;
    const int q = cc >> 3;
    const int cq = cc & 7;
    const int l = (r8 & 1) | (cq & 2) | (q << 2) | (((r8 >> 2) & 1) << 4);
    const int e = (r8 & 2) | (cq & 4) | (cq & 1);
    return (c * NROW + grr) * NR * 32 + ((rb * CB + cb) * 8 + e) * 32 + l;
  };

  constexpr int TC = 32 * CB;
  const int rows = min(M, R8);
  for (int idx = threadIdx.x; idx < NCOL * rows * (TC / 2); idx += NCW * 32) {
    const int c = idx / (rows * (TC / 2));
    const int rr = idx % (rows * (TC / 2));
    const int row = rr / (TC / 2);
    const int col = (rr % (TC / 2)) * 2;
    const int gcol = (bx * NCOL + c) * TC + col;
    if (gcol >= N_out) continue;

    if constexpr (OUT_F32) {
      const float s0_v = S32[gcol] * 256.f;
      const float s1_v = S32[gcol + 1] * 256.f;
      const float v0 = rv(ridx(c, row, col)) * s0_v;
      const float v1 = rv(ridx(c, row, col + 1)) * s1_v;
      float* yp = reinterpret_cast<float*>(Y_raw) + (size_t)row * N_out + gcol;
      if (gcol + 1 < N_out) {
        *reinterpret_cast<float2*>(yp) = make_float2(v0, v1);
      } else {
        yp[0] = v0;
      }
    } else if constexpr (SPLIT_OUT) {
      const __half2 s = *reinterpret_cast<const __half2*>(S16 + gcol);
      const float v0 = rv(ridx(c, row, col)) * __low2float(s);
      const float v1 = rv(ridx(c, row, col + 1)) * __high2float(s);
      const int n2 = N_out - split_col;
      __half* yp = (gcol < split_col)
          ? (reinterpret_cast<__half*>(Y_raw) + (size_t)row * split_col + gcol)
          : (Y2 + (size_t)row * n2 + (gcol - split_col));
      *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
    } else {
      const __half2 s = *reinterpret_cast<const __half2*>(S16 + gcol);
      const float v0 = rv(ridx(c, row, col)) * __low2float(s);
      const float v1 = rv(ridx(c, row, col + 1)) * __high2float(s);
      __half* yp = reinterpret_cast<__half*>(Y_raw) + (size_t)row * N_out + gcol;
      if (gcol + 1 < N_out) {
        *reinterpret_cast<__half2*>(yp) = __floats2half2_rn(v0, v1);
      } else {
        yp[0] = __float2half_rn(v0);
      }
    }
  }
}

template <int RB, int CB, int WK, int NCOL, int NROW, int MB, int PR, int OUT_F32, int SPLIT_OUT>
__global__ void __launch_bounds__(KP8<RB, CB, WK, NCOL, NROW, PR>::NTH, MB)
k_q4s_fp8_linear(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ X,
    const __half* __restrict__ S16,
    const float* __restrict__ S32,
    void* __restrict__ Y_raw,
    __half* __restrict__ Y2,
    int split_col,
    int M,
    int N_out,
    int K,
    int zero) {
  extern __shared__ __align__(16) uint8_t sm[];
  fp8_tile_core<RB, CB, WK, NCOL, NROW, PR, OUT_F32, SPLIT_OUT>(
      W, X, S16, S32, Y_raw, Y2, split_col, M, N_out, K, blockIdx.x, sm, zero);
}

template <int RB, int CB, int WK, int NCOL, int NROW, int MB, int PR, int OUT_F32, int SPLIT_OUT>
void init_linear_dev(int dev, cudaStream_t st) {
  using P = KP8<RB, CB, WK, NCOL, NROW, PR>;
  auto fn = k_q4s_fp8_linear<RB, CB, WK, NCOL, NROW, MB, PR, OUT_F32, SPLIT_OUT>;
  static std::once_flag flags[MAX_DEVS];
  configure_smem_once(fn, P::NTH, P::SMEM, dev, st, flags);
}

template <int RB, int CB, int WK, int NCOL, int NROW, int MB, int PR, int OUT_F32, int SPLIT_OUT>
void launch_linear(
    const uint8_t* W,
    const __half* X,
    const __half* S16,
    const float* S32,
    void* Y,
    __half* Y2,
    int split_col,
    int M,
    int N_pad,
    int N_out,
    int K,
    int dev,
    cudaStream_t st) {
  using P = KP8<RB, CB, WK, NCOL, NROW, PR>;
  auto fn = k_q4s_fp8_linear<RB, CB, WK, NCOL, NROW, MB, PR, OUT_F32, SPLIT_OUT>;
  init_linear_dev<RB, CB, WK, NCOL, NROW, MB, PR, OUT_F32, SPLIT_OUT>(dev, st);
  const int cta_cols = 32 * CB * NCOL;
  TORCH_CHECK(N_pad % cta_cols == 0, "q4s_fp8_linear: N_pad must be a multiple of CTA columns");
  fn<<<N_pad / cta_cols, P::NTH, P::SMEM, st>>>(W, X, S16, S32, Y, Y2, split_col, M, N_out, K, 0);
}

using InitFn = void (*)(int, cudaStream_t);
using LaunchLinFn = void (*)(
    const uint8_t*, const __half*, const __half*, const float*,
    void*, __half*, int, int, int, int, int, int, cudaStream_t);

struct LinCfg {
  int r8;
  int cols;
  const char* name;
  InitFn init_f16;
  InitFn init_f32;
  InitFn init_split;
  LaunchLinFn fn_f16;
  LaunchLinFn fn_f32;
  LaunchLinFn fn_split;
};

#define LIN_CF(R8, COLS, NAME, RB, CB, WK, NCOL, NROW, MB, PR) \
  {R8, COLS, NAME,                                             \
   init_linear_dev<RB, CB, WK, NCOL, NROW, MB, PR, 0, 0>,      \
   init_linear_dev<RB, CB, WK, NCOL, NROW, MB, PR, 1, 0>,      \
   init_linear_dev<RB, CB, WK, NCOL, NROW, MB, PR, 0, 1>,      \
   launch_linear<RB, CB, WK, NCOL, NROW, MB, PR, 0, 0>,        \
   launch_linear<RB, CB, WK, NCOL, NROW, MB, PR, 1, 0>,        \
   launch_linear<RB, CB, WK, NCOL, NROW, MB, PR, 0, 1>}

const LinCfg LIN_CFGS[] = {
    LIN_CF(8,  32,  "1x1 wk8 col1 pr",      1, 1, 8, 1, 1, 2, 1),  // 0
    LIN_CF(8,  32,  "1x1 wk4 col1 pr",      1, 1, 4, 1, 1, 4, 1),  // 1 (small K=128)
    LIN_CF(16, 32,  "2x1 wk8 col1 pr",      2, 1, 8, 1, 1, 2, 1),  // 2
    LIN_CF(16, 32,  "2x1 wk4 col1 pr",      2, 1, 4, 1, 1, 2, 1),  // 3 (small K=128)
    LIN_CF(16, 64,  "2x1 wk8 col2 pr",      2, 1, 8, 2, 1, 1, 1),  // 4
    LIN_CF(16, 64,  "2x1 wk4 col2 pr",      2, 1, 4, 2, 1, 2, 1),  // 5
    LIN_CF(32, 32,  "4x1 wk4 col1 pr",      4, 1, 4, 1, 1, 2, 1),  // 6
    LIN_CF(32, 32,  "4x1 wk8 col1 pr0",     4, 1, 8, 1, 1, 1, 0),  // 7
    LIN_CF(32, 64,  "4x1 wk4 col2 pr",      4, 1, 4, 2, 1, 2, 1),  // 8
    LIN_CF(48, 32,  "6x1 wk4 col1 pr",      6, 1, 4, 1, 1, 1, 1),  // 9
    LIN_CF(48, 64,  "6x1 wk4 col2 pr",      6, 1, 4, 2, 1, 1, 1),  // 10
    LIN_CF(64, 32,  "4x1 wk4 col1 row2 pr", 4, 1, 4, 1, 2, 1, 1),  // 11
    LIN_CF(64, 64,  "4x1 wk3 col2 row2 pr", 4, 1, 3, 2, 2, 1, 1),  // 12
    LIN_CF(64, 64,  "4x1 wk2 col2 row2 pr", 4, 1, 2, 2, 2, 2, 1),  // 13
    LIN_CF(64, 128, "8x1 wk2 col4 pr0",     8, 1, 2, 4, 1, 1, 0),  // 14 (lm_head)
};
#undef LIN_CF
constexpr int NLIN_CFG = sizeof(LIN_CFGS) / sizeof(LIN_CFGS[0]);

// ===========================================================================
// 2. Single-launch fused GDN input (QPN8 qkv|z + FP16 b|a) for M=1..64
// ===========================================================================
constexpr int BA_NPB = 2;  // 2 output rows per b/a CTA (Q4S: 16 rows -> 8 CTAs)
constexpr int BA_RPB = 8;  // 8 tokens per pass inside each b/a CTA

template <int NTH>
__device__ __forceinline__ void ba_block(
    const __half* __restrict__ X,
    const __half* __restrict__ Wba,
    __half* __restrict__ B,
    __half* __restrict__ A,
    int M,
    int K,
    int heads,
    int cta,
    uint8_t* sm) {
  constexpr int NW = NTH / 32;
  float* red = reinterpret_cast<float*>(sm);  // [NW][BA_NPB * BA_RPB]
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wp = t >> 5;
  const int n0 = cta * BA_NPB;
  const int n_total = 2 * heads;
  const int KV = K / 8;

  for (int r0 = 0; r0 < M; r0 += BA_RPB) {
    float acc[BA_NPB][BA_RPB];
#pragma unroll
    for (int j = 0; j < BA_NPB; j++)
#pragma unroll
      for (int r = 0; r < BA_RPB; r++) acc[j][r] = 0.f;

    for (int v = t; v < KV; v += NTH) {
      float wf[BA_NPB][8];
#pragma unroll
      for (int j = 0; j < BA_NPB; j++) {
        const int row_w = min(n0 + j, n_total - 1);
        h8f(__ldg(reinterpret_cast<const uint4*>(Wba + (size_t)row_w * K) + v), wf[j]);
      }
#pragma unroll
      for (int r = 0; r < BA_RPB; r++) {
        float xf[8];
        h8f(__ldg(reinterpret_cast<const uint4*>(X + (size_t)min(r0 + r, M - 1) * K) + v), xf);
#pragma unroll
        for (int j = 0; j < BA_NPB; j++)
#pragma unroll
          for (int e = 0; e < 8; e++) acc[j][r] = fmaf(xf[e], wf[j][e], acc[j][r]);
      }
    }
#pragma unroll
    for (int j = 0; j < BA_NPB; j++) {
#pragma unroll
      for (int r = 0; r < BA_RPB; r++) {
        float v = acc[j][r];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[wp * BA_NPB * BA_RPB + j * BA_RPB + r] = v;
      }
    }
    __syncthreads();
    if (t < BA_NPB * BA_RPB) {
      const int j = t / BA_RPB;
      const int r = t % BA_RPB;
      const int n = n0 + j;
      const int row = r0 + r;
      if (row < M && n < n_total) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) v += red[w * BA_NPB * BA_RPB + t];
        if (n < heads)
          B[(size_t)row * heads + n] = __float2half_rn(v);
        else
          A[(size_t)row * heads + (n - heads)] = __float2half_rn(v);
      }
    }
    __syncthreads();
  }
}

template <int RB, int CB, int WK, int NCOL, int NROW, int MB, int PR>
__global__ void __launch_bounds__(KP8<RB, CB, WK, NCOL, NROW, PR>::NTH, MB)
k_q4s_gdn_in_split(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ X,
    const __half* __restrict__ S16,
    __half* __restrict__ Yqkv,
    __half* __restrict__ Yz,
    int split_col,
    int M,
    int N_out,
    int K,
    const __half* __restrict__ Wba,
    __half* __restrict__ B,
    __half* __restrict__ A,
    int heads,
    int nba,
    int zero) {
  using P = KP8<RB, CB, WK, NCOL, NROW, PR>;
  static_assert(P::SMEM >= (P::NTH / 32) * BA_NPB * BA_RPB * 4,
                "b/a reduction must fit within QPN8 tile SMEM");
  extern __shared__ __align__(16) uint8_t sm[];
  if ((int)blockIdx.x < nba) {
    ba_block<P::NTH>(X, Wba, B, A, M, K, heads, blockIdx.x, sm);
  } else {
    fp8_tile_core<RB, CB, WK, NCOL, NROW, PR, 0, 1>(
        W, X, S16, nullptr, Yqkv, Yz, split_col, M, N_out, K, blockIdx.x - nba, sm, zero);
  }
}

template <int RB, int CB, int WK, int NCOL, int NROW, int MB, int PR>
void init_gdn_dev(int dev, cudaStream_t st) {
  using P = KP8<RB, CB, WK, NCOL, NROW, PR>;
  auto fn = k_q4s_gdn_in_split<RB, CB, WK, NCOL, NROW, MB, PR>;
  static std::once_flag flags[MAX_DEVS];
  configure_smem_once(fn, P::NTH, P::SMEM, dev, st, flags);
}

template <int RB, int CB, int WK, int NCOL, int NROW, int MB, int PR>
void launch_gdn(
    const uint8_t* W, const __half* X, const __half* S16,
    __half* Yq, __half* Yz, int split_col, int M, int N_pad, int N_out, int K,
    const __half* Wba, __half* B, __half* A, int heads, int nba,
    int dev, cudaStream_t st) {
  using P = KP8<RB, CB, WK, NCOL, NROW, PR>;
  auto fn = k_q4s_gdn_in_split<RB, CB, WK, NCOL, NROW, MB, PR>;
  init_gdn_dev<RB, CB, WK, NCOL, NROW, MB, PR>(dev, st);
  const int cta_cols = 32 * CB * NCOL;
  TORCH_CHECK(N_pad % cta_cols == 0, "q4s_gdn_in_split: N_pad must be a multiple of CTA cols");
  fn<<<nba + N_pad / cta_cols, P::NTH, P::SMEM, st>>>(
      W, X, S16, Yq, Yz, split_col, M, N_out, K, Wba, B, A, heads, nba, 0);
}

using LaunchGdnFn = void (*)(
    const uint8_t*, const __half*, const __half*, __half*, __half*,
    int, int, int, int, int, const __half*, __half*, __half*, int, int, int, cudaStream_t);

struct GdnCfg {
  int r8;
  int cols;
  const char* name;
  InitFn init_fn;
  LaunchGdnFn fn;
};

#define GDN_CF(R8, COLS, NAME, RB, CB, WK, NCOL, NROW, MB, PR) \
  {R8, COLS, NAME, init_gdn_dev<RB, CB, WK, NCOL, NROW, MB, PR>, launch_gdn<RB, CB, WK, NCOL, NROW, MB, PR>}

const GdnCfg GDN_CFGS[] = {
    GDN_CF(8,  32, "1x1 wk8 col1 pr",      1, 1, 8, 1, 1, 2, 1),  // 0
    GDN_CF(16, 32, "2x1 wk8 col1 pr",      2, 1, 8, 1, 1, 2, 1),  // 1
    GDN_CF(16, 64, "2x1 wk8 col2 pr",      2, 1, 8, 2, 1, 1, 1),  // 2
    GDN_CF(32, 32, "4x1 wk8 col1 pr0",     4, 1, 8, 1, 1, 1, 0),  // 3
    GDN_CF(32, 64, "4x1 wk4 col2 pr",      4, 1, 4, 2, 1, 2, 1),  // 4
    GDN_CF(48, 32, "6x1 wk4 col1 pr",      6, 1, 4, 1, 1, 1, 1),  // 5
    GDN_CF(48, 64, "6x1 wk4 col2 pr",      6, 1, 4, 2, 1, 1, 1),  // 6
    GDN_CF(64, 32, "4x1 wk4 col1 row2 pr", 4, 1, 4, 1, 2, 1, 1),  // 7
    GDN_CF(64, 64, "4x1 wk3 col2 row2 pr", 4, 1, 3, 2, 2, 1, 1),  // 8
};
#undef GDN_CF
constexpr int NGDN_CFG = sizeof(GDN_CFGS) / sizeof(GDN_CFGS[0]);

// Coalesced standalone FP16 b/a projection + split for M=65..256 (avoids split copies).
__global__ void k_q4s_fp16_ba_split(
    const __half* __restrict__ X,
    const __half* __restrict__ Wba,
    __half* __restrict__ B,
    __half* __restrict__ A,
    int M,
    int K,
    int heads) {
  constexpr int NTH = 128;
  constexpr int NW = NTH / 32;
  __shared__ float red[NW * BA_NPB * BA_RPB];
  const int row0 = blockIdx.y * 32;
  const int row_end = min(row0 + 32, M);
  const int cta = blockIdx.x;
  const int t = threadIdx.x;
  const int lane = t & 31;
  const int wp = t >> 5;
  const int n0 = cta * BA_NPB;
  const int n_total = 2 * heads;
  const int KV = K / 8;

  for (int r0 = row0; r0 < row_end; r0 += BA_RPB) {
    float acc[BA_NPB][BA_RPB];
#pragma unroll
    for (int j = 0; j < BA_NPB; j++)
#pragma unroll
      for (int r = 0; r < BA_RPB; r++) acc[j][r] = 0.f;

    for (int v = t; v < KV; v += NTH) {
      float wf[BA_NPB][8];
#pragma unroll
      for (int j = 0; j < BA_NPB; j++) {
        const int row_w = min(n0 + j, n_total - 1);
        h8f(__ldg(reinterpret_cast<const uint4*>(Wba + (size_t)row_w * K) + v), wf[j]);
      }
#pragma unroll
      for (int r = 0; r < BA_RPB; r++) {
        float xf[8];
        h8f(__ldg(reinterpret_cast<const uint4*>(X + (size_t)min(r0 + r, row_end - 1) * K) + v), xf);
#pragma unroll
        for (int j = 0; j < BA_NPB; j++)
#pragma unroll
          for (int e = 0; e < 8; e++) acc[j][r] = fmaf(xf[e], wf[j][e], acc[j][r]);
      }
    }
#pragma unroll
    for (int j = 0; j < BA_NPB; j++) {
#pragma unroll
      for (int r = 0; r < BA_RPB; r++) {
        float v = acc[j][r];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[wp * BA_NPB * BA_RPB + j * BA_RPB + r] = v;
      }
    }
    __syncthreads();
    if (t < BA_NPB * BA_RPB) {
      const int j = t / BA_RPB;
      const int r = t % BA_RPB;
      const int n = n0 + j;
      const int row = r0 + r;
      if (row < row_end && n < n_total) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; w++) v += red[w * BA_NPB * BA_RPB + t];
        if (n < heads)
          B[(size_t)row * heads + n] = __float2half_rn(v);
        else
          A[(size_t)row * heads + (n - heads)] = __float2half_rn(v);
      }
    }
    __syncthreads();
  }
}

// ===========================================================================
// 3. 2D-tiled single-pass QPN8 HMMA.884 prefill kernel (M > 64, linear & split)
// ===========================================================================
template <int RB, int CB, int HALF, int STRIDE>
__device__ __forceinline__ void chunk8_half_2d(
    const uint4 (&w)[CB], const uint4* __restrict__ ap, float (&acc)[RB][CB][8]) {
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const int jj = HALF * 2 + j;
    unsigned b0[CB], b1[CB], b2[CB], b3[CB];
#pragma unroll
    for (int cb = 0; cb < CB; cb++) {
      const unsigned qx = j ? w[cb].z : w[cb].x;
      const unsigned qy = j ? w[cb].w : w[cb].y;
      b0[cb] = f8x2(__byte_perm(qx, qy, 0x0400));
      b1[cb] = f8x2(__byte_perm(qx, qy, 0x0501));
      b2[cb] = f8x2(__byte_perm(qx, qy, 0x0602));
      b3[cb] = f8x2(__byte_perm(qx, qy, 0x0703));
    }
    const uint4* apj = ap + jj * STRIDE;
    uint4 a_cur = apj[0];
#pragma unroll
    for (int rb = 0; rb < RB; rb++) {
      uint4 a_nxt;
      if (rb + 1 < RB) a_nxt = apj[(rb + 1) * 8];
#pragma unroll
      for (int cb = 0; cb < CB; cb++) {
        mma884(acc[rb][cb], a_cur.x, a_cur.y, b0[cb], b1[cb]);
        mma884(acc[rb][cb], a_cur.z, a_cur.w, b2[cb], b3[cb]);
      }
      if (rb + 1 < RB) a_cur = a_nxt;
    }
  }
}

template <int WM, int WN, int RB, int CB>
struct SP8 {
  static constexpr int NW = WM * WN;
  static constexpr int NTH = NW * 32;
  static constexpr int BM = WM * RB * 8;
  static constexpr int BN = WN * CB * 32;
  static constexpr int STRIDE = BM + 2;
  static constexpr int STAGE_U4 = 4 * STRIDE;
  static constexpr int SMEM_A = 2 * STAGE_U4 * 16;
  static constexpr int SMEM_EPI = NW * 512;
  static constexpr int SMEM = SMEM_A > SMEM_EPI ? SMEM_A : SMEM_EPI;
  static constexpr int NPC = (BM * 4) / NTH;
  static_assert((BM * 4) % NTH == 0 && NPC >= 1, "NTH must evenly divide BM * 4");
  static_assert(CB == 1 || CB == 2, "CB must be 1 or 2");
};

template <int WM, int WN, int RB, int CB, int MB, int HALF_PIPE, int SPLIT_OUT>
__global__ void __launch_bounds__(SP8<WM, WN, RB, CB>::NTH, MB)
k_q4s_fp8_prefill2d(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ X,
    const __half* __restrict__ S16,
    __half* __restrict__ Y,
    __half* __restrict__ Y2,
    int split_col,
    int M,
    int N_pad,
    int N_out,
    int K,
    int gridM,
    int zero) {
  using P = SP8<WM, WN, RB, CB>;
  constexpr int NTH = P::NTH, BM = P::BM, STRIDE = P::STRIDE;
  constexpr int STAGE_U4 = P::STAGE_U4, NPC = P::NPC;
  extern __shared__ __align__(16) uint8_t sm[];
  uint4* sA = reinterpret_cast<uint4*>(sm);

  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int wn = warp % WN, wm = warp / WN;

  const int bm = blockIdx.x % gridM;
  const int bn = blockIdx.x / gridM;

  const int NC = K / 32;
  const int NT = N_pad / 32;
  const int row0_cta = bm * BM;
  const int row0_warp = wm * RB * 8;
  const int p0 = (bn * WN + wn) * CB;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const unsigned zmask = (unsigned)zero;

  const uint8_t* wp0 = W + (size_t)min(p0, NT - 1) * NC * CH8 + lane * 16;
  const size_t cbs = (CB > 1 && (p0 + 1) < NT) ? (size_t)NC * CH8 : 0;

  float acc[RB][CB][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++)
#pragma unroll
    for (int cb = 0; cb < CB; cb++)
#pragma unroll
      for (int e = 0; e < 8; e++) acc[rb][cb][e] = 0.f;

  uint4 stg[NPC];
  unsigned xr = 0;

  auto ldx = [&](int ch, unsigned dep) {
#pragma unroll
    for (int q = 0; q < NPC; q++) {
      const int u = q * NTH + tid;
      const int row = u >> 2, jj = u & 3;
      const int grow = row0_cta + row;
      if (grow < M) {
        stg[q] = lda16(reinterpret_cast<const uint8_t*>(X + (size_t)grow * K + ch * 32 + jj * 8) + dep);
      } else {
        stg[q] = make_uint4(0, 0, 0, 0);
      }
    }
  };

  auto stx = [&](int stage) {
    uint4* dst = sA + stage * STAGE_U4;
#pragma unroll
    for (int q = 0; q < NPC; q++) {
      const int u = q * NTH + tid;
      const int row = u >> 2, jj = u & 3;
      dst[jj * STRIDE + row] = stg[q];
    }
  };

  if constexpr (HALF_PIPE == 0) {
    uint4 wA0[CB], wA1[CB], wB0[CB], wB1[CB];
    auto ldw = [&](uint4 (&w0)[CB], uint4 (&w1)[CB], int ch, unsigned dep) {
      const size_t off = (size_t)ch * CH8 + dep;
#pragma unroll
      for (int cb = 0; cb < CB; cb++) {
        const uint8_t* pw = wp0 + cb * cbs + off;
        w0[cb] = ldg16nc(pw);
        w1[cb] = ldg16nc(pw + 512);
      }
    };
    auto touch = [&](const uint4 (&w0)[CB], const uint4 (&w1)[CB]) {
      unsigned x = __float_as_uint(acc[RB - 1][CB - 1][7]);
#pragma unroll
      for (int cb = 0; cb < CB; cb++) x ^= w0[cb].x ^ w1[cb].x;
#pragma unroll
      for (int q = 0; q < NPC; q++) x ^= stg[q].x;
      xr ^= x;
      return x & zmask;
    };
    auto step = [&](const uint4 (&wc0)[CB], const uint4 (&wc1)[CB],
                    uint4 (&wn0)[CB], uint4 (&wn1)[CB], int ch, int stage, unsigned& dep) {
      ldw(wn0, wn1, ch + 1, dep);
      ldx(ch + 1, dep);
      const uint4* ap = sA + stage * STAGE_U4 + row0_warp + rin;
      chunk8_half_2d<RB, CB, 0, STRIDE>(wc0, ap, acc);
      chunk8_half_2d<RB, CB, 1, STRIDE>(wc1, ap, acc);
      dep = touch(wn0, wn1);
      stx(stage ^ 1);
      __syncthreads();
    };

    ldw(wA0, wA1, 0, 0u);
    ldx(0, 0u);
    unsigned dep = touch(wA0, wA1);
    stx(0);
    __syncthreads();

    int ch = 0;
    for (; ch + 2 < NC; ch += 2) {
      step(wA0, wA1, wB0, wB1, ch, 0, dep);
      step(wB0, wB1, wA0, wA1, ch + 1, 1, dep);
    }
    if (ch + 1 < NC) {
      step(wA0, wA1, wB0, wB1, ch, 0, dep);
      const uint4* ap = sA + STAGE_U4 + row0_warp + rin;
      chunk8_half_2d<RB, CB, 0, STRIDE>(wB0, ap, acc);
      chunk8_half_2d<RB, CB, 1, STRIDE>(wB1, ap, acc);
    } else if (ch < NC) {
      const uint4* ap = sA + row0_warp + rin;
      chunk8_half_2d<RB, CB, 0, STRIDE>(wA0, ap, acc);
      chunk8_half_2d<RB, CB, 1, STRIDE>(wA1, ap, acc);
    }
  } else {
    uint4 w0[CB], w1[CB];
    auto ldw_h = [&](uint4 (&w)[CB], int ch, int half, unsigned dep) {
      const size_t off = (size_t)ch * CH8 + (half ? 512 : 0) + dep;
#pragma unroll
      for (int cb = 0; cb < CB; cb++) {
        w[cb] = ldg16nc(wp0 + cb * cbs + off);
      }
    };
    auto touch_w = [&](const uint4 (&w)[CB]) {
      unsigned x = __float_as_uint(acc[RB - 1][CB - 1][7]);
#pragma unroll
      for (int cb = 0; cb < CB; cb++) x ^= w[cb].x;
      xr ^= x;
      return x & zmask;
    };
    auto touch_wx = [&](const uint4 (&w)[CB]) {
      unsigned x = __float_as_uint(acc[RB - 1][CB - 1][7]);
#pragma unroll
      for (int cb = 0; cb < CB; cb++) x ^= w[cb].x;
#pragma unroll
      for (int q = 0; q < NPC; q++) x ^= stg[q].x;
      xr ^= x;
      return x & zmask;
    };
    auto step_h = [&](int ch, int stage, unsigned& dep) {
      ldw_h(w1, ch, 1, dep);
      const uint4* ap = sA + stage * STAGE_U4 + row0_warp + rin;
      chunk8_half_2d<RB, CB, 0, STRIDE>(w0, ap, acc);
      dep = touch_w(w1);
      ldw_h(w0, ch + 1, 0, dep);
      ldx(ch + 1, dep);
      chunk8_half_2d<RB, CB, 1, STRIDE>(w1, ap, acc);
      dep = touch_wx(w0);
      stx(stage ^ 1);
      __syncthreads();
    };
    auto tail_h = [&](int ch, int stage, unsigned& dep) {
      ldw_h(w1, ch, 1, dep);
      const uint4* ap = sA + stage * STAGE_U4 + row0_warp + rin;
      chunk8_half_2d<RB, CB, 0, STRIDE>(w0, ap, acc);
      dep = touch_w(w1);
      chunk8_half_2d<RB, CB, 1, STRIDE>(w1, ap, acc);
    };

    ldw_h(w0, 0, 0, 0u);
    ldx(0, 0u);
    unsigned dep = touch_wx(w0);
    stx(0);
    __syncthreads();

    int ch = 0;
    for (; ch + 2 < NC; ch += 2) {
      step_h(ch, 0, dep);
      step_h(ch + 1, 1, dep);
    }
    if (ch + 1 < NC) {
      step_h(ch, 0, dep);
      tail_h(ch + 1, 1, dep);
    } else if (ch < NC) {
      tail_h(ch, 0, dep);
    }
  }

  __syncthreads();
  if (xr == 0x9E3779B9u && zero == 1) Y[0] = __float2half(0.f);

  __half2* sm_ep = reinterpret_cast<__half2*>(sm) + warp * 128;
  const int r8_lo = (lane & 1) | ((lane >> 4) << 2);
  const int r8_hi = r8_lo + 2;
  const int swiz = (lane >> 4) << 1;
  const int q = (lane >> 2) & 3;
  const int col2_0 = ((q << 2) | ((lane & 2) >> 1)) ^ swiz;
  const int col2_4 = ((q << 2) | 2 | ((lane & 2) >> 1)) ^ swiz;
  const int rd_r8 = lane >> 2;
  const int rd_u = lane & 3;

#pragma unroll
  for (int cb = 0; cb < CB; cb++) {
    const int p = p0 + cb;
    if (p < NT && p * 32 < N_out) {
      const int col_lo = p * 32 + q * 8 + (lane & 2);
      const __half2 s_lo = __ldg(reinterpret_cast<const __half2*>(S16 + col_lo));
      const __half2 s_hi = __ldg(reinterpret_cast<const __half2*>(S16 + col_lo + 4));
      const float sl0 = __low2float(s_lo), sl1 = __high2float(s_lo);
      const float sh0 = __low2float(s_hi), sh1 = __high2float(s_hi);

      __half* out_base = Y;
      int out_stride = N_out;
      int tile_col0 = p * 32;
      if constexpr (SPLIT_OUT) {
        if (p * 32 < split_col) {
          out_base = Y;
          out_stride = split_col;
          tile_col0 = p * 32;
        } else {
          out_base = Y2;
          out_stride = N_out - split_col;
          tile_col0 = p * 32 - split_col;
        }
      }
      const bool vec16 = (tile_col0 + 32 <= out_stride) && ((out_stride & 7) == 0);
#pragma unroll
      for (int rb = 0; rb < RB; rb++) {
        const int m_base = row0_cta + row0_warp + rb * 8;
        sm_ep[r8_lo * 16 + col2_0] = __floats2half2_rn(acc[rb][cb][0] * sl0, acc[rb][cb][1] * sl1);
        sm_ep[r8_hi * 16 + col2_0] = __floats2half2_rn(acc[rb][cb][2] * sl0, acc[rb][cb][3] * sl1);
        sm_ep[r8_lo * 16 + col2_4] = __floats2half2_rn(acc[rb][cb][4] * sh0, acc[rb][cb][5] * sh1);
        sm_ep[r8_hi * 16 + col2_4] = __floats2half2_rn(acc[rb][cb][6] * sh0, acc[rb][cb][7] * sh1);
        __syncwarp();
        const int grow = m_base + rd_r8;
        if (grow < M) {
          uint4 v = *reinterpret_cast<const uint4*>(sm_ep + rd_r8 * 16 + rd_u * 4);
          if (rd_r8 >= 4) v = make_uint4(v.z, v.w, v.x, v.y);
          const int gcol = tile_col0 + rd_u * 8;
          if (vec16) {
            *reinterpret_cast<uint4*>(out_base + (size_t)grow * out_stride + gcol) = v;
          } else {
            const __half2* vh2 = reinterpret_cast<const __half2*>(&v);
            for (int kk = 0; kk < 4; kk++) {
              if (gcol + kk * 2 + 1 < out_stride) {
                *reinterpret_cast<__half2*>(out_base + (size_t)grow * out_stride + gcol + kk * 2) = vh2[kk];
              }
            }
          }
        }
        __syncwarp();
      }
    }
  }
}

template <int WM, int WN, int RB, int CB, int MB, int HALF_PIPE, int SPLIT_OUT>
void init_pf2d_dev(int dev, cudaStream_t st) {
  using P = SP8<WM, WN, RB, CB>;
  auto fn = k_q4s_fp8_prefill2d<WM, WN, RB, CB, MB, HALF_PIPE, SPLIT_OUT>;
  static std::once_flag flags[MAX_DEVS];
  configure_smem_once(fn, P::NTH, P::SMEM, dev, st, flags);
}

template <int WM, int WN, int RB, int CB, int MB, int HALF_PIPE, int SPLIT_OUT>
void launch_pf2d(
    const uint8_t* W, const __half* X, const __half* S16,
    __half* Y, __half* Y2, int split_col,
    int M, int N_pad, int N_out, int K, int dev, cudaStream_t st) {
  using P = SP8<WM, WN, RB, CB>;
  auto fn = k_q4s_fp8_prefill2d<WM, WN, RB, CB, MB, HALF_PIPE, SPLIT_OUT>;
  init_pf2d_dev<WM, WN, RB, CB, MB, HALF_PIPE, SPLIT_OUT>(dev, st);
  const int gridM = (M + P::BM - 1) / P::BM;
  const int gridN = (N_pad + P::BN - 1) / P::BN;
  fn<<<gridM * gridN, P::NTH, P::SMEM, st>>>(
      W, X, S16, Y, Y2, split_col, M, N_pad, N_out, K, gridM, 0);
}

using LaunchPf2dFn = void (*)(
    const uint8_t*, const __half*, const __half*, __half*, __half*,
    int, int, int, int, int, int, cudaStream_t);

struct Pf2dCfg {
  int bm;
  int bn;
  const char* name;
  InitFn init_lin;
  InitFn init_split;
  LaunchPf2dFn fn_lin;
  LaunchPf2dFn fn_split;
};

#define PF2D(NAME, WM, WN, RB, CB, MB, HP) \
  {(WM) * (RB) * 8, (WN) * (CB) * 32, NAME, \
   init_pf2d_dev<WM, WN, RB, CB, MB, HP, 0>, \
   init_pf2d_dev<WM, WN, RB, CB, MB, HP, 1>, \
   launch_pf2d<WM, WN, RB, CB, MB, HP, 0>, \
   launch_pf2d<WM, WN, RB, CB, MB, HP, 1>}

const Pf2dCfg PF2D_CFGS[] = {
    PF2D("64x64_w2x2_r4c1",   2, 2, 4, 1, 4, 0),  // 0: M=65..448
    PF2D("128x64_w4x2_r4c1",  4, 2, 4, 1, 2, 0),  // 1: M=97..128 1x weight read
    PF2D("64x128_w2x2_r4c2",  2, 2, 4, 2, 3, 1),  // 2: M=449..512+
    PF2D("128x128_w4x2_r4c2", 4, 2, 4, 2, 1, 1),  // 3: M=513..1024+
};
#undef PF2D
constexpr int NPF2D = sizeof(PF2D_CFGS) / sizeof(PF2D_CFGS[0]);

// ===========================================================================
// 4. Split-K (SK=8) QPN8 HC Down (K=8192, N_out=260|256, N_pad=288|256) +
//    deterministic L2 reduce + exact FP16 boundary + silu(v/4) & inj split
// ===========================================================================
constexpr int HC_DOWN_SK = 8;

template <int RB, int WK, int NROW, int MB, int PR>
__global__ void __launch_bounds__(KP8<RB, 1, WK, 1, NROW, PR>::NTH, MB)
k_q4s_hc_down_splitk(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ X,
    float* __restrict__ partials,  // [SK, M, N_out]
    int M,
    int N_pad,
    int N_out,
    int K,
    int zero) {
  extern __shared__ __align__(16) uint8_t sm[];
  using P = KP8<RB, 1, WK, 1, NROW, PR>;
  static_assert(WK <= 14 && (RB * NROW) % NROW == 0, "valid HC down split-K config");
  constexpr int NCW = P::NCW;
  constexpr int R8 = P::R8;
  constexpr int NR = P::NR;
  constexpr int AB = P::AB;
  constexpr int G = NROW;
  constexpr int NPC = P::RBT / G;  // == RB

  float* red = reinterpret_cast<float*>(sm);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int NT = N_pad / 32;
  const int t = blockIdx.x % NT;
  const int sk = blockIdx.x / NT;
  const int NC = K / 32;
  const int NC_SK = NC / HC_DOWN_SK;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const int wk = warp % WK;
  const int gr = warp / WK;
  const int s0 = sk * NC_SK + NC_SK * wk / WK;
  const int n = NC_SK * (wk + 1) / WK - NC_SK * wk / WK;
  const unsigned zmask = (unsigned)zero;

  const uint8_t* wp = W + ((size_t)t * NC + s0) * CH8 + lane * 16;

  float acc[RB][1][8];
#pragma unroll
  for (int i = 0; i < RB; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[i][0][e] = 0.f;

  unsigned xr = 0;
  auto ldw = [&](uint4 (&w)[1][2], int i, unsigned dep) {
    const uint8_t* pw = wp + (size_t)i * CH8 + dep;
    w[0][0] = ldg16na(pw);
    w[0][1] = ldg16na(pw + 512);
  };

  uint8_t* abuf = sm + (size_t)wk * 2 * AB;
  uint4 wA[1][2], wB[1][2], stg[NPC];
  auto slice_bar = [&]() {
    if (G > 1)
      bar_sync_n(1 + wk, G * 32);
    else
      __syncwarp();
  };
  auto ldx = [&](int i, unsigned dep) {
    const int ch = s0 + i;
#pragma unroll
    for (int q = 0; q < NPC; q++) {
      const int u = (q * G + gr) * 32 + lane;
      const int row = min(u >> 2, M - 1);
      const int jj = u & 3;
      stg[q] = lda16(reinterpret_cast<const uint8_t*>(X + (size_t)row * K + ch * 32 + jj * 8) + dep);
    }
  };
  auto stx = [&](int i) {
    uint8_t* pb = abuf + (i & 1) * AB;
#pragma unroll
    for (int q = 0; q < NPC; q++) {
      const int u = (q * G + gr) * 32 + lane;
      *reinterpret_cast<uint4*>(pb + ((u & 3) * R8 + (u >> 2)) * 16) = stg[q];
    }
  };
  auto touch = [&](const uint4 (&w)[1][2]) {
    unsigned x = __float_as_uint(acc[RB - 1][0][7]) ^ w[0][0].x ^ w[0][1].x;
#pragma unroll
    for (int q = 0; q < NPC; q++) x ^= stg[q].x;
    xr ^= x;
    return x & zmask;
  };
  auto step = [&](const uint4 (&wc)[1][2], uint4 (&wn)[1][2], int i, unsigned& dep) {
    const int inx = min(i + 1, n - 1);
    ldw(wn, inx, dep);
    ldx(inx, dep);
    const uint8_t* ap = abuf + (i & 1) * AB + (gr * RB * 8 + rin) * 16;
    chunk8_episcale<RB, 1>(
        wc,
        [&](int jj, int rb) {
          return *reinterpret_cast<const uint4*>(ap + (jj * R8 + rb * 8) * 16);
        },
        acc);
    dep = touch(wn);
    stx(i + 1);
    slice_bar();
  };

  if (n > 0) {
    ldw(wA, 0, 0u);
    ldx(0, 0u);
    unsigned dep = touch(wA);
    stx(0);
    slice_bar();
    int i = 0;
    for (; i + 2 <= n; i += 2) {
      step(wA, wB, i, dep);
      step(wB, wA, i + 1, dep);
    }
    if (i < n) step(wA, wB, i, dep);
  }
  bar_sync_n(15, NCW * 32);
  if (xr == 0x9E3779B9u && zero == 1) partials[0] = 0.f;

  constexpr int SLAB = P::TS;
  if constexpr (PR) {
    float* rt = red + wk * SLAB + gr * NR * 32;
#pragma unroll
    for (int i = 0; i < RB; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) rt[(i * 8 + e) * 32 + lane] = acc[i][0][e];
    bar_sync_n(15, NCW * 32);
  } else {
    float* rt = red + gr * NR * 32;
    for (int w = 0; w < WK; w++) {
      if (wk == w)
#pragma unroll
        for (int i = 0; i < RB; i++)
#pragma unroll
          for (int e = 0; e < 8; e++) {
            float& r = rt[(i * 8 + e) * 32 + lane];
            r = w ? r + acc[i][0][e] : acc[i][0][e];
          }
      bar_sync_n(15, NCW * 32);
    }
  }

  auto rv = [&](int idx) {
    float v = red[idx];
    if constexpr (PR) {
#pragma unroll
      for (int w = 1; w < WK; w++) v += red[w * SLAB + idx];
    }
    return v;
  };
  auto ridx = [&](int row, int col) {
    const int grr = row / (RB * 8);
    const int lrow = row % (RB * 8);
    const int rb = lrow >> 3;
    const int r8 = lrow & 7;
    const int q = col >> 3;
    const int cq = col & 7;
    const int l = (r8 & 1) | (cq & 2) | (q << 2) | (((r8 >> 2) & 1) << 4);
    const int e = (r8 & 2) | (cq & 4) | (cq & 1);
    return grr * NR * 32 + (rb * 8 + e) * 32 + l;
  };

  const int rows = min(M, R8);
  for (int idx = threadIdx.x; idx < rows * 32; idx += NCW * 32) {
    const int row = idx >> 5;
    const int col = idx & 31;
    const int gcol = t * 32 + col;
    if (gcol < N_out) {
      partials[((size_t)sk * M + row) * N_out + gcol] = rv(ridx(row, col));
    }
  }
}

__global__ void k_q4s_hc_down_reduce_silu(
    const float* __restrict__ partials,  // [HC_DOWN_SK, M, N_out]
    const __half* __restrict__ S16,      // [N_pad]
    __half* __restrict__ lora,           // [M, 256]
    __half* __restrict__ inj,            // [M, 4] (unused when !use_combine)
    int M,
    int N_out,
    int use_combine) {
  const int row = blockIdx.x;
  const int c = threadIdx.x;
  if (row >= M || c >= N_out) return;

  float sum = 0.f;
#pragma unroll
  for (int s = 0; s < HC_DOWN_SK; s++) {
    sum += partials[((size_t)s * M + row) * N_out + c];
  }
  // Exact FP16 boundary matching PyTorch F.linear(xn, W_down) -> hc_silu / inj split.
  const float v = __half2float(__float2half_rn(sum * __half2float(S16[c])));
  if (c < 256) {
    const float sc = v * 0.25f;
    lora[(size_t)row * 256 + c] = __float2half_rn(sc / (1.f + __expf(-sc)));
  } else if (use_combine && c < 260) {
    inj[(size_t)row * 4 + (c - 256)] = __float2half_rn(v);
  }
}

// Fused FP16 epilogue for M > 64 after dequant + cuBLAS torch.mm(x, W_down.t()).
__global__ void k_q4s_hc_down_epilogue(
    const __half* __restrict__ down_raw,  // [M, N_out]
    __half* __restrict__ lora,            // [M, 256]
    __half* __restrict__ inj,             // [M, 4]
    int M,
    int N_out,
    int use_combine) {
  const int row = blockIdx.x;
  const int c = threadIdx.x;
  if (row >= M || c >= N_out) return;

  const __half h = down_raw[(size_t)row * N_out + c];
  if (c < 256) {
    const float sc = __half2float(h) * 0.25f;
    lora[(size_t)row * 256 + c] = __float2half_rn(sc / (1.f + __expf(-sc)));
  } else if (use_combine && c < 260) {
    inj[(size_t)row * 4 + (c - 256)] = h;
  }
}

template <int RB, int WK, int NROW, int MB, int PR>
void init_hc_down_dev(int dev, cudaStream_t st) {
  using P = KP8<RB, 1, WK, 1, NROW, PR>;
  auto fn = k_q4s_hc_down_splitk<RB, WK, NROW, MB, PR>;
  static std::once_flag flags[MAX_DEVS];
  configure_smem_once(fn, P::NTH, P::SMEM, dev, st, flags);
}

template <int RB, int WK, int NROW, int MB, int PR>
void launch_hc_down_splitk(
    const uint8_t* W, const __half* X, float* partials,
    int M, int N_pad, int N_out, int K, int dev, cudaStream_t st) {
  using P = KP8<RB, 1, WK, 1, NROW, PR>;
  auto fn = k_q4s_hc_down_splitk<RB, WK, NROW, MB, PR>;
  init_hc_down_dev<RB, WK, NROW, MB, PR>(dev, st);
  const int NT = N_pad / 32;
  fn<<<NT * HC_DOWN_SK, P::NTH, P::SMEM, st>>>(W, X, partials, M, N_pad, N_out, K, 0);
}

// ===========================================================================
// 5. 1-Launch Branch-Parallel QPN8 HC Up (256 -> 8192) + FP16 Gate Boundary +
//    0.25 * sum_{b=0..3} sigmoid(gate[b]) * x[b] for M = 1..256 (0 gate DRAM!)
// ===========================================================================
template <int RB, int NROW>
struct HCUpTraits {
  static constexpr int WB = 4;  // 4 HC branches in parallel
  static constexpr int NW = WB * NROW;
  static constexpr int NTH = NW * 32;
  static constexpr int BM = NROW * RB * 8;
  static constexpr int STRIDE = BM + 2;
  static constexpr int SMEM_A = 8 * 4 * STRIDE * 16;    // all K=256 (8 chunks) staged once!
  static constexpr int SMEM_MIX = NROW * 4 * 256 * 4;   // [NROW][4][8][32] float epilogue
  static constexpr int SMEM = SMEM_A > SMEM_MIX ? SMEM_A : SMEM_MIX;
  static constexpr int UNITS_PER_THR = (BM * 32) / NTH;
  static_assert((BM * 32) % NTH == 0 && UNITS_PER_THR >= 1, "even lora staging");
};

template <int RB, int NROW, int MB>
__global__ void __launch_bounds__(HCUpTraits<RB, NROW>::NTH, MB)
k_q4s_fp8_hc_up_mix(
    const uint8_t* __restrict__ W_up,  // QPN8 [256, 8192] (256 tiles x 8 chunks)
    const __half* __restrict__ lora,   // [M, 256]
    const __half* __restrict__ S16,    // [8192]
    const __half* __restrict__ X,      // [M, 8192]
    __half* __restrict__ Out,          // [M, 2048]
    int M,
    int gridM,
    int zero) {
  using P = HCUpTraits<RB, NROW>;
  constexpr int NTH = P::NTH;
  constexpr int BM = P::BM;
  constexpr int STRIDE = P::STRIDE;
  constexpr int UNITS_PER_THR = P::UNITS_PER_THR;
  constexpr int NC = 8;  // K = 256 -> 8 chunks of 32

  extern __shared__ __align__(16) uint8_t sm[];
  uint4* sA = reinterpret_cast<uint4*>(sm);

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wb = warp & 3;  // branch 0..3
  const int gr = warp >> 2;  // row-group 0..NROW-1

  // M-inner, N-outer CTA ordering so M-tiles share W_up in L2!
  const int bm = blockIdx.x % gridM;
  const int t = blockIdx.x / gridM;  // hidden tile 0..63 (h = t*32 .. t*32+31)
  const int row0_cta = bm * BM;
  const int rin = (lane & 3) + 4 * (lane >> 4);
  const unsigned zmask = (unsigned)zero;

  // Cooperatively stage ALL K=256 of lora[row0_cta : row0_cta+BM, :] into SMEM once.
#pragma unroll
  for (int q = 0; q < UNITS_PER_THR; q++) {
    const int u = q * NTH + tid;
    const int row = u >> 5;
    const int k8 = u & 31;
    const int grow = row0_cta + row;
    uint4 v = (grow < M) ? lda16(lora + (size_t)grow * 256 + k8 * 8) : make_uint4(0, 0, 0, 0);
    sA[k8 * STRIDE + row] = v;
  }
  __syncthreads();

  // Branch wb owns QPN8 tile p = wb * 64 + t.
  const int p = wb * 64 + t;
  const uint8_t* wp = W_up + (size_t)p * NC * CH8 + lane * 16;

  float acc[RB][1][8];
#pragma unroll
  for (int rb = 0; rb < RB; rb++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[rb][0][e] = 0.f;

  uint4 wA[1][2], wB[1][2];
  unsigned xr = 0;
  auto ldw = [&](uint4 (&w)[1][2], int ch, unsigned dep) {
    const uint8_t* pw = wp + (size_t)ch * CH8 + dep;
    w[0][0] = ldg16nc(pw);
    w[0][1] = ldg16nc(pw + 512);
  };
  auto touch = [&](const uint4 (&w)[1][2]) {
    const unsigned x = __float_as_uint(acc[RB - 1][0][7]) ^ w[0][0].x ^ w[0][1].x;
    xr ^= x;
    return x & zmask;
  };

  ldw(wA, 0, 0u);
  unsigned dep = touch(wA);
#pragma unroll
  for (int ch = 0; ch < NC; ch += 2) {
    ldw(wB, ch + 1, dep);
    const uint4* ap0 = sA + (ch * 4) * STRIDE + gr * RB * 8 + rin;
    chunk8_episcale<RB, 1>(
        wA,
        [&](int jj, int rb) { return ap0[jj * STRIDE + rb * 8]; },
        acc);
    dep = touch(wB);

    if (ch + 2 < NC) ldw(wA, ch + 2, dep);
    const uint4* ap1 = sA + ((ch + 1) * 4) * STRIDE + gr * RB * 8 + rin;
    chunk8_episcale<RB, 1>(
        wB,
        [&](int jj, int rb) { return ap1[jj * STRIDE + rb * 8]; },
        acc);
    if (ch + 2 < NC) dep = touch(wA);
  }

  // Finish all sA reads before aliasing sm[] for the 4-branch sigmoid mix epilogue.
  __syncthreads();
  if (xr == 0x9E3779B9u && zero == 1) Out[0] = __float2half(0.f);

  float* sm_mix = reinterpret_cast<float*>(sm);  // [NROW][4][8][32]
  const int r8_lo = (lane & 1) | ((lane >> 4) << 2);
  const int r8_hi = r8_lo + 2;
  const int q = (lane >> 2) & 3;
  const int c_lo = q * 8 + (lane & 2);
  const int c_hi = c_lo + 4;
  const int b_base = wb * 2048 + t * 32;

  const __half2 s_lo = __ldg(reinterpret_cast<const __half2*>(S16 + b_base + c_lo));
  const __half2 s_hi = __ldg(reinterpret_cast<const __half2*>(S16 + b_base + c_hi));
  const float sl0 = __low2float(s_lo), sl1 = __high2float(s_lo);
  const float sh0 = __low2float(s_hi), sh1 = __high2float(s_hi);

  auto gate_mul = [](float acc_v, float sc, float xv) -> float {
    const float g = __half2float(__float2half_rn(acc_v * sc));
    return (1.f / (1.f + __expf(-g))) * xv;
  };

  float* dst = sm_mix + (gr * 4 + wb) * 256;
  const int ltid = wb * 32 + lane;  // 0..127 within row-group gr
  const int out_r8 = ltid >> 4;     // 0..7
  const int out_c2 = (ltid & 15) * 2;  // 0, 2, ..., 30

#pragma unroll
  for (int rb = 0; rb < RB; rb++) {
    const int m_base = row0_cta + gr * RB * 8 + rb * 8;
    const int grow_lo = m_base + r8_lo;
    const int grow_hi = m_base + r8_hi;
    if (grow_lo < M) {
      const float2 xl0 = __half22float2(
          __ldg(reinterpret_cast<const __half2*>(X + (size_t)grow_lo * 8192 + b_base + c_lo)));
      const float2 xl4 = __half22float2(
          __ldg(reinterpret_cast<const __half2*>(X + (size_t)grow_lo * 8192 + b_base + c_hi)));
      dst[r8_lo * 32 + c_lo + 0] = gate_mul(acc[rb][0][0], sl0, xl0.x);
      dst[r8_lo * 32 + c_lo + 1] = gate_mul(acc[rb][0][1], sl1, xl0.y);
      dst[r8_lo * 32 + c_hi + 0] = gate_mul(acc[rb][0][4], sh0, xl4.x);
      dst[r8_lo * 32 + c_hi + 1] = gate_mul(acc[rb][0][5], sh1, xl4.y);
    }
    if (grow_hi < M) {
      const float2 xh0 = __half22float2(
          __ldg(reinterpret_cast<const __half2*>(X + (size_t)grow_hi * 8192 + b_base + c_lo)));
      const float2 xh4 = __half22float2(
          __ldg(reinterpret_cast<const __half2*>(X + (size_t)grow_hi * 8192 + b_base + c_hi)));
      dst[r8_hi * 32 + c_lo + 0] = gate_mul(acc[rb][0][2], sl0, xh0.x);
      dst[r8_hi * 32 + c_lo + 1] = gate_mul(acc[rb][0][3], sl1, xh0.y);
      dst[r8_hi * 32 + c_hi + 0] = gate_mul(acc[rb][0][6], sh0, xh4.x);
      dst[r8_hi * 32 + c_hi + 1] = gate_mul(acc[rb][0][7], sh1, xh4.y);
    }
    __syncthreads();

    const int grow = m_base + out_r8;
    if (grow < M) {
      const float* base = sm_mix + (gr * 4) * 256 + out_r8 * 32 + out_c2;
      const float v0 = (base[0] + base[256] + base[512] + base[768]) * 0.25f;
      const float v1 = (base[1] + base[257] + base[513] + base[769]) * 0.25f;
      *reinterpret_cast<__half2*>(Out + (size_t)grow * 2048 + t * 32 + out_c2) =
          __floats2half2_rn(v0, v1);
    }
    if (rb + 1 < RB) __syncthreads();
  }
}

template <int RB, int NROW, int MB>
void init_hc_up_dev(int dev, cudaStream_t st) {
  using P = HCUpTraits<RB, NROW>;
  auto fn = k_q4s_fp8_hc_up_mix<RB, NROW, MB>;
  static std::once_flag flags[MAX_DEVS];
  configure_smem_once(fn, P::NTH, P::SMEM, dev, st, flags);
}

template <int RB, int NROW, int MB>
void launch_hc_up_mix(
    const uint8_t* W_up, const __half* lora, const __half* S16,
    const __half* X, __half* Out, int M, int dev, cudaStream_t st) {
  using P = HCUpTraits<RB, NROW>;
  auto fn = k_q4s_fp8_hc_up_mix<RB, NROW, MB>;
  init_hc_up_dev<RB, NROW, MB>(dev, st);
  const int gridM = (M + P::BM - 1) / P::BM;
  fn<<<gridM * 64, P::NTH, P::SMEM, st>>>(W_up, lora, S16, X, Out, M, gridM, 0);
}

// Standalone coalesced 4-branch sigmoid gate mix for M > 256 after dequant + cuBLAS.
__global__ void k_q4s_hc_gate_mix(
    const __half* __restrict__ X,     // [M, 8192]
    const __half* __restrict__ Gate,  // [M, 8192]
    __half* __restrict__ Out,         // [M, 2048]
    int M) {
  const int row = blockIdx.x;
  const int h2 = (blockIdx.y * blockDim.x + threadIdx.x) * 2;
  if (row >= M || h2 >= 2048) return;

  float s0 = 0.f, s1 = 0.f;
  const size_t r_off = (size_t)row * 8192 + h2;
#pragma unroll
  for (int b = 0; b < 4; b++) {
    const float2 xv = __half22float2(__ldg(reinterpret_cast<const __half2*>(X + r_off + b * 2048)));
    const float2 gv = __half22float2(__ldg(reinterpret_cast<const __half2*>(Gate + r_off + b * 2048)));
    s0 = fmaf(1.f / (1.f + __expf(-gv.x)), xv.x, s0);
    s1 = fmaf(1.f / (1.f + __expf(-gv.y)), xv.y, s1);
  }
  *reinterpret_cast<__half2*>(Out + (size_t)row * 2048 + h2) =
      __floats2half2_rn(s0 * 0.25f, s1 * 0.25f);
}

// ===========================================================================
// 6. Coalesced QPN8 [K, N_pad] u8 -> row-major [N_out, K] FP16 dequantizer
//    & exact QPN8 packer fallback
// ===========================================================================
__global__ void k_q4s_fp8_dequant_qpn8(
    const uint8_t* __restrict__ W,   // QPN8 [K, N_pad] u8
    const __half* __restrict__ S16,  // [N_pad] fp16 (= scale * 256)
    __half* __restrict__ Out,        // row-major [N_out, K] fp16
    int N_out,
    int K) {
  // 4 warps/CTA; each warp unpacks 1 (tile p, chunk ch) = 32 rows x 32 K = 2048 B.
  // SMEM transpose with stride 5 uint4 (80 B) gives 0 bank conflicts & 64-B coalesced stores.
  __shared__ uint4 sm_tile[4][32 * 5];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int NC = K >> 5;
  const int NT_out = (N_out + 31) >> 5;
  const int work_id = blockIdx.x * 4 + warp;
  if (work_id >= NT_out * NC) return;

  const int p = work_id / NC;
  const int ch = work_id % NC;

  const int col_in_tile = 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4);
  const int gcol = p * 32 + col_in_tile;
  const uint8_t* wp = W + ((size_t)p * NC + ch) * CH8 + lane * 16;

  const uint4 h0 = ldg16na(wp);
  const uint4 h1 = ldg16na(wp + 512);
  const float sc = __half2float(__ldg(S16 + gcol));

  auto decode8 = [&](unsigned qx, unsigned qy) -> uint4 {
    __half2 out_h2[4];
    out_h2[0] = scale_f8x2_fp32(f8x2(__byte_perm(qx, qy, 0x0400)), sc);
    out_h2[1] = scale_f8x2_fp32(f8x2(__byte_perm(qx, qy, 0x0501)), sc);
    out_h2[2] = scale_f8x2_fp32(f8x2(__byte_perm(qx, qy, 0x0602)), sc);
    out_h2[3] = scale_f8x2_fp32(f8x2(__byte_perm(qx, qy, 0x0703)), sc);
    return *reinterpret_cast<const uint4*>(out_h2);
  };

  uint4* smw = sm_tile[warp];
  smw[col_in_tile * 5 + 0] = decode8(h0.x, h0.y);
  smw[col_in_tile * 5 + 1] = decode8(h0.z, h0.w);
  smw[col_in_tile * 5 + 2] = decode8(h1.x, h1.y);
  smw[col_in_tile * 5 + 3] = decode8(h1.z, h1.w);
  __syncwarp();

  uint4* out_u4 = reinterpret_cast<uint4*>(Out);
  const int k_u4 = K >> 3;
  const int u = lane & 3;
#pragma unroll
  for (int pass = 0; pass < 4; pass++) {
    const int r = pass * 8 + (lane >> 2);
    const int gr = p * 32 + r;
    if (gr < N_out) {
      out_u4[(size_t)gr * k_u4 + ch * 4 + u] = smw[r * 5 + u];
    }
  }
}

__global__ void k_q4s_fp8_pack_qpn8(
    const uint8_t* __restrict__ W_in,  // row-major [N_pad, K] u8 (E4M3FN bits)
    const float* __restrict__ S32,     // [N_pad] fp32
    uint8_t* __restrict__ Codes,       // QPN8 [K, N_pad] u8
    __half* __restrict__ S16,          // [N_pad] fp16 (= scale * 256)
    int N_pad,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int NC = K >> 5;
  const int NT = N_pad >> 5;
  const int work_id = blockIdx.x * 4 + warp;
  if (work_id >= NT * NC) return;

  const int p = work_id / NC;
  const int ch = work_id % NC;
  const int col_in_tile = 8 * ((lane >> 2) & 3) + (lane & 3) + 4 * (lane >> 4);
  const int gcol = p * 32 + col_in_tile;

  if (ch == 0) {
    S16[gcol] = __float2half_rn(S32[gcol] * 256.f);
  }

  const uint8_t* src = W_in + (size_t)gcol * K + ch * 32;
  const uint4 r0 = *reinterpret_cast<const uint4*>(src);       // k=0..15
  const uint4 r1 = *reinterpret_cast<const uint4*>(src + 16);  // k=16..31

  auto pack8 = [](unsigned w0, unsigned w1) -> uint2 {
    // w0 = (k0, k1, k2, k3), w1 = (k4, k5, k6, k7)
    // even = (k0, k2, k4, k6), odd = (k1, k3, k5, k7)
    unsigned ev = __byte_perm(w0, w1, 0x6420);
    unsigned od = __byte_perm(w0, w1, 0x7531);
    return make_uint2(ev, od);
  };

  uint2 a0 = pack8(r0.x, r0.y);
  uint2 a1 = pack8(r0.z, r0.w);
  uint2 b0 = pack8(r1.x, r1.y);
  uint2 b1 = pack8(r1.z, r1.w);

  uint8_t* dst = Codes + ((size_t)p * NC + ch) * CH8 + lane * 16;
  *reinterpret_cast<uint4*>(dst) = make_uint4(a0.x, a0.y, a1.x, a1.y);
  *reinterpret_cast<uint4*>(dst + 512) = make_uint4(b0.x, b0.y, b1.x, b1.y);
}

}  // namespace

// ===========================================================================
// Pybind11 Entry Points
// ===========================================================================
void init(int64_t device_index = -1) {
  int dev = (int)device_index;
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  const at::cuda::CUDAGuard guard(torch::Device(torch::kCUDA, (c10::DeviceIndex)dev));
  cudaStream_t st = at::cuda::getCurrentCUDAStream();

  for (int i = 0; i < NLIN_CFG; i++) {
    LIN_CFGS[i].init_f16(dev, st);
    LIN_CFGS[i].init_f32(dev, st);
    LIN_CFGS[i].init_split(dev, st);
  }
  for (int i = 0; i < NGDN_CFG; i++) {
    GDN_CFGS[i].init_fn(dev, st);
  }
  for (int i = 0; i < NPF2D; i++) {
    PF2D_CFGS[i].init_lin(dev, st);
    PF2D_CFGS[i].init_split(dev, st);
  }
  // HC down split-K specializations (M <= 8, 16, 32, 48, 64)
  init_hc_down_dev<1, 4, 1, 4, 1>(dev, st);
  init_hc_down_dev<2, 4, 1, 2, 1>(dev, st);
  init_hc_down_dev<4, 4, 1, 2, 1>(dev, st);
  init_hc_down_dev<6, 4, 1, 1, 1>(dev, st);
  init_hc_down_dev<4, 4, 2, 1, 1>(dev, st);
  // HC up-mix specializations (BM = 8, 16, 32, 48, 64)
  init_hc_up_dev<1, 1, 4>(dev, st);
  init_hc_up_dev<2, 1, 4>(dev, st);
  init_hc_up_dev<4, 1, 2>(dev, st);
  init_hc_up_dev<3, 2, 2>(dev, st);
  init_hc_up_dev<4, 2, 1>(dev, st);
}

void q4s_fp8_linear(
    torch::Tensor out,
    torch::Tensor x,
    torch::Tensor codes,
    torch::Tensor s16,
    torch::Tensor s32,
    int64_t n_pad,
    int64_t cfg) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(codes.is_cuda() && codes.dtype() == torch::kUInt8 && codes.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.is_contiguous());
  const bool out_f32 = (out.dtype() == torch::kFloat);
  TORCH_CHECK(out_f32 || out.dtype() == torch::kHalf, "q4s_fp8_linear: out must be fp16 or fp32");
  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N_out = (int)out.size(1);
  const int N_pad = (int)n_pad;
  TORCH_CHECK(out.size(0) == M && N_out <= N_pad && N_out % 2 == 0);
  TORCH_CHECK(codes.numel() == (int64_t)N_pad * K && K >= 32 && K % 32 == 0);
  TORCH_CHECK(s16.dtype() == torch::kHalf && s16.is_contiguous() && s16.numel() == N_pad);
  TORCH_CHECK(s32.dtype() == torch::kFloat && s32.is_contiguous() && s32.numel() == N_pad);
  TORCH_CHECK(cfg >= 0 && cfg < NLIN_CFG && M >= 1 && M <= LIN_CFGS[cfg].r8,
              "q4s_fp8_linear: invalid cfg or M > r8");

  const at::cuda::CUDAGuard g(x.device());
  int dev = (int)x.device().index();
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  if (out_f32) {
    LIN_CFGS[cfg].fn_f32(
        codes.data_ptr<uint8_t>(), xp,
        reinterpret_cast<const __half*>(s16.data_ptr<at::Half>()),
        s32.data_ptr<float>(),
        out.data_ptr<float>(), nullptr, N_out,
        M, N_pad, N_out, K, dev, st);
  } else {
    LIN_CFGS[cfg].fn_f16(
        codes.data_ptr<uint8_t>(), xp,
        reinterpret_cast<const __half*>(s16.data_ptr<at::Half>()),
        s32.data_ptr<float>(),
        out.data_ptr<at::Half>(), nullptr, N_out,
        M, N_pad, N_out, K, dev, st);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_qsa_input(
    torch::Tensor x,
    torch::Tensor codes,
    torch::Tensor s16,
    torch::Tensor qkv,
    torch::Tensor idx_qk,
    int64_t qkv_n,
    int64_t n_pad,
    int64_t cfg) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(codes.is_cuda() && codes.dtype() == torch::kUInt8 && codes.is_contiguous());
  TORCH_CHECK(s16.is_cuda() && s16.dtype() == torch::kHalf && s16.is_contiguous());
  TORCH_CHECK(qkv.is_cuda() && qkv.dtype() == torch::kHalf && qkv.dim() == 2 && qkv.is_contiguous());
  TORCH_CHECK(idx_qk.is_cuda() && idx_qk.dtype() == torch::kHalf && idx_qk.dim() == 2 && idx_qk.is_contiguous());
  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int split_col = (int)qkv_n;
  const int idx_n = (int)idx_qk.size(1);
  const int N_out = split_col + idx_n;
  const int N_pad = (int)n_pad;
  TORCH_CHECK(qkv.size(0) == M && qkv.size(1) == split_col && idx_qk.size(0) == M);
  TORCH_CHECK(split_col % 2 == 0 && idx_n % 2 == 0 && N_out <= N_pad);
  TORCH_CHECK(codes.numel() == (int64_t)N_pad * K && s16.numel() == N_pad && K >= 32 && K % 32 == 0);
  TORCH_CHECK(cfg >= 0 && cfg < NLIN_CFG && M >= 1 && M <= LIN_CFGS[cfg].r8);

  const at::cuda::CUDAGuard g(x.device());
  int dev = (int)x.device().index();
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  auto st = at::cuda::getCurrentCUDAStream();
  LIN_CFGS[cfg].fn_split(
      codes.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(s16.data_ptr<at::Half>()),
      nullptr,
      qkv.data_ptr<at::Half>(),
      reinterpret_cast<__half*>(idx_qk.data_ptr<at::Half>()),
      split_col, M, N_pad, N_out, K, dev, st);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_gdn_input_split(
    torch::Tensor x,
    torch::Tensor qkvz_codes,
    torch::Tensor qkvz_s16,
    torch::Tensor ba_w,
    torch::Tensor qkv,
    torch::Tensor z,
    torch::Tensor b,
    torch::Tensor a,
    int64_t cfg) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(qkvz_codes.is_cuda() && qkvz_codes.dtype() == torch::kUInt8 && qkvz_codes.is_contiguous());
  TORCH_CHECK(qkvz_s16.is_cuda() && qkvz_s16.dtype() == torch::kHalf && qkvz_s16.is_contiguous());
  TORCH_CHECK(ba_w.is_cuda() && ba_w.dtype() == torch::kHalf && ba_w.dim() == 2 && ba_w.is_contiguous());
  TORCH_CHECK(qkv.is_cuda() && qkv.dtype() == torch::kHalf && qkv.is_contiguous());
  TORCH_CHECK(z.is_cuda() && z.dtype() == torch::kHalf && z.is_contiguous());
  TORCH_CHECK(b.is_cuda() && b.dtype() == torch::kHalf && b.is_contiguous());
  TORCH_CHECK(a.is_cuda() && a.dtype() == torch::kHalf && a.is_contiguous());

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int qkv_n = (int)qkv.size(1);
  const int z_n = (int)z.size(1);
  const int N_out = qkv_n + z_n;
  const int N_pad = (int)qkvz_s16.numel();
  const int heads = (int)ba_w.size(0) / 2;
  TORCH_CHECK(qkv.size(0) == M && z.size(0) == M && b.size(0) == M && a.size(0) == M);
  TORCH_CHECK(ba_w.size(0) == 2 * heads && ba_w.size(1) == K && b.size(1) == heads && a.size(1) == heads);
  TORCH_CHECK(qkv_n % 2 == 0 && z_n % 2 == 0 && N_out <= N_pad);
  TORCH_CHECK(qkvz_codes.numel() == (int64_t)N_pad * K && K >= 32 && K % 32 == 0);
  TORCH_CHECK(cfg >= 0 && cfg < NGDN_CFG && M >= 1 && M <= GDN_CFGS[cfg].r8);

  const int nba = (2 * heads + BA_NPB - 1) / BA_NPB;
  const at::cuda::CUDAGuard g(x.device());
  int dev = (int)x.device().index();
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  auto st = at::cuda::getCurrentCUDAStream();
  GDN_CFGS[cfg].fn(
      qkvz_codes.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(qkvz_s16.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(qkv.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(z.data_ptr<at::Half>()),
      qkv_n, M, N_pad, N_out, K,
      reinterpret_cast<const __half*>(ba_w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(b.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(a.data_ptr<at::Half>()),
      heads, nba, dev, st);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp16_ba_split(
    torch::Tensor x,
    torch::Tensor ba_w,
    torch::Tensor b,
    torch::Tensor a) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(ba_w.is_cuda() && ba_w.dtype() == torch::kHalf && ba_w.dim() == 2 && ba_w.is_contiguous());
  TORCH_CHECK(b.is_cuda() && b.dtype() == torch::kHalf && b.is_contiguous());
  TORCH_CHECK(a.is_cuda() && a.dtype() == torch::kHalf && a.is_contiguous());
  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int heads = (int)ba_w.size(0) / 2;
  TORCH_CHECK(ba_w.size(0) == 2 * heads && ba_w.size(1) == K && K % 8 == 0);
  TORCH_CHECK(b.size(0) == M && a.size(0) == M && b.size(1) == heads && a.size(1) == heads);
  if (M == 0) return;

  const at::cuda::CUDAGuard g(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int nba = (2 * heads + BA_NPB - 1) / BA_NPB;
  const dim3 grid(nba, (M + 31) / 32);
  k_q4s_fp16_ba_split<<<grid, 128, 0, st>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(ba_w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(b.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(a.data_ptr<at::Half>()),
      M, K, heads);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_prefill2d(
    torch::Tensor out,
    torch::Tensor x,
    torch::Tensor codes,
    torch::Tensor s16,
    int64_t n_pad,
    int64_t cfg) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(codes.is_cuda() && codes.dtype() == torch::kUInt8 && codes.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf && out.dim() == 2 && out.is_contiguous());
  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N_out = (int)out.size(1);
  const int N_pad = (int)n_pad;
  TORCH_CHECK(out.size(0) == M && N_out <= N_pad && N_out % 2 == 0 && N_pad % 32 == 0);
  TORCH_CHECK(codes.numel() == (int64_t)N_pad * K && K >= 32 && K % 32 == 0);
  TORCH_CHECK(s16.dtype() == torch::kHalf && s16.is_contiguous() && s16.numel() == N_pad);
  TORCH_CHECK(cfg >= 0 && cfg < NPF2D);
  if (M == 0) return;

  const at::cuda::CUDAGuard g(x.device());
  int dev = (int)x.device().index();
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  auto st = at::cuda::getCurrentCUDAStream();
  PF2D_CFGS[cfg].fn_lin(
      codes.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(s16.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      nullptr, N_out, M, N_pad, N_out, K, dev, st);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_prefill2d_split(
    torch::Tensor x,
    torch::Tensor codes,
    torch::Tensor s16,
    torch::Tensor y1,
    torch::Tensor y2,
    int64_t split_col,
    int64_t n_pad,
    int64_t cfg) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(codes.is_cuda() && codes.dtype() == torch::kUInt8 && codes.is_contiguous());
  TORCH_CHECK(s16.is_cuda() && s16.dtype() == torch::kHalf && s16.is_contiguous());
  TORCH_CHECK(y1.is_cuda() && y1.dtype() == torch::kHalf && y1.dim() == 2 && y1.is_contiguous());
  TORCH_CHECK(y2.is_cuda() && y2.dtype() == torch::kHalf && y2.dim() == 2 && y2.is_contiguous());
  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int sc = (int)split_col;
  const int n2 = (int)y2.size(1);
  const int N_out = sc + n2;
  const int N_pad = (int)n_pad;
  TORCH_CHECK(y1.size(0) == M && y1.size(1) == sc && y2.size(0) == M);
  TORCH_CHECK(sc % 32 == 0 && n2 % 2 == 0 && N_out <= N_pad && N_pad % 32 == 0);
  TORCH_CHECK(codes.numel() == (int64_t)N_pad * K && s16.numel() == N_pad && K >= 32 && K % 32 == 0);
  TORCH_CHECK(cfg >= 0 && cfg < NPF2D);
  if (M == 0) return;

  const at::cuda::CUDAGuard g(x.device());
  int dev = (int)x.device().index();
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  auto st = at::cuda::getCurrentCUDAStream();
  PF2D_CFGS[cfg].fn_split(
      codes.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(s16.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(y1.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(y2.data_ptr<at::Half>()),
      sc, M, N_pad, N_out, K, dev, st);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_hc_down_silu(
    torch::Tensor x,
    torch::Tensor down_codes,
    torch::Tensor down_s16,
    torch::Tensor lora,
    torch::Tensor inj,
    torch::Tensor partials,
    bool use_combine) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(down_codes.is_cuda() && down_codes.dtype() == torch::kUInt8 && down_codes.is_contiguous());
  TORCH_CHECK(down_s16.is_cuda() && down_s16.dtype() == torch::kHalf && down_s16.is_contiguous());
  TORCH_CHECK(lora.is_cuda() && lora.dtype() == torch::kHalf && lora.dim() == 2 && lora.is_contiguous());
  TORCH_CHECK(inj.is_cuda() && inj.dtype() == torch::kHalf && inj.dim() == 2 && inj.is_contiguous());
  TORCH_CHECK(partials.is_cuda() && partials.dtype() == torch::kFloat && partials.is_contiguous());

  const int M = (int)x.size(0);
  const int K = (int)x.size(1);
  const int N_out = use_combine ? 260 : 256;
  const int N_pad = (int)down_s16.numel();
  TORCH_CHECK(M >= 1 && M <= 64, "q4s_fp8_hc_down_silu: requires 1 <= M <= 64");
  TORCH_CHECK(K == 8192 && N_pad >= N_out && N_pad % 32 == 0);
  TORCH_CHECK(down_codes.numel() == (int64_t)N_pad * K);
  TORCH_CHECK(lora.size(0) == M && lora.size(1) == 256 && inj.size(0) == M && inj.size(1) == 4);
  TORCH_CHECK(partials.numel() >= (int64_t)HC_DOWN_SK * M * N_out);

  const at::cuda::CUDAGuard g(x.device());
  int dev = (int)x.device().index();
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  auto st = at::cuda::getCurrentCUDAStream();

  const uint8_t* W = down_codes.data_ptr<uint8_t>();
  const __half* X = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  float* P = partials.data_ptr<float>();

  if (M <= 8) {
    launch_hc_down_splitk<1, 4, 1, 4, 1>(W, X, P, M, N_pad, N_out, K, dev, st);
  } else if (M <= 16) {
    launch_hc_down_splitk<2, 4, 1, 2, 1>(W, X, P, M, N_pad, N_out, K, dev, st);
  } else if (M <= 32) {
    launch_hc_down_splitk<4, 4, 1, 2, 1>(W, X, P, M, N_pad, N_out, K, dev, st);
  } else if (M <= 48) {
    launch_hc_down_splitk<6, 4, 1, 1, 1>(W, X, P, M, N_pad, N_out, K, dev, st);
  } else {
    launch_hc_down_splitk<4, 4, 2, 1, 1>(W, X, P, M, N_pad, N_out, K, dev, st);
  }

  k_q4s_hc_down_reduce_silu<<<M, 288, 0, st>>>(
      P,
      reinterpret_cast<const __half*>(down_s16.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(lora.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(inj.data_ptr<at::Half>()),
      M, N_out, use_combine ? 1 : 0);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_hc_down_epilogue(
    torch::Tensor down_raw,
    torch::Tensor lora,
    torch::Tensor inj,
    bool use_combine) {
  TORCH_CHECK(down_raw.is_cuda() && down_raw.dtype() == torch::kHalf && down_raw.dim() == 2 && down_raw.is_contiguous());
  TORCH_CHECK(lora.is_cuda() && lora.dtype() == torch::kHalf && lora.dim() == 2 && lora.is_contiguous());
  TORCH_CHECK(inj.is_cuda() && inj.dtype() == torch::kHalf && inj.dim() == 2 && inj.is_contiguous());
  const int M = (int)down_raw.size(0);
  const int N_out = (int)down_raw.size(1);
  TORCH_CHECK(N_out >= (use_combine ? 260 : 256) && N_out <= 288);
  TORCH_CHECK(lora.size(0) == M && lora.size(1) == 256 && inj.size(0) == M && inj.size(1) == 4);
  if (M == 0) return;

  const at::cuda::CUDAGuard g(down_raw.device());
  auto st = at::cuda::getCurrentCUDAStream();
  k_q4s_hc_down_epilogue<<<M, 288, 0, st>>>(
      reinterpret_cast<const __half*>(down_raw.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(lora.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(inj.data_ptr<at::Half>()),
      M, use_combine ? 260 : 256, use_combine ? 1 : 0);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_hc_up_mix(
    torch::Tensor lora,
    torch::Tensor up_codes,
    torch::Tensor up_s16,
    torch::Tensor x,
    torch::Tensor out) {
  TORCH_CHECK(lora.is_cuda() && lora.dtype() == torch::kHalf && lora.dim() == 2 && lora.is_contiguous());
  TORCH_CHECK(up_codes.is_cuda() && up_codes.dtype() == torch::kUInt8 && up_codes.is_contiguous());
  TORCH_CHECK(up_s16.is_cuda() && up_s16.dtype() == torch::kHalf && up_s16.is_contiguous());
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf && out.dim() == 2 && out.is_contiguous());

  const int M = (int)lora.size(0);
  TORCH_CHECK(lora.size(1) == 256 && x.size(0) == M && x.size(1) == 8192);
  TORCH_CHECK(out.size(0) == M && out.size(1) == 2048);
  TORCH_CHECK(up_codes.numel() == (int64_t)8192 * 256 && up_s16.numel() == 8192);
  if (M == 0) return;

  const at::cuda::CUDAGuard g(lora.device());
  int dev = (int)lora.device().index();
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  auto st = at::cuda::getCurrentCUDAStream();

  const uint8_t* W = up_codes.data_ptr<uint8_t>();
  const __half* L = reinterpret_cast<const __half*>(lora.data_ptr<at::Half>());
  const __half* S = reinterpret_cast<const __half*>(up_s16.data_ptr<at::Half>());
  const __half* X = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  __half* O = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (M <= 8) {
    launch_hc_up_mix<1, 1, 4>(W, L, S, X, O, M, dev, st);
  } else if (M <= 16) {
    launch_hc_up_mix<2, 1, 4>(W, L, S, X, O, M, dev, st);
  } else if (M <= 32) {
    launch_hc_up_mix<4, 1, 2>(W, L, S, X, O, M, dev, st);
  } else if (M <= 48) {
    launch_hc_up_mix<3, 2, 2>(W, L, S, X, O, M, dev, st);
  } else {
    launch_hc_up_mix<4, 2, 1>(W, L, S, X, O, M, dev, st);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_hc_gate_mix(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor out) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(gate.is_cuda() && gate.dtype() == torch::kHalf && gate.dim() == 2 && gate.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf && out.dim() == 2 && out.is_contiguous());
  const int M = (int)x.size(0);
  TORCH_CHECK(x.size(1) == 8192 && gate.size(0) == M && gate.size(1) == 8192);
  TORCH_CHECK(out.size(0) == M && out.size(1) == 2048);
  if (M == 0) return;

  const at::cuda::CUDAGuard g(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const dim3 grid(M, 4);  // 4 blocks * 256 thr * 2 halves = 2048 cols
  k_q4s_hc_gate_mix<<<grid, 256, 0, st>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      M);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_dequant_qpn8(
    torch::Tensor codes,
    torch::Tensor s16,
    torch::Tensor out_fp16,
    int64_t n_out,
    int64_t k) {
  TORCH_CHECK(codes.is_cuda() && codes.dtype() == torch::kUInt8 && codes.is_contiguous());
  TORCH_CHECK(s16.is_cuda() && s16.dtype() == torch::kHalf && s16.is_contiguous());
  TORCH_CHECK(out_fp16.is_cuda() && out_fp16.dtype() == torch::kHalf && out_fp16.is_contiguous());
  const int N_out = (int)n_out;
  const int K = (int)k;
  const int N_pad = (int)s16.numel();
  TORCH_CHECK(N_out >= 1 && N_out <= N_pad && N_pad % 32 == 0 && K >= 32 && K % 32 == 0);
  TORCH_CHECK(codes.numel() == (int64_t)N_pad * K);
  TORCH_CHECK(out_fp16.numel() >= (int64_t)N_out * K);
  TORCH_CHECK(is_aligned(codes, 16) && is_aligned(out_fp16, 16));

  const at::cuda::CUDAGuard g(codes.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int work = ((N_out + 31) >> 5) * (K >> 5);
  k_q4s_fp8_dequant_qpn8<<<(work + 3) >> 2, 128, 0, st>>>(
      codes.data_ptr<uint8_t>(),
      reinterpret_cast<const __half*>(s16.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out_fp16.data_ptr<at::Half>()),
      N_out, K);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void q4s_fp8_pack_qpn8(
    torch::Tensor w_fp8_u8,
    torch::Tensor s32,
    torch::Tensor codes,
    torch::Tensor s16) {
  TORCH_CHECK(w_fp8_u8.is_cuda() && w_fp8_u8.dtype() == torch::kUInt8 && w_fp8_u8.dim() == 2 && w_fp8_u8.is_contiguous());
  TORCH_CHECK(s32.is_cuda() && s32.dtype() == torch::kFloat && s32.is_contiguous());
  TORCH_CHECK(codes.is_cuda() && codes.dtype() == torch::kUInt8 && codes.is_contiguous());
  TORCH_CHECK(s16.is_cuda() && s16.dtype() == torch::kHalf && s16.is_contiguous());
  const int N_pad = (int)w_fp8_u8.size(0);
  const int K = (int)w_fp8_u8.size(1);
  TORCH_CHECK(N_pad >= 32 && N_pad % 32 == 0 && K >= 32 && K % 32 == 0);
  TORCH_CHECK(s32.numel() == N_pad && s16.numel() == N_pad && codes.numel() == (int64_t)N_pad * K);

  const at::cuda::CUDAGuard g(w_fp8_u8.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int work = (N_pad >> 5) * (K >> 5);
  k_q4s_fp8_pack_qpn8<<<(work + 3) >> 2, 128, 0, st>>>(
      w_fp8_u8.data_ptr<uint8_t>(),
      s32.data_ptr<float>(),
      codes.data_ptr<uint8_t>(),
      reinterpret_cast<__half*>(s16.data_ptr<at::Half>()),
      N_pad, K);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

std::vector<std::string> q4s_fp8_linear_configs() {
  std::vector<std::string> v;
  v.reserve(NLIN_CFG);
  for (int i = 0; i < NLIN_CFG; i++) {
    v.push_back(std::to_string(LIN_CFGS[i].r8) + ":" + std::to_string(LIN_CFGS[i].cols) + ":" + LIN_CFGS[i].name);
  }
  return v;
}

std::vector<std::string> q4s_fp8_gdn_configs() {
  std::vector<std::string> v;
  v.reserve(NGDN_CFG);
  for (int i = 0; i < NGDN_CFG; i++) {
    v.push_back(std::to_string(GDN_CFGS[i].r8) + ":" + std::to_string(GDN_CFGS[i].cols) + ":" + GDN_CFGS[i].name);
  }
  return v;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init, pybind11::arg("device_index") = -1,
        "Pre-initialize CUDA SMEM carveouts on device (call before CUDA graph capture)");
  m.def("q4s_fp8_linear", &q4s_fp8_linear,
        "Volta sm_70 single-pass QPN8 FP8 W8A16 linear (M=1..64, FP16 or FP32 out)");
  m.def("q4s_fp8_qsa_input", &q4s_fp8_qsa_input,
        "Volta sm_70 1-launch fused QSA QPN8 input (qkv | idx_qk, M=1..64)");
  m.def("q4s_fp8_gdn_input_split", &q4s_fp8_gdn_input_split,
        "Volta sm_70 1-launch fused GDN QPN8 (qkv | z) + FP16 (b | a) (M=1..64)");
  m.def("q4s_fp16_ba_split", &q4s_fp16_ba_split,
        "Coalesced FP16 GDN b/a GEMM + split for M=65..256");
  m.def("q4s_fp8_prefill2d", &q4s_fp8_prefill2d,
        "Volta sm_70 2D-tiled single-pass QPN8 FP8 W8A16 linear (M>64)");
  m.def("q4s_fp8_prefill2d_split", &q4s_fp8_prefill2d_split,
        "Volta sm_70 2D-tiled single-pass QPN8 FP8 W8A16 split output (M>64)");
  m.def("q4s_fp8_hc_down_silu", &q4s_fp8_hc_down_silu,
        "Volta sm_70 split-K QPN8 HC down (8192->260|256) + FP16 boundary + silu(v/4) & inj split (M=1..64)");
  m.def("q4s_fp8_hc_down_epilogue", &q4s_fp8_hc_down_epilogue,
        "Fused FP16 HC down silu(v/4) & inj split epilogue (M>64)");
  m.def("q4s_fp8_hc_up_mix", &q4s_fp8_hc_up_mix,
        "Volta sm_70 1-launch branch-parallel QPN8 HC up (256->8192) + FP16 gate boundary + 4-branch sigmoid mean (M=1..256)");
  m.def("q4s_fp8_hc_gate_mix", &q4s_fp8_hc_gate_mix,
        "Coalesced 4-branch sigmoid gate mix for M>256");
  m.def("q4s_fp8_dequant_qpn8", &q4s_fp8_dequant_qpn8,
        "Coalesced QPN8 [K, N_pad] u8 -> row-major [N_out, K] FP16 unpacker");
  m.def("q4s_fp8_pack_qpn8", &q4s_fp8_pack_qpn8,
        "Exact QPN8 packer fallback matching fp8_qpn8_prepare_sm70");
  m.def("q4s_fp8_linear_configs", &q4s_fp8_linear_configs, "List linear kernel configs");
  m.def("q4s_fp8_gdn_configs", &q4s_fp8_gdn_configs, "List GDN fused kernel configs");
}
