// SPDX-License-Identifier: Apache-2.0
// q4s_ep4_gguf_fused.cu - 1-launch persistent Volta (sm_70) HMMA.884 EP=4 GGUF MoE kernel (M <= 8)
// plus fast GPU raw-GGUF -> split-plane / 32-col HMMA-tiled split-plane repack kernels (Q8_0 & Q6_K).
//
// Targets Unsloth Qwen4-35B-A3B-GGUF (UD-Q6_K_XL, UD-Q8_K_XL, Q8_0; layers 0..39):
//   H = 2048, I = 512 (full width per expert under EP=4), N13 = 1024 (stacked [gate_0..511, up_0..511]),
//   E = 256 total routed experts -> E_local = 64 per TP rank, top_k = 8, FP16 activations/output.
//
// 100%-coalesced 32-col HMMA-tiled split-plane routed expert layout (0 extra bytes vs raw GGUF):
//   Every 32-row tile `t in [0..N/32)` permutes rows by Volta HMMA.884 lane order:
//     col(lane) = ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0)
//   so all 32 lanes of a warp read 32 contiguous elements at `base + lane` on EVERY plane:
//   - Q8_0 (type=8, 34 B / 32 weights, 204 MiB/layer):
//       q_tiled [E_local, N, K]      int8    -> [E_local, N/32, K/16, 32] of uint4 (512 B/warp!)
//       d_tiled [E_local, N, K/32]   float16 -> [E_local, N/32, K/32, 32] of half  ( 64 B/warp!)
//   - Q6_K (type=14, 210 B / 256 weights, 157.5 MiB/layer):
//       ql_tiled [E_local, N, K/2]   uint8   -> [E_local, N/32, K/16, 32] of uint2 (256 B/warp!)
//       qh_tiled [E_local, N, K/4]   uint8   -> [E_local, N/32, K/16, 32] of u32   (128 B/warp!)
//       sc_tiled [E_local, N, K/16]  int8    -> [E_local, N/32, K/16, 32] of i8    ( 32 B/warp!)
//       d_tiled  [E_local, N, K/256] float16 -> [E_local, N/32, K/256,32] of half  ( 64 B/warp!)
//
// Fuses router GEMV + exact FP32 softmax top-8 renormalize + EP4 local filter + stacked
// HMMA.884 W13/SwiGLU + HMMA.884 W2 + slot-order token sum + optional fused `shared_expert`
// (BOTH FP16 on UD-Q8_K_XL AND linear split-plane Q8_0 on UD-Q6_K_XL / Q8_0) into ONE persistent
// 80-CTA x 1024-thread launch (zero host sync, zero memset, zero register spills, CUDA-graph safe).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

namespace {

constexpr int kMaxDevs = 32;
constexpr int kQTypeQ8_0 = 8;
constexpr int kQTypeQ6_K = 14;

constexpr int kShNone = 0;
constexpr int kShFp16 = 1;
constexpr int kShQ8_0 = 2;

constexpr int kE = 256;
constexpr int kELocal = 64;
constexpr int kTopK = 8;
constexpr int kH = 2048;
constexpr int kI = 512;
constexpr int kN13 = 2 * kI;                 // 1024
constexpr int kMaxM = 8;
constexpr int kMaxR = kMaxM * kTopK;         // 64 max routes
constexpr int kShI = 128;                    // TP4-sharded shared_expert intermediate width
constexpr int kThreads = 1024;
constexpr int kWarps = 32;
constexpr int kGrid = 80;                    // 1 CTA per SM on Tesla V100-SXM2 (80 SMs)
constexpr int kRW = 8;                       // router warps per row (256 threads x 8 cols = 2048)
constexpr int kRowsPerCtaR = kWarps / kRW;   // 4 router rows/CTA max

constexpr int kTiles13 = kN13 / 32;          // 32 tiles (0..15 = gate, 16..31 = up)
constexpr int kPairs13 = kI / 32;            // 16 (gate, up) tile pairs per active local expert
constexpr int kCG13 = kH / 16;               // 128 K=16 groups
constexpr int kS13 = 16;                     // 16 K-splits per half (2 halves x 16 = 32 warps)
constexpr int kNG13 = kCG13 / kS13;          // 8 K=16 groups per warp (exact 4 Q8_0 blocks, 1/2 Q6_K sb)

constexpr int kTiles2 = kH / 32;             // 64 output 32-col tiles of W2
constexpr int kCG2 = kI / 16;                // 32 K=16 groups
constexpr int kS2 = 8;                       // 8 K-splits per expert in W2
constexpr int kNG2 = kCG2 / kS2;             // 4 K=16 groups per warp (exact 2 Q8_0 blocks, 1/4 Q6_K sb)
constexpr int kPerIter2 = kWarps / kS2;      // 4 distinct local experts processed in parallel

constexpr size_t kMaxStage = 46 * 1024;      // 47,104 B dyn SMEM (static ~43 KB + 46 KB <= 96 KB)
constexpr int kMaxStageRoutes =
    static_cast<int>(kMaxStage / (static_cast<size_t>(kI) * sizeof(__half)));  // 46

static_assert(kH == 2048 && kI == 512, "Fixed Q4S geometry H=2048, I=512");
static_assert(kRW * 32 * 8 == kH, "Router tiling must cover kH");
static_assert(kRowsPerCtaR * kGrid >= kE + 1, "Grid router rows must cover kE + shared gate");
static_assert(kCG13 % kS13 == 0 && (kNG13 % 2 == 0), "W13 split divisibility");
static_assert(kCG2 % kS2 == 0 && (kNG2 % 2 == 0), "W2 split divisibility");
static_assert(kTiles2 <= kGrid, "W2 tiles must fit within persistent grid");
static_assert(kMaxStageRoutes == 46, "46 KB dynamic SMEM holds 46 routes of I=512 FP16");

#define CUDA_CHECK(call)                                                               \
  do {                                                                                 \
    cudaError_t _err = (call);                                                         \
    TORCH_CHECK(_err == cudaSuccess, "CUDA error: ", cudaGetErrorString(_err));        \
  } while (0)

// ---------------------------------------------------------------------------
// Low-level Volta (sm_70) HMMA.884, streaming load & unpack primitives
// ---------------------------------------------------------------------------

__device__ __forceinline__ int hmma_col_of_lane(int lane) {
  return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
}

__device__ __forceinline__ void mma884(
    float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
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

__device__ __forceinline__ float swiglu_weighted(float g, float u, float gamma) {
  const float sig = __fdiv_rn(1.0f, 1.0f + expf(-g));
  return ((g * sig) * u) * gamma;
}

__device__ __forceinline__ void unpack_i8x4(
    unsigned w4, float& f0, float& f1, float& f2, float& f3) {
  f0 = static_cast<float>(static_cast<int8_t>(w4 & 0xFFu));
  f1 = static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu));
  f2 = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu));
  f3 = static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu));
}

__device__ __forceinline__ void fma8_h8(
    float& acc,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    const uint4& xv) {
  const __half2* xh = reinterpret_cast<const __half2*>(&xv);
  const float2 f0 = __half22float2(xh[0]);
  const float2 f1 = __half22float2(xh[1]);
  const float2 f2 = __half22float2(xh[2]);
  const float2 f3 = __half22float2(xh[3]);
  acc = __fmaf_rn(w0, f0.x, acc);
  acc = __fmaf_rn(w1, f0.y, acc);
  acc = __fmaf_rn(w2, f1.x, acc);
  acc = __fmaf_rn(w3, f1.y, acc);
  acc = __fmaf_rn(w4, f2.x, acc);
  acc = __fmaf_rn(w5, f2.y, acc);
  acc = __fmaf_rn(w6, f3.x, acc);
  acc = __fmaf_rn(w7, f3.y, acc);
}

// Branchless Q8_0 k=0..7 HMMA.884 step (100% zero-RAW-stall).
__device__ __forceinline__ void mma_q8_k8_1(
    unsigned w03, unsigned w47, unsigned d_h2, const uint4& a, float (&acc)[8]) {
  const unsigned wx0 = w03 ^ 0x80808080u;
  const unsigned b0 = hmul2u(hsub2u(__byte_perm(wx0, 0x64006400u, 0x5150), 0x64806480u), d_h2);
  const unsigned b1 = hmul2u(hsub2u(__byte_perm(wx0, 0x64006400u, 0x5352), 0x64806480u), d_h2);
  mma884(acc, a.x, a.y, b0, b1);
  const unsigned wx1 = w47 ^ 0x80808080u;
  const unsigned b2 = hmul2u(hsub2u(__byte_perm(wx1, 0x64006400u, 0x5150), 0x64806480u), d_h2);
  const unsigned b3 = hmul2u(hsub2u(__byte_perm(wx1, 0x64006400u, 0x5352), 0x64806480u), d_h2);
  mma884(acc, a.z, a.w, b2, b3);
}

// Branchless Q6_K k=0..7 HMMA.884 step (100% zero-RAW-stall).
__device__ __forceinline__ void mma_q6_k8_1(
    unsigned ql4, unsigned qh2, unsigned ds_h2, const uint4& a, float (&acc)[8]) {
  {
    const unsigned ql_b0 = ql4 & 0xFFu;
    const unsigned ql_b1 = (ql4 >> 8) & 0xFFu;
    const unsigned qh_b0 = qh2 & 0xFFu;
    const unsigned p01 = 0x64006400u | (ql_b0 & 0x0Fu) | ((ql_b0 & 0xF0u) << 12) |
                         ((qh_b0 & 0x03u) << 4) | ((qh_b0 & 0x0Cu) << 18);
    const unsigned p23 = 0x64006400u | (ql_b1 & 0x0Fu) | ((ql_b1 & 0xF0u) << 12) |
                         (qh_b0 & 0x30u) | ((qh_b0 & 0xC0u) << 14);
    mma884(acc, a.x, a.y,
           hmul2u(hsub2u(p01, 0x64206420u), ds_h2),
           hmul2u(hsub2u(p23, 0x64206420u), ds_h2));
  }
  {
    const unsigned ql_b2 = (ql4 >> 16) & 0xFFu;
    const unsigned ql_b3 = (ql4 >> 24) & 0xFFu;
    const unsigned qh_b1 = (qh2 >> 8) & 0xFFu;
    const unsigned p45 = 0x64006400u | (ql_b2 & 0x0Fu) | ((ql_b2 & 0xF0u) << 12) |
                         ((qh_b1 & 0x03u) << 4) | ((qh_b1 & 0x0Cu) << 18);
    const unsigned p67 = 0x64006400u | (ql_b3 & 0x0Fu) | ((ql_b3 & 0xF0u) << 12) |
                         (qh_b1 & 0x30u) | ((qh_b1 & 0xC0u) << 14);
    mma884(acc, a.z, a.w,
           hmul2u(hsub2u(p45, 0x64206420u), ds_h2),
           hmul2u(hsub2u(p67, 0x64206420u), ds_h2));
  }
}

// One warp: 32 output columns (`w_tile`) of local `expert` over K=16 groups `[g0, g0 + ng)`
// (ng is even: 8 for W13, 4 for W2; all within 1 Q6_K super-block since ng <= 8 <= 16!)
// against up to 8 activation rows using 100%-coalesced 32-col HMMA-tiled split-plane weights.
template <int QTYPE, bool kUseLdcg>
__device__ __forceinline__ void gemv_gguf_tiled_rows(
    float (&acc)[8],
    const uint4* __restrict__ row_u4,
    const uint8_t* __restrict__ W_p0,
    const uint8_t* __restrict__ W_p1,
    const int8_t* __restrict__ W_p2,
    const __half* __restrict__ W_d,
    int expert,
    int w_tile,
    int nt,
    int cgroups,
    int g0,
    int ng,
    int lane) {
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

  const size_t tile_idx = static_cast<size_t>(expert) * static_cast<size_t>(nt) +
                          static_cast<size_t>(w_tile);
  const size_t cg_base = tile_idx * static_cast<size_t>(cgroups) * 32u + static_cast<size_t>(lane);

  if constexpr (QTYPE == kQTypeQ8_0) {
    const uint4* wp = reinterpret_cast<const uint4*>(W_p0) + cg_base;
    const __half* dp = W_d + tile_idx * static_cast<size_t>(cgroups >> 1) * 32u + static_cast<size_t>(lane);

    // Step 2 K=16 groups (= 1 exact Q8_0 32-weight block) per iteration.
    for (int j = 0; j < ng; j += 2) {
      const int cg = g0 + j;
      const uint4 w0 = ldg_u4_na(wp + static_cast<size_t>(cg) * 32u);
      const uint4 w1 = ldg_u4_na(wp + static_cast<size_t>(cg + 1) * 32u);
      const unsigned d_h2 = half_to_h2u(__ldg(dp + static_cast<size_t>(cg >> 1) * 32u));

      uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a2 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a3 = make_uint4(0u, 0u, 0u, 0u);
      if (row_u4 != nullptr) {
        const uint4* ap = row_u4 + static_cast<size_t>(cg) * 2u;
        if constexpr (kUseLdcg) {
          a0 = __ldcg(ap + 0); a1 = __ldcg(ap + 1);
          a2 = __ldcg(ap + 2); a3 = __ldcg(ap + 3);
        } else {
          a0 = ap[0]; a1 = ap[1];
          a2 = ap[2]; a3 = ap[3];
        }
      }
      mma_q8_k8_1(w0.x, w0.y, d_h2, a0, acc);
      mma_q8_k8_1(w0.z, w0.w, d_h2, a1, acc);
      mma_q8_k8_1(w1.x, w1.y, d_h2, a2, acc);
      mma_q8_k8_1(w1.z, w1.w, d_h2, a3, acc);
    }
  } else {
    // Q6_K: ng <= 8 and g0 is a multiple of ng (8 for W13, 4 for W2), so ALL ng groups lie
    // inside a SINGLE 256-weight super-block `sb = g0 >> 4`! Load `d_f` ONCE per warp!
    const uint2* ql_p = reinterpret_cast<const uint2*>(W_p0) + cg_base;
    const unsigned* qh_p = reinterpret_cast<const unsigned*>(W_p1) + cg_base;
    const int8_t* sc_p = W_p2 + cg_base;
    const __half* dp = W_d + tile_idx * static_cast<size_t>(cgroups >> 4) * 32u + static_cast<size_t>(lane);
    const float d_f = __half2float(__ldg(dp + static_cast<size_t>(g0 >> 4) * 32u));

    for (int j = 0; j < ng; j += 2) {
      const int cg = g0 + j;
      const size_t off0 = static_cast<size_t>(cg) * 32u;
      const size_t off1 = off0 + 32u;
      const uint2 ql0 = ldg_u2_na(ql_p + off0);
      const unsigned qh0 = ldg_u32_na(qh_p + off0);
      const int sc0 = static_cast<int>(__ldg(sc_p + off0));
      const uint2 ql1 = ldg_u2_na(ql_p + off1);
      const unsigned qh1 = ldg_u32_na(qh_p + off1);
      const int sc1 = static_cast<int>(__ldg(sc_p + off1));

      uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
      if (row_u4 != nullptr) {
        const uint4* ap = row_u4 + static_cast<size_t>(cg) * 2u;
        if constexpr (kUseLdcg) {
          a0 = __ldcg(ap + 0); a1 = __ldcg(ap + 1);
        } else {
          a0 = ap[0]; a1 = ap[1];
        }
      }
      const unsigned ds0 = f32_to_h2u(d_f * static_cast<float>(sc0));
      mma_q6_k8_1(ql0.x, qh0 & 0xFFFFu, ds0, a0, acc);
      mma_q6_k8_1(ql0.y, qh0 >> 16, ds0, a1, acc);

      uint4 a2 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a3 = make_uint4(0u, 0u, 0u, 0u);
      if (row_u4 != nullptr) {
        const uint4* ap = row_u4 + static_cast<size_t>(cg + 1) * 2u;
        if constexpr (kUseLdcg) {
          a2 = __ldcg(ap + 0); a3 = __ldcg(ap + 1);
        } else {
          a2 = ap[0]; a3 = ap[1];
        }
      }
      const unsigned ds1 = f32_to_h2u(d_f * static_cast<float>(sc1));
      mma_q6_k8_1(ql1.x, qh1 & 0xFFFFu, ds1, a2, acc);
      mma_q6_k8_1(ql1.y, qh1 >> 16, ds1, a3, acc);
    }
  }
}

// Order-preserving 64-bit tie-breaking key for FP32 logit (lower expert index wins ties).
__device__ __forceinline__ uint64_t make_logit_key(float logit, int e, int E) {
  if (isnan(logit)) return static_cast<uint64_t>(E - e);
  const float norm = (logit == 0.0f) ? 0.0f : logit;
  unsigned bits = __float_as_uint(norm);
  bits ^= (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return (static_cast<uint64_t>(bits) << 16) | static_cast<uint64_t>(E - e);
}

template <bool USE_LDCG>
__device__ __forceinline__ void warp_select_top8_softmax(
    const float* __restrict__ row_logits,
    int E,
    int lo,
    int hi,
    bool is_pad,
    int& out_local,
    float& out_weight) {
  const int lane = threadIdx.x & 31;
  float my_logit[8];
  unsigned used_mask = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = lane + j * 32;
    if (e < E) {
      const float lg = USE_LDCG ? __ldcg(row_logits + e) : row_logits[e];
      my_logit[j] = isnan(lg) ? -INFINITY : ((lg == 0.0f) ? 0.0f : lg);
    } else {
      my_logit[j] = -INFINITY;
      used_mask |= (1u << j);
    }
  }

  int my_sel_id = 0;
  float my_sel_logit = -INFINITY;

#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float best_l = -INFINITY;
    int best_j = -1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (!(used_mask & (1u << j))) {
        if (best_j < 0 || my_logit[j] > best_l) {
          best_l = my_logit[j];
          best_j = j;
        }
      }
    }
    const uint64_t local_k =
        (best_j >= 0) ? make_logit_key(best_l, lane + best_j * 32, E) : 0ull;
    uint64_t g_k = local_k;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      const unsigned lo_w = __shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned>(g_k), off);
      const unsigned hi_w = __shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned>(g_k >> 32), off);
      const uint64_t ok = (static_cast<uint64_t>(hi_w) << 32) | lo_w;
      if (ok > g_k) g_k = ok;
    }
    const bool is_winner = (best_j >= 0 && local_k == g_k);
    const int win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, is_winner)) - 1;
    const float g_l = __shfl_sync(0xFFFFFFFFu, best_l, win_lane);
    if (is_winner) {
      used_mask |= (1u << best_j);
    }
    if (lane == k) {
      my_sel_id = E - static_cast<int>(g_k & 0xFFFFull);
      my_sel_logit = g_l;
    }
  }

  const float lv = (lane < 8) ? my_sel_logit : -INFINITY;
  float max_l = lv;
  max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, 4));
  max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, 2));
  max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, 1));

  const float sh = (lane < 8) ? (isfinite(max_l) ? expf(lv - max_l) : 1.0f) : 0.0f;
  float tot = sh + __shfl_xor_sync(0xFFFFFFFFu, sh, 2);
  tot = tot + __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
  tot = tot + __shfl_xor_sync(0xFFFFFFFFu, tot, 4);

  out_weight = (lane < 8) ? __fdiv_rn(sh, tot) : 0.0f;
  out_local = (lane < 8 && !is_pad && my_sel_id >= lo && my_sel_id < hi)
                  ? (my_sel_id - lo)
                  : -1;
}

__device__ __forceinline__ void grid_barrier(unsigned* ctr, int G) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned old = atomicInc(ctr, 2u * static_cast<unsigned>(G) - 1u);
    const bool ph1 = old >= static_cast<unsigned>(G);
    volatile unsigned* vc = ctr;
    while (true) {
      const unsigned v = *vc;
      if (ph1 ? (v < static_cast<unsigned>(G)) : (v >= static_cast<unsigned>(G))) break;
    }
    __threadfence();
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// 1. Fast GPU Raw-GGUF Repack Kernels (Linear Split & 32-Col HMMA-Tiled Split)
// ---------------------------------------------------------------------------

// Linear split-plane Q8_0 (used for Q8_0 shared_expert):
//   raw [N, (K/32)*34] u8 -> q [N, K] i8 + d [N, K/32] f16.
__global__ void __launch_bounds__(256, 4)
k_repack_q8_0_raw_to_split(
    const uint8_t* __restrict__ raw,
    int8_t* __restrict__ out_q,
    __half* __restrict__ out_d,
    int total_blocks) {
  const int blk = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (blk >= total_blocks) return;
  const int lane = threadIdx.x & 31;
  const uint8_t* src = raw + static_cast<size_t>(blk) * 34u;
  if (lane == 0) {
    const uint16_t d_bits =
        static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
    out_d[blk] = *reinterpret_cast<const __half*>(&d_bits);
  }
  out_q[static_cast<size_t>(blk) * 32u + lane] = static_cast<int8_t>(src[2 + lane]);
}

// 32-col HMMA-tiled split-plane Q8_0 (used for routed EP4 experts):
//   raw [N, (K/32)*34] u8 -> q_tiled [N/32, K/16, 32] uint4 + d_tiled [N/32, K/32, 32] half.
// 1 warp (32 lanes = 32 rows of tile in HMMA lane order) per (tile, blk); 8 warps/CTA.
__global__ void __launch_bounds__(256, 4)
k_repack_q8_0_raw_to_tiled(
    const uint8_t* __restrict__ raw,
    uint4* __restrict__ out_q_u4,
    __half* __restrict__ out_d,
    int n_tiles,
    int n_blocks) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int total_warps = n_tiles * n_blocks;
  if (warp_global >= total_warps) return;
  const int tile = warp_global / n_blocks;
  const int blk = warp_global - tile * n_blocks;
  const int lane = threadIdx.x & 31;
  const int row = tile * 32 + hmma_col_of_lane(lane);
  const uint8_t* src =
      raw + (static_cast<size_t>(row) * static_cast<size_t>(n_blocks) + static_cast<size_t>(blk)) * 34u;

  const uint16_t d_bits = static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
  out_d[static_cast<size_t>(warp_global) * 32u + lane] = *reinterpret_cast<const __half*>(&d_bits);

  auto load_u32_unaligned = [](const uint8_t* p) -> unsigned {
    return static_cast<unsigned>(p[0]) | (static_cast<unsigned>(p[1]) << 8) |
           (static_cast<unsigned>(p[2]) << 16) | (static_cast<unsigned>(p[3]) << 24);
  };
  uint4 q0, q1;
  q0.x = load_u32_unaligned(src + 2);
  q0.y = load_u32_unaligned(src + 6);
  q0.z = load_u32_unaligned(src + 10);
  q0.w = load_u32_unaligned(src + 14);
  q1.x = load_u32_unaligned(src + 18);
  q1.y = load_u32_unaligned(src + 22);
  q1.z = load_u32_unaligned(src + 26);
  q1.w = load_u32_unaligned(src + 30);

  const size_t cgroups = static_cast<size_t>(n_blocks) * 2u;
  const size_t dst_cg0 =
      (static_cast<size_t>(tile) * cgroups + static_cast<size_t>(blk) * 2u) * 32u + lane;
  out_q_u4[dst_cg0] = q0;
  out_q_u4[dst_cg0 + 32u] = q1;
}

__device__ __forceinline__ uint8_t q6k_raw_extract_u6(const uint8_t* sh, int idx) {
  const int h = idx >> 7;
  const int rem = idx & 127;
  const int nib = rem >> 6;
  const int j = rem & 63;
  const int p = rem >> 5;
  const int l = rem & 31;
  const uint8_t lo4 = (sh[h * 64 + j] >> (nib * 4)) & 0x0Fu;
  const uint8_t hi2 = (sh[128 + h * 32 + l] >> (p * 2)) & 0x03u;
  return static_cast<uint8_t>(lo4 | (hi2 << 4));
}

// Linear split-plane Q6_K repack (standalone helper):
__global__ void __launch_bounds__(128, 8)
k_repack_q6_k_raw_to_split(
    const uint8_t* __restrict__ raw,
    uint8_t* __restrict__ out_ql,
    uint8_t* __restrict__ out_qh,
    int8_t* __restrict__ out_sc,
    __half* __restrict__ out_d,
    int total_sbs) {
  const int sb = blockIdx.x;
  if (sb >= total_sbs) return;
  __shared__ uint8_t sh[210];
  const int tid = threadIdx.x;
  const uint8_t* src = raw + static_cast<size_t>(sb) * 210u;

  sh[tid] = src[tid];
  if (tid + 128 < 210) sh[tid + 128] = src[tid + 128];
  __syncthreads();

  const uint8_t u0 = q6k_raw_extract_u6(sh, 2 * tid + 0);
  const uint8_t u1 = q6k_raw_extract_u6(sh, 2 * tid + 1);
  out_ql[static_cast<size_t>(sb) * 128u + tid] =
      static_cast<uint8_t>((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));

  if (tid < 64) {
    const uint8_t h0 = q6k_raw_extract_u6(sh, 4 * tid + 0) >> 4;
    const uint8_t h1 = q6k_raw_extract_u6(sh, 4 * tid + 1) >> 4;
    const uint8_t h2 = q6k_raw_extract_u6(sh, 4 * tid + 2) >> 4;
    const uint8_t h3 = q6k_raw_extract_u6(sh, 4 * tid + 3) >> 4;
    out_qh[static_cast<size_t>(sb) * 64u + tid] =
        static_cast<uint8_t>(h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
  }
  if (tid < 16) {
    out_sc[static_cast<size_t>(sb) * 16u + tid] = static_cast<int8_t>(sh[192 + tid]);
  }
  if (tid == 0) {
    const uint16_t d_bits =
        static_cast<uint16_t>(sh[208]) | (static_cast<uint16_t>(sh[209]) << 8);
    out_d[sb] = *reinterpret_cast<const __half*>(&d_bits);
  }
}

// 32-col HMMA-tiled split-plane Q6_K repack (used for routed EP4 experts):
//   raw [N, (K/256)*210] u8 ->
//     out_ql_u2  [N/32, K/16, 32] uint2   (16 linear low nibbles)
//     out_qh_u32 [N/32, K/16, 32] uint32  (16 linear high 2-bits)
//     out_sc     [N/32, K/16, 32] int8    (1 sub-block scale)
//     out_d      [N/32, K/256,32] half    (1 super-block scale)
// 1 CTA (128 threads = 4 warps) per (tile, sb).
__global__ void __launch_bounds__(128, 8)
k_repack_q6_k_raw_to_tiled(
    const uint8_t* __restrict__ raw,
    uint2* __restrict__ out_ql_u2,
    unsigned* __restrict__ out_qh_u32,
    int8_t* __restrict__ out_sc,
    __half* __restrict__ out_d,
    int n_tiles,
    int n_sbs) {
  const int tile = blockIdx.x;
  const int sb = blockIdx.y;
  if (tile >= n_tiles || sb >= n_sbs) return;

  __shared__ uint8_t sh[32][212];  // 6,784 B: 32 rows x 210 bytes (padded to 4B)
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Stage all 32 rows of super-block `sb` into SMEM in parallel.
  for (int r = warp; r < 32; r += 4) {
    const uint8_t* src = raw +
        (static_cast<size_t>(tile * 32 + r) * static_cast<size_t>(n_sbs) + static_cast<size_t>(sb)) * 210u;
    for (int b = lane; b < 210; b += 32) {
      sh[r][b] = src[b];
    }
  }
  __syncthreads();

  const int r_hmma = hmma_col_of_lane(lane);
  const uint8_t* row_sh = sh[r_hmma];
  const size_t cgroups = static_cast<size_t>(n_sbs) * 16u;

  if (warp == 0) {
    const uint16_t d_bits =
        static_cast<uint16_t>(row_sh[208]) | (static_cast<uint16_t>(row_sh[209]) << 8);
    out_d[(static_cast<size_t>(tile) * static_cast<size_t>(n_sbs) + static_cast<size_t>(sb)) * 32u + lane] =
        *reinterpret_cast<const __half*>(&d_bits);
  }

  for (int g = warp; g < 16; g += 4) {
    const int base_idx = g * 16;
    uint8_t u[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      u[i] = q6k_raw_extract_u6(row_sh, base_idx + i);
    }
    uint2 ql_v;
    ql_v.x = (static_cast<unsigned>((u[0] & 0xFu) | ((u[1] & 0xFu) << 4)) << 0) |
             (static_cast<unsigned>((u[2] & 0xFu) | ((u[3] & 0xFu) << 4)) << 8) |
             (static_cast<unsigned>((u[4] & 0xFu) | ((u[5] & 0xFu) << 4)) << 16) |
             (static_cast<unsigned>((u[6] & 0xFu) | ((u[7] & 0xFu) << 4)) << 24);
    ql_v.y = (static_cast<unsigned>((u[8] & 0xFu) | ((u[9] & 0xFu) << 4)) << 0) |
             (static_cast<unsigned>((u[10] & 0xFu) | ((u[11] & 0xFu) << 4)) << 8) |
             (static_cast<unsigned>((u[12] & 0xFu) | ((u[13] & 0xFu) << 4)) << 16) |
             (static_cast<unsigned>((u[14] & 0xFu) | ((u[15] & 0xFu) << 4)) << 24);

    unsigned qh_v = 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      qh_v |= static_cast<unsigned>(u[i] >> 4) << (2 * i);
    }

    const size_t dst =
        (static_cast<size_t>(tile) * cgroups + static_cast<size_t>(sb) * 16u + static_cast<size_t>(g)) * 32u +
        static_cast<size_t>(lane);
    out_ql_u2[dst] = ql_v;
    out_qh_u32[dst] = qh_v;
    out_sc[dst] = static_cast<int8_t>(row_sh[192 + g]);
  }
}

// ---------------------------------------------------------------------------
// 2. Persistent 80-CTA Volta sm_70 HMMA.884 EP=4 GGUF MoE Kernel (M <= 8)
// ---------------------------------------------------------------------------

struct Ep4Tables {
  uint32_t exp_tok_mask[kELocal];       // 256 B
  float    exp_tok_w[kELocal * kMaxM];  // 2048 B
  float    w_of[kMaxR];                 // 256 B
  int8_t   sel_el[kMaxR];               // 64 B
  int8_t   tok_slot_lr[kMaxR];          // 64 B
  uint8_t  dmap[kELocal];               // 64 B
  uint8_t  dexp[kELocal];               // 64 B
  uint8_t  nrows[kELocal];              // 64 B
  uint8_t  d_route_off[kELocal];        // 64 B
  uint8_t  tok_of[kMaxR];               // 64 B
  int      D_local;                     // 4 B
  int      n_local_routes;              // 4 B
};

union Out13Smem {
  __half2 h2[8][16];
  uint4   u4[8][4];
};

union PhaseScratch {
  float     red[kRowsPerCtaR][kRW][kMaxM];  // 1,024 B (Phase R)
  Out13Smem out13;                          //   512 B (Phase W13 epilogue)
  float     routed[kMaxR * 32];             // 8,192 B (Phase W2)
};

// Static SMEM: part (32,768 B) + sh_scratch (8,192 B) + tb (3,016 B) = 43,976 B (~42.95 KB)
// + 47,104 B (46 KB) dynamic = 91,080 B (~88.95 KB <= 96 KB on Volta sm_70).
template <int W13_TYPE, int W2_TYPE, int SH_MODE>
__global__ void __launch_bounds__(kThreads, 1) q4s_ep4_gguf_moe_fused_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gate_w,
    const bool* __restrict__ is_padding,
    const uint8_t* __restrict__ W13_p0,
    const uint8_t* __restrict__ W13_p1,
    const int8_t* __restrict__ W13_p2,
    const __half* __restrict__ W13_d,
    const uint8_t* __restrict__ W2_p0,
    const uint8_t* __restrict__ W2_p1,
    const int8_t* __restrict__ W2_p2,
    const __half* __restrict__ W2_d,
    const void* __restrict__ sh_gu_w,
    const __half* __restrict__ sh_gu_d,
    const void* __restrict__ sh_dn_w,
    const __half* __restrict__ sh_dn_d,
    const __half* __restrict__ sh_gt_w,
    float* __restrict__ logits,
    __half* __restrict__ act,
    unsigned* __restrict__ counters,
    __half* __restrict__ out,
    int M,
    int expert_lo,
    int expert_hi) {
  extern __shared__ __align__(16) unsigned char stage_raw[];
  __shared__ __align__(16) float part[kWarps * 256];
  __shared__ __align__(16) PhaseScratch sh_scratch;
  __shared__ __align__(16) Ep4Tables tb;

  const int c = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  constexpr bool HAS_SHARED = (SH_MODE != kShNone);

  // ---------------- Phase R: Router GEMV (+ optional FP16/Q8_0 shared_expert gate_up+SwiGLU) ----------------
  {
    const int rr = warp / kRW;            // 0..3
    const int e = c + rr * kGrid;
    const bool do_row = (rr < kRowsPerCtaR) && (e < kE || (HAS_SHARED && e == kE));
    if (do_row) {
      const int lw = warp - rr * kRW;
      const int t = lw * 32 + lane;
      const __half* w_row_ptr = (e < kE) ? (gate_w + static_cast<size_t>(e) * kH) : sh_gt_w;
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row_ptr) + t);
      const __half2* wh = reinterpret_cast<const __half2*>(&wv);
      const float2 fw0 = __half22float2(wh[0]);
      const float2 fw1 = __half22float2(wh[1]);
      const float2 fw2 = __half22float2(wh[2]);
      const float2 fw3 = __half22float2(wh[3]);
      const uint4* x_u4_base = reinterpret_cast<const uint4*>(x);

#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (m >= M) break;
        const uint4 xv = __ldg(x_u4_base + static_cast<size_t>(m) * (kH / 8) + t);
        float acc = 0.0f;
        fma8_h8(acc, fw0.x, fw0.y, fw1.x, fw1.y, fw2.x, fw2.y, fw3.x, fw3.y, xv);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        }
        if (lane == 0) sh_scratch.red[rr][lw][m] = acc;
      }
    }
    __syncthreads();

    if (tid < kRowsPerCtaR * kMaxM) {
      const int r2 = tid / kMaxM;
      const int m = tid - r2 * kMaxM;
      const int e2 = c + r2 * kGrid;
      if (m < M && (e2 < kE || (HAS_SHARED && e2 == kE))) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kRW; ++w) v += sh_scratch.red[r2][w][m];
        if (e2 < kE) {
          logits[static_cast<size_t>(m) * kE + e2] = v;
        } else {
          logits[static_cast<size_t>(kMaxM) * kE + m] = __fdiv_rn(1.0f, 1.0f + expf(-v));
        }
      }
    }

    if constexpr (HAS_SHARED) {
      if (c < 64) {
        __syncthreads();
        const int lw = warp - rr * kRW;
        const int t = lw * 32 + lane;
        const int pair_in_cta = rr >> 1;
        const int is_up = rr & 1;
        const int sh_row = is_up * kShI + c * 2 + pair_in_cta;

        float fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7;
        if constexpr (SH_MODE == kShFp16) {
          const __half* gu_h = reinterpret_cast<const __half*>(sh_gu_w);
          const uint4 wv = __ldg(reinterpret_cast<const uint4*>(gu_h + static_cast<size_t>(sh_row) * kH) + t);
          const __half2* wh = reinterpret_cast<const __half2*>(&wv);
          const float2 f0 = __half22float2(wh[0]);
          const float2 f1 = __half22float2(wh[1]);
          const float2 f2 = __half22float2(wh[2]);
          const float2 f3 = __half22float2(wh[3]);
          fw0 = f0.x; fw1 = f0.y; fw2 = f1.x; fw3 = f1.y;
          fw4 = f2.x; fw5 = f2.y; fw6 = f3.x; fw7 = f3.y;
        } else {
          const int8_t* gu_q = reinterpret_cast<const int8_t*>(sh_gu_w);
          const uint2 wq = __ldg(reinterpret_cast<const uint2*>(gu_q + static_cast<size_t>(sh_row) * kH) + t);
          const float sc = __half2float(__ldg(sh_gu_d + static_cast<size_t>(sh_row) * (kH / 32) + (t >> 2)));
          unpack_i8x4(wq.x, fw0, fw1, fw2, fw3);
          unpack_i8x4(wq.y, fw4, fw5, fw6, fw7);
          fw0 *= sc; fw1 *= sc; fw2 *= sc; fw3 *= sc;
          fw4 *= sc; fw5 *= sc; fw6 *= sc; fw7 *= sc;
        }

        const uint4* x_u4_base = reinterpret_cast<const uint4*>(x);
#pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
          if (m >= M) break;
          const uint4 xv = __ldg(x_u4_base + static_cast<size_t>(m) * (kH / 8) + t);
          float acc = 0.0f;
          fma8_h8(acc, fw0, fw1, fw2, fw3, fw4, fw5, fw6, fw7, xv);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
          }
          if (lane == 0) sh_scratch.red[rr][lw][m] = acc;
        }
        __syncthreads();

        if (tid < M * 2) {
          const int m = tid >> 1;
          const int pi = tid & 1;
          float gv = 0.0f;
          float uv = 0.0f;
#pragma unroll
          for (int w = 0; w < kRW; ++w) {
            gv += sh_scratch.red[2 * pi + 0][w][m];
            uv += sh_scratch.red[2 * pi + 1][w][m];
          }
          const float sig = __fdiv_rn(1.0f, 1.0f + expf(-gv));
          __half* sh_act = act + static_cast<size_t>(kMaxR) * kI;
          sh_act[static_cast<size_t>(m) * kShI + c * 2 + pi] = __float2half_rn((gv * sig) * uv);
        }
      }
    }
  }
  grid_barrier(counters + 0, kGrid);

  // ---------------- Select + Local EP4 Table (replicated in every CTA) ----------------
  {
    if (tid < kELocal) tb.exp_tok_mask[tid] = 0u;
    if (tid < kMaxR) tb.sel_el[tid] = -1;
    __syncthreads();

    if (warp < M) {
      const bool pad = (is_padding != nullptr) ? is_padding[warp] : false;
      int el = -1;
      float wt = 0.0f;
      warp_select_top8_softmax<true>(
          logits + static_cast<size_t>(warp) * kE, kE, expert_lo, expert_hi, pad, el, wt);
      if (lane < kTopK) {
        tb.sel_el[warp * kTopK + lane] = static_cast<int8_t>(el);
        if (el >= 0) {
          atomicOr(&tb.exp_tok_mask[el], 1u << warp);
          tb.exp_tok_w[el * kMaxM + warp] = wt;
        }
      }
    }
    __syncthreads();

    if (warp == 0) {
      const uint32_t mk0 = tb.exp_tok_mask[lane];
      const int cnt0 = __popc(mk0);
      int off_end0 = cnt0;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, off_end0, d);
        if (lane >= d) off_end0 += n;
      }
      const int off_start0 = off_end0 - cnt0;
      const uint32_t active0 = __ballot_sync(0xFFFFFFFFu, cnt0 > 0);
      const int D0 = __popc(active0);
      const int n_routes0 = __shfl_sync(0xFFFFFFFFu, off_end0, 31);

      const int e1 = lane + 32;
      const uint32_t mk1 = tb.exp_tok_mask[e1];
      const int cnt1 = __popc(mk1);
      int off_end1 = cnt1;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, off_end1, d);
        if (lane >= d) off_end1 += n;
      }
      const int off_start1 = n_routes0 + (off_end1 - cnt1);
      const uint32_t active1 = __ballot_sync(0xFFFFFFFFu, cnt1 > 0);
      const int D1 = __popc(active1);
      const int n_routes_tot = n_routes0 + __shfl_sync(0xFFFFFFFFu, off_end1, 31);

      if (lane == 0) {
        tb.D_local = D0 + D1;
        tb.n_local_routes = n_routes_tot;
      }
      if (cnt0 > 0) {
        const int d = __popc(active0 & ((1u << lane) - 1u));
        tb.dmap[lane] = static_cast<uint8_t>(d);
        tb.dexp[d] = static_cast<uint8_t>(lane);
        tb.nrows[d] = static_cast<uint8_t>(cnt0);
        tb.d_route_off[d] = static_cast<uint8_t>(off_start0);
        int dst = off_start0;
        uint32_t m_bits = mk0;
        while (m_bits) {
          const int m = __ffs(m_bits) - 1;
          tb.tok_of[dst] = static_cast<uint8_t>(m);
          tb.w_of[dst] = tb.exp_tok_w[lane * kMaxM + m];
          dst++;
          m_bits &= (m_bits - 1u);
        }
      }
      if (cnt1 > 0) {
        const int d = D0 + __popc(active1 & ((1u << lane) - 1u));
        tb.dmap[e1] = static_cast<uint8_t>(d);
        tb.dexp[d] = static_cast<uint8_t>(e1);
        tb.nrows[d] = static_cast<uint8_t>(cnt1);
        tb.d_route_off[d] = static_cast<uint8_t>(off_start1);
        int dst = off_start1;
        uint32_t m_bits = mk1;
        while (m_bits) {
          const int m = __ffs(m_bits) - 1;
          tb.tok_of[dst] = static_cast<uint8_t>(m);
          tb.w_of[dst] = tb.exp_tok_w[e1 * kMaxM + m];
          dst++;
          m_bits &= (m_bits - 1u);
        }
      }
    }
    __syncthreads();

    if (tid < M * kTopK) {
      const int m = tid >> 3;
      const int el = static_cast<int>(tb.sel_el[tid]);
      int lr = -1;
      if (el >= 0) {
        const int d = static_cast<int>(tb.dmap[el]);
        const int pos = __popc(tb.exp_tok_mask[el] & ((1u << m) - 1u));
        lr = static_cast<int>(tb.d_route_off[d]) + pos;
      }
      tb.tok_slot_lr[tid] = static_cast<int8_t>(lr);
    }
    __syncthreads();
  }

  if constexpr (!HAS_SHARED) {
    if (tb.D_local == 0) {
      if (c < kTiles2 && tid < M * 32) {
        const int m = tid >> 5;
        const int col = tid & 31;
        out[static_cast<size_t>(m) * kH + static_cast<size_t>(c) * 32 + col] = __float2half_rn(0.0f);
      }
      return;
    }
  }

  const int a_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  uint4* act_u4 = reinterpret_cast<uint4*>(act);

  // ---------------- Phase W13 + Stacked SwiGLU (HMMA.884 on 100%-coalesced tiled GGUF) ----------------
  if (tb.D_local > 0) {
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x);
    const int tile_half = warp >> 4;  // 0 = gate (tile p), 1 = up (tile 16 + p)
    const int split = warp & 15;      // 0..15 (16 K-splits x 8 K=16 groups/warp = 128)
    const int njobs = tb.D_local * kPairs13;

    for (int job = c; job < njobs; job += kGrid) {
      const int d = job / kPairs13;
      const int p = job - d * kPairs13;
      const int expert = static_cast<int>(tb.dexp[d]);
      const int nrows = static_cast<int>(tb.nrows[d]);
      const int route_off = static_cast<int>(tb.d_route_off[d]);
      const int w_tile = p + tile_half * kPairs13;

      const uint4* rp = nullptr;
      if (a_row < nrows) {
        const int tok = static_cast<int>(tb.tok_of[route_off + a_row]);
        rp = x_u4_base + static_cast<size_t>(tok) * (kH / 8);
      }

      float acc[8];
      gemv_gguf_tiled_rows<W13_TYPE, false>(
          acc, rp, W13_p0, W13_p1, W13_p2, W13_d, expert, w_tile, kTiles13, kCG13,
          split * kNG13, kNG13, lane);

#pragma unroll
      for (int e = 0; e < 8; ++e) {
        part[warp * 256 + e * 32 + lane] = acc[e];
      }
      __syncthreads();

      if (warp == 0) {
        const int q = (lane >> 2) & 3;
        const int r_lo = (lane & 1) + ((lane & 16) ? 4 : 0);
        const int r_hi = r_lo + 2;
        const int c_lo = q * 8 + (lane & 2);
        const int c2_lo = c_lo >> 1;
        const int c2_hi = (c_lo + 4) >> 1;
        const float g_lo = (r_lo < nrows) ? tb.w_of[route_off + r_lo] : 0.0f;
        const float g_hi = (r_hi < nrows) ? tb.w_of[route_off + r_hi] : 0.0f;

        {
          float vg[4], vu[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int s = 0; s < kS13; ++s) {
              sg += part[s * 256 + e * 32 + lane];
              su += part[(kS13 + s) * 256 + e * 32 + lane];
            }
            vg[e] = sg; vu[e] = su;
          }
          if (r_lo < nrows) {
            sh_scratch.out13.h2[r_lo][c2_lo] = __floats2half2_rn(
                swiglu_weighted(vg[0], vu[0], g_lo), swiglu_weighted(vg[1], vu[1], g_lo));
          }
          if (r_hi < nrows) {
            sh_scratch.out13.h2[r_hi][c2_lo] = __floats2half2_rn(
                swiglu_weighted(vg[2], vu[2], g_hi), swiglu_weighted(vg[3], vu[3], g_hi));
          }
        }
        {
          float vg[4], vu[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int s = 0; s < kS13; ++s) {
              sg += part[s * 256 + (e + 4) * 32 + lane];
              su += part[(kS13 + s) * 256 + (e + 4) * 32 + lane];
            }
            vg[e] = sg; vu[e] = su;
          }
          if (r_lo < nrows) {
            sh_scratch.out13.h2[r_lo][c2_hi] = __floats2half2_rn(
                swiglu_weighted(vg[0], vu[0], g_lo), swiglu_weighted(vg[1], vu[1], g_lo));
          }
          if (r_hi < nrows) {
            sh_scratch.out13.h2[r_hi][c2_hi] = __floats2half2_rn(
                swiglu_weighted(vg[2], vu[2], g_hi), swiglu_weighted(vg[3], vu[3], g_hi));
          }
        }
        __syncwarp();

        if (lane < nrows * 4) {
          const int r = lane >> 2;
          const int c4 = lane & 3;
          const int lr = route_off + r;
          act_u4[static_cast<size_t>(lr) * (kI / 8) + p * 4 + c4] = sh_scratch.out13.u4[r][c4];
        }
      }
      __syncthreads();
    }
    grid_barrier(counters + 1, kGrid);
  }

  // ---------------- Phase W2 + Optional Shared Down + Slot-Order Token Sum ----------------
  {
    const int tile = c;
    if (tile >= kTiles2) return;

    if (tb.D_local > 0) {
      const bool staged = (tb.n_local_routes <= kMaxStageRoutes);
      uint4* stage_u4 = reinterpret_cast<uint4*>(stage_raw);
      if (staged) {
        const int total_u4 = tb.n_local_routes * (kI / 8);
        for (int i = tid; i < total_u4; i += kThreads) {
          stage_u4[i] = __ldcg(act_u4 + i);
        }
        __syncthreads();
      }

      const int di = warp / kS2;
      const int split = warp - di * kS2;

      for (int d0 = 0; d0 < tb.D_local; d0 += kPerIter2) {
        const int d = d0 + di;
        if (d < tb.D_local) {
          const int expert = static_cast<int>(tb.dexp[d]);
          const int nrows = static_cast<int>(tb.nrows[d]);
          const int route_off = static_cast<int>(tb.d_route_off[d]);
          float acc[8];
          if (staged) {
            const uint4* rp = (a_row < nrows)
                                  ? (stage_u4 + static_cast<size_t>(route_off + a_row) * (kI / 8))
                                  : nullptr;
            gemv_gguf_tiled_rows<W2_TYPE, false>(
                acc, rp, W2_p0, W2_p1, W2_p2, W2_d, expert, tile, kTiles2, kCG2,
                split * kNG2, kNG2, lane);
          } else {
            const uint4* rp = (a_row < nrows)
                                  ? (act_u4 + static_cast<size_t>(route_off + a_row) * (kI / 8))
                                  : nullptr;
            gemv_gguf_tiled_rows<W2_TYPE, true>(
                acc, rp, W2_p0, W2_p1, W2_p2, W2_d, expert, tile, kTiles2, kCG2,
                split * kNG2, kNG2, lane);
          }
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            part[warp * 256 + e * 32 + lane] = acc[e];
          }
        }
        __syncthreads();

        if (warp < kPerIter2) {
          const int dd = d0 + warp;
          if (dd < tb.D_local) {
            const int nrows_dd = static_cast<int>(tb.nrows[dd]);
            const int roff_dd = static_cast<int>(tb.d_route_off[dd]);
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              float sum = 0.0f;
#pragma unroll
              for (int p = 0; p < kS2; ++p) {
                sum += part[(warp * kS2 + p) * 256 + e * 32 + lane];
              }
              v[e] = sum;
            }
            const int q = (lane >> 2) & 3;
            const int r_lo = (lane & 1) + ((lane & 16) ? 4 : 0);
            const int r_hi = r_lo + 2;
            const int c_lo = q * 8 + (lane & 2);
            const int c_hi = c_lo + 4;

            if (r_lo < nrows_dd) {
              const int lr = roff_dd + r_lo;
              sh_scratch.routed[lr * 32 + c_lo + 0] = __half2float(__float2half_rn(v[0]));
              sh_scratch.routed[lr * 32 + c_lo + 1] = __half2float(__float2half_rn(v[1]));
              sh_scratch.routed[lr * 32 + c_hi + 0] = __half2float(__float2half_rn(v[4]));
              sh_scratch.routed[lr * 32 + c_hi + 1] = __half2float(__float2half_rn(v[5]));
            }
            if (r_hi < nrows_dd) {
              const int lr = roff_dd + r_hi;
              sh_scratch.routed[lr * 32 + c_lo + 0] = __half2float(__float2half_rn(v[2]));
              sh_scratch.routed[lr * 32 + c_lo + 1] = __half2float(__float2half_rn(v[3]));
              sh_scratch.routed[lr * 32 + c_hi + 0] = __half2float(__float2half_rn(v[6]));
              sh_scratch.routed[lr * 32 + c_hi + 1] = __half2float(__float2half_rn(v[7]));
            }
          }
        }
        __syncthreads();
      }
    }

    // Optional fused shared_expert down_proj (FP16 or Q8_0) * sigmoid(shared_gate).
    if constexpr (HAS_SHARED) {
      uint4* s_sh_act_u4 = reinterpret_cast<uint4*>(part + 256);   // 2,048 B
      float* s_sh_sig = part + 768;                                //    32 B
      const uint4* g_sh_act_u4 = reinterpret_cast<const uint4*>(act + static_cast<size_t>(kMaxR) * kI);
      if (tid < M * (kShI / 8)) {
        s_sh_act_u4[tid] = __ldcg(g_sh_act_u4 + tid);
      }
      if (tid < M) {
        s_sh_sig[tid] = __ldcg(logits + static_cast<size_t>(kMaxM) * kE + tid);
      }
      __syncthreads();

      const int out_col = tile * 32 + warp;
      float fw0, fw1, fw2, fw3;
      if constexpr (SH_MODE == kShFp16) {
        const __half* dn_h = reinterpret_cast<const __half*>(sh_dn_w);
        const uint2* dn_row = reinterpret_cast<const uint2*>(dn_h + static_cast<size_t>(out_col) * kShI);
        const uint2 wv = __ldg(dn_row + lane);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        const float2 f0 = __half22float2(wh[0]);
        const float2 f1 = __half22float2(wh[1]);
        fw0 = f0.x; fw1 = f0.y; fw2 = f1.x; fw3 = f1.y;
      } else {
        const int8_t* dn_q = reinterpret_cast<const int8_t*>(sh_dn_w);
        const unsigned wq = __ldg(reinterpret_cast<const unsigned*>(dn_q + static_cast<size_t>(out_col) * kShI) + lane);
        const float sc = __half2float(__ldg(sh_dn_d + static_cast<size_t>(out_col) * (kShI / 32) + (lane >> 3)));
        unpack_i8x4(wq, fw0, fw1, fw2, fw3);
        fw0 *= sc; fw1 *= sc; fw2 *= sc; fw3 *= sc;
      }

      const uint2* s_sh_act_u2 = reinterpret_cast<const uint2*>(s_sh_act_u4);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (m >= M) break;
        const uint2 av = s_sh_act_u2[m * 32 + lane];
        const __half2* ah = reinterpret_cast<const __half2*>(&av);
        const float2 fa0 = __half22float2(ah[0]);
        const float2 fa1 = __half22float2(ah[1]);
        float d = fw0 * fa0.x;
        d = __fmaf_rn(fw1, fa0.y, d);
        d = __fmaf_rn(fw2, fa1.x, d);
        d = __fmaf_rn(fw3, fa1.y, d);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          d += __shfl_xor_sync(0xFFFFFFFFu, d, off);
        }
        if (lane == 0) {
          part[m * 32 + warp] = d * s_sh_sig[m];
        }
      }
      __syncthreads();
    }

    if (tid < M * 32) {
      const int m = tid >> 5;
      const int col = tid & 31;
      float sum = HAS_SHARED ? part[m * 32 + col] : 0.0f;
      if (tb.D_local > 0) {
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          const int lr = static_cast<int>(tb.tok_slot_lr[m * kTopK + k]);
          if (lr >= 0) {
            sum += sh_scratch.routed[lr * 32 + col];
          }
        }
      }
      out[static_cast<size_t>(m) * kH + static_cast<size_t>(tile) * 32 + col] = __float2half_rn(sum);
    }
  }
}

// ---------------------------------------------------------------------------
// Per-device dynamic SMEM configuration & occupancy validation
// ---------------------------------------------------------------------------

template <int W13_TYPE, int W2_TYPE, int SH_MODE>
void configure_one_kernel(int sm_count) {
  auto fn = q4s_ep4_gguf_moe_fused_kernel<W13_TYPE, W2_TYPE, SH_MODE>;
  CUDA_CHECK(cudaFuncSetAttribute(
      fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kMaxStage)));
  int occ = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, kThreads, kMaxStage));
  TORCH_CHECK(
      occ >= 1 && occ * sm_count >= kGrid,
      "q4s_ep4_gguf_moe_fused_kernel<", W13_TYPE, ",", W2_TYPE, ",", SH_MODE,
      "> occupancy=", occ, " insufficient for persistent grid ", kGrid);
}

std::mutex g_init_mu;
bool g_dev_ready[kMaxDevs] = {};

void ensure_device_ready(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevs, "q4s_ep4_gguf_fused: invalid CUDA device ", dev);
  if (g_dev_ready[dev]) return;
  std::lock_guard<std::mutex> lk(g_init_mu);
  if (g_dev_ready[dev]) return;

  const at::cuda::CUDAGuard guard(dev);
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  TORCH_CHECK(
      prop.multiProcessorCount >= kGrid,
      "q4s_ep4_gguf_fused requires >= ", kGrid, " SMs, got ", prop.multiProcessorCount);

  configure_one_kernel<kQTypeQ8_0, kQTypeQ8_0, kShNone>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ8_0, kQTypeQ8_0, kShFp16>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ8_0, kQTypeQ8_0, kShQ8_0>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ6_K, kQTypeQ6_K, kShNone>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ6_K, kQTypeQ6_K, kShFp16>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ6_K, kQTypeQ6_K, kShQ8_0>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ6_K, kQTypeQ8_0, kShNone>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ6_K, kQTypeQ8_0, kShFp16>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ6_K, kQTypeQ8_0, kShQ8_0>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ8_0, kQTypeQ6_K, kShNone>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ8_0, kQTypeQ6_K, kShFp16>(prop.multiProcessorCount);
  configure_one_kernel<kQTypeQ8_0, kQTypeQ6_K, kShQ8_0>(prop.multiProcessorCount);

  g_dev_ready[dev] = true;
}

template <int W13_TYPE, int W2_TYPE, int SH_MODE>
std::vector<int64_t> query_kernel_info() {
  auto fn = q4s_ep4_gguf_moe_fused_kernel<W13_TYPE, W2_TYPE, SH_MODE>;
  cudaFuncAttributes attr{};
  CUDA_CHECK(cudaFuncGetAttributes(&attr, fn));
  int occ = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, kThreads, kMaxStage));
  return {
      static_cast<int64_t>(attr.numRegs),
      static_cast<int64_t>(attr.sharedSizeBytes),
      static_cast<int64_t>(attr.localSizeBytes),
      static_cast<int64_t>(attr.maxDynamicSharedSizeBytes),
      static_cast<int64_t>(occ),
      static_cast<int64_t>(kMaxStage),
      static_cast<int64_t>(kMaxStageRoutes),
  };
}

}  // namespace

// ---------------------------------------------------------------------------
// Exported Python bindings
// ---------------------------------------------------------------------------

void repack_q8_0_raw_to_split(
    torch::Tensor raw_u8,
    torch::Tensor out_q,
    torch::Tensor out_d) {
  TORCH_CHECK(raw_u8.is_cuda() && raw_u8.is_contiguous() && raw_u8.scalar_type() == torch::kUInt8 &&
              raw_u8.dim() == 2);
  TORCH_CHECK(out_q.is_cuda() && out_q.is_contiguous() && out_q.scalar_type() == torch::kInt8 &&
              out_q.dim() == 2);
  TORCH_CHECK(out_d.is_cuda() && out_d.is_contiguous() && out_d.scalar_type() == torch::kFloat16 &&
              out_d.dim() == 2);
  const int64_t N = out_q.size(0);
  const int64_t K = out_q.size(1);
  TORCH_CHECK(K > 0 && (K % 32 == 0));
  const int64_t nblocks = K / 32;
  TORCH_CHECK(raw_u8.size(0) == N && raw_u8.size(1) == nblocks * 34);
  TORCH_CHECK(out_d.size(0) == N && out_d.size(1) == nblocks);
  if (N == 0) return;

  const at::cuda::CUDAGuard guard(raw_u8.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int total_blocks = static_cast<int>(N * nblocks);
  k_repack_q8_0_raw_to_split<<<(total_blocks + 7) / 8, 256, 0, stream>>>(
      raw_u8.data_ptr<uint8_t>(),
      out_q.data_ptr<int8_t>(),
      reinterpret_cast<__half*>(out_d.data_ptr<at::Half>()),
      total_blocks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void repack_q8_0_raw_to_tiled(
    torch::Tensor raw_u8,
    torch::Tensor out_q,
    torch::Tensor out_d) {
  TORCH_CHECK(raw_u8.is_cuda() && raw_u8.is_contiguous() && raw_u8.scalar_type() == torch::kUInt8 &&
              raw_u8.dim() == 2);
  TORCH_CHECK(out_q.is_cuda() && out_q.is_contiguous() && out_q.scalar_type() == torch::kInt8 &&
              out_q.dim() == 2);
  TORCH_CHECK(out_d.is_cuda() && out_d.is_contiguous() && out_d.scalar_type() == torch::kFloat16 &&
              out_d.dim() == 2);
  const int64_t N = out_q.size(0);
  const int64_t K = out_q.size(1);
  TORCH_CHECK(N > 0 && (N % 32 == 0) && K > 0 && (K % 32 == 0),
              "repack_q8_0_raw_to_tiled requires N%32==0 and K%32==0");
  const int64_t nblocks = K / 32;
  TORCH_CHECK(raw_u8.size(0) == N && raw_u8.size(1) == nblocks * 34);
  TORCH_CHECK(out_d.size(0) == N && out_d.size(1) == nblocks);

  const at::cuda::CUDAGuard guard(raw_u8.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int n_tiles = static_cast<int>(N / 32);
  const int total_warps = n_tiles * static_cast<int>(nblocks);
  k_repack_q8_0_raw_to_tiled<<<(total_warps + 7) / 8, 256, 0, stream>>>(
      raw_u8.data_ptr<uint8_t>(),
      reinterpret_cast<uint4*>(out_q.data_ptr<int8_t>()),
      reinterpret_cast<__half*>(out_d.data_ptr<at::Half>()),
      n_tiles,
      static_cast<int>(nblocks));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void repack_q6_k_raw_to_split(
    torch::Tensor raw_u8,
    torch::Tensor out_ql,
    torch::Tensor out_qh,
    torch::Tensor out_sc,
    torch::Tensor out_d) {
  TORCH_CHECK(raw_u8.is_cuda() && raw_u8.is_contiguous() && raw_u8.scalar_type() == torch::kUInt8 &&
              raw_u8.dim() == 2);
  TORCH_CHECK(out_ql.is_cuda() && out_ql.is_contiguous() && out_ql.scalar_type() == torch::kUInt8 &&
              out_ql.dim() == 2);
  TORCH_CHECK(out_qh.is_cuda() && out_qh.is_contiguous() && out_qh.scalar_type() == torch::kUInt8 &&
              out_qh.dim() == 2);
  TORCH_CHECK(out_sc.is_cuda() && out_sc.is_contiguous() && out_sc.scalar_type() == torch::kInt8 &&
              out_sc.dim() == 2);
  TORCH_CHECK(out_d.is_cuda() && out_d.is_contiguous() && out_d.scalar_type() == torch::kFloat16 &&
              out_d.dim() == 2);
  const int64_t N = out_ql.size(0);
  const int64_t K = out_ql.size(1) * 2;
  TORCH_CHECK(K > 0 && (K % 256 == 0));
  const int64_t nsb = K / 256;
  TORCH_CHECK(raw_u8.size(0) == N && raw_u8.size(1) == nsb * 210);
  TORCH_CHECK(out_qh.size(0) == N && out_qh.size(1) == K / 4);
  TORCH_CHECK(out_sc.size(0) == N && out_sc.size(1) == K / 16);
  TORCH_CHECK(out_d.size(0) == N && out_d.size(1) == nsb);
  if (N == 0) return;

  const at::cuda::CUDAGuard guard(raw_u8.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  k_repack_q6_k_raw_to_split<<<static_cast<int>(N * nsb), 128, 0, stream>>>(
      raw_u8.data_ptr<uint8_t>(),
      out_ql.data_ptr<uint8_t>(),
      out_qh.data_ptr<uint8_t>(),
      out_sc.data_ptr<int8_t>(),
      reinterpret_cast<__half*>(out_d.data_ptr<at::Half>()),
      static_cast<int>(N * nsb));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void repack_q6_k_raw_to_tiled(
    torch::Tensor raw_u8,
    torch::Tensor out_ql,
    torch::Tensor out_qh,
    torch::Tensor out_sc,
    torch::Tensor out_d) {
  TORCH_CHECK(raw_u8.is_cuda() && raw_u8.is_contiguous() && raw_u8.scalar_type() == torch::kUInt8 &&
              raw_u8.dim() == 2);
  TORCH_CHECK(out_ql.is_cuda() && out_ql.is_contiguous() && out_ql.scalar_type() == torch::kUInt8 &&
              out_ql.dim() == 2);
  TORCH_CHECK(out_qh.is_cuda() && out_qh.is_contiguous() && out_qh.scalar_type() == torch::kUInt8 &&
              out_qh.dim() == 2);
  TORCH_CHECK(out_sc.is_cuda() && out_sc.is_contiguous() && out_sc.scalar_type() == torch::kInt8 &&
              out_sc.dim() == 2);
  TORCH_CHECK(out_d.is_cuda() && out_d.is_contiguous() && out_d.scalar_type() == torch::kFloat16 &&
              out_d.dim() == 2);
  const int64_t N = out_ql.size(0);
  const int64_t K = out_ql.size(1) * 2;
  TORCH_CHECK(N > 0 && (N % 32 == 0) && K > 0 && (K % 256 == 0),
              "repack_q6_k_raw_to_tiled requires N%32==0 and K%256==0");
  const int64_t nsb = K / 256;
  TORCH_CHECK(raw_u8.size(0) == N && raw_u8.size(1) == nsb * 210);
  TORCH_CHECK(out_qh.size(0) == N && out_qh.size(1) == K / 4);
  TORCH_CHECK(out_sc.size(0) == N && out_sc.size(1) == K / 16);
  TORCH_CHECK(out_d.size(0) == N && out_d.size(1) == nsb);

  const at::cuda::CUDAGuard guard(raw_u8.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<int>(N / 32), static_cast<int>(nsb), 1);
  k_repack_q6_k_raw_to_tiled<<<grid, 128, 0, stream>>>(
      raw_u8.data_ptr<uint8_t>(),
      reinterpret_cast<uint2*>(out_ql.data_ptr<uint8_t>()),
      reinterpret_cast<unsigned*>(out_qh.data_ptr<uint8_t>()),
      out_sc.data_ptr<int8_t>(),
      reinterpret_cast<__half*>(out_d.data_ptr<at::Half>()),
      static_cast<int>(N / 32),
      static_cast<int>(nsb));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void init_q4s_ep4_gguf_fused(int64_t device_index) {
  ensure_device_ready(static_cast<int>(device_index));
}

std::vector<int64_t> q4s_ep4_gguf_fused_kernel_info(
    int64_t device_index,
    int64_t w13_type,
    int64_t w2_type,
    int64_t sh_mode) {
  const int dev = static_cast<int>(device_index);
  ensure_device_ready(dev);
  const at::cuda::CUDAGuard guard(dev);
#define DISPATCH_INFO(WT13, WT2, SHM)                                          \
  if (w13_type == (WT13) && w2_type == (WT2) && sh_mode == (SHM)) {            \
    return query_kernel_info<(WT13), (WT2), (SHM)>();                          \
  }
  DISPATCH_INFO(kQTypeQ8_0, kQTypeQ8_0, kShNone)
  DISPATCH_INFO(kQTypeQ8_0, kQTypeQ8_0, kShFp16)
  DISPATCH_INFO(kQTypeQ8_0, kQTypeQ8_0, kShQ8_0)
  DISPATCH_INFO(kQTypeQ6_K, kQTypeQ6_K, kShNone)
  DISPATCH_INFO(kQTypeQ6_K, kQTypeQ6_K, kShFp16)
  DISPATCH_INFO(kQTypeQ6_K, kQTypeQ6_K, kShQ8_0)
  DISPATCH_INFO(kQTypeQ6_K, kQTypeQ8_0, kShNone)
  DISPATCH_INFO(kQTypeQ6_K, kQTypeQ8_0, kShFp16)
  DISPATCH_INFO(kQTypeQ6_K, kQTypeQ8_0, kShQ8_0)
  DISPATCH_INFO(kQTypeQ8_0, kQTypeQ6_K, kShNone)
  DISPATCH_INFO(kQTypeQ8_0, kQTypeQ6_K, kShFp16)
  DISPATCH_INFO(kQTypeQ8_0, kQTypeQ6_K, kShQ8_0)
#undef DISPATCH_INFO
  TORCH_CHECK(false, "q4s_ep4_gguf_fused_kernel_info: unsupported tuple");
}

void ep4_gguf_moe_fused_sm70(
    torch::Tensor x,
    torch::Tensor gate_w,
    c10::optional<torch::Tensor> is_padding,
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
    int64_t sh_mode,
    c10::optional<torch::Tensor> sh_gu_w,
    c10::optional<torch::Tensor> sh_gu_d,
    c10::optional<torch::Tensor> sh_dn_w,
    c10::optional<torch::Tensor> sh_dn_d,
    c10::optional<torch::Tensor> sh_gt_w,
    torch::Tensor logits,
    torch::Tensor act,
    torch::Tensor counters,
    torch::Tensor out,
    int64_t expert_lo,
    int64_t expert_hi) {
  const int64_t M = x.size(0);
  TORCH_CHECK(
      x.is_cuda() && x.scalar_type() == torch::kFloat16 && x.is_contiguous() &&
          x.dim() == 2 && M >= 1 && M <= kMaxM && x.size(1) == kH,
      "q4s_ep4_gguf_fused: x must be CUDA contiguous FP16 [1..8, 2048]");
  const auto dev = x.device();
  TORCH_CHECK(
      gate_w.is_cuda() && gate_w.device() == dev && gate_w.scalar_type() == torch::kFloat16 &&
          gate_w.is_contiguous() && gate_w.dim() == 2 &&
          gate_w.size(0) == kE && gate_w.size(1) == kH,
      "q4s_ep4_gguf_fused: gate_w must be CUDA contiguous FP16 [256, 2048]");

  const bool* pad_ptr = nullptr;
  if (is_padding.has_value() && is_padding.value().defined() && is_padding.value().numel() > 0) {
    const auto& pad = is_padding.value();
    TORCH_CHECK(pad.is_cuda() && pad.device() == dev && pad.scalar_type() == torch::kBool &&
                pad.is_contiguous() && pad.numel() >= M);
    pad_ptr = pad.data_ptr<bool>();
  }

  const uint8_t* w13_p0_ptr = nullptr;
  const uint8_t* w13_p1_ptr = nullptr;
  const int8_t* w13_p2_ptr = nullptr;
  if (w13_type == kQTypeQ8_0) {
    TORCH_CHECK(w13_p0.is_cuda() && w13_p0.device() == dev && w13_p0.scalar_type() == torch::kInt8 &&
                w13_p0.is_contiguous() && w13_p0.dim() == 3 &&
                w13_p0.size(0) == kELocal && w13_p0.size(1) == kN13 && w13_p0.size(2) == kH);
    TORCH_CHECK(w13_d.is_cuda() && w13_d.device() == dev && w13_d.scalar_type() == torch::kFloat16 &&
                w13_d.is_contiguous() && w13_d.dim() == 3 &&
                w13_d.size(0) == kELocal && w13_d.size(1) == kN13 && w13_d.size(2) == kH / 32);
    w13_p0_ptr = reinterpret_cast<const uint8_t*>(w13_p0.data_ptr<int8_t>());
  } else if (w13_type == kQTypeQ6_K) {
    TORCH_CHECK(w13_p0.is_cuda() && w13_p0.device() == dev && w13_p0.scalar_type() == torch::kUInt8 &&
                w13_p0.is_contiguous() && w13_p0.dim() == 3 &&
                w13_p0.size(0) == kELocal && w13_p0.size(1) == kN13 && w13_p0.size(2) == kH / 2);
    TORCH_CHECK(w13_p1.has_value() && w13_p1.value().defined() &&
                w13_p2.has_value() && w13_p2.value().defined());
    const auto& qh = w13_p1.value();
    const auto& sc = w13_p2.value();
    TORCH_CHECK(qh.is_cuda() && qh.device() == dev && qh.scalar_type() == torch::kUInt8 &&
                qh.is_contiguous() && qh.dim() == 3 &&
                qh.size(0) == kELocal && qh.size(1) == kN13 && qh.size(2) == kH / 4);
    TORCH_CHECK(sc.is_cuda() && sc.device() == dev && sc.scalar_type() == torch::kInt8 &&
                sc.is_contiguous() && sc.dim() == 3 &&
                sc.size(0) == kELocal && sc.size(1) == kN13 && sc.size(2) == kH / 16);
    TORCH_CHECK(w13_d.is_cuda() && w13_d.device() == dev && w13_d.scalar_type() == torch::kFloat16 &&
                w13_d.is_contiguous() && w13_d.dim() == 3 &&
                w13_d.size(0) == kELocal && w13_d.size(1) == kN13 && w13_d.size(2) == kH / 256);
    w13_p0_ptr = w13_p0.data_ptr<uint8_t>();
    w13_p1_ptr = qh.data_ptr<uint8_t>();
    w13_p2_ptr = sc.data_ptr<int8_t>();
  } else {
    TORCH_CHECK(false, "q4s_ep4_gguf_fused: unsupported w13_type ", w13_type);
  }

  const uint8_t* w2_p0_ptr = nullptr;
  const uint8_t* w2_p1_ptr = nullptr;
  const int8_t* w2_p2_ptr = nullptr;
  if (w2_type == kQTypeQ8_0) {
    TORCH_CHECK(w2_p0.is_cuda() && w2_p0.device() == dev && w2_p0.scalar_type() == torch::kInt8 &&
                w2_p0.is_contiguous() && w2_p0.dim() == 3 &&
                w2_p0.size(0) == kELocal && w2_p0.size(1) == kH && w2_p0.size(2) == kI);
    TORCH_CHECK(w2_d.is_cuda() && w2_d.device() == dev && w2_d.scalar_type() == torch::kFloat16 &&
                w2_d.is_contiguous() && w2_d.dim() == 3 &&
                w2_d.size(0) == kELocal && w2_d.size(1) == kH && w2_d.size(2) == kI / 32);
    w2_p0_ptr = reinterpret_cast<const uint8_t*>(w2_p0.data_ptr<int8_t>());
  } else if (w2_type == kQTypeQ6_K) {
    TORCH_CHECK(w2_p0.is_cuda() && w2_p0.device() == dev && w2_p0.scalar_type() == torch::kUInt8 &&
                w2_p0.is_contiguous() && w2_p0.dim() == 3 &&
                w2_p0.size(0) == kELocal && w2_p0.size(1) == kH && w2_p0.size(2) == kI / 2);
    TORCH_CHECK(w2_p1.has_value() && w2_p1.value().defined() &&
                w2_p2.has_value() && w2_p2.value().defined());
    const auto& qh = w2_p1.value();
    const auto& sc = w2_p2.value();
    TORCH_CHECK(qh.is_cuda() && qh.device() == dev && qh.scalar_type() == torch::kUInt8 &&
                qh.is_contiguous() && qh.dim() == 3 &&
                qh.size(0) == kELocal && qh.size(1) == kH && qh.size(2) == kI / 4);
    TORCH_CHECK(sc.is_cuda() && sc.device() == dev && sc.scalar_type() == torch::kInt8 &&
                sc.is_contiguous() && sc.dim() == 3 &&
                sc.size(0) == kELocal && sc.size(1) == kH && sc.size(2) == kI / 16);
    TORCH_CHECK(w2_d.is_cuda() && w2_d.device() == dev && w2_d.scalar_type() == torch::kFloat16 &&
                w2_d.is_contiguous() && w2_d.dim() == 3 &&
                w2_d.size(0) == kELocal && w2_d.size(1) == kH && w2_d.size(2) == kI / 256);
    w2_p0_ptr = w2_p0.data_ptr<uint8_t>();
    w2_p1_ptr = qh.data_ptr<uint8_t>();
    w2_p2_ptr = sc.data_ptr<int8_t>();
  } else {
    TORCH_CHECK(false, "q4s_ep4_gguf_fused: unsupported w2_type ", w2_type);
  }

  const void* sh_gu_ptr = nullptr;
  const __half* sh_gu_d_ptr = nullptr;
  const void* sh_dn_ptr = nullptr;
  const __half* sh_dn_d_ptr = nullptr;
  const __half* sh_gt_ptr = nullptr;
  if (sh_mode == kShFp16) {
    TORCH_CHECK(sh_gu_w.has_value() && sh_dn_w.has_value() && sh_gt_w.has_value());
    const auto& gu = sh_gu_w.value();
    const auto& dn = sh_dn_w.value();
    const auto& gt = sh_gt_w.value();
    TORCH_CHECK(gu.is_cuda() && gu.device() == dev && gu.scalar_type() == torch::kFloat16 &&
                gu.is_contiguous() && gu.dim() == 2 && gu.size(0) == 2 * kShI && gu.size(1) == kH);
    TORCH_CHECK(dn.is_cuda() && dn.device() == dev && dn.scalar_type() == torch::kFloat16 &&
                dn.is_contiguous() && dn.dim() == 2 && dn.size(0) == kH && dn.size(1) == kShI);
    TORCH_CHECK(gt.is_cuda() && gt.device() == dev && gt.scalar_type() == torch::kFloat16 &&
                gt.is_contiguous() && gt.numel() == kH);
    sh_gu_ptr = gu.data_ptr<at::Half>();
    sh_dn_ptr = dn.data_ptr<at::Half>();
    sh_gt_ptr = reinterpret_cast<const __half*>(gt.data_ptr<at::Half>());
  } else if (sh_mode == kShQ8_0) {
    TORCH_CHECK(sh_gu_w.has_value() && sh_gu_d.has_value() &&
                sh_dn_w.has_value() && sh_dn_d.has_value() && sh_gt_w.has_value());
    const auto& gu = sh_gu_w.value();
    const auto& gud = sh_gu_d.value();
    const auto& dn = sh_dn_w.value();
    const auto& dnd = sh_dn_d.value();
    const auto& gt = sh_gt_w.value();
    TORCH_CHECK(gu.is_cuda() && gu.device() == dev && gu.scalar_type() == torch::kInt8 &&
                gu.is_contiguous() && gu.dim() == 2 && gu.size(0) == 2 * kShI && gu.size(1) == kH);
    TORCH_CHECK(gud.is_cuda() && gud.device() == dev && gud.scalar_type() == torch::kFloat16 &&
                gud.is_contiguous() && gud.dim() == 2 && gud.size(0) == 2 * kShI && gud.size(1) == kH / 32);
    TORCH_CHECK(dn.is_cuda() && dn.device() == dev && dn.scalar_type() == torch::kInt8 &&
                dn.is_contiguous() && dn.dim() == 2 && dn.size(0) == kH && dn.size(1) == kShI);
    TORCH_CHECK(dnd.is_cuda() && dnd.device() == dev && dnd.scalar_type() == torch::kFloat16 &&
                dnd.is_contiguous() && dnd.dim() == 2 && dnd.size(0) == kH && dnd.size(1) == kShI / 32);
    TORCH_CHECK(gt.is_cuda() && gt.device() == dev && gt.scalar_type() == torch::kFloat16 &&
                gt.is_contiguous() && gt.numel() == kH);
    sh_gu_ptr = gu.data_ptr<int8_t>();
    sh_gu_d_ptr = reinterpret_cast<const __half*>(gud.data_ptr<at::Half>());
    sh_dn_ptr = dn.data_ptr<int8_t>();
    sh_dn_d_ptr = reinterpret_cast<const __half*>(dnd.data_ptr<at::Half>());
    sh_gt_ptr = reinterpret_cast<const __half*>(gt.data_ptr<at::Half>());
  } else {
    TORCH_CHECK(sh_mode == kShNone, "q4s_ep4_gguf_fused: invalid sh_mode ", sh_mode);
  }

  const int64_t need_logits = kMaxM * kE + (sh_mode != kShNone ? kMaxM : 0);
  const int64_t need_act = kMaxR * kI + (sh_mode != kShNone ? kMaxM * kShI : 0);
  TORCH_CHECK(logits.is_cuda() && logits.device() == dev && logits.scalar_type() == torch::kFloat32 &&
              logits.is_contiguous() && logits.numel() >= need_logits);
  TORCH_CHECK(act.is_cuda() && act.device() == dev && act.scalar_type() == torch::kFloat16 &&
              act.is_contiguous() && act.numel() >= need_act);
  TORCH_CHECK(counters.is_cuda() && counters.device() == dev && counters.scalar_type() == torch::kInt32 &&
              counters.is_contiguous() && counters.numel() >= 2);
  TORCH_CHECK(out.is_cuda() && out.device() == dev && out.scalar_type() == torch::kFloat16 &&
              out.is_contiguous() && out.dim() == 2 && out.size(0) == M && out.size(1) == kH);
  TORCH_CHECK(expert_lo >= 0 && expert_hi <= kE && (expert_hi - expert_lo) == kELocal);

  ensure_device_ready(dev.index());

  const at::cuda::CUDAGuard guard(dev);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

#define LAUNCH_FUSED(WT13, WT2, SHM)                                                        \
  if (w13_type == (WT13) && w2_type == (WT2) && sh_mode == (SHM)) {                         \
    q4s_ep4_gguf_moe_fused_kernel<(WT13), (WT2), (SHM)>                                     \
        <<<kGrid, kThreads, kMaxStage, stream>>>(                                           \
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),                        \
            reinterpret_cast<const __half*>(gate_w.data_ptr<at::Half>()),                   \
            pad_ptr,                                                                        \
            w13_p0_ptr, w13_p1_ptr, w13_p2_ptr,                                             \
            reinterpret_cast<const __half*>(w13_d.data_ptr<at::Half>()),                    \
            w2_p0_ptr, w2_p1_ptr, w2_p2_ptr,                                                \
            reinterpret_cast<const __half*>(w2_d.data_ptr<at::Half>()),                     \
            sh_gu_ptr, sh_gu_d_ptr, sh_dn_ptr, sh_dn_d_ptr, sh_gt_ptr,                      \
            logits.data_ptr<float>(),                                                       \
            reinterpret_cast<__half*>(act.data_ptr<at::Half>()),                            \
            reinterpret_cast<unsigned*>(counters.data_ptr<int32_t>()),                      \
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),                            \
            static_cast<int>(M),                                                            \
            static_cast<int>(expert_lo),                                                    \
            static_cast<int>(expert_hi));                                                   \
    C10_CUDA_KERNEL_LAUNCH_CHECK();                                                         \
    return;                                                                                 \
  }
  LAUNCH_FUSED(kQTypeQ8_0, kQTypeQ8_0, kShNone)
  LAUNCH_FUSED(kQTypeQ8_0, kQTypeQ8_0, kShFp16)
  LAUNCH_FUSED(kQTypeQ8_0, kQTypeQ8_0, kShQ8_0)
  LAUNCH_FUSED(kQTypeQ6_K, kQTypeQ6_K, kShNone)
  LAUNCH_FUSED(kQTypeQ6_K, kQTypeQ6_K, kShFp16)
  LAUNCH_FUSED(kQTypeQ6_K, kQTypeQ6_K, kShQ8_0)
  LAUNCH_FUSED(kQTypeQ6_K, kQTypeQ8_0, kShNone)
  LAUNCH_FUSED(kQTypeQ6_K, kQTypeQ8_0, kShFp16)
  LAUNCH_FUSED(kQTypeQ6_K, kQTypeQ8_0, kShQ8_0)
  LAUNCH_FUSED(kQTypeQ8_0, kQTypeQ6_K, kShNone)
  LAUNCH_FUSED(kQTypeQ8_0, kQTypeQ6_K, kShFp16)
  LAUNCH_FUSED(kQTypeQ8_0, kQTypeQ6_K, kShQ8_0)
#undef LAUNCH_FUSED
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("repack_q8_0_raw_to_split", &repack_q8_0_raw_to_split,
        "GPU repack raw GGUF Q8_0 -> linear split (q [N,K] i8, d [N,K/32] f16)");
  m.def("repack_q8_0_raw_to_tiled", &repack_q8_0_raw_to_tiled,
        "GPU repack raw GGUF Q8_0 -> 32-col HMMA-tiled split (q, d)");
  m.def("repack_q6_k_raw_to_split", &repack_q6_k_raw_to_split,
        "GPU repack raw GGUF Q6_K -> linear split (ql, qh, sc, d)");
  m.def("repack_q6_k_raw_to_tiled", &repack_q6_k_raw_to_tiled,
        "GPU repack raw GGUF Q6_K -> 32-col HMMA-tiled split (ql, qh, sc, d)");
  m.def("init_q4s_ep4_gguf_fused", &init_q4s_ep4_gguf_fused,
        "Configure dynamic SMEM and verify >=1 CTA/SM occupancy for Q4S EP4 GGUF fused kernels");
  m.def("q4s_ep4_gguf_fused_kernel_info", &q4s_ep4_gguf_fused_kernel_info,
        "Return [numRegs, staticSmem, localBytes, maxDynSmem, occupancy, reqDynSmem, maxStageRoutes]");
  m.def("ep4_gguf_moe_fused_sm70", &ep4_gguf_moe_fused_sm70,
        "1-launch persistent Volta sm_70 HMMA.884 Q4S EP=4 GGUF MoE + optional FP16/Q8_0 shared_expert");
}
