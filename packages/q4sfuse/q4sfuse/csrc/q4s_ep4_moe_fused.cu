// SPDX-License-Identifier: Apache-2.0
// q4s_ep4_moe_fused.cu - 1-launch persistent Volta (sm_70) EP=4 NVFP4 MoE kernel for Q4S (M <= 8).
//
// Targets Qwen4-35B-A3B-NVFP4 (Q4S, layers 0..39):
//   H = 2048, I = 512 (full width per expert under EP=4), N13 = 1024 (stacked [gate_0..511, up_0..511]),
//   E = 256 total routed experts -> E_local = 64 per TP rank, top_k = 8, group_size = 16.
//
// Fuses the entire Q4S EP=4 routed MoE step into ONE persistent 80-CTA x 1024-thread launch
// (1 CTA/SM on Tesla V100-SXM2) separated by two self-resetting grid barriers (zero host sync,
// zero memset, 100% CUDA-graph safe, zero register spills):
//
//   Phase R    Router GEMV: FP16 x [M, 2048] @ FP16 gate_w [256, 2048]^T -> FP32 logits [M, 256].
//              4 rows/CTA max (kRW = 8 warps/row, 256 threads x 8 cols = 2048 exact);
//              CTAs 0..15 compute 4 rows (c, c+80, c+160, c+240), CTAs 16..79 compute 3 rows -> 256 exact.
//   --         grid_barrier(counters + 0, 80)
//   Select     Replicated in every CTA: exact FP32 softmax + top-8 + renormalization (deterministic
//              lower-index tie-breaking, no router bias, no route_scale) + optional `is_padding` +
//              EP=4 local filter [expert_lo, expert_hi) -> compact local table in SMEM
//              (D_local in 0..64, n_local_routes in 0..64).
//              If D_local == 0, CTAs 0..63 zero `out` and all 80 CTAs exit immediately.
//   Phase W13  Jobs = D_local x 16 pairs (each pair = gate tile p in 0..15 and up tile 16+p in 16..31),
//              distributed round-robin across 80 CTAs; 32 warps = 2 halves (gate/up) x 16 K-splits
//              (kNG13 = 8 K=16 groups/warp). Reads in-place QPN NVFP4 weights & E4M3FN scales via
//              exact branchless `e4m3_to_f16x2_mul128` + `mma_qpn_k8_cb1<1>`, scales by
//              `g13_t[e, 0|1] * 128`, applies exact FP32 `silu(g) * u * route_weight`, and stores
//              FP16 `act [n_local_routes, 512]` via coalesced uint4 stores.
//   --         grid_barrier(counters + 1, 80)
//   Phase W2   CTAs 0..63 each own one 32-column output tile of H=2048 (CTAs 64..79 exit immediately).
//              When `n_local_routes <= 46` (<= 47,104 B = 46 KB), stages `act` into dynamic SMEM once
//              via `__ldcg`; otherwise reads `act` via `__ldcg`. Processes 4 distinct local experts
//              in parallel (kS2 = 8 K-splits x 4 K=16 groups/warp = 32 groups = 512), scales by
//              `g2_t[e] * 128`, applies per-route FP16 rounding matching `q4s_ep4_prefill.cu`,
//              then sums per-token routes in exact slot order (0..7) in FP32 -> FP16 `out [M, 2048]`.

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
constexpr int kE = 256;
constexpr int kELocal = 64;
constexpr int kTopK = 8;
constexpr int kH = 2048;
constexpr int kI = 512;
constexpr int kN13 = 2 * kI;                 // 1024 (stacked [gate_0..511, up_0..511])
constexpr int kMaxM = 8;
constexpr int kMaxR = kMaxM * kTopK;         // 64 max routes (also max local routes)
constexpr int kShI = 128;                    // TP4-sharded shared_expert intermediate width
constexpr int kThreads = 1024;
constexpr int kWarps = 32;
constexpr int kGrid = 80;                    // 1 CTA per SM on Tesla V100 (80 SMs)
constexpr int kRW = 8;                       // router warps per expert row (256 * 8 = 2048 exact)
constexpr int kRowsPerCtaR = kWarps / kRW;   // 4 router rows/CTA max (80 * 4 = 320 >= 256)

constexpr int kTiles13 = kN13 / 32;          // 32 QPN 32-col tiles (0..15 = gate, 16..31 = up)
constexpr int kPairs13 = kI / 32;            // 16 (gate, up) tile pairs per active local expert
constexpr int kCG13 = kH / 16;               // 128 K=16 groups
constexpr int kS13 = 16;                     // 16 K-splits per half (2 halves x 16 = 32 warps)
constexpr int kNG13 = kCG13 / kS13;          // 8 K=16 groups per warp
constexpr int kChunk13 = 2;                  // 2 divides kNG13 = 8

constexpr int kTiles2 = kH / 32;             // 64 output 32-col tiles of W2
constexpr int kCG2 = kI / 16;                // 32 K=16 groups
constexpr int kS2 = 8;                       // 8 K-splits per expert in W2
constexpr int kNG2 = kCG2 / kS2;             // 4 K=16 groups per warp
constexpr int kPerIter2 = kWarps / kS2;      // 4 distinct local experts processed in parallel
constexpr int kChunk2 = 2;                   // 2 divides kNG2 = 4

constexpr size_t kMaxStage = 46 * 1024;      // 47,104 B dynamic SMEM (static ~43.0 KB + 46 KB <= 96 KB)
constexpr int kMaxStageRoutes =
    static_cast<int>(kMaxStage / (static_cast<size_t>(kI) * sizeof(__half)));  // 46

static_assert(kH % 32 == 0 && kI % 32 == 0, "H and I must be multiples of 32");
static_assert(kRW * 32 * 8 == kH, "Router thread tiling must cover kH exactly");
static_assert(kRowsPerCtaR * kGrid >= kE, "Grid router rows must cover kE");
static_assert(kCG13 % kS13 == 0 && kNG13 % kChunk13 == 0, "W13 split/chunk divisibility");
static_assert(kCG2 % kS2 == 0 && kNG2 % kChunk2 == 0, "W2 split/chunk divisibility");
static_assert(kTiles2 <= kGrid, "W2 output tiles must fit within persistent grid");
static_assert(kMaxStageRoutes == 46, "46 KB dynamic SMEM holds exactly 46 routes of I=512 FP16");

#define CUDA_CHECK(call)                                                               \
  do {                                                                                 \
    cudaError_t _err = (call);                                                         \
    TORCH_CHECK(_err == cudaSuccess, "CUDA error: ", cudaGetErrorString(_err));        \
  } while (0)

// ---- Low-level Volta (sm_70) primitives ----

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

// Branchless 4-op OCP FP8 E4M3FN byte -> FP16x2 holding exact `e4m3(u) * 2^7`.
// Exact for all 254 finite normals & subnormals (max 448 * 128 = 57344 <= 65504); NaN -> 0.
__device__ __forceinline__ unsigned e4m3_to_f16x2_mul128(unsigned u) {
  const unsigned abs_u = u & 0x7Fu;
  unsigned h = ((u & 0x80u) << 8) | (abs_u << 7);
  h = (abs_u == 0x7Fu) ? 0u : h;
  return hmul2u(h | (h << 16), 0x78007800u);
}

// Exact standard SwiGLU * route_weight in FP32 (sm_70-safe IEEE expf/__fdiv_rn, no softcap).
__device__ __forceinline__ float swiglu_weighted(float g, float u, float gamma) {
  const float sig = __fdiv_rn(1.0f, 1.0f + expf(-g));
  return ((g * sig) * u) * gamma;
}

// Zero-RAW-stall QPN k=0..7 step (`mma_qpn_k8_cb1<1>`).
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

// One warp: 32 output columns (`w_tile`) of local `expert` over K=16 groups `[g0, g0 + ng)`
// against up to 8 activation rows. `row_u4` is this lane's activation row (`a_row = (lane & 3)
// + ((lane & 16) ? 4 : 0)`) or nullptr when `a_row >= nrows`.
template <bool kUseLdcg, int kChunk>
__device__ __forceinline__ void gemv_qpn_rows(
    float (&acc)[1][8],
    const uint4* __restrict__ row_u4,
    const uint2* __restrict__ W_qpn_u2,
    const uint8_t* __restrict__ S_qpn,
    int expert,
    int w_tile,
    int nt,
    int cgroups,
    int g0,
    int ng,
    int lane) {
  const size_t w_base =
      (static_cast<size_t>(expert) * static_cast<size_t>(nt) + static_cast<size_t>(w_tile)) *
          static_cast<size_t>(cgroups) * 32u +
      static_cast<size_t>(lane);
  const uint2* wp = W_qpn_u2 + w_base;
  const uint8_t* sp = S_qpn + w_base;

#pragma unroll
  for (int i = 0; i < 8; ++i) acc[0][i] = 0.0f;

  for (int c0 = 0; c0 < ng; c0 += kChunk) {
    uint2 wv[kChunk];
    unsigned sv[kChunk];
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const size_t off = static_cast<size_t>(g0 + c0 + j) * 32u;
      wv[j] = ldg_u2_na(wp + off);
      sv[j] = static_cast<unsigned>(__ldg(sp + off));
    }
#pragma unroll
    for (int j = 0; j < kChunk; ++j) {
      const int cg = g0 + c0 + j;
      const unsigned sc = e4m3_to_f16x2_mul128(sv[j]);
      uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 a1 = make_uint4(0u, 0u, 0u, 0u);
      if (row_u4 != nullptr) {
        const uint4* ap = row_u4 + static_cast<size_t>(cg) * 2u;
        if constexpr (kUseLdcg) {
          a0 = __ldcg(ap);
          a1 = __ldcg(ap + 1);
        } else {
          a0 = ap[0];
          a1 = ap[1];
        }
      }
      {
        uint4 af[1] = {a0};
        mma_qpn_k8_cb1<1>(wv[j].x, sc, af, acc);
      }
      {
        uint4 af[1] = {a1};
        mma_qpn_k8_cb1<1>(wv[j].y, sc, af, acc);
      }
    }
  }
}

// Order-preserving 64-bit tie-breaking key for FP32 logit (lower expert index wins ties).
// Matches `q4s_ep4_route.cu` bit-for-bit.
__device__ __forceinline__ uint64_t make_logit_key(float logit, int e, int E) {
  if (isnan(logit)) return static_cast<uint64_t>(E - e);
  const float norm = (logit == 0.0f) ? 0.0f : logit;
  unsigned bits = __float_as_uint(norm);
  bits ^= (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return (static_cast<uint64_t>(bits) << 16) | static_cast<uint64_t>(E - e);
}

// Exact warp-level top-8 over E=256 experts + exact FP32 softmax renormalization.
// Uses only 8 float regs + 1 uint8 bitmask (low register pressure for 1024-thread persistent CTA).
// Bit-exact match to `q4s_ep4_route.cu`'s `warp_select_top8_softmax`.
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
        // Ascending j => ascending e; strict '>' prefers lower expert index on exact tie.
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

  // Exact FP32 softmax renormalization over top-8 (partition function Z cancels identically):
  //   w_k = exp(l_k - max_l) / sum_{r=0..7} exp(l_r - max_l)
  const float lv = (lane < 8) ? my_sel_logit : -INFINITY;
  float max_l = lv;
  max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, 4));
  max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, 2));
  max_l = fmaxf(max_l, __shfl_xor_sync(0xFFFFFFFFu, max_l, 1));

  const float sh = (lane < 8) ? (isfinite(max_l) ? expf(lv - max_l) : 1.0f) : 0.0f;
  // Exact 8-way butterfly sum: ((sh[0]+sh[2])+(sh[1]+sh[3])) + ((sh[4]+sh[6])+(sh[5]+sh[7]))
  float tot = sh + __shfl_xor_sync(0xFFFFFFFFu, sh, 2);
  tot = tot + __shfl_xor_sync(0xFFFFFFFFu, tot, 1);
  tot = tot + __shfl_xor_sync(0xFFFFFFFFu, tot, 4);

  out_weight = (lane < 8) ? __fdiv_rn(sh, tot) : 0.0f;
  out_local = (lane < 8 && !is_pad && my_sel_id >= lo && my_sel_id < hi)
                  ? (my_sel_id - lo)
                  : -1;
}

// Self-resetting grid-wide barrier over G co-resident CTAs (CUDA-graph safe, zero host reset).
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

// Compact EP=4 local routing table in shared memory (3,016 B).
struct Ep4Tables {
  uint32_t exp_tok_mask[kELocal];       // 256 B: bit m set iff token m picked local expert e
  float    exp_tok_w[kELocal * kMaxM];  // 2048 B: routing weight for (local expert e, token m)
  float    w_of[kMaxR];                 // 256 B: routing weight for local route lr
  int8_t   sel_el[kMaxR];               // 64 B: [m][slot] local expert id or -1
  int8_t   tok_slot_lr[kMaxR];          // 64 B: [m][slot] local route index lr or -1
  uint8_t  dmap[kELocal];               // 64 B: local expert -> distinct active index d
  uint8_t  dexp[kELocal];               // 64 B: distinct active index d -> local expert (ascending)
  uint8_t  nrows[kELocal];              // 64 B: number of tokens (1..8) routed to active expert d
  uint8_t  d_route_off[kELocal];        // 64 B: starting local route index of active expert d
  uint8_t  tok_of[kMaxR];               // 64 B: token index (0..M-1) of local route lr
  int      D_local;                     // 4 B: number of distinct active local experts (0..64)
  int      n_local_routes;              // 4 B: total active local routes (0..64)
};

union Out13Smem {
  __half2 h2[8][16];                    // 8 rows x 32 halfs (16 half2s) = 512 B
  uint4   u4[8][4];                     // 8 rows x 4 uint4s = 512 B
};

// Non-overlapping phase scratch (8,192 B total).
union PhaseScratch {
  float     red[kRowsPerCtaR][kRW][kMaxM];  // 1,024 B (Phase R only)
  Out13Smem out13;                          //   512 B (Phase W13 routed epilogue only)
  float     routed[kMaxR * 32];             // 8,192 B (Phase W2 only)
};

// Static SMEM breakdown:
//   part:         32 * 256 * 4 = 32,768 B
//   sh_scratch:    8,192 B
//   tb:            3,016 B
//   Total static: 43,976 B (~42.95 KB) + 47,104 B (46 KB) dynamic = 91,080 B (~88.95 KB <= 96 KB)
template <bool HAS_SHARED>
__global__ void __launch_bounds__(kThreads, 1) q4s_ep4_moe_fused_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ gate_w,
    const bool* __restrict__ is_padding,
    const uint2* __restrict__ W13_qpn_u2,
    const uint8_t* __restrict__ S13_qpn,
    const float* __restrict__ g13_t,      // [64, 2] contiguous: (gate_s2, up_s2)
    const uint2* __restrict__ W2_qpn_u2,
    const uint8_t* __restrict__ S2_qpn,
    const float* __restrict__ g2_t,       // [64]
    const __half* __restrict__ sh_gu_w,   // optional FP16 [256, 2048] shared_expert gate_up
    const __half* __restrict__ sh_dn_w,   // optional FP16 [2048, 128] shared_expert down
    const __half* __restrict__ sh_gt_w,   // optional FP16 [1, 2048]   shared_expert_gate
    float* __restrict__ logits,           // [kMaxM * kE + kMaxM] (last kMaxM = sigmoid(sh_gate))
    __half* __restrict__ act,             // [kMaxR * kI + kMaxM * kShI]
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

  // ---------------- Phase R: Router GEMV (+ optional shared_expert gate & gate_up+SwiGLU) ----------------
  {
    const int rr = warp / kRW;            // 0..3
    const int e = c + rr * kGrid;
    const bool do_row = (rr < kRowsPerCtaR) && (e < kE || (HAS_SHARED && e == kE));
    if (do_row) {
      const int lw = warp - rr * kRW;     // 0..7
      const int t = lw * 32 + lane;       // 0..255 (256 * 8 = 2048 == kH)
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
        const __half2* xh = reinterpret_cast<const __half2*>(&xv);
        const float2 fx0 = __half22float2(xh[0]);
        const float2 fx1 = __half22float2(xh[1]);
        const float2 fx2 = __half22float2(xh[2]);
        const float2 fx3 = __half22float2(xh[3]);
        float acc = fw0.x * fx0.x;
        acc = __fmaf_rn(fw0.y, fx0.y, acc);
        acc = __fmaf_rn(fw1.x, fx1.x, acc);
        acc = __fmaf_rn(fw1.y, fx1.y, acc);
        acc = __fmaf_rn(fw2.x, fx2.x, acc);
        acc = __fmaf_rn(fw2.y, fx2.y, acc);
        acc = __fmaf_rn(fw3.x, fx3.x, acc);
        acc = __fmaf_rn(fw3.y, fx3.y, acc);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          acc += __shfl_xor_sync(0xffffffffu, acc, off);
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

    // Fused shared_expert gate_up [256, 2048] + SwiGLU across 64 CTAs (2 pairs = 4 rows/CTA),
    // piggybacking on the exact same single Phase-R grid_barrier while x[0..M-1] is hot in L2!
    if constexpr (HAS_SHARED) {
      if (c < 64) {
        __syncthreads();
        const int lw = warp - rr * kRW;     // 0..7
        const int t = lw * 32 + lane;       // 0..255
        const int pair_in_cta = rr >> 1;    // 0 or 1
        const int is_up = rr & 1;           // 0 = gate [0..127], 1 = up [128..255]
        const int sh_row = is_up * kShI + c * 2 + pair_in_cta;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(sh_gu_w + static_cast<size_t>(sh_row) * kH) + t);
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
          const __half2* xh = reinterpret_cast<const __half2*>(&xv);
          const float2 fx0 = __half22float2(xh[0]);
          const float2 fx1 = __half22float2(xh[1]);
          const float2 fx2 = __half22float2(xh[2]);
          const float2 fx3 = __half22float2(xh[3]);
          float acc = fw0.x * fx0.x;
          acc = __fmaf_rn(fw0.y, fx0.y, acc);
          acc = __fmaf_rn(fw1.x, fx1.x, acc);
          acc = __fmaf_rn(fw1.y, fx1.y, acc);
          acc = __fmaf_rn(fw2.x, fx2.x, acc);
          acc = __fmaf_rn(fw2.y, fx2.y, acc);
          acc = __fmaf_rn(fw3.x, fx3.x, acc);
          acc = __fmaf_rn(fw3.y, fx3.y, acc);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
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
          logits + static_cast<size_t>(warp) * kE,
          kE,
          expert_lo,
          expert_hi,
          pad,
          el,
          wt);
      if (lane < kTopK) {
        tb.sel_el[warp * kTopK + lane] = static_cast<int8_t>(el);
        if (el >= 0) {
          atomicOr(&tb.exp_tok_mask[el], 1u << warp);
          tb.exp_tok_w[el * kMaxM + warp] = wt;
        }
      }
    }
    __syncthreads();

    // Compact 64 local experts in warp 0 (two 32-expert halves: 0..31 and 32..63).
    if (warp == 0) {
      // Half 0: local experts 0..31
      const uint32_t mk0 = tb.exp_tok_mask[lane];
      const int cnt0 = __popc(mk0);
      int off_end0 = cnt0;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, off_end0, d);
        if (lane >= d) off_end0 += n;
      }
      const int off_start0 = off_end0 - cnt0;
      const uint32_t active0 = __ballot_sync(0xffffffffu, cnt0 > 0);
      const int D0 = __popc(active0);
      const int n_routes0 = __shfl_sync(0xffffffffu, off_end0, 31);

      // Half 1: local experts 32..63
      const int e1 = lane + 32;
      const uint32_t mk1 = tb.exp_tok_mask[e1];
      const int cnt1 = __popc(mk1);
      int off_end1 = cnt1;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, off_end1, d);
        if (lane >= d) off_end1 += n;
      }
      const int off_start1 = n_routes0 + (off_end1 - cnt1);
      const uint32_t active1 = __ballot_sync(0xffffffffu, cnt1 > 0);
      const int D1 = __popc(active1);
      const int n_routes_tot = n_routes0 + __shfl_sync(0xffffffffu, off_end1, 31);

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

  const int D_local = tb.D_local;
  const int n_local_routes = tb.n_local_routes;

  // Fast exit when no token in this batch routes to any local expert (and no fused shared_expert).
  if constexpr (!HAS_SHARED) {
    if (D_local == 0) {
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

  // ---------------- Phase W13 + Stacked SwiGLU (pure routed NVFP4) ----------------
  if (D_local > 0) {
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x);
    const int tile_half = warp >> 4;  // 0 = gate (tile p), 1 = up (tile 16 + p)
    const int split = warp & 15;      // 0..15 (16 K-splits x 8 K=16 groups/warp = 128)
    const int njobs = D_local * kPairs13;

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

      float acc[1][8];
      gemv_qpn_rows<false, kChunk13>(
          acc, rp, W13_qpn_u2, S13_qpn, expert, w_tile, kTiles13, kCG13,
          split * kNG13, kNG13, lane);

#pragma unroll
      for (int e = 0; e < 8; ++e) {
        part[warp * 256 + e * 32 + lane] = acc[0][e];
      }
      __syncthreads();

      // Warp 0 reduces both gate (warps 0..15) and up (warps 16..31), fuses SwiGLU * route_weight,
      // and writes all 32 intermediate FP16 columns for `nrows` routes via coalesced uint4 stores.
      if (warp == 0) {
        const float gs_g = __ldg(g13_t + 2 * expert + 0) * 128.0f;
        const float gs_u = __ldg(g13_t + 2 * expert + 1) * 128.0f;
        const int q = (lane >> 2) & 3;
        const int r_lo = (lane & 1) + ((lane & 16) ? 4 : 0);
        const int r_hi = r_lo + 2;
        const int c_lo = q * 8 + (lane & 2);
        const int c2_lo = c_lo >> 1;
        const int c2_hi = (c_lo + 4) >> 1;

        const float g_lo = (r_lo < nrows) ? tb.w_of[route_off + r_lo] : 0.0f;
        const float g_hi = (r_hi < nrows) ? tb.w_of[route_off + r_hi] : 0.0f;

        // First half: e = 0..3 -> c2_lo
        {
          float vg[4], vu[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float sg = 0.0f;
            float su = 0.0f;
#pragma unroll
            for (int s = 0; s < kS13; ++s) {
              sg += part[s * 256 + e * 32 + lane];
              su += part[(kS13 + s) * 256 + e * 32 + lane];
            }
            vg[e] = sg;
            vu[e] = su;
          }
          if (r_lo < nrows) {
            sh_scratch.out13.h2[r_lo][c2_lo] = __floats2half2_rn(
                swiglu_weighted(vg[0] * gs_g, vu[0] * gs_u, g_lo),
                swiglu_weighted(vg[1] * gs_g, vu[1] * gs_u, g_lo));
          }
          if (r_hi < nrows) {
            sh_scratch.out13.h2[r_hi][c2_lo] = __floats2half2_rn(
                swiglu_weighted(vg[2] * gs_g, vu[2] * gs_u, g_hi),
                swiglu_weighted(vg[3] * gs_g, vu[3] * gs_u, g_hi));
          }
        }

        // Second half: e = 4..7 -> c2_hi
        {
          float vg[4], vu[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            float sg = 0.0f;
            float su = 0.0f;
#pragma unroll
            for (int s = 0; s < kS13; ++s) {
              sg += part[s * 256 + (e + 4) * 32 + lane];
              su += part[(kS13 + s) * 256 + (e + 4) * 32 + lane];
            }
            vg[e] = sg;
            vu[e] = su;
          }
          if (r_lo < nrows) {
            sh_scratch.out13.h2[r_lo][c2_hi] = __floats2half2_rn(
                swiglu_weighted(vg[0] * gs_g, vu[0] * gs_u, g_lo),
                swiglu_weighted(vg[1] * gs_g, vu[1] * gs_u, g_lo));
          }
          if (r_hi < nrows) {
            sh_scratch.out13.h2[r_hi][c2_hi] = __floats2half2_rn(
                swiglu_weighted(vg[2] * gs_g, vu[2] * gs_u, g_hi),
                swiglu_weighted(vg[3] * gs_g, vu[3] * gs_u, g_hi));
          }
        }
        __syncwarp();

        if (lane < nrows * 4) {
          const int r = lane >> 2;
          const int c4 = lane & 3;
          const int lr = route_off + r;
          act_u4[static_cast<size_t>(lr) * (kI / 8) + p * 4 + c4] =
              sh_scratch.out13.u4[r][c4];
        }
      }
      __syncthreads();
    }
    grid_barrier(counters + 1, kGrid);
  }

  // ---------------- Phase W2 + Slot-Order Token Sum -> out [M, 2048] FP16 ----------------
  {
    const int tile = c;
    if (tile >= kTiles2) return;

    if (D_local > 0) {
      const bool staged = (n_local_routes <= kMaxStageRoutes);
      uint4* stage_u4 = reinterpret_cast<uint4*>(stage_raw);
      if (staged) {
        const int total_u4 = n_local_routes * (kI / 8);
        for (int i = tid; i < total_u4; i += kThreads) {
          stage_u4[i] = __ldcg(act_u4 + i);
        }
        __syncthreads();
      }

      const int di = warp / kS2;           // 0..3 (4 distinct local experts in parallel)
      const int split = warp - di * kS2;   // 0..7 (8 K-splits x 4 K=16 groups/warp = 32)

      for (int d0 = 0; d0 < D_local; d0 += kPerIter2) {
        const int d = d0 + di;
        if (d < D_local) {
          const int expert = static_cast<int>(tb.dexp[d]);
          const int nrows = static_cast<int>(tb.nrows[d]);
          const int route_off = static_cast<int>(tb.d_route_off[d]);
          float acc[1][8];
          if (staged) {
            const uint4* rp = (a_row < nrows)
                                  ? (stage_u4 + static_cast<size_t>(route_off + a_row) * (kI / 8))
                                  : nullptr;
            gemv_qpn_rows<false, kChunk2>(
                acc, rp, W2_qpn_u2, S2_qpn, expert, tile, kTiles2, kCG2,
                split * kNG2, kNG2, lane);
          } else {
            const uint4* rp = (a_row < nrows)
                                  ? (act_u4 + static_cast<size_t>(route_off + a_row) * (kI / 8))
                                  : nullptr;
            gemv_qpn_rows<true, kChunk2>(
                acc, rp, W2_qpn_u2, S2_qpn, expert, tile, kTiles2, kCG2,
                split * kNG2, kNG2, lane);
          }
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            part[warp * 256 + e * 32 + lane] = acc[0][e];
          }
        }
        __syncthreads();

        // Warps 0..3 each reduce the 8 K-splits of one active expert and store FP16-rounded routes.
        if (warp < kPerIter2) {
          const int dd = d0 + warp;
          if (dd < D_local) {
            const int expert_dd = static_cast<int>(tb.dexp[dd]);
            const int nrows_dd = static_cast<int>(tb.nrows[dd]);
            const int roff_dd = static_cast<int>(tb.d_route_off[dd]);
            const float gs2 = __ldg(g2_t + expert_dd) * 128.0f;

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
              sh_scratch.routed[lr * 32 + c_lo + 0] = __half2float(__float2half_rn(v[0] * gs2));
              sh_scratch.routed[lr * 32 + c_lo + 1] = __half2float(__float2half_rn(v[1] * gs2));
              sh_scratch.routed[lr * 32 + c_hi + 0] = __half2float(__float2half_rn(v[4] * gs2));
              sh_scratch.routed[lr * 32 + c_hi + 1] = __half2float(__float2half_rn(v[5] * gs2));
            }
            if (r_hi < nrows_dd) {
              const int lr = roff_dd + r_hi;
              sh_scratch.routed[lr * 32 + c_lo + 0] = __half2float(__float2half_rn(v[2] * gs2));
              sh_scratch.routed[lr * 32 + c_lo + 1] = __half2float(__float2half_rn(v[3] * gs2));
              sh_scratch.routed[lr * 32 + c_hi + 0] = __half2float(__float2half_rn(v[6] * gs2));
              sh_scratch.routed[lr * 32 + c_hi + 1] = __half2float(__float2half_rn(v[7] * gs2));
            }
          }
        }
        __syncthreads();
      }
    }

    // Optional fused shared_expert down_proj * sigmoid(shared_gate) for tile columns [tile*32..+31].
    // Stage sh_act [M, 128] (<=2 KB) and sh_sig [M] (<=32 B) ONCE per CTA into dead `part[256..]` SMEM
    // to eliminate 2,048-warp uncached L2 read collisions, then compute all 32 cols in parallel!
    if constexpr (HAS_SHARED) {
      uint4* s_sh_act_u4 = reinterpret_cast<uint4*>(part + 256);   // part[256..767] = 2,048 B
      float* s_sh_sig = part + 768;                                // part[768..775] =    32 B
      const uint4* g_sh_act_u4 = reinterpret_cast<const uint4*>(act + static_cast<size_t>(kMaxR) * kI);
      if (tid < M * (kShI / 8)) {
        s_sh_act_u4[tid] = __ldcg(g_sh_act_u4 + tid);
      }
      if (tid < M) {
        s_sh_sig[tid] = __ldcg(logits + static_cast<size_t>(kMaxM) * kE + tid);
      }
      __syncthreads();

      const uint2* s_sh_act_u2 = reinterpret_cast<const uint2*>(s_sh_act_u4);
      const uint2* dn_row = reinterpret_cast<const uint2*>(
          sh_dn_w + (static_cast<size_t>(tile) * 32 + static_cast<size_t>(warp)) * kShI);
      const uint2 wv = __ldg(dn_row + lane);
      const __half2* wh = reinterpret_cast<const __half2*>(&wv);
      const float2 fw0 = __half22float2(wh[0]);
      const float2 fw1 = __half22float2(wh[1]);
#pragma unroll
      for (int m = 0; m < kMaxM; ++m) {
        if (m >= M) break;
        const uint2 av = s_sh_act_u2[m * 32 + lane];
        const __half2* ah = reinterpret_cast<const __half2*>(&av);
        const float2 fa0 = __half22float2(ah[0]);
        const float2 fa1 = __half22float2(ah[1]);
        float d = fw0.x * fa0.x;
        d = __fmaf_rn(fw0.y, fa0.y, d);
        d = __fmaf_rn(fw1.x, fa1.x, d);
        d = __fmaf_rn(fw1.y, fa1.y, d);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          d += __shfl_xor_sync(0xffffffffu, d, off);
        }
        if (lane == 0) {
          part[m * 32 + warp] = d * s_sh_sig[m];
        }
      }
      __syncthreads();
    }

    // Direct per-token FP32 sum in exact slot order (0..7) + fused shared_expert -> FP16 out [M, 2048].
    if (tid < M * 32) {
      const int m = tid >> 5;
      const int col = tid & 31;
      float sum = HAS_SHARED ? part[m * 32 + col] : 0.0f;
      if (D_local > 0) {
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

// Per-device one-time kernel attribute & occupancy validation (safe outside CUDA graph capture).
std::mutex g_init_mu;
bool g_dev_ready[kMaxDevs] = {};

void ensure_device_ready(int dev) {
  TORCH_CHECK(dev >= 0 && dev < kMaxDevs, "q4s_ep4_moe_fused: invalid CUDA device ", dev);
  if (g_dev_ready[dev]) return;
  std::lock_guard<std::mutex> lk(g_init_mu);
  if (g_dev_ready[dev]) return;

  const at::cuda::CUDAGuard guard(dev);
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  TORCH_CHECK(
      prop.multiProcessorCount >= kGrid,
      "q4s_ep4_moe_fused requires >= ", kGrid, " SMs for persistent grid barriers, got ",
      prop.multiProcessorCount);

  CUDA_CHECK(cudaFuncSetAttribute(
      q4s_ep4_moe_fused_kernel<false>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(kMaxStage)));
  CUDA_CHECK(cudaFuncSetAttribute(
      q4s_ep4_moe_fused_kernel<true>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(kMaxStage)));

  int occ0 = 0, occ1 = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &occ0, q4s_ep4_moe_fused_kernel<false>, kThreads, kMaxStage));
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &occ1, q4s_ep4_moe_fused_kernel<true>, kThreads, kMaxStage));
  const int occ = (occ0 < occ1) ? occ0 : occ1;
  TORCH_CHECK(
      occ >= 1,
      "q4s_ep4_moe_fused_kernel occupancy is ", occ,
      " (< 1 CTA/SM with ", kThreads, " threads and ", kMaxStage,
      " B dynamic SMEM); persistent grid barrier requires >= 1 CTA/SM.");
  TORCH_CHECK(
      occ * prop.multiProcessorCount >= kGrid,
      "q4s_ep4_moe_fused_kernel max active blocks ", occ * prop.multiProcessorCount,
      " < required grid ", kGrid);

  g_dev_ready[dev] = true;
}

}  // namespace

void init_q4s_ep4_moe_fused(int64_t device_index) {
  ensure_device_ready(static_cast<int>(device_index));
}

std::vector<int64_t> q4s_ep4_moe_fused_kernel_info(int64_t device_index) {
  const int dev = static_cast<int>(device_index);
  ensure_device_ready(dev);
  const at::cuda::CUDAGuard guard(dev);
  cudaFuncAttributes attr{};
  CUDA_CHECK(cudaFuncGetAttributes(&attr, q4s_ep4_moe_fused_kernel<true>));
  int occ = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &occ, q4s_ep4_moe_fused_kernel<true>, kThreads, kMaxStage));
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

void ep4_nvfp4_moe_fused_sm70(
    torch::Tensor x,
    torch::Tensor gate_w,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor w13_qpn,
    torch::Tensor s13_qpn,
    torch::Tensor g13_t,
    torch::Tensor w2_qpn,
    torch::Tensor s2_qpn,
    torch::Tensor g2_t,
    c10::optional<torch::Tensor> sh_gu_w,
    c10::optional<torch::Tensor> sh_dn_w,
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
      "q4s_ep4_moe_fused: x must be CUDA contiguous FP16 [1..8, 2048]");
  const auto dev = x.device();
  TORCH_CHECK(
      gate_w.is_cuda() && gate_w.device() == dev && gate_w.scalar_type() == torch::kFloat16 &&
          gate_w.is_contiguous() && gate_w.dim() == 2 &&
          gate_w.size(0) == kE && gate_w.size(1) == kH,
      "q4s_ep4_moe_fused: gate_w must be CUDA contiguous FP16 [256, 2048]");

  const bool* pad_ptr = nullptr;
  if (is_padding.has_value() && is_padding.value().defined() && is_padding.value().numel() > 0) {
    const auto& pad = is_padding.value();
    TORCH_CHECK(
        pad.is_cuda() && pad.device() == dev && pad.scalar_type() == torch::kBool &&
            pad.is_contiguous() && pad.numel() >= M,
        "q4s_ep4_moe_fused: is_padding must be CUDA contiguous bool [>=M]");
    pad_ptr = pad.data_ptr<bool>();
  }

  const __half* sh_gu_ptr = nullptr;
  const __half* sh_dn_ptr = nullptr;
  const __half* sh_gt_ptr = nullptr;
  const bool has_shared = sh_gu_w.has_value() && sh_gu_w.value().defined() && sh_gu_w.value().numel() > 0;
  if (has_shared) {
    TORCH_CHECK(
        sh_dn_w.has_value() && sh_dn_w.value().defined() &&
            sh_gt_w.has_value() && sh_gt_w.value().defined(),
        "q4s_ep4_moe_fused: sh_gu_w, sh_dn_w, sh_gt_w must all be provided together");
    const auto& gu = sh_gu_w.value();
    const auto& dn = sh_dn_w.value();
    const auto& gt = sh_gt_w.value();
    TORCH_CHECK(
        gu.is_cuda() && gu.device() == dev && gu.scalar_type() == torch::kFloat16 &&
            gu.is_contiguous() && gu.dim() == 2 && gu.size(0) == 2 * kShI && gu.size(1) == kH,
        "q4s_ep4_moe_fused: sh_gu_w must be CUDA contiguous FP16 [256, 2048]");
    TORCH_CHECK(
        dn.is_cuda() && dn.device() == dev && dn.scalar_type() == torch::kFloat16 &&
            dn.is_contiguous() && dn.dim() == 2 && dn.size(0) == kH && dn.size(1) == kShI,
        "q4s_ep4_moe_fused: sh_dn_w must be CUDA contiguous FP16 [2048, 128]");
    TORCH_CHECK(
        gt.is_cuda() && gt.device() == dev && gt.scalar_type() == torch::kFloat16 &&
            gt.is_contiguous() && gt.numel() == kH,
        "q4s_ep4_moe_fused: sh_gt_w must be CUDA contiguous FP16 [1, 2048]");
    sh_gu_ptr = reinterpret_cast<const __half*>(gu.data_ptr<at::Half>());
    sh_dn_ptr = reinterpret_cast<const __half*>(dn.data_ptr<at::Half>());
    sh_gt_ptr = reinterpret_cast<const __half*>(gt.data_ptr<at::Half>());
  }

  TORCH_CHECK(
      w13_qpn.is_cuda() && w13_qpn.device() == dev && w13_qpn.scalar_type() == torch::kUInt8 &&
          w13_qpn.is_contiguous() && w13_qpn.dim() == 3 &&
          w13_qpn.size(0) == kELocal && w13_qpn.size(1) == kN13 && w13_qpn.size(2) == kH / 2,
      "q4s_ep4_moe_fused: w13_qpn must be CUDA contiguous uint8 [64, 1024, 1024]");
  TORCH_CHECK(
      s13_qpn.is_cuda() && s13_qpn.device() == dev && s13_qpn.scalar_type() == torch::kUInt8 &&
          s13_qpn.is_contiguous() && s13_qpn.dim() == 3 &&
          s13_qpn.size(0) == kELocal && s13_qpn.size(1) == kN13 && s13_qpn.size(2) == kCG13,
      "q4s_ep4_moe_fused: s13_qpn must be CUDA contiguous uint8 [64, 1024, 128]");
  TORCH_CHECK(
      g13_t.is_cuda() && g13_t.device() == dev && g13_t.scalar_type() == torch::kFloat32 &&
          g13_t.is_contiguous() && g13_t.numel() == kELocal * 2,
      "q4s_ep4_moe_fused: g13_t must be CUDA contiguous FP32 [64, 2]");

  TORCH_CHECK(
      w2_qpn.is_cuda() && w2_qpn.device() == dev && w2_qpn.scalar_type() == torch::kUInt8 &&
          w2_qpn.is_contiguous() && w2_qpn.dim() == 3 &&
          w2_qpn.size(0) == kELocal && w2_qpn.size(1) == kH && w2_qpn.size(2) == kI / 2,
      "q4s_ep4_moe_fused: w2_qpn must be CUDA contiguous uint8 [64, 2048, 256]");
  TORCH_CHECK(
      s2_qpn.is_cuda() && s2_qpn.device() == dev && s2_qpn.scalar_type() == torch::kUInt8 &&
          s2_qpn.is_contiguous() && s2_qpn.dim() == 3 &&
          s2_qpn.size(0) == kELocal && s2_qpn.size(1) == kH && s2_qpn.size(2) == kCG2,
      "q4s_ep4_moe_fused: s2_qpn must be CUDA contiguous uint8 [64, 2048, 32]");
  TORCH_CHECK(
      g2_t.is_cuda() && g2_t.device() == dev && g2_t.scalar_type() == torch::kFloat32 &&
          g2_t.is_contiguous() && g2_t.numel() == kELocal,
      "q4s_ep4_moe_fused: g2_t must be CUDA contiguous FP32 [64]");

  const int64_t need_logits = kMaxM * kE + (has_shared ? kMaxM : 0);
  const int64_t need_act = kMaxR * kI + (has_shared ? kMaxM * kShI : 0);
  TORCH_CHECK(
      logits.is_cuda() && logits.device() == dev && logits.scalar_type() == torch::kFloat32 &&
          logits.is_contiguous() && logits.numel() >= need_logits,
      "q4s_ep4_moe_fused: logits scratch too small");
  TORCH_CHECK(
      act.is_cuda() && act.device() == dev && act.scalar_type() == torch::kFloat16 &&
          act.is_contiguous() && act.numel() >= need_act,
      "q4s_ep4_moe_fused: act scratch too small");
  TORCH_CHECK(
      counters.is_cuda() && counters.device() == dev && counters.scalar_type() == torch::kInt32 &&
          counters.is_contiguous() && counters.numel() >= 2,
      "q4s_ep4_moe_fused: counters scratch must be int32 [>=2]");
  TORCH_CHECK(
      out.is_cuda() && out.device() == dev && out.scalar_type() == torch::kFloat16 &&
          out.is_contiguous() && out.dim() == 2 && out.size(0) == M && out.size(1) == kH,
      "q4s_ep4_moe_fused: out must be CUDA contiguous FP16 [M, 2048]");
  TORCH_CHECK(
      expert_lo >= 0 && expert_hi <= kE && (expert_hi - expert_lo) == kELocal,
      "q4s_ep4_moe_fused: expected expert_hi - expert_lo == 64 within [0, 256], got [",
      expert_lo, ", ", expert_hi, ")");

  ensure_device_ready(dev.index());

  const at::cuda::CUDAGuard guard(dev);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto tag) {
    constexpr bool SH = decltype(tag)::value;
    q4s_ep4_moe_fused_kernel<SH><<<kGrid, kThreads, kMaxStage, stream>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gate_w.data_ptr<at::Half>()),
        pad_ptr,
        reinterpret_cast<const uint2*>(w13_qpn.data_ptr<uint8_t>()),
        s13_qpn.data_ptr<uint8_t>(),
        g13_t.data_ptr<float>(),
        reinterpret_cast<const uint2*>(w2_qpn.data_ptr<uint8_t>()),
        s2_qpn.data_ptr<uint8_t>(),
        g2_t.data_ptr<float>(),
        sh_gu_ptr,
        sh_dn_ptr,
        sh_gt_ptr,
        logits.data_ptr<float>(),
        reinterpret_cast<__half*>(act.data_ptr<at::Half>()),
        reinterpret_cast<unsigned*>(counters.data_ptr<int32_t>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(M),
        static_cast<int>(expert_lo),
        static_cast<int>(expert_hi));
  };
  if (has_shared) {
    launch(std::true_type{});
  } else {
    launch(std::false_type{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init_q4s_ep4_moe_fused", &init_q4s_ep4_moe_fused,
        "Configure dynamic SMEM and verify >=1 CTA/SM occupancy for q4s_ep4_moe_fused_kernel");
  m.def("q4s_ep4_moe_fused_kernel_info", &q4s_ep4_moe_fused_kernel_info,
        "Return [numRegs, staticSmem, localBytes, maxDynSmem, occupancy, reqDynSmem, maxStageRoutes]");
  m.def("ep4_nvfp4_moe_fused_sm70", &ep4_nvfp4_moe_fused_sm70,
        "1-launch persistent Volta sm_70 Q4S EP=4 NVFP4 MoE (router + softmax top-8 + stacked W13+SwiGLU + W2+sum) for M<=8");
}
