// SPDX-License-Identifier: Apache-2.0
// q4s_ep4_route.cu - Fused Volta (sm_70) Q4S MoE softmax top-8 router + zero-sync EP=4 bucket sort.
//
// Targets Qwen4-35B-A3B-NVFP4 (Q4S):
//   E = 256 total routed experts, E_local = 64 per EP=4 rank, top_k = 8, NO router bias,
//   exact FP32 softmax + top-8 + renormalization (`norm_topk_prob=True`, `renormalize=True`),
//   deterministic lower-index tie-breaking (bit-exact match to `q4s_ep4_moe_fused.cu`).
//
// Paths (100% CUDA-graph safe, zero host sync, zero cudaMemsetAsync):
//   1. T == 1, E <= 256, topk == 8, E_local <= 64:
//        1-warp (32-thread) zero-SMEM, zero-atomic ballot/popc kernel.
//   2. 2 <= T <= 64, E <= 256, topk == 8, E_local <= 64:
//        1-CTA (256/512-thread) bitmask kernel (`sh_mask[64][16]` = 4 KB SMEM) -> single launch
//        covering all CUDA-graph decode/verify batches M = 9..64!
//   3. T > 64 (prefill M = 65..8192+) or general topk <= 16:
//        3 tiny zero-sync kernels with self-resetting `scratch_counts[64]`.
//
// Outputs:
//   ids          [T, topk]     int32   local expert id in [0, E_local) or -1
//   weights      [T * topk]    float32 exact renormalized FP32 softmax top-k weights
//   src2dst      [T * topk]    int32   flat slot index s if local, else -1
//   perm         [T * topk]    int32   slot indices bucket-sorted by ascending local expert id
//   gids         [g_cap]       int32   active local expert ids in ascending order (g_cap >= min(S, E_local))
//   goff         [g_cap + 1]   int32   group offsets into perm (`goff[n_active..g_cap] == n_local`)
//   local_counts [E_local]     int32   number of routed slots per local expert

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kMaxE = 256;
constexpr int kMaxELocal = 64;
constexpr int kMaxTopK = 16;
constexpr int kSmallMaxT = 32;  // <=32 uses 1-launch bitmask; >32 uses multi-CTA parallel top-8 across SMs

// Order-preserving 64-bit tie-breaking key for FP32 logit (lower expert index wins ties).
// Bit-exact match to `q4s_ep4_moe_fused.cu`.
__device__ __forceinline__ uint64_t make_logit_key(float logit, int e, int E) {
  if (isnan(logit)) return static_cast<uint64_t>(E - e);
  const float norm = (logit == 0.0f) ? 0.0f : logit;
  unsigned bits = __float_as_uint(norm);
  bits ^= (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return (static_cast<uint64_t>(bits) << 16) | static_cast<uint64_t>(E - e);
}

// Fast warp-level top-8 over E <= 256 experts + exact FP32 softmax renormalization.
// Bit-exact match to `q4s_ep4_moe_fused.cu`'s `warp_select_top8_softmax`.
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
      const float lg = __ldg(row_logits + e);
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

// General warp-level top-k selector (topk <= 16, E <= 256) with exact FP32 softmax renormalize.
__device__ __forceinline__ void warp_select_topk_general(
    const float* __restrict__ row_logits,
    int E,
    int topk,
    int lo,
    int hi,
    bool is_pad,
    int* out_local,
    float* out_weight) {
  const int lane = threadIdx.x & 31;
  float my_logit[8];
  unsigned used_mask = 0u;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = lane + j * 32;
    if (e < E) {
      const float lg = __ldg(row_logits + e);
      my_logit[j] = isnan(lg) ? -INFINITY : ((lg == 0.0f) ? 0.0f : lg);
    } else {
      my_logit[j] = -INFINITY;
      used_mask |= (1u << j);
    }
  }

  int sel_ids[kMaxTopK];
  float sel_logits[kMaxTopK];
  for (int k = 0; k < topk; ++k) {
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
    if (lane == 0) {
      sel_ids[k] = E - static_cast<int>(g_k & 0xFFFFull);
      sel_logits[k] = g_l;
    }
  }

  if (lane == 0) {
    float max_l = -INFINITY;
    for (int k = 0; k < topk; ++k) {
      if (sel_logits[k] > max_l) max_l = sel_logits[k];
    }
    float sh[kMaxTopK];
    float tot = 0.0f;
    for (int k = 0; k < topk; ++k) {
      sh[k] = isfinite(max_l) ? expf(sel_logits[k] - max_l) : 1.0f;
      tot += sh[k];
    }
    for (int k = 0; k < topk; ++k) {
      const int id = sel_ids[k];
      out_local[k] = (!is_pad && id >= lo && id < hi) ? (id - lo) : -1;
      out_weight[k] = __fdiv_rn(sh[k], tot);
    }
  }
}

// ---- Path 1: T == 1, E <= 256, topk == 8, E_local <= 64 (1 warp, 0 SMEM, 0 atomics) ----
__global__ void __launch_bounds__(32, 1)
k_q4s_route_t1_1warp(
    const float* __restrict__ logits,
    const bool* __restrict__ is_padding,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    int32_t* __restrict__ src2dst,
    int32_t* __restrict__ perm,
    int32_t* __restrict__ gids,
    int32_t* __restrict__ goff,
    int32_t* __restrict__ local_counts,
    int E,
    int lo,
    int hi,
    int g_cap) {
  const int lane = threadIdx.x & 31;
  const int E_local = hi - lo;
  const bool pad = (is_padding != nullptr) ? is_padding[0] : false;
  int el = -1;
  float wt = 0.0f;
  warp_select_top8_softmax(logits, E, lo, hi, pad, el, wt);

  if (lane < 8) {
    ids[lane] = el;
    weights[lane] = wt;
    src2dst[lane] = (el >= 0) ? lane : -1;
  }

  uint32_t bit_lo = (lane < 8 && el >= 0 && el < 32) ? (1u << el) : 0u;
  uint32_t bit_hi = (lane < 8 && el >= 32) ? (1u << (el - 32)) : 0u;
  bit_lo |= __shfl_xor_sync(0xFFFFFFFFu, bit_lo, 4);
  bit_lo |= __shfl_xor_sync(0xFFFFFFFFu, bit_lo, 2);
  bit_lo |= __shfl_xor_sync(0xFFFFFFFFu, bit_lo, 1);
  bit_hi |= __shfl_xor_sync(0xFFFFFFFFu, bit_hi, 4);
  bit_hi |= __shfl_xor_sync(0xFFFFFFFFu, bit_hi, 2);
  bit_hi |= __shfl_xor_sync(0xFFFFFFFFu, bit_hi, 1);

  const uint32_t active_lo = __shfl_sync(0xFFFFFFFFu, bit_lo, 0);
  const uint32_t active_hi = __shfl_sync(0xFFFFFFFFu, bit_hi, 0);
  const int n_lo = __popc(active_lo);
  const int n_active = n_lo + __popc(active_hi);

  if (local_counts != nullptr) {
    if (lane < E_local) {
      local_counts[lane] = static_cast<int32_t>((active_lo >> lane) & 1u);
    }
    if (lane + 32 < E_local) {
      local_counts[lane + 32] = static_cast<int32_t>((active_hi >> lane) & 1u);
    }
  }

  if (lane < 8 && el >= 0) {
    const int rank = (el < 32)
                         ? __popc(active_lo & ((1u << el) - 1u))
                         : (n_lo + __popc(active_hi & ((1u << (el - 32)) - 1u)));
    gids[rank] = el;
    goff[rank] = rank;
    perm[rank] = lane;
  }
  if (lane >= n_active && lane < 8) {
    perm[lane] = 0;
  }
  for (int idx = n_active + lane; idx < g_cap; idx += 32) {
    gids[idx] = 0;
  }
  for (int idx = n_active + lane; idx <= g_cap; idx += 32) {
    goff[idx] = n_active;
  }
}

// ---- Path 2: 2 <= T <= 64, E <= 256, topk == 8, E_local <= 64 (1 CTA bitmask kernel) ----
// Single launch covering all CUDA-graph decode/verify batches M = 2..64 with 4 KB SMEM.
template <int NUM_WARPS>
__global__ void __launch_bounds__(NUM_WARPS * 32, 1)
k_q4s_route_small_bitmask(
    const float* __restrict__ logits,
    const bool* __restrict__ is_padding,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    int32_t* __restrict__ src2dst,
    int32_t* __restrict__ perm,
    int32_t* __restrict__ gids,
    int32_t* __restrict__ goff,
    int32_t* __restrict__ local_counts,
    int T,
    int E,
    int lo,
    int hi,
    int g_cap) {
  static_assert(NUM_WARPS >= 2, "Need >= 2 warps to cover E_local <= 64");
  __shared__ uint32_t sh_mask[kMaxELocal][16];  // 64 * 16 * 4 = 4,096 B (covers S <= 512)
  __shared__ int sh_half[2];                    // [D0, n_routes0] from warp 0 -> warp 1
  __shared__ int sh_meta[2];                    // [n_active, n_local]

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int E_local = hi - lo;
  const int S = T * 8;
  const int n_words = (S + 31) >> 5;            // 1..16

  for (int i = tid; i < kMaxELocal * 16; i += NUM_WARPS * 32) {
    sh_mask[i >> 4][i & 15] = 0u;
  }
  __syncthreads();

  for (int t = warp; t < T; t += NUM_WARPS) {
    const bool pad = (is_padding != nullptr) ? is_padding[t] : false;
    int el = -1;
    float wt = 0.0f;
    warp_select_top8_softmax(logits + static_cast<size_t>(t) * E, E, lo, hi, pad, el, wt);
    if (lane < 8) {
      const int s = t * 8 + lane;
      ids[s] = el;
      weights[s] = wt;
      src2dst[s] = (el >= 0) ? s : -1;
      if (el >= 0) {
        atomicOr(&sh_mask[el][s >> 5], 1u << (s & 31));
      }
    }
  }
  __syncthreads();

  // Warps 0 and 1 scan local experts 0..31 and 32..63 respectively.
  int my_c = 0;
  int my_off_start = 0;
  uint32_t my_nz_mask = 0u;
  int my_D = 0;
  int my_n_routes = 0;
  if (warp < 2) {
    const int e = warp * 32 + lane;
    if (e < E_local) {
      for (int w = 0; w < n_words; ++w) {
        my_c += __popc(sh_mask[e][w]);
      }
      if (local_counts != nullptr) {
        local_counts[e] = my_c;
      }
    }
    int off_end = my_c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int n = __shfl_up_sync(0xFFFFFFFFu, off_end, d);
      if (lane >= d) off_end += n;
    }
    my_off_start = off_end - my_c;
    my_nz_mask = __ballot_sync(0xFFFFFFFFu, my_c > 0);
    my_D = __popc(my_nz_mask);
    my_n_routes = __shfl_sync(0xFFFFFFFFu, off_end, 31);
    if (warp == 0 && lane == 0) {
      sh_half[0] = my_D;
      sh_half[1] = my_n_routes;
    }
  }
  __syncthreads();

  if (warp < 2) {
    const int D0 = sh_half[0];
    const int n_routes0 = sh_half[1];
    if (warp == 1 && lane == 0) {
      sh_meta[0] = D0 + my_D;
      sh_meta[1] = n_routes0 + my_n_routes;
    }
    if (my_c > 0) {
      const int e = warp * 32 + lane;
      const int slot = (warp == 0 ? 0 : D0) + __popc(my_nz_mask & ((1u << lane) - 1u));
      const int base = (warp == 0 ? 0 : n_routes0) + my_off_start;
      gids[slot] = e;
      goff[slot] = base;
      int dst = base;
      for (int w = 0; w < n_words; ++w) {
        uint32_t m = sh_mask[e][w];
        const int base_s = w << 5;
        while (m) {
          const int b = __ffs(m) - 1;
          perm[dst++] = base_s + b;
          m &= (m - 1u);
        }
      }
    }
  }
  __syncthreads();

  const int n_active = sh_meta[0];
  const int n_local = sh_meta[1];
  for (int idx = n_local + tid; idx < S; idx += NUM_WARPS * 32) perm[idx] = 0;
  for (int idx = n_active + tid; idx < g_cap; idx += NUM_WARPS * 32) gids[idx] = 0;
  for (int idx = n_active + tid; idx <= g_cap; idx += NUM_WARPS * 32) goff[idx] = n_local;
}

// ---- Path 3: Multi-CTA zero-sync path for T > 64 (prefill M = 65..8192+) ----

__global__ void __launch_bounds__(256, 4)
k_q4s_select_count_multi_top8(
    const float* __restrict__ logits,
    const bool* __restrict__ is_padding,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    int32_t* __restrict__ src2dst,
    int32_t* __restrict__ rank_buf,
    int32_t* __restrict__ counts,
    int T,
    int E,
    int lo,
    int hi) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp_global >= T) return;
  const bool pad = (is_padding != nullptr) ? is_padding[warp_global] : false;
  int el = -1;
  float wt = 0.0f;
  warp_select_top8_softmax(
      logits + static_cast<size_t>(warp_global) * E, E, lo, hi, pad, el, wt);
  if (lane < 8) {
    const int s = warp_global * 8 + lane;
    ids[s] = el;
    weights[s] = wt;
    src2dst[s] = (el >= 0) ? s : -1;
    rank_buf[s] = (el >= 0) ? atomicAdd(&counts[el], 1) : -1;
  }
}

__global__ void __launch_bounds__(256, 2)
k_q4s_select_count_multi_general(
    const float* __restrict__ logits,
    const bool* __restrict__ is_padding,
    int32_t* __restrict__ ids,
    float* __restrict__ weights,
    int32_t* __restrict__ src2dst,
    int32_t* __restrict__ rank_buf,
    int32_t* __restrict__ counts,
    int T,
    int E,
    int topk,
    int lo,
    int hi) {
  const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp_global >= T) return;
  const bool pad = (is_padding != nullptr) ? is_padding[warp_global] : false;
  int loc[kMaxTopK];
  float wt[kMaxTopK];
  warp_select_topk_general(
      logits + static_cast<size_t>(warp_global) * E, E, topk, lo, hi, pad, loc, wt);
  if (lane == 0) {
    const int row0 = warp_global * topk;
    for (int k = 0; k < topk; ++k) {
      const int s = row0 + k;
      const int el = loc[k];
      ids[s] = el;
      weights[s] = wt[k];
      src2dst[s] = (el >= 0) ? s : -1;
      rank_buf[s] = (el >= 0) ? atomicAdd(&counts[el], 1) : -1;
    }
  }
}

__global__ void __launch_bounds__(64, 1)
k_q4s_scan_groups(
    int32_t* __restrict__ counts,
    int32_t* __restrict__ base,
    int32_t* __restrict__ meta,
    int32_t* __restrict__ gids,
    int32_t* __restrict__ goff,
    int32_t* __restrict__ local_counts,
    int E_local) {
  if (threadIdx.x != 0) return;
  int n_active = 0;
  int off = 0;
  for (int e = 0; e < E_local; ++e) {
    const int c = counts[e];
    counts[e] = 0;  // Self-resetting for next call (zero cudaMemsetAsync)
    if (local_counts != nullptr) {
      local_counts[e] = c;
    }
    base[e] = off;
    if (c > 0) {
      gids[n_active] = e;
      goff[n_active] = off;
      n_active++;
      off += c;
    }
  }
  meta[0] = n_active;
  meta[1] = off;
}

__global__ void __launch_bounds__(256, 4)
k_q4s_scatter_perm_tail(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ rank_buf,
    const int32_t* __restrict__ base,
    const int32_t* __restrict__ meta,
    int32_t* __restrict__ perm,
    int32_t* __restrict__ gids,
    int32_t* __restrict__ goff,
    int S,
    int g_cap) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int n_active = meta[0];
  const int n_local = meta[1];
  if (idx < S) {
    const int el = ids[idx];
    if (el >= 0) {
      perm[base[el] + rank_buf[idx]] = idx;
    }
    if (idx >= n_local) perm[idx] = 0;
  }
  if (idx >= n_active && idx < g_cap) {
    gids[idx] = 0;
  }
  if (idx >= n_active && idx <= g_cap) {
    goff[idx] = n_local;
  }
}

}  // namespace

void q4s_ep4_select_and_route(
    torch::Tensor logits,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor ids,
    torch::Tensor weights,
    torch::Tensor src2dst,
    torch::Tensor perm,
    torch::Tensor gids,
    torch::Tensor goff,
    c10::optional<torch::Tensor> local_counts,
    torch::Tensor scratch_counts,
    torch::Tensor scratch_base,
    torch::Tensor scratch_meta,
    torch::Tensor scratch_rank,
    int64_t topk,
    int64_t lo,
    int64_t hi) {
  TORCH_CHECK(
      logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 &&
          logits.is_contiguous(),
      "q4s_ep4_route: logits must be CUDA contiguous FP32 [T, E]");
  const int T = static_cast<int>(logits.size(0));
  const int E = static_cast<int>(logits.size(1));
  const int E_local = static_cast<int>(hi - lo);
  const int S = T * static_cast<int>(topk);
  if (T == 0) return;

  TORCH_CHECK(E > 0 && E <= kMaxE, "q4s_ep4_route: E must be in [1..256], got ", E);
  TORCH_CHECK(
      lo >= 0 && hi <= E && E_local > 0 && E_local <= kMaxELocal,
      "q4s_ep4_route: expected E_local in [1..64] within [0, E], got [", lo, ", ", hi, ")");
  TORCH_CHECK(topk > 0 && topk <= kMaxTopK, "q4s_ep4_route: topk must be in [1..16], got ", topk);

  const int min_g = std::min(S, E_local);
  const int g_cap = static_cast<int>(gids.numel());
  TORCH_CHECK(ids.numel() >= S && ids.scalar_type() == torch::kInt32 && ids.is_contiguous());
  TORCH_CHECK(weights.numel() >= S && weights.scalar_type() == torch::kFloat32 && weights.is_contiguous());
  TORCH_CHECK(src2dst.numel() >= S && src2dst.scalar_type() == torch::kInt32 && src2dst.is_contiguous());
  TORCH_CHECK(perm.numel() >= S && perm.scalar_type() == torch::kInt32 && perm.is_contiguous());
  TORCH_CHECK(g_cap >= min_g && gids.scalar_type() == torch::kInt32 && gids.is_contiguous());
  TORCH_CHECK(
      goff.numel() >= g_cap + 1 && goff.scalar_type() == torch::kInt32 && goff.is_contiguous());

  const at::cuda::CUDAGuard guard(logits.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();

  const bool* pad_ptr = nullptr;
  if (is_padding.has_value() && is_padding.value().defined() && is_padding.value().numel() > 0) {
    const auto& pad = is_padding.value();
    TORCH_CHECK(
        pad.is_cuda() && pad.scalar_type() == torch::kBool && pad.is_contiguous() &&
            pad.numel() >= T,
        "q4s_ep4_route: is_padding must be CUDA contiguous bool [>=T]");
    pad_ptr = pad.data_ptr<bool>();
  }

  int32_t* local_counts_ptr = nullptr;
  if (local_counts.has_value() && local_counts.value().defined() &&
      local_counts.value().numel() > 0) {
    const auto& lc = local_counts.value();
    TORCH_CHECK(
        lc.is_cuda() && lc.scalar_type() == torch::kInt32 && lc.is_contiguous() &&
            lc.numel() >= E_local,
        "q4s_ep4_route: local_counts must be CUDA contiguous int32 [>=E_local]");
    local_counts_ptr = lc.data_ptr<int32_t>();
  }

  if (T == 1 && topk == 8) {
    k_q4s_route_t1_1warp<<<1, 32, 0, st>>>(
        logits.data_ptr<float>(), pad_ptr,
        ids.data_ptr<int32_t>(), weights.data_ptr<float>(), src2dst.data_ptr<int32_t>(),
        perm.data_ptr<int32_t>(), gids.data_ptr<int32_t>(), goff.data_ptr<int32_t>(),
        local_counts_ptr, E, static_cast<int>(lo), static_cast<int>(hi), g_cap);
  } else if (T <= 8 && topk == 8) {
    k_q4s_route_small_bitmask<8><<<1, 256, 0, st>>>(
        logits.data_ptr<float>(), pad_ptr,
        ids.data_ptr<int32_t>(), weights.data_ptr<float>(), src2dst.data_ptr<int32_t>(),
        perm.data_ptr<int32_t>(), gids.data_ptr<int32_t>(), goff.data_ptr<int32_t>(),
        local_counts_ptr, T, E, static_cast<int>(lo), static_cast<int>(hi), g_cap);
  } else if (T <= kSmallMaxT && topk == 8) {
    k_q4s_route_small_bitmask<16><<<1, 512, 0, st>>>(
        logits.data_ptr<float>(), pad_ptr,
        ids.data_ptr<int32_t>(), weights.data_ptr<float>(), src2dst.data_ptr<int32_t>(),
        perm.data_ptr<int32_t>(), gids.data_ptr<int32_t>(), goff.data_ptr<int32_t>(),
        local_counts_ptr, T, E, static_cast<int>(lo), static_cast<int>(hi), g_cap);
  } else {
    TORCH_CHECK(scratch_counts.numel() >= E_local && scratch_counts.scalar_type() == torch::kInt32);
    TORCH_CHECK(scratch_base.numel() >= E_local && scratch_base.scalar_type() == torch::kInt32);
    TORCH_CHECK(scratch_meta.numel() >= 2 && scratch_meta.scalar_type() == torch::kInt32);
    TORCH_CHECK(scratch_rank.numel() >= S && scratch_rank.scalar_type() == torch::kInt32);

    const int blocks_t = (T + 7) / 8;
    if (topk == 8) {
      k_q4s_select_count_multi_top8<<<blocks_t, 256, 0, st>>>(
          logits.data_ptr<float>(), pad_ptr,
          ids.data_ptr<int32_t>(), weights.data_ptr<float>(), src2dst.data_ptr<int32_t>(),
          scratch_rank.data_ptr<int32_t>(), scratch_counts.data_ptr<int32_t>(),
          T, E, static_cast<int>(lo), static_cast<int>(hi));
    } else {
      k_q4s_select_count_multi_general<<<blocks_t, 256, 0, st>>>(
          logits.data_ptr<float>(), pad_ptr,
          ids.data_ptr<int32_t>(), weights.data_ptr<float>(), src2dst.data_ptr<int32_t>(),
          scratch_rank.data_ptr<int32_t>(), scratch_counts.data_ptr<int32_t>(),
          T, E, static_cast<int>(topk), static_cast<int>(lo), static_cast<int>(hi));
    }
    k_q4s_scan_groups<<<1, 64, 0, st>>>(
        scratch_counts.data_ptr<int32_t>(),
        scratch_base.data_ptr<int32_t>(),
        scratch_meta.data_ptr<int32_t>(),
        gids.data_ptr<int32_t>(),
        goff.data_ptr<int32_t>(),
        local_counts_ptr,
        E_local);
    const int n_tail = std::max(S, g_cap + 1);
    const int blocks_s = (n_tail + 255) / 256;
    k_q4s_scatter_perm_tail<<<blocks_s, 256, 0, st>>>(
        ids.data_ptr<int32_t>(),
        scratch_rank.data_ptr<int32_t>(),
        scratch_base.data_ptr<int32_t>(),
        scratch_meta.data_ptr<int32_t>(),
        perm.data_ptr<int32_t>(),
        gids.data_ptr<int32_t>(),
        goff.data_ptr<int32_t>(),
        S,
        g_cap);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("q4s_ep4_select_and_route", &q4s_ep4_select_and_route,
        "Fused Volta sm_70 Q4S softmax top-8 router + zero-sync EP=4 bucket sort");
}
