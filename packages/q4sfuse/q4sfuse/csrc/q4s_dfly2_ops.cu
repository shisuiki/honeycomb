// SPDX-License-Identifier: Apache-2.0
// q4s_dfly2_ops.cu - Fused Volta (sm_70) kernels for Qwen4-35B-A3B (Q4S) DFly2-KV drafter
// (TP4, H=2048, NQ_local=4, NKV_local=1, D=256, rotary_dim=64, rope_theta=1e7, block_size=8,
//  gamma=7, zero-centered Gemma RMSNorm, GPU-resident NVFP4 QSA KV + HostQSAKV fallback).
//
// Zero-allocation, zero register spills on sm_70, 100% CUDA-graph safe (C=1..8, B_pad in {1,2,4,8}).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "q4s_tp4_dp.cuh"

namespace {

constexpr int H_DIM = 2048;
constexpr int H_HALF = 1024;
constexpr int NQ = 4;
constexpr int HD = 256;
constexpr int R_DIM = 64;
constexpr int R_HALF = 32;
constexpr int BLK = 8;
constexpr int HC_MLP_I = 512;       // 2048 / 4 TP4 shard
constexpr int NVFP4_ROW_BYTES = 144; // 128 B E2M1 codes + 16 B UE4M3 scales
constexpr int PACK_EMB_STRIDE = 8 + H_DIM; // 2056 fp16s (4112 B, 16-byte aligned)
constexpr float LN2_F = 0.6931471805599453f;
constexpr unsigned FULL_MASK = 0xffffffffu;

// Exact FP32 inv_freq = 1.0 / (1e7 ** (2*i / 64)) for i = 0..31 (matches Qwen4 QSA rope_theta = 1e7)
__device__ __constant__ float D_INV_FREQ[32] = {
    1.00000000e+00f, 6.04296390e-01f, 3.65174127e-01f, 2.20673407e-01f,
    1.33352143e-01f, 8.05842188e-02f, 4.86967525e-02f, 2.94272718e-02f,
    1.77827941e-02f, 1.07460783e-02f, 6.49381632e-03f, 3.92418976e-03f,
    2.37137371e-03f, 1.43301257e-03f, 8.65964323e-04f, 5.23299115e-04f,
    3.16227766e-04f, 1.91095297e-04f, 1.15478198e-04f, 6.97830585e-05f,
    4.21696503e-05f, 2.54829675e-05f, 1.53992653e-05f, 9.30572041e-06f,
    5.62341325e-06f, 3.39820833e-06f, 2.05352503e-06f, 1.24093776e-06f,
    7.49894209e-07f, 4.53158364e-07f, 2.73841963e-07f, 1.65481710e-07f,
};

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) v += __shfl_xor_sync(FULL_MASK, v, d);
  return v;
}

__device__ __forceinline__ float bsum256(float v, float* sm) {
  v = wsum(v);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float tot = 0.f;
  if (warp == 0) {
    tot = (lane < 8) ? sm[lane] : 0.f;
#pragma unroll
    for (int d = 4; d >= 1; d >>= 1) tot += __shfl_xor_sync(FULL_MASK, tot, d);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  return sm[0];
}

__device__ __forceinline__ float sigmoid_f(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// Bit-exact branchless NVFP4 E2M1 + UE4M3FN block-16 decode on Volta sm_70:
//   E2M1 nibble u -> FP16 bit pattern (((u & 8) << 12) | ((u & 7) << 9)) == E2M1(u) * 2^-14 exactly!
//   UE4M3FN byte b -> FP16 bit pattern ((b & 0x7F) << 7) == E4M3(b) * 2^-8 exactly (normals + subnormals)!
//   Combined factor 2^14 * 2^8 = 4194304.0f -> 1 FMA recovers E2M1 * E4M3 * gscale to full FP32 precision.
__device__ __forceinline__ float nvfp4_block_scale_eff(uint8_t sc_byte, float gscale, bool gscale_is_inv) {
  const uint32_t u = (uint32_t)(sc_byte & 0x7Fu);
  const uint32_t cl = (u == 0x7Fu) ? 0x7Eu : u;
  const uint16_t sh = (uint16_t)(cl << 7);
  const float e4m3_x_2m8 = __half2float(__ushort_as_half(sh));
  const float gs = gscale_is_inv ? (gscale > 0.f ? (1.0f / gscale) : 0.f) : gscale;
  return e4m3_x_2m8 * (gs * 4194304.0f);
}

__device__ __forceinline__ float2 nvfp4_byte_to_f2(uint32_t byte_val, float sc_eff) {
  const uint32_t lo = byte_val & 0x0Fu;
  const uint32_t hi = (byte_val >> 4) & 0x0Fu;
  const uint32_t h0 = ((lo & 8u) << 12) | ((lo & 7u) << 9);
  const uint32_t h1 = ((hi & 8u) << 12) | ((hi & 7u) << 9);
  const uint32_t packed = h0 | (h1 << 16);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&packed));
  return make_float2(f.x * sc_eff, f.y * sc_eff);
}

__device__ __forceinline__ void dequant_nvfp4_block16_to_h2(
    const uint8_t* __restrict__ row_ptr,
    int blk16,
    float gscale,
    bool gscale_is_inv,
    __half* __restrict__ dst16) {
  const uint2 raw = *reinterpret_cast<const uint2*>(row_ptr + blk16 * 8);
  const uint8_t sc_byte = row_ptr[128 + blk16];
  const float sc_eff = nvfp4_block_scale_eff(sc_byte, gscale, gscale_is_inv);
  __half2* out2 = reinterpret_cast<__half2*>(dst16);
  const uint32_t w0 = raw.x;
  const uint32_t w1 = raw.y;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 f0 = nvfp4_byte_to_f2((w0 >> (8 * i)) & 0xFFu, sc_eff);
    out2[i] = __floats2half2_rn(f0.x, f0.y);
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 f1 = nvfp4_byte_to_f2((w1 >> (8 * i)) & 0xFFu, sc_eff);
    out2[4 + i] = __floats2half2_rn(f1.x, f1.y);
  }
}

// =================================================================================================
// 1. q4s_dfly2_extract_inputs: gather anchor_tok, ctx_len, ctx_len_8, anchor_pos, prev_hidden,
//    req_slots, and last_tok_idx on GPU (supports both [M, 2048] post-HC and [M, 8192] pre-HC!).
// =================================================================================================
template <bool POS64, bool LS64, bool NP64, bool CONTRACT_HC>
__global__ void __launch_bounds__(256)
k_extract_inputs(
    const int* __restrict__ qsl,
    const int* __restrict__ seq_lens,
    const int* __restrict__ idx_map,
    const void* __restrict__ positions,
    int pos_stride,
    const __half* __restrict__ last_hidden,
    const int* __restrict__ num_sampled,
    const int* __restrict__ num_rejected,
    const void* __restrict__ last_sampled,
    const void* __restrict__ next_prefill,
    int* __restrict__ out_anchor_tok,
    int* __restrict__ out_ctx_len,
    int* __restrict__ out_ctx_len_8,
    int* __restrict__ out_anchor_pos,
    __half* __restrict__ out_prev_hidden,
    int* __restrict__ out_req_slots,
    int* __restrict__ out_last_tok_idx,
    int num_reqs,
    int B_pad,
    int max_model_len) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  if (b >= B_pad) return;

  __shared__ int s_last_idx;
  if (tid == 0) {
    if (b < num_reqs) {
      const int rslot = idx_map[b];
      const int q0 = qsl[b];
      const int q1 = qsl[b + 1];
      const int rej = num_rejected[b];
      const int last_idx = max(q0, q1 - 1 - rej);
      const int clen = max(0, seq_lens[b] - rej);
      const int pos_last = POS64
          ? (int)reinterpret_cast<const int64_t*>(positions)[(int64_t)last_idx * pos_stride]
          : reinterpret_cast<const int32_t*>(positions)[(int64_t)last_idx * pos_stride];
      int apos = pos_last + 1;
      if (apos < 0) apos = 0;
      if (apos >= max_model_len) apos = max_model_len - 1;
      int tok;
      if (num_sampled[b] > 0) {
        tok = LS64 ? (int)reinterpret_cast<const int64_t*>(last_sampled)[rslot]
                   : reinterpret_cast<const int32_t*>(last_sampled)[rslot];
      } else {
        tok = NP64 ? (int)reinterpret_cast<const int64_t*>(next_prefill)[rslot]
                   : reinterpret_cast<const int32_t*>(next_prefill)[rslot];
      }
      out_anchor_tok[b] = tok;
      out_ctx_len[b] = clen;
#pragma unroll
      for (int s = 0; s < BLK; s++) out_ctx_len_8[b * BLK + s] = clen;
      out_anchor_pos[b] = apos;
      out_req_slots[b] = rslot;
      out_last_tok_idx[b] = last_idx;
      s_last_idx = last_idx;
    } else {
      out_anchor_tok[b] = 0;
      out_ctx_len[b] = 0;
#pragma unroll
      for (int s = 0; s < BLK; s++) out_ctx_len_8[b * BLK + s] = 0;
      out_anchor_pos[b] = 0;
      out_req_slots[b] = -1;
      out_last_tok_idx[b] = -1;
      s_last_idx = -1;
    }
  }
  __syncthreads();

  const int lidx = s_last_idx;
  uint4* dst = reinterpret_cast<uint4*>(out_prev_hidden + (int64_t)b * H_DIM);
  // 256 threads x 8 halves (1 uint4) = 2048 halves in a single coalesced transaction!
  if (lidx >= 0) {
    if constexpr (!CONTRACT_HC) {
      const uint4* src = reinterpret_cast<const uint4*>(last_hidden + (int64_t)lidx * H_DIM);
      dst[tid] = src[tid];
    } else {
      // Fallback contraction of 4 widened HC streams [M, 8192] -> [M, 2048] stream mean
      const uint4* src = reinterpret_cast<const uint4*>(last_hidden + (int64_t)lidx * (4 * H_DIM));
      float acc[8];
      q4sdp::dp_unpack8(src[tid], acc);
#pragma unroll
      for (int st = 1; st < 4; st++) {
        float tmp[8];
        q4sdp::dp_unpack8(src[st * (H_DIM / 8) + tid], tmp);
#pragma unroll
        for (int e = 0; e < 8; e++) acc[e] += tmp[e];
      }
#pragma unroll
      for (int e = 0; e < 8; e++) acc[e] *= 0.25f;
      dst[tid] = q4sdp::dp_pack8(acc);
    }
  } else {
    dst[tid] = make_uint4(0u, 0u, 0u, 0u);
  }
}

// =================================================================================================
// 2. q4s_dfly2_stage_a_prep:
//    - TP4 mode (eh_dim == 1024): rank-local slice of [enorm(e0), hnorm(prev_hidden)] -> [B, 1024]
//    - TP1 mode (eh_dim == 4096): full [enorm(e0), hnorm(prev_hidden)] -> [B, 4096]
// =================================================================================================
__global__ void __launch_bounds__(256)
k_stage_a_prep_tp4(
    const __half* __restrict__ prev_hidden,
    const __half* __restrict__ e0,
    const __half* __restrict__ hnorm_w,
    const __half* __restrict__ enorm_w,
    __half* __restrict__ eh_in_local,
    int tp_rank,
    float eps) {
  __shared__ float sm[8];
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const bool use_e = (tp_rank < 2);
  const int col_off = (tp_rank & 1) * H_HALF;
  const __half* x = (use_e ? e0 : prev_hidden) + (int64_t)b * H_DIM;
  const __half* w = use_e ? enorm_w : hnorm_w;

  const uint4 xv = *reinterpret_cast<const uint4*>(x + tid * 8);
  float xf[8];
  q4sdp::dp_unpack8(xv, xf);
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(xf[e], xf[e], ss);
  const float inv = rsqrtf(bsum256(ss, sm) * (1.0f / (float)H_DIM) + eps);

  // Only the 128 threads whose 8-half chunk lies in [col_off, col_off + 1024) write out
  const int col = tid * 8;
  if (col >= col_off && col < col_off + H_HALF) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + col));
    float wf[8], ov[8];
    q4sdp::dp_unpack8(wv, wf);
#pragma unroll
    for (int e = 0; e < 8; e++) ov[e] = xf[e] * inv * (1.0f + wf[e]);
    *reinterpret_cast<uint4*>(eh_in_local + (int64_t)b * H_HALF + (col - col_off)) = q4sdp::dp_pack8(ov);
  }
}

__global__ void __launch_bounds__(256)
k_stage_a_prep_tp1(
    const __half* __restrict__ prev_hidden,
    const __half* __restrict__ e0,
    const __half* __restrict__ hnorm_w,
    const __half* __restrict__ enorm_w,
    __half* __restrict__ eh_in_full,
    float eps) {
  __shared__ float sm[8];
  const int b = blockIdx.x;
  const int is_h = blockIdx.y;  // 0 = enorm(e0) -> [0:2048], 1 = hnorm(prev_hidden) -> [2048:4096]
  const int tid = threadIdx.x;
  const __half* x = (is_h ? prev_hidden : e0) + (int64_t)b * H_DIM;
  const __half* w = is_h ? hnorm_w : enorm_w;

  const uint4 xv = *reinterpret_cast<const uint4*>(x + tid * 8);
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + tid * 8));
  float xf[8], wf[8], ov[8];
  q4sdp::dp_unpack8(xv, xf);
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(xf[e], xf[e], ss);
  const float inv = rsqrtf(bsum256(ss, sm) * (1.0f / (float)H_DIM) + eps);
  q4sdp::dp_unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = xf[e] * inv * (1.0f + wf[e]);
  *reinterpret_cast<uint4*>(eh_in_full + (int64_t)b * (2 * H_DIM) + (is_h ? H_DIM : 0) + tid * 8) = q4sdp::dp_pack8(ov);
}

// =================================================================================================
// 3. q4s_dfly2_stage_a_fuse_norm: build h_block [B*8, 2048] + res_f32 [B*8, 2048] + ln0(h_block)
//    Slot 0 = add_anchor_res * anchor_emb + eh_out * gate_w (rounded to FP16 intermediate)
//    Slots 1..7 = mask_embedding.
// =================================================================================================
__global__ void __launch_bounds__(256)
k_stage_a_fuse_norm(
    const __half* __restrict__ anchor_emb,
    const __half* __restrict__ eh_out,
    const __half* __restrict__ gate_w,
    const __half* __restrict__ mask_emb,
    const __half* __restrict__ ln0_w,
    __half* __restrict__ h_block,
    float* __restrict__ res_f32,
    __half* __restrict__ x_norm,
    float add_anchor_res,
    float eps) {
  __shared__ float sm[8];
  const int row = blockIdx.x;  // b * 8 + s
  const int b = row / BLK;
  const int s = row % BLK;
  const int tid = threadIdx.x;
  const int col = tid * 8;

  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(ln0_w + col));
  uint4 hv;
  float f[8];
  if (s == 0) {
    const uint4 aev = *reinterpret_cast<const uint4*>(anchor_emb + (int64_t)b * H_DIM + col);
    const uint4 ehv = *reinterpret_cast<const uint4*>(eh_out + (int64_t)b * H_DIM + col);
    const uint4 gwv = __ldg(reinterpret_cast<const uint4*>(gate_w + col));
    float ae[8], eh[8], gw[8], raw[8];
    q4sdp::dp_unpack8(aev, ae);
    q4sdp::dp_unpack8(ehv, eh);
    q4sdp::dp_unpack8(gwv, gw);
#pragma unroll
    for (int e = 0; e < 8; e++) raw[e] = fmaf(eh[e], gw[e], add_anchor_res * ae[e]);
    hv = q4sdp::dp_pack8(raw);
    q4sdp::dp_unpack8(hv, f);
  } else {
    hv = __ldg(reinterpret_cast<const uint4*>(mask_emb + col));
    q4sdp::dp_unpack8(hv, f);
  }

  *reinterpret_cast<uint4*>(h_block + (int64_t)row * H_DIM + col) = hv;
  float4* ro = reinterpret_cast<float4*>(res_f32 + (int64_t)row * H_DIM + col);
  ro[0] = make_float4(f[0], f[1], f[2], f[3]);
  ro[1] = make_float4(f[4], f[5], f[6], f[7]);

  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(f[e], f[e], ss);
  const float inv = rsqrtf(bsum256(ss, sm) * (1.0f / (float)H_DIM) + eps);

  float wf[8], ov[8];
  q4sdp::dp_unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = f[e] * inv * (1.0f + wf[e]);
  *reinterpret_cast<uint4*>(x_norm + (int64_t)row * H_DIM + col) = q4sdp::dp_pack8(ov);
}

// =================================================================================================
// 4. q4s_dfly2_stage_b_qk_prep: split qkv -> q_out [B*8, 4, 256], k_blk [B, 8, 256], v_blk [B, 8, 256]
//    Supports GATED_Q=true  (qkv [B*8, 2560]: 4 x [q(256), gate(256)] + k(256) + v(256))
//         and GATED_Q=false (qkv [B*8, 1536]: 4 x q(256) + k(256) + v(256)).
//    Applies zero-centered Gemma q_norm/k_norm + partial NeoX RoPE (0:64, theta=1e7) at anchor_pos[b] + s.
// =================================================================================================
template <bool GATED_Q>
__global__ void __launch_bounds__(160)
k_stage_b_qk_prep(
    const __half* __restrict__ qkv,
    const int* __restrict__ anchor_pos,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    __half* __restrict__ q_out,
    __half* __restrict__ k_blk,
    __half* __restrict__ v_blk,
    int qkv_stride,
    float eps) {
  // 5 warps per token row: warps 0..3 = 4 Q heads, warp 4 = K + V head
  const int row = blockIdx.x;  // b * 8 + s
  const int b = row / BLK;
  const int s = row % BLK;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float pos = (float)(anchor_pos[b] + s);
  const __half* row_ptr = qkv + (int64_t)row * qkv_stride;

  if (warp < NQ) {
    const int q_off = GATED_Q ? (warp * 512) : (warp * 256);
    const __half* src = row_ptr + q_off;
    __half* dst = q_out + ((int64_t)row * NQ + warp) * HD;

    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      v[k] = __half2float(src[d]);
      ss = fmaf(v[k], v[k], ss);
    }
    const float inv = rsqrtf(wsum(ss) * (1.0f / (float)HD) + eps);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      v[k] = v[k] * inv * (1.0f + __half2float(q_norm_w[d]));
    }
    float sn, cs;
    sincosf(pos * D_INV_FREQ[lane], &sn, &cs);
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[1] * cs + v[0] * sn;
    v[0] = r0;
    v[1] = r1;
#pragma unroll
    for (int k = 0; k < 8; k++) dst[k * 32 + lane] = __float2half_rn(v[k]);
  } else {
    constexpr int K_OFF = GATED_Q ? (NQ * 512) : (NQ * 256);
    const __half* ksrc = row_ptr + K_OFF;
    const __half* vsrc = row_ptr + K_OFF + HD;
    __half* kdst = k_blk + (int64_t)row * HD;
    __half* vdst = v_blk + (int64_t)row * HD;

    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      v[k] = __half2float(ksrc[d]);
      ss = fmaf(v[k], v[k], ss);
    }
    const float inv = rsqrtf(wsum(ss) * (1.0f / (float)HD) + eps);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      v[k] = v[k] * inv * (1.0f + __half2float(k_norm_w[d]));
    }
    float sn, cs;
    sincosf(pos * D_INV_FREQ[lane], &sn, &cs);
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[1] * cs + v[0] * sn;
    v[0] = r0;
    v[1] = r1;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      kdst[d] = __float2half_rn(v[k]);
      vdst[d] = vsrc[d];
    }
  }
}

// =================================================================================================
// 5. FUSED STAGE B NVFP4 QSA CONTEXT + INTRA-BLOCK ATTENTION (ZERO-SPILL, CUDA-GRAPH SAFE)
//    Kernel 5a: k_stage_b_ctx_nvfp4_splitk
//      Grid: (B, 2, num_splits), Block: 256 (8 warps = 8 block slots; blockIdx.y picks 2 Q heads).
//      Reads up to `topk_width` (~2,051) NVFP4 KV entries from target QSA layer L:
//        kv_nvfp4  [num_blocks, 2, block_size, 144] uint8
//        kv_gscale [num_blocks, block_size, 2]      fp32
//      Cooperatively dequantizes 16 NVFP4 tokens/tile (1 thread per (token, 16-elem block)) into
//      16 KB SMEM, performs tile-batched online softmax across all 8 slots x 2 heads -> partial_o/lse.
//    Kernel 5b: k_stage_b_merge_splits_intra
//      Grid: (B, NQ), Block: 256 (8 warps = 8 block slots).
//      Merges all `num_splits` context partials + exact 8x8 (bidirectional or causal) FP16 intra-block
//      attention + optional fused sigmoid(gate) -> out [B*8, 4 * 256].
// =================================================================================================
__global__ void __launch_bounds__(256, 3)
k_stage_b_ctx_nvfp4_splitk(
    const __half* __restrict__ q_in,          // [B*8, 4, 256] fp16
    const uint8_t* __restrict__ kv_nvfp4,     // [gpu_blocks, 2, block_size, 144] uint8
    const float* __restrict__ kv_gscale,      // [gpu_blocks, block_size, 2] fp32
    int64_t gpu_blk_kv_stride,
    int64_t gpu_blk_gs_stride,
    const int* __restrict__ phys_to_gpu,      // optional [num_phys_blocks] int32 (Pool Mode)
    const uint8_t* __restrict__ host_nvfp4,   // optional [num_phys_blocks, 2, block_size, 144] uint8 (Pool Mode)
    const float* __restrict__ host_gscale,    // optional [num_phys_blocks, block_size, 2] fp32 (Pool Mode)
    const int* __restrict__ block_table,      // [>=B, max_blocks_per_seq] int32
    const int* __restrict__ topk_indices,     // [num_topk_rows, topk_width] int32
    const int* __restrict__ topk_row_idx,     // optional [B] int32 (nullptr -> row = b)
    const int* __restrict__ ctx_len,          // [B] int32
    float* __restrict__ partial_o,            // [B * num_splits, 8, 4, 256] fp32
    float* __restrict__ partial_lse,          // [B * num_splits, 8, 4] fp32 (base-e)
    int bt_stride,
    int topk_stride,
    int num_topk_rows,
    int topk_width,
    int block_size,
    int num_gpu_blocks,
    int num_phys_blocks,
    int num_splits,
    float scale,
    bool gscale_is_inv) {
  __shared__ __align__(16) __half s_k[16][HD];
  __shared__ __align__(16) __half s_v[16][HD];
  __shared__ int s_pblk[16];     // >=0: valid block index (in kv_nvfp4 if s_host==0 else host_nvfp4); <0: invalid
  __shared__ int s_poff[16];
  __shared__ uint8_t s_host[16]; // 0 = GPU HBM kv_nvfp4, 1 = zero-copy host_nvfp4
  __shared__ float s_kgs[16];
  __shared__ float s_vgs[16];
  __shared__ float s_sc[8][2][16];  // 1 KB: tile scores / softmax weights

  const int b = blockIdx.x;
  const int hg = blockIdx.y;        // 0 -> heads (0, 1); 1 -> heads (2, 3)
  const int sp = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;        // slot s in 0..7
  const int lane = tid & 31;
  const int h0 = hg * 2;
  const int h1 = h0 + 1;

  const int clen = ctx_len[b];
  const bool dense_short = (clen > 0 && clen <= 2048);
  const int eff_w = dense_short ? clen : topk_width;
  const int trow = topk_row_idx ? topk_row_idx[b] : b;
  const int k_start = (eff_w * sp) / num_splits;
  const int k_end = (eff_w * (sp + 1)) / num_splits;

  // Fast exit when context is empty or padding row
  if (clen <= 0 || k_start >= k_end || (!dense_short && (trow < 0 || trow >= num_topk_rows))) {
    const int64_t slot_base = ((int64_t)(b * num_splits + sp) * BLK + warp) * NQ;
    if (lane == 0) {
      partial_lse[slot_base + h0] = -INFINITY;
      partial_lse[slot_base + h1] = -INFINITY;
    }
    float* po0 = partial_o + (slot_base + h0) * HD + lane * 8;
    float* po1 = partial_o + (slot_base + h1) * HD + lane * 8;
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(po0)[0] = z4;
    reinterpret_cast<float4*>(po0)[1] = z4;
    reinterpret_cast<float4*>(po1)[0] = z4;
    reinterpret_cast<float4*>(po1)[1] = z4;
    return;
  }

  // Load 2 query heads for slot `warp` (each lane owns contiguous dims [lane*8 .. lane*8+7])
  const int row = b * BLK + warp;
  const uint4 q0_raw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)row * NQ + h0) * HD + lane * 8);
  const uint4 q1_raw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)row * NQ + h1) * HD + lane * 8);
  float q0[8], q1[8], o0[8], o1[8];
  q4sdp::dp_unpack8(q0_raw, q0);
  q4sdp::dp_unpack8(q1_raw, q1);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    o0[e] = 0.f;
    o1[e] = 0.f;
  }
  float m0 = -INFINITY, l0 = 0.f;
  float m1 = -INFINITY, l1 = 0.f;

  const int* bt_b = block_table + (int64_t)b * bt_stride;
  const int* tk_b = topk_indices + (int64_t)trow * topk_stride;
  const int64_t host_blk_kv_stride = (int64_t)2 * block_size * NVFP4_ROW_BYTES;
  const int64_t kind_stride = (int64_t)block_size * NVFP4_ROW_BYTES;

  for (int k0 = k_start; k0 < k_end; k0 += 16) {
    const int n_tile = min(16, k_end - k0);
    // 1. Resolve 16 logical top-k indices -> physical/GPU (block, off) + gscales
    if (tid < 16) {
      int pblk = -1;
      int poff = 0;
      uint8_t is_host = 0;
      float kgs = 0.f, vgs = 0.f;
      if (tid < n_tile) {
        const int logical_pos = dense_short ? (k0 + tid) : tk_b[k0 + tid];
        if (logical_pos >= 0 && logical_pos < clen) {
          const int lb = logical_pos / block_size;
          if (lb < bt_stride) {
            const int pb = bt_b[lb];
            if (pb >= 0 && pb < num_phys_blocks) {
              poff = logical_pos - lb * block_size;
              if (phys_to_gpu != nullptr) {
                const int gb = phys_to_gpu[pb];
                if (gb >= 0 && gb < num_gpu_blocks) {
                  pblk = gb;
                  const int64_t gs_off = (int64_t)gb * gpu_blk_gs_stride + (int64_t)poff * 2;
                  kgs = kv_gscale[gs_off];
                  vgs = kv_gscale[gs_off + 1];
                } else if (host_nvfp4 != nullptr && host_gscale != nullptr) {
                  pblk = pb;
                  is_host = 1;
                  const int64_t gs_off = ((int64_t)pb * block_size + poff) * 2;
                  kgs = host_gscale[gs_off];
                  vgs = host_gscale[gs_off + 1];
                }
              } else if (pb < num_gpu_blocks) {
                pblk = pb;
                const int64_t gs_off = (int64_t)pb * gpu_blk_gs_stride + (int64_t)poff * 2;
                kgs = kv_gscale[gs_off];
                vgs = kv_gscale[gs_off + 1];
              }
            }
          }
        }
      }
      s_pblk[tid] = pblk;
      s_poff[tid] = poff;
      s_host[tid] = is_host;
      s_kgs[tid] = kgs;
      s_vgs[tid] = vgs;
    }
    __syncthreads();

    // 2. Cooperatively dequantize 16 NVFP4 K+V tokens into SMEM (1 thread per (tk, blk16))
    const int tk_id = tid >> 4;
    const int blk16 = tid & 15;
    const int pblk = s_pblk[tk_id];
    if (pblk >= 0) {
      const int poff = s_poff[tk_id];
      const uint8_t* base = s_host[tk_id] ? host_nvfp4 : kv_nvfp4;
      const int64_t bstride = s_host[tk_id] ? host_blk_kv_stride : gpu_blk_kv_stride;
      const uint8_t* k_row = base + (int64_t)pblk * bstride + (int64_t)poff * NVFP4_ROW_BYTES;
      const uint8_t* v_row = k_row + kind_stride;
      dequant_nvfp4_block16_to_h2(k_row, blk16, s_kgs[tk_id], gscale_is_inv, &s_k[tk_id][blk16 * 16]);
      dequant_nvfp4_block16_to_h2(v_row, blk16, s_vgs[tk_id], gscale_is_inv, &s_v[tk_id][blk16 * 16]);
    }
    __syncthreads();

    // 3. Score all 16 tokens for both heads (each lane owns 8 dims -> 1 uint4 load shared by h0, h1!)
    bool any_valid = false;
    for (int t = 0; t < 16; t++) {
      if (s_pblk[t] >= 0) {
        any_valid = true;
        const uint4 kv = *reinterpret_cast<const uint4*>(&s_k[t][lane * 8]);
        float kf[8];
        q4sdp::dp_unpack8(kv, kf);
        float d0 = 0.f, d1 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          d0 = fmaf(q0[e], kf[e], d0);
          d1 = fmaf(q1[e], kf[e], d1);
        }
        d0 = wsum(d0) * scale;
        d1 = wsum(d1) * scale;
        if (lane == 0) {
          s_sc[warp][0][t] = d0;
          s_sc[warp][1][t] = d1;
        }
      } else if (lane == 0) {
        s_sc[warp][0][t] = -INFINITY;
        s_sc[warp][1][t] = -INFINITY;
      }
    }
    __syncwarp();

    if (any_valid) {
      // 4. Tile-wise online softmax update across 16 tokens (lanes 0..15 in parallel!)
      float sc0 = (lane < 16) ? s_sc[warp][0][lane] : -INFINITY;
      float sc1 = (lane < 16) ? s_sc[warp][1][lane] : -INFINITY;
      float mt0 = sc0, mt1 = sc1;
#pragma unroll
      for (int o = 8; o >= 1; o >>= 1) {
        mt0 = fmaxf(mt0, __shfl_xor_sync(FULL_MASK, mt0, o));
        mt1 = fmaxf(mt1, __shfl_xor_sync(FULL_MASK, mt1, o));
      }
      mt0 = __shfl_sync(FULL_MASK, mt0, 0);
      mt1 = __shfl_sync(FULL_MASK, mt1, 0);

      const float mn0 = fmaxf(m0, mt0);
      const float mn1 = fmaxf(m1, mt1);
      const float alpha0 = (m0 > -1e30f) ? expf(m0 - mn0) : 0.f;
      const float alpha1 = (m1 > -1e30f) ? expf(m1 - mn1) : 0.f;
      const float p0 = (lane < 16 && sc0 > -1e30f) ? expf(sc0 - mn0) : 0.f;
      const float p1 = (lane < 16 && sc1 > -1e30f) ? expf(sc1 - mn1) : 0.f;
      if (lane < 16) {
        s_sc[warp][0][lane] = p0;
        s_sc[warp][1][lane] = p1;
      }
      float lt0 = p0, lt1 = p1;
#pragma unroll
      for (int o = 8; o >= 1; o >>= 1) {
        lt0 += __shfl_xor_sync(FULL_MASK, lt0, o);
        lt1 += __shfl_xor_sync(FULL_MASK, lt1, o);
      }
      lt0 = __shfl_sync(FULL_MASK, lt0, 0);
      lt1 = __shfl_sync(FULL_MASK, lt1, 0);
      __syncwarp();

      m0 = mn0;
      l0 = l0 * alpha0 + lt0;
      m1 = mn1;
      l1 = l1 * alpha1 + lt1;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        o0[e] *= alpha0;
        o1[e] *= alpha1;
      }

      // 5. Accumulate V across valid tokens (1 SMEM uint4 load shared by h0, h1!)
      for (int t = 0; t < 16; t++) {
        if (s_pblk[t] >= 0) {
          const float w0 = s_sc[warp][0][t];
          const float w1 = s_sc[warp][1][t];
          const uint4 vv = *reinterpret_cast<const uint4*>(&s_v[t][lane * 8]);
          float vf[8];
          q4sdp::dp_unpack8(vv, vf);
#pragma unroll
          for (int e = 0; e < 8; e++) {
            o0[e] = fmaf(w0, vf[e], o0[e]);
            o1[e] = fmaf(w1, vf[e], o1[e]);
          }
        }
      }
    }
    __syncthreads();
  }

  // Write normalized split-K partial output and base-e LSE
  const int64_t slot_base = ((int64_t)(b * num_splits + sp) * BLK + warp) * NQ;
  const float inv0 = (l0 > 0.f) ? (1.0f / l0) : 0.f;
  const float inv1 = (l1 > 0.f) ? (1.0f / l1) : 0.f;
  if (lane == 0) {
    partial_lse[slot_base + h0] = (l0 > 0.f) ? (m0 + logf(l0)) : -INFINITY;
    partial_lse[slot_base + h1] = (l1 > 0.f) ? (m1 + logf(l1)) : -INFINITY;
  }
#pragma unroll
  for (int e = 0; e < 8; e++) {
    o0[e] *= inv0;
    o1[e] *= inv1;
  }
  float4* po0 = reinterpret_cast<float4*>(partial_o + (slot_base + h0) * HD + lane * 8);
  float4* po1 = reinterpret_cast<float4*>(partial_o + (slot_base + h1) * HD + lane * 8);
  po0[0] = make_float4(o0[0], o0[1], o0[2], o0[3]);
  po0[1] = make_float4(o0[4], o0[5], o0[6], o0[7]);
  po1[0] = make_float4(o1[0], o1[1], o1[2], o1[3]);
  po1[1] = make_float4(o1[4], o1[5], o1[6], o1[7]);
}

template <bool GATED_Q, bool CAUSAL_INTRA>
__global__ void __launch_bounds__(256)
k_stage_b_merge_splits_intra(
    const float* __restrict__ partial_o,      // [B * num_splits, 8, 4, 256] fp32 (unused if num_splits == 0)
    const float* __restrict__ partial_lse,    // [B * num_splits, 8, 4] fp32 (base-e)
    const __half* __restrict__ q_in,          // [B*8, 4, 256] fp16
    const __half* __restrict__ k_blk,         // [B, 8, 256] fp16
    const __half* __restrict__ v_blk,         // [B, 8, 256] fp16
    const __half* __restrict__ qkv,           // [B*8, qkv_stride] fp16 (gate at h*512+256 when GATED_Q)
    __half* __restrict__ out,                 // [B*8, 4 * 256] fp16
    int qkv_stride,
    int num_splits,
    float scale) {
  // Grid: (B, NQ=4), Block: 256 (8 warps = query slot qi in 0..7)
  __shared__ __align__(16) __half sk[BLK * HD];
  __shared__ __align__(16) __half sv[BLK * HD];

  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int qi = tid >> 5;
  const int lane = tid & 31;
  const int row = b * BLK + qi;

  // Cooperatively stage 8 ephemeral FP16 intra-block K/V tokens (256 threads x 8 halves = 2048 halves!)
  const uint4* kg = reinterpret_cast<const uint4*>(k_blk + (int64_t)b * BLK * HD);
  const uint4* vg = reinterpret_cast<const uint4*>(v_blk + (int64_t)b * BLK * HD);
  reinterpret_cast<uint4*>(sk)[tid] = kg[tid];
  reinterpret_cast<uint4*>(sv)[tid] = vg[tid];
  __syncthreads();

  // Merge context split-K partials in registers (exact FP32 online softmax merge)
  float oc[8];
#pragma unroll
  for (int e = 0; e < 8; e++) oc[e] = 0.f;
  float lse_c = -INFINITY;

  if (num_splits > 0) {
    float m_ctx = -INFINITY;
    float l_ctx = 0.f;
    for (int sp = 0; sp < num_splits; sp++) {
      const int64_t sb = ((int64_t)(b * num_splits + sp) * BLK + qi) * NQ + h;
      const float ls = partial_lse[sb];
      if (ls > -1e30f) {
        const float mn = fmaxf(m_ctx, ls);
        const float a_old = (m_ctx > -1e30f) ? expf(m_ctx - mn) : 0.f;
        const float a_new = expf(ls - mn);
        const float4* p4 = reinterpret_cast<const float4*>(partial_o + sb * HD + lane * 8);
        const float4 v0 = p4[0], v1 = p4[1];
        oc[0] = fmaf(a_new, v0.x, oc[0] * a_old);
        oc[1] = fmaf(a_new, v0.y, oc[1] * a_old);
        oc[2] = fmaf(a_new, v0.z, oc[2] * a_old);
        oc[3] = fmaf(a_new, v0.w, oc[3] * a_old);
        oc[4] = fmaf(a_new, v1.x, oc[4] * a_old);
        oc[5] = fmaf(a_new, v1.y, oc[5] * a_old);
        oc[6] = fmaf(a_new, v1.z, oc[6] * a_old);
        oc[7] = fmaf(a_new, v1.w, oc[7] * a_old);
        l_ctx = l_ctx * a_old + a_new;
        m_ctx = mn;
      }
    }
    if (l_ctx > 0.f) {
      const float inv = 1.0f / l_ctx;
#pragma unroll
      for (int e = 0; e < 8; e++) oc[e] *= inv;
      lse_c = m_ctx + logf(l_ctx);
    }
  }

  // Load query q[row, h, lane*8 .. lane*8+7]
  const uint4 qraw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)row * NQ + h) * HD + lane * 8);
  float qv[8];
  q4sdp::dp_unpack8(qraw, qv);

  // Intra-block 8x8 attention (bidirectional or causal)
  const int n_vis = CAUSAL_INTRA ? (qi + 1) : BLK;
  float sc[BLK];
  float m_blk = -INFINITY;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) {
      const uint4 kj = *reinterpret_cast<const uint4*>(sk + j * HD + lane * 8);
      float kf[8];
      q4sdp::dp_unpack8(kj, kf);
      float dot = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) dot = fmaf(qv[e], kf[e], dot);
      sc[j] = wsum(dot) * scale;
      m_blk = fmaxf(m_blk, sc[j]);
    } else {
      sc[j] = -INFINITY;
    }
  }

  float l_blk = 0.f;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) l_blk += expf(sc[j] - m_blk);
  }
  const float lse_blk = (l_blk > 0.f) ? (m_blk + logf(l_blk)) : -INFINITY;

  const float m_all = fmaxf(lse_c, lse_blk);
  const float w_c = (lse_c > -1e30f) ? expf(lse_c - m_all) : 0.f;
  float w_j[BLK];
  float Z = w_c;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    w_j[j] = (j < n_vis) ? expf(sc[j] - m_all) : 0.f;
    Z += w_j[j];
  }
  const float inv_Z = (Z > 0.f) ? (1.0f / Z) : 0.f;
  const float ac = w_c * inv_Z;
#pragma unroll
  for (int j = 0; j < BLK; j++) w_j[j] *= inv_Z;

  float val[8];
#pragma unroll
  for (int e = 0; e < 8; e++) val[e] = ac * oc[e];
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) {
      const uint4 vj = *reinterpret_cast<const uint4*>(sv + j * HD + lane * 8);
      float vf[8];
      q4sdp::dp_unpack8(vj, vf);
#pragma unroll
      for (int e = 0; e < 8; e++) val[e] = fmaf(w_j[j], vf[e], val[e]);
    }
  }

  if constexpr (GATED_Q) {
    const uint4 gv = *reinterpret_cast<const uint4*>(qkv + (int64_t)row * qkv_stride + h * 512 + 256 + lane * 8);
    float gf[8];
    q4sdp::dp_unpack8(gv, gf);
#pragma unroll
    for (int e = 0; e < 8; e++) val[e] *= sigmoid_f(gf[e]);
  }

  *reinterpret_cast<uint4*>(out + (int64_t)row * (NQ * HD) + h * HD + lane * 8) = q4sdp::dp_pack8(val);
}

// =================================================================================================
// 6. Standalone Stage B intra-block merge (for HostQSAKV fallback when Q4S_NVFP4_KV=0)
//    Supports optional log2->ln LSE conversion (`lse_is_log2=true` for 1Cat's host_qsa_attention!).
// =================================================================================================
template <bool GATED_Q, bool CAUSAL_INTRA>
__global__ void __launch_bounds__(256)
k_stage_b_merge_fallback(
    const __half* __restrict__ o_in,
    const float* __restrict__ lse_ctx,
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_blk,
    const __half* __restrict__ v_blk,
    const __half* __restrict__ qkv,
    __half* __restrict__ out,
    int qkv_stride,
    float scale,
    bool lse_is_log2) {
  __shared__ __align__(16) __half sk[BLK * HD];
  __shared__ __align__(16) __half sv[BLK * HD];

  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int qi = tid >> 5;
  const int lane = tid & 31;
  const int row = b * BLK + qi;

  const uint4* kg = reinterpret_cast<const uint4*>(k_blk + (int64_t)b * BLK * HD);
  const uint4* vg = reinterpret_cast<const uint4*>(v_blk + (int64_t)b * BLK * HD);
  reinterpret_cast<uint4*>(sk)[tid] = kg[tid];
  reinterpret_cast<uint4*>(sv)[tid] = vg[tid];
  __syncthreads();

  const uint4 qraw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)row * NQ + h) * HD + lane * 8);
  float qv[8];
  q4sdp::dp_unpack8(qraw, qv);

  const int n_vis = CAUSAL_INTRA ? (qi + 1) : BLK;
  float sc[BLK];
  float m_blk = -INFINITY;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) {
      const uint4 kj = *reinterpret_cast<const uint4*>(sk + j * HD + lane * 8);
      float kf[8];
      q4sdp::dp_unpack8(kj, kf);
      float dot = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) dot = fmaf(qv[e], kf[e], dot);
      sc[j] = wsum(dot) * scale;
      m_blk = fmaxf(m_blk, sc[j]);
    } else {
      sc[j] = -INFINITY;
    }
  }
  float l_blk = 0.f;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) l_blk += expf(sc[j] - m_blk);
  }
  const float lse_blk = (l_blk > 0.f) ? (m_blk + logf(l_blk)) : -INFINITY;

  float lse_c = lse_ctx[(int64_t)row * NQ + h];
  if (lse_is_log2 && lse_c > -1e30f) lse_c *= LN2_F;

  const float m_all = fmaxf(lse_c, lse_blk);
  const float w_c = (lse_c > -1e30f) ? expf(lse_c - m_all) : 0.f;
  float w_j[BLK];
  float Z = w_c;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    w_j[j] = (j < n_vis) ? expf(sc[j] - m_all) : 0.f;
    Z += w_j[j];
  }
  const float inv_Z = (Z > 0.f) ? (1.0f / Z) : 0.f;
  const float ac = w_c * inv_Z;
#pragma unroll
  for (int j = 0; j < BLK; j++) w_j[j] *= inv_Z;

  const uint4 oraw = *reinterpret_cast<const uint4*>(o_in + ((int64_t)row * NQ + h) * HD + lane * 8);
  float oc[8], val[8];
  q4sdp::dp_unpack8(oraw, oc);
#pragma unroll
  for (int e = 0; e < 8; e++) val[e] = ac * oc[e];
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) {
      const uint4 vj = *reinterpret_cast<const uint4*>(sv + j * HD + lane * 8);
      float vf[8];
      q4sdp::dp_unpack8(vj, vf);
#pragma unroll
      for (int e = 0; e < 8; e++) val[e] = fmaf(w_j[j], vf[e], val[e]);
    }
  }
  if constexpr (GATED_Q) {
    const uint4 gv = *reinterpret_cast<const uint4*>(qkv + (int64_t)row * qkv_stride + h * 512 + 256 + lane * 8);
    float gf[8];
    q4sdp::dp_unpack8(gv, gf);
#pragma unroll
    for (int e = 0; e < 8; e++) val[e] *= sigmoid_f(gf[e]);
  }
  *reinterpret_cast<uint4*>(out + (int64_t)row * (NQ * HD) + h * HD + lane * 8) = q4sdp::dp_pack8(val);
}

// =================================================================================================
// 7. FUSED STAGE C NVFP4 QSA CONTEXT + CAUSAL INTRA-BLOCK + BLOCK_GATE ATTENTION (ZERO-SPILL!)
//    Kernel 7a: k_stage_c_ctx_nvfp4_splitk
//      Grid: (B, num_splits), Block: 256 (8 warps = 4 Q heads x 2 half-tiles [0..7] and [8..15]).
//      Reads target layer L39's QSA-selected NVFP4 KV slice (<= 2,051 entries).
//    Kernel 7b: k_stage_c_merge_combine
//      Grid: (B,), Block: 128 (4 warps = 4 local Q heads).
//      Merges split-K context partials in registers, computes causal [0..slot] intra-block attention
//      with block_rel_bias + block_sink + tanh(gate_raw + block_gate_bias), writes directly to out_in!
// =================================================================================================
__global__ void __launch_bounds__(256, 4)
k_stage_c_ctx_nvfp4_splitk(
    const __half* __restrict__ q_in,          // [B, 4, 256] fp16
    const uint8_t* __restrict__ kv_nvfp4,     // [gpu_blocks, 2, block_size, 144] uint8
    const float* __restrict__ kv_gscale,      // [gpu_blocks, block_size, 2] fp32
    int64_t gpu_blk_kv_stride,
    int64_t gpu_blk_gs_stride,
    const int* __restrict__ phys_to_gpu,      // optional [num_phys_blocks] int32 (Pool Mode)
    const uint8_t* __restrict__ host_nvfp4,   // optional [num_phys_blocks, 2, block_size, 144] uint8
    const float* __restrict__ host_gscale,    // optional [num_phys_blocks, block_size, 2] fp32
    const int* __restrict__ block_table,      // [>=B, max_blocks_per_seq] int32
    const int* __restrict__ topk_indices,     // [num_topk_rows, topk_width] int32
    const int* __restrict__ topk_row_idx,     // optional [B] int32 (nullptr -> row = b)
    const int* __restrict__ ctx_len,          // [B] int32
    float* __restrict__ partial_o,            // [B * num_splits, 4, 256] fp32
    float* __restrict__ partial_lse,          // [B * num_splits, 4] fp32 (base-e)
    int bt_stride,
    int topk_stride,
    int num_topk_rows,
    int topk_width,
    int block_size,
    int num_gpu_blocks,
    int num_phys_blocks,
    int num_splits,
    float scale,
    bool gscale_is_inv) {
  __shared__ __align__(16) __half s_k[16][HD];
  __shared__ __align__(16) __half s_v[16][HD];
  __shared__ int s_pblk[16];
  __shared__ int s_poff[16];
  __shared__ uint8_t s_host[16];
  __shared__ float s_kgs[16];
  __shared__ float s_vgs[16];
  __shared__ float s_sc[8][8];      // 256 B: 8 scores per warp (half-tile)
  __shared__ float s_hi_o[4][HD];   // 4 KB: upper half-tile warps 4..7 partial O
  __shared__ float s_hi_m[4];
  __shared__ float s_hi_l[4];

  const int b = blockIdx.x;
  const int sp = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;        // 0..3 -> heads 0..3, half 0 (t=0..7); 4..7 -> heads 0..3, half 1 (t=8..15)
  const int lane = tid & 31;
  const int h = warp & 3;
  const int half_id = warp >> 2;    // 0 or 1

  const int clen = ctx_len[b];
  const bool dense_short = (clen > 0 && clen <= 2048);
  const int eff_w = dense_short ? clen : topk_width;
  const int trow = topk_row_idx ? topk_row_idx[b] : b;
  const int k_start = (eff_w * sp) / num_splits;
  const int k_end = (eff_w * (sp + 1)) / num_splits;

  if (clen <= 0 || k_start >= k_end || (!dense_short && (trow < 0 || trow >= num_topk_rows))) {
    if (half_id == 0) {
      const int64_t sb = (int64_t)(b * num_splits + sp) * NQ + h;
      if (lane == 0) partial_lse[sb] = -INFINITY;
      float4* po = reinterpret_cast<float4*>(partial_o + sb * HD + lane * 8);
      const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
      po[0] = z4;
      po[1] = z4;
    }
    return;
  }

  const uint4 qraw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)b * NQ + h) * HD + lane * 8);
  float qv[8], ov[8];
  q4sdp::dp_unpack8(qraw, qv);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = 0.f;
  float mv = -INFINITY, lv = 0.f;

  const int* bt_b = block_table + (int64_t)b * bt_stride;
  const int* tk_b = topk_indices + (int64_t)trow * topk_stride;
  const int64_t host_blk_kv_stride = (int64_t)2 * block_size * NVFP4_ROW_BYTES;
  const int64_t kind_stride = (int64_t)block_size * NVFP4_ROW_BYTES;
  const int t_base = half_id * 8;

  for (int k0 = k_start; k0 < k_end; k0 += 16) {
    const int n_tile = min(16, k_end - k0);
    if (tid < 16) {
      int pblk = -1;
      int poff = 0;
      uint8_t is_host = 0;
      float kgs = 0.f, vgs = 0.f;
      if (tid < n_tile) {
        const int logical_pos = dense_short ? (k0 + tid) : tk_b[k0 + tid];
        if (logical_pos >= 0 && logical_pos < clen) {
          const int lb = logical_pos / block_size;
          if (lb < bt_stride) {
            const int pb = bt_b[lb];
            if (pb >= 0 && pb < num_phys_blocks) {
              poff = logical_pos - lb * block_size;
              if (phys_to_gpu != nullptr) {
                const int gb = phys_to_gpu[pb];
                if (gb >= 0 && gb < num_gpu_blocks) {
                  pblk = gb;
                  const int64_t gs_off = (int64_t)gb * gpu_blk_gs_stride + (int64_t)poff * 2;
                  kgs = kv_gscale[gs_off];
                  vgs = kv_gscale[gs_off + 1];
                } else if (host_nvfp4 != nullptr && host_gscale != nullptr) {
                  pblk = pb;
                  is_host = 1;
                  const int64_t gs_off = ((int64_t)pb * block_size + poff) * 2;
                  kgs = host_gscale[gs_off];
                  vgs = host_gscale[gs_off + 1];
                }
              } else if (pb < num_gpu_blocks) {
                pblk = pb;
                const int64_t gs_off = (int64_t)pb * gpu_blk_gs_stride + (int64_t)poff * 2;
                kgs = kv_gscale[gs_off];
                vgs = kv_gscale[gs_off + 1];
              }
            }
          }
        }
      }
      s_pblk[tid] = pblk;
      s_poff[tid] = poff;
      s_host[tid] = is_host;
      s_kgs[tid] = kgs;
      s_vgs[tid] = vgs;
    }
    __syncthreads();

    const int tk_id = tid >> 4;
    const int blk16 = tid & 15;
    const int pblk = s_pblk[tk_id];
    if (pblk >= 0) {
      const int poff = s_poff[tk_id];
      const uint8_t* base = s_host[tk_id] ? host_nvfp4 : kv_nvfp4;
      const int64_t bstride = s_host[tk_id] ? host_blk_kv_stride : gpu_blk_kv_stride;
      const uint8_t* k_row = base + (int64_t)pblk * bstride + (int64_t)poff * NVFP4_ROW_BYTES;
      const uint8_t* v_row = k_row + kind_stride;
      dequant_nvfp4_block16_to_h2(k_row, blk16, s_kgs[tk_id], gscale_is_inv, &s_k[tk_id][blk16 * 16]);
      dequant_nvfp4_block16_to_h2(v_row, blk16, s_vgs[tk_id], gscale_is_inv, &s_v[tk_id][blk16 * 16]);
    }
    __syncthreads();

    bool any_valid = false;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int t = t_base + j;
      if (s_pblk[t] >= 0) {
        any_valid = true;
        const uint4 kv = *reinterpret_cast<const uint4*>(&s_k[t][lane * 8]);
        float kf[8];
        q4sdp::dp_unpack8(kv, kf);
        float dot = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) dot = fmaf(qv[e], kf[e], dot);
        dot = wsum(dot) * scale;
        if (lane == 0) s_sc[warp][j] = dot;
      } else if (lane == 0) {
        s_sc[warp][j] = -INFINITY;
      }
    }
    __syncwarp();

    if (any_valid) {
      float sc = (lane < 8) ? s_sc[warp][lane] : -INFINITY;
      float mt = sc;
#pragma unroll
      for (int o = 4; o >= 1; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(FULL_MASK, mt, o));
      mt = __shfl_sync(FULL_MASK, mt, 0);

      const float mn = fmaxf(mv, mt);
      const float alpha = (mv > -1e30f) ? expf(mv - mn) : 0.f;
      const float p = (lane < 8 && sc > -1e30f) ? expf(sc - mn) : 0.f;
      if (lane < 8) s_sc[warp][lane] = p;
      float lt = p;
#pragma unroll
      for (int o = 4; o >= 1; o >>= 1) lt += __shfl_xor_sync(FULL_MASK, lt, o);
      lt = __shfl_sync(FULL_MASK, lt, 0);
      __syncwarp();

      mv = mn;
      lv = lv * alpha + lt;
#pragma unroll
      for (int e = 0; e < 8; e++) ov[e] *= alpha;

#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int t = t_base + j;
        if (s_pblk[t] >= 0) {
          const float w = s_sc[warp][j];
          const uint4 vv = *reinterpret_cast<const uint4*>(&s_v[t][lane * 8]);
          float vf[8];
          q4sdp::dp_unpack8(vv, vf);
#pragma unroll
          for (int e = 0; e < 8; e++) ov[e] = fmaf(w, vf[e], ov[e]);
        }
      }
    }
    __syncthreads();
  }

  // Merge upper half-tile (warps 4..7) into lower half-tile (warps 0..3)
  if (half_id == 1) {
    float4* ho = reinterpret_cast<float4*>(&s_hi_o[h][lane * 8]);
    ho[0] = make_float4(ov[0], ov[1], ov[2], ov[3]);
    ho[1] = make_float4(ov[4], ov[5], ov[6], ov[7]);
    if (lane == 0) {
      s_hi_m[h] = mv;
      s_hi_l[h] = lv;
    }
  }
  __syncthreads();

  if (half_id == 0) {
    const float mh = s_hi_m[h];
    const float lh = s_hi_l[h];
    if (lh > 0.f) {
      const float mn = fmaxf(mv, mh);
      const float a0 = (lv > 0.f) ? expf(mv - mn) : 0.f;
      const float a1 = expf(mh - mn);
      const float4* ho = reinterpret_cast<const float4*>(&s_hi_o[h][lane * 8]);
      const float4 v0 = ho[0], v1 = ho[1];
      ov[0] = fmaf(a1, v0.x, ov[0] * a0);
      ov[1] = fmaf(a1, v0.y, ov[1] * a0);
      ov[2] = fmaf(a1, v0.z, ov[2] * a0);
      ov[3] = fmaf(a1, v0.w, ov[3] * a0);
      ov[4] = fmaf(a1, v1.x, ov[4] * a0);
      ov[5] = fmaf(a1, v1.y, ov[5] * a0);
      ov[6] = fmaf(a1, v1.z, ov[6] * a0);
      ov[7] = fmaf(a1, v1.w, ov[7] * a0);
      lv = lv * a0 + lh * a1;
      mv = mn;
    }
    const int64_t sb = (int64_t)(b * num_splits + sp) * NQ + h;
    const float inv = (lv > 0.f) ? (1.0f / lv) : 0.f;
    if (lane == 0) partial_lse[sb] = (lv > 0.f) ? (mv + logf(lv)) : -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; e++) ov[e] *= inv;
    float4* po = reinterpret_cast<float4*>(partial_o + sb * HD + lane * 8);
    po[0] = make_float4(ov[0], ov[1], ov[2], ov[3]);
    po[1] = make_float4(ov[4], ov[5], ov[6], ov[7]);
  }
}

// =================================================================================================
// 7b. NATIVE GPU-FP16 DEVICE QSA KV SPLIT-K KERNELS (1Cat-vLLM v1.6.0 device QSA KV)
//     Reads v1.6.0's paged GPU FP16 KV cache `[num_blocks, 2, block_size, 1, 256] fp16` directly!
//     Automatically handles both dense short context (`clen <= 2048`) and sparse topk (`clen > 2048`).
// =================================================================================================
__global__ void __launch_bounds__(256, 3)
k_stage_b_ctx_fp16_splitk(
    const __half* __restrict__ q_in,          // [B*8, 4, 256] fp16
    const __half* __restrict__ kv_fp16,       // [num_blocks, 2, block_size, 1, 256] fp16
    const int* __restrict__ block_table,      // [>=B, max_blocks_per_seq] int32
    const int* __restrict__ topk_indices,     // [num_topk_rows, topk_width] int32 (optional when clen<=2048)
    const int* __restrict__ topk_row_idx,     // optional [B] int32
    const int* __restrict__ ctx_len,          // [B] int32
    float* __restrict__ partial_o,            // [B * num_splits, 8, 4, 256] fp32
    float* __restrict__ partial_lse,          // [B * num_splits, 8, 4] fp32 (base-e)
    int bt_stride,
    int topk_stride,
    int num_topk_rows,
    int topk_width,
    int block_size,
    int num_blocks,
    int num_splits,
    float scale) {
  __shared__ __align__(16) __half s_k[16][HD];
  __shared__ __align__(16) __half s_v[16][HD];
  __shared__ int s_pblk[16];
  __shared__ int s_poff[16];
  __shared__ float s_sc[8][2][16];

  const int b = blockIdx.x;
  const int hg = blockIdx.y;
  const int sp = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h0 = hg * 2;
  const int h1 = h0 + 1;

  const int clen = ctx_len[b];
  const bool dense_short = (clen > 0 && clen <= 2048);
  const int eff_w = dense_short ? clen : topk_width;
  const int trow = topk_row_idx ? topk_row_idx[b] : b;
  const int k_start = (eff_w * sp) / num_splits;
  const int k_end = (eff_w * (sp + 1)) / num_splits;

  if (clen <= 0 || k_start >= k_end || (!dense_short && (topk_indices == nullptr || trow < 0 || trow >= num_topk_rows))) {
    const int64_t slot_base = ((int64_t)(b * num_splits + sp) * BLK + warp) * NQ;
    if (lane == 0) {
      partial_lse[slot_base + h0] = -INFINITY;
      partial_lse[slot_base + h1] = -INFINITY;
    }
    float* po0 = partial_o + (slot_base + h0) * HD + lane * 8;
    float* po1 = partial_o + (slot_base + h1) * HD + lane * 8;
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(po0)[0] = z4;
    reinterpret_cast<float4*>(po0)[1] = z4;
    reinterpret_cast<float4*>(po1)[0] = z4;
    reinterpret_cast<float4*>(po1)[1] = z4;
    return;
  }

  const int row = b * BLK + warp;
  const uint4 q0_raw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)row * NQ + h0) * HD + lane * 8);
  const uint4 q1_raw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)row * NQ + h1) * HD + lane * 8);
  float q0[8], q1[8], o0[8], o1[8];
  q4sdp::dp_unpack8(q0_raw, q0);
  q4sdp::dp_unpack8(q1_raw, q1);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    o0[e] = 0.f;
    o1[e] = 0.f;
  }
  float m0 = -INFINITY, l0 = 0.f;
  float m1 = -INFINITY, l1 = 0.f;

  const int* bt_b = block_table + (int64_t)b * bt_stride;
  const int* tk_b = dense_short ? nullptr : (topk_indices + (int64_t)trow * topk_stride);
  const int64_t blk_kv_stride = (int64_t)2 * block_size * HD;
  const int64_t kind_stride = (int64_t)block_size * HD;

  for (int k0 = k_start; k0 < k_end; k0 += 16) {
    const int n_tile = min(16, k_end - k0);
    if (tid < 16) {
      int pblk = -1, poff = 0;
      if (tid < n_tile) {
        const int logical_pos = dense_short ? (k0 + tid) : tk_b[k0 + tid];
        if (logical_pos >= 0 && logical_pos < clen) {
          const int lb = logical_pos / block_size;
          if (lb < bt_stride) {
            const int pb = bt_b[lb];
            if (pb >= 0 && pb < num_blocks) {
              pblk = pb;
              poff = logical_pos - lb * block_size;
            }
          }
        }
      }
      s_pblk[tid] = pblk;
      s_poff[tid] = poff;
    }
    __syncthreads();

    // Cooperatively load 16 FP16 K+V tokens into SMEM (256 threads: 16 tokens x 16 chunks of 16 halves)
    const int tk_id = tid >> 4;
    const int chunk = tid & 15;
    const int pblk = s_pblk[tk_id];
    if (pblk >= 0) {
      const int poff = s_poff[tk_id];
      const __half* k_ptr = kv_fp16 + (int64_t)pblk * blk_kv_stride + (int64_t)poff * HD + chunk * 16;
      const __half* v_ptr = k_ptr + kind_stride;
      const uint4* k4 = reinterpret_cast<const uint4*>(k_ptr);
      const uint4* v4 = reinterpret_cast<const uint4*>(v_ptr);
      uint4* sk4 = reinterpret_cast<uint4*>(&s_k[tk_id][chunk * 16]);
      uint4* sv4 = reinterpret_cast<uint4*>(&s_v[tk_id][chunk * 16]);
      sk4[0] = k4[0]; sk4[1] = k4[1];
      sv4[0] = v4[0]; sv4[1] = v4[1];
    }
    __syncthreads();

    bool any_valid = false;
    for (int t = 0; t < 16; t++) {
      if (s_pblk[t] >= 0) {
        any_valid = true;
        const uint4 kv = *reinterpret_cast<const uint4*>(&s_k[t][lane * 8]);
        float kf[8];
        q4sdp::dp_unpack8(kv, kf);
        float d0 = 0.f, d1 = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          d0 = fmaf(q0[e], kf[e], d0);
          d1 = fmaf(q1[e], kf[e], d1);
        }
        d0 = wsum(d0) * scale;
        d1 = wsum(d1) * scale;
        if (lane == 0) {
          s_sc[warp][0][t] = d0;
          s_sc[warp][1][t] = d1;
        }
      } else if (lane == 0) {
        s_sc[warp][0][t] = -INFINITY;
        s_sc[warp][1][t] = -INFINITY;
      }
    }
    __syncwarp();

    if (any_valid) {
      float sc0 = (lane < 16) ? s_sc[warp][0][lane] : -INFINITY;
      float sc1 = (lane < 16) ? s_sc[warp][1][lane] : -INFINITY;
      float mt0 = sc0, mt1 = sc1;
#pragma unroll
      for (int o = 8; o >= 1; o >>= 1) {
        mt0 = fmaxf(mt0, __shfl_xor_sync(FULL_MASK, mt0, o));
        mt1 = fmaxf(mt1, __shfl_xor_sync(FULL_MASK, mt1, o));
      }
      mt0 = __shfl_sync(FULL_MASK, mt0, 0);
      mt1 = __shfl_sync(FULL_MASK, mt1, 0);
      const float mn0 = fmaxf(m0, mt0);
      const float mn1 = fmaxf(m1, mt1);
      const float alpha0 = (m0 > -1e30f) ? expf(m0 - mn0) : 0.f;
      const float alpha1 = (m1 > -1e30f) ? expf(m1 - mn1) : 0.f;
      const float p0 = (lane < 16 && sc0 > -1e30f) ? expf(sc0 - mn0) : 0.f;
      const float p1 = (lane < 16 && sc1 > -1e30f) ? expf(sc1 - mn1) : 0.f;
      if (lane < 16) {
        s_sc[warp][0][lane] = p0;
        s_sc[warp][1][lane] = p1;
      }
      float lt0 = p0, lt1 = p1;
#pragma unroll
      for (int o = 8; o >= 1; o >>= 1) {
        lt0 += __shfl_xor_sync(FULL_MASK, lt0, o);
        lt1 += __shfl_xor_sync(FULL_MASK, lt1, o);
      }
      lt0 = __shfl_sync(FULL_MASK, lt0, 0);
      lt1 = __shfl_sync(FULL_MASK, lt1, 0);
      __syncwarp();

      m0 = mn0; l0 = l0 * alpha0 + lt0;
      m1 = mn1; l1 = l1 * alpha1 + lt1;
#pragma unroll
      for (int e = 0; e < 8; e++) { o0[e] *= alpha0; o1[e] *= alpha1; }

      for (int t = 0; t < 16; t++) {
        if (s_pblk[t] >= 0) {
          const float w0 = s_sc[warp][0][t];
          const float w1 = s_sc[warp][1][t];
          const uint4 vv = *reinterpret_cast<const uint4*>(&s_v[t][lane * 8]);
          float vf[8];
          q4sdp::dp_unpack8(vv, vf);
#pragma unroll
          for (int e = 0; e < 8; e++) {
            o0[e] = fmaf(w0, vf[e], o0[e]);
            o1[e] = fmaf(w1, vf[e], o1[e]);
          }
        }
      }
    }
    __syncthreads();
  }

  const int64_t slot_base = ((int64_t)(b * num_splits + sp) * BLK + warp) * NQ;
  const float inv0 = (l0 > 0.f) ? (1.0f / l0) : 0.f;
  const float inv1 = (l1 > 0.f) ? (1.0f / l1) : 0.f;
  if (lane == 0) {
    partial_lse[slot_base + h0] = (l0 > 0.f) ? (m0 + logf(l0)) : -INFINITY;
    partial_lse[slot_base + h1] = (l1 > 0.f) ? (m1 + logf(l1)) : -INFINITY;
  }
#pragma unroll
  for (int e = 0; e < 8; e++) { o0[e] *= inv0; o1[e] *= inv1; }
  float4* po0 = reinterpret_cast<float4*>(partial_o + (slot_base + h0) * HD + lane * 8);
  float4* po1 = reinterpret_cast<float4*>(partial_o + (slot_base + h1) * HD + lane * 8);
  po0[0] = make_float4(o0[0], o0[1], o0[2], o0[3]);
  po0[1] = make_float4(o0[4], o0[5], o0[6], o0[7]);
  po1[0] = make_float4(o1[0], o1[1], o1[2], o1[3]);
  po1[1] = make_float4(o1[4], o1[5], o1[6], o1[7]);
}

__global__ void __launch_bounds__(256, 3)
k_stage_c_ctx_fp16_splitk(
    const __half* __restrict__ q_in,          // [B, 4, 256] fp16
    const __half* __restrict__ kv_fp16,       // [num_blocks, 2, block_size, 1, 256] fp16
    const int* __restrict__ block_table,      // [>=B, max_blocks_per_seq] int32
    const int* __restrict__ topk_indices,     // [num_topk_rows, topk_width] int32
    const int* __restrict__ topk_row_idx,     // optional [B] int32
    const int* __restrict__ ctx_len,          // [B] int32
    float* __restrict__ partial_o,            // [B * num_splits, 4, 256] fp32
    float* __restrict__ partial_lse,          // [B * num_splits, 4] fp32
    int bt_stride,
    int topk_stride,
    int num_topk_rows,
    int topk_width,
    int block_size,
    int num_blocks,
    int num_splits,
    float scale) {
  __shared__ __align__(16) __half s_k[16][HD];
  __shared__ __align__(16) __half s_v[16][HD];
  __shared__ int s_pblk[16];
  __shared__ int s_poff[16];
  __shared__ float s_sc[8][8];
  __shared__ float s_hi_o[4][HD];
  __shared__ float s_hi_m[4];
  __shared__ float s_hi_l[4];

  const int b = blockIdx.x;
  const int sp = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int h = warp & 3;
  const int half_id = warp >> 2;

  const int clen = ctx_len[b];
  const bool dense_short = (clen > 0 && clen <= 2048);
  const int eff_w = dense_short ? clen : topk_width;
  const int trow = topk_row_idx ? topk_row_idx[b] : b;
  const int k_start = (eff_w * sp) / num_splits;
  const int k_end = (eff_w * (sp + 1)) / num_splits;

  if (clen <= 0 || k_start >= k_end || (!dense_short && (topk_indices == nullptr || trow < 0 || trow >= num_topk_rows))) {
    if (half_id == 0) {
      const int64_t sb = (int64_t)(b * num_splits + sp) * NQ + h;
      if (lane == 0) partial_lse[sb] = -INFINITY;
      float4* po = reinterpret_cast<float4*>(partial_o + sb * HD + lane * 8);
      const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
      po[0] = z4;
      po[1] = z4;
    }
    return;
  }

  const uint4 qraw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)b * NQ + h) * HD + lane * 8);
  float qv[8], ov[8];
  q4sdp::dp_unpack8(qraw, qv);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = 0.f;
  float mv = -INFINITY, lv = 0.f;

  const int* bt_b = block_table + (int64_t)b * bt_stride;
  const int* tk_b = dense_short ? nullptr : (topk_indices + (int64_t)trow * topk_stride);
  const int64_t blk_kv_stride = (int64_t)2 * block_size * HD;
  const int64_t kind_stride = (int64_t)block_size * HD;
  const int t_base = half_id * 8;

  for (int k0 = k_start; k0 < k_end; k0 += 16) {
    const int n_tile = min(16, k_end - k0);
    if (tid < 16) {
      int pblk = -1, poff = 0;
      if (tid < n_tile) {
        const int logical_pos = dense_short ? (k0 + tid) : tk_b[k0 + tid];
        if (logical_pos >= 0 && logical_pos < clen) {
          const int lb = logical_pos / block_size;
          if (lb < bt_stride) {
            const int pb = bt_b[lb];
            if (pb >= 0 && pb < num_blocks) {
              pblk = pb;
              poff = logical_pos - lb * block_size;
            }
          }
        }
      }
      s_pblk[tid] = pblk;
      s_poff[tid] = poff;
    }
    __syncthreads();

    const int tk_id = tid >> 4;
    const int chunk = tid & 15;
    const int pblk = s_pblk[tk_id];
    if (pblk >= 0) {
      const int poff = s_poff[tk_id];
      const __half* k_ptr = kv_fp16 + (int64_t)pblk * blk_kv_stride + (int64_t)poff * HD + chunk * 16;
      const __half* v_ptr = k_ptr + kind_stride;
      const uint4* k4 = reinterpret_cast<const uint4*>(k_ptr);
      const uint4* v4 = reinterpret_cast<const uint4*>(v_ptr);
      uint4* sk4 = reinterpret_cast<uint4*>(&s_k[tk_id][chunk * 16]);
      uint4* sv4 = reinterpret_cast<uint4*>(&s_v[tk_id][chunk * 16]);
      sk4[0] = k4[0]; sk4[1] = k4[1];
      sv4[0] = v4[0]; sv4[1] = v4[1];
    }
    __syncthreads();

    bool any_valid = false;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int t = t_base + j;
      if (s_pblk[t] >= 0) {
        any_valid = true;
        const uint4 kv = *reinterpret_cast<const uint4*>(&s_k[t][lane * 8]);
        float kf[8];
        q4sdp::dp_unpack8(kv, kf);
        float dot = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) dot = fmaf(qv[e], kf[e], dot);
        dot = wsum(dot) * scale;
        if (lane == 0) s_sc[warp][j] = dot;
      } else if (lane == 0) {
        s_sc[warp][j] = -INFINITY;
      }
    }
    __syncwarp();

    if (any_valid) {
      float sc = (lane < 8) ? s_sc[warp][lane] : -INFINITY;
      float mt = sc;
#pragma unroll
      for (int o = 4; o >= 1; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(FULL_MASK, mt, o));
      mt = __shfl_sync(FULL_MASK, mt, 0);
      const float mn = fmaxf(mv, mt);
      const float alpha = (mv > -1e30f) ? expf(mv - mn) : 0.f;
      const float p = (lane < 8 && sc > -1e30f) ? expf(sc - mn) : 0.f;
      if (lane < 8) s_sc[warp][lane] = p;
      float lt = p;
#pragma unroll
      for (int o = 4; o >= 1; o >>= 1) lt += __shfl_xor_sync(FULL_MASK, lt, o);
      lt = __shfl_sync(FULL_MASK, lt, 0);
      __syncwarp();
      mv = mn;
      lv = lv * alpha + lt;
#pragma unroll
      for (int e = 0; e < 8; e++) ov[e] *= alpha;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int t = t_base + j;
        if (s_pblk[t] >= 0) {
          const float w = s_sc[warp][j];
          const uint4 vv = *reinterpret_cast<const uint4*>(&s_v[t][lane * 8]);
          float vf[8];
          q4sdp::dp_unpack8(vv, vf);
#pragma unroll
          for (int e = 0; e < 8; e++) ov[e] = fmaf(w, vf[e], ov[e]);
        }
      }
    }
    __syncthreads();
  }

  if (half_id == 1) {
    float4* ho = reinterpret_cast<float4*>(&s_hi_o[h][lane * 8]);
    ho[0] = make_float4(ov[0], ov[1], ov[2], ov[3]);
    ho[1] = make_float4(ov[4], ov[5], ov[6], ov[7]);
    if (lane == 0) { s_hi_m[h] = mv; s_hi_l[h] = lv; }
  }
  __syncthreads();

  if (half_id == 0) {
    const float mh = s_hi_m[h];
    const float lh = s_hi_l[h];
    if (lh > 0.f) {
      const float mn = fmaxf(mv, mh);
      const float a0 = (lv > 0.f) ? expf(mv - mn) : 0.f;
      const float a1 = expf(mh - mn);
      const float4* ho = reinterpret_cast<const float4*>(&s_hi_o[h][lane * 8]);
      const float4 v0 = ho[0], v1 = ho[1];
      ov[0] = fmaf(a1, v0.x, ov[0] * a0);
      ov[1] = fmaf(a1, v0.y, ov[1] * a0);
      ov[2] = fmaf(a1, v0.z, ov[2] * a0);
      ov[3] = fmaf(a1, v0.w, ov[3] * a0);
      ov[4] = fmaf(a1, v1.x, ov[4] * a0);
      ov[5] = fmaf(a1, v1.y, ov[5] * a0);
      ov[6] = fmaf(a1, v1.z, ov[6] * a0);
      ov[7] = fmaf(a1, v1.w, ov[7] * a0);
      lv = lv * a0 + lh * a1;
      mv = mn;
    }
    const int64_t sb = (int64_t)(b * num_splits + sp) * NQ + h;
    const float inv = (lv > 0.f) ? (1.0f / lv) : 0.f;
    if (lane == 0) partial_lse[sb] = (lv > 0.f) ? (mv + logf(lv)) : -INFINITY;
#pragma unroll
    for (int e = 0; e < 8; e++) ov[e] *= inv;
    float4* po = reinterpret_cast<float4*>(partial_o + sb * HD + lane * 8);
    po[0] = make_float4(ov[0], ov[1], ov[2], ov[3]);
    po[1] = make_float4(ov[4], ov[5], ov[6], ov[7]);
  }
}

__global__ void __launch_bounds__(128)
k_stage_c_merge_combine(
    const float* __restrict__ partial_o,          // [B * num_splits, 4, 256] fp32 (unused if num_splits == 0)
    const float* __restrict__ partial_lse,        // [B * num_splits, 4] fp32
    const __half* __restrict__ q_in,              // [B, 4, 256] fp16
    const __half* __restrict__ blk_k,             // [B, 8, 256] fp16
    const __half* __restrict__ blk_v,             // [B, 8, 256] fp16
    const __half* __restrict__ gate_raw,          // [B, gate_stride] fp16
    const __half* __restrict__ block_gate_bias,   // [4, bias_stride] fp16
    const __half* __restrict__ block_rel_bias,    // [4, bias_stride] fp16
    const __half* __restrict__ block_sink,        // [4] fp16
    __half* __restrict__ out_in,                  // [B, out_stride] fp16 (attn_out slice)
    int gate_stride,
    int out_stride,
    int slot,
    int bias_stride,
    int num_splits,
    float scale) {
  // Grid: (B,), Block: 128 (4 warps = 4 local Q heads h = 0..3)
  __shared__ __align__(16) __half sk[BLK * HD];
  __shared__ __align__(16) __half sv[BLK * HD];

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int h = tid >> 5;
  const int lane = tid & 31;
  const int n_vis = slot + 1;

  // Stage visible blk_k/v[b, 0..slot, 0..255]
  const uint4* kg = reinterpret_cast<const uint4*>(blk_k + (int64_t)b * BLK * HD);
  const uint4* vg = reinterpret_cast<const uint4*>(blk_v + (int64_t)b * BLK * HD);
  uint4* ks = reinterpret_cast<uint4*>(sk);
  uint4* vs = reinterpret_cast<uint4*>(sv);
  for (int i = tid; i < n_vis * (HD / 8); i += 128) {
    ks[i] = kg[i];
    vs[i] = vg[i];
  }
  __syncthreads();

  // Merge context split-K partials in registers
  float oc[8];
#pragma unroll
  for (int e = 0; e < 8; e++) oc[e] = 0.f;
  if (num_splits > 0) {
    float m_ctx = -INFINITY;
    float l_ctx = 0.f;
    for (int sp = 0; sp < num_splits; sp++) {
      const int64_t sb = (int64_t)(b * num_splits + sp) * NQ + h;
      const float ls = partial_lse[sb];
      if (ls > -1e30f) {
        const float mn = fmaxf(m_ctx, ls);
        const float a_old = (m_ctx > -1e30f) ? expf(m_ctx - mn) : 0.f;
        const float a_new = expf(ls - mn);
        const float4* p4 = reinterpret_cast<const float4*>(partial_o + sb * HD + lane * 8);
        const float4 v0 = p4[0], v1 = p4[1];
        oc[0] = fmaf(a_new, v0.x, oc[0] * a_old);
        oc[1] = fmaf(a_new, v0.y, oc[1] * a_old);
        oc[2] = fmaf(a_new, v0.z, oc[2] * a_old);
        oc[3] = fmaf(a_new, v0.w, oc[3] * a_old);
        oc[4] = fmaf(a_new, v1.x, oc[4] * a_old);
        oc[5] = fmaf(a_new, v1.y, oc[5] * a_old);
        oc[6] = fmaf(a_new, v1.z, oc[6] * a_old);
        oc[7] = fmaf(a_new, v1.w, oc[7] * a_old);
        l_ctx = l_ctx * a_old + a_new;
        m_ctx = mn;
      }
    }
    if (l_ctx > 0.f) {
      const float inv = 1.0f / l_ctx;
#pragma unroll
      for (int e = 0; e < 8; e++) oc[e] *= inv;
    }
  }

  // Causal intra-block [0..slot] attention with block_rel_bias + block_sink
  const uint4 qraw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)b * NQ + h) * HD + lane * 8);
  float qv[8];
  q4sdp::dp_unpack8(qraw, qv);

  const float sink = __half2float(block_sink[h]);
  float sc[BLK];
  float m_all = sink;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) {
      const uint4 kj = *reinterpret_cast<const uint4*>(sk + j * HD + lane * 8);
      float kf[8];
      q4sdp::dp_unpack8(kj, kf);
      float dot = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) dot = fmaf(qv[e], kf[e], dot);
      const float rel = __half2float(block_rel_bias[h * bias_stride + (slot - j)]);
      sc[j] = wsum(dot) * scale + rel;
      m_all = fmaxf(m_all, sc[j]);
    } else {
      sc[j] = -INFINITY;
    }
  }
  float Z = expf(sink - m_all);
  float w_j[BLK];
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    w_j[j] = (j < n_vis) ? expf(sc[j] - m_all) : 0.f;
    Z += w_j[j];
  }
  const float inv_Z = 1.0f / Z;
#pragma unroll
  for (int j = 0; j < BLK; j++) w_j[j] *= inv_Z;

  const float g_val = tanhf(__half2float(gate_raw[(int64_t)b * gate_stride + h]) +
                            __half2float(block_gate_bias[h * bias_stride + slot]));
  float br[8];
#pragma unroll
  for (int e = 0; e < 8; e++) br[e] = 0.f;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) {
      const uint4 vj = *reinterpret_cast<const uint4*>(sv + j * HD + lane * 8);
      float vf[8];
      q4sdp::dp_unpack8(vj, vf);
#pragma unroll
      for (int e = 0; e < 8; e++) br[e] = fmaf(w_j[j], vf[e], br[e]);
    }
  }
  float out_f[8];
#pragma unroll
  for (int e = 0; e < 8; e++) out_f[e] = fmaf(g_val, br[e], oc[e]);
  *reinterpret_cast<uint4*>(out_in + (int64_t)b * out_stride + h * HD + lane * 8) = q4sdp::dp_pack8(out_f);
}

// =================================================================================================
// 8. Standalone Stage C combine (for HostQSAKV fallback when Q4S_NVFP4_KV=0)
// =================================================================================================
__global__ void __launch_bounds__(128)
k_stage_c_combine_fallback(
    const __half* __restrict__ o_in,
    const __half* __restrict__ q_in,
    const __half* __restrict__ blk_k,
    const __half* __restrict__ blk_v,
    const __half* __restrict__ gate_raw,
    const __half* __restrict__ block_gate_bias,
    const __half* __restrict__ block_rel_bias,
    const __half* __restrict__ block_sink,
    __half* __restrict__ out_in,
    int gate_stride,
    int out_stride,
    int slot,
    int bias_stride,
    float scale) {
  __shared__ __align__(16) __half sk[BLK * HD];
  __shared__ __align__(16) __half sv[BLK * HD];

  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int h = tid >> 5;
  const int lane = tid & 31;
  const int n_vis = slot + 1;

  const uint4* kg = reinterpret_cast<const uint4*>(blk_k + (int64_t)b * BLK * HD);
  const uint4* vg = reinterpret_cast<const uint4*>(blk_v + (int64_t)b * BLK * HD);
  uint4* ks = reinterpret_cast<uint4*>(sk);
  uint4* vs = reinterpret_cast<uint4*>(sv);
  for (int i = tid; i < n_vis * (HD / 8); i += 128) {
    ks[i] = kg[i];
    vs[i] = vg[i];
  }
  __syncthreads();

  const uint4 qraw = *reinterpret_cast<const uint4*>(q_in + ((int64_t)b * NQ + h) * HD + lane * 8);
  float qv[8];
  q4sdp::dp_unpack8(qraw, qv);

  const float sink = __half2float(block_sink[h]);
  float sc[BLK];
  float m_all = sink;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) {
      const uint4 kj = *reinterpret_cast<const uint4*>(sk + j * HD + lane * 8);
      float kf[8];
      q4sdp::dp_unpack8(kj, kf);
      float dot = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) dot = fmaf(qv[e], kf[e], dot);
      const float rel = __half2float(block_rel_bias[h * bias_stride + (slot - j)]);
      sc[j] = wsum(dot) * scale + rel;
      m_all = fmaxf(m_all, sc[j]);
    } else {
      sc[j] = -INFINITY;
    }
  }
  float Z = expf(sink - m_all);
  float w_j[BLK];
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    w_j[j] = (j < n_vis) ? expf(sc[j] - m_all) : 0.f;
    Z += w_j[j];
  }
  const float inv_Z = 1.0f / Z;
#pragma unroll
  for (int j = 0; j < BLK; j++) w_j[j] *= inv_Z;

  const float g_val = tanhf(__half2float(gate_raw[(int64_t)b * gate_stride + h]) +
                            __half2float(block_gate_bias[h * bias_stride + slot]));
  const uint4 oraw = *reinterpret_cast<const uint4*>(o_in + ((int64_t)b * NQ + h) * HD + lane * 8);
  float oc[8], br[8];
  q4sdp::dp_unpack8(oraw, oc);
#pragma unroll
  for (int e = 0; e < 8; e++) br[e] = 0.f;
#pragma unroll
  for (int j = 0; j < BLK; j++) {
    if (j < n_vis) {
      const uint4 vj = *reinterpret_cast<const uint4*>(sv + j * HD + lane * 8);
      float vf[8];
      q4sdp::dp_unpack8(vj, vf);
#pragma unroll
      for (int e = 0; e < 8; e++) br[e] = fmaf(w_j[j], vf[e], br[e]);
    }
  }
  float out_f[8];
#pragma unroll
  for (int e = 0; e < 8; e++) out_f[e] = fmaf(g_val, br[e], oc[e]);
  *reinterpret_cast<uint4*>(out_in + (int64_t)b * out_stride + h * HD + lane * 8) = q4sdp::dp_pack8(out_f);
}

// =================================================================================================
// 9. Stage C Init Prep, Slot-0 KV, QK+SiLU, Norm-E, Residual Add, Gemma RMSNorm, Token+Embed Exchange
// =================================================================================================
__global__ void __launch_bounds__(256)
k_stage_c_prep_init(
    const __half* __restrict__ h_bb,
    const __half* __restrict__ e0,
    const __half* __restrict__ h_norm_w,
    const __half* __restrict__ e_norm_w,
    __half* __restrict__ h_norm_all,   // [K_active, B, 2048] slot-major!
    __half* __restrict__ e_norm_c,     // [B, 2048]
    __half* __restrict__ inp0_c,       // [B, 4096]
    int B,
    int K_active,
    float eps) {
  __shared__ float sm[8];
  const int b = blockIdx.x;
  const int by = blockIdx.y;
  const int tid = threadIdx.x;
  const int col = tid * 8;

  const bool is_e = (by == K_active + 1);
  const __half* src = is_e ? (e0 + (int64_t)b * H_DIM) : (h_bb + (int64_t)(b * BLK + by) * H_DIM);
  const __half* w = is_e ? e_norm_w : h_norm_w;

  const uint4 xv = *reinterpret_cast<const uint4*>(src + col);
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + col));
  float xf[8], wf[8], ov[8];
  q4sdp::dp_unpack8(xv, xf);
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(xf[e], xf[e], ss);
  const float inv = rsqrtf(bsum256(ss, sm) * (1.0f / (float)H_DIM) + eps);
  q4sdp::dp_unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = xf[e] * inv * (1.0f + wf[e]);
  const uint4 packed = q4sdp::dp_pack8(ov);

  if (is_e) {
    *reinterpret_cast<uint4*>(e_norm_c + (int64_t)b * H_DIM + col) = packed;
    *reinterpret_cast<uint4*>(inp0_c + (int64_t)b * (2 * H_DIM) + H_DIM + col) = packed;
  } else if (by == 0) {
    *reinterpret_cast<uint4*>(inp0_c + (int64_t)b * (2 * H_DIM) + col) = packed;
  } else {
    *reinterpret_cast<uint4*>(h_norm_all + (int64_t)((by - 1) * B + b) * H_DIM + col) = packed;
  }
}

__global__ void __launch_bounds__(256)
k_stage_c_norm_e(
    const __half* __restrict__ e_prev,
    const __half* __restrict__ e_norm_w,
    __half* __restrict__ e_norm_out,
    float eps) {
  __shared__ float sm[8];
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int col = tid * 8;

  const uint4 xv = *reinterpret_cast<const uint4*>(e_prev + (int64_t)b * H_DIM + col);
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(e_norm_w + col));
  float xf[8], wf[8], ov[8];
  q4sdp::dp_unpack8(xv, xf);
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(xf[e], xf[e], ss);
  const float inv = rsqrtf(bsum256(ss, sm) * (1.0f / (float)H_DIM) + eps);
  q4sdp::dp_unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = xf[e] * inv * (1.0f + wf[e]);
  *reinterpret_cast<uint4*>(e_norm_out + (int64_t)b * H_DIM + col) = q4sdp::dp_pack8(ov);
}

__global__ void __launch_bounds__(32)
k_stage_c_slot0_kv(
    const __half* __restrict__ kv0,
    const int* __restrict__ anchor_pos,
    const __half* __restrict__ k_blk_norm_w,
    __half* __restrict__ blk_k,
    __half* __restrict__ blk_v,
    float eps) {
  const int b = blockIdx.x;
  const int lane = threadIdx.x;
  const float pos = (float)anchor_pos[b];
  const __half* ksrc = kv0 + (int64_t)b * 512;
  const __half* vsrc = ksrc + HD;
  __half* kdst = blk_k + (int64_t)(b * BLK + 0) * HD;
  __half* vdst = blk_v + (int64_t)(b * BLK + 0) * HD;

  float v[8];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const int d = k * 32 + lane;
    v[k] = __half2float(ksrc[d]);
    ss = fmaf(v[k], v[k], ss);
  }
  const float inv = rsqrtf(wsum(ss) * (1.0f / (float)HD) + eps);
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const int d = k * 32 + lane;
    v[k] = v[k] * inv * (1.0f + __half2float(k_blk_norm_w[d]));
  }
  float sn, cs;
  sincosf(pos * D_INV_FREQ[lane], &sn, &cs);
  const float r0 = v[0] * cs - v[1] * sn;
  const float r1 = v[1] * cs + v[0] * sn;
  v[0] = r0;
  v[1] = r1;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const int d = k * 32 + lane;
    kdst[d] = __float2half_rn(v[k]);
    vdst[d] = vsrc[d];
  }
}

// Stage C mega layout (Q4S TP4):
//   [0..511]     hc_gate (512)
//   [512..1023]  hc_up   (512)
//   [1024..2047] hc_q    (4 * 256 = 1024)
//   [2048..2303] hc_k    (256)
//   [2304..2559] hc_v    (256)
//   [2560..2563] block_gate (4, padded to 2624 for W4 64-align)
__global__ void __launch_bounds__(192)
k_stage_c_qk_silu(
    const __half* __restrict__ mega,
    const int* __restrict__ anchor_pos,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_blk_norm_w,
    __half* __restrict__ q_out,
    __half* __restrict__ blk_k,
    __half* __restrict__ blk_v,
    __half* __restrict__ out_in,
    int mega_stride,
    int out_stride,
    int slot,
    float eps) {
  // 6 warps per request b: warps 0..3 = 4 Q heads, warp 4 = K+V block, warp 5 = silu(gate)*up (512 elems)
  const int b = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float pos = (float)(anchor_pos[b] + slot);
  const __half* mrow = mega + (int64_t)b * mega_stride;

  if (warp < NQ) {
    const __half* src = mrow + 1024 + warp * HD;
    __half* dst = q_out + ((int64_t)b * NQ + warp) * HD;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      v[k] = __half2float(src[d]);
      ss = fmaf(v[k], v[k], ss);
    }
    const float inv = rsqrtf(wsum(ss) * (1.0f / (float)HD) + eps);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      v[k] = v[k] * inv * (1.0f + __half2float(q_norm_w[d]));
    }
    float sn, cs;
    sincosf(pos * D_INV_FREQ[lane], &sn, &cs);
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[1] * cs + v[0] * sn;
    v[0] = r0;
    v[1] = r1;
#pragma unroll
    for (int k = 0; k < 8; k++) dst[k * 32 + lane] = __float2half_rn(v[k]);
  } else if (warp == 4) {
    const __half* ksrc = mrow + 2048;
    const __half* vsrc = mrow + 2304;
    __half* kdst = blk_k + (int64_t)(b * BLK + slot) * HD;
    __half* vdst = blk_v + (int64_t)(b * BLK + slot) * HD;
    float v[8];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      v[k] = __half2float(ksrc[d]);
      ss = fmaf(v[k], v[k], ss);
    }
    const float inv = rsqrtf(wsum(ss) * (1.0f / (float)HD) + eps);
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      v[k] = v[k] * inv * (1.0f + __half2float(k_blk_norm_w[d]));
    }
    float sn, cs;
    sincosf(pos * D_INV_FREQ[lane], &sn, &cs);
    const float r0 = v[0] * cs - v[1] * sn;
    const float r1 = v[1] * cs + v[0] * sn;
    v[0] = r0;
    v[1] = r1;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int d = k * 32 + lane;
      kdst[d] = __float2half_rn(v[k]);
      vdst[d] = vsrc[d];
    }
  } else {
    const __half2* g2 = reinterpret_cast<const __half2*>(mrow);
    const __half2* u2 = reinterpret_cast<const __half2*>(mrow + HC_MLP_I);
    __half2* dst2 = reinterpret_cast<__half2*>(out_in + (int64_t)b * out_stride);
    for (int i = lane; i < HC_MLP_I / 2; i += 32) {
      const float2 gf = __half22float2(g2[i]);
      const float2 uf = __half22float2(u2[i]);
      const float y0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
      const float y1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
      dst2[i] = __floats2half2_rn(y0, y1);
    }
  }
}

__global__ void __launch_bounds__(256)
k_add_slot_residual(
    const __half* __restrict__ h_block,
    const __half* __restrict__ delta,
    __half* __restrict__ out,
    int slot) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int col = tid * 8;
  const uint4 hv = *reinterpret_cast<const uint4*>(h_block + (int64_t)(b * BLK + slot) * H_DIM + col);
  const uint4 dv = *reinterpret_cast<const uint4*>(delta + (int64_t)b * H_DIM + col);
  float hf[8], df[8];
  q4sdp::dp_unpack8(hv, hf);
  q4sdp::dp_unpack8(dv, df);
#pragma unroll
  for (int e = 0; e < 8; e++) hf[e] += df[e];
  *reinterpret_cast<uint4*>(out + (int64_t)b * H_DIM + col) = q4sdp::dp_pack8(hf);
}

__global__ void __launch_bounds__(256)
k_gemma_rmsnorm_res(
    const __half* __restrict__ x,
    float* __restrict__ res,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    float eps) {
  __shared__ float sm[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int col = tid * 8;

  const uint4 xv = *reinterpret_cast<const uint4*>(x + (int64_t)row * H_DIM + col);
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + col));
  float4* ro = reinterpret_cast<float4*>(res + (int64_t)row * H_DIM + col);
  const float4 r0 = ro[0], r1 = ro[1];
  float xf[8];
  q4sdp::dp_unpack8(xv, xf);
  float acc[8] = {
      r0.x + xf[0], r0.y + xf[1], r0.z + xf[2], r0.w + xf[3],
      r1.x + xf[4], r1.y + xf[5], r1.z + xf[6], r1.w + xf[7],
  };
  ro[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  ro[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);

  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(acc[e], acc[e], ss);
  const float inv = rsqrtf(bsum256(ss, sm) * (1.0f / (float)H_DIM) + eps);
  float wf[8], ov[8];
  q4sdp::dp_unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = acc[e] * inv * (1.0f + wf[e]);
  *reinterpret_cast<uint4*>(out + (int64_t)row * H_DIM + col) = q4sdp::dp_pack8(ov);
}

// Fused Single-AR Token + Normalized Embedding Producer (DirectPush 1x-payload, Block: 256)
__global__ void __launch_bounds__(256, 4)
k_pick_pack_direct_push(
    const float* __restrict__ pairs,         // [B, 2]
    const __half* __restrict__ emb_w,        // [V_shard, 2048] fp16 (unused when uva_ptr_gpu != nullptr)
    const int64_t* __restrict__ uva_ptr_gpu, // optional [1] GPU UVA pinned-host base ptr
    const __half* __restrict__ hc_enorm_w,   // [2048] fp16
    q4sdp::Tp4DpArgs dp,
    int emb_vstart,
    int emb_vsize,
    float eps) {
  __shared__ float sm[8];
  __shared__ int s_lid;
  __shared__ int s_slot;
  const int b = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0) {
    s_slot = (int)(q4sdp::dp_ld_epoch(dp.state) & 1ull);
    const float val = pairs[(int64_t)b * 2];
    const int gid = (int)lrintf(pairs[(int64_t)b * 2 + 1]);
    const uint32_t vb = __float_as_uint(val);
    const uint32_t tb = (uint32_t)(gid >= 0 ? gid : 0);
    uint4 hdr;
    __half* hp = reinterpret_cast<__half*>(&hdr);
    hp[0] = __float2half_rn((float)(vb & 2047u));
    hp[1] = __float2half_rn((float)((vb >> 11) & 2047u));
    hp[2] = __float2half_rn((float)((vb >> 22) & 1023u));
    hp[3] = __float2half_rn((float)(tb & 2047u));
    hp[4] = __float2half_rn((float)((tb >> 11) & 2047u));
    hp[5] = __float2half_rn(0.f);
    hp[6] = __float2half_rn(0.f);
    hp[7] = __float2half_rn(0.f);
    q4sdp::dp_push_u4(dp, s_slot, (size_t)b * PACK_EMB_STRIDE, hdr);
    int lid = gid - emb_vstart;
    if (lid < 0) lid = 0;
    if (lid >= emb_vsize) lid = emb_vsize - 1;
    s_lid = lid;
  }
  __syncthreads();

  const int sl = s_slot;
  const __half* emb_base = uva_ptr_gpu
      ? reinterpret_cast<const __half*>((uintptr_t)(*uva_ptr_gpu))
      : emb_w;
  const uint4* e4 = reinterpret_cast<const uint4*>(emb_base + (int64_t)s_lid * H_DIM);
  const uint4* w4 = reinterpret_cast<const uint4*>(hc_enorm_w);

  const uint4 ev = e4[tid];
  float f[8];
  q4sdp::dp_unpack8(ev, f);
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(f[e], f[e], ss);
  const float inv = rsqrtf(bsum256(ss, sm) * (1.0f / (float)H_DIM) + eps);

  float wf[8];
  q4sdp::dp_unpack8(__ldg(w4 + tid), wf);
#pragma unroll
  for (int e = 0; e < 8; e++) f[e] = f[e] * inv * (1.0f + wf[e]);
  q4sdp::dp_push_u4(dp, sl, (size_t)b * PACK_EMB_STRIDE + 8 + (size_t)tid * 8, q4sdp::dp_pack8(f));
}

// Non-DirectPush fallback: Single-AR Token + Normalized Embedding Pack/Unpack
__global__ void __launch_bounds__(256)
k_pick_pack_with_embed(
    const float* __restrict__ pairs,
    const __half* __restrict__ emb_w,
    const int64_t* __restrict__ uva_ptr_gpu,
    const __half* __restrict__ hc_enorm_w,
    __half* __restrict__ packed_out,
    int emb_vstart,
    int emb_vsize,
    int rank,
    int B,
    float eps) {
  __shared__ float sm[8];
  __shared__ int s_lid;
  const int r = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  __half* dst = packed_out + ((int64_t)r * B + b) * PACK_EMB_STRIDE;

  if (r != rank) {
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < PACK_EMB_STRIDE / 8; i += 256) dst4[i] = z;
    return;
  }

  if (tid == 0) {
    const float val = pairs[(int64_t)b * 2];
    const int gid = (int)lrintf(pairs[(int64_t)b * 2 + 1]);
    const uint32_t vb = __float_as_uint(val);
    const uint32_t tb = (uint32_t)(gid >= 0 ? gid : 0);
    dst[0] = __float2half_rn((float)(vb & 2047u));
    dst[1] = __float2half_rn((float)((vb >> 11) & 2047u));
    dst[2] = __float2half_rn((float)((vb >> 22) & 1023u));
    dst[3] = __float2half_rn((float)(tb & 2047u));
    dst[4] = __float2half_rn((float)((tb >> 11) & 2047u));
    dst[5] = __float2half_rn(0.f);
    dst[6] = __float2half_rn(0.f);
    dst[7] = __float2half_rn(0.f);
    int lid = gid - emb_vstart;
    if (lid < 0) lid = 0;
    if (lid >= emb_vsize) lid = emb_vsize - 1;
    s_lid = lid;
  }
  __syncthreads();

  const __half* emb_base = uva_ptr_gpu
      ? reinterpret_cast<const __half*>((uintptr_t)(*uva_ptr_gpu))
      : emb_w;
  const uint4 ev = reinterpret_cast<const uint4*>(emb_base + (int64_t)s_lid * H_DIM)[tid];
  float f[8];
  q4sdp::dp_unpack8(ev, f);
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(f[e], f[e], ss);
  const float inv = rsqrtf(bsum256(ss, sm) * (1.0f / (float)H_DIM) + eps);
  float wf[8];
  q4sdp::dp_unpack8(__ldg(reinterpret_cast<const uint4*>(hc_enorm_w) + tid), wf);
#pragma unroll
  for (int e = 0; e < 8; e++) f[e] = f[e] * inv * (1.0f + wf[e]);
  reinterpret_cast<uint4*>(dst + 8)[tid] = q4sdp::dp_pack8(f);
}

__global__ void __launch_bounds__(256)
k_unpack_tok_and_e(
    const __half* __restrict__ packed_in,
    int64_t* __restrict__ draft_tokens,
    __half* __restrict__ e_norm_out,
    int draft_stride,
    int step,
    int B,
    int world) {
  __shared__ int s_best_r;
  const int b = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0) {
    float best_v = -INFINITY;
    int64_t best_t = 0;
    int best_r = 0;
    for (int r = 0; r < world; r++) {
      const __half* p = packed_in + ((int64_t)r * B + b) * PACK_EMB_STRIDE;
      const uint32_t vb = ((uint32_t)__half2int_rn(p[0]))
                        | ((uint32_t)__half2int_rn(p[1]) << 11)
                        | ((uint32_t)__half2int_rn(p[2]) << 22);
      const float v = __uint_as_float(vb);
      const int64_t t = ((int64_t)__half2int_rn(p[3])) | ((int64_t)__half2int_rn(p[4]) << 11);
      if (r == 0 || v > best_v || (v == best_v && t < best_t)) {
        best_v = v;
        best_t = t;
        best_r = r;
      }
    }
    draft_tokens[(int64_t)b * draft_stride + step] = best_t;
    s_best_r = best_r;
  }
  __syncthreads();
  const uint4* src = reinterpret_cast<const uint4*>(
      packed_in + ((int64_t)s_best_r * B + b) * PACK_EMB_STRIDE + 8);
  reinterpret_cast<uint4*>(e_norm_out + (int64_t)b * H_DIM)[tid] = src[tid];
}

// =================================================================================================
// 10. NVFP4 KV quantize helper (for unit tests / standalone verification)
//     Quantizes dense FP16 K/V [N, 256] into NVFP4 [N, 144] uint8 + gscale [N] fp32!
// =================================================================================================
__device__ __forceinline__ uint8_t float_to_e2m1(float x) {
  const uint8_t sign = (x < 0.f) ? 8u : 0u;
  const float a = fabsf(x);
  // Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
  //   0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
  uint8_t mag = 0u;
  if (a >= 5.0f) mag = 7u;
  else if (a >= 3.5f) mag = 6u;
  else if (a >= 2.5f) mag = 5u;
  else if (a >= 1.75f) mag = 4u;
  else if (a >= 1.25f) mag = 3u;
  else if (a >= 0.75f) mag = 2u;
  else if (a >= 0.25f) mag = 1u;
  return sign | mag;
}

__device__ __forceinline__ uint8_t float_to_ue4m3(float x) {
  if (x <= 0.f) return 0u;
  if (x >= 448.f) return 0x7Eu;
  // Convert to FP32 bits: bias 127 -> E4M3 bias 7 (diff = 120)
  const uint32_t bits = __float_as_uint(x);
  const int exp = (int)((bits >> 23) & 0xFFu) - 127;
  const uint32_t mant = bits & 0x7FFFFFu;
  if (exp < -6) {
    // Subnormal: value = m * 2^-9, m in [0..7]
    int m = __float2int_rn(x * 512.0f);
    return (uint8_t)max(0, min(7, m));
  }
  int e4 = exp + 7;
  int m3 = (int)((mant + (1u << 19)) >> 20);
  if (m3 >= 8) {
    m3 = 0;
    e4 += 1;
  }
  if (e4 >= 15 && m3 >= 7) return 0x7Eu;
  return (uint8_t)((e4 << 3) | m3);
}

__global__ void __launch_bounds__(16)
k_quantize_nvfp4_rows(
    const __half* __restrict__ src,     // [N, 256] fp16
    uint8_t* __restrict__ out_nvfp4,    // [N, 144] uint8
    float* __restrict__ out_gscale,     // [N] fp32
    int N) {
  const int row = blockIdx.x;
  const int blk16 = threadIdx.x;        // 0..15 (1 thread per 16-elem block!)
  if (row >= N) return;

  __shared__ float s_bmax[16];
  const __half* rp = src + (int64_t)row * HD + blk16 * 16;
  float v[16];
  float bmax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    v[i] = __half2float(rp[i]);
    bmax = fmaxf(bmax, fabsf(v[i]));
  }
  s_bmax[blk16] = bmax;
  __syncthreads();

  float rmax = s_bmax[0];
#pragma unroll
  for (int i = 1; i < 16; i++) rmax = fmaxf(rmax, s_bmax[i]);

  // Global scale keeps max block scale <= 448.0: gscale = max(rmax / (6 * 448), 1e-12)
  const float gscale = fmaxf(rmax / (6.0f * 448.0f), 1e-12f);
  if (blk16 == 0) out_gscale[row] = gscale;

  const float raw_bscale = bmax / (6.0f * gscale);
  const uint8_t sc_byte = float_to_ue4m3(raw_bscale);
  const float sc_dq = nvfp4_block_scale_eff(sc_byte, gscale, false) * (1.0f / 16384.0f);
  const float inv_sc = (sc_dq > 0.f) ? (1.0f / sc_dq) : 0.f;

  uint8_t* dst = out_nvfp4 + (int64_t)row * NVFP4_ROW_BYTES;
  dst[128 + blk16] = sc_byte;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint8_t lo = float_to_e2m1(v[2 * i] * inv_sc);
    const uint8_t hi = float_to_e2m1(v[2 * i + 1] * inv_sc);
    dst[blk16 * 8 + i] = lo | (hi << 4);
  }
}

static inline int pick_nvfp4_splits(int B, int topk_width, int max_bs, bool is_stage_b) {
  const int cap = is_stage_b ? 32 : 64;
  int s = std::min(cap, std::max(1, max_bs / std::max(1, B)));
  int by_keys = std::max(1, (topk_width + 31) / 32);
  return std::max(1, std::min(s, by_keys));
}

}  // namespace

// =================================================================================================
// Python bindings
// =================================================================================================

void q4s_dfly2_extract_inputs(
    torch::Tensor qsl, torch::Tensor seq_lens, torch::Tensor idx_map, torch::Tensor positions,
    torch::Tensor last_hidden, torch::Tensor num_sampled, torch::Tensor num_rejected,
    torch::Tensor last_sampled, torch::Tensor next_prefill,
    torch::Tensor out_anchor_tok, torch::Tensor out_ctx_len, torch::Tensor out_ctx_len_8,
    torch::Tensor out_anchor_pos, torch::Tensor out_prev_hidden, torch::Tensor out_req_slots,
    torch::Tensor out_last_tok_idx, int64_t num_reqs, int64_t B_pad, int64_t max_model_len) {
  if (B_pad <= 0) return;
  const at::cuda::CUDAGuard guard(last_hidden.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int pos_stride = (positions.dim() == 2) ? (int)positions.stride(1) : (int)positions.stride(0);
  const void* pos_ptr = positions.data_ptr();
  const bool pos64 = (positions.dtype() == torch::kLong);
  const bool ls64 = (last_sampled.dtype() == torch::kLong);
  const bool np64 = (next_prefill.dtype() == torch::kLong);
  const bool contract_hc = (last_hidden.size(1) == 4 * H_DIM);
  TORCH_CHECK(last_hidden.size(1) == H_DIM || contract_hc,
              "q4s_dfly2_extract_inputs: expected hidden dim 2048 or 8192, got ", last_hidden.size(1));
  const void* np_ptr = next_prefill.data_ptr();

#define LAUNCH_Q4S_EX(P64, L64, N64, CHC) \
  k_extract_inputs<P64, L64, N64, CHC><<<(unsigned)B_pad, 256, 0, st>>>( \
      qsl.data_ptr<int>(), seq_lens.data_ptr<int>(), idx_map.data_ptr<int>(), pos_ptr, pos_stride, \
      reinterpret_cast<const __half*>(last_hidden.data_ptr<at::Half>()), num_sampled.data_ptr<int>(), \
      num_rejected.data_ptr<int>(), last_sampled.data_ptr(), np_ptr, out_anchor_tok.data_ptr<int>(), \
      out_ctx_len.data_ptr<int>(), out_ctx_len_8.data_ptr<int>(), out_anchor_pos.data_ptr<int>(), \
      reinterpret_cast<__half*>(out_prev_hidden.data_ptr<at::Half>()), out_req_slots.data_ptr<int>(), \
      out_last_tok_idx.data_ptr<int>(), (int)num_reqs, (int)B_pad, (int)max_model_len)

  const int key = (contract_hc ? 8 : 0) | (pos64 ? 4 : 0) | (ls64 ? 2 : 0) | (np64 ? 1 : 0);
  switch (key) {
    case 0:  LAUNCH_Q4S_EX(false, false, false, false); break;
    case 1:  LAUNCH_Q4S_EX(false, false, true,  false); break;
    case 2:  LAUNCH_Q4S_EX(false, true,  false, false); break;
    case 3:  LAUNCH_Q4S_EX(false, true,  true,  false); break;
    case 4:  LAUNCH_Q4S_EX(true,  false, false, false); break;
    case 5:  LAUNCH_Q4S_EX(true,  false, true,  false); break;
    case 6:  LAUNCH_Q4S_EX(true,  true,  false, false); break;
    case 7:  LAUNCH_Q4S_EX(true,  true,  true,  false); break;
    case 8:  LAUNCH_Q4S_EX(false, false, false, true);  break;
    case 9:  LAUNCH_Q4S_EX(false, false, true,  true);  break;
    case 10: LAUNCH_Q4S_EX(false, true,  false, true);  break;
    case 11: LAUNCH_Q4S_EX(false, true,  true,  true);  break;
    case 12: LAUNCH_Q4S_EX(true,  false, false, true);  break;
    case 13: LAUNCH_Q4S_EX(true,  false, true,  true);  break;
    case 14: LAUNCH_Q4S_EX(true,  true,  false, true);  break;
    case 15: LAUNCH_Q4S_EX(true,  true,  true,  true);  break;
  }
#undef LAUNCH_Q4S_EX
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_extract_inputs failed");
}

void q4s_dfly2_stage_a_prep(
    torch::Tensor prev_hidden, torch::Tensor e0, torch::Tensor hnorm_w, torch::Tensor enorm_w,
    torch::Tensor eh_in_local, int64_t tp_rank, double eps) {
  const int B = (int)prev_hidden.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(prev_hidden.device());
  auto st = at::cuda::getCurrentCUDAStream();
  if (eh_in_local.size(1) == H_HALF) {
    k_stage_a_prep_tp4<<<(unsigned)B, 256, 0, st>>>(
        reinterpret_cast<const __half*>(prev_hidden.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(e0.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(hnorm_w.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(enorm_w.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(eh_in_local.data_ptr<at::Half>()), (int)tp_rank, (float)eps);
  } else {
    TORCH_CHECK(eh_in_local.size(1) == 2 * H_DIM, "stage_a_prep: expected width 1024 (TP4) or 4096 (TP1)");
    k_stage_a_prep_tp1<<<dim3((unsigned)B, 2u), 256, 0, st>>>(
        reinterpret_cast<const __half*>(prev_hidden.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(e0.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(hnorm_w.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(enorm_w.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(eh_in_local.data_ptr<at::Half>()), (float)eps);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_a_prep failed");
}

void q4s_dfly2_stage_a_fuse_norm(
    torch::Tensor anchor_emb, torch::Tensor eh_out, torch::Tensor gate_w,
    torch::Tensor mask_emb, torch::Tensor ln0_w, torch::Tensor h_block,
    torch::Tensor res_f32, torch::Tensor x_norm, double add_anchor_res, double eps) {
  const int N = (int)h_block.size(0);
  if (N <= 0) return;
  const at::cuda::CUDAGuard guard(anchor_emb.device());
  k_stage_a_fuse_norm<<<(unsigned)N, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(anchor_emb.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(eh_out.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(gate_w.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(mask_emb.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(ln0_w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(h_block.data_ptr<at::Half>()),
      res_f32.data_ptr<float>(),
      reinterpret_cast<__half*>(x_norm.data_ptr<at::Half>()),
      (float)add_anchor_res, (float)eps);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_a_fuse_norm failed");
}

void q4s_dfly2_stage_b_qk_prep(
    torch::Tensor qkv, torch::Tensor anchor_pos, torch::Tensor q_norm_w,
    torch::Tensor k_norm_w, torch::Tensor q_out, torch::Tensor k_blk,
    torch::Tensor v_blk, bool gated_q, double eps) {
  const int N = (int)qkv.size(0);
  if (N <= 0) return;
  const at::cuda::CUDAGuard guard(qkv.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int qkv_stride = (int)qkv.stride(0);
  if (gated_q) {
    k_stage_b_qk_prep<true><<<(unsigned)N, 160, 0, st>>>(
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()), anchor_pos.data_ptr<int>(),
        reinterpret_cast<const __half*>(q_norm_w.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_norm_w.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(v_blk.data_ptr<at::Half>()), qkv_stride, (float)eps);
  } else {
    k_stage_b_qk_prep<false><<<(unsigned)N, 160, 0, st>>>(
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()), anchor_pos.data_ptr<int>(),
        reinterpret_cast<const __half*>(q_norm_w.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_norm_w.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(v_blk.data_ptr<at::Half>()), qkv_stride, (float)eps);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_b_qk_prep failed");
}

void q4s_dfly2_stage_b_attn_nvfp4(
    torch::Tensor q_in,              // [B*8, 4, 256] fp16
    torch::Tensor k_blk,             // [B, 8, 256] fp16
    torch::Tensor v_blk,             // [B, 8, 256] fp16
    torch::Tensor qkv,               // [B*8, qkv_stride] fp16 (gate when gated_q)
    torch::Tensor kv_nvfp4,          // [gpu_blocks, 2, block_size, 144] uint8
    torch::Tensor kv_gscale,         // [gpu_blocks, block_size, 2] fp32
    torch::Tensor block_table,       // [>=B, max_blocks_per_seq] int32
    torch::Tensor topk_indices,      // [num_topk_rows, topk_width] int32
    c10::optional<torch::Tensor> topk_row_idx, // optional [B] int32
    torch::Tensor ctx_len,           // [B] int32
    torch::Tensor partial_o,         // flat fp32 workspace >= max_bs * 8 * 4 * 256
    torch::Tensor partial_lse,       // flat fp32 workspace >= max_bs * 8 * 4
    torch::Tensor out,               // [B*8, 1024] fp16
    double scale,
    bool gated_q,
    bool causal_intra,
    bool skip_ctx,
    bool gscale_is_inv,
    c10::optional<torch::Tensor> phys_to_gpu,
    c10::optional<torch::Tensor> host_nvfp4,
    c10::optional<torch::Tensor> host_gscale) {
  const int B = (int)k_blk.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(q_in.device());
  auto st = at::cuda::getCurrentCUDAStream();

  int num_splits = 0;
  if (!skip_ctx && topk_indices.numel() > 0 && kv_nvfp4.numel() > 0) {
    const int num_gpu_blocks = (int)kv_nvfp4.size(0);
    const int block_size = (int)kv_nvfp4.size(2);
    const int topk_width = (int)topk_indices.size(1);
    TORCH_CHECK(kv_nvfp4.size(1) == 2 && kv_nvfp4.size(3) == NVFP4_ROW_BYTES,
                "kv_nvfp4 must be [num_blocks, 2, block_size, 144] uint8");
    const int* p2g_ptr = (phys_to_gpu.has_value() && phys_to_gpu->numel() > 0)
        ? phys_to_gpu->data_ptr<int>()
        : nullptr;
    const uint8_t* hkv_ptr = (host_nvfp4.has_value() && host_nvfp4->numel() > 0)
        ? host_nvfp4->data_ptr<uint8_t>()
        : nullptr;
    const float* hgs_ptr = (host_gscale.has_value() && host_gscale->numel() > 0)
        ? host_gscale->data_ptr<float>()
        : nullptr;
    const int num_phys_blocks = p2g_ptr ? (int)phys_to_gpu->numel() : num_gpu_blocks;
    const int max_bs = (int)(partial_o.numel() / (BLK * NQ * HD));
    TORCH_CHECK(max_bs >= B && partial_lse.numel() >= (int64_t)max_bs * BLK * NQ,
                "stage_b_attn_nvfp4: partial workspace too small for B=", B);
    num_splits = pick_nvfp4_splits(B, topk_width, max_bs, true);
    const int* row_idx_ptr = (topk_row_idx.has_value() && topk_row_idx->numel() >= B)
        ? topk_row_idx->data_ptr<int>()
        : nullptr;
    const int64_t gpu_blk_kv_stride =
        (num_gpu_blocks <= 1) ? ((int64_t)2 * block_size * NVFP4_ROW_BYTES) : kv_nvfp4.stride(0);
    const int64_t gpu_blk_gs_stride =
        (num_gpu_blocks <= 1) ? ((int64_t)block_size * 2) : kv_gscale.stride(0);
    dim3 g_sp((unsigned)B, 2u, (unsigned)num_splits);
    k_stage_b_ctx_nvfp4_splitk<<<g_sp, 256, 0, st>>>(
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        kv_nvfp4.data_ptr<uint8_t>(),
        kv_gscale.data_ptr<float>(),
        gpu_blk_kv_stride,
        gpu_blk_gs_stride,
        p2g_ptr,
        hkv_ptr,
        hgs_ptr,
        block_table.data_ptr<int>(),
        topk_indices.data_ptr<int>(),
        row_idx_ptr,
        ctx_len.data_ptr<int>(),
        partial_o.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        (int)block_table.stride(0),
        (int)topk_indices.stride(0),
        (int)topk_indices.size(0),
        topk_width,
        block_size,
        num_gpu_blocks,
        num_phys_blocks,
        num_splits,
        (float)scale,
        gscale_is_inv);
  }

  const int qkv_stride = (int)qkv.stride(0);
  dim3 g_mg((unsigned)B, (unsigned)NQ);
  if (gated_q && !causal_intra) {
    k_stage_b_merge_splits_intra<true, false><<<g_mg, 256, 0, st>>>(
        partial_o.data_ptr<float>(), partial_lse.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        qkv_stride, num_splits, (float)scale);
  } else if (gated_q && causal_intra) {
    k_stage_b_merge_splits_intra<true, true><<<g_mg, 256, 0, st>>>(
        partial_o.data_ptr<float>(), partial_lse.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        qkv_stride, num_splits, (float)scale);
  } else if (!gated_q && !causal_intra) {
    k_stage_b_merge_splits_intra<false, false><<<g_mg, 256, 0, st>>>(
        partial_o.data_ptr<float>(), partial_lse.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        qkv_stride, num_splits, (float)scale);
  } else {
    k_stage_b_merge_splits_intra<false, true><<<g_mg, 256, 0, st>>>(
        partial_o.data_ptr<float>(), partial_lse.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        qkv_stride, num_splits, (float)scale);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_b_attn_nvfp4 failed");
}

void q4s_dfly2_stage_b_merge(
    torch::Tensor o_in, torch::Tensor lse_ctx, torch::Tensor q_in, torch::Tensor k_blk,
    torch::Tensor v_blk, torch::Tensor qkv, torch::Tensor out, double scale,
    bool gated_q, bool causal_intra, bool lse_is_log2) {
  const int B = (int)k_blk.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(q_in.device());
  auto st = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)B, (unsigned)NQ);
  const int qkv_stride = (int)qkv.stride(0);
  if (gated_q && !causal_intra) {
    k_stage_b_merge_fallback<true, false><<<grid, 256, 0, st>>>(
        reinterpret_cast<const __half*>(o_in.data_ptr<at::Half>()), lse_ctx.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), qkv_stride, (float)scale, lse_is_log2);
  } else if (gated_q && causal_intra) {
    k_stage_b_merge_fallback<true, true><<<grid, 256, 0, st>>>(
        reinterpret_cast<const __half*>(o_in.data_ptr<at::Half>()), lse_ctx.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), qkv_stride, (float)scale, lse_is_log2);
  } else if (!gated_q && !causal_intra) {
    k_stage_b_merge_fallback<false, false><<<grid, 256, 0, st>>>(
        reinterpret_cast<const __half*>(o_in.data_ptr<at::Half>()), lse_ctx.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), qkv_stride, (float)scale, lse_is_log2);
  } else {
    k_stage_b_merge_fallback<false, true><<<grid, 256, 0, st>>>(
        reinterpret_cast<const __half*>(o_in.data_ptr<at::Half>()), lse_ctx.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), qkv_stride, (float)scale, lse_is_log2);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_b_merge failed");
}

void q4s_dfly2_stage_c_attn_nvfp4(
    torch::Tensor q_in,              // [B, 4, 256] fp16
    torch::Tensor blk_k,             // [B, 8, 256] fp16
    torch::Tensor blk_v,             // [B, 8, 256] fp16
    torch::Tensor gate_raw,          // [B, gate_stride] fp16
    torch::Tensor block_gate_bias,   // [4, bias_stride] fp16
    torch::Tensor block_rel_bias,    // [4, bias_stride] fp16
    torch::Tensor block_sink,        // [4] fp16
    torch::Tensor kv_nvfp4,          // [gpu_blocks, 2, block_size, 144] uint8
    torch::Tensor kv_gscale,         // [gpu_blocks, block_size, 2] fp32
    torch::Tensor block_table,       // [>=B, max_blocks_per_seq] int32
    torch::Tensor topk_indices,      // [num_topk_rows, topk_width] int32
    c10::optional<torch::Tensor> topk_row_idx, // optional [B] int32
    torch::Tensor ctx_len,           // [B] int32
    torch::Tensor partial_o,         // flat fp32 workspace >= max_bs * 4 * 256
    torch::Tensor partial_lse,       // flat fp32 workspace >= max_bs * 4
    torch::Tensor out_in,            // [B, out_stride] fp16 (attn_out slice)
    int64_t slot,
    double scale,
    bool skip_ctx,
    bool gscale_is_inv,
    c10::optional<torch::Tensor> phys_to_gpu,
    c10::optional<torch::Tensor> host_nvfp4,
    c10::optional<torch::Tensor> host_gscale) {
  const int B = (int)q_in.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(q_in.device());
  auto st = at::cuda::getCurrentCUDAStream();

  int num_splits = 0;
  if (!skip_ctx && topk_indices.numel() > 0 && kv_nvfp4.numel() > 0) {
    const int num_gpu_blocks = (int)kv_nvfp4.size(0);
    const int block_size = (int)kv_nvfp4.size(2);
    const int topk_width = (int)topk_indices.size(1);
    TORCH_CHECK(kv_nvfp4.size(1) == 2 && kv_nvfp4.size(3) == NVFP4_ROW_BYTES,
                "kv_nvfp4 must be [num_blocks, 2, block_size, 144] uint8");
    const int* p2g_ptr = (phys_to_gpu.has_value() && phys_to_gpu->numel() > 0)
        ? phys_to_gpu->data_ptr<int>()
        : nullptr;
    const uint8_t* hkv_ptr = (host_nvfp4.has_value() && host_nvfp4->numel() > 0)
        ? host_nvfp4->data_ptr<uint8_t>()
        : nullptr;
    const float* hgs_ptr = (host_gscale.has_value() && host_gscale->numel() > 0)
        ? host_gscale->data_ptr<float>()
        : nullptr;
    const int num_phys_blocks = p2g_ptr ? (int)phys_to_gpu->numel() : num_gpu_blocks;
    const int max_bs = (int)(partial_o.numel() / (NQ * HD));
    TORCH_CHECK(max_bs >= B && partial_lse.numel() >= (int64_t)max_bs * NQ,
                "stage_c_attn_nvfp4: partial workspace too small for B=", B);
    num_splits = pick_nvfp4_splits(B, topk_width, max_bs, false);
    const int* row_idx_ptr = (topk_row_idx.has_value() && topk_row_idx->numel() >= B)
        ? topk_row_idx->data_ptr<int>()
        : nullptr;
    const int64_t gpu_blk_kv_stride =
        (num_gpu_blocks <= 1) ? ((int64_t)2 * block_size * NVFP4_ROW_BYTES) : kv_nvfp4.stride(0);
    const int64_t gpu_blk_gs_stride =
        (num_gpu_blocks <= 1) ? ((int64_t)block_size * 2) : kv_gscale.stride(0);
    dim3 g_sp((unsigned)B, (unsigned)num_splits);
    k_stage_c_ctx_nvfp4_splitk<<<g_sp, 256, 0, st>>>(
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        kv_nvfp4.data_ptr<uint8_t>(),
        kv_gscale.data_ptr<float>(),
        gpu_blk_kv_stride,
        gpu_blk_gs_stride,
        p2g_ptr,
        hkv_ptr,
        hgs_ptr,
        block_table.data_ptr<int>(),
        topk_indices.data_ptr<int>(),
        row_idx_ptr,
        ctx_len.data_ptr<int>(),
        partial_o.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        (int)block_table.stride(0),
        (int)topk_indices.stride(0),
        (int)topk_indices.size(0),
        topk_width,
        block_size,
        num_gpu_blocks,
        num_phys_blocks,
        num_splits,
        (float)scale,
        gscale_is_inv);
  }

  k_stage_c_merge_combine<<<(unsigned)B, 128, 0, st>>>(
      partial_o.data_ptr<float>(),
      partial_lse.data_ptr<float>(),
      reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(blk_k.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(blk_v.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(gate_raw.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(block_gate_bias.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(block_rel_bias.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(block_sink.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out_in.data_ptr<at::Half>()),
      (int)gate_raw.stride(0),
      (int)out_in.stride(0),
      (int)slot,
      (int)block_gate_bias.size(1),
      num_splits,
      (float)scale);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_c_attn_nvfp4 failed");
}

void q4s_dfly2_stage_b_attn_fp16(
    torch::Tensor q_in,
    torch::Tensor k_blk,
    torch::Tensor v_blk,
    torch::Tensor qkv,
    torch::Tensor kv_fp16,
    torch::Tensor block_table,
    c10::optional<torch::Tensor> topk_indices,
    c10::optional<torch::Tensor> topk_row_idx,
    torch::Tensor ctx_len,
    torch::Tensor partial_o,
    torch::Tensor partial_lse,
    torch::Tensor out,
    double scale,
    bool gated_q,
    bool causal_intra,
    bool skip_ctx) {
  const int B = (int)k_blk.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(q_in.device());
  auto st = at::cuda::getCurrentCUDAStream();

  int num_splits = 0;
  if (!skip_ctx && kv_fp16.numel() > 0) {
    TORCH_CHECK(kv_fp16.is_contiguous() && kv_fp16.scalar_type() == torch::kHalf && kv_fp16.dim() >= 4
                && kv_fp16.size(1) == 2 && kv_fp16.size(-1) == HD,
                "kv_fp16 must be [num_blocks, 2, block_size, (1,) 256] fp16 contiguous");
    const int num_blocks = (int)kv_fp16.size(0);
    const int block_size = (int)kv_fp16.size(2);
    const bool has_tk = topk_indices.has_value() && topk_indices->numel() > 0;
    const int topk_width = has_tk ? (int)topk_indices->size(1) : 2048;
    const int max_bs = (int)(partial_o.numel() / (BLK * NQ * HD));
    TORCH_CHECK(max_bs >= B && partial_lse.numel() >= (int64_t)max_bs * BLK * NQ,
                "stage_b_attn_fp16: partial workspace too small for B=", B);
    num_splits = pick_nvfp4_splits(B, topk_width, max_bs, true);
    const int* row_idx_ptr = (topk_row_idx.has_value() && topk_row_idx->numel() >= B)
        ? topk_row_idx->data_ptr<int>() : nullptr;
    dim3 g_sp((unsigned)B, 2u, (unsigned)num_splits);
    k_stage_b_ctx_fp16_splitk<<<g_sp, 256, 0, st>>>(
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(kv_fp16.data_ptr<at::Half>()),
        block_table.data_ptr<int>(),
        has_tk ? topk_indices->data_ptr<int>() : nullptr,
        row_idx_ptr,
        ctx_len.data_ptr<int>(),
        partial_o.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        (int)block_table.stride(0),
        has_tk ? (int)topk_indices->stride(0) : 0,
        has_tk ? (int)topk_indices->size(0) : 0,
        topk_width,
        block_size,
        num_blocks,
        num_splits,
        (float)scale);
  }

  const int qkv_stride = (int)qkv.stride(0);
  dim3 g_mg((unsigned)B, (unsigned)NQ);
  if (gated_q && !causal_intra) {
    k_stage_b_merge_splits_intra<true, false><<<g_mg, 256, 0, st>>>(
        partial_o.data_ptr<float>(), partial_lse.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), qkv_stride, num_splits, (float)scale);
  } else if (gated_q && causal_intra) {
    k_stage_b_merge_splits_intra<true, true><<<g_mg, 256, 0, st>>>(
        partial_o.data_ptr<float>(), partial_lse.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), qkv_stride, num_splits, (float)scale);
  } else if (!gated_q && !causal_intra) {
    k_stage_b_merge_splits_intra<false, false><<<g_mg, 256, 0, st>>>(
        partial_o.data_ptr<float>(), partial_lse.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), qkv_stride, num_splits, (float)scale);
  } else {
    k_stage_b_merge_splits_intra<false, true><<<g_mg, 256, 0, st>>>(
        partial_o.data_ptr<float>(), partial_lse.data_ptr<float>(),
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_blk.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), qkv_stride, num_splits, (float)scale);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_b_attn_fp16 failed");
}

void q4s_dfly2_stage_c_attn_fp16(
    torch::Tensor q_in,
    torch::Tensor blk_k,
    torch::Tensor blk_v,
    torch::Tensor gate_raw,
    torch::Tensor block_gate_bias,
    torch::Tensor block_rel_bias,
    torch::Tensor block_sink,
    torch::Tensor kv_fp16,
    torch::Tensor block_table,
    c10::optional<torch::Tensor> topk_indices,
    c10::optional<torch::Tensor> topk_row_idx,
    torch::Tensor ctx_len,
    torch::Tensor partial_o,
    torch::Tensor partial_lse,
    torch::Tensor out_in,
    int64_t slot,
    double scale,
    bool skip_ctx) {
  const int B = (int)q_in.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(q_in.device());
  auto st = at::cuda::getCurrentCUDAStream();

  int num_splits = 0;
  if (!skip_ctx && kv_fp16.numel() > 0) {
    TORCH_CHECK(kv_fp16.is_contiguous() && kv_fp16.scalar_type() == torch::kHalf && kv_fp16.dim() >= 4
                && kv_fp16.size(1) == 2 && kv_fp16.size(-1) == HD,
                "kv_fp16 must be [num_blocks, 2, block_size, (1,) 256] fp16 contiguous");
    const int num_blocks = (int)kv_fp16.size(0);
    const int block_size = (int)kv_fp16.size(2);
    const bool has_tk = topk_indices.has_value() && topk_indices->numel() > 0;
    const int topk_width = has_tk ? (int)topk_indices->size(1) : 2048;
    const int max_bs = (int)(partial_o.numel() / (NQ * HD));
    TORCH_CHECK(max_bs >= B && partial_lse.numel() >= (int64_t)max_bs * NQ,
                "stage_c_attn_fp16: partial workspace too small for B=", B);
    num_splits = pick_nvfp4_splits(B, topk_width, max_bs, false);
    const int* row_idx_ptr = (topk_row_idx.has_value() && topk_row_idx->numel() >= B)
        ? topk_row_idx->data_ptr<int>() : nullptr;
    dim3 g_sp((unsigned)B, (unsigned)num_splits);
    k_stage_c_ctx_fp16_splitk<<<g_sp, 256, 0, st>>>(
        reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(kv_fp16.data_ptr<at::Half>()),
        block_table.data_ptr<int>(),
        has_tk ? topk_indices->data_ptr<int>() : nullptr,
        row_idx_ptr,
        ctx_len.data_ptr<int>(),
        partial_o.data_ptr<float>(),
        partial_lse.data_ptr<float>(),
        (int)block_table.stride(0),
        has_tk ? (int)topk_indices->stride(0) : 0,
        has_tk ? (int)topk_indices->size(0) : 0,
        topk_width,
        block_size,
        num_blocks,
        num_splits,
        (float)scale);
  }

  k_stage_c_merge_combine<<<(unsigned)B, 128, 0, st>>>(
      partial_o.data_ptr<float>(),
      partial_lse.data_ptr<float>(),
      reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(blk_k.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(blk_v.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(gate_raw.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(block_gate_bias.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(block_rel_bias.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(block_sink.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out_in.data_ptr<at::Half>()),
      (int)gate_raw.stride(0),
      (int)out_in.stride(0),
      (int)slot,
      (int)block_gate_bias.size(1),
      num_splits,
      (float)scale);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_c_attn_fp16 failed");
}

void q4s_dfly2_stage_c_combine(
    torch::Tensor o_in, torch::Tensor q_in, torch::Tensor blk_k, torch::Tensor blk_v,
    torch::Tensor gate_raw, torch::Tensor block_gate_bias, torch::Tensor block_rel_bias,
    torch::Tensor block_sink, torch::Tensor out_in, int64_t slot, double scale) {
  const int B = (int)q_in.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(q_in.device());
  k_stage_c_combine_fallback<<<(unsigned)B, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(o_in.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(blk_k.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(blk_v.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(gate_raw.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(block_gate_bias.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(block_rel_bias.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(block_sink.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out_in.data_ptr<at::Half>()),
      (int)gate_raw.stride(0),
      (int)out_in.stride(0),
      (int)slot,
      (int)block_gate_bias.size(1),
      (float)scale);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_c_combine failed");
}

void q4s_dfly2_stage_c_prep_init(
    torch::Tensor h_bb, torch::Tensor e0, torch::Tensor h_norm_w, torch::Tensor e_norm_w,
    torch::Tensor h_norm_all, torch::Tensor e_norm_c, torch::Tensor inp0_c,
    int64_t K_active, double eps) {
  const int B = (int)e0.size(0);
  if (B <= 0 || K_active <= 0) return;
  const at::cuda::CUDAGuard guard(h_bb.device());
  dim3 grid((unsigned)B, (unsigned)(K_active + 2));
  k_stage_c_prep_init<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(h_bb.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(e0.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(h_norm_w.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(e_norm_w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(h_norm_all.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(e_norm_c.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(inp0_c.data_ptr<at::Half>()),
      B, (int)K_active, (float)eps);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_c_prep_init failed");
}

void q4s_dfly2_stage_c_norm_e(
    torch::Tensor e_prev, torch::Tensor e_norm_w, torch::Tensor e_norm_out, double eps) {
  const int B = (int)e_prev.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(e_prev.device());
  k_stage_c_norm_e<<<(unsigned)B, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(e_prev.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(e_norm_w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(e_norm_out.data_ptr<at::Half>()), (float)eps);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_c_norm_e failed");
}

void q4s_dfly2_stage_c_slot0_kv(
    torch::Tensor kv0, torch::Tensor anchor_pos, torch::Tensor k_blk_norm_w,
    torch::Tensor blk_k, torch::Tensor blk_v, double eps) {
  const int B = (int)kv0.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(kv0.device());
  k_stage_c_slot0_kv<<<(unsigned)B, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(kv0.data_ptr<at::Half>()), anchor_pos.data_ptr<int>(),
      reinterpret_cast<const __half*>(k_blk_norm_w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(blk_k.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(blk_v.data_ptr<at::Half>()), (float)eps);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_c_slot0_kv failed");
}

void q4s_dfly2_stage_c_qk_silu(
    torch::Tensor mega, torch::Tensor anchor_pos, torch::Tensor q_norm_w,
    torch::Tensor k_blk_norm_w, torch::Tensor q_out, torch::Tensor blk_k,
    torch::Tensor blk_v, torch::Tensor out_in, int64_t slot, double eps) {
  const int B = (int)mega.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(mega.device());
  k_stage_c_qk_silu<<<(unsigned)B, 192, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(mega.data_ptr<at::Half>()), anchor_pos.data_ptr<int>(),
      reinterpret_cast<const __half*>(q_norm_w.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k_blk_norm_w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(blk_k.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(blk_v.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out_in.data_ptr<at::Half>()),
      (int)mega.stride(0), (int)out_in.stride(0), (int)slot, (float)eps);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_stage_c_qk_silu failed");
}

void q4s_dfly2_add_slot_residual(
    torch::Tensor h_block, torch::Tensor delta, torch::Tensor out, int64_t slot) {
  const int B = (int)delta.size(0);
  if (B <= 0) return;
  const at::cuda::CUDAGuard guard(delta.device());
  k_add_slot_residual<<<(unsigned)B, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(h_block.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(delta.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), (int)slot);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_add_slot_residual failed");
}

void q4s_dfly2_gemma_rmsnorm_res(
    torch::Tensor x, torch::Tensor res, torch::Tensor w, torch::Tensor out, double eps) {
  const int N = (int)x.size(0);
  if (N <= 0) return;
  const at::cuda::CUDAGuard guard(x.device());
  k_gemma_rmsnorm_res<<<(unsigned)N, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()), res.data_ptr<float>(),
      reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), (float)eps);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_gemma_rmsnorm_res failed");
}

void q4s_dfly2_pick_pack_direct_push(
    torch::Tensor pairs, torch::Tensor emb_w, c10::optional<torch::Tensor> uva_ptr_gpu,
    int64_t emb_vsize, torch::Tensor hc_enorm_w, int64_t emb_vstart, double eps,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t state_ptr, int64_t rank) {
  const int B = (int)pairs.size(0);
  if (B <= 0) return;
  TORCH_CHECK(B <= 64, "pick_pack_direct_push requires B <= 64");
  const bool use_uva = uva_ptr_gpu.has_value() && uva_ptr_gpu->numel() > 0;
  TORCH_CHECK(pairs.is_contiguous() && pairs.dtype() == torch::kFloat && pairs.size(1) == 2);
  TORCH_CHECK(emb_vsize > 0);
  const at::cuda::CUDAGuard guard(pairs.device());
  q4sdp::Tp4DpArgs dp = {{(uint64_t)p0, (uint64_t)p1, (uint64_t)p2, (uint64_t)p3}, (uint64_t)state_ptr, (int)rank};
  k_pick_pack_direct_push<<<(unsigned)B, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      pairs.data_ptr<float>(),
      use_uva ? nullptr : reinterpret_cast<const __half*>(emb_w.data_ptr<at::Half>()),
      use_uva ? uva_ptr_gpu->data_ptr<int64_t>() : nullptr,
      reinterpret_cast<const __half*>(hc_enorm_w.data_ptr<at::Half>()),
      dp, (int)emb_vstart, (int)emb_vsize, (float)eps);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_pick_pack_direct_push failed");
}

void q4s_dfly2_pick_pack_with_embed(
    torch::Tensor pairs, torch::Tensor emb_w, c10::optional<torch::Tensor> uva_ptr_gpu,
    int64_t emb_vsize, torch::Tensor hc_enorm_w, torch::Tensor packed_out,
    int64_t emb_vstart, int64_t rank, int64_t world, double eps) {
  const int B = (int)pairs.size(0);
  if (B <= 0) return;
  const bool use_uva = uva_ptr_gpu.has_value() && uva_ptr_gpu->numel() > 0;
  TORCH_CHECK(pairs.is_contiguous() && pairs.dtype() == torch::kFloat && pairs.size(1) == 2);
  TORCH_CHECK(emb_vsize > 0);
  TORCH_CHECK(packed_out.is_contiguous() && packed_out.dtype() == torch::kHalf
              && packed_out.numel() == world * B * PACK_EMB_STRIDE);
  const at::cuda::CUDAGuard guard(pairs.device());
  k_pick_pack_with_embed<<<dim3((unsigned)world, (unsigned)B), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      pairs.data_ptr<float>(),
      use_uva ? nullptr : reinterpret_cast<const __half*>(emb_w.data_ptr<at::Half>()),
      use_uva ? uva_ptr_gpu->data_ptr<int64_t>() : nullptr,
      reinterpret_cast<const __half*>(hc_enorm_w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(packed_out.data_ptr<at::Half>()),
      (int)emb_vstart, (int)emb_vsize, (int)rank, B, (float)eps);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_pick_pack_with_embed failed");
}

void q4s_dfly2_unpack_tok_and_e(
    torch::Tensor packed_in, torch::Tensor draft_tokens, torch::Tensor e_norm_out,
    int64_t step, int64_t world) {
  const int B = (int)e_norm_out.size(0);
  if (B <= 0) return;
  TORCH_CHECK(packed_in.is_contiguous() && packed_in.dtype() == torch::kHalf
              && packed_in.numel() == world * B * PACK_EMB_STRIDE);
  const at::cuda::CUDAGuard guard(e_norm_out.device());
  k_unpack_tok_and_e<<<(unsigned)B, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(packed_in.data_ptr<at::Half>()),
      draft_tokens.data_ptr<int64_t>(),
      reinterpret_cast<__half*>(e_norm_out.data_ptr<at::Half>()),
      (int)draft_tokens.stride(0), (int)step, B, (int)world);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_dfly2_unpack_tok_and_e failed");
}

std::tuple<torch::Tensor, torch::Tensor> q4s_nvfp4_quantize_rows(torch::Tensor x) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.size(1) == HD && x.is_contiguous());
  const int N = (int)x.size(0);
  const at::cuda::CUDAGuard guard(x.device());
  auto out_u8 = torch::empty({N, NVFP4_ROW_BYTES}, x.options().dtype(torch::kUInt8));
  auto out_gs = torch::empty({N}, x.options().dtype(torch::kFloat));
  if (N > 0) {
    k_quantize_nvfp4_rows<<<(unsigned)N, 16, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        out_u8.data_ptr<uint8_t>(), out_gs.data_ptr<float>(), N);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_quantize_rows failed");
  }
  return {out_u8, out_gs};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("extract_inputs", &q4s_dfly2_extract_inputs);
  m.def("stage_a_prep", &q4s_dfly2_stage_a_prep);
  m.def("stage_a_fuse_norm", &q4s_dfly2_stage_a_fuse_norm);
  m.def("stage_b_qk_prep", &q4s_dfly2_stage_b_qk_prep);
  m.def("stage_b_attn_nvfp4", &q4s_dfly2_stage_b_attn_nvfp4,
        py::arg("q_in"), py::arg("k_blk"), py::arg("v_blk"), py::arg("qkv"),
        py::arg("kv_nvfp4"), py::arg("kv_gscale"), py::arg("block_table"),
        py::arg("topk_indices"), py::arg("topk_row_idx"), py::arg("ctx_len"),
        py::arg("partial_o"), py::arg("partial_lse"), py::arg("out"),
        py::arg("scale"), py::arg("gated_q") = true, py::arg("causal_intra") = false,
        py::arg("skip_ctx") = false, py::arg("gscale_is_inv") = false,
        py::arg("phys_to_gpu") = py::none(), py::arg("host_nvfp4") = py::none(),
        py::arg("host_gscale") = py::none());
  m.def("stage_b_merge", &q4s_dfly2_stage_b_merge,
        py::arg("o_in"), py::arg("lse_ctx"), py::arg("q_in"), py::arg("k_blk"),
        py::arg("v_blk"), py::arg("qkv"), py::arg("out"), py::arg("scale"),
        py::arg("gated_q") = true, py::arg("causal_intra") = false,
        py::arg("lse_is_log2") = false);
  m.def("stage_c_attn_nvfp4", &q4s_dfly2_stage_c_attn_nvfp4,
        py::arg("q_in"), py::arg("blk_k"), py::arg("blk_v"), py::arg("gate_raw"),
        py::arg("block_gate_bias"), py::arg("block_rel_bias"), py::arg("block_sink"),
        py::arg("kv_nvfp4"), py::arg("kv_gscale"), py::arg("block_table"),
        py::arg("topk_indices"), py::arg("topk_row_idx"), py::arg("ctx_len"),
        py::arg("partial_o"), py::arg("partial_lse"), py::arg("out_in"),
        py::arg("slot"), py::arg("scale"),
        py::arg("skip_ctx") = false, py::arg("gscale_is_inv") = false,
        py::arg("phys_to_gpu") = py::none(), py::arg("host_nvfp4") = py::none(),
        py::arg("host_gscale") = py::none());
  m.def("stage_b_attn_fp16", &q4s_dfly2_stage_b_attn_fp16,
        py::arg("q_in"), py::arg("k_blk"), py::arg("v_blk"), py::arg("qkv"),
        py::arg("kv_fp16"), py::arg("block_table"),
        py::arg("topk_indices"), py::arg("topk_row_idx"), py::arg("ctx_len"),
        py::arg("partial_o"), py::arg("partial_lse"), py::arg("out"),
        py::arg("scale"), py::arg("gated_q") = true, py::arg("causal_intra") = false,
        py::arg("skip_ctx") = false);
  m.def("stage_c_attn_fp16", &q4s_dfly2_stage_c_attn_fp16,
        py::arg("q_in"), py::arg("blk_k"), py::arg("blk_v"), py::arg("gate_raw"),
        py::arg("block_gate_bias"), py::arg("block_rel_bias"), py::arg("block_sink"),
        py::arg("kv_fp16"), py::arg("block_table"),
        py::arg("topk_indices"), py::arg("topk_row_idx"), py::arg("ctx_len"),
        py::arg("partial_o"), py::arg("partial_lse"), py::arg("out_in"),
        py::arg("slot"), py::arg("scale"), py::arg("skip_ctx") = false);
  m.def("stage_c_combine", &q4s_dfly2_stage_c_combine);
  m.def("stage_c_prep_init", &q4s_dfly2_stage_c_prep_init);
  m.def("stage_c_norm_e", &q4s_dfly2_stage_c_norm_e);
  m.def("stage_c_slot0_kv", &q4s_dfly2_stage_c_slot0_kv);
  m.def("stage_c_qk_silu", &q4s_dfly2_stage_c_qk_silu);
  m.def("add_slot_residual", &q4s_dfly2_add_slot_residual);
  m.def("gemma_rmsnorm_res", &q4s_dfly2_gemma_rmsnorm_res);
  m.def("pick_pack_direct_push", &q4s_dfly2_pick_pack_direct_push);
  m.def("pick_pack_with_embed", &q4s_dfly2_pick_pack_with_embed);
  m.def("unpack_tok_and_e", &q4s_dfly2_unpack_tok_and_e);
  m.def("nvfp4_quantize_rows", &q4s_nvfp4_quantize_rows);
}
