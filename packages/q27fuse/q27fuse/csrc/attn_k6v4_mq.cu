// SPDX-License-Identifier: Apache-2.0
// attn_k6v4_mq.cu - Zero-spill Volta (sm_70) TurboQuant K6V4 paged KV cache & split-KV HMMA.884
// decode/verify attention extension for Qwen3.8-27B (HD=256, NQ=6, TP4 Hkv=1).
//
// In-block 16B-aligned K6V4 layout inside standard vLLM kv_cache [num_blocks, 2, page, Hkv, 168] uint8:
//   Total: 336 B/tok/KV-head (1.524x KV capacity over 512 B FP8 KV, 100% APC & CPU-offload compatible).
//   Physical block `pg` (blk_bytes = 336 * page * Hkv, always 128B cache-line aligned for page % 32 == 0):
//     Region 0 (K4_hi,   offset 0):                    [page, Hkv, 128] uint8  sign + top-3 mag bits (16B-aligned)
//     Region 1 (K2_lo,   offset 128 * page * Hkv):     [page, Hkv, 64]  uint8  bottom-2 mag bits    (16B-aligned)
//     Region 2 (V4,      offset 192 * page * Hkv):     [page, Hkv, 128] uint8  sign + 3-bit mag     (16B-aligned)
//     Region 3 (KV_meta, offset 320 * page * Hkv):     [page, Hkv, 8]   __half [k_rms, v_rms, ...]  (16B-aligned)
//
// Key Volta sm_70 design optimizations:
//   - Full 256-dim randomized Walsh-Hadamard transform (H_256 * D_K for K/Q, H_256 * D_V for V/O):
//       * Q is rotated ONCE in-SMEM at CTA start (works on any raw Q: target decode, MTP4, DFly2-KV).
//       * K6, V4, and optional ExactVPool FP8 tiles are stored in the rotated domain -> ZERO butterflies in QK/PV!
//       * O is unrotated ONCE in the epilogue via in-register 8-stage warp H_256 butterfly + D_V flip.
//   - Zero-SHFL pure-ALU decoders:
//       * K6 uses IEEE-aligned FP6 E2M3 (30.82 dB Gaussian SQNR, exact FP16 bit-shift decode at 2^-15, 0 SHFL, 0 HMUL2).
//       * V4 uses FP16x2 odd deg-5 polynomial (20.185 dB, -0.010 dB vs exact Lloyd-Max, 0 SHFL, 0 SMEM).
//       * Scalar k_rms (folded with E2M3_DEQ_SCALE) and v_rms folded ONCE into Softmax -> ZERO scale loads in QK/PV!
//   - Optional Exact-FP8 V side-pool for Sinks + Recent window (ExactVPool, 32-token sub-tiles, 64-bit K4_hi sig).
//
// Ops exported:
//   1. k6v4_prep_write(...)      - Fused Q/K Gemma-RMSNorm + M-RoPE + H_256 + K6V4 write (+ ExactVPool)
//   2. attn_k6v4_mq(...)         - Split-KV HMMA.884 K6V4 decode/verify attention (+ fused sigmoid gate & LSE)
//   3. k6v4_gather_dequant(...)  - Route B2 warm/chunked prefill gather & dequant (+ rotated-space fast path)
//   4. k6v4_gate_only(...)       - Route B1 fused sigmoid gate epilogue
//   5. k6v4_rot_q(...)           - Fused Q rotation H_256(D_K * q) for rotated-space prefill
//   6. k6v4_unrot_gate(...)      - Fused O unrotation D_V(H_256 * o_rot) * sigmoid(gate) for rotated-space prefill
//   7. k6v4_splits / k6v4_workspace / init

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>

namespace {

constexpr int HD = 256;
constexpr int NQ = 6;
constexpr int TILE = 32;
constexpr int HALF_B = 168;   // 336 B/tok/KV-head = 2 * 168
constexpr int QS = HD + 8;
constexpr int PS = TILE + 8;
constexpr int SMAX = 128;
constexpr int QMAX = 8;
constexpr int TBS = 64;
constexpr float INV_SQRT256 = 0.0625f;   // exact 1 / sqrt(256) = 1/16
constexpr double LOG2E = 1.44269504088896340736;

// IEEE-aligned FP6 E2M3 Gaussian-optimal constants (30.82 dB SQNR, exact FP16 bit-shift decode at 2^-15)
constexpr float E2M3_SC = 0.25744337f;
constexpr float INV_E2M3_SC = 3.8843496f;
constexpr float E2M3_DEQ_SCALE = 8435.9043f;    // E2M3_SC * 32768.0f
constexpr float E2M3_SMEM_SCALE = 2.059547f;    // E2M3_SC * 8.0f (used after hmul2u(..., 0x6C006C00u))

// ---- Volta sm_70 primitives ----
__device__ __forceinline__ void mma_rc(float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_rr(float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint2 ldg8(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned ldg4(const void* p) {
  unsigned v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ unsigned short ldg2(const void* p) {
  unsigned short v;
  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint64_t ldg64(const void* p) {
  uint64_t v;
  asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint64_t encode_sig(uint64_t raw) { return raw ? raw : 1ULL; }

__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) {
  __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ unsigned hadd2u(unsigned a, unsigned b) {
  __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ unsigned hfma2u(unsigned a, unsigned b, unsigned c) {
  __half2 r = __hfma2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b),
                      *reinterpret_cast<const __half2*>(&c));
  return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ float ex2(float x) { return exp2f(x); }
__device__ __forceinline__ float sigm_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

// Deterministic 32-bit Rademacher sign hash -> returns 8 sign bits for lane's 8 elements (lane*8 + 0..7)
__device__ __forceinline__ unsigned rademacher8_bits(uint32_t seed, int h, int lane) {
  unsigned x = seed ^ ((unsigned)h * 0x9E3779B1u) ^ ((unsigned)lane * 0x85EBCA6Bu);
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x & 0xFFu;
}

__device__ __forceinline__ void apply_signs8(float f[8], unsigned bits8) {
#pragma unroll
  for (int e = 0; e < 8; e++) {
    if ((bits8 >> e) & 1u) f[e] = -f[e];
  }
}

// Four E4M3FN bytes -> two fp16x2 (each = E4M3 * 2^-8 exact)
__device__ __forceinline__ void e4m3x4(unsigned w, unsigned& lo, unsigned& hi) {
  const unsigned x0 = __byte_perm(w, 0u, 0x1404), x1 = __byte_perm(w, 0u, 0x3424);
  lo = (x0 & 0x80008000u) | ((x0 >> 1) & 0x3F803F80u);
  hi = (x1 & 0x80008000u) | ((x1 >> 1) & 0x3F803F80u);
}

// Four E4M3FN bytes -> two fp16x2 at TRUE scale 1.0
__device__ __forceinline__ void e4m3x4_unit(unsigned w, unsigned& lo, unsigned& hi) {
  constexpr unsigned H256 = 0x5C005C00u;
  e4m3x4(w, lo, hi);
  lo = hmul2u(lo, H256);
  hi = hmul2u(hi, H256);
}

// Exact IEEE-754 RNE FP32 -> E4M3FN byte (saturating +-448.0)
__device__ __forceinline__ uint8_t f32_to_e4m3fn(float x) {
  const unsigned u = __float_as_uint(x);
  const unsigned sign = (u >> 24) & 0x80u;
  const unsigned abs_u = u & 0x7FFFFFFFu;
  if (abs_u > 0x7F800000u) return (uint8_t)(sign | 0x7Fu);
  if (abs_u >= 0x43E00000u) return (uint8_t)(sign | 0x7Eu);
  if (abs_u >= 0x3C800000u) {
    const unsigned rounded = abs_u + 0x0007FFFFu + ((abs_u >> 20) & 1u);
    return (uint8_t)(sign | ((rounded - 0x3C000000u) >> 20));
  }
  const float t = __fadd_rn(__uint_as_float(abs_u), 16384.0f);
  return (uint8_t)(sign | (__float_as_uint(t) - 0x46800000u));
}

// Zero-SHFL pure-ALU IEEE-aligned FP6 E2M3 decoder (scale 2^-15 exact; multiply by E2M3_DEQ_SCALE).
// Byte-paired packing for [c0, c1, c2, c3]:
//   hi16 = hi4[0] | (hi4[2] << 4) | (hi4[1] << 8) | (hi4[3] << 12)
//   lo8  = lo2[0] | (lo2[2] << 2) | (lo2[1] << 4) | (lo2[3] << 6)
__device__ __forceinline__ void k6x4_to_h2(unsigned hi16, unsigned lo8, unsigned& b0, unsigned& b1) {
  const unsigned hp = __byte_perm(hi16, 0u, 0x4140);
  const unsigned lp = (lo8 & 0xFu) | ((lo8 & 0xF0u) << 12);
  b0 = ((hp & 0x00080008u) << 12) | ((hp & 0x00070007u) << 9) | ((lp & 0x00030003u) << 7);
  b1 = ((hp & 0x00800080u) << 8)  | ((hp & 0x00700070u) << 5) | ((lp & 0x000C000Cu) << 5);
}

// Zero-SHFL FP16x2 odd degree-5 polynomial V4 decoder (20.185 dB, -0.010 dB from exact Lloyd-Max).
// Byte-paired packing for [v0, v1, v2, v3]: v16 = v0 | (v2 << 4) | (v1 << 8) | (v3 << 12).
__device__ __forceinline__ unsigned v4_pair_to_h2(unsigned mag_h2, unsigned sgn_h2) {
  const unsigned u = hadd2u((mag_h2 << 7) | 0x3C403C40u, 0xBC00BC00u);
  const unsigned u2 = hmul2u(u, u);
  const unsigned p = hfma2u(u2, hfma2u(u2, 0x3AAC3AACu, 0x31E531E5u), 0x401E401Eu);
  return hmul2u(p, u) ^ sgn_h2;
}

__device__ __forceinline__ void v4x4_to_h2(unsigned v16, unsigned& b0, unsigned& b1) {
  const unsigned vp = __byte_perm(v16, 0u, 0x4140);
  b0 = v4_pair_to_h2(vp & 0x00070007u, (vp & 0x00080008u) << 12);
  b1 = v4_pair_to_h2((vp >> 4) & 0x00070007u, (vp & 0x00800080u) << 8);
}

// Branchless pure-ALU RNE FP6 E2M3 encoder -> 6-bit code (sgn<<5) | (e<<3) | m
__device__ __forceinline__ unsigned quant_k6_e2m3(float z) {
  const unsigned sgn = (z < 0.0f) ? 32u : 0u;
  const float a = fminf(fabsf(z) * INV_E2M3_SC, 15.0f);
  const unsigned u = __float_as_uint(a);
  const unsigned rounded = u + 0x0007FFFFu + ((u >> 20) & 1u);
  const unsigned mag_raw = (rounded - 0x3F800000u) >> 20;
  const unsigned mag_hi = (mag_raw > 31u) ? 31u : mag_raw;
  const unsigned mag_lo = (unsigned)__float2int_rn(a * 4.0f);
  const unsigned mag = (a < 2.0f) ? mag_lo : mag_hi;
  return sgn | mag;
}

// Zero-SHFL register-only 4-bit V4 encoder (returns sign<<3 | mag3 against C_BND4 thresholds)
__device__ __forceinline__ unsigned quant_v4_code(float z) {
  const unsigned sgn = (z < 0.0f) ? 8u : 0u;
  const float a = fabsf(z);
  unsigned mag = (a >= 0.2547618f) ? 1u : 0u;
  mag += (a >= 0.5160758f) ? 1u : 0u;
  mag += (a >= 0.7909552f) ? 1u : 0u;
  mag += (a >= 1.0886073f) ? 1u : 0u;
  mag += (a >= 1.4240615f) ? 1u : 0u;
  mag += (a >= 1.8270093f) ? 1u : 0u;
  mag += (a >= 2.3774959f) ? 1u : 0u;
  return sgn | mag;
}

// In-register 8-stage full H_256 butterfly across 32 lanes (8 floats/lane -> dims lane*8 + 0..7).
// When NORMALIZE == true, multiplies by 1/sqrt(256) = 0.0625f.
template <bool NORMALIZE = true>
__device__ __forceinline__ void fwht256_warp(float f[8], int lane) {
  // Stage 1 (stride 1)
#pragma unroll
  for (int e = 0; e < 8; e += 2) {
    const float a = f[e], b = f[e + 1];
    f[e] = a + b;
    f[e + 1] = a - b;
  }
  // Stage 2 (stride 2)
#pragma unroll
  for (int base = 0; base < 8; base += 4) {
    const float a0 = f[base], b0 = f[base + 2];
    f[base] = a0 + b0;
    f[base + 2] = a0 - b0;
    const float a1 = f[base + 1], b1 = f[base + 3];
    f[base + 1] = a1 + b1;
    f[base + 3] = a1 - b1;
  }
  // Stage 3 (stride 4)
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const float a = f[e], b = f[e + 4];
    f[e] = a + b;
    f[e + 4] = a - b;
  }
  // Stages 4..8 (strides 8, 16, 32, 64, 128 via warp shuffles)
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float peer = __shfl_xor_sync(0xffffffffu, f[e], mask);
      f[e] = hi ? (peer - f[e]) : (f[e] + peer);
    }
  }
  if constexpr (NORMALIZE) {
#pragma unroll
    for (int e = 0; e < 8; e++) f[e] *= INV_SQRT256;
  }
}

// M-RoPE cos/sin lookup matching 1Cat sm70_qwen38_qk_rope.py bit-for-bit.
template <bool POS64>
__device__ __forceinline__ void load_mrope_cs(
    const __half* __restrict__ cs_cache, int64_t cache_rows,
    const void* __restrict__ pos_ptr, int pos_planes, int64_t pos_row_stride, int64_t pos_col_stride,
    int64_t n, int freq, float& c, float& s) {
  int plane = 0;
  if (pos_planes == 3) {
    if ((freq % 3) == 1) plane = 1;
    else if ((freq % 3) == 2 && freq < 30) plane = 2;
  }
  const int64_t idx = (int64_t)plane * pos_row_stride + n * pos_col_stride;
  int64_t pos = POS64 ? reinterpret_cast<const int64_t*>(pos_ptr)[idx]
                      : (int64_t)reinterpret_cast<const int32_t*>(pos_ptr)[idx];
  if (pos < 0) pos += cache_rows;
  if (pos < 0) pos = 0;
  if (pos >= cache_rows) pos = cache_rows - 1;
  c = __half2float(cs_cache[pos * 64 + freq]);
  s = __half2float(cs_cache[pos * 64 + 32 + freq]);
}

__device__ __forceinline__ __half2 maybe_gate_h2(float a, float b, const __half* qkv_gate, int64_t stride_qkv,
                                                 int tok, int h_q, int col) {
  if (qkv_gate != nullptr) {
    const float2 gf = __half22float2(
        *reinterpret_cast<const __half2*>(qkv_gate + (int64_t)tok * stride_qkv + h_q * 512 + 256 + col));
    a *= sigm_f32(gf.x);
    b *= sigm_f32(gf.y);
  }
  return __floats2half2_rn(a, b);
}

// =================================================================================================
// Op 1: k6v4_prep_write (1 CTA = 256 threads = 8 warps per token: 6 Q + 1 K + 1 V)
// =================================================================================================
template <bool SLOT64, bool POS64, bool WRITE_KV_OUT, bool USE_EXACT_POOL>
__global__ void __launch_bounds__(256)
k_k6v4_prep_write(
    const __half* __restrict__ qkv, int64_t stride_qkv,
    const void* __restrict__ pos_ptr, int pos_planes, int64_t pos_row_stride, int64_t pos_col_stride,
    const float* __restrict__ q_norm_w1p, const float* __restrict__ k_norm_w1p,
    const __half* __restrict__ cs_cache, int64_t cache_rows,
    const void* __restrict__ slot_ptr,
    uint8_t* __restrict__ kv_base, int64_t blk_stride,
    __half* __restrict__ q_full,
    __half* __restrict__ k_full_out,
    __half* __restrict__ v_full_out,
    int* __restrict__ exact_map,
    int* __restrict__ exact_owner,
    uint64_t* __restrict__ exact_sig,
    uint8_t* __restrict__ exact_v,
    int* __restrict__ exact_cursors,
    const int* __restrict__ token_seq_lens,
    int sinks, int recent, int n_sink_slots, int n_rec_slots,
    int page_size, int64_t max_slots, float eps_f, float inv_k_scale, float inv_v_scale,
    uint32_t seed_k, uint32_t seed_v) {
  __shared__ uint64_t s_k0_sig;

  const int64_t n = (int64_t)blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int base = lane * 8;
  const __half* row_qkv = qkv + n * stride_qkv;

  if (warp < NQ) {
    // ---- Q head `warp`: Gemma RMSNorm + interleaved M-RoPE (unrotated post-RoPE fp16!) ----
    const uint4 qv = ldg16(row_qkv + warp * 512 + base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&qv);
    float f[8];
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float2 p = __half22float2(h2[e]);
      f[2 * e] = p.x;
      f[2 * e + 1] = p.y;
      ss = fmaf(p.x, p.x, fmaf(p.y, p.y, ss));
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps_f);
#pragma unroll
    for (int e = 0; e < 8; e++) f[e] = f[e] * inv * q_norm_w1p[base + e];

    float partner[8];
#pragma unroll
    for (int e = 0; e < 8; e++) partner[e] = __shfl_xor_sync(0xffffffffu, f[e], 4);

    if (lane < 8) {
      const bool first_half = (lane < 4);
      const int freq0 = (lane & 3) * 8;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        float c, s;
        load_mrope_cs<POS64>(cs_cache, cache_rows, pos_ptr, pos_planes, pos_row_stride, pos_col_stride, n,
                             freq0 + e, c, s);
        const float sec = partner[e] * s;
        f[e] = fmaf(f[e], c, first_half ? -sec : sec);
      }
    }
    uint4 ov;
    __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; e++) oh[e] = __floats2half2_rn(f[2 * e], f[2 * e + 1]);
    *reinterpret_cast<uint4*>(q_full + (n * NQ + warp) * HD + base) = ov;
    return;
  }

  // ---- Warps 6 (K) and 7 (V) ----
  const int64_t slot = SLOT64 ? reinterpret_cast<const int64_t*>(slot_ptr)[n]
                              : (int64_t)reinterpret_cast<const int32_t*>(slot_ptr)[n];
  const bool valid_slot = (slot >= 0 && slot < max_slots);
  const int64_t blk = valid_slot ? (slot / page_size) : 0;
  const int64_t off = valid_slot ? (slot % page_size) : 0;
  uint8_t* blk_ptr = kv_base + blk * blk_stride;

  if (warp == 6) {
    // ---- K head: Gemma RMSNorm + M-RoPE -> H_256(D_K * k) -> 6-bit Lloyd-Max (Regions 0, 1, 3) ----
    const uint4 kv = ldg16(row_qkv + 3072 + base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&kv);
    float f[8];
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float2 p = __half22float2(h2[e]);
      f[2 * e] = p.x;
      f[2 * e + 1] = p.y;
      ss = fmaf(p.x, p.x, fmaf(p.y, p.y, ss));
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, d);
    const float inv = rsqrtf(ss * (1.0f / 256.0f) + eps_f);
#pragma unroll
    for (int e = 0; e < 8; e++) f[e] = f[e] * inv * k_norm_w1p[base + e];

    float partner[8];
#pragma unroll
    for (int e = 0; e < 8; e++) partner[e] = __shfl_xor_sync(0xffffffffu, f[e], 4);
    if (lane < 8) {
      const bool first_half = (lane < 4);
      const int freq0 = (lane & 3) * 8;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        float c, s;
        load_mrope_cs<POS64>(cs_cache, cache_rows, pos_ptr, pos_planes, pos_row_stride, pos_col_stride, n,
                             freq0 + e, c, s);
        const float sec = partner[e] * s;
        f[e] = fmaf(f[e], c, first_half ? -sec : sec);
      }
    }

    if constexpr (WRITE_KV_OUT) {
      uint4 ov;
      __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; e++) oh[e] = __floats2half2_rn(f[2 * e], f[2 * e + 1]);
      *reinterpret_cast<uint4*>(k_full_out + n * HD + base) = ov;
    }

    if (valid_slot) {
      // Scale by inv_k_scale, apply D_K + H_256, normalize by RMS norm = ||k||_2 / 16
      float n2 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        f[e] *= inv_k_scale;
        n2 = fmaf(f[e], f[e], n2);
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, d);
      const float k_rms_f = sqrtf(n2 * (1.0f / 256.0f));
      const __half k_rms_h = __float2half_rn(k_rms_f);
      const float k_rms_q = __half2float(k_rms_h);
      const float inv_rms = (k_rms_q > 1e-12f) ? __fdiv_rn(1.0f, k_rms_q) : 0.f;

      apply_signs8(f, rademacher8_bits(seed_k, 0, lane));
      fwht256_warp<true>(f, lane);

      const unsigned c0 = quant_k6_e2m3(f[0] * inv_rms);
      const unsigned c1 = quant_k6_e2m3(f[1] * inv_rms);
      const unsigned c2 = quant_k6_e2m3(f[2] * inv_rms);
      const unsigned c3 = quant_k6_e2m3(f[3] * inv_rms);
      const uint32_t hi16_0 = ((c0 >> 2) & 0xFu)
                            | (((c2 >> 2) & 0xFu) << 4)
                            | (((c1 >> 2) & 0xFu) << 8)
                            | (((c3 >> 2) & 0xFu) << 12);
      const uint32_t lo8_0  = (c0 & 3u) | ((c2 & 3u) << 2) | ((c1 & 3u) << 4) | ((c3 & 3u) << 6);

      const unsigned c4 = quant_k6_e2m3(f[4] * inv_rms);
      const unsigned c5 = quant_k6_e2m3(f[5] * inv_rms);
      const unsigned c6 = quant_k6_e2m3(f[6] * inv_rms);
      const unsigned c7 = quant_k6_e2m3(f[7] * inv_rms);
      const uint32_t hi16_1 = ((c4 >> 2) & 0xFu)
                            | (((c6 >> 2) & 0xFu) << 4)
                            | (((c5 >> 2) & 0xFu) << 8)
                            | (((c7 >> 2) & 0xFu) << 12);
      const uint32_t lo8_1  = (c4 & 3u) | ((c6 & 3u) << 2) | ((c5 & 3u) << 4) | ((c7 & 3u) << 6);

      const uint32_t hi_w = hi16_0 | (hi16_1 << 16);
      const uint16_t lo_h = (uint16_t)(lo8_0 | (lo8_1 << 8));

      *reinterpret_cast<uint32_t*>(blk_ptr + off * 128 + lane * 4) = hi_w;
      *reinterpret_cast<uint16_t*>(blk_ptr + (int64_t)page_size * 128 + off * 64 + lane * 2) = lo_h;
      if (lane == 0) {
        __half* meta = reinterpret_cast<__half*>(blk_ptr + (int64_t)page_size * 320 + off * 16);
        meta[0] = k_rms_h;
      }
      if constexpr (USE_EXACT_POOL) {
        const uint32_t w1 = __shfl_sync(0xffffffffu, hi_w, 1);
        if (lane == 0) {
          s_k0_sig = encode_sig(((uint64_t)w1 << 32) | (uint64_t)hi_w);
        }
      }
    }
  }

  if constexpr (USE_EXACT_POOL) {
    asm volatile("bar.sync 1, 64;" ::: "memory");
  }

  if (warp == 7) {
    // ---- V head: H_256(D_V * v) -> 4-bit Lloyd-Max (Regions 2, 3) [+ optional rotated ExactVPool FP8] ----
    const uint4 vv = ldg16(row_qkv + 3328 + base);
    if constexpr (WRITE_KV_OUT) {
      *reinterpret_cast<uint4*>(v_full_out + n * HD + base) = vv;
    }
    if (!valid_slot) return;

    const __half2* h2 = reinterpret_cast<const __half2*>(&vv);
    float f[8];
    float n2 = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float2 p = __half22float2(h2[e]);
      f[2 * e] = p.x * inv_v_scale;
      f[2 * e + 1] = p.y * inv_v_scale;
      n2 = fmaf(f[2 * e], f[2 * e], fmaf(f[2 * e + 1], f[2 * e + 1], n2));
    }
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, d);
    const float v_rms_f = sqrtf(n2 * (1.0f / 256.0f));
    const __half v_rms_h = __float2half_rn(v_rms_f);
    const float v_rms_q = __half2float(v_rms_h);
    const float inv_rms = (v_rms_q > 1e-12f) ? __fdiv_rn(1.0f, v_rms_q) : 0.f;

    apply_signs8(f, rademacher8_bits(seed_v, 0, lane));
    fwht256_warp<true>(f, lane);

    const unsigned v0 = quant_v4_code(f[0] * inv_rms);
    const unsigned v1 = quant_v4_code(f[1] * inv_rms);
    const unsigned v2 = quant_v4_code(f[2] * inv_rms);
    const unsigned v3 = quant_v4_code(f[3] * inv_rms);
    const uint32_t v16_0 = v0 | (v2 << 4) | (v1 << 8) | (v3 << 12);
    const unsigned v4 = quant_v4_code(f[4] * inv_rms);
    const unsigned v5 = quant_v4_code(f[5] * inv_rms);
    const unsigned v6 = quant_v4_code(f[6] * inv_rms);
    const unsigned v7 = quant_v4_code(f[7] * inv_rms);
    const uint32_t v16_1 = v4 | (v6 << 4) | (v5 << 8) | (v7 << 12);
    const uint32_t v_w = v16_0 | (v16_1 << 16);
    *reinterpret_cast<uint32_t*>(blk_ptr + (int64_t)page_size * 192 + off * 128 + lane * 4) = v_w;
    if (lane == 0) {
      __half* meta = reinterpret_cast<__half*>(blk_ptr + (int64_t)page_size * 320 + off * 16);
      meta[1] = v_rms_h;
    }

    if constexpr (USE_EXACT_POOL) {
      const int64_t pos_idx = n * pos_col_stride;
      const int pos = (int)(POS64 ? reinterpret_cast<const int64_t*>(pos_ptr)[pos_idx]
                                  : (int64_t)reinterpret_cast<const int32_t*>(pos_ptr)[pos_idx]);
      const int tiles_per_blk = page_size >> 5;
      const int sub_id = (int)blk * tiles_per_blk + (int)(off >> 5);
      const bool is_sink = (sinks > 0) && (pos >= 0) && (pos < sinks);
      bool is_rec = false;
      if (!is_sink && recent > 0 && pos >= 0) {
        if (token_seq_lens == nullptr) {
          is_rec = true;
        } else {
          const int sl = token_seq_lens[n];
          const int rec_start = max(0, (sl - recent) & ~31);
          is_rec = (pos >= rec_start);
        }
      }

      int eslot = -1;
      if (lane == 0) {
        if (is_sink || is_rec) {
          const int zone = is_sink ? 0 : 1;
          const int z_base = is_sink ? 0 : n_sink_slots;
          const int z_size = is_sink ? n_sink_slots : n_rec_slots;
          if (z_size > 0) {
            int cur_slot = atomicAdd(&exact_map[sub_id], 0);
            while (cur_slot < 0) {
              if (cur_slot == -1) {
                const int prev = atomicCAS(&exact_map[sub_id], -1, -2);
                if (prev == -1) {
                  const unsigned ticket = (unsigned)atomicAdd(&exact_cursors[zone], 1);
                  const int new_slot = z_base + (int)(ticket % (unsigned)z_size);
                  const int old_sub = atomicExch(&exact_owner[new_slot], sub_id);
                  if (old_sub >= 0 && old_sub != sub_id) {
                    atomicCAS(&exact_map[old_sub], new_slot, -1);
                  }
                  exact_sig[new_slot] = 0ULL;
                  __threadfence();
                  atomicExch(&exact_map[sub_id], new_slot);
                  cur_slot = new_slot;
                  break;
                }
                cur_slot = prev;
              } else {
                __nanosleep(32);
                cur_slot = atomicAdd(&exact_map[sub_id], 0);
              }
            }
            eslot = cur_slot;
            if ((off & 31) == 0 && eslot >= 0) {
              exact_sig[eslot] = s_k0_sig;
            }
          }
        } else {
          const int old_slot = atomicExch(&exact_map[sub_id], -1);
          if (old_slot >= 0) {
            atomicCAS(&exact_owner[old_slot], sub_id, -1);
          }
        }
      }
      eslot = __shfl_sync(0xffffffffu, eslot, 0);
      if (eslot >= 0) {
        uint8_t eb[8];
#pragma unroll
        for (int e = 0; e < 8; e++) eb[e] = f32_to_e4m3fn(f[e]);
        const uint32_t ew0 = (uint32_t)eb[0] | ((uint32_t)eb[1] << 8) | ((uint32_t)eb[2] << 16) | ((uint32_t)eb[3] << 24);
        const uint32_t ew1 = (uint32_t)eb[4] | ((uint32_t)eb[5] << 8) | ((uint32_t)eb[6] << 16) | ((uint32_t)eb[7] << 24);
        uint8_t* ev_dst = exact_v + ((int64_t)eslot * TILE + (off & 31)) * HD + base;
        *reinterpret_cast<uint2*>(ev_dst) = make_uint2(ew0, ew1);
      }
    }
  }
}

// =================================================================================================
// Op 2: attn_k6v4_mq (+ k_comb_k6v4) - Split-KV HMMA.884 K6V4 Decode/Verify Attention
// =================================================================================================
template <int NW, int RG, int NG>
struct K6V4_MQ {
  static constexpr int NT = 32 * NW * NG;
  static constexpr int D = HD / NW;           // 64 (NW=4) or 32 (NW=8)
  static constexpr int KU = D / 32;           // 2 (NW=4) or 1 (NW=8) -> 32 dims per K4_hi uint4!
  static constexpr int DQ = D / 4;            // 16 or 8
  static constexpr int DH = D / 8;            // 8 or 4
  static constexpr int NB = D / 32;           // 2 or 1
  static constexpr int VW = DH / 4;           // 2 (NW=4) or 1 (NW=8)
  static constexpr int R = 8 * RG;
  static constexpr int RGW = (RG + NW - 1) / NW;
  static constexpr bool MERGE = (NG > 1);

  static constexpr int Q_ = 0, QB = R * QS * 2;
  static constexpr int XB = NW * RG * 32 * 8 * 4;
  static constexpr int PB = R * PS * 2;
  static constexpr int AB = R * 4;
  static constexpr int KVB = 2 * TILE * 4;    // 32 float k_rms + 32 float v_rms per warp-set!
  static constexpr int SETB = XB + PB + AB + KVB, SET_ = QB;
  static constexpr int OB = R * HD * 4;       // Always usable for Sb==1 H_256 unrotation (aliases Q+SET when dead!)
  static constexpr int ML_ = (QB + NG * SETB > OB ? QB + NG * SETB : OB), MLB = NG * R * 2 * 4;
  static constexpr int RS_ = ML_ + MLB, RSB = R * 2 * 4;
  static constexpr int TB_ = RS_ + RSB, TBB = TBS * 4;
  static constexpr int MAIN = TB_ + TBB + 16;
};

template <int NG>
__device__ __forceinline__ void bar_set(int sg, int nthreads) {
  if constexpr (NG == 1) __syncthreads();
  else {
    if (sg == 0) asm volatile("bar.sync 1, %0;" ::"r"(nthreads) : "memory");
    else asm volatile("bar.sync 2, %0;" ::"r"(nthreads) : "memory");
  }
}

template <int NW, int RG, int NG, bool USE_EXACT_POOL>
__global__ void __launch_bounds__(32 * NW * NG)
k_k6v4_mq(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ kv_base, int64_t blk_stride, int page,
    const int* __restrict__ exact_map,
    const uint64_t* __restrict__ exact_sig,
    const uint8_t* __restrict__ exact_v,
    const int* __restrict__ table, int tstride, int tw,
    const int* __restrict__ lens,
    const __half* __restrict__ qkv_gate, int64_t stride_qkv,
    __half* __restrict__ out, float* __restrict__ lse,
    float* __restrict__ po, float* __restrict__ pml,
    int Q, int S, int min_tiles, float sl2, float vsc_final,
    uint32_t seed_k, uint32_t seed_v) {
  using C = K6V4_MQ<NW, RG, NG>;
  constexpr int TS = NG;
  constexpr int NT = C::NT, D = C::D, KU = C::KU, DQ = C::DQ, DH = C::DH, NB = C::NB, VW = C::VW, RGW = C::RGW;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, sg = warp / NW, wi = warp % NW;

  __half* Qs = reinterpret_cast<__half*>(sm + C::Q_);
  float* Xs = reinterpret_cast<float*>(sm + C::SET_ + sg * C::SETB);
  __half* Ps = reinterpret_cast<__half*>(sm + C::SET_ + sg * C::SETB + C::XB);
  float* As = reinterpret_cast<float*>(sm + C::SET_ + sg * C::SETB + C::XB + C::PB);
  float* Kns = reinterpret_cast<float*>(sm + C::SET_ + sg * C::SETB + C::XB + C::PB + C::AB);
  float* Vns = Kns + TILE;
  float* MLa = reinterpret_cast<float*>(sm + C::ML_);
  float* MLs = MLa + sg * C::R * 2;
  int* Ts = reinterpret_cast<int*>(sm + C::TB_);

  const int s = blockIdx.x, h = blockIdx.y, b = blockIdx.z, Hkv = gridDim.y;
  const int bh = b * Hkv + h, NR = NQ * Q;
  const int* lr = lens + (size_t)b * Q;
  auto orow = [&](int r) -> size_t { return (((size_t)b * Q + r / NQ) * Hkv + h) * NQ + r % NQ; };

  const int* tb = table + (size_t)b * tstride;
  const int tbv = tid < min(tw, TBS) ? tb[tid] : 0;
  int Lmax = 0;
#pragma unroll
  for (int i = 0; i < QMAX; i++)
    if (i < Q) Lmax = max(Lmax, lr[i]);
  if (Lmax <= 0) {
    if (s == 0) {
      for (int i = tid; i < NR * HD / 2; i += NT)
        reinterpret_cast<__half2*>(out + orow(i / (HD / 2)) * HD)[i % (HD / 2)] = __floats2half2_rn(0.f, 0.f);
      if (lse != nullptr) {
        for (int r = tid; r < NR; r += NT) lse[orow(r)] = -INFINITY;
      }
    }
    return;
  }
  const int T = (Lmax + TILE - 1) / TILE;
  const int Sb = max(1, min(S, T / (TS * min_tiles)));
  if (s >= Sb) return;
  const int t0 = (int)((long long)T * s / Sb), t1 = (int)((long long)T * (s + 1) / Sb);

  // Load Q directly in warp-per-row layout, apply D_K + H_256 once in-register, and store rotated Q into Qs!
  const unsigned sbits_k = rademacher8_bits(seed_k, h, lane);
  const int n_warps = NT >> 5;
  for (int r = warp; r < C::R; r += n_warps) {
    if (r < NR) {
      const uint4 qv = *reinterpret_cast<const uint4*>(q + orow(r) * HD + lane * 8);
      const __half2* h2 = reinterpret_cast<const __half2*>(&qv);
      float qf[8];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 p = __half22float2(h2[e]);
        qf[2 * e] = p.x;
        qf[2 * e + 1] = p.y;
      }
      apply_signs8(qf, sbits_k);
      fwht256_warp<true>(qf, lane);
      uint4 ov;
      __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; e++) oh[e] = __floats2half2_rn(qf[2 * e], qf[2 * e + 1]);
      *reinterpret_cast<uint4*>(Qs + r * QS + lane * 8) = ov;
    } else {
      *reinterpret_cast<uint4*>(Qs + r * QS + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < TBS) Ts[tid] = tbv;

  const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, l3 = lane & 3;
  const int arow = l3 + 4 * hi;
  const int r0 = (lane & 1) + 4 * hi, c0 = lane & 2;
  const int dim0 = D * wi;
  const int ktok = 8 * qp + arow;
  const int vdim = dim0 + DQ * qp + DH * hi;

  int lenA[RGW], lenB[RGW];
#pragma unroll
  for (int u = 0; u < RGW; u++) {
    const int ra = 8 * (wi + u * NW) + r0, rb = ra + 2;
    lenA[u] = ra < NR ? lr[ra / NQ] : 0;
    lenB[u] = rb < NR ? lr[rb / NQ] : 0;
  }
  __syncthreads();
  const __half* qa = Qs + arow * QS + dim0;

  // In-block region offsets (336 B/tok/head)
  const int64_t r1_off = (int64_t)page * Hkv * 128;   // K2_lo
  const int64_t r2_off = (int64_t)page * Hkv * 192;   // V4
  const int64_t r3_off = (int64_t)page * Hkv * 320;   // KV_meta ([k_rms, v_rms, ...])
  const int64_t k4_st = (int64_t)Hkv * 128;
  const int64_t k2_st = (int64_t)Hkv * 64;
  const int64_t v4_st = (int64_t)Hkv * 128;
  const int64_t meta_st = (int64_t)Hkv * 16;
  const int64_t ex_st = (int64_t)Hkv * HD;
  const int tiles_per_blk = page >> 5;

  uint4 kr_hi[KU];
  uint2 kr_lo[KU];
  float kn_reg = 0.f;
  float vn_reg = 1.f;
  unsigned vr0[8][VW];
  bool tile_exact = false;

  int pcur = -1;
  int64_t pg_cur = 0;
  const uint8_t* blk_cur = kv_base;

  auto setpage = [&](int t) {
    const int pi = t * TILE / page;
    if (pi != pcur) {
      pcur = pi;
      pg_cur = (pi < TBS) ? (int64_t)Ts[pi] : (int64_t)tb[pi];
      blk_cur = kv_base + pg_cur * blk_stride;
    }
  };

  auto ldk = [&](int t) {
    setpage(t);
    const int poff = t * TILE % page;
    const uint8_t* khi_p = blk_cur + (int64_t)(poff + ktok) * k4_st + (int64_t)h * 128 + (dim0 >> 1);
    const uint8_t* klo_p = blk_cur + r1_off + (int64_t)(poff + ktok) * k2_st + (int64_t)h * 64 + (dim0 >> 2);
#pragma unroll
    for (int i = 0; i < KU; i++) {
      kr_hi[i] = ldg16(khi_p + 16 * i);
      kr_lo[i] = ldg8(klo_p + 8 * i);
    }
    if (wi == 0) {
      const uint8_t* mp = blk_cur + r3_off + (int64_t)(poff + lane) * meta_st + (int64_t)h * 16;
      kn_reg = __half2float(__ushort_as_half(ldg2(mp)));
    }
  };

  auto ldv = [&](int t) {
    setpage(t);
    const int poff = t * TILE % page;
    int eslot = -1;
    if constexpr (USE_EXACT_POOL) {
      const int sub_id = (int)pg_cur * tiles_per_blk + (poff >> 5);
      const int cand = exact_map[sub_id];
      if (cand >= 0) {
        const uint8_t* k0_ptr = blk_cur + (int64_t)poff * k4_st + (int64_t)h * 128;
        const uint64_t es = exact_sig[cand];
        if (es != 0ULL && es == encode_sig(ldg64(k0_ptr))) {
          eslot = cand;
        }
      }
    }
    tile_exact = (eslot >= 0);
    if (tile_exact) {
      const uint8_t* ep = exact_v + ((int64_t)eslot * TILE + l3) * ex_st + (int64_t)h * HD + vdim;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const uint8_t* p = ep + (int64_t)(4 * i) * ex_st;
        if constexpr (VW == 2) {
          const uint2 v = ldg8(p);
          vr0[i][0] = v.x;
          vr0[i][1] = v.y;
        } else {
          vr0[i][0] = ldg4(p);
        }
      }
      if (wi == 0) vn_reg = 1.0f;
    } else {
      const uint8_t* v4p = blk_cur + r2_off + (int64_t)(poff + l3) * v4_st + (int64_t)h * 128 + (vdim >> 1);
#pragma unroll
      for (int i = 0; i < 8; i++) {
        if constexpr (VW == 2) {
          vr0[i][0] = ldg4(v4p + (int64_t)(4 * i) * v4_st);
        } else {
          vr0[i][0] = (unsigned)ldg2(v4p + (int64_t)(4 * i) * v4_st);
        }
      }
      if (wi == 0) {
        const uint8_t* mp = blk_cur + r3_off + (int64_t)(poff + lane) * meta_st + (int64_t)h * 16 + 2;
        vn_reg = __half2float(__ushort_as_half(ldg2(mp)));
      }
    }
  };

  int t = t0 + sg;
  if (t < t1) {
    ldk(t);
    ldv(t);
  }

  float o[RG][NB][8];
#pragma unroll
  for (int g = 0; g < RG; g++)
#pragma unroll
    for (int j = 0; j < NB; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) o[g][j][e] = 0.f;
  float m0[RGW], m2[RGW], l0[RGW], l2[RGW];
#pragma unroll
  for (int u = 0; u < RGW; u++) { m0[u] = -INFINITY; m2[u] = -INFINITY; l0[u] = 0.f; l2[u] = 0.f; }

  for (; t < t1; t += TS) {
    const int tok0 = t * TILE, tn = t + TS;
    const bool more = tn < t1;

    // Publish current tile's k_rms and v_rms into SMEM before barrier
    if (wi == 0) {
      Kns[lane] = kn_reg;
      Vns[lane] = vn_reg;
    }

    // ---- QK (Zero-SHFL pure-ALU FP6 E2M3 decode, 0 SHFL, 0 HMUL2!) ----
    float sc[RG][8], sx[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      sx[e] = 0.f;
#pragma unroll
      for (int g = 0; g < RG; g++) sc[g][e] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < KU; i++) {
      const unsigned hw[4] = {kr_hi[i].x, kr_hi[i].y, kr_hi[i].z, kr_hi[i].w};
      const unsigned lw[2] = {kr_lo[i].x, kr_lo[i].y};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const unsigned hi_w = hw[j];
        const unsigned lo_16 = (j & 1) ? (lw[j >> 1] >> 16) : (lw[j >> 1] & 0xFFFFu);
        unsigned b0, b1;
        k6x4_to_h2(hi_w & 0xFFFFu, lo_16 & 0xFFu, b0, b1);
#pragma unroll
        for (int g = 0; g < RG; g++) {
          const uint2 a = *reinterpret_cast<const uint2*>(qa + g * 8 * QS + 32 * i + 8 * j);
          mma_rc((RG == 1 && (j & 1)) ? sx : sc[g], a.x, a.y, b0, b1);
        }
        k6x4_to_h2(hi_w >> 16, lo_16 >> 8, b0, b1);
#pragma unroll
        for (int g = 0; g < RG; g++) {
          const uint2 a = *reinterpret_cast<const uint2*>(qa + g * 8 * QS + 32 * i + 8 * j + 4);
          mma_rc((RG == 1 && (j & 1)) ? sx : sc[g], a.x, a.y, b0, b1);
        }
      }
    }
    if (more) ldk(tn);
    if constexpr (RG == 1) {
#pragma unroll
      for (int e = 0; e < 8; e++) sc[0][e] += sx[e];
    }
#pragma unroll
    for (int g = 0; g < RG; g++) {
      float* xw = Xs + ((wi * RG + g) * 32 + lane) * 8;
      *reinterpret_cast<float4*>(xw) = make_float4(sc[g][0], sc[g][1], sc[g][2], sc[g][3]);
      *reinterpret_cast<float4*>(xw + 4) = make_float4(sc[g][4], sc[g][5], sc[g][6], sc[g][7]);
    }
    bar_set<NG>(sg, 32 * NW);

    // ---- Softmax (folds scalar Kns[tok] into logits and Vns[tok] into Ps!) ----
#pragma unroll
    for (int u = 0; u < RGW; u++) {
      const int g = wi + u * NW;
      if (g < RG) {
        float sv[8];
        {
          const float* x = Xs + (g * 32 + lane) * 8;
          const float4 a = *reinterpret_cast<const float4*>(x), c = *reinterpret_cast<const float4*>(x + 4);
          sv[0] = a.x; sv[1] = a.y; sv[2] = a.z; sv[3] = a.w; sv[4] = c.x; sv[5] = c.y; sv[6] = c.z; sv[7] = c.w;
        }
#pragma unroll
        for (int w2 = 1; w2 < NW; w2++) {
          const float* x = Xs + ((w2 * RG + g) * 32 + lane) * 8;
          const float4 a = *reinterpret_cast<const float4*>(x), c = *reinterpret_cast<const float4*>(x + 4);
          sv[0] += a.x; sv[1] += a.y; sv[2] += a.z; sv[3] += a.w; sv[4] += c.x; sv[5] += c.y; sv[6] += c.z; sv[7] += c.w;
        }
        const int pc = 8 * qp + c0;
        const int cb = tok0 + pc;
        const float kn0 = Kns[pc], kn1 = Kns[pc + 1], kn4 = Kns[pc + 4], kn5 = Kns[pc + 5];
        const float knv[8] = {kn0, kn1, kn0, kn1, kn4, kn5, kn4, kn5};
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int col = cb + (e & 1) + (e & 4);
          sv[e] = col < ((e & 2) ? lenB[u] : lenA[u]) ? (sv[e] * sl2 * knv[e]) : -INFINITY;
        }
        float x0 = fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), x2 = fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7]));
#pragma unroll
        for (int d = 2; d <= 8; d <<= 1) {
          x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, d));
          x2 = fmaxf(x2, __shfl_xor_sync(0xffffffffu, x2, d));
        }
        const float n0 = fmaxf(m0[u], x0), n2 = fmaxf(m2[u], x2);
        const float a0 = m0[u] == -INFINITY ? 0.f : ex2(m0[u] - n0), a2 = m2[u] == -INFINITY ? 0.f : ex2(m2[u] - n2);
        const float z0 = n0 == -INFINITY ? 0.f : n0, z2 = n2 == -INFINITY ? 0.f : n2;
        float p[8];
#pragma unroll
        for (int e = 0; e < 8; e++) p[e] = ex2(sv[e] - ((e & 2) ? z2 : z0));
        l0[u] = l0[u] * a0 + (p[0] + p[1]) + (p[4] + p[5]);
        l2[u] = l2[u] * a2 + (p[2] + p[3]) + (p[6] + p[7]);
        m0[u] = n0; m2[u] = n2;

        const float vn0 = Vns[pc], vn1 = Vns[pc + 1], vn4 = Vns[pc + 4], vn5 = Vns[pc + 5];
        __half* Pg = Ps + g * 8 * PS;
        *reinterpret_cast<__half2*>(Pg + r0 * PS + pc) = __floats2half2_rn(p[0] * vn0, p[1] * vn1);
        *reinterpret_cast<__half2*>(Pg + r0 * PS + pc + 4) = __floats2half2_rn(p[4] * vn4, p[5] * vn5);
        *reinterpret_cast<__half2*>(Pg + (r0 + 2) * PS + pc) = __floats2half2_rn(p[2] * vn0, p[3] * vn1);
        *reinterpret_cast<__half2*>(Pg + (r0 + 2) * PS + pc + 4) = __floats2half2_rn(p[6] * vn4, p[7] * vn5);
        if ((lane & 14) == 0) { As[g * 8 + r0] = a0; As[g * 8 + r0 + 2] = a2; }
      }
    }
    bar_set<NG>(sg, 32 * NW);

    // ---- PV (either ExactVPool FP8 or zero-HMUL2 V4 Lloyd-Max!) ----
#pragma unroll
    for (int g = 0; g < RG; g++) {
      const float a0 = As[g * 8 + r0], a2 = As[g * 8 + r0 + 2];
#pragma unroll
      for (int j = 0; j < NB; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) o[g][j][e] *= (e & 2) ? a2 : a0;
    }
    if (tile_exact) {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        uint2 a[RG];
#pragma unroll
        for (int g = 0; g < RG; g++) a[g] = *reinterpret_cast<const uint2*>(Ps + (g * 8 + arow) * PS + 4 * i);
#pragma unroll
        for (int j = 0; j < NB; j++) {
          unsigned b0, b1;
          e4m3x4_unit(vr0[i][j], b0, b1);
#pragma unroll
          for (int g = 0; g < RG; g++) mma_rr(o[g][j], a[g].x, a[g].y, b0, b1);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) {
        uint2 a[RG];
#pragma unroll
        for (int g = 0; g < RG; g++) a[g] = *reinterpret_cast<const uint2*>(Ps + (g * 8 + arow) * PS + 4 * i);
        const unsigned vw = vr0[i][0];
        unsigned b0, b1;
        v4x4_to_h2(vw & 0xFFFFu, b0, b1);
#pragma unroll
        for (int g = 0; g < RG; g++) mma_rr(o[g][0], a[g].x, a[g].y, b0, b1);
        if constexpr (NB == 2) {
          v4x4_to_h2(vw >> 16, b0, b1);
#pragma unroll
          for (int g = 0; g < RG; g++) mma_rr(o[g][1], a[g].x, a[g].y, b0, b1);
        }
      }
    }
    if (more) ldv(tn);
  }

  // ---- Finalize per-set row sums ----
#pragma unroll
  for (int u = 0; u < RGW; u++) {
    const int g = wi + u * NW;
    if (g < RG) {
#pragma unroll
      for (int d = 2; d <= 8; d <<= 1) {
        l0[u] += __shfl_xor_sync(0xffffffffu, l0[u], d);
        l2[u] += __shfl_xor_sync(0xffffffffu, l2[u], d);
      }
      if ((lane & 14) == 0) {
        MLs[(g * 8 + r0) * 2] = m0[u]; MLs[(g * 8 + r0) * 2 + 1] = l0[u];
        MLs[(g * 8 + r0 + 2) * 2] = m2[u]; MLs[(g * 8 + r0 + 2) * 2 + 1] = l2[u];
      }
    }
  }
  __syncthreads();

  const int SG = gridDim.x;
  float* pob = po + ((size_t)bh * SG + s) * NR * HD;
  float* pmb = pml + ((size_t)bh * SG + s) * NR * 2;
  float* Os = reinterpret_cast<float*>(sm);
  float* RSs = reinterpret_cast<float*>(sm + C::RS_);

  if constexpr (!C::MERGE) {
    if (Sb > 1) {
#pragma unroll
      for (int g = 0; g < RG; g++)
#pragma unroll
        for (int sr = 0; sr < 2; sr++) {
          const int row = g * 8 + r0 + 2 * sr;
          if (row < NR) {
#pragma unroll
            for (int j = 0; j < NB; j++) {
              const int dlo = dim0 + DQ * qp + 4 * j + c0;
              __stcg(reinterpret_cast<float2*>(pob + row * HD + dlo), make_float2(o[g][j][2 * sr], o[g][j][2 * sr + 1]));
              __stcg(reinterpret_cast<float2*>(pob + row * HD + dlo + DH), make_float2(o[g][j][4 + 2 * sr], o[g][j][5 + 2 * sr]));
            }
          }
        }
      for (int i = tid; i < NR * 2; i += NT) __stcg(pmb + i, MLa[i]);
      return;
    }
    // Sb == 1: scatter partial o into dead Os in SMEM, then 1 warp/row runs exact H_256 + D_V + gate!
#pragma unroll
    for (int g = 0; g < RG; g++)
#pragma unroll
      for (int sr = 0; sr < 2; sr++) {
        const int row = g * 8 + r0 + 2 * sr;
        if (row < NR) {
#pragma unroll
          for (int j = 0; j < NB; j++) {
            const int dlo = dim0 + DQ * qp + 4 * j + c0;
            *reinterpret_cast<float2*>(Os + row * HD + dlo) = make_float2(o[g][j][2 * sr], o[g][j][2 * sr + 1]);
            *reinterpret_cast<float2*>(Os + row * HD + dlo + DH) = make_float2(o[g][j][4 + 2 * sr], o[g][j][5 + 2 * sr]);
          }
        }
      }
    __syncthreads();
    const unsigned sbits_v = rademacher8_bits(seed_v, h, lane);
    for (int row = warp; row < NR; row += n_warps) {
      const float l = MLa[row * 2 + 1], fscale = l > 0.f ? (vsc_final / l) : 0.f;
      const int tok = b * Q + row / NQ;
      const int h_q = row % NQ;
      const float* src = Os + row * HD + lane * 8;
      float4 a = *reinterpret_cast<const float4*>(src);
      float4 c = *reinterpret_cast<const float4*>(src + 4);
      float fv[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
      fwht256_warp<false>(fv, lane);   // 1/sqrt(256) already folded into vsc_final!
      apply_signs8(fv, sbits_v);
      __half2* dst = reinterpret_cast<__half2*>(out + orow(row) * HD + lane * 8);
      dst[0] = maybe_gate_h2(fv[0] * fscale, fv[1] * fscale, qkv_gate, stride_qkv, tok, h_q, lane * 8);
      dst[1] = maybe_gate_h2(fv[2] * fscale, fv[3] * fscale, qkv_gate, stride_qkv, tok, h_q, lane * 8 + 2);
      dst[2] = maybe_gate_h2(fv[4] * fscale, fv[5] * fscale, qkv_gate, stride_qkv, tok, h_q, lane * 8 + 4);
      dst[3] = maybe_gate_h2(fv[6] * fscale, fv[7] * fscale, qkv_gate, stride_qkv, tok, h_q, lane * 8 + 6);
    }
    if (lse != nullptr) {
      constexpr float LN2 = 0.6931471805599453f;
      for (int r = tid; r < NR; r += NT) {
        const float M = MLa[r * 2], L = MLa[r * 2 + 1];
        lse[orow(r)] = (L > 0.f) ? (M + log2f(L)) * LN2 : -INFINITY;
      }
    }
  } else {
    float fr[RG][2];
#pragma unroll
    for (int g = 0; g < RG; g++)
#pragma unroll
      for (int sr = 0; sr < 2; sr++) {
        const int row = g * 8 + r0 + 2 * sr;
        float M = -INFINITY;
#pragma unroll
        for (int k = 0; k < NG; k++) M = fmaxf(M, MLa[(k * C::R + row) * 2]);
        const float mk = MLs[row * 2];
        fr[g][sr] = mk == -INFINITY ? 0.f : ex2(mk - M);
      }
#pragma unroll
    for (int k = 0; k < NG; k++) {
      if (sg == k) {
#pragma unroll
        for (int g = 0; g < RG; g++)
#pragma unroll
          for (int sr = 0; sr < 2; sr++) {
            const int row = g * 8 + r0 + 2 * sr;
            if (row < NR) {
              const float f = fr[g][sr];
#pragma unroll
              for (int j = 0; j < NB; j++) {
                const int dlo = dim0 + DQ * qp + 4 * j + c0;
                float2* d0 = reinterpret_cast<float2*>(Os + row * HD + dlo);
                float2* d1 = reinterpret_cast<float2*>(Os + row * HD + dlo + DH);
                float2 v0 = make_float2(o[g][j][2 * sr] * f, o[g][j][2 * sr + 1] * f);
                float2 v1 = make_float2(o[g][j][4 + 2 * sr] * f, o[g][j][5 + 2 * sr] * f);
                if (k > 0) { const float2 u0 = *d0, u1 = *d1; v0.x += u0.x; v0.y += u0.y; v1.x += u1.x; v1.y += u1.y; }
                *d0 = v0; *d1 = v1;
              }
            }
          }
      }
      __syncthreads();
    }
    for (int r = tid; r < NR; r += NT) {
      float M = -INFINITY, Lt = 0.f;
#pragma unroll
      for (int k = 0; k < NG; k++) M = fmaxf(M, MLa[(k * C::R + r) * 2]);
#pragma unroll
      for (int k = 0; k < NG; k++) {
        const float mk = MLa[(k * C::R + r) * 2];
        if (mk != -INFINITY) Lt += MLa[(k * C::R + r) * 2 + 1] * ex2(mk - M);
      }
      RSs[2 * r] = M; RSs[2 * r + 1] = Lt;
    }
    __syncthreads();
    if (Sb == 1) {
      const unsigned sbits_v = rademacher8_bits(seed_v, h, lane);
      for (int row = warp; row < NR; row += n_warps) {
        const float l = RSs[2 * row + 1], fscale = l > 0.f ? (vsc_final / l) : 0.f;
        const int tok = b * Q + row / NQ;
        const int h_q = row % NQ;
        const float* src = Os + row * HD + lane * 8;
        float4 a = *reinterpret_cast<const float4*>(src);
        float4 c = *reinterpret_cast<const float4*>(src + 4);
        float fv[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        fwht256_warp<false>(fv, lane);
        apply_signs8(fv, sbits_v);
        __half2* dst = reinterpret_cast<__half2*>(out + orow(row) * HD + lane * 8);
        dst[0] = maybe_gate_h2(fv[0] * fscale, fv[1] * fscale, qkv_gate, stride_qkv, tok, h_q, lane * 8);
        dst[1] = maybe_gate_h2(fv[2] * fscale, fv[3] * fscale, qkv_gate, stride_qkv, tok, h_q, lane * 8 + 2);
        dst[2] = maybe_gate_h2(fv[4] * fscale, fv[5] * fscale, qkv_gate, stride_qkv, tok, h_q, lane * 8 + 4);
        dst[3] = maybe_gate_h2(fv[6] * fscale, fv[7] * fscale, qkv_gate, stride_qkv, tok, h_q, lane * 8 + 6);
      }
      if (lse != nullptr) {
        constexpr float LN2 = 0.6931471805599453f;
        for (int r = tid; r < NR; r += NT) {
          const float M = RSs[2 * r], L = RSs[2 * r + 1];
          lse[orow(r)] = (L > 0.f) ? (M + log2f(L)) * LN2 : -INFINITY;
        }
      }
      return;
    }
    for (int i = tid; i < NR * HD / 4; i += NT)
      __stcg(reinterpret_cast<float4*>(pob) + i, *reinterpret_cast<const float4*>(Os + 4 * i));
    for (int i = tid; i < NR * 2; i += NT) __stcg(pmb + i, RSs[i]);
  }
}

// Separate deterministic combine kernel (1 warp owns 1 complete 256-dim row -> zero-SMEM H_256 + D_V + gate!)
__global__ void __launch_bounds__(128)
k_comb_k6v4(const float* __restrict__ po, const float* __restrict__ pml, const int* __restrict__ lens,
            const __half* __restrict__ qkv_gate, int64_t stride_qkv,
            __half* __restrict__ out, float* __restrict__ lse,
            int Q, int S, int SG, int ts_mt, float vsc_final, uint32_t seed_v) {
  constexpr float LN2 = 0.6931471805599453f;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = (int)blockIdx.x * 4 + warp;
  const int h = blockIdx.y, b = blockIdx.z, Hkv = gridDim.y;
  const int NR = NQ * Q;
  if (row >= NR) return;

  const int* lr = lens + (size_t)b * Q;
  int Lmax = 0;
  for (int i = 0; i < Q; i++) Lmax = max(Lmax, lr[i]);
  if (Lmax <= 0) return;
  const int T = (Lmax + TILE - 1) / TILE;
  const int Sb = max(1, min(S, T / ts_mt));
  if (Sb == 1) return;

  const int bh = b * Hkv + h;
  const float* pm = pml + (size_t)bh * SG * NR * 2;
  const float* src_row = po + ((size_t)bh * SG * NR + row) * HD;

  float M = -INFINITY;
  for (int k = lane; k < Sb; k += 32) M = fmaxf(M, __ldcg(pm + 2 * (k * NR + row)));
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, d));
  const float Mz = (M == -INFINITY) ? 0.f : M;

  float Lt = 0.f;
  for (int k = lane; k < Sb; k += 32) {
    const float mk = __ldcg(pm + 2 * (k * NR + row));
    const float lk = __ldcg(pm + 2 * (k * NR + row) + 1);
    if (mk != -INFINITY) Lt += lk * ex2(mk - Mz);
  }
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) Lt += __shfl_xor_sync(0xffffffffu, Lt, d);

  const size_t orow_idx = (((size_t)b * Q + row / NQ) * Hkv + h) * NQ + row % NQ;
  if (lse != nullptr && lane == 0) {
    lse[orow_idx] = (Lt > 0.f) ? (Mz + log2f(Lt)) * LN2 : -INFINITY;
  }
  const float inv_l = (Lt > 0.f) ? (vsc_final / Lt) : 0.f;
  const int tok = b * Q + row / NQ;
  const int h_q = row % NQ;
  const int col = lane * 8;
  __half* ob = out + orow_idx * HD + col;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int sb = 0; sb < Sb; sb += 32) {
    const int idx = sb + lane;
    float wk_lane = 0.f;
    if (idx < Sb) {
      const float mk = __ldcg(pm + 2 * (idx * NR + row));
      if (mk != -INFINITY) wk_lane = ex2(mk - Mz) * inv_l;
    }
    const int nk = min(32, Sb - sb);
    for (int u = 0; u < nk; u++) {
      const float wk = __shfl_sync(0xffffffffu, wk_lane, u);
      if (wk > 0.f) {
        const float* sp = src_row + (size_t)(sb + u) * NR * HD + col;
        const float4 v0 = __ldcg(reinterpret_cast<const float4*>(sp));
        const float4 v1 = __ldcg(reinterpret_cast<const float4*>(sp + 4));
        acc[0] = fmaf(wk, v0.x, acc[0]); acc[1] = fmaf(wk, v0.y, acc[1]);
        acc[2] = fmaf(wk, v0.z, acc[2]); acc[3] = fmaf(wk, v0.w, acc[3]);
        acc[4] = fmaf(wk, v1.x, acc[4]); acc[5] = fmaf(wk, v1.y, acc[5]);
        acc[6] = fmaf(wk, v1.z, acc[6]); acc[7] = fmaf(wk, v1.w, acc[7]);
      }
    }
  }

  fwht256_warp<false>(acc, lane);   // 1/sqrt(256) already folded into vsc_final!
  apply_signs8(acc, rademacher8_bits(seed_v, h, lane));

  __half2* d = reinterpret_cast<__half2*>(ob);
  d[0] = maybe_gate_h2(acc[0], acc[1], qkv_gate, stride_qkv, tok, h_q, col);
  d[1] = maybe_gate_h2(acc[2], acc[3], qkv_gate, stride_qkv, tok, h_q, col + 2);
  d[2] = maybe_gate_h2(acc[4], acc[5], qkv_gate, stride_qkv, tok, h_q, col + 4);
  d[3] = maybe_gate_h2(acc[6], acc[7], qkv_gate, stride_qkv, tok, h_q, col + 6);
}

// =================================================================================================
// Op 3: k6v4_gather_dequant (Route B2 warm / chunked prefill -> rotated or unrotated FP16 K & V)
// =================================================================================================
template <bool USE_EXACT_POOL, bool ROTATED>
__global__ void __launch_bounds__(128)
k_k6v4_gather_dequant(
    const uint8_t* __restrict__ kv_base, int64_t blk_stride, int page_size, int num_blocks, int Hkv,
    const int* __restrict__ exact_map, const uint64_t* __restrict__ exact_sig, const uint8_t* __restrict__ exact_v,
    const int* __restrict__ block_table, int tb_stride, int max_blocks,
    const int* __restrict__ seq_lens, const int* __restrict__ cu_seq_lens,
    __half* __restrict__ out_k, __half* __restrict__ out_v,
    int B, int64_t total_kv, float k_scale, float v_scale, uint32_t seed_k, uint32_t seed_v) {
  const int64_t warp_id = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp_id >= total_kv * (int64_t)Hkv) return;

  const int64_t gtok = warp_id / Hkv;
  const int h = (int)(warp_id % Hkv);
  if (gtok >= (int64_t)cu_seq_lens[B]) return;

  int lo = 0, hi = B;
  while (lo + 1 < hi) {
    const int mid = (lo + hi) >> 1;
    if (cu_seq_lens[mid] <= (int)gtok) lo = mid;
    else hi = mid;
  }
  const int b = lo;
  const int tok = (int)gtok - cu_seq_lens[b];
  if (tok < 0 || tok >= seq_lens[b]) return;

  const int blk_idx = tok / page_size;
  if (blk_idx >= max_blocks) return;
  const int pg = block_table[(int64_t)b * tb_stride + blk_idx];
  if (pg < 0 || pg >= num_blocks) return;
  const int off = tok % page_size;

  const uint8_t* blk_ptr = kv_base + (int64_t)pg * blk_stride;
  const int64_t r1_off = (int64_t)page_size * Hkv * 128;
  const int64_t r2_off = (int64_t)page_size * Hkv * 192;
  const int64_t r3_off = (int64_t)page_size * Hkv * 320;
  const int64_t k4_st = (int64_t)Hkv * 128;
  const int64_t k2_st = (int64_t)Hkv * 64;
  const int64_t v4_st = (int64_t)Hkv * 128;
  const int64_t meta_st = (int64_t)Hkv * 16;
  const int64_t ex_st = (int64_t)Hkv * HD;

  const uint8_t* mp = blk_ptr + r3_off + (int64_t)off * meta_st + (int64_t)h * 16;
  const float k_rms_s = __half2float(__ushort_as_half(ldg2(mp))) * k_scale * E2M3_SMEM_SCALE;
  const float v_rms = __half2float(__ushort_as_half(ldg2(mp + 2))) * v_scale;

  // 1. Dequantize K6 (FP6 E2M3 zero-SHFL) [+ inverse H_256 + D_K when !ROTATED]
  const uint32_t hi_w = ldg4(blk_ptr + (int64_t)off * k4_st + (int64_t)h * 128 + lane * 4);
  const uint32_t lo_h = (uint32_t)ldg2(blk_ptr + r1_off + (int64_t)off * k2_st + (int64_t)h * 64 + lane * 2);
  constexpr unsigned H4096 = 0x6C006C00u;
  unsigned kb0, kb1, kb2, kb3;
  k6x4_to_h2(hi_w & 0xFFFFu, lo_h & 0xFFu, kb0, kb1);
  k6x4_to_h2(hi_w >> 16, lo_h >> 8, kb2, kb3);
  kb0 = hmul2u(kb0, H4096);
  kb1 = hmul2u(kb1, H4096);
  kb2 = hmul2u(kb2, H4096);
  kb3 = hmul2u(kb3, H4096);
  const float2 kp0 = __half22float2(*reinterpret_cast<const __half2*>(&kb0));
  const float2 kp1 = __half22float2(*reinterpret_cast<const __half2*>(&kb1));
  const float2 kp2 = __half22float2(*reinterpret_cast<const __half2*>(&kb2));
  const float2 kp3 = __half22float2(*reinterpret_cast<const __half2*>(&kb3));
  float fk[8] = {
      kp0.x * k_rms_s, kp0.y * k_rms_s, kp1.x * k_rms_s, kp1.y * k_rms_s,
      kp2.x * k_rms_s, kp2.y * k_rms_s, kp3.x * k_rms_s, kp3.y * k_rms_s,
  };
  if constexpr (!ROTATED) {
    fwht256_warp<true>(fk, lane);
    apply_signs8(fk, rademacher8_bits(seed_k, h, lane));
  }
  uint4 ok_v;
  __half2* ok = reinterpret_cast<__half2*>(&ok_v);
  ok[0] = __floats2half2_rn(fk[0], fk[1]);
  ok[1] = __floats2half2_rn(fk[2], fk[3]);
  ok[2] = __floats2half2_rn(fk[4], fk[5]);
  ok[3] = __floats2half2_rn(fk[6], fk[7]);
  *reinterpret_cast<uint4*>(out_k + warp_id * HD + lane * 8) = ok_v;

  // 2. Dequantize V (ExactVPool FP8 if hit+sig-match, else zero-SHFL poly V4) [+ inverse H_256 + D_V when !ROTATED]
  int eslot = -1;
  if constexpr (USE_EXACT_POOL) {
    const int sub_id = pg * (page_size >> 5) + (off >> 5);
    const int cand = exact_map[sub_id];
    if (cand >= 0) {
      const uint8_t* k0_ptr = blk_ptr + (int64_t)(off & ~31) * k4_st + (int64_t)h * 128;
      const uint64_t es = exact_sig[cand];
      if (es != 0ULL && es == encode_sig(ldg64(k0_ptr))) eslot = cand;
    }
  }

  float fv[8];
  if (eslot >= 0) {
    const uint8_t* ep = exact_v + ((int64_t)eslot * TILE + (off & 31)) * ex_st + (int64_t)h * HD + lane * 8;
    const uint2 ew = ldg8(ep);
    unsigned vl0, vh0, vl1, vh1;
    e4m3x4_unit(ew.x, vl0, vh0);
    e4m3x4_unit(ew.y, vl1, vh1);
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&vl0));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&vh0));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&vl1));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&vh1));
    fv[0] = p0.x * v_scale; fv[1] = p0.y * v_scale; fv[2] = p1.x * v_scale; fv[3] = p1.y * v_scale;
    fv[4] = p2.x * v_scale; fv[5] = p2.y * v_scale; fv[6] = p3.x * v_scale; fv[7] = p3.y * v_scale;
  } else {
    const uint32_t vw = ldg4(blk_ptr + r2_off + (int64_t)off * v4_st + (int64_t)h * 128 + lane * 4);
    unsigned vb0, vb1, vb2, vb3;
    v4x4_to_h2(vw & 0xFFFFu, vb0, vb1);
    v4x4_to_h2(vw >> 16, vb2, vb3);
    const float2 vp0 = __half22float2(*reinterpret_cast<const __half2*>(&vb0));
    const float2 vp1 = __half22float2(*reinterpret_cast<const __half2*>(&vb1));
    const float2 vp2 = __half22float2(*reinterpret_cast<const __half2*>(&vb2));
    const float2 vp3 = __half22float2(*reinterpret_cast<const __half2*>(&vb3));
    fv[0] = vp0.x * v_rms; fv[1] = vp0.y * v_rms; fv[2] = vp1.x * v_rms; fv[3] = vp1.y * v_rms;
    fv[4] = vp2.x * v_rms; fv[5] = vp2.y * v_rms; fv[6] = vp3.x * v_rms; fv[7] = vp3.y * v_rms;
  }
  if constexpr (!ROTATED) {
    fwht256_warp<true>(fv, lane);
    apply_signs8(fv, rademacher8_bits(seed_v, h, lane));
  }
  uint4 ov_v;
  __half2* ov = reinterpret_cast<__half2*>(&ov_v);
  ov[0] = __floats2half2_rn(fv[0], fv[1]);
  ov[1] = __floats2half2_rn(fv[2], fv[3]);
  ov[2] = __floats2half2_rn(fv[4], fv[5]);
  ov[3] = __floats2half2_rn(fv[6], fv[7]);
  *reinterpret_cast<uint4*>(out_v + warp_id * HD + lane * 8) = ov_v;
}

// =================================================================================================
// Op 4: k6v4_gate_only (supports out == attn_tmp in-place!)
// =================================================================================================
__global__ void __launch_bounds__(192)
k_k6v4_gate_only(const __half* attn_tmp, const __half* __restrict__ qkv, int64_t stride_qkv, __half* out) {
  const int64_t n = (int64_t)blockIdx.x;
  const int h = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int off = lane * 8;
  const uint4 av = *reinterpret_cast<const uint4*>(attn_tmp + (n * NQ + h) * HD + off);
  const uint4 gv = ldg16(qkv + n * stride_qkv + h * 512 + 256 + off);
  const __half2* ah = reinterpret_cast<const __half2*>(&av);
  const __half2* gh = reinterpret_cast<const __half2*>(&gv);
  uint4 ov;
  __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const float2 af = __half22float2(ah[e]);
    const float2 gf = __half22float2(gh[e]);
    oh[e] = __floats2half2_rn(af.x * sigm_f32(gf.x), af.y * sigm_f32(gf.y));
  }
  *reinterpret_cast<uint4*>(out + (n * NQ + h) * HD + off) = ov;
}

// =================================================================================================
// Op 5: k6v4_rot_q (applies D_K then H_256 to [M, 6, 256] FP16 queries; supports q_out == q_in!)
// =================================================================================================
__global__ void __launch_bounds__(192)
k_k6v4_rot_q(const __half* q_in, __half* q_out, uint32_t seed_k) {
  const int64_t n = (int64_t)blockIdx.x;
  const int h_q = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int off = lane * 8;
  const uint4 qv = *reinterpret_cast<const uint4*>(q_in + (n * NQ + h_q) * HD + off);
  const __half2* qh = reinterpret_cast<const __half2*>(&qv);
  float f[8];
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const float2 p = __half22float2(qh[e]);
    f[2 * e] = p.x;
    f[2 * e + 1] = p.y;
  }
  apply_signs8(f, rademacher8_bits(seed_k, 0, lane));
  fwht256_warp<true>(f, lane);
  uint4 ov;
  __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; e++) oh[e] = __floats2half2_rn(f[2 * e], f[2 * e + 1]);
  *reinterpret_cast<uint4*>(q_out + (n * NQ + h_q) * HD + off) = ov;
}

// =================================================================================================
// Op 6: k6v4_unrot_gate (applies H_256 then D_V + fused sigmoid(gate); supports out == attn_rot!)
// =================================================================================================
__global__ void __launch_bounds__(192)
k_k6v4_unrot_gate(const __half* attn_rot, const __half* __restrict__ qkv, int64_t stride_qkv,
                  __half* out, uint32_t seed_v) {
  const int64_t n = (int64_t)blockIdx.x;
  const int h_q = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int off = lane * 8;
  const uint4 av = *reinterpret_cast<const uint4*>(attn_rot + (n * NQ + h_q) * HD + off);
  const __half2* ah = reinterpret_cast<const __half2*>(&av);
  float f[8];
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const float2 p = __half22float2(ah[e]);
    f[2 * e] = p.x;
    f[2 * e + 1] = p.y;
  }
  fwht256_warp<true>(f, lane);
  apply_signs8(f, rademacher8_bits(seed_v, 0, lane));
  const uint4 gv = ldg16(qkv + n * stride_qkv + h_q * 512 + 256 + off);
  const __half2* gh = reinterpret_cast<const __half2*>(&gv);
  uint4 ov;
  __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const float2 gf = __half22float2(gh[e]);
    oh[e] = __floats2half2_rn(f[2 * e] * sigm_f32(gf.x), f[2 * e + 1] * sigm_f32(gf.y));
  }
  *reinterpret_cast<uint4*>(out + (n * NQ + h_q) * HD + off) = ov;
}

// ---- Capacity / split planning (cached once per device; 100% CUDA-graph safe) ----
constexpr int MAX_DEVS = 32;
struct DevCaps {
  std::once_flag once;
  int sms = 80;
  int cap[8][2] = {};   // [cfg_idx 0..7][use_exact 0..1]
};
DevCaps g_caps[MAX_DEVS];

static inline int cfg_for_q(int Q) {
  if (Q == 1) return 0;
  if (Q == 2) return 1;
  if (Q == 3) return 2;
  if (Q <= 5) return 4;
  if (Q == 6) return 5;
  return 6;
}

template <int NW, int RG, int NG, bool EX>
static int init_one_kernel(int sms) {
  auto f = k_k6v4_mq<NW, RG, NG, EX>;
  constexpr int smem = K6V4_MQ<NW, RG, NG>::MAIN;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  int occ = 1;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, 32 * NW * NG, smem);
  return std::max(1, occ * sms);
}

static void ensure_init(int dev) {
  TORCH_CHECK(dev >= 0 && dev < MAX_DEVS, "attn_k6v4_mq: invalid dev ", dev);
  std::call_once(g_caps[dev].once, [dev]() {
    int prev = 0;
    cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    int sms = 80;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    g_caps[dev].sms = sms;
    auto reg_mode = [&](int m, auto tag_e) {
      constexpr bool E = decltype(tag_e)::value;
      g_caps[dev].cap[0][m] = init_one_kernel<4, 1, 2, E>(sms);
      g_caps[dev].cap[1][m] = init_one_kernel<4, 2, 1, E>(sms);
      g_caps[dev].cap[2][m] = init_one_kernel<4, 3, 2, E>(sms);
      g_caps[dev].cap[3][m] = init_one_kernel<4, 3, 1, E>(sms);
      g_caps[dev].cap[4][m] = init_one_kernel<4, 4, 2, E>(sms);
      g_caps[dev].cap[5][m] = init_one_kernel<8, 5, 1, E>(sms);
      g_caps[dev].cap[6][m] = init_one_kernel<8, 6, 1, E>(sms);
      g_caps[dev].cap[7][m] = init_one_kernel<4, 1, 1, E>(sms);
    };
    reg_mode(0, std::false_type{});
    reg_mode(1, std::true_type{});
    if (prev != dev) cudaSetDevice(prev);
  });
}

static int plan_splits_dev(int dev, int64_t bh, int S, int Q, bool use_exact) {
  ensure_init(dev);
  S = std::max(1, std::min(S, SMAX));
  if (S > 1 && bh > 0) {
    const int cfg = cfg_for_q(Q);
    const int m = use_exact ? 1 : 0;
    const int cap = g_caps[dev].cap[cfg][m];
    if (bh * S > cap) S = std::max<int64_t>(1, cap / bh);
  }
  return S;
}

template <int NW, int RG, int NG, bool USE_EXACT>
static void launch_k6v4(
    const __half* q_ptr, const uint8_t* kv_base, int64_t blk_stride, int page,
    const int* exact_map, const uint64_t* exact_sig, const uint8_t* exact_v,
    const int* table, int tstride, int tw, const int* lens,
    const __half* qkv_gate, int64_t stride_qkv,
    __half* out, float* lse, float* po, float* pml,
    int B, int Hkv, int Q, int S, int min_tiles, float sl2, float vsc_final,
    uint32_t seed_k, uint32_t seed_v, cudaStream_t st) {
  constexpr int smem = K6V4_MQ<NW, RG, NG>::MAIN;
  dim3 grid(S, Hkv, B);
  k_k6v4_mq<NW, RG, NG, USE_EXACT><<<grid, 32 * NW * NG, smem, st>>>(
      q_ptr, kv_base, blk_stride, page, exact_map, exact_sig, exact_v,
      table, tstride, tw, lens, qkv_gate, stride_qkv, out, lse, po, pml,
      Q, S, min_tiles, sl2, vsc_final, seed_k, seed_v);
  if (S > 1) {
    const int NR = NQ * Q;
    dim3 cgrid((NR + 3) / 4, Hkv, B);
    k_comb_k6v4<<<cgrid, 128, 0, st>>>(
        po, pml, lens, qkv_gate, stride_qkv, out, lse, Q, S, S, NG * min_tiles, vsc_final, seed_v);
  }
}

static void check_k6v4_cache_pair(const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                                  const char* fn, int64_t& num_blocks, int64_t& page, int64_t& Hkv,
                                  int64_t& blk_stride) {
  TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda(), fn, ": caches must be CUDA tensors");
  TORCH_CHECK(k_cache.dtype() == torch::kUInt8 && v_cache.dtype() == torch::kUInt8, fn, ": caches must be uint8");
  TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes(), fn,
              ": k_cache and v_cache must have identical 4D shapes");
  TORCH_CHECK(k_cache.size(3) == HALF_B && k_cache.stride(3) == 1 && v_cache.stride(3) == 1, fn,
              ": require head_size=168 (336 B/tok K6V4) and dense stride 1");
  num_blocks = k_cache.size(0);
  page = k_cache.size(1);
  Hkv = k_cache.size(2);
  TORCH_CHECK(page > 0 && (page % TILE) == 0, fn, ": page size must be a positive multiple of 32, got ", page);
  const int64_t half_slab = page * Hkv * HALF_B;
  TORCH_CHECK((Hkv == 1 || k_cache.stride(2) == HALF_B) && k_cache.stride(1) == Hkv * HALF_B &&
                  (Hkv == 1 || v_cache.stride(2) == HALF_B) && v_cache.stride(1) == Hkv * HALF_B,
              fn, ": inner KV layout must be contiguous [page, Hkv, 168]");
  const int64_t s0 = k_cache.stride(0);
  TORCH_CHECK(v_cache.data_ptr<uint8_t>() == k_cache.data_ptr<uint8_t>() + half_slab &&
                  s0 >= 2 * half_slab && v_cache.stride(0) == s0 && (s0 & 15) == 0,
              fn, ": k_cache and v_cache must be contiguous K/V halves with 16B-aligned block stride >= 2*half_slab");
  blk_stride = s0;
}

}  // namespace

// =================================================================================================
// Public Python / PyTorch API
// =================================================================================================
void init(int64_t dev_idx) {
  int dev = (int)dev_idx;
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  ensure_init(dev);
}

int64_t k6v4_splits(int64_t bh, int64_t S, int64_t Q, bool use_exact) {
  int dev = 0;
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  return (int64_t)plan_splits_dev(dev, bh, (int)S, (int)Q, use_exact);
}

std::tuple<int64_t, int64_t> k6v4_workspace(int64_t bh, int64_t S, int64_t Q, bool use_exact) {
  const int64_t s = k6v4_splits(bh, S, Q, use_exact);
  if (s <= 1 || bh <= 0) return {0, 0};
  return {bh * s * NQ * Q * HD, bh * s * NQ * Q * 2};
}

void k6v4_prep_write(
    torch::Tensor qkv, torch::Tensor positions,
    torch::Tensor q_norm_w1p, torch::Tensor k_norm_w1p, torch::Tensor cos_sin_cache,
    torch::Tensor slot_mapping, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor q_full,
    c10::optional<torch::Tensor> k_full_out, c10::optional<torch::Tensor> v_full_out,
    c10::optional<torch::Tensor> exact_map, c10::optional<torch::Tensor> exact_owner,
    c10::optional<torch::Tensor> exact_sig, c10::optional<torch::Tensor> exact_v,
    c10::optional<torch::Tensor> exact_cursors, c10::optional<torch::Tensor> token_seq_lens,
    int64_t sinks, int64_t recent, int64_t n_sink_slots, int64_t n_rec_slots,
    double eps, double k_scale, double v_scale, int64_t seed_k, int64_t seed_v) {
  int64_t num_blocks = 0, page = 0, Hkv = 0, blk_stride = 0;
  check_k6v4_cache_pair(k_cache, v_cache, "k6v4_prep_write", num_blocks, page, Hkv, blk_stride);
  TORCH_CHECK(Hkv == 1, "k6v4_prep_write: requires Hkv == 1 (TP4 Qwen3.8)");

  const int64_t N = qkv.size(0);
  TORCH_CHECK(qkv.is_cuda() && qkv.dtype() == torch::kHalf && qkv.dim() == 2 && qkv.size(1) >= 3584 &&
                  qkv.stride(1) == 1 && (((uintptr_t)qkv.data_ptr() & 15u) == 0u) && (N <= 1 || (qkv.stride(0) & 7) == 0),
              "k6v4_prep_write: qkv must be 16B-aligned [N, >=3584] fp16");
  TORCH_CHECK(q_full.is_cuda() && q_full.dtype() == torch::kHalf && q_full.is_contiguous() &&
                  q_full.numel() == N * NQ * HD,
              "k6v4_prep_write: q_full must be contiguous [N, 6, 256] fp16");
  if (N == 0) return;

  int pos_planes = 1;
  int64_t pos_row_st = 0, pos_col_st = 0;
  if (positions.dim() == 1) {
    TORCH_CHECK(positions.size(0) == N);
    pos_col_st = positions.stride(0);
  } else {
    TORCH_CHECK(positions.dim() == 2 && positions.size(0) == 3 && positions.size(1) == N);
    pos_planes = 3;
    pos_row_st = positions.stride(0);
    pos_col_st = positions.stride(1);
  }
  const bool pos64 = (positions.dtype() == torch::kLong);
  const bool slot64 = (slot_mapping.dtype() == torch::kLong);
  const bool write_kv = k_full_out.has_value() && k_full_out->defined() && k_full_out->numel() > 0 &&
                        v_full_out.has_value() && v_full_out->defined() && v_full_out->numel() > 0;
  const int64_t sinks_al = (sinks > 0) ? ((sinks + 31) & ~31LL) : 0;
  const int64_t recent_al = (recent > 0) ? ((recent + 31) & ~31LL) : 0;
  const bool use_exact = exact_map.has_value() && exact_map->defined() && exact_map->numel() > 0 &&
                         exact_v.has_value() && exact_v->defined() && exact_v->numel() > 0 &&
                         (sinks_al > 0 || recent_al > 0);

  __half* kf_ptr = write_kv ? reinterpret_cast<__half*>(k_full_out->data_ptr<at::Half>()) : nullptr;
  __half* vf_ptr = write_kv ? reinterpret_cast<__half*>(v_full_out->data_ptr<at::Half>()) : nullptr;
  int* em_ptr = use_exact ? exact_map->data_ptr<int>() : nullptr;
  int* eo_ptr = use_exact ? exact_owner->data_ptr<int>() : nullptr;
  uint64_t* es_ptr = use_exact ? reinterpret_cast<uint64_t*>(exact_sig->data_ptr<int64_t>()) : nullptr;
  uint8_t* ev_ptr = use_exact ? exact_v->data_ptr<uint8_t>() : nullptr;
  int* ec_ptr = use_exact ? exact_cursors->data_ptr<int>() : nullptr;
  const int* tsl_ptr = (use_exact && token_seq_lens.has_value() && token_seq_lens->defined() && token_seq_lens->numel() >= N)
                           ? token_seq_lens->data_ptr<int>()
                           : nullptr;

  const at::cuda::CUDAGuard guard(qkv.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const auto* qkv_p = reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>());
  const auto* cs_p = reinterpret_cast<const __half*>(cos_sin_cache.data_ptr<at::Half>());
  auto* qf_p = reinterpret_cast<__half*>(q_full.data_ptr<at::Half>());
  auto* kv_p = k_cache.data_ptr<uint8_t>();
  const float inv_ks = (float)(1.0 / k_scale);
  const float inv_vs = (float)(1.0 / v_scale);
  const int64_t max_slots = num_blocks * page;

#define DISPATCH_PREP(S64, P64, WKV, EX)                                                                               \
  k_k6v4_prep_write<S64, P64, WKV, EX><<<(unsigned)N, 256, 0, st>>>(                                                   \
      qkv_p, qkv.stride(0), positions.data_ptr(), pos_planes, pos_row_st, pos_col_st,                                  \
      q_norm_w1p.data_ptr<float>(), k_norm_w1p.data_ptr<float>(), cs_p, cos_sin_cache.size(0),                         \
      slot_mapping.data_ptr(), kv_p, blk_stride, qf_p, kf_ptr, vf_ptr,                                                 \
      em_ptr, eo_ptr, es_ptr, ev_ptr, ec_ptr, tsl_ptr,                                                                 \
      (int)sinks_al, (int)recent_al, (int)n_sink_slots, (int)n_rec_slots, (int)page, max_slots, (float)eps,            \
      inv_ks, inv_vs, (uint32_t)seed_k, (uint32_t)seed_v)

  auto run_ex = [&](auto e_tag) {
    constexpr bool E = decltype(e_tag)::value;
    if (write_kv) {
      if (slot64 && pos64) DISPATCH_PREP(true, true, true, E);
      else if (slot64 && !pos64) DISPATCH_PREP(true, false, true, E);
      else if (!slot64 && pos64) DISPATCH_PREP(false, true, true, E);
      else DISPATCH_PREP(false, false, true, E);
    } else {
      if (slot64 && pos64) DISPATCH_PREP(true, true, false, E);
      else if (slot64 && !pos64) DISPATCH_PREP(true, false, false, E);
      else if (!slot64 && pos64) DISPATCH_PREP(false, true, false, E);
      else DISPATCH_PREP(false, false, false, E);
    }
  };
  if (use_exact) run_ex(std::true_type{});
  else run_ex(std::false_type{});
#undef DISPATCH_PREP
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "k6v4_prep_write: launch failed");
}

void attn_k6v4_mq(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seq_lens,
    torch::Tensor out, torch::Tensor po, torch::Tensor pml,
    double scale, double k_scale, double v_scale,
    int64_t Q, int64_t S, int64_t min_tiles, int64_t seed_k, int64_t seed_v,
    c10::optional<torch::Tensor> qkv_gate = c10::nullopt,
    c10::optional<torch::Tensor> lse_out = c10::nullopt,
    c10::optional<torch::Tensor> exact_map = c10::nullopt,
    c10::optional<torch::Tensor> exact_sig = c10::nullopt,
    c10::optional<torch::Tensor> exact_v = c10::nullopt) {
  int64_t num_blocks = 0, page = 0, Hkv = 0, blk_stride = 0;
  check_k6v4_cache_pair(k_cache, v_cache, "attn_k6v4_mq", num_blocks, page, Hkv, blk_stride);
  TORCH_CHECK(q.is_cuda() && q.dtype() == torch::kHalf && q.is_contiguous() && q.dim() == 3 && q.size(2) == HD);
  TORCH_CHECK(q.size(1) == NQ * Hkv && Q >= 1 && Q <= QMAX);
  const int64_t B = block_table.size(0);
  TORCH_CHECK(B * Q == q.size(0) && seq_lens.size(0) == q.size(0));
  TORCH_CHECK(out.is_contiguous() && out.dtype() == torch::kHalf && out.sizes() == q.sizes());
  if (B == 0) return;

  const __half* gate_ptr = nullptr;
  int64_t stride_qkv = 0;
  if (qkv_gate.has_value() && qkv_gate->defined() && qkv_gate->numel() > 0) {
    TORCH_CHECK(qkv_gate->dtype() == torch::kHalf && qkv_gate->dim() == 2 && qkv_gate->stride(1) == 1 &&
                    qkv_gate->size(0) == q.size(0) && qkv_gate->size(1) >= 3072);
    gate_ptr = reinterpret_cast<const __half*>(qkv_gate->data_ptr<at::Half>());
    stride_qkv = qkv_gate->stride(0);
  }
  float* lse_ptr = nullptr;
  if (lse_out.has_value() && lse_out->defined() && lse_out->numel() > 0) {
    TORCH_CHECK(lse_out->dtype() == torch::kFloat && lse_out->is_contiguous() &&
                    lse_out->size(0) == q.size(0) && lse_out->size(1) == q.size(1));
    lse_ptr = lse_out->data_ptr<float>();
  }
  const bool use_exact = exact_map.has_value() && exact_map->defined() && exact_map->numel() > 0 &&
                         exact_sig.has_value() && exact_sig->defined() && exact_sig->numel() > 0 &&
                         exact_v.has_value() && exact_v->defined() && exact_v->numel() > 0;
  const int* em_ptr = use_exact ? exact_map->data_ptr<int>() : nullptr;
  const uint64_t* es_ptr = use_exact ? reinterpret_cast<const uint64_t*>(exact_sig->data_ptr<int64_t>()) : nullptr;
  const uint8_t* ev_ptr = use_exact ? exact_v->data_ptr<uint8_t>() : nullptr;

  const at::cuda::CUDAGuard guard(q.device());
  int dev = q.device().index();
  if (dev < 0) cudaGetDevice(&dev);
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();

  const int S_eff = plan_splits_dev(dev, B * Hkv, (int)S, (int)Q, use_exact);
  const float sl2 = (float)(scale * k_scale * LOG2E * (double)E2M3_DEQ_SCALE);
  const float vsc_final = (float)(v_scale * (double)INV_SQRT256);
  const int cfg = cfg_for_q((int)Q);

  const auto* q_p = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  const auto* kv_p = k_cache.data_ptr<uint8_t>();
  auto* out_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  float* po_p = (S_eff > 1) ? po.data_ptr<float>() : nullptr;
  float* pml_p = (S_eff > 1) ? pml.data_ptr<float>() : nullptr;

  auto run = [&](auto e_tag) {
    constexpr bool E = decltype(e_tag)::value;
    switch (cfg) {
      case 0: launch_k6v4<4, 1, 2, E>(q_p, kv_p, blk_stride, (int)page, em_ptr, es_ptr, ev_ptr, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_v, st); break;
      case 1: launch_k6v4<4, 2, 1, E>(q_p, kv_p, blk_stride, (int)page, em_ptr, es_ptr, ev_ptr, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_v, st); break;
      case 2: launch_k6v4<4, 3, 2, E>(q_p, kv_p, blk_stride, (int)page, em_ptr, es_ptr, ev_ptr, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_v, st); break;
      case 4: launch_k6v4<4, 4, 2, E>(q_p, kv_p, blk_stride, (int)page, em_ptr, es_ptr, ev_ptr, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_v, st); break;
      case 5: launch_k6v4<8, 5, 1, E>(q_p, kv_p, blk_stride, (int)page, em_ptr, es_ptr, ev_ptr, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_v, st); break;
      default: launch_k6v4<8, 6, 1, E>(q_p, kv_p, blk_stride, (int)page, em_ptr, es_ptr, ev_ptr, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_v, st); break;
    }
  };
  if (use_exact) run(std::true_type{});
  else run(std::false_type{});
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "attn_k6v4_mq: launch failed");
}

void k6v4_gather_dequant(
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor cu_seq_lens,
    torch::Tensor out_k, torch::Tensor out_v,
    double k_scale, double v_scale, int64_t seed_k, int64_t seed_v,
    c10::optional<torch::Tensor> exact_map = c10::nullopt,
    c10::optional<torch::Tensor> exact_sig = c10::nullopt,
    c10::optional<torch::Tensor> exact_v = c10::nullopt,
    bool rotated = false) {
  int64_t num_blocks = 0, page = 0, Hkv = 0, blk_stride = 0;
  check_k6v4_cache_pair(k_cache, v_cache, "k6v4_gather_dequant", num_blocks, page, Hkv, blk_stride);
  const int64_t B = block_table.size(0);
  const int64_t total_kv = out_k.size(0);
  if (B == 0 || total_kv == 0) return;
  TORCH_CHECK(out_k.is_cuda() && out_k.is_contiguous() && out_k.dtype() == torch::kHalf &&
                  out_k.numel() == total_kv * Hkv * HD,
              "k6v4_gather_dequant: out_k must be contiguous CUDA [total_kv, Hkv, 256] fp16");
  TORCH_CHECK(out_v.is_cuda() && out_v.is_contiguous() && out_v.dtype() == torch::kHalf &&
                  out_v.numel() == total_kv * Hkv * HD,
              "k6v4_gather_dequant: out_v must be contiguous CUDA [total_kv, Hkv, 256] fp16");

  const bool use_exact = exact_map.has_value() && exact_map->defined() && exact_map->numel() > 0 &&
                         exact_sig.has_value() && exact_sig->defined() && exact_sig->numel() > 0 &&
                         exact_v.has_value() && exact_v->defined() && exact_v->numel() > 0;
  const int* em_ptr = use_exact ? exact_map->data_ptr<int>() : nullptr;
  const uint64_t* es_ptr = use_exact ? reinterpret_cast<const uint64_t*>(exact_sig->data_ptr<int64_t>()) : nullptr;
  const uint8_t* ev_ptr = use_exact ? exact_v->data_ptr<uint8_t>() : nullptr;

  const at::cuda::CUDAGuard guard(k_cache.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int grid = (int)((total_kv * Hkv + 3) / 4);
  const auto* kv_p = k_cache.data_ptr<uint8_t>();
  auto* ok_p = reinterpret_cast<__half*>(out_k.data_ptr<at::Half>());
  auto* ov_p = reinterpret_cast<__half*>(out_v.data_ptr<at::Half>());

#define DISPATCH_GATHER(EX, ROT)                                                                                       \
  k_k6v4_gather_dequant<EX, ROT><<<grid, 128, 0, st>>>(                                                                \
      kv_p, blk_stride, (int)page, (int)num_blocks, (int)Hkv, em_ptr, es_ptr, ev_ptr,                                  \
      block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1),                               \
      seq_lens.data_ptr<int>(), cu_seq_lens.data_ptr<int>(), ok_p, ov_p, (int)B, total_kv,                             \
      (float)k_scale, (float)v_scale, (uint32_t)seed_k, (uint32_t)seed_v)

  if (use_exact) {
    if (rotated) DISPATCH_GATHER(true, true);
    else DISPATCH_GATHER(true, false);
  } else {
    if (rotated) DISPATCH_GATHER(false, true);
    else DISPATCH_GATHER(false, false);
  }
#undef DISPATCH_GATHER
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "k6v4_gather_dequant: launch failed");
}

void k6v4_gate_only(torch::Tensor attn_tmp, torch::Tensor qkv, torch::Tensor out) {
  const int64_t N = qkv.size(0);
  if (N == 0) return;
  TORCH_CHECK(attn_tmp.is_contiguous() && attn_tmp.dtype() == torch::kHalf && attn_tmp.numel() == N * NQ * HD);
  TORCH_CHECK(out.is_contiguous() && out.dtype() == torch::kHalf && out.numel() == N * NQ * HD);
  const at::cuda::CUDAGuard guard(qkv.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  k_k6v4_gate_only<<<(unsigned)N, 192, 0, st>>>(
      reinterpret_cast<const __half*>(attn_tmp.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
      qkv.stride(0),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "k6v4_gate_only: launch failed");
}

void k6v4_rot_q(torch::Tensor q_in, torch::Tensor q_out, int64_t seed_k) {
  const int64_t M = q_in.size(0);
  if (M == 0) return;
  TORCH_CHECK(q_in.is_cuda() && q_in.is_contiguous() && q_in.dtype() == torch::kHalf &&
                  q_in.numel() == M * NQ * HD,
              "k6v4_rot_q: q_in must be contiguous CUDA [M, 6, 256] fp16");
  TORCH_CHECK(q_out.is_cuda() && q_out.is_contiguous() && q_out.dtype() == torch::kHalf &&
                  q_out.numel() == M * NQ * HD,
              "k6v4_rot_q: q_out must be contiguous CUDA [M, 6, 256] fp16");
  const at::cuda::CUDAGuard guard(q_in.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  k_k6v4_rot_q<<<(unsigned)M, 192, 0, st>>>(
      reinterpret_cast<const __half*>(q_in.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),
      (uint32_t)seed_k);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "k6v4_rot_q: launch failed");
}

void k6v4_unrot_gate(torch::Tensor attn_rot, torch::Tensor qkv, torch::Tensor out, int64_t seed_v) {
  const int64_t M = qkv.size(0);
  if (M == 0) return;
  TORCH_CHECK(attn_rot.is_cuda() && attn_rot.is_contiguous() && attn_rot.dtype() == torch::kHalf &&
                  attn_rot.numel() == M * NQ * HD,
              "k6v4_unrot_gate: attn_rot must be contiguous CUDA [M, 6, 256] fp16");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.dtype() == torch::kHalf &&
                  out.numel() == M * NQ * HD,
              "k6v4_unrot_gate: out must be contiguous CUDA [M, 6, 256] fp16");
  TORCH_CHECK(qkv.is_cuda() && qkv.dtype() == torch::kHalf && qkv.dim() == 2 && qkv.size(1) >= 3072 &&
                  qkv.stride(1) == 1 && (((uintptr_t)qkv.data_ptr() & 15u) == 0u) && (M <= 1 || (qkv.stride(0) & 7) == 0),
              "k6v4_unrot_gate: qkv must be 16B-aligned [M, >=3072] fp16");
  const at::cuda::CUDAGuard guard(qkv.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  k_k6v4_unrot_gate<<<(unsigned)M, 192, 0, st>>>(
      reinterpret_cast<const __half*>(attn_rot.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
      qkv.stride(0),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      (uint32_t)seed_v);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "k6v4_unrot_gate: launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init, "Initialize K6V4 kernel attributes and occupancy cache");
  m.def("k6v4_splits", &k6v4_splits, "Plan resident split count S");
  m.def("k6v4_workspace", &k6v4_workspace, "Required (po, pml) workspace floats");
  m.def("k6v4_prep_write", &k6v4_prep_write, "Fused Q/K norm + M-RoPE + H_256 + K6V4 cache write (+ ExactVPool)");
  m.def("attn_k6v4_mq", &attn_k6v4_mq, "Volta sm_70 split-KV HMMA.884 TurboQuant K6V4 decode/verify attention");
  m.def("k6v4_gather_dequant", &k6v4_gather_dequant,
        "Gather and dequantize K6V4 paged KV for warm/chunked prefill",
        pybind11::arg("k_cache"), pybind11::arg("v_cache"),
        pybind11::arg("block_table"), pybind11::arg("seq_lens"), pybind11::arg("cu_seq_lens"),
        pybind11::arg("out_k"), pybind11::arg("out_v"),
        pybind11::arg("k_scale"), pybind11::arg("v_scale"),
        pybind11::arg("seed_k"), pybind11::arg("seed_v"),
        pybind11::arg("exact_map") = c10::nullopt,
        pybind11::arg("exact_sig") = c10::nullopt,
        pybind11::arg("exact_v") = c10::nullopt,
        pybind11::arg("rotated") = false);
  m.def("k6v4_gate_only", &k6v4_gate_only, "Fused sigmoid output gate from qkv");
  m.def("k6v4_rot_q", &k6v4_rot_q, "Fused Q rotation H_256(D_K * q) for rotated-space prefill");
  m.def("k6v4_unrot_gate", &k6v4_unrot_gate, "Fused O unrotation D_V(H_256 * o_rot) + sigmoid(gate)");
}
