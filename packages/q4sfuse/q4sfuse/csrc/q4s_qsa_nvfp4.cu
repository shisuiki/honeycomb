// SPDX-License-Identifier: Apache-2.0
// q4s_qsa_nvfp4.cu - Volta (sm_70) Native NVFP4 (E2M1 + E4M3FN-g16 + FP32 gscale)
// GPU-Resident QSA KV Cache & Native H=4/H=8 Split-KV Sparse/Dense Attention for Qwen4-35B-A3B.
//
// Storage layout per target QSA layer (H_kv = 1, D = 256):
//   kv_nvfp4  : [gpu_blocks, 2, block_size, 144] uint8 (16-byte aligned per token!)
//               - bytes   0..127: 256 packed OCP FP4 E2M1 nibbles (2 nibbles/byte, lo=even, hi=odd)
//               - bytes 128..143: 16 unsigned FP8 E4M3FN group-16 scales s_g in [0, 448.0]
//   kv_gscale : [gpu_blocks, block_size, 2] float32 (per-token global scale: [0]=K, [1]=V)
//   Exact dequantization: x[16*g + i] = e2m1(nibble) * e4m3fn(s_g) * gscale
//   Footprint: 296 B/tok/layer -> 740.0 MiB/GPU for 256K tokens across all 10 QSA layers!
//
// Zero-spill sm_70 design highlights:
//   - Pure-ALU branchless E2M1 -> FP16x2 decode:
//       e2m1_raw = ((c & 8) << 12) | ((c & 7) << 9) == e2m1 * 2^-14 (exact for all 16 codes incl. 0.5!)
//       s_g_hi   = hmul((b << 7), 0x7400 /* 2^14 */) == e4m3(b) * 2^6 (exact in [0, 28672], 0 overflow!)
//       hmul2(e2m1_raw, s_g_hi) == e2m1 * e4m3(b) * 2^-8 (exact in [-10.5, 10.5], 0 SHFL, 0 SMEM!)
//       Factor 2^8 = 256.0f folds into per-token FP32 gscale for free!
//   - Native H_q = 4 (DCP=1) and H_q = 8 (DCP=2) warps (zero H4->H6 padding!) with fallback for any H_q.
//   - Supports BOTH:
//       1) Direct Mode (num_phys_blocks <= gpu_blocks): zero indirection, 100% GPU HBM.
//       2) Block-Resident Pool Mode (num_phys_blocks > gpu_blocks): O(1) phys_to_gpu map with
//          transparent zero-copy pinned host NVFP4 fallback and CUDA-graph-safe GPU block promotion.
//   - 100% CUDA-graph safe (zero dynamic allocations, zero host syncs, handles slot < 0 / pos < 0).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int HD = 256;
constexpr int NVFP4_BYTES = 144;    // 128B E2M1 codes + 16B E4M3FN scales (16B-aligned)
constexpr int NVFP4_GROUPS = 16;    // 256 / 16
constexpr int MAX_SPLITS = 64;
constexpr float LOG2E = 1.44269504088896340736f;
constexpr float LN2 = 0.69314718055994530942f;
constexpr float INV_2688 = 1.0f / (6.0f * 448.0f);

// Unified Host-Slab precision codes (shared across q27fuse & q4sfuse — strictly ONE host slab, zero duplication):
//   0 = NONE (0 B/tok), 1 = INT8 group-32 (288 B/tok = 256B int8 + 32B 8xFP32 scales), 2 = FP16 (512 B/tok).
constexpr int HOST_PREC_NONE = 0;
constexpr int HOST_PREC_INT8 = 1;
constexpr int HOST_PREC_FP16 = 2;

__host__ __device__ __forceinline__ constexpr int host_plane_bytes(int prec) {
  return (prec == HOST_PREC_FP16) ? 512 : ((prec == HOST_PREC_INT8) ? 288 : 0);
}

inline int pow2_shift_or_neg1(int v) {
  if (v > 0 && (v & (v - 1)) == 0) {
    int s = 0;
    while ((v >> s) > 1) s++;
    return s;
  }
  return -1;
}

// ---- Volta sm_70 memory & FP16x2 primitives ----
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

__device__ __forceinline__ uint32_t ldg4(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint8_t ldg1(const void* p) {
  unsigned int v;
  asm volatile("ld.global.nc.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return static_cast<uint8_t>(v);
}

// ---- Unified Host-Slab Primitives (group-32 INT8 = 288 B/tok, FP16 = 512 B/tok; 100% 32B-aligned) ----
struct HostPlaneRaw {
  uint4 d;    // FP16: all 16B; INT8: d.x, d.y = 8B signed int8 codes
  float sc;   // INT8: lane < 8 holds group-32 FP32 scale[lane], broadcast via __shfl_sync(..., lane >> 2)
};

template <int PREC>
__device__ __forceinline__ void store_host_plane_f32(const float f[8], uint8_t* dst, int lane) {
  if constexpr (PREC == HOST_PREC_FP16) {
    uint4 ov;
    __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; e++) oh[e] = __floats2half2_rn(f[2 * e], f[2 * e + 1]);
    *reinterpret_cast<uint4*>(dst + lane * 16) = ov;
  } else if constexpr (PREC == HOST_PREC_INT8) {
    float amax = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; e++) amax = fmaxf(amax, fabsf(f[e]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float sc = amax * (1.0f / 127.0f);
    const float inv_sc = (sc > 1e-30f) ? __fdiv_rn(1.0f, sc) : 0.0f;
    uint32_t q_lo = 0u, q_hi = 0u;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const int q0 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, f[e] * inv_sc)));
      const int q1 = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, f[e + 4] * inv_sc)));
      q_lo |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) << (8 * e));
      q_hi |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << (8 * e));
    }
    *reinterpret_cast<uint2*>(dst + lane * 8) = make_uint2(q_lo, q_hi);
    const float gsc = __shfl_sync(0xffffffffu, sc, (lane & 7) * 4);
    if (lane < 8) {
      reinterpret_cast<float*>(dst + 256)[lane] = gsc;
    }
  }
}

template <int PREC>
__device__ __forceinline__ HostPlaneRaw issue_host_plane(const uint8_t* src, int lane) {
  HostPlaneRaw r;
  r.d = make_uint4(0u, 0u, 0u, 0u);
  r.sc = 0.0f;
  if constexpr (PREC == HOST_PREC_FP16) {
    r.d = ldg16(src + lane * 16);
  } else if constexpr (PREC == HOST_PREC_INT8) {
    const uint2 q = ldg8(src + lane * 8);
    r.d.x = q.x;
    r.d.y = q.y;
    if (lane < 8) {
      r.sc = __ldg(reinterpret_cast<const float*>(src + 256) + lane);
    }
  }
  return r;
}

template <int PREC>
__device__ __forceinline__ void decode_host_plane_f32(const HostPlaneRaw& r, int lane, float out[8]) {
  if constexpr (PREC == HOST_PREC_FP16) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&r.d);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float2 p = __half22float2(h2[e]);
      out[2 * e] = p.x;
      out[2 * e + 1] = p.y;
    }
  } else if constexpr (PREC == HOST_PREC_INT8) {
    const float sc = __shfl_sync(0xffffffffu, r.sc, lane >> 2);
    out[0] = static_cast<float>(static_cast<int8_t>(r.d.x & 0xFFu)) * sc;
    out[1] = static_cast<float>(static_cast<int8_t>((r.d.x >> 8) & 0xFFu)) * sc;
    out[2] = static_cast<float>(static_cast<int8_t>((r.d.x >> 16) & 0xFFu)) * sc;
    out[3] = static_cast<float>(static_cast<int8_t>((r.d.x >> 24) & 0xFFu)) * sc;
    out[4] = static_cast<float>(static_cast<int8_t>(r.d.y & 0xFFu)) * sc;
    out[5] = static_cast<float>(static_cast<int8_t>((r.d.y >> 8) & 0xFFu)) * sc;
    out[6] = static_cast<float>(static_cast<int8_t>((r.d.y >> 16) & 0xFFu)) * sc;
    out[7] = static_cast<float>(static_cast<int8_t>((r.d.y >> 24) & 0xFFu)) * sc;
  } else {
#pragma unroll
    for (int e = 0; e < 8; e++) out[e] = 0.0f;
  }
}

template <int PREC>
__device__ __forceinline__ uint4 decode_host_plane_h2(const HostPlaneRaw& r, int lane) {
  if constexpr (PREC == HOST_PREC_FP16) {
    return r.d;
  } else {
    float f[8];
    decode_host_plane_f32<PREC>(r, lane, f);
    uint4 ov;
    __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; e++) oh[e] = __floats2half2_rn(f[2 * e], f[2 * e + 1]);
    return ov;
  }
}

__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) {
  __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a),
                      *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const unsigned*>(&r);
}

// ---- Exact IEEE/OCP NVFP4 E2M1 & E4M3FN quant/dequant primitives ----

// Exact IEEE-754 RNE quantization to OCP FP4 E2M1 levels {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign bit.
__device__ __forceinline__ unsigned f32_to_e2m1(float v) {
  const unsigned sgn = (v < 0.0f) ? 8u : 0u;
  const float a = fabsf(v);
  unsigned m = (a > 0.25f) ? 1u : 0u;
  m += (a >= 0.75f) ? 1u : 0u;
  m += (a > 1.25f) ? 1u : 0u;
  m += (a >= 1.75f) ? 1u : 0u;
  m += (a > 2.50f) ? 1u : 0u;
  m += (a >= 3.50f) ? 1u : 0u;
  m += (a > 5.00f) ? 1u : 0u;
  return sgn | m;
}

// Exact IEEE-754 RNE FP32 -> unsigned positive FP8 E4M3FN byte in [0x00, 0x7E] (0.0 .. 448.0).
// Never produces NaN (0x7F) or negative scales.
__device__ __forceinline__ uint8_t f32_to_e4m3fn_pos(float x) {
  if (!(x > 0.0f)) return 0u;
  const unsigned abs_u = __float_as_uint(x) & 0x7FFFFFFFu;
  if (abs_u >= 0x43E00000u) return 0x7Eu;  // clamp >= 448.0f
  if (abs_u >= 0x3C800000u) {
    // Normal E4M3FN: [2^-6, 448.0)
    const unsigned rounded = abs_u + 0x0007FFFFu + ((abs_u >> 20) & 1u);
    const unsigned code = (rounded - 0x3C000000u) >> 20;
    return static_cast<uint8_t>(code > 0x7Eu ? 0x7Eu : code);
  }
  // Subnormal E4M3FN: round to nearest multiple of 2^-9 via 2^14 = 16384.0f (ULP = 2^-9).
  const float t = __fadd_rn(__uint_as_float(abs_u), 16384.0f);
  return static_cast<uint8_t>(__float_as_uint(t) - 0x46800000u);
}

// Exact positive E4M3FN byte [0x00, 0x7E] -> FP32 value in [0.0, 448.0].
__device__ __forceinline__ float e4m3fn_to_f32_pos(uint8_t b) {
  const unsigned m = static_cast<unsigned>(b & 0x7Fu);
  const unsigned exp4 = m >> 3;
  const unsigned mant3 = m & 7u;
  if (exp4 == 0u) return static_cast<float>(mant3) * (1.0f / 512.0f);
  return __uint_as_float(((exp4 + 120u) << 23) | (mant3 << 20));
}

// Convert positive E4M3FN scale byte b -> FP16x2 (s_g * 2^6, s_g * 2^6), exact in [0.0, 28672.0].
__device__ __forceinline__ unsigned e4m3_to_sghi2(uint8_t b) {
  const unsigned h = static_cast<unsigned>(b & 0x7Fu) << 7;  // exact s_g * 2^-8 in FP16
  const unsigned h2 = h | (h << 16);
  return hmul2u(h2, 0x74007400u);  // * 2^14 -> exact s_g * 2^6
}

// Decode 4 linear E2M1 nibbles in low 16 bits of u16 (b0=(c0,c1), b1=(c2,c3))
// into two FP16x2 scaled by 2^-8: h01 = (el0, el1)*s_g*2^-8, h23 = (el2, el3)*s_g*2^-8.
__device__ __forceinline__ void e2m1x4_to_h2(
    unsigned u16, unsigned s_g_hi2, unsigned& h01, unsigned& h23) {
  const unsigned t0 = (u16 & 0x000Fu) | ((u16 & 0x00F0u) << 12);
  const unsigned t1 = ((u16 >> 8) & 0x000Fu) | ((u16 & 0xF000u) << 4);
  const unsigned r0 = ((t0 & 0x00080008u) << 12) | ((t0 & 0x00070007u) << 9);
  const unsigned r1 = ((t1 & 0x00080008u) << 12) | ((t1 & 0x00070007u) << 9);
  h01 = hmul2u(r0, s_g_hi2);
  h23 = hmul2u(r1, s_g_hi2);
}

// Decode 8 linear E2M1 nibbles (1 uint32) + group scale s_g_hi2 -> 4 FP16x2 values (e2m1 * s_g * 2^-8).
__device__ __forceinline__ void e2m1x8_to_h2(
    uint32_t u32, unsigned s_g_hi2, __half2 out_h2[4]) {
  unsigned h01, h23, h45, h67;
  e2m1x4_to_h2(u32 & 0xFFFFu, s_g_hi2, h01, h23);
  e2m1x4_to_h2(u32 >> 16,     s_g_hi2, h45, h67);
  out_h2[0] = *reinterpret_cast<const __half2*>(&h01);
  out_h2[1] = *reinterpret_cast<const __half2*>(&h23);
  out_h2[2] = *reinterpret_cast<const __half2*>(&h45);
  out_h2[3] = *reinterpret_cast<const __half2*>(&h67);
}

// Decode 8 linear E2M1 nibbles (1 uint32) + group scale s_g_hi2 -> 8 FP32 values (e2m1 * s_g * 2^-8).
__device__ __forceinline__ void e2m1x8_to_f32(
    uint32_t u32, unsigned s_g_hi2, float out[8]) {
  __half2 h[4];
  e2m1x8_to_h2(u32, s_g_hi2, h);
  const float2 f01 = __half22float2(h[0]);
  const float2 f23 = __half22float2(h[1]);
  const float2 f45 = __half22float2(h[2]);
  const float2 f67 = __half22float2(h[3]);
  out[0] = f01.x; out[1] = f01.y;
  out[2] = f23.x; out[3] = f23.y;
  out[4] = f45.x; out[5] = f45.y;
  out[6] = f67.x; out[7] = f67.y;
}

// Quantize a 256-dim vector distributed across 32 warp lanes (8 floats/lane -> dims lane*8 + 0..7)
// into 128B packed E2M1 + 16B E4M3FN group-16 scales + 1 FP32 token global scale.
// Writes coalesced to dst_144/dst_gscale (if non-null) and optional host mirror dst_h_144/dst_h_gscale.
__device__ __forceinline__ void quant_vec256_warp(
    const float f[8],
    int lane,
    uint8_t* dst_144,
    float* dst_gscale,
    uint8_t* dst_h_144,
    float* dst_h_gscale) {
  float local_amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const float a = fabsf(f[e]);
    local_amax = fmaxf(local_amax, isfinite(a) ? a : 0.0f);
  }
  // Group-16 amax: adjacent lanes (2*g, 2*g+1) hold the 16 elements of group g.
  const float group_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, 1));
  // Token-wide amax across all 32 lanes.
  float token_amax = group_amax;
#pragma unroll
  for (int sh = 2; sh <= 16; sh <<= 1) {
    token_amax = fmaxf(token_amax, __shfl_xor_sync(0xffffffffu, token_amax, sh));
  }

  float gscale = 1.0f;
  uint8_t s_g_u8 = 0u;
  uint32_t packed = 0u;
  if (token_amax > 0.0f) {
    gscale = token_amax * INV_2688;
    const float inv_gscale_6 = 448.0f / token_amax;
    s_g_u8 = f32_to_e4m3fn_pos(group_amax * inv_gscale_6);
    const float s_g_q = e4m3fn_to_f32_pos(s_g_u8);
    const float inv_eff = (s_g_q > 0.0f) ? (1.0f / (s_g_q * gscale)) : 0.0f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float val = isfinite(f[e]) ? f[e] : 0.0f;
      packed |= (f32_to_e2m1(val * inv_eff) << (e * 4));
    }
  }

  if (dst_144 != nullptr) {
    reinterpret_cast<uint32_t*>(dst_144)[lane] = packed;
    if ((lane & 1) == 0) dst_144[128 + (lane >> 1)] = s_g_u8;
    if (lane == 0) *dst_gscale = gscale;
  }
  if (dst_h_144 != nullptr) {
    reinterpret_cast<uint32_t*>(dst_h_144)[lane] = packed;
    if ((lane & 1) == 0) dst_h_144[128 + (lane >> 1)] = s_g_u8;
    if (lane == 0) *dst_h_gscale = gscale;
  }
}

// ============================================================================
// 1. Paged NVFP4 KV Write Kernel (1 CTA/token, 2 warps: warp 0 = K, warp 1 = V)
// ============================================================================
template <bool SLOT_I64, bool HAS_MAP>
__global__ void __launch_bounds__(64)
k_q4s_nvfp4_kv_write(
    const __half* __restrict__ k_ptr,
    int64_t k_stride0,
    const __half* __restrict__ v_ptr,
    int64_t v_stride0,
    const void* __restrict__ slots_ptr,
    uint8_t* __restrict__ gpu_nvfp4,
    float* __restrict__ gpu_gscale,
    int64_t gpu_kv_blk_stride,
    int64_t gpu_gs_blk_stride,
    const int* __restrict__ phys_to_gpu,
    uint8_t* __restrict__ host_nvfp4,
    float* __restrict__ host_gscale,
    uint8_t* __restrict__ host_slab,
    int host_k_prec,
    int host_v_prec,
    int block_size,
    int gpu_blocks,
    int num_phys_blocks) {
  const int m = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int64_t slot = SLOT_I64
      ? reinterpret_cast<const int64_t*>(slots_ptr)[m]
      : static_cast<int64_t>(reinterpret_cast<const int32_t*>(slots_ptr)[m]);
  if (slot < 0) return;

  const int64_t phys_blk = slot / block_size;
  const int64_t off = slot - phys_blk * block_size;
  if (phys_blk >= num_phys_blocks) return;

  int gpu_blk = -1;
  if constexpr (!HAS_MAP) {
    gpu_blk = static_cast<int>(phys_blk);
  } else {
    gpu_blk = __ldg(phys_to_gpu + phys_blk);
  }

  const int64_t host_kv_blk_stride = static_cast<int64_t>(2) * block_size * NVFP4_BYTES;
  const int64_t host_gs_blk_stride = static_cast<int64_t>(block_size) * 2;
  const int64_t plane_off = static_cast<int64_t>(warp) * block_size * NVFP4_BYTES + off * NVFP4_BYTES;
  const int64_t gs_off = off * 2 + warp;

  uint8_t* dst_144 = nullptr;
  float* dst_gs = nullptr;
  if (gpu_blk >= 0 && gpu_blk < gpu_blocks) {
    dst_144 = gpu_nvfp4 + static_cast<int64_t>(gpu_blk) * gpu_kv_blk_stride + plane_off;
    dst_gs = gpu_gscale + static_cast<int64_t>(gpu_blk) * gpu_gs_blk_stride + gs_off;
  }
  uint8_t* dst_h_144 = nullptr;
  float* dst_h_gs = nullptr;
  if constexpr (HAS_MAP) {
    dst_h_144 = host_nvfp4 + phys_blk * host_kv_blk_stride + plane_off;
    dst_h_gs = host_gscale + phys_blk * host_gs_blk_stride + gs_off;
  }

  const __half* src = ((warp == 0) ? (k_ptr + static_cast<int64_t>(m) * k_stride0)
                                   : (v_ptr + static_cast<int64_t>(m) * v_stride0))
                      + lane * 8;
  float f[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    f[e] = __half2float(src[e]);
  }
  // Optional single unified zero-copy pinned Host slab (K/V independently NONE / INT8-g32 288B / FP16 512B).
  const int my_prec = (warp == 0) ? host_k_prec : host_v_prec;
  if (host_slab != nullptr && my_prec > HOST_PREC_NONE) {
    const int k_bytes = host_plane_bytes(host_k_prec);
    const int slot_bytes = k_bytes + host_plane_bytes(host_v_prec);
    const int64_t tok_idx = phys_blk * block_size + off;
    uint8_t* h_dst = host_slab + tok_idx * slot_bytes + ((warp == 1) ? k_bytes : 0);
    if (my_prec == HOST_PREC_FP16) {
      if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(h_dst + lane * 16) = ldg16(src);
      } else {
        __half2 h2[4];
#pragma unroll
        for (int e = 0; e < 4; e++) h2[e] = __halves2half2(src[2 * e], src[2 * e + 1]);
        *reinterpret_cast<uint4*>(h_dst + lane * 16) = *reinterpret_cast<const uint4*>(h2);
      }
    } else if (my_prec == HOST_PREC_INT8) {
      store_host_plane_f32<HOST_PREC_INT8>(f, h_dst, lane);
    }
  }
  quant_vec256_warp(f, lane, dst_144, dst_gs, dst_h_144, dst_h_gs);
}

template <bool CS_FP32>
__device__ __forceinline__ float load_cos_sin_elem(
    const void* __restrict__ cos_sin_cache, int64_t pos, int rotary_dim, int idx) {
  const int64_t off = pos * rotary_dim + idx;
  if constexpr (CS_FP32) {
    return __ldg(reinterpret_cast<const float*>(cos_sin_cache) + off);
  } else {
    return __half2float(__ldg(reinterpret_cast<const __half*>(cos_sin_cache) + off));
  }
}

// ============================================================================
// 2. Fused Q/K GemmaRMSNorm + NeoX Partial RoPE + NVFP4 KV Write Kernel
//    1 CTA/token, (H_q + 2) warps: warps 0..H_q-1 = Q heads, H_q = K, H_q+1 = V
// ============================================================================
template <bool POS_I64, bool SLOT_I64, bool CS_FP32, bool HAS_MAP>
__global__ void k_q4s_nvfp4_prep_write(
    const __half* __restrict__ raw_qkv,
    int64_t qkv_stride0,
    const void* __restrict__ pos_ptr,
    const void* __restrict__ cos_sin_cache,
    int max_pos,
    int rotary_dim,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    float eps,
    __half* __restrict__ out_q,
    int64_t out_q_stride0,
    int64_t out_q_stride1,
    const void* __restrict__ slots_ptr,
    uint8_t* __restrict__ gpu_nvfp4,
    float* __restrict__ gpu_gscale,
    int64_t gpu_kv_blk_stride,
    int64_t gpu_gs_blk_stride,
    const int* __restrict__ phys_to_gpu,
    uint8_t* __restrict__ host_nvfp4,
    float* __restrict__ host_gscale,
    uint8_t* __restrict__ host_slab,
    int host_k_prec,
    int host_v_prec,
    int H_q,
    int block_size,
    int gpu_blocks,
    int num_phys_blocks) {
  extern __shared__ float sm_all[];
  const int m = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const __half* row = raw_qkv + static_cast<int64_t>(m) * qkv_stride0;

  if (warp < H_q) {
    // Q head `warp` sits at offset warp * 512 (interleaved with gate at warp * 512 + 256).
    const __half* q_src = row + warp * 512 + lane * 8;
    float f[8];
    float sq = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float v = __half2float(q_src[e]);
      f[e] = v;
      sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
    const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

    float* sm_w = sm_all + warp * HD;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int d = lane * 8 + e;
      const float wv = 1.0f + __half2float(__ldg(q_norm_w + d));
      sm_w[d] = __half2float(__float2half(f[e] * inv_rms * wv));
    }
    __syncwarp();

    int64_t pos = POS_I64
        ? reinterpret_cast<const int64_t*>(pos_ptr)[m]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[m]);
    if (pos < 0) pos = 0;
    if (pos >= max_pos) pos = max_pos - 1;
    const int half_rot = rotary_dim >> 1;

    __half* q_dst = out_q + static_cast<int64_t>(m) * out_q_stride0
                          + static_cast<int64_t>(warp) * out_q_stride1 + lane * 8;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int d = lane * 8 + e;
      float out_v = sm_w[d];
      if (d < half_rot) {
        const float c = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, d);
        const float s = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, half_rot + d);
        out_v = sm_w[d] * c - sm_w[d + half_rot] * s;
      } else if (d < rotary_dim) {
        const int i = d - half_rot;
        const float c = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, i);
        const float s = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, half_rot + i);
        out_v = sm_w[d] * c + sm_w[i] * s;
      }
      q_dst[e] = __float2half(out_v);
    }
    return;
  }

  // Warps H_q (K) and H_q + 1 (V): skip cleanly for padded slots (slot < 0).
  const int64_t slot = SLOT_I64
      ? reinterpret_cast<const int64_t*>(slots_ptr)[m]
      : static_cast<int64_t>(reinterpret_cast<const int32_t*>(slots_ptr)[m]);
  if (slot < 0) return;
  const int64_t phys_blk = slot / block_size;
  const int64_t off = slot - phys_blk * block_size;
  if (phys_blk >= num_phys_blocks) return;

  int gpu_blk = -1;
  if constexpr (!HAS_MAP) {
    gpu_blk = static_cast<int>(phys_blk);
  } else {
    gpu_blk = __ldg(phys_to_gpu + phys_blk);
  }

  const int kv = warp - H_q;  // 0 = K, 1 = V
  const int64_t host_kv_blk_stride = static_cast<int64_t>(2) * block_size * NVFP4_BYTES;
  const int64_t host_gs_blk_stride = static_cast<int64_t>(block_size) * 2;
  const int64_t plane_off = static_cast<int64_t>(kv) * block_size * NVFP4_BYTES + off * NVFP4_BYTES;
  const int64_t gs_off = off * 2 + kv;

  uint8_t* dst_144 = nullptr;
  float* dst_gs = nullptr;
  if (gpu_blk >= 0 && gpu_blk < gpu_blocks) {
    dst_144 = gpu_nvfp4 + static_cast<int64_t>(gpu_blk) * gpu_kv_blk_stride + plane_off;
    dst_gs = gpu_gscale + static_cast<int64_t>(gpu_blk) * gpu_gs_blk_stride + gs_off;
  }
  uint8_t* dst_h_144 = nullptr;
  float* dst_h_gs = nullptr;
  if constexpr (HAS_MAP) {
    dst_h_144 = host_nvfp4 + phys_blk * host_kv_blk_stride + plane_off;
    dst_h_gs = host_gscale + phys_blk * host_gs_blk_stride + gs_off;
  }

  if (kv == 0) {
    // K: GemmaRMSNorm + NeoX partial RoPE + NVFP4 quant
    const __half* k_src = row + H_q * 512 + lane * 8;
    float f[8];
    float sq = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float v = __half2float(k_src[e]);
      f[e] = v;
      sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
    const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);

    float* sm_k = sm_all + H_q * HD;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int d = lane * 8 + e;
      const float wv = 1.0f + __half2float(__ldg(k_norm_w + d));
      sm_k[d] = __half2float(__float2half(f[e] * inv_rms * wv));
    }
    __syncwarp();

    int64_t pos = POS_I64
        ? reinterpret_cast<const int64_t*>(pos_ptr)[m]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[m]);
    if (pos < 0) pos = 0;
    if (pos >= max_pos) pos = max_pos - 1;
    const int half_rot = rotary_dim >> 1;

    float k_rot[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int d = lane * 8 + e;
      float out_v = sm_k[d];
      if (d < half_rot) {
        const float c = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, d);
        const float s = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, half_rot + d);
        out_v = sm_k[d] * c - sm_k[d + half_rot] * s;
      } else if (d < rotary_dim) {
        const int i = d - half_rot;
        const float c = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, i);
        const float s = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, half_rot + i);
        out_v = sm_k[d] * c + sm_k[i] * s;
      }
      k_rot[e] = __half2float(__float2half(out_v));
    }
    if (host_slab != nullptr && host_k_prec > HOST_PREC_NONE) {
      const int k_bytes = host_plane_bytes(host_k_prec);
      const int slot_bytes = k_bytes + host_plane_bytes(host_v_prec);
      const int64_t tok_idx = phys_blk * block_size + off;
      uint8_t* hk_dst = host_slab + tok_idx * slot_bytes;
      if (host_k_prec == HOST_PREC_FP16) {
        store_host_plane_f32<HOST_PREC_FP16>(k_rot, hk_dst, lane);
      } else if (host_k_prec == HOST_PREC_INT8) {
        store_host_plane_f32<HOST_PREC_INT8>(k_rot, hk_dst, lane);
      }
    }
    quant_vec256_warp(k_rot, lane, dst_144, dst_gs, dst_h_144, dst_h_gs);
  } else {
    // V: raw FP16 -> optional unified Host V mirror (INT8-g32 288B / FP16 512B) + NVFP4 quant
    const __half* v_src = row + H_q * 512 + HD + lane * 8;
    float vf[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      vf[e] = __half2float(v_src[e]);
    }
    if (host_slab != nullptr && host_v_prec > HOST_PREC_NONE) {
      const int k_bytes = host_plane_bytes(host_k_prec);
      const int slot_bytes = k_bytes + host_plane_bytes(host_v_prec);
      const int64_t tok_idx = phys_blk * block_size + off;
      uint8_t* hv_dst = host_slab + tok_idx * slot_bytes + k_bytes;
      if (host_v_prec == HOST_PREC_FP16) {
        if ((reinterpret_cast<uintptr_t>(v_src) & 15u) == 0u) {
          *reinterpret_cast<uint4*>(hv_dst + lane * 16) = ldg16(v_src);
        } else {
          __half2 h2[4];
#pragma unroll
          for (int e = 0; e < 4; e++) h2[e] = __halves2half2(v_src[2 * e], v_src[2 * e + 1]);
          *reinterpret_cast<uint4*>(hv_dst + lane * 16) = *reinterpret_cast<const uint4*>(h2);
        }
      } else if (host_v_prec == HOST_PREC_INT8) {
        store_host_plane_f32<HOST_PREC_INT8>(vf, hv_dst, lane);
      }
    }
    quant_vec256_warp(vf, lane, dst_144, dst_gs, dst_h_144, dst_h_gs);
  }
}

// ============================================================================
// 2b. Persistent SM-Capped Host-UVA Slab Write Kernels (for Volta SM-Splitting)
//     Run on a dedicated aux UVA stream with 4..8 persistent CTAs so Host-UVA
//     PCIe writes overlap cleanly behind QSA Indexer + GPU NVFP4 + FlashAttn!
// ============================================================================
constexpr int kMaxAuxDynSmem = 53248;  // 52 KiB (> 96 KiB / 2 on sm_70 -> 1 CTA/SM)

template <auto KernelFn>
inline void ensure_qsa_dyn_smem_optin(int smem_bytes) {
  if (smem_bytes <= 49152) return;
  static int s_configured = 0;
  if (s_configured < smem_bytes) {
    cudaError_t err = cudaFuncSetAttribute(
        KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    TORCH_CHECK(err == cudaSuccess, "q4s_qsa_nvfp4: cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
    s_configured = smem_bytes;
  }
}

template <bool SLOT_I64>
__global__ void __launch_bounds__(64)
k_q4s_host_slab_write_kv(
    const __half* __restrict__ k_ptr,
    int64_t k_stride0,
    const __half* __restrict__ v_ptr,
    int64_t v_stride0,
    const void* __restrict__ slots_ptr,
    uint8_t* __restrict__ host_slab,
    int host_k_prec,
    int host_v_prec,
    int block_size,
    int num_phys_blocks,
    int M) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int my_prec = (warp == 0) ? host_k_prec : host_v_prec;
  if (my_prec <= HOST_PREC_NONE) return;

  const int k_bytes = host_plane_bytes(host_k_prec);
  const int slot_bytes = k_bytes + host_plane_bytes(host_v_prec);
  const int plane_off_bytes = (warp == 1) ? k_bytes : 0;

  for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
    const int64_t slot = SLOT_I64
        ? reinterpret_cast<const int64_t*>(slots_ptr)[m]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(slots_ptr)[m]);
    if (slot < 0) continue;
    const int64_t phys_blk = slot / block_size;
    if (phys_blk >= num_phys_blocks) continue;

    const __half* src = ((warp == 0) ? (k_ptr + static_cast<int64_t>(m) * k_stride0)
                                     : (v_ptr + static_cast<int64_t>(m) * v_stride0))
                        + lane * 8;
    uint8_t* h_dst = host_slab + slot * slot_bytes + plane_off_bytes;
    if (my_prec == HOST_PREC_FP16) {
      if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(h_dst + lane * 16) = ldg16(src);
      } else {
        __half2 h2[4];
#pragma unroll
        for (int e = 0; e < 4; e++) h2[e] = __halves2half2(src[2 * e], src[2 * e + 1]);
        *reinterpret_cast<uint4*>(h_dst + lane * 16) = *reinterpret_cast<const uint4*>(h2);
      }
    } else if (my_prec == HOST_PREC_INT8) {
      float f[8];
#pragma unroll
      for (int e = 0; e < 8; e++) f[e] = __half2float(src[e]);
      store_host_plane_f32<HOST_PREC_INT8>(f, h_dst, lane);
    }
  }
}

template <bool POS_I64, bool SLOT_I64, bool CS_FP32>
__global__ void __launch_bounds__(64)
k_q4s_host_slab_write_prep(
    const __half* __restrict__ raw_qkv,
    int64_t qkv_stride0,
    const void* __restrict__ pos_ptr,
    const void* __restrict__ cos_sin_cache,
    int max_pos,
    int rotary_dim,
    const __half* __restrict__ k_norm_w,
    float eps,
    const void* __restrict__ slots_ptr,
    uint8_t* __restrict__ host_slab,
    int host_k_prec,
    int host_v_prec,
    int H_q,
    int block_size,
    int num_phys_blocks,
    int M) {
  __shared__ float sm_k[HD];
  const int warp = threadIdx.x >> 5;  // 0 = K, 1 = V
  const int lane = threadIdx.x & 31;
  const int my_prec = (warp == 0) ? host_k_prec : host_v_prec;
  if (my_prec <= HOST_PREC_NONE) return;

  const int k_bytes = host_plane_bytes(host_k_prec);
  const int slot_bytes = k_bytes + host_plane_bytes(host_v_prec);
  const int half_rot = rotary_dim >> 1;

  for (int m = static_cast<int>(blockIdx.x); m < M; m += static_cast<int>(gridDim.x)) {
    const int64_t slot = SLOT_I64
        ? reinterpret_cast<const int64_t*>(slots_ptr)[m]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(slots_ptr)[m]);
    if (slot < 0) continue;
    const int64_t phys_blk = slot / block_size;
    if (phys_blk >= num_phys_blocks) continue;

    const __half* row = raw_qkv + static_cast<int64_t>(m) * qkv_stride0;
    if (warp == 0) {
      const __half* k_src = row + H_q * 512 + lane * 8;
      float f[8];
      float sq = 0.0f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const float v = __half2float(k_src[e]);
        f[e] = v;
        sq = fmaf(v, v, sq);
      }
#pragma unroll
      for (int sh = 16; sh >= 1; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
      const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int d = lane * 8 + e;
        const float wv = 1.0f + __half2float(__ldg(k_norm_w + d));
        sm_k[d] = __half2float(__float2half(f[e] * inv_rms * wv));
      }
      __syncwarp();

      int64_t pos = POS_I64
          ? reinterpret_cast<const int64_t*>(pos_ptr)[m]
          : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[m]);
      if (pos < 0) pos = 0;
      if (pos >= max_pos) pos = max_pos - 1;

      float k_rot[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int d = lane * 8 + e;
        float out_v = sm_k[d];
        if (d < half_rot) {
          const float c = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, d);
          const float s = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, half_rot + d);
          out_v = sm_k[d] * c - sm_k[d + half_rot] * s;
        } else if (d < rotary_dim) {
          const int i = d - half_rot;
          const float c = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, i);
          const float s = load_cos_sin_elem<CS_FP32>(cos_sin_cache, pos, rotary_dim, half_rot + i);
          out_v = sm_k[d] * c + sm_k[i] * s;
        }
        k_rot[e] = __half2float(__float2half(out_v));
      }
      uint8_t* hk_dst = host_slab + slot * slot_bytes;
      if (host_k_prec == HOST_PREC_FP16) {
        store_host_plane_f32<HOST_PREC_FP16>(k_rot, hk_dst, lane);
      } else if (host_k_prec == HOST_PREC_INT8) {
        store_host_plane_f32<HOST_PREC_INT8>(k_rot, hk_dst, lane);
      }
    } else {
      const __half* v_src = row + H_q * 512 + HD + lane * 8;
      uint8_t* hv_dst = host_slab + slot * slot_bytes + k_bytes;
      if (host_v_prec == HOST_PREC_FP16) {
        if ((reinterpret_cast<uintptr_t>(v_src) & 15u) == 0u) {
          *reinterpret_cast<uint4*>(hv_dst + lane * 16) = ldg16(v_src);
        } else {
          __half2 h2[4];
#pragma unroll
          for (int e = 0; e < 4; e++) h2[e] = __halves2half2(v_src[2 * e], v_src[2 * e + 1]);
          *reinterpret_cast<uint4*>(hv_dst + lane * 16) = *reinterpret_cast<const uint4*>(h2);
        }
      } else if (host_v_prec == HOST_PREC_INT8) {
        float vf[8];
#pragma unroll
        for (int e = 0; e < 8; e++) vf[e] = __half2float(v_src[e]);
        store_host_plane_f32<HOST_PREC_INT8>(vf, hv_dst, lane);
      }
    }
  }
}

__device__ __forceinline__ void plan_try_install_block(
    int pb,
    bool need_copy,
    int ep,
    int gpu_blocks,
    int num_phys_blocks,
    int max_promote,
    int& hand,
    int& n_promote,
    int* __restrict__ phys_to_gpu,
    int* __restrict__ gpu_to_phys,
    int* __restrict__ gpu_epoch,
    int* __restrict__ promote_queue) {
  if (pb < 0 || pb >= num_phys_blocks) return;
  const int cur = phys_to_gpu[pb];
  if (cur >= 0) {
    gpu_epoch[cur] = ep;
    return;
  }
  int victim = -1;
  for (int step = 0; step < gpu_blocks; step++) {
    const int cand = (hand + step) % gpu_blocks;
    if (gpu_epoch[cand] != ep) {
      victim = cand;
      break;
    }
  }
  if (victim < 0) return;  // All GPU blocks actively pinned in this step; host fallback handles pb.
  const int old_pb = gpu_to_phys[victim];
  if (old_pb >= 0 && old_pb < num_phys_blocks) {
    phys_to_gpu[old_pb] = -1;
  }
  gpu_to_phys[victim] = pb;
  phys_to_gpu[pb] = victim;
  gpu_epoch[victim] = ep;
  hand = (victim + 1) % gpu_blocks;
  if (need_copy && n_promote < max_promote) {
    promote_queue[1 + 2 * n_promote] = pb;
    promote_queue[1 + 2 * n_promote + 1] = victim;
    n_promote++;
  }
}

// ============================================================================
// 3. GPU-Side Block-Resident Pool Manager (Pool Mode only, 100% CUDA-graph safe)
// ============================================================================
template <bool SLOT_I64>
__global__ void __launch_bounds__(256)
k_q4s_nvfp4_plan_blocks(
    const void* __restrict__ slots_ptr,
    int num_slots,
    const int* __restrict__ block_table,
    int bt_stride0,
    int num_reqs,
    int max_blocks,
    const int* __restrict__ lengths,
    int* __restrict__ phys_to_gpu,
    int* __restrict__ gpu_to_phys,
    int* __restrict__ gpu_epoch,
    int* __restrict__ clock_epoch,
    int* __restrict__ promote_queue,
    int max_promote,
    int block_size,
    int gpu_blocks,
    int num_phys_blocks,
    bool promote_from_host) {
  __shared__ int s_ep;
  __shared__ int s_wrap;
  __shared__ int s_has_miss;

  const int tid = threadIdx.x;
  if (tid == 0) {
    int ep = clock_epoch[1] + 1;
    int wrap = 0;
    if (ep <= 0 || ep >= 0x7FFFFFF0) {
      wrap = 1;
      ep = 1;
    }
    clock_epoch[1] = ep;
    promote_queue[0] = 0;
    s_ep = ep;
    s_wrap = wrap;
    s_has_miss = 0;
  }
  __syncthreads();

  const int ep = s_ep;
  if (s_wrap) {
    for (int g = tid; g < gpu_blocks; g += blockDim.x) {
      gpu_epoch[g] = 0;
    }
    __syncthreads();
  }

  // Pass 1 (256-thread parallel): stamp epoch on resident blocks & detect any miss.
  int local_miss = 0;
  if (block_table != nullptr && lengths != nullptr) {
    for (int r = 0; r < num_reqs; r++) {
      const int sl = __ldg(lengths + r);
      if (sl <= 0) continue;
      int nb = (sl + block_size - 1) / block_size;
      if (nb > max_blocks) nb = max_blocks;
      const int* bt_row = block_table + static_cast<int64_t>(r) * bt_stride0;
      for (int b = tid; b < nb; b += blockDim.x) {
        const int pb = __ldg(bt_row + b);
        if (pb >= 0 && pb < num_phys_blocks) {
          const int gb = phys_to_gpu[pb];
          if (gb >= 0) {
            gpu_epoch[gb] = ep;
          } else {
            local_miss = 1;
          }
        }
      }
    }
  }
  if (slots_ptr != nullptr) {
    for (int i = tid; i < num_slots; i += blockDim.x) {
      const int64_t s = SLOT_I64
          ? reinterpret_cast<const int64_t*>(slots_ptr)[i]
          : static_cast<int64_t>(reinterpret_cast<const int32_t*>(slots_ptr)[i]);
      if (s < 0) continue;
      const int pb = static_cast<int>(s / block_size);
      if (pb >= 0 && pb < num_phys_blocks) {
        const int gb = phys_to_gpu[pb];
        if (gb >= 0) {
          gpu_epoch[gb] = ep;
        } else {
          local_miss = 1;
        }
      }
    }
  }
  if (local_miss) {
    atomicOr(&s_has_miss, 1);
  }
  __syncthreads();

  // Fast exit: 99.9% of steady-state decode steps have zero misses -> ~4 us total!
  if (s_has_miss == 0 || tid != 0) return;

  // Pass 2 (miss-only): allocate/evict CLOCK slots for missing active blocks.
  int hand = clock_epoch[0];
  if (hand < 0 || hand >= gpu_blocks) hand = 0;
  int n_promote = 0;

  if (block_table != nullptr && lengths != nullptr) {
    for (int r = 0; r < num_reqs; r++) {
      const int sl = lengths[r];
      if (sl <= 0) continue;
      int nb = (sl + block_size - 1) / block_size;
      if (nb > max_blocks) nb = max_blocks;
      const int* bt_row = block_table + static_cast<int64_t>(r) * bt_stride0;
      for (int b = 0; b < nb; b++) {
        plan_try_install_block(
            bt_row[b], promote_from_host, ep, gpu_blocks, num_phys_blocks, max_promote,
            hand, n_promote, phys_to_gpu, gpu_to_phys, gpu_epoch, promote_queue);
      }
    }
  }
  if (slots_ptr != nullptr) {
    for (int i = 0; i < num_slots; i++) {
      const int64_t s = SLOT_I64
          ? reinterpret_cast<const int64_t*>(slots_ptr)[i]
          : static_cast<int64_t>(reinterpret_cast<const int32_t*>(slots_ptr)[i]);
      if (s < 0) continue;
      const int pb = static_cast<int>(s / block_size);
      plan_try_install_block(
          pb, promote_from_host, ep, gpu_blocks, num_phys_blocks, max_promote,
          hand, n_promote, phys_to_gpu, gpu_to_phys, gpu_epoch, promote_queue);
    }
  }

  clock_epoch[0] = hand;
  promote_queue[0] = n_promote;
}

__global__ void __launch_bounds__(256)
k_q4s_nvfp4_promote_blocks(
    const int* __restrict__ promote_queue,
    uint8_t* __restrict__ gpu_nvfp4,
    float* __restrict__ gpu_gscale,
    const uint8_t* __restrict__ host_nvfp4,
    const float* __restrict__ host_gscale,
    int block_size) {
  const int n_promote = promote_queue[0];
  if (n_promote <= 0) return;

  const int64_t blk_u4 = (static_cast<int64_t>(2) * block_size * NVFP4_BYTES) / 16;
  const int64_t blk_gs = static_cast<int64_t>(block_size) * 2;

  for (int p = blockIdx.x; p < n_promote; p += gridDim.x) {
    const int pb = promote_queue[1 + 2 * p];
    const int gb = promote_queue[1 + 2 * p + 1];
    const uint4* src_u4 = reinterpret_cast<const uint4*>(
        host_nvfp4 + static_cast<int64_t>(pb) * blk_u4 * 16);
    uint4* dst_u4 = reinterpret_cast<uint4*>(
        gpu_nvfp4 + static_cast<int64_t>(gb) * blk_u4 * 16);
    for (int64_t i = threadIdx.x; i < blk_u4; i += blockDim.x) {
      dst_u4[i] = src_u4[i];
    }
    const float* src_gs = host_gscale + static_cast<int64_t>(pb) * blk_gs;
    float* dst_gs = gpu_gscale + static_cast<int64_t>(gb) * blk_gs;
    for (int64_t i = threadIdx.x; i < blk_gs; i += blockDim.x) {
      dst_gs[i] = src_gs[i];
    }
  }
}

// ============================================================================
// 4. Native H=4 / H=8 Zero-Spill Split-KV NVFP4 Sparse/Dense Attention Kernel
// ============================================================================
template <int HQ, bool DENSE, bool HAS_MAP, bool SAVE_SCORES = false>
__global__ void __launch_bounds__(128)
k_q4s_nvfp4_attn(
    const __half* __restrict__ q_ptr,
    int64_t q_s0,
    int64_t q_s1,
    const int* __restrict__ indices,
    int64_t idx_s0,
    int W,
    const int* __restrict__ block_table,
    int64_t bt_s0,
    int num_reqs,
    int max_blocks,
    const int* __restrict__ token_to_req,
    const void* __restrict__ positions_ptr,
    bool pos_is_i64,
    const int* __restrict__ lengths,
    const uint8_t* __restrict__ gpu_nvfp4,
    const float* __restrict__ gpu_gscale,
    int64_t gpu_kv_blk_stride,
    int64_t gpu_gs_blk_stride,
    const int* __restrict__ phys_to_gpu,
    const uint8_t* __restrict__ host_nvfp4,
    const float* __restrict__ host_gscale,
    int block_size,
    int blk_shift,
    int blk_mask,
    int num_phys_blocks,
    int H_q_total,
    float scale_f32,
    void* __restrict__ out_ptr,
    int64_t out_s0,
    int64_t out_s1,
    bool out_is_fp32,
    const __half* __restrict__ gate_ptr,
    int64_t gate_s0,
    int64_t gate_s1,
    float* __restrict__ lse_ptr,
    int64_t lse_s0,
    bool lse_base2,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    float* __restrict__ scores_buf,
    int scores_w) {
  constexpr int NW = 4;
  __shared__ float sm_m[NW][HQ];
  __shared__ float sm_l[NW][HQ];
  __shared__ float sm_o[NW][HD];

  const int m = blockIdx.x;
  const int split_id = blockIdx.y;
  const int num_splits = gridDim.y;
  const int h0 = blockIdx.z * HQ;
  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;

  // Determine valid logical token upper bound max_tok for row m.
  const int req = __ldg(token_to_req + m);
  const int64_t pos = pos_is_i64
      ? reinterpret_cast<const int64_t*>(positions_ptr)[m]
      : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions_ptr)[m]);
  int64_t max_tok = -1;
  if (req >= 0 && req < num_reqs && pos >= 0) {
    const int64_t sl = static_cast<int64_t>(__ldg(lengths + req));
    max_tok = (sl - 1 < pos) ? (sl - 1) : pos;
  }

  // Load query heads into FP16x2 registers once (16 regs for HQ=4 -> 2x lower reg pressure + Volta __hfma2 QK!).
  __half2 qh2[HQ][4];
#pragma unroll
  for (int h = 0; h < HQ; h++) {
    const int hg = h0 + h;
    if (hg < H_q_total) {
      const __half* qr = q_ptr + static_cast<int64_t>(m) * q_s0 + static_cast<int64_t>(hg) * q_s1 + lane * 8;
      if ((reinterpret_cast<uintptr_t>(qr) & 15u) == 0u) {
        const uint4 qraw = ldg16(qr);
        qh2[h][0] = *reinterpret_cast<const __half2*>(&qraw.x);
        qh2[h][1] = *reinterpret_cast<const __half2*>(&qraw.y);
        qh2[h][2] = *reinterpret_cast<const __half2*>(&qraw.z);
        qh2[h][3] = *reinterpret_cast<const __half2*>(&qraw.w);
      } else {
#pragma unroll
        for (int p = 0; p < 4; p++) {
          qh2[h][p] = __halves2half2(qr[2 * p], qr[2 * p + 1]);
        }
      }
    } else {
#pragma unroll
      for (int p = 0; p < 4; p++) qh2[h][p] = __float2half2_rn(0.0f);
    }
  }

  float acc[HQ][8];
  float m_val[HQ];
  float l_val[HQ];
#pragma unroll
  for (int h = 0; h < HQ; h++) {
    m_val[h] = -INFINITY;
    l_val[h] = 0.0f;
#pragma unroll
    for (int d = 0; d < 8; d++) acc[h][d] = 0.0f;
  }

  if (max_tok >= 0) {
    const int64_t total_items = DENSE ? (max_tok + 1) : static_cast<int64_t>(W);
    int64_t per_split = (total_items + num_splits - 1) / num_splits;
    per_split = (per_split + 3) & ~3LL;  // keep 4-token compressed QSA groups intact
    const int64_t range_start = static_cast<int64_t>(split_id) * per_split;
    const int64_t range_end =
        (range_start + per_split < total_items) ? (range_start + per_split) : total_items;

    const int* req_bt = block_table + static_cast<int64_t>(req) * bt_s0;
    const int* row_idx = DENSE ? nullptr : (indices + static_cast<int64_t>(m) * idx_s0);

    const float scale_256_l2e = scale_f32 * (256.0f * LOG2E);
    const int64_t host_kv_blk_stride = static_cast<int64_t>(2) * block_size * NVFP4_BYTES;
    const int64_t kv_plane_stride = static_cast<int64_t>(block_size) * NVFP4_BYTES;
    const int64_t host_gs_blk_stride = static_cast<int64_t>(block_size) * 2;

    int last_lblk = -1;
    const uint8_t* last_kv_blk = nullptr;
    const float* last_gs_blk = nullptr;

    for (int64_t c0 = range_start + static_cast<int64_t>(w) * 4;
         c0 < range_end;
         c0 += static_cast<int64_t>(NW) * 4) {
      const int sub_end = (c0 + 4 <= range_end) ? 4 : static_cast<int>(range_end - c0);
      for (int sub = 0; sub < sub_end; sub++) {
        const int64_t item = c0 + sub;
        const int64_t tok = DENSE ? item : static_cast<int64_t>(__ldg(row_idx + item));
        if constexpr (!DENSE) {
          if (tok < 0 || tok > max_tok) {
            if constexpr (SAVE_SCORES) {
              if (lane == 0 && item < scores_w) {
                float* sd = scores_buf + (static_cast<int64_t>(m) * scores_w + item) * H_q_total + h0;
                if constexpr (HQ == 4) {
                  if ((H_q_total & 3) == 0 && (h0 & 3) == 0 && h0 + 4 <= H_q_total) {
                    *reinterpret_cast<float4*>(sd) = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                  } else {
#pragma unroll
                    for (int h = 0; h < HQ; h++) if (h0 + h < H_q_total) sd[h] = -INFINITY;
                  }
                } else {
#pragma unroll
                  for (int h = 0; h < HQ; h++) if (h0 + h < H_q_total) sd[h] = -INFINITY;
                }
              }
            }
            continue;
          }
        }
        int lblk, off;
        if (blk_shift >= 0) {
          const uint32_t utok = static_cast<uint32_t>(tok);
          lblk = static_cast<int>(utok >> blk_shift);
          off = static_cast<int>(utok & static_cast<uint32_t>(blk_mask));
        } else {
          lblk = static_cast<int>(tok / block_size);
          off = static_cast<int>(tok - static_cast<int64_t>(lblk) * block_size);
        }
        if (lblk != last_lblk) {
          if (lblk >= max_blocks) {
            last_lblk = -1;
            if constexpr (SAVE_SCORES) {
              if (lane == 0 && item < scores_w) {
                float* sd = scores_buf + (static_cast<int64_t>(m) * scores_w + item) * H_q_total + h0;
#pragma unroll
                for (int h = 0; h < HQ; h++) if (h0 + h < H_q_total) sd[h] = -INFINITY;
              }
            }
            continue;
          }
          const int phys_blk = __ldg(req_bt + lblk);
          if (phys_blk < 0 || phys_blk >= num_phys_blocks) {
            last_lblk = -1;
            if constexpr (SAVE_SCORES) {
              if (lane == 0 && item < scores_w) {
                float* sd = scores_buf + (static_cast<int64_t>(m) * scores_w + item) * H_q_total + h0;
#pragma unroll
                for (int h = 0; h < HQ; h++) if (h0 + h < H_q_total) sd[h] = -INFINITY;
              }
            }
            continue;
          }
          if constexpr (!HAS_MAP) {
            last_kv_blk = gpu_nvfp4 + static_cast<int64_t>(phys_blk) * gpu_kv_blk_stride;
            last_gs_blk = gpu_gscale + static_cast<int64_t>(phys_blk) * gpu_gs_blk_stride;
          } else {
            const int gblk = __ldg(phys_to_gpu + phys_blk);
            if (gblk >= 0) {
              last_kv_blk = gpu_nvfp4 + static_cast<int64_t>(gblk) * gpu_kv_blk_stride;
              last_gs_blk = gpu_gscale + static_cast<int64_t>(gblk) * gpu_gs_blk_stride;
            } else {
              last_kv_blk = host_nvfp4 + static_cast<int64_t>(phys_blk) * host_kv_blk_stride;
              last_gs_blk = host_gscale + static_cast<int64_t>(phys_blk) * host_gs_blk_stride;
            }
          }
          last_lblk = lblk;
        }

        const uint8_t* k_tok = last_kv_blk + static_cast<int64_t>(off) * NVFP4_BYTES;
        const uint8_t* v_tok = k_tok + kv_plane_stride;
        const float* gs_tok = last_gs_blk + static_cast<int64_t>(off) * 2;

        // Overlap both K and V HBM loads upfront before QK compute!
        const uint32_t k_u32 = ldg4(k_tok + lane * 4);
        const uint8_t k_sc8 = ldg1(k_tok + 128 + (lane >> 1));
        const float2 kv_gsc = *reinterpret_cast<const float2*>(gs_tok);
        const uint32_t v_u32 = ldg4(v_tok + lane * 4);
        const uint8_t v_sc8 = ldg1(v_tok + 128 + (lane >> 1));

        // Volta native FP16x2 __hfma2 QK dot directly on e2m1x8_to_h2 (zero F2F, 2x throughput!)
        __half2 kh2[4];
        e2m1x8_to_h2(k_u32, e4m3_to_sghi2(k_sc8), kh2);

        const float k_mult = kv_gsc.x * scale_256_l2e;
        float score[HQ];
#pragma unroll
        for (int h = 0; h < HQ; h++) {
          __half2 d2 = __hmul2(qh2[h][0], kh2[0]);
          d2 = __hfma2(qh2[h][1], kh2[1], d2);
          d2 = __hfma2(qh2[h][2], kh2[2], d2);
          d2 = __hfma2(qh2[h][3], kh2[3], d2);
          const float2 df = __half22float2(d2);
          float dot = df.x + df.y;
#pragma unroll
          for (int sh = 16; sh >= 1; sh >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, sh);
          }
          score[h] = dot * k_mult;
        }

        if constexpr (SAVE_SCORES) {
          if (lane == 0 && item < scores_w) {
            float* sd = scores_buf + (static_cast<int64_t>(m) * scores_w + item) * H_q_total + h0;
            if constexpr (HQ == 4) {
              if ((H_q_total & 3) == 0 && (h0 & 3) == 0 && h0 + 4 <= H_q_total) {
                *reinterpret_cast<float4*>(sd) = make_float4(score[0], score[1], score[2], score[3]);
              } else {
#pragma unroll
                for (int h = 0; h < HQ; h++) if (h0 + h < H_q_total) sd[h] = score[h];
              }
            } else {
              if ((H_q_total & 3) == 0 && (h0 & 3) == 0 && h0 + 8 <= H_q_total) {
                *reinterpret_cast<float4*>(sd) = make_float4(score[0], score[1], score[2], score[3]);
                *reinterpret_cast<float4*>(sd + 4) = make_float4(score[4], score[5], score[6], score[7]);
              } else {
#pragma unroll
                for (int h = 0; h < HQ; h++) if (h0 + h < H_q_total) sd[h] = score[h];
              }
            }
          }
        }

        float vf[8];
        e2m1x8_to_f32(v_u32, e4m3_to_sghi2(v_sc8), vf);
        const float v_sc256 = kv_gsc.y * 256.0f;

        // Warp-uniform online softmax + FP32 PV accumulation.
#pragma unroll
        for (int h = 0; h < HQ; h++) {
          const float s = score[h];
          float w_v;
          if (s > m_val[h]) {
            const float alpha = (l_val[h] > 0.0f) ? exp2f(m_val[h] - s) : 0.0f;
            l_val[h] = l_val[h] * alpha + 1.0f;
            m_val[h] = s;
#pragma unroll
            for (int d = 0; d < 8; d++) acc[h][d] *= alpha;
            w_v = v_sc256;
          } else {
            const float p = exp2f(s - m_val[h]);
            l_val[h] += p;
            w_v = p * v_sc256;
          }
#pragma unroll
          for (int d = 0; d < 8; d++) {
            acc[h][d] = fmaf(w_v, vf[d], acc[h][d]);
          }
        }
      }
    }
  }

  // Merge NW = 4 warps inside CTA using 4.5 KB SMEM (1 head at a time).
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < HQ; h++) {
      sm_m[w][h] = m_val[h];
      sm_l[w][h] = l_val[h];
    }
  }
  __syncthreads();

  const int d0 = tid * 2;
  const int d1 = d0 + 1;

#pragma unroll
  for (int h = 0; h < HQ; h++) {
    const int hg = h0 + h;
    if (hg >= H_q_total) break;

#pragma unroll
    for (int e = 0; e < 8; e++) {
      sm_o[w][lane * 8 + e] = acc[h][e];
    }
    __syncthreads();

    float M = -INFINITY;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) M = fmaxf(M, sm_m[ww][h]);
    float sw[NW];
    float L = 0.0f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) {
      const float lw = sm_l[ww][h];
      const float fac = (lw > 0.0f) ? exp2f(sm_m[ww][h] - M) : 0.0f;
      sw[ww] = fac;
      L += lw * fac;
    }

    float o0 = 0.0f;
    float o1 = 0.0f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) {
      o0 = fmaf(sw[ww], sm_o[ww][d0], o0);
      o1 = fmaf(sw[ww], sm_o[ww][d1], o1);
    }

    if (num_splits == 1) {
      const float inv_L = (L > 0.0f) ? (1.0f / L) : 0.0f;
      o0 *= inv_L;
      o1 *= inv_L;
      if (gate_ptr != nullptr) {
        const __half* gr = gate_ptr + static_cast<int64_t>(m) * gate_s0 + static_cast<int64_t>(hg) * gate_s1;
        const float g0 = __half2float(gr[d0]);
        const float g1 = __half2float(gr[d1]);
        o0 = __half2float(__float2half(o0)) / (1.0f + expf(-g0));
        o1 = __half2float(__float2half(o1)) / (1.0f + expf(-g1));
      }
      const int64_t o_off = static_cast<int64_t>(m) * out_s0 + static_cast<int64_t>(hg) * out_s1;
      if (out_is_fp32) {
        float* od = reinterpret_cast<float*>(out_ptr) + o_off;
        od[d0] = o0;
        od[d1] = o1;
      } else {
        __half* od = reinterpret_cast<__half*>(out_ptr) + o_off;
        od[d0] = __float2half(o0);
        od[d1] = __float2half(o1);
      }
      if (lse_ptr != nullptr && tid == 0) {
        lse_ptr[static_cast<int64_t>(m) * lse_s0 + hg] =
            (L > 0.0f) ? ((M + log2f(L)) * (lse_base2 ? 1.0f : LN2)) : -INFINITY;
      }
    } else {
      const int64_t slot_idx =
          (static_cast<int64_t>(m) * num_splits + split_id) * H_q_total + hg;
      float* po = part_o + slot_idx * HD;
      po[d0] = o0;
      po[d1] = o1;
      if (tid == 0) {
        part_ml[slot_idx] = make_float2(M, L);
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 5. Split-KV Combine Kernel + Fused Sigmoid Gate + Optional FP32 LSE
//    Grid: (M, H_q), Block: 128 threads (2 dims/thread -> 256 dims)
// ============================================================================
__global__ void __launch_bounds__(128)
k_q4s_nvfp4_combine(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    int num_splits,
    int H_q_total,
    void* __restrict__ out_ptr,
    int64_t out_s0,
    int64_t out_s1,
    bool out_is_fp32,
    const __half* __restrict__ gate_ptr,
    int64_t gate_s0,
    int64_t gate_s1,
    float* __restrict__ lse_ptr,
    int64_t lse_s0,
    bool lse_base2) {
  __shared__ float sm_w[MAX_SPLITS];
  __shared__ float sm_m_part[2];
  __shared__ float sm_l_part[2];
  __shared__ float sm_M;
  __shared__ float sm_inv_L;

  const int m = blockIdx.x;
  const int hg = blockIdx.y;
  const int tid = threadIdx.x;

  // Parallel warp reduction over up to 64 splits (threads 0..63 = 2 warps!)
  if (tid < 64) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float ms = -INFINITY;
    float ls = 0.0f;
    if (tid < num_splits) {
      const float2 ml = part_ml[(static_cast<int64_t>(m) * num_splits + tid) * H_q_total + hg];
      ms = ml.x;
      ls = ml.y;
    }
    float wm = ms;
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, sh));
    if (lane == 0) sm_m_part[warp] = wm;
    __syncwarp();
    // Wait for both warps via full block sync below
    sm_w[tid] = ms;
    // temporarily stash ls in registers, read global M after __syncthreads()
    __syncthreads();
    const float M = fmaxf(sm_m_part[0], sm_m_part[1]);
    const float fac = (tid < num_splits && ls > 0.0f) ? exp2f(ms - M) : 0.0f;
    sm_w[tid] = fac;
    float wl = ls * fac;
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) wl += __shfl_xor_sync(0xffffffffu, wl, sh);
    if (lane == 0) sm_l_part[warp] = wl;
    __syncthreads();
    if (tid == 0) {
      const float L = sm_l_part[0] + sm_l_part[1];
      sm_M = M;
      sm_inv_L = (L > 0.0f) ? (1.0f / L) : 0.0f;
      if (lse_ptr != nullptr) {
        lse_ptr[static_cast<int64_t>(m) * lse_s0 + hg] =
            (L > 0.0f) ? ((M + log2f(L)) * (lse_base2 ? 1.0f : LN2)) : -INFINITY;
      }
    }
  } else {
    __syncthreads();
    __syncthreads();
  }
  __syncthreads();

  const int d0 = tid * 2;
  const int d1 = d0 + 1;
  float o0 = 0.0f;
  float o1 = 0.0f;
  const int64_t base_row = static_cast<int64_t>(m) * num_splits * H_q_total + hg;
  const int64_t step_split = static_cast<int64_t>(H_q_total) * HD;
  const float* po = part_o + base_row * HD + d0;
  for (int s = 0; s < num_splits; s++) {
    const float ws = sm_w[s];
    if (ws != 0.0f) {
      const float2 v2 = *reinterpret_cast<const float2*>(po + s * step_split);
      o0 = fmaf(ws, v2.x, o0);
      o1 = fmaf(ws, v2.y, o1);
    }
  }
  const float inv_L = sm_inv_L;
  o0 *= inv_L;
  o1 *= inv_L;

  if (gate_ptr != nullptr) {
    const __half* gr = gate_ptr + static_cast<int64_t>(m) * gate_s0 + static_cast<int64_t>(hg) * gate_s1;
    const float g0 = __half2float(gr[d0]);
    const float g1 = __half2float(gr[d1]);
    o0 = __half2float(__float2half(o0)) / (1.0f + expf(-g0));
    o1 = __half2float(__float2half(o1)) / (1.0f + expf(-g1));
  }

  const int64_t o_off = static_cast<int64_t>(m) * out_s0 + static_cast<int64_t>(hg) * out_s1;
  if (out_is_fp32) {
    float* od = reinterpret_cast<float*>(out_ptr) + o_off;
    od[d0] = o0;
    od[d1] = o1;
  } else {
    __half* od = reinterpret_cast<__half*>(out_ptr) + o_off;
    od[d0] = __float2half(o0);
    od[d1] = __float2half(o1);
  }
}

// ============================================================================
// 6. Gather & Dequantize Helpers (for unit tests, SQNR parity, and fallback)
// ============================================================================
template <bool POS_I64, bool HAS_MAP>
__global__ void __launch_bounds__(64)
k_q4s_nvfp4_gather_kv_fp16(
    const int* __restrict__ indices,
    int64_t idx_s0,
    int W,
    const int* __restrict__ block_table,
    int64_t bt_s0,
    int num_reqs,
    int max_blocks,
    const int* __restrict__ token_to_req,
    const void* __restrict__ positions_ptr,
    const int* __restrict__ lengths,
    const uint8_t* __restrict__ gpu_nvfp4,
    const float* __restrict__ gpu_gscale,
    int64_t gpu_kv_blk_stride,
    int64_t gpu_gs_blk_stride,
    const int* __restrict__ phys_to_gpu,
    const uint8_t* __restrict__ host_nvfp4,
    const float* __restrict__ host_gscale,
    int block_size,
    int num_phys_blocks,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v) {
  const int m = blockIdx.x;
  const int c = blockIdx.y;
  const int kv = threadIdx.x >> 5;  // 0 = K, 1 = V
  const int lane = threadIdx.x & 31;

  __half* dst = ((kv == 0) ? out_k : out_v)
                + (static_cast<int64_t>(m) * W + c) * HD + lane * 8;

  const int req = __ldg(token_to_req + m);
  const int64_t pos = POS_I64
      ? reinterpret_cast<const int64_t*>(positions_ptr)[m]
      : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions_ptr)[m]);
  int64_t max_tok = -1;
  if (req >= 0 && req < num_reqs && pos >= 0) {
    const int64_t sl = static_cast<int64_t>(__ldg(lengths + req));
    max_tok = (sl - 1 < pos) ? (sl - 1) : pos;
  }

  const int64_t tok = (max_tok >= 0)
      ? static_cast<int64_t>(__ldg(indices + static_cast<int64_t>(m) * idx_s0 + c))
      : -1;
  bool valid = (tok >= 0 && tok <= max_tok);
  int phys_blk = -1;
  int off = 0;
  if (valid) {
    const int lblk = static_cast<int>(tok / block_size);
    off = static_cast<int>(tok - static_cast<int64_t>(lblk) * block_size);
    if (lblk < max_blocks) {
      phys_blk = __ldg(block_table + static_cast<int64_t>(req) * bt_s0 + lblk);
    }
    valid = (phys_blk >= 0 && phys_blk < num_phys_blocks);
  }
  if (!valid) {
#pragma unroll
    for (int e = 0; e < 8; e++) dst[e] = __float2half(0.0f);
    return;
  }

  const int64_t host_kv_blk_stride = static_cast<int64_t>(2) * block_size * NVFP4_BYTES;
  const int64_t host_gs_blk_stride = static_cast<int64_t>(block_size) * 2;
  const int64_t plane_off = static_cast<int64_t>(kv) * block_size * NVFP4_BYTES + off * NVFP4_BYTES;
  const int64_t gs_off = static_cast<int64_t>(off) * 2 + kv;

  const uint8_t* src_144;
  float gsc;
  if constexpr (!HAS_MAP) {
    src_144 = gpu_nvfp4 + static_cast<int64_t>(phys_blk) * gpu_kv_blk_stride + plane_off;
    gsc = __ldg(gpu_gscale + static_cast<int64_t>(phys_blk) * gpu_gs_blk_stride + gs_off);
  } else {
    const int gblk = __ldg(phys_to_gpu + phys_blk);
    if (gblk >= 0) {
      src_144 = gpu_nvfp4 + static_cast<int64_t>(gblk) * gpu_kv_blk_stride + plane_off;
      gsc = __ldg(gpu_gscale + static_cast<int64_t>(gblk) * gpu_gs_blk_stride + gs_off);
    } else {
      src_144 = host_nvfp4 + static_cast<int64_t>(phys_blk) * host_kv_blk_stride + plane_off;
      gsc = __ldg(host_gscale + static_cast<int64_t>(phys_blk) * host_gs_blk_stride + gs_off);
    }
  }

  const uint32_t u32 = ldg4(src_144 + lane * 4);
  const uint8_t sc8 = ldg1(src_144 + 128 + (lane >> 1));
  float vals[8];
  e2m1x8_to_f32(u32, e4m3_to_sghi2(sc8), vals);
  const float mult = gsc * 256.0f;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    dst[e] = __float2half(vals[e] * mult);
  }
}

template <bool SLOT_I64, bool HAS_MAP>
__global__ void __launch_bounds__(64)
k_q4s_nvfp4_dequant_slots_fp16(
    const void* __restrict__ slots_ptr,
    const uint8_t* __restrict__ gpu_nvfp4,
    const float* __restrict__ gpu_gscale,
    int64_t gpu_kv_blk_stride,
    int64_t gpu_gs_blk_stride,
    const int* __restrict__ phys_to_gpu,
    const uint8_t* __restrict__ host_nvfp4,
    const float* __restrict__ host_gscale,
    int block_size,
    int num_phys_blocks,
    __half* __restrict__ out_k,
    __half* __restrict__ out_v) {
  const int idx = blockIdx.x;
  const int kv = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  __half* dst = ((kv == 0) ? out_k : out_v) + static_cast<int64_t>(idx) * HD + lane * 8;
  const int64_t slot = SLOT_I64
      ? reinterpret_cast<const int64_t*>(slots_ptr)[idx]
      : static_cast<int64_t>(reinterpret_cast<const int32_t*>(slots_ptr)[idx]);
  if (slot < 0) {
#pragma unroll
    for (int e = 0; e < 8; e++) dst[e] = __float2half(0.0f);
    return;
  }
  const int64_t phys_blk = slot / block_size;
  const int64_t off = slot - phys_blk * block_size;
  if (phys_blk >= num_phys_blocks) {
#pragma unroll
    for (int e = 0; e < 8; e++) dst[e] = __float2half(0.0f);
    return;
  }

  const int64_t host_kv_blk_stride = static_cast<int64_t>(2) * block_size * NVFP4_BYTES;
  const int64_t host_gs_blk_stride = static_cast<int64_t>(block_size) * 2;
  const int64_t plane_off = static_cast<int64_t>(kv) * block_size * NVFP4_BYTES + off * NVFP4_BYTES;
  const int64_t gs_off = off * 2 + kv;

  const uint8_t* src_144;
  float gsc;
  if constexpr (!HAS_MAP) {
    src_144 = gpu_nvfp4 + phys_blk * gpu_kv_blk_stride + plane_off;
    gsc = __ldg(gpu_gscale + phys_blk * gpu_gs_blk_stride + gs_off);
  } else {
    const int gblk = __ldg(phys_to_gpu + phys_blk);
    if (gblk >= 0) {
      src_144 = gpu_nvfp4 + static_cast<int64_t>(gblk) * gpu_kv_blk_stride + plane_off;
      gsc = __ldg(gpu_gscale + static_cast<int64_t>(gblk) * gpu_gs_blk_stride + gs_off);
    } else {
      src_144 = host_nvfp4 + phys_blk * host_kv_blk_stride + plane_off;
      gsc = __ldg(host_gscale + phys_blk * host_gs_blk_stride + gs_off);
    }
  }

  const uint32_t u32 = ldg4(src_144 + lane * 4);
  const uint8_t sc8 = ldg1(src_144 + 128 + (lane >> 1));
  float vals[8];
  e2m1x8_to_f32(u32, e4m3_to_sghi2(sc8), vals);
  const float mult = gsc * 256.0f;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    dst[e] = __float2half(vals[e] * mult);
  }
}

// ============================================================================
// 7. Fast Transient Block Dequantizer for HMMA Prefill (`~45 us` for 32K)
//    Dequantizes `U` selected physical blocks `[phys_block_ids[u]]` from paged
//    NVFP4 KV into contiguous FP16 `[U, 2, block_size, (1,) 256]` for v1.6.0's
//    native SM70 HMMA D=256 Page4 sparse & Flash-V100 dense prefill kernels.
// ============================================================================
__global__ void __launch_bounds__(256)
k_q4s_nvfp4_dequant_blocks_fp16(
    const int* __restrict__ phys_block_ids,  // [U] int32
    const uint8_t* __restrict__ gpu_nvfp4,
    const float* __restrict__ gpu_gscale,
    int64_t gpu_kv_blk_stride,
    int64_t gpu_gs_blk_stride,
    int block_size,
    int gpu_blocks,
    __half* __restrict__ out_kv_fp16) {      // [U, 2, block_size, 256] fp16 contiguous
  const int u = blockIdx.x;
  const int warp = threadIdx.x >> 5;  // 0..7 -> 4 tokens x 2 (K, V)
  const int lane = threadIdx.x & 31;
  const int tok = blockIdx.y * 4 + (warp >> 1);
  if (tok >= block_size) return;
  const int kv = warp & 1;

  const int64_t out_off = ((static_cast<int64_t>(u) * 2 + kv) * block_size + tok) * HD + lane * 8;
  uint4* dst4 = reinterpret_cast<uint4*>(out_kv_fp16 + out_off);

  const int pb = __ldg(phys_block_ids + u);
  if (pb < 0 || pb >= gpu_blocks) {
    *dst4 = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  const int64_t plane_off =
      static_cast<int64_t>(kv) * block_size * NVFP4_BYTES + static_cast<int64_t>(tok) * NVFP4_BYTES;
  const uint8_t* src_144 = gpu_nvfp4 + static_cast<int64_t>(pb) * gpu_kv_blk_stride + plane_off;
  const float gsc =
      __ldg(gpu_gscale + static_cast<int64_t>(pb) * gpu_gs_blk_stride + static_cast<int64_t>(tok) * 2 + kv);

  const uint32_t u32 = ldg4(src_144 + lane * 4);
  const uint8_t sc8 = ldg1(src_144 + 128 + (lane >> 1));
  float vals[8];
  e2m1x8_to_f32(u32, e4m3_to_sghi2(sc8), vals);
  const float mult = gsc * 256.0f;
  __half2 h2[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    h2[i] = __floats2half2_rn(vals[2 * i] * mult, vals[2 * i + 1] * mult);
  }
  *dst4 = *reinterpret_cast<const uint4*>(h2);
}

// ============================================================================
// 8. Selective Host-UVA FP16 V / FP16 K+V Precision-Recovery Tier (0 B GPU VRAM!)
//    - k_q4s_copy_host_kv16_blocks: PartialPrefixCache CoW mirror for host_kv16
//    - k_q4s_fp16v_sieve: O(1) scan over <=2,051 QSA-selected tokens in GPU NVFP4
//      with 2-bucket high-mass reservation (needles p >= 0.01 never evicted!)
//    - k_q4s_fp16v_gather_apply: concurrent coalesced Host-UVA FP16 V (or K+V)
//      gather + exact NVFP4 V subtraction (+ exact overflow-proof partition-function
//      renormalization when REFINE_K=true) + exact Q4S sigmoid gate + self-reset!
// ============================================================================
__global__ void __launch_bounds__(256)
k_q4s_copy_host_kv16_blocks(
    uint8_t* __restrict__ host_slab,
    const int* __restrict__ src_blks,
    const int* __restrict__ dst_blks,
    int block_size,
    int slot_bytes,
    int num_phys_blocks) {
  constexpr int CTAS_PER_BLK = 8;
  const int pair_idx = static_cast<int>(blockIdx.x) / CTAS_PER_BLK;
  const int sub_cta = static_cast<int>(blockIdx.x) - pair_idx * CTAS_PER_BLK;
  const int sb = src_blks[pair_idx];
  const int db = dst_blks[pair_idx];
  if (sb < 0 || db < 0 || sb >= num_phys_blocks || db >= num_phys_blocks || sb == db) return;

  const int64_t blk_bytes = static_cast<int64_t>(block_size) * slot_bytes;
  const int64_t blk_u4 = blk_bytes >> 4;
  const uint4* src_u4 = reinterpret_cast<const uint4*>(host_slab + static_cast<int64_t>(sb) * blk_bytes);
  uint4* dst_u4 = reinterpret_cast<uint4*>(host_slab + static_cast<int64_t>(db) * blk_bytes);
  const int64_t stride = static_cast<int64_t>(CTAS_PER_BLK) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(sub_cta) * blockDim.x + threadIdx.x; i < blk_u4; i += stride) {
    dst_u4[i] = src_u4[i];
  }
}

template <int HQ, bool DENSE, bool HAS_MAP>
__global__ void __launch_bounds__(128)
k_q4s_fp16v_sieve(
    const __half* __restrict__ q_ptr,
    int64_t q_s0,
    int64_t q_s1,
    const int* __restrict__ indices,
    int64_t idx_s0,
    int W,
    const int* __restrict__ block_table,
    int64_t bt_s0,
    int num_reqs,
    int max_blocks,
    const int* __restrict__ token_to_req,
    const void* __restrict__ positions_ptr,
    bool pos_is_i64,
    const int* __restrict__ lengths,
    const uint8_t* __restrict__ gpu_nvfp4,
    const float* __restrict__ gpu_gscale,
    int64_t gpu_kv_blk_stride,
    int64_t gpu_gs_blk_stride,
    const int* __restrict__ phys_to_gpu,
    const uint8_t* __restrict__ host_nvfp4,
    const float* __restrict__ host_gscale,
    const float* __restrict__ lse_ptr,
    int64_t lse_s0,
    int4* __restrict__ ref_meta,
    float* __restrict__ ref_p,
    int* __restrict__ ref_cnt,
    int64_t* __restrict__ ref_stats,
    int block_size,
    int blk_shift,
    int blk_mask,
    int num_phys_blocks,
    int H_q_total,
    int max_k,
    float scale_f32,
    float eps_thresh) {
  constexpr int NW = 4;
  const int m = blockIdx.x;
  const int split_id = blockIdx.y;
  const int num_splits = gridDim.y;
  const int tid = threadIdx.x;
  const int w = tid >> 5;
  const int lane = tid & 31;

  const int req = __ldg(token_to_req + m);
  const int64_t pos = pos_is_i64
      ? reinterpret_cast<const int64_t*>(positions_ptr)[m]
      : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions_ptr)[m]);
  if (req < 0 || req >= num_reqs || pos < 0) return;
  const int64_t sl = static_cast<int64_t>(__ldg(lengths + req));
  const int64_t max_tok = (sl - 1 < pos) ? (sl - 1) : pos;
  if (max_tok < 0) return;

  __half2 qh2[HQ][4];
  float lse_val[HQ];
#pragma unroll
  for (int h = 0; h < HQ; h++) {
    if (h < H_q_total) {
      const __half* qr = q_ptr + static_cast<int64_t>(m) * q_s0 + static_cast<int64_t>(h) * q_s1 + lane * 8;
      if ((reinterpret_cast<uintptr_t>(qr) & 15u) == 0u) {
        const uint4 qraw = ldg16(qr);
        qh2[h][0] = *reinterpret_cast<const __half2*>(&qraw.x);
        qh2[h][1] = *reinterpret_cast<const __half2*>(&qraw.y);
        qh2[h][2] = *reinterpret_cast<const __half2*>(&qraw.z);
        qh2[h][3] = *reinterpret_cast<const __half2*>(&qraw.w);
      } else {
#pragma unroll
        for (int p = 0; p < 4; p++) qh2[h][p] = __halves2half2(qr[2 * p], qr[2 * p + 1]);
      }
      lse_val[h] = __ldg(lse_ptr + static_cast<int64_t>(m) * lse_s0 + h);
    } else {
#pragma unroll
      for (int p = 0; p < 4; p++) qh2[h][p] = __float2half2_rn(0.0f);
      lse_val[h] = -INFINITY;
    }
  }

  const int64_t total_items = DENSE ? (max_tok + 1) : static_cast<int64_t>(W);
  int64_t per_split = (total_items + num_splits - 1) / num_splits;
  per_split = (per_split + 3) & ~3LL;
  const int64_t range_start = static_cast<int64_t>(split_id) * per_split;
  const int64_t range_end =
      (range_start + per_split < total_items) ? (range_start + per_split) : total_items;

  const int* req_bt = block_table + static_cast<int64_t>(req) * bt_s0;
  const int* row_idx = DENSE ? nullptr : (indices + static_cast<int64_t>(m) * idx_s0);
  const float scale_256_l2e = scale_f32 * (256.0f * LOG2E);
  const int64_t host_kv_blk_stride = static_cast<int64_t>(2) * block_size * NVFP4_BYTES;
  const int64_t host_gs_blk_stride = static_cast<int64_t>(block_size) * 2;
  const int hi_cap = max(1, max_k >> 1);
  const int lo_cap = max_k - hi_cap;

  int last_lblk = -1;
  int last_phys_blk = -1;
  int last_gblk = -1;
  const uint8_t* last_kv_blk = nullptr;
  const float* last_gs_blk = nullptr;

  for (int64_t c0 = range_start + static_cast<int64_t>(w) * 4;
       c0 < range_end;
       c0 += static_cast<int64_t>(NW) * 4) {
    const int sub_end = (c0 + 4 <= range_end) ? 4 : static_cast<int>(range_end - c0);
    for (int sub = 0; sub < sub_end; sub++) {
      const int64_t item = c0 + sub;
      const int64_t tok = DENSE ? item : static_cast<int64_t>(__ldg(row_idx + item));
      if constexpr (!DENSE) {
        if (tok < 0 || tok > max_tok) continue;
      }
      int lblk, off;
      if (blk_shift >= 0) {
        const uint32_t utok = static_cast<uint32_t>(tok);
        lblk = static_cast<int>(utok >> blk_shift);
        off = static_cast<int>(utok & static_cast<uint32_t>(blk_mask));
      } else {
        lblk = static_cast<int>(tok / block_size);
        off = static_cast<int>(tok - static_cast<int64_t>(lblk) * block_size);
      }
      if (lblk != last_lblk) {
        if (lblk >= max_blocks) {
          last_lblk = -1;
          continue;
        }
        const int phys_blk = __ldg(req_bt + lblk);
        if (phys_blk < 0 || phys_blk >= num_phys_blocks) {
          last_lblk = -1;
          continue;
        }
        last_phys_blk = phys_blk;
        if constexpr (!HAS_MAP) {
          last_gblk = phys_blk;
          last_kv_blk = gpu_nvfp4 + static_cast<int64_t>(phys_blk) * gpu_kv_blk_stride;
          last_gs_blk = gpu_gscale + static_cast<int64_t>(phys_blk) * gpu_gs_blk_stride;
        } else {
          const int gblk = __ldg(phys_to_gpu + phys_blk);
          last_gblk = gblk;
          if (gblk >= 0) {
            last_kv_blk = gpu_nvfp4 + static_cast<int64_t>(gblk) * gpu_kv_blk_stride;
            last_gs_blk = gpu_gscale + static_cast<int64_t>(gblk) * gpu_gs_blk_stride;
          } else {
            last_kv_blk = host_nvfp4 + static_cast<int64_t>(phys_blk) * host_kv_blk_stride;
            last_gs_blk = host_gscale + static_cast<int64_t>(phys_blk) * host_gs_blk_stride;
          }
        }
        last_lblk = lblk;
      }

      const uint8_t* k_tok = last_kv_blk + static_cast<int64_t>(off) * NVFP4_BYTES;
      const uint32_t k_u32 = ldg4(k_tok + lane * 4);
      const uint8_t k_sc8 = ldg1(k_tok + 128 + (lane >> 1));
      const float k_gsc = __ldg(last_gs_blk + static_cast<int64_t>(off) * 2);

      __half2 kh2[4];
      e2m1x8_to_h2(k_u32, e4m3_to_sghi2(k_sc8), kh2);
      const float k_mult = k_gsc * scale_256_l2e;

      float score[HQ];
#pragma unroll
      for (int h = 0; h < HQ; h++) {
        __half2 d2 = __hmul2(qh2[h][0], kh2[0]);
        d2 = __hfma2(qh2[h][1], kh2[1], d2);
        d2 = __hfma2(qh2[h][2], kh2[2], d2);
        d2 = __hfma2(qh2[h][3], kh2[3], d2);
        const float2 df = __half22float2(d2);
        float dot = df.x + df.y;
#pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) {
          dot += __shfl_xor_sync(0xffffffffu, dot, sh);
        }
        score[h] = dot * k_mult;
      }

      if (lane == 0) {
        float p_arr[HQ];
        float p_max = 0.0f;
        float p_sum = 0.0f;
#pragma unroll
        for (int h = 0; h < HQ; h++) {
          const float prob = (h < H_q_total && isfinite(lse_val[h]))
                                 ? exp2f(score[h] - lse_val[h])
                                 : 0.0f;
          p_arr[h] = prob;
          p_max = fmaxf(p_max, prob);
          p_sum += prob;
        }
        if (p_max >= eps_thresh) {
          int dst_idx = -1;
          if (p_max >= 0.01f || lo_cap <= 0) {
            const int hi_i = atomicAdd(&ref_cnt[2 * m + 0], 1);
            if (hi_i < hi_cap) dst_idx = hi_i;
          } else {
            const int lo_i = atomicAdd(&ref_cnt[2 * m + 1], 1);
            if (lo_i < lo_cap) dst_idx = hi_cap + lo_i;
          }
          if (dst_idx >= 0) {
            ref_meta[static_cast<int64_t>(m) * max_k + dst_idx] =
                make_int4(last_phys_blk, off, last_gblk, static_cast<int>(tok));
            float* rp = ref_p + (static_cast<int64_t>(m) * max_k + dst_idx) * H_q_total;
#pragma unroll
            for (int h = 0; h < HQ; h++) {
              if (h < H_q_total) rp[h] = p_arr[h];
            }
            if (ref_stats != nullptr) {
              atomicAdd(reinterpret_cast<unsigned long long*>(&ref_stats[0]), 1ULL);
              const unsigned long long mass_u = static_cast<unsigned long long>(
                  llroundf(fminf(p_sum, static_cast<float>(H_q_total)) *
                           (1000000.0f / static_cast<float>(H_q_total))));
              atomicAdd(reinterpret_cast<unsigned long long*>(&ref_stats[1]), mass_u);
            }
          }
        }
      }
    }
  }
}

// Fast L2-resident score sieve: consumes Stage-A's exact base-2 log scores `[M, scores_w, H_q]`
// directly from Volta's 6 MB L2 cache (1 thread/token = 256 tokens/CTA, zero NVFP4 K re-read,
// zero Q*K recompute, block_table lookup ONLY for ~1.5% survivors!). 100% bit-exact vs k_q4s_fp16v_sieve.
template <int HQ, bool DENSE, bool HAS_MAP>
__global__ void __launch_bounds__(256)
k_q4s_score_sieve(
    const float* __restrict__ scores_buf,
    int scores_w,
    const int* __restrict__ indices,
    int64_t idx_s0,
    int W,
    const int* __restrict__ block_table,
    int64_t bt_s0,
    int num_reqs,
    int max_blocks,
    const int* __restrict__ token_to_req,
    const void* __restrict__ positions_ptr,
    bool pos_is_i64,
    const int* __restrict__ lengths,
    const int* __restrict__ phys_to_gpu,
    const float* __restrict__ lse_ptr,
    int64_t lse_s0,
    int4* __restrict__ ref_meta,
    float* __restrict__ ref_p,
    int* __restrict__ ref_cnt,
    int64_t* __restrict__ ref_stats,
    int block_size,
    int blk_shift,
    int blk_mask,
    int num_phys_blocks,
    int H_q_total,
    int max_k,
    float eps_thresh) {
  const int m = blockIdx.x;
  const int split_id = blockIdx.y;
  const int num_splits = gridDim.y;
  const int tid = threadIdx.x;

  const int req = __ldg(token_to_req + m);
  const int64_t pos = pos_is_i64
      ? reinterpret_cast<const int64_t*>(positions_ptr)[m]
      : static_cast<int64_t>(reinterpret_cast<const int32_t*>(positions_ptr)[m]);
  if (req < 0 || req >= num_reqs || pos < 0) return;
  const int64_t sl = static_cast<int64_t>(__ldg(lengths + req));
  const int64_t max_tok = (sl - 1 < pos) ? (sl - 1) : pos;
  if (max_tok < 0) return;

  float lse_val[HQ];
#pragma unroll
  for (int h = 0; h < HQ; h++) {
    lse_val[h] = (h < H_q_total) ? __ldg(lse_ptr + static_cast<int64_t>(m) * lse_s0 + h) : -INFINITY;
  }

  int64_t total_items = DENSE ? (max_tok + 1) : static_cast<int64_t>(W);
  if (total_items > scores_w) total_items = scores_w;
  const int64_t per_split = (total_items + num_splits - 1) / num_splits;
  const int64_t range_start = static_cast<int64_t>(split_id) * per_split;
  const int64_t range_end =
      (range_start + per_split < total_items) ? (range_start + per_split) : total_items;

  const float* row_scores = scores_buf + static_cast<int64_t>(m) * scores_w * H_q_total;
  const int* req_bt = block_table + static_cast<int64_t>(req) * bt_s0;
  const int* row_idx = DENSE ? nullptr : (indices + static_cast<int64_t>(m) * idx_s0);
  const int hi_cap = max(1, max_k >> 1);
  const int lo_cap = max_k - hi_cap;

  for (int64_t item = range_start + tid; item < range_end; item += 256) {
    const float* sp = row_scores + item * H_q_total;
    float sc[HQ];
    if constexpr (HQ == 4) {
      if (H_q_total == 4) {
        const uint4 raw = ldg16(sp);
        sc[0] = __uint_as_float(raw.x);
        sc[1] = __uint_as_float(raw.y);
        sc[2] = __uint_as_float(raw.z);
        sc[3] = __uint_as_float(raw.w);
      } else {
#pragma unroll
        for (int h = 0; h < HQ; h++) sc[h] = (h < H_q_total) ? __ldg(sp + h) : -INFINITY;
      }
    } else {
      if (H_q_total == 8) {
        const uint4 r0 = ldg16(sp);
        const uint4 r1 = ldg16(sp + 4);
        sc[0] = __uint_as_float(r0.x); sc[1] = __uint_as_float(r0.y);
        sc[2] = __uint_as_float(r0.z); sc[3] = __uint_as_float(r0.w);
        sc[4] = __uint_as_float(r1.x); sc[5] = __uint_as_float(r1.y);
        sc[6] = __uint_as_float(r1.z); sc[7] = __uint_as_float(r1.w);
      } else {
#pragma unroll
        for (int h = 0; h < HQ; h++) sc[h] = (h < H_q_total) ? __ldg(sp + h) : -INFINITY;
      }
    }

    float p_arr[HQ];
    float p_max = 0.0f;
    float p_sum = 0.0f;
#pragma unroll
    for (int h = 0; h < HQ; h++) {
      const float prob = (h < H_q_total && isfinite(lse_val[h]) && isfinite(sc[h]))
                             ? exp2f(sc[h] - lse_val[h])
                             : 0.0f;
      p_arr[h] = prob;
      p_max = fmaxf(p_max, prob);
      p_sum += prob;
    }
    if (p_max >= eps_thresh) {
      const int64_t tok = DENSE ? item : static_cast<int64_t>(__ldg(row_idx + item));
      if (tok < 0 || tok > max_tok) continue;
      int lblk, off;
      if (blk_shift >= 0) {
        const uint32_t utok = static_cast<uint32_t>(tok);
        lblk = static_cast<int>(utok >> blk_shift);
        off = static_cast<int>(utok & static_cast<uint32_t>(blk_mask));
      } else {
        lblk = static_cast<int>(tok / block_size);
        off = static_cast<int>(tok - static_cast<int64_t>(lblk) * block_size);
      }
      if (lblk >= max_blocks) continue;
      const int phys_blk = __ldg(req_bt + lblk);
      if (phys_blk < 0 || phys_blk >= num_phys_blocks) continue;
      const int gblk = HAS_MAP ? __ldg(phys_to_gpu + phys_blk) : phys_blk;

      int dst_idx = -1;
      if (p_max >= 0.01f || lo_cap <= 0) {
        const int hi_i = atomicAdd(&ref_cnt[2 * m + 0], 1);
        if (hi_i < hi_cap) dst_idx = hi_i;
      } else {
        const int lo_i = atomicAdd(&ref_cnt[2 * m + 1], 1);
        if (lo_i < lo_cap) dst_idx = hi_cap + lo_i;
      }
      if (dst_idx >= 0) {
        ref_meta[static_cast<int64_t>(m) * max_k + dst_idx] =
            make_int4(phys_blk, off, gblk, static_cast<int>(tok));
        float* rp = ref_p + (static_cast<int64_t>(m) * max_k + dst_idx) * H_q_total;
#pragma unroll
        for (int h = 0; h < HQ; h++) {
          if (h < H_q_total) rp[h] = p_arr[h];
        }
        if (ref_stats != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&ref_stats[0]), 1ULL);
          const unsigned long long mass_u = static_cast<unsigned long long>(
              llroundf(fminf(p_sum, static_cast<float>(H_q_total)) *
                       (1000000.0f / static_cast<float>(H_q_total))));
          atomicAdd(reinterpret_cast<unsigned long long*>(&ref_stats[1]), mass_u);
        }
      }
    }
  }
}

// ---- Batch-wide GPU-HBM deduplication kernels for Host-UVA KV refinement ----
// Pinned host RAM (`cudaHostAllocMapped`) bypasses Volta's L2 cache, so without
// deduplication the 8 spec-verify tokens per request (and shared-prefix requests)
// issue 8x..96x redundant PCIe Gen3 reads for identical physical KV slots.
// Lock-free 2-pass open-addressing hash insert + coalesced uint4 PCIe prefetch
// fetches every unique host slot ONCE into a ~3.6 MiB shared GPU HBM scratch.
__global__ void __launch_bounds__(128)
k_q4s_refine_dedup_insert(
    int4* __restrict__ ref_meta,
    const int* __restrict__ ref_cnt,
    int* __restrict__ ht_keys,
    int* __restrict__ ht_vals,
    int* __restrict__ uniq_tok_idx,
    int* __restrict__ uniq_cnt,
    int block_size,
    int max_k,
    int ht_mask,
    int max_unique) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int hi_cap = max(1, max_k >> 1);
  const int lo_cap = max_k - hi_cap;
  const int k_hi = min(ref_cnt[2 * m + 0], hi_cap);
  const int k_lo = min(ref_cnt[2 * m + 1], lo_cap);
  const int K = k_hi + k_lo;

  for (int k_ord = tid; k_ord < K; k_ord += 128) {
    const int idx = (k_ord < k_hi) ? k_ord : (hi_cap + (k_ord - k_hi));
    const int64_t m_off = static_cast<int64_t>(m) * max_k + idx;
    const int4 meta = ref_meta[m_off];
    const int tok_idx = meta.x * block_size + meta.y;
    int out_pos = -1;
    if (tok_idx >= 0) {
      const uint32_t h0 = (static_cast<uint32_t>(tok_idx) * 2654435761u) & static_cast<uint32_t>(ht_mask);
      for (int step = 0; step < 64; step++) {
        const int pos = static_cast<int>((h0 + static_cast<uint32_t>(step)) & static_cast<uint32_t>(ht_mask));
        const int cur = ht_keys[pos];
        if (cur == tok_idx) {
          out_pos = pos;
          break;
        }
        if (cur == -1) {
          const int prev = atomicCAS(&ht_keys[pos], -1, tok_idx);
          if (prev == -1) {
            const int u = atomicAdd(uniq_cnt, 1);
            if (u < max_unique) {
              uniq_tok_idx[u] = tok_idx;
              ht_vals[pos] = u;
            } else {
              ht_vals[pos] = -1;
            }
            out_pos = pos;
            break;
          }
          if (prev == tok_idx) {
            out_pos = pos;
            break;
          }
        }
      }
    }
    ref_meta[m_off].w = out_pos;
  }
}

__global__ void __launch_bounds__(128)
k_q4s_refine_prefetch_host(
    const uint8_t* __restrict__ host_slab,
    uint8_t* __restrict__ gpu_cache,
    const int* __restrict__ uniq_tok_idx,
    const int* __restrict__ uniq_cnt,
    int slot_bytes_rt,
    int max_unique) {
  const int U = min(uniq_cnt[0], max_unique);
  if (U <= 0) return;
  const int gw = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
  const int total_warps = static_cast<int>(gridDim.x) * 4;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n_u4 = slot_bytes_rt >> 4;

  for (int u = gw; u < U; u += total_warps) {
    const int tok_idx = __ldg(uniq_tok_idx + u);
    const uint4* src4 = reinterpret_cast<const uint4*>(
        host_slab + static_cast<int64_t>(tok_idx) * slot_bytes_rt);
    uint4* dst4 = reinterpret_cast<uint4*>(
        gpu_cache + static_cast<int64_t>(u) * slot_bytes_rt);
    for (int i = lane; i < n_u4; i += 32) {
      dst4[i] = ldg16(src4 + i);
    }
  }
}

__global__ void __launch_bounds__(128)
k_q4s_refine_dedup_reset(
    int* __restrict__ ht_keys,
    int* __restrict__ uniq_cnt,
    int ht_size) {
  const int idx = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  const int n4 = ht_size >> 2;
  const int stride = static_cast<int>(gridDim.x) * 128;
  int4* k4 = reinterpret_cast<int4*>(ht_keys);
  const int4 neg1 = make_int4(-1, -1, -1, -1);
  for (int i = idx; i < n4; i += stride) {
    k4[i] = neg1;
  }
  if (idx == 0) {
    uniq_cnt[0] = 0;
  }
}

template <int HQ, bool REFINE_K, bool HAS_MAP, int K_PREC, int V_PREC>
__global__ void __launch_bounds__(HQ * 32)
k_q4s_fp16v_gather_apply(
    const __half* __restrict__ q_ptr,
    int64_t q_s0,
    int64_t q_s1,
    const uint8_t* __restrict__ host_slab,
    int k_bytes_rt,
    int slot_bytes_rt,
    const uint8_t* __restrict__ gpu_nvfp4,
    const float* __restrict__ gpu_gscale,
    int64_t gpu_kv_blk_stride,
    int64_t gpu_gs_blk_stride,
    const uint8_t* __restrict__ host_nvfp4,
    const float* __restrict__ host_gscale,
    const int4* __restrict__ ref_meta,
    const float* __restrict__ ref_p,
    int* __restrict__ ref_cnt,
    const uint8_t* __restrict__ dedup_gpu_cache,
    const int* __restrict__ dedup_ht_vals,
    void* __restrict__ out_ptr,
    int64_t out_s0,
    int64_t out_s1,
    bool out_is_fp32,
    const __half* __restrict__ gate_ptr,
    int64_t gate_s0,
    int64_t gate_s1,
    float* __restrict__ lse_ptr,
    int64_t lse_s0,
    bool update_lse,
    bool lse_base2,
    int block_size,
    int H_q_total,
    int max_k,
    float scale_f32) {
  constexpr int BATCH = REFINE_K ? 8 : 16;
  constexpr int TPW = BATCH / HQ;  // V-only: 4 (H=4) or 2 (H=8); KV: 2 (H=4) or 1 (H=8)

  __shared__ __half s_buf0[BATCH][HD];                         // V-only: s_dv (8KB) | KV: s_v_host (4KB)
  __shared__ __half s_buf1[REFINE_K ? BATCH : 1][HD];          // KV: s_k_host (4KB)
  __shared__ __half s_buf2[REFINE_K ? BATCH : 1][HD];          // KV: s_vnv (4KB)
  __shared__ float s_p[BATCH][HQ];

  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int hi_cap = max(1, max_k >> 1);
  const int lo_cap = max_k - hi_cap;
  const int raw_hi = ref_cnt[2 * m + 0];
  const int raw_lo = ref_cnt[2 * m + 1];
  const int k_hi = min(raw_hi, hi_cap);
  const int k_lo = min(raw_lo, lo_cap);
  const int K = k_hi + k_lo;

  auto map_slot = [&](int k_ord) -> int {
    return (k_ord < k_hi) ? k_ord : (hi_cap + (k_ord - k_hi));
  };

  const int64_t kv_plane_stride = static_cast<int64_t>(block_size) * NVFP4_BYTES;
  const int64_t host_kv_blk_stride = static_cast<int64_t>(2) * block_size * NVFP4_BYTES;
  const int64_t host_gs_blk_stride = static_cast<int64_t>(block_size) * 2;

  __half2 qh2[4];
  float lse_old = -INFINITY;
  if constexpr (REFINE_K) {
    if (warp < H_q_total) {
      const __half* qr = q_ptr + static_cast<int64_t>(m) * q_s0 + static_cast<int64_t>(warp) * q_s1 + lane * 8;
      if ((reinterpret_cast<uintptr_t>(qr) & 15u) == 0u) {
        const uint4 qraw = ldg16(qr);
        qh2[0] = *reinterpret_cast<const __half2*>(&qraw.x);
        qh2[1] = *reinterpret_cast<const __half2*>(&qraw.y);
        qh2[2] = *reinterpret_cast<const __half2*>(&qraw.z);
        qh2[3] = *reinterpret_cast<const __half2*>(&qraw.w);
      } else {
#pragma unroll
        for (int p = 0; p < 4; p++) qh2[p] = __halves2half2(qr[2 * p], qr[2 * p + 1]);
      }
      lse_old = __ldg(lse_ptr + static_cast<int64_t>(m) * lse_s0 + warp);
    } else {
#pragma unroll
      for (int p = 0; p < 4; p++) qh2[p] = __float2half2_rn(0.0f);
    }
  }

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float max_shift = 0.0f;
  float scale_base = 1.0f;
  float dZ = 0.0f;
  const float scale_l2e = scale_f32 * LOG2E;

  for (int k0 = 0; k0 < K; k0 += BATCH) {
    const int nb = min(BATCH, K - k0);

    // 1. Issue ALL concurrent coalesced Host-UVA / GPU-dedup reads upfront!
    int2 meta_xy[TPW];
    int meta_z[HAS_MAP ? TPW : 1];
    int idx_t[TPW];
    bool val_t[TPW];
    HostPlaneRaw rv_t[TPW];
    HostPlaneRaw rk_t[REFINE_K ? TPW : 1];
#pragma unroll
    for (int t = 0; t < TPW; t++) {
      const int bi = warp * TPW + t;
      val_t[t] = (bi < nb);
      idx_t[t] = val_t[t] ? map_slot(k0 + bi) : 0;
      if (val_t[t]) {
        const int4 mt = ref_meta[static_cast<int64_t>(m) * max_k + idx_t[t]];
        meta_xy[t] = make_int2(mt.x, mt.y);
        if constexpr (HAS_MAP) {
          meta_z[t] = mt.z;
        }
        const uint8_t* tptr;
        if (dedup_gpu_cache != nullptr) {
          const int u_id = (mt.w >= 0) ? __ldg(dedup_ht_vals + mt.w) : -1;
          if (u_id >= 0) {
            tptr = dedup_gpu_cache + static_cast<int64_t>(u_id) * slot_bytes_rt;
          } else {
            const int64_t tok_idx = static_cast<int64_t>(mt.x) * block_size + mt.y;
            tptr = host_slab + tok_idx * slot_bytes_rt;
          }
        } else {
          const int64_t tok_idx = static_cast<int64_t>(mt.x) * block_size + mt.y;
          tptr = host_slab + tok_idx * slot_bytes_rt;
        }
        if constexpr (REFINE_K) {
          rk_t[t] = issue_host_plane<K_PREC>(tptr, lane);
        }
        rv_t[t] = issue_host_plane<V_PREC>(tptr + k_bytes_rt, lane);
      } else {
        meta_xy[t] = make_int2(0, 0);
        if constexpr (HAS_MAP) {
          meta_z[t] = 0;
        }
      }
    }

    // 2. Overlap GPU NVFP4 V loads + dequant + ref_p staging while reads resolve!
#pragma unroll
    for (int t = 0; t < TPW; t++) {
      if (!val_t[t]) continue;
      const int bi = warp * TPW + t;
      const int phys_blk = meta_xy[t].x;
      const int off = meta_xy[t].y;
      const int gblk = HAS_MAP ? meta_z[t] : 0;

      const uint8_t* v_tok;
      float v_gsc;
      if constexpr (!HAS_MAP) {
        v_tok = gpu_nvfp4 + static_cast<int64_t>(phys_blk) * gpu_kv_blk_stride + kv_plane_stride +
                static_cast<int64_t>(off) * NVFP4_BYTES;
        v_gsc = __ldg(gpu_gscale + static_cast<int64_t>(phys_blk) * gpu_gs_blk_stride +
                      static_cast<int64_t>(off) * 2 + 1);
      } else {
        if (gblk >= 0) {
          v_tok = gpu_nvfp4 + static_cast<int64_t>(gblk) * gpu_kv_blk_stride + kv_plane_stride +
                  static_cast<int64_t>(off) * NVFP4_BYTES;
          v_gsc = __ldg(gpu_gscale + static_cast<int64_t>(gblk) * gpu_gs_blk_stride +
                        static_cast<int64_t>(off) * 2 + 1);
        } else {
          v_tok = host_nvfp4 + static_cast<int64_t>(phys_blk) * host_kv_blk_stride + kv_plane_stride +
                  static_cast<int64_t>(off) * NVFP4_BYTES;
          v_gsc = __ldg(host_gscale + static_cast<int64_t>(phys_blk) * host_gs_blk_stride +
                        static_cast<int64_t>(off) * 2 + 1);
        }
      }

      const uint32_t v_u32 = ldg4(v_tok + lane * 4);
      const uint8_t v_sc8 = ldg1(v_tok + 128 + (lane >> 1));
      float vnv[8];
      e2m1x8_to_f32(v_u32, e4m3_to_sghi2(v_sc8), vnv);
      const float v_sc256 = v_gsc * 256.0f;

      if (lane < HQ) {
        s_p[bi][lane] = (lane < H_q_total)
                            ? ref_p[(static_cast<int64_t>(m) * max_k + idx_t[t]) * H_q_total + lane]
                            : 0.0f;
      }

      if constexpr (REFINE_K) {
        __half2 vn_h2[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          vn_h2[e] = __floats2half2_rn(vnv[2 * e] * v_sc256, vnv[2 * e + 1] * v_sc256);
        }
        *reinterpret_cast<uint4*>(&s_buf2[bi][lane * 8]) = *reinterpret_cast<const uint4*>(vn_h2);
        *reinterpret_cast<uint4*>(&s_buf1[bi][lane * 8]) = decode_host_plane_h2<K_PREC>(rk_t[t], lane);
        *reinterpret_cast<uint4*>(&s_buf0[bi][lane * 8]) = decode_host_plane_h2<V_PREC>(rv_t[t], lane);
      } else {
        float vh_f[8];
        decode_host_plane_f32<V_PREC>(rv_t[t], lane, vh_f);
        __half2 dv_h2[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          dv_h2[e] = __floats2half2_rn(
              vh_f[2 * e]     - vnv[2 * e]     * v_sc256,
              vh_f[2 * e + 1] - vnv[2 * e + 1] * v_sc256);
        }
        *reinterpret_cast<uint4*>(&s_buf0[bi][lane * 8]) = *reinterpret_cast<const uint4*>(dv_h2);
      }
    }
    __syncthreads();

    // 3. Each head warp accumulates across all `nb` staged tokens (HQ-way PCIe amortization!).
    if (warp < H_q_total) {
      for (int bi = 0; bi < nb; bi++) {
        const float p_old = s_p[bi][warp];
        if constexpr (!REFINE_K) {
          if (p_old > 0.0f) {
            const uint4 dv_u4 = *reinterpret_cast<const uint4*>(&s_buf0[bi][lane * 8]);
            const __half2* dvh = reinterpret_cast<const __half2*>(&dv_u4);
#pragma unroll
            for (int e = 0; e < 4; e++) {
              const float2 df = __half22float2(dvh[e]);
              acc[2 * e]     = fmaf(p_old, df.x, acc[2 * e]);
              acc[2 * e + 1] = fmaf(p_old, df.y, acc[2 * e + 1]);
            }
          }
        } else {
          if (isfinite(lse_old)) {
            const uint4 k_u4 = *reinterpret_cast<const uint4*>(&s_buf1[bi][lane * 8]);
            const __half2* kh = reinterpret_cast<const __half2*>(&k_u4);
            __half2 d2 = __hmul2(qh2[0], kh[0]);
            d2 = __hfma2(qh2[1], kh[1], d2);
            d2 = __hfma2(qh2[2], kh[2], d2);
            d2 = __hfma2(qh2[3], kh[3], d2);
            const float2 df = __half22float2(d2);
            float dot = df.x + df.y;
#pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) {
              dot += __shfl_xor_sync(0xffffffffu, dot, sh);
            }
            const float delta_s = dot * scale_l2e - lse_old;
            float p_new_s;
            if (delta_s > max_shift) {
              const float fac = exp2f(max_shift - delta_s);
              scale_base *= fac;
              dZ *= fac;
#pragma unroll
              for (int e = 0; e < 8; e++) acc[e] *= fac;
              max_shift = delta_s;
              p_new_s = 1.0f;
            } else {
              p_new_s = exp2f(delta_s - max_shift);
            }
            const float p_old_s = p_old * scale_base;
            dZ += (p_new_s - p_old_s);

            const uint4 v16_u4 = *reinterpret_cast<const uint4*>(&s_buf0[bi][lane * 8]);
            const uint4 vnv_u4 = *reinterpret_cast<const uint4*>(&s_buf2[bi][lane * 8]);
            const __half2* vh16 = reinterpret_cast<const __half2*>(&v16_u4);
            const __half2* vhnv = reinterpret_cast<const __half2*>(&vnv_u4);
#pragma unroll
            for (int e = 0; e < 4; e++) {
              const float2 f16 = __half22float2(vh16[e]);
              const float2 fnv = __half22float2(vhnv[e]);
              acc[2 * e]     = fmaf(p_new_s, f16.x, fmaf(-p_old_s, fnv.x, acc[2 * e]));
              acc[2 * e + 1] = fmaf(p_new_s, f16.y, fmaf(-p_old_s, fnv.y, acc[2 * e + 1]));
            }
          }
        }
      }
    }
    __syncthreads();
  }

  // 4. Epilogue: combine with Stage-A output, apply optional exact Q4S sigmoid gate, and self-reset ref_cnt!
  if (warp < H_q_total) {
    const int64_t o_off = static_cast<int64_t>(m) * out_s0 + static_cast<int64_t>(warp) * out_s1 + lane * 8;
    float base[8];
    if (out_is_fp32) {
      const float* op = reinterpret_cast<const float*>(out_ptr) + o_off;
      const float4 a = *reinterpret_cast<const float4*>(op);
      const float4 b = *reinterpret_cast<const float4*>(op + 4);
      base[0] = a.x; base[1] = a.y; base[2] = a.z; base[3] = a.w;
      base[4] = b.x; base[5] = b.y; base[6] = b.z; base[7] = b.w;
    } else {
      const uint4 ov = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(out_ptr) + o_off);
      const __half2* oh = reinterpret_cast<const __half2*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 bf = __half22float2(oh[e]);
        base[2 * e] = bf.x;
        base[2 * e + 1] = bf.y;
      }
    }

    float res[8];
    if constexpr (!REFINE_K) {
#pragma unroll
      for (int e = 0; e < 8; e++) res[e] = base[e] + acc[e];
    } else {
      const float denom = scale_base + dZ;
      if (K > 0 && isfinite(lse_old) && denom > 1e-12f) {
        const float inv_den = 1.0f / denom;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          res[e] = fmaf(scale_base, base[e], acc[e]) * inv_den;
        }
        if (update_lse && lse_ptr != nullptr && lane == 0) {
          lse_ptr[static_cast<int64_t>(m) * lse_s0 + warp] =
              (lse_old + max_shift + log2f(denom)) * (lse_base2 ? 1.0f : LN2);
        }
      } else {
#pragma unroll
        for (int e = 0; e < 8; e++) res[e] = base[e];
      }
    }

    if (gate_ptr != nullptr) {
      const __half* gr = gate_ptr + static_cast<int64_t>(m) * gate_s0 +
                         static_cast<int64_t>(warp) * gate_s1 + lane * 8;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const float gv = __half2float(gr[e]);
        res[e] = __half2float(__float2half(res[e])) / (1.0f + expf(-gv));
      }
    }

    if (out_is_fp32) {
      float* od = reinterpret_cast<float*>(out_ptr) + o_off;
      *reinterpret_cast<float4*>(od) = make_float4(res[0], res[1], res[2], res[3]);
      *reinterpret_cast<float4*>(od + 4) = make_float4(res[4], res[5], res[6], res[7]);
    } else {
      __half2 h2[4];
#pragma unroll
      for (int e = 0; e < 4; e++) h2[e] = __floats2half2_rn(res[2 * e], res[2 * e + 1]);
      *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(out_ptr) + o_off) =
          *reinterpret_cast<const uint4*>(h2);
    }
  }

  if (tid == 0) {
    if (raw_hi != 0) ref_cnt[2 * m + 0] = 0;
    if (raw_lo != 0) ref_cnt[2 * m + 1] = 0;
  }
}

// ---- Host split-KV planner (static shape only -> 100% CUDA-graph deterministic) ----
// Saturates all 80 V100 SMs across M = 1..256 (eliminating the M > 64 S=1 cliff!) while
// bounding M * num_splits <= 1024 (4.0 MiB shared workspace for H=4, 0 extra VRAM).
inline int choose_num_splits(int M, int W, bool dense_short_context) {
  int S = 1;
  if (M <= 1)        S = 64;
  else if (M <= 2)   S = 40;
  else if (M <= 16)  S = 32;
  else if (M <= 64)  S = 16;
  else if (M <= 96)  S = 10;  // 96 x 10 = 960 CTAs = 12.0 exact waves on 80 V100 SMs!
  else if (M <= 128) S = 8;   // 128 x 8 = 1024 CTAs
  else if (M <= 256) S = 4;   // 256 x 4 = 1024 CTAs
  else               S = 1;
  if (!dense_short_context) {
    const int max_s = std::max(1, (W + 31) / 32);
    if (S > max_s) S = max_s;
  }
  if (S > MAX_SPLITS) S = MAX_SPLITS;
  return S;
}

inline void check_nvfp4_storage(
    const torch::Tensor& kv_nvfp4,
    const torch::Tensor& kv_gscale,
    const char* op_name,
    int& gpu_blocks,
    int& block_size,
    int64_t& kv_blk_stride,
    int64_t& gs_blk_stride) {
  TORCH_CHECK(kv_nvfp4.is_cuda() && kv_nvfp4.dtype() == torch::kUInt8 &&
                  kv_nvfp4.dim() == 4 && kv_nvfp4.size(1) == 2 && kv_nvfp4.size(3) == NVFP4_BYTES,
              op_name, ": kv_nvfp4 must be CUDA [gpu_blocks, 2, block_size, 144] uint8");
  gpu_blocks = static_cast<int>(kv_nvfp4.size(0));
  block_size = static_cast<int>(kv_nvfp4.size(2));
  const int64_t min_kv_stride = static_cast<int64_t>(2) * block_size * NVFP4_BYTES;
  TORCH_CHECK(kv_nvfp4.stride(3) == 1 && kv_nvfp4.stride(2) == NVFP4_BYTES &&
                  kv_nvfp4.stride(1) == static_cast<int64_t>(block_size) * NVFP4_BYTES &&
                  (gpu_blocks <= 1 || (kv_nvfp4.stride(0) >= min_kv_stride && (kv_nvfp4.stride(0) & 15) == 0)),
              op_name, ": kv_nvfp4 inner dims must be contiguous and block stride 16B-aligned");
  kv_blk_stride = (gpu_blocks <= 1) ? min_kv_stride : kv_nvfp4.stride(0);

  const int64_t min_gs_stride = static_cast<int64_t>(block_size) * 2;
  TORCH_CHECK(kv_gscale.is_cuda() && kv_gscale.dtype() == torch::kFloat &&
                  kv_gscale.dim() == 3 && kv_gscale.size(0) == gpu_blocks &&
                  kv_gscale.size(1) == block_size && kv_gscale.size(2) == 2 &&
                  kv_gscale.stride(2) == 1 && kv_gscale.stride(1) == 2 &&
                  (gpu_blocks <= 1 || kv_gscale.stride(0) >= min_gs_stride),
              op_name, ": kv_gscale must be CUDA [gpu_blocks, block_size, 2] float32 with contiguous inner dims");
  gs_blk_stride = (gpu_blocks <= 1) ? min_gs_stride : kv_gscale.stride(0);
}

inline bool extract_map_ptrs(
    const c10::optional<torch::Tensor>& phys_to_gpu,
    const c10::optional<torch::Tensor>& host_nvfp4,
    const c10::optional<torch::Tensor>& host_gscale,
    int block_size,
    int gpu_blocks,
    const char* op_name,
    const int*& map_ptr,
    uint8_t*& h_nvfp4_ptr,
    float*& h_gscale_ptr,
    int& num_phys_blocks) {
  if (phys_to_gpu.has_value() && phys_to_gpu->defined() && phys_to_gpu->numel() > 0) {
    TORCH_CHECK(phys_to_gpu->is_cuda() && phys_to_gpu->is_contiguous() &&
                    phys_to_gpu->dtype() == torch::kInt32 && phys_to_gpu->dim() == 1,
                op_name, ": phys_to_gpu must be contiguous CUDA [num_phys_blocks] int32");
    TORCH_CHECK(host_nvfp4.has_value() && host_nvfp4->defined() &&
                    host_gscale.has_value() && host_gscale->defined(),
                op_name, ": Pool Mode requires host_nvfp4 and host_gscale");
    num_phys_blocks = static_cast<int>(phys_to_gpu->size(0));
    TORCH_CHECK(host_nvfp4->is_contiguous() && host_nvfp4->dtype() == torch::kUInt8 &&
                    host_nvfp4->dim() == 4 && host_nvfp4->size(0) == num_phys_blocks &&
                    host_nvfp4->size(1) == 2 && host_nvfp4->size(2) == block_size &&
                    host_nvfp4->size(3) == NVFP4_BYTES,
                op_name, ": host_nvfp4 shape/dtype mismatch");
    TORCH_CHECK(host_gscale->is_contiguous() && host_gscale->dtype() == torch::kFloat &&
                    host_gscale->dim() == 3 && host_gscale->size(0) == num_phys_blocks &&
                    host_gscale->size(1) == block_size && host_gscale->size(2) == 2,
                op_name, ": host_gscale shape/dtype mismatch");
    map_ptr = phys_to_gpu->data_ptr<int>();
    h_nvfp4_ptr = host_nvfp4->data_ptr<uint8_t>();
    h_gscale_ptr = host_gscale->data_ptr<float>();
    return true;
  }
  map_ptr = nullptr;
  h_nvfp4_ptr = nullptr;
  h_gscale_ptr = nullptr;
  num_phys_blocks = gpu_blocks;
  return false;
}

}  // namespace

// ============================================================================
// PyBind11 C++ Entry Points
// ============================================================================

torch::Tensor alloc_mapped_pinned_u8(int64_t num_bytes, int64_t dev_idx) {
  TORCH_CHECK(num_bytes > 0, "alloc_mapped_pinned_u8: num_bytes must be > 0");
  int dev = static_cast<int>(dev_idx);
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  const at::cuda::CUDAGuard guard(dev);
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  cudaError_t err = cudaHostAlloc(&host_ptr, static_cast<size_t>(num_bytes),
                                  cudaHostAllocMapped | cudaHostAllocPortable);
  TORCH_CHECK(err == cudaSuccess, "alloc_mapped_pinned_u8: cudaHostAlloc failed (",
              cudaGetErrorString(err), ") for ", num_bytes, " B");
  std::memset(host_ptr, 0, static_cast<size_t>(num_bytes));
  err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
  if (err != cudaSuccess) {
    cudaFreeHost(host_ptr);
    TORCH_CHECK(false, "alloc_mapped_pinned_u8: cudaHostGetDevicePointer failed (",
                cudaGetErrorString(err), ")");
  }
  auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, static_cast<c10::DeviceIndex>(dev));
  return torch::from_blob(dev_ptr, {num_bytes}, [host_ptr](void*) { cudaFreeHost(host_ptr); }, opts);
}

inline void resolve_host_precs(
    int64_t legacy_planes, int64_t k_prec_in, int64_t v_prec_in,
    bool has_slab, const char* op_name, int& k_prec, int& v_prec) {
  if (!has_slab) {
    k_prec = HOST_PREC_NONE;
    v_prec = HOST_PREC_NONE;
    return;
  }
  if (k_prec_in >= 0 || v_prec_in >= 0) {
    k_prec = (k_prec_in >= 0) ? static_cast<int>(k_prec_in) : HOST_PREC_NONE;
    v_prec = (v_prec_in >= 0) ? static_cast<int>(v_prec_in) : HOST_PREC_NONE;
  } else if (legacy_planes == 2) {
    k_prec = HOST_PREC_FP16;
    v_prec = HOST_PREC_FP16;
  } else if (legacy_planes == 1) {
    k_prec = HOST_PREC_NONE;
    v_prec = HOST_PREC_FP16;
  } else {
    k_prec = HOST_PREC_NONE;
    v_prec = HOST_PREC_NONE;
  }
  TORCH_CHECK(k_prec >= HOST_PREC_NONE && k_prec <= HOST_PREC_FP16 &&
                  v_prec >= HOST_PREC_NONE && v_prec <= HOST_PREC_FP16,
              op_name, ": invalid (host_k_prec, host_v_prec) = (", k_prec, ", ", v_prec, ")");
}

void q4s_nvfp4_kv_write(
    torch::Tensor k_fp16,
    torch::Tensor v_fp16,
    torch::Tensor slot_mapping,
    torch::Tensor kv_nvfp4,
    torch::Tensor kv_gscale,
    c10::optional<torch::Tensor> phys_to_gpu = c10::nullopt,
    c10::optional<torch::Tensor> host_nvfp4 = c10::nullopt,
    c10::optional<torch::Tensor> host_gscale = c10::nullopt,
    c10::optional<torch::Tensor> host_kv16 = c10::nullopt,
    int64_t host_kv16_planes = 0,
    int64_t host_k_prec = -1,
    int64_t host_v_prec = -1) {
  const int64_t M = slot_mapping.size(0);
  if (M == 0) return;

  int gpu_blocks = 0, block_size = 0;
  int64_t kv_blk_stride = 0, gs_blk_stride = 0;
  check_nvfp4_storage(
      kv_nvfp4, kv_gscale, "q4s_nvfp4_kv_write", gpu_blocks, block_size, kv_blk_stride, gs_blk_stride);

  TORCH_CHECK(k_fp16.is_cuda() && k_fp16.dtype() == torch::kHalf && k_fp16.size(0) >= M &&
                  k_fp16.size(-1) == HD && k_fp16.stride(-1) == 1,
              "q4s_nvfp4_kv_write: k_fp16 must be CUDA [>=M, ..., 256] fp16 with last stride 1");
  TORCH_CHECK(v_fp16.is_cuda() && v_fp16.dtype() == torch::kHalf && v_fp16.size(0) >= M &&
                  v_fp16.size(-1) == HD && v_fp16.stride(-1) == 1,
              "q4s_nvfp4_kv_write: v_fp16 must be CUDA [>=M, ..., 256] fp16 with last stride 1");
  TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.is_contiguous() && slot_mapping.dim() == 1 &&
                  (slot_mapping.dtype() == torch::kInt64 || slot_mapping.dtype() == torch::kInt32),
              "q4s_nvfp4_kv_write: slot_mapping must be contiguous CUDA 1D int64/int32");

  const int* map_ptr = nullptr;
  uint8_t* h_nvfp4_ptr = nullptr;
  float* h_gscale_ptr = nullptr;
  int num_phys_blocks = 0;
  const bool has_map = extract_map_ptrs(
      phys_to_gpu, host_nvfp4, host_gscale, block_size, gpu_blocks,
      "q4s_nvfp4_kv_write", map_ptr, h_nvfp4_ptr, h_gscale_ptr, num_phys_blocks);

  const bool has_slab = (host_kv16.has_value() && host_kv16->defined() && host_kv16->numel() > 0);
  int hk_p = HOST_PREC_NONE, hv_p = HOST_PREC_NONE;
  resolve_host_precs(host_kv16_planes, host_k_prec, host_v_prec, has_slab, "q4s_nvfp4_kv_write", hk_p, hv_p);
  uint8_t* h_slab_ptr = (has_slab && (hk_p > 0 || hv_p > 0)) ? host_kv16->data_ptr<uint8_t>() : nullptr;

  const at::cuda::CUDAGuard guard(kv_nvfp4.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool slot_i64 = (slot_mapping.dtype() == torch::kInt64);

  const auto* k_p = reinterpret_cast<const __half*>(k_fp16.data_ptr<at::Half>());
  const auto* v_p = reinterpret_cast<const __half*>(v_fp16.data_ptr<at::Half>());
  const void* s_p = slot_mapping.data_ptr();

#define LAUNCH_WRITE(SI64, HMAP)                                                              \
  k_q4s_nvfp4_kv_write<SI64, HMAP><<<static_cast<unsigned>(M), 64, 0, st>>>(                  \
      k_p, k_fp16.stride(0), v_p, v_fp16.stride(0), s_p,                                      \
      kv_nvfp4.data_ptr<uint8_t>(), kv_gscale.data_ptr<float>(),                              \
      kv_blk_stride, gs_blk_stride,                                                           \
      map_ptr, h_nvfp4_ptr, h_gscale_ptr, h_slab_ptr, hk_p, hv_p,                             \
      block_size, gpu_blocks, num_phys_blocks)

  if (slot_i64) {
    if (has_map) LAUNCH_WRITE(true, true);
    else         LAUNCH_WRITE(true, false);
  } else {
    if (has_map) LAUNCH_WRITE(false, true);
    else         LAUNCH_WRITE(false, false);
  }
#undef LAUNCH_WRITE
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_kv_write: kernel launch failed");
}

void q4s_nvfp4_prep_write(
    torch::Tensor raw_qkv,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    torch::Tensor q_norm_w,
    torch::Tensor k_norm_w,
    double eps,
    torch::Tensor out_q,
    torch::Tensor slot_mapping,
    torch::Tensor kv_nvfp4,
    torch::Tensor kv_gscale,
    c10::optional<torch::Tensor> phys_to_gpu = c10::nullopt,
    c10::optional<torch::Tensor> host_nvfp4 = c10::nullopt,
    c10::optional<torch::Tensor> host_gscale = c10::nullopt,
    c10::optional<torch::Tensor> host_kv16 = c10::nullopt,
    int64_t host_kv16_planes = 0,
    int64_t host_k_prec = -1,
    int64_t host_v_prec = -1) {
  const int64_t M = raw_qkv.size(0);
  if (M == 0) return;

  int gpu_blocks = 0, block_size = 0;
  int64_t kv_blk_stride = 0, gs_blk_stride = 0;
  check_nvfp4_storage(
      kv_nvfp4, kv_gscale, "q4s_nvfp4_prep_write", gpu_blocks, block_size, kv_blk_stride, gs_blk_stride);

  TORCH_CHECK(raw_qkv.is_cuda() && raw_qkv.dtype() == torch::kHalf && raw_qkv.dim() == 2 &&
                  raw_qkv.stride(1) == 1,
              "q4s_nvfp4_prep_write: raw_qkv must be CUDA 2D fp16 with stride(1)==1");
  TORCH_CHECK(out_q.is_cuda() && out_q.dtype() == torch::kHalf && out_q.dim() == 3 &&
                  out_q.size(0) == M && out_q.size(2) == HD && out_q.stride(2) == 1,
              "q4s_nvfp4_prep_write: out_q must be CUDA [M, H_q, 256] fp16");
  const int H_q = static_cast<int>(out_q.size(1));
  TORCH_CHECK(H_q >= 1 && H_q <= 16 && raw_qkv.size(1) >= (H_q + 1) * 512,
              "q4s_nvfp4_prep_write: H_q in [1, 16] and raw_qkv width >= (H_q+1)*512 required");
  TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.dim() == 1 &&
                  positions.size(0) >= M &&
                  (positions.dtype() == torch::kInt64 || positions.dtype() == torch::kInt32),
              "q4s_nvfp4_prep_write: positions must be contiguous CUDA 1D int64/int32");
  TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.is_contiguous() && slot_mapping.dim() == 1 &&
                  slot_mapping.size(0) >= M &&
                  (slot_mapping.dtype() == torch::kInt64 || slot_mapping.dtype() == torch::kInt32),
              "q4s_nvfp4_prep_write: slot_mapping must be contiguous CUDA 1D int64/int32");
  TORCH_CHECK(cos_sin_cache.is_cuda() && cos_sin_cache.is_contiguous() && cos_sin_cache.dim() == 2 &&
                  (cos_sin_cache.dtype() == torch::kFloat || cos_sin_cache.dtype() == torch::kHalf) &&
                  cos_sin_cache.size(1) <= HD && (cos_sin_cache.size(1) % 2 == 0),
              "q4s_nvfp4_prep_write: cos_sin_cache must be contiguous CUDA [max_pos, rotary_dim] fp32/fp16");
  TORCH_CHECK(q_norm_w.is_cuda() && q_norm_w.is_contiguous() && q_norm_w.dtype() == torch::kHalf &&
                  q_norm_w.numel() == HD && k_norm_w.is_cuda() && k_norm_w.is_contiguous() &&
                  k_norm_w.dtype() == torch::kHalf && k_norm_w.numel() == HD,
              "q4s_nvfp4_prep_write: q_norm_w and k_norm_w must be contiguous CUDA [256] fp16");

  const int* map_ptr = nullptr;
  uint8_t* h_nvfp4_ptr = nullptr;
  float* h_gscale_ptr = nullptr;
  int num_phys_blocks = 0;
  const bool has_map = extract_map_ptrs(
      phys_to_gpu, host_nvfp4, host_gscale, block_size, gpu_blocks,
      "q4s_nvfp4_prep_write", map_ptr, h_nvfp4_ptr, h_gscale_ptr, num_phys_blocks);

  const bool has_slab = (host_kv16.has_value() && host_kv16->defined() && host_kv16->numel() > 0);
  int hk_p = HOST_PREC_NONE, hv_p = HOST_PREC_NONE;
  resolve_host_precs(host_kv16_planes, host_k_prec, host_v_prec, has_slab, "q4s_nvfp4_prep_write", hk_p, hv_p);
  uint8_t* h_slab_ptr = (has_slab && (hk_p > 0 || hv_p > 0)) ? host_kv16->data_ptr<uint8_t>() : nullptr;

  const at::cuda::CUDAGuard guard(kv_nvfp4.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();

  const bool pos_i64 = (positions.dtype() == torch::kInt64);
  const bool slot_i64 = (slot_mapping.dtype() == torch::kInt64);
  const bool cs_fp32 = (cos_sin_cache.dtype() == torch::kFloat);
  const unsigned threads = static_cast<unsigned>((H_q + 2) * 32);
  const size_t smem = static_cast<size_t>(H_q + 1) * HD * sizeof(float);

  const auto* qkv_p = reinterpret_cast<const __half*>(raw_qkv.data_ptr<at::Half>());
  const auto* qw_p = reinterpret_cast<const __half*>(q_norm_w.data_ptr<at::Half>());
  const auto* kw_p = reinterpret_cast<const __half*>(k_norm_w.data_ptr<at::Half>());
  auto* oq_p = reinterpret_cast<__half*>(out_q.data_ptr<at::Half>());

  const int max_pos = static_cast<int>(cos_sin_cache.size(0));
  const int rotary_dim = static_cast<int>(cos_sin_cache.size(1));

#define LAUNCH_PREP(PI64, SI64, CSF, HMAP)                                                    \
  k_q4s_nvfp4_prep_write<PI64, SI64, CSF, HMAP><<<static_cast<unsigned>(M), threads, smem, st>>>( \
      qkv_p, raw_qkv.stride(0), positions.data_ptr(), cos_sin_cache.data_ptr(),               \
      max_pos, rotary_dim, qw_p, kw_p, static_cast<float>(eps),                               \
      oq_p, out_q.stride(0), out_q.stride(1), slot_mapping.data_ptr(),                        \
      kv_nvfp4.data_ptr<uint8_t>(), kv_gscale.data_ptr<float>(),                              \
      kv_blk_stride, gs_blk_stride,                                                           \
      map_ptr, h_nvfp4_ptr, h_gscale_ptr, h_slab_ptr, hk_p, hv_p,                             \
      H_q, block_size, gpu_blocks, num_phys_blocks)

  const int key = (pos_i64 ? 8 : 0) | (slot_i64 ? 4 : 0) | (cs_fp32 ? 2 : 0) | (has_map ? 1 : 0);
  switch (key) {
    case 0:  LAUNCH_PREP(false, false, false, false); break;
    case 1:  LAUNCH_PREP(false, false, false, true);  break;
    case 2:  LAUNCH_PREP(false, false, true,  false); break;
    case 3:  LAUNCH_PREP(false, false, true,  true);  break;
    case 4:  LAUNCH_PREP(false, true,  false, false); break;
    case 5:  LAUNCH_PREP(false, true,  false, true);  break;
    case 6:  LAUNCH_PREP(false, true,  true,  false); break;
    case 7:  LAUNCH_PREP(false, true,  true,  true);  break;
    case 8:  LAUNCH_PREP(true,  false, false, false); break;
    case 9:  LAUNCH_PREP(true,  false, false, true);  break;
    case 10: LAUNCH_PREP(true,  false, true,  false); break;
    case 11: LAUNCH_PREP(true,  false, true,  true);  break;
    case 12: LAUNCH_PREP(true,  true,  false, false); break;
    case 13: LAUNCH_PREP(true,  true,  false, true);  break;
    case 14: LAUNCH_PREP(true,  true,  true,  false); break;
    default: LAUNCH_PREP(true,  true,  true,  true);  break;
  }
#undef LAUNCH_PREP
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_prep_write: kernel launch failed");
}

void q4s_nvfp4_host_slab_write(
    torch::Tensor k_fp16,
    torch::Tensor v_fp16,
    torch::Tensor slot_mapping,
    torch::Tensor host_kv16,
    int64_t block_size,
    int64_t num_phys_blocks,
    int64_t host_k_prec,
    int64_t host_v_prec,
    int64_t max_ctas = 8,
    int64_t smem_bytes = 0) {
  const int64_t M = slot_mapping.size(0);
  if (M == 0 || host_kv16.numel() == 0) return;
  if (host_k_prec <= HOST_PREC_NONE && host_v_prec <= HOST_PREC_NONE) return;

  TORCH_CHECK(k_fp16.is_cuda() && k_fp16.dtype() == torch::kHalf && k_fp16.size(0) >= M &&
                  k_fp16.size(-1) == HD && k_fp16.stride(-1) == 1,
              "q4s_nvfp4_host_slab_write: invalid k_fp16");
  TORCH_CHECK(v_fp16.is_cuda() && v_fp16.dtype() == torch::kHalf && v_fp16.size(0) >= M &&
                  v_fp16.size(-1) == HD && v_fp16.stride(-1) == 1,
              "q4s_nvfp4_host_slab_write: invalid v_fp16");
  TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.is_contiguous() && slot_mapping.dim() == 1 &&
                  (slot_mapping.dtype() == torch::kInt64 || slot_mapping.dtype() == torch::kInt32),
              "q4s_nvfp4_host_slab_write: invalid slot_mapping");

  const at::cuda::CUDAGuard guard(k_fp16.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool slot_i64 = (slot_mapping.dtype() == torch::kInt64);
  unsigned blocks = static_cast<unsigned>(M);
  if (max_ctas > 0 && blocks > static_cast<unsigned>(max_ctas)) {
    blocks = static_cast<unsigned>(max_ctas);
  }
  const int dyn_smem = (smem_bytes > 0)
      ? static_cast<int>(std::min<int64_t>(smem_bytes, kMaxAuxDynSmem))
      : 0;

  const auto* k_p = reinterpret_cast<const __half*>(k_fp16.data_ptr<at::Half>());
  const auto* v_p = reinterpret_cast<const __half*>(v_fp16.data_ptr<at::Half>());
  if (slot_i64) {
    ensure_qsa_dyn_smem_optin<k_q4s_host_slab_write_kv<true>>(dyn_smem);
    k_q4s_host_slab_write_kv<true><<<blocks, 64, dyn_smem, st>>>(
        k_p, k_fp16.stride(0), v_p, v_fp16.stride(0), slot_mapping.data_ptr(),
        host_kv16.data_ptr<uint8_t>(), static_cast<int>(host_k_prec), static_cast<int>(host_v_prec),
        static_cast<int>(block_size), static_cast<int>(num_phys_blocks), static_cast<int>(M));
  } else {
    ensure_qsa_dyn_smem_optin<k_q4s_host_slab_write_kv<false>>(dyn_smem);
    k_q4s_host_slab_write_kv<false><<<blocks, 64, dyn_smem, st>>>(
        k_p, k_fp16.stride(0), v_p, v_fp16.stride(0), slot_mapping.data_ptr(),
        host_kv16.data_ptr<uint8_t>(), static_cast<int>(host_k_prec), static_cast<int>(host_v_prec),
        static_cast<int>(block_size), static_cast<int>(num_phys_blocks), static_cast<int>(M));
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_host_slab_write: kernel launch failed");
}

void q4s_nvfp4_host_slab_prep_write(
    torch::Tensor raw_qkv,
    torch::Tensor positions,
    torch::Tensor cos_sin_cache,
    torch::Tensor k_norm_w,
    double eps,
    int64_t H_q,
    torch::Tensor slot_mapping,
    torch::Tensor host_kv16,
    int64_t block_size,
    int64_t num_phys_blocks,
    int64_t host_k_prec,
    int64_t host_v_prec,
    int64_t max_ctas = 8,
    int64_t smem_bytes = 0) {
  const int64_t M = raw_qkv.size(0);
  if (M == 0 || host_kv16.numel() == 0) return;
  if (host_k_prec <= HOST_PREC_NONE && host_v_prec <= HOST_PREC_NONE) return;

  TORCH_CHECK(raw_qkv.is_cuda() && raw_qkv.dtype() == torch::kHalf && raw_qkv.dim() == 2 &&
                  raw_qkv.stride(1) == 1 && raw_qkv.size(1) >= (H_q + 1) * 512,
              "q4s_nvfp4_host_slab_prep_write: invalid raw_qkv");
  TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.dim() == 1 &&
                  positions.size(0) >= M &&
                  (positions.dtype() == torch::kInt64 || positions.dtype() == torch::kInt32),
              "q4s_nvfp4_host_slab_prep_write: invalid positions");
  TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.is_contiguous() && slot_mapping.dim() == 1 &&
                  slot_mapping.size(0) >= M &&
                  (slot_mapping.dtype() == torch::kInt64 || slot_mapping.dtype() == torch::kInt32),
              "q4s_nvfp4_host_slab_prep_write: invalid slot_mapping");

  const at::cuda::CUDAGuard guard(raw_qkv.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool pos_i64 = (positions.dtype() == torch::kInt64);
  const bool slot_i64 = (slot_mapping.dtype() == torch::kInt64);
  const bool cs_fp32 = (cos_sin_cache.dtype() == torch::kFloat);
  unsigned blocks = static_cast<unsigned>(M);
  if (max_ctas > 0 && blocks > static_cast<unsigned>(max_ctas)) {
    blocks = static_cast<unsigned>(max_ctas);
  }
  const int dyn_smem = (smem_bytes > 0)
      ? static_cast<int>(std::min<int64_t>(smem_bytes, kMaxAuxDynSmem))
      : 0;

  const auto* qkv_p = reinterpret_cast<const __half*>(raw_qkv.data_ptr<at::Half>());
  const auto* kw_p = reinterpret_cast<const __half*>(k_norm_w.data_ptr<at::Half>());
  const int max_pos = static_cast<int>(cos_sin_cache.size(0));
  const int rotary_dim = static_cast<int>(cos_sin_cache.size(1));

#define LAUNCH_HPREP(PI64, SI64, CSF)                                                         \
  do {                                                                                        \
    ensure_qsa_dyn_smem_optin<k_q4s_host_slab_write_prep<PI64, SI64, CSF>>(dyn_smem);         \
    k_q4s_host_slab_write_prep<PI64, SI64, CSF><<<blocks, 64, dyn_smem, st>>>(                \
        qkv_p, raw_qkv.stride(0), positions.data_ptr(), cos_sin_cache.data_ptr(),             \
        max_pos, rotary_dim, kw_p, static_cast<float>(eps), slot_mapping.data_ptr(),          \
        host_kv16.data_ptr<uint8_t>(), static_cast<int>(host_k_prec),                         \
        static_cast<int>(host_v_prec), static_cast<int>(H_q),                                 \
        static_cast<int>(block_size), static_cast<int>(num_phys_blocks),                      \
        static_cast<int>(M));                                                                 \
  } while (0)

  const int key = (pos_i64 ? 4 : 0) | (slot_i64 ? 2 : 0) | (cs_fp32 ? 1 : 0);
  switch (key) {
    case 0:  LAUNCH_HPREP(false, false, false); break;
    case 1:  LAUNCH_HPREP(false, false, true);  break;
    case 2:  LAUNCH_HPREP(false, true,  false); break;
    case 3:  LAUNCH_HPREP(false, true,  true);  break;
    case 4:  LAUNCH_HPREP(true,  false, false); break;
    case 5:  LAUNCH_HPREP(true,  false, true);  break;
    case 6:  LAUNCH_HPREP(true,  true,  false); break;
    default: LAUNCH_HPREP(true,  true,  true);  break;
  }
#undef LAUNCH_HPREP
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_host_slab_prep_write: kernel launch failed");
}

void q4s_nvfp4_host_refine_prefetch(
    torch::Tensor host_kv16,
    torch::Tensor dedup_gpu_cache,
    torch::Tensor dedup_uniq_idx,
    torch::Tensor dedup_uniq_cnt,
    int64_t slot_bytes,
    int64_t prefetch_ctas = 16,
    int64_t prefetch_smem = 0) {
  if (host_kv16.numel() == 0 || slot_bytes <= 0) return;
  const int max_unique = static_cast<int>(std::min<int64_t>(
      dedup_uniq_idx.numel(), dedup_gpu_cache.numel() / slot_bytes));
  if (max_unique <= 0) return;
  const at::cuda::CUDAGuard guard(dedup_gpu_cache.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const unsigned ctas = (prefetch_ctas > 0) ? static_cast<unsigned>(prefetch_ctas) : 256u;
  const int dyn_smem = (prefetch_smem > 0)
      ? static_cast<int>(std::min<int64_t>(prefetch_smem, kMaxAuxDynSmem))
      : 0;
  ensure_qsa_dyn_smem_optin<k_q4s_refine_prefetch_host>(dyn_smem);
  k_q4s_refine_prefetch_host<<<ctas, 128u, dyn_smem, st>>>(
      host_kv16.data_ptr<uint8_t>(),
      dedup_gpu_cache.data_ptr<uint8_t>(),
      dedup_uniq_idx.data_ptr<int>(),
      dedup_uniq_cnt.data_ptr<int>(),
      static_cast<int>(slot_bytes),
      max_unique);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_host_refine_prefetch: kernel launch failed");
}

void q4s_nvfp4_ensure_blocks(
    c10::optional<torch::Tensor> slot_mapping,
    c10::optional<torch::Tensor> block_table,
    c10::optional<torch::Tensor> lengths,
    torch::Tensor phys_to_gpu,
    torch::Tensor gpu_to_phys,
    torch::Tensor gpu_epoch,
    torch::Tensor clock_epoch,
    torch::Tensor promote_queue,
    torch::Tensor gpu_nvfp4,
    torch::Tensor gpu_gscale,
    torch::Tensor host_nvfp4,
    torch::Tensor host_gscale,
    bool promote_from_host = true) {
  int gpu_blocks = 0, block_size = 0;
  int64_t kv_blk_stride = 0, gs_blk_stride = 0;
  check_nvfp4_storage(
      gpu_nvfp4, gpu_gscale, "q4s_nvfp4_ensure_blocks", gpu_blocks, block_size, kv_blk_stride, gs_blk_stride);
  (void)kv_blk_stride;
  (void)gs_blk_stride;

  TORCH_CHECK(phys_to_gpu.is_cuda() && phys_to_gpu.is_contiguous() && phys_to_gpu.dtype() == torch::kInt32);
  TORCH_CHECK(gpu_to_phys.is_cuda() && gpu_to_phys.is_contiguous() && gpu_to_phys.dtype() == torch::kInt32 &&
              gpu_to_phys.size(0) == gpu_blocks);
  TORCH_CHECK(gpu_epoch.is_cuda() && gpu_epoch.is_contiguous() && gpu_epoch.dtype() == torch::kInt32 &&
              gpu_epoch.size(0) == gpu_blocks);
  TORCH_CHECK(clock_epoch.is_cuda() && clock_epoch.is_contiguous() && clock_epoch.dtype() == torch::kInt32 &&
              clock_epoch.numel() >= 2);
  TORCH_CHECK(promote_queue.is_cuda() && promote_queue.is_contiguous() && promote_queue.dtype() == torch::kInt32 &&
              promote_queue.numel() >= 3);

  const int num_phys_blocks = static_cast<int>(phys_to_gpu.size(0));
  const int max_promote = static_cast<int>((promote_queue.numel() - 1) / 2);

  const void* slots_p = nullptr;
  int num_slots = 0;
  bool slot_i64 = true;
  if (slot_mapping.has_value() && slot_mapping->defined() && slot_mapping->numel() > 0) {
    TORCH_CHECK(slot_mapping->is_cuda() && slot_mapping->is_contiguous());
    slots_p = slot_mapping->data_ptr();
    num_slots = static_cast<int>(slot_mapping->size(0));
    slot_i64 = (slot_mapping->dtype() == torch::kInt64);
  }

  const int* bt_p = nullptr;
  int bt_s0 = 0, num_reqs = 0, max_blocks = 0;
  const int* len_p = nullptr;
  if (block_table.has_value() && block_table->defined() && block_table->numel() > 0 &&
      lengths.has_value() && lengths->defined() && lengths->numel() > 0) {
    TORCH_CHECK(block_table->is_cuda() && block_table->dtype() == torch::kInt32 &&
                block_table->dim() == 2 && block_table->stride(1) == 1);
    TORCH_CHECK(lengths->is_cuda() && lengths->is_contiguous() && lengths->dtype() == torch::kInt32);
    bt_p = block_table->data_ptr<int>();
    bt_s0 = static_cast<int>(block_table->stride(0));
    num_reqs = static_cast<int>(std::min<int64_t>(block_table->size(0), lengths->size(0)));
    max_blocks = static_cast<int>(block_table->size(1));
    len_p = lengths->data_ptr<int>();
  }

  if (num_slots == 0 && num_reqs == 0) return;

  const at::cuda::CUDAGuard guard(gpu_nvfp4.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();

  if (slot_i64) {
    k_q4s_nvfp4_plan_blocks<true><<<1, 256, 0, st>>>(
        slots_p, num_slots, bt_p, bt_s0, num_reqs, max_blocks, len_p,
        phys_to_gpu.data_ptr<int>(), gpu_to_phys.data_ptr<int>(),
        gpu_epoch.data_ptr<int>(), clock_epoch.data_ptr<int>(),
        promote_queue.data_ptr<int>(), max_promote,
        block_size, gpu_blocks, num_phys_blocks, promote_from_host);
  } else {
    k_q4s_nvfp4_plan_blocks<false><<<1, 256, 0, st>>>(
        slots_p, num_slots, bt_p, bt_s0, num_reqs, max_blocks, len_p,
        phys_to_gpu.data_ptr<int>(), gpu_to_phys.data_ptr<int>(),
        gpu_epoch.data_ptr<int>(), clock_epoch.data_ptr<int>(),
        promote_queue.data_ptr<int>(), max_promote,
        block_size, gpu_blocks, num_phys_blocks, promote_from_host);
  }
  if (promote_from_host) {
    const unsigned grid = static_cast<unsigned>(std::min(gpu_blocks, 32));
    k_q4s_nvfp4_promote_blocks<<<grid, 256, 0, st>>>(
        promote_queue.data_ptr<int>(),
        gpu_nvfp4.data_ptr<uint8_t>(), gpu_gscale.data_ptr<float>(),
        host_nvfp4.data_ptr<uint8_t>(), host_gscale.data_ptr<float>(),
        block_size);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_ensure_blocks: kernel launch failed");
}

void q4s_nvfp4_qsa_attn(
    torch::Tensor q_fp16,
    c10::optional<torch::Tensor> indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor positions,
    torch::Tensor lengths,
    torch::Tensor kv_nvfp4,
    torch::Tensor kv_gscale,
    torch::Tensor out,
    c10::optional<torch::Tensor> gate_fp16 = c10::nullopt,
    c10::optional<torch::Tensor> lse_fp32 = c10::nullopt,
    double scale_f32 = 0.0625,
    bool dense_short_context = false,
    bool lse_base2 = true,
    c10::optional<torch::Tensor> part_o_ws = c10::nullopt,
    c10::optional<torch::Tensor> part_ml_ws = c10::nullopt,
    c10::optional<torch::Tensor> phys_to_gpu = c10::nullopt,
    c10::optional<torch::Tensor> host_nvfp4 = c10::nullopt,
    c10::optional<torch::Tensor> host_gscale = c10::nullopt,
    c10::optional<torch::Tensor> scores_out = c10::nullopt) {
  TORCH_CHECK(q_fp16.is_cuda() && q_fp16.dtype() == torch::kHalf && q_fp16.dim() == 3 &&
                  q_fp16.size(2) == HD && q_fp16.stride(2) == 1,
              "q4s_nvfp4_qsa_attn: q_fp16 must be CUDA [M, H_q, 256] fp16 with stride(2)==1");
  const int M = static_cast<int>(q_fp16.size(0));
  const int H_q = static_cast<int>(q_fp16.size(1));
  if (M == 0 || H_q == 0) return;

  int gpu_blocks = 0, block_size = 0;
  int64_t kv_blk_stride = 0, gs_blk_stride = 0;
  check_nvfp4_storage(
      kv_nvfp4, kv_gscale, "q4s_nvfp4_qsa_attn", gpu_blocks, block_size, kv_blk_stride, gs_blk_stride);

  TORCH_CHECK(out.is_cuda() && out.dim() == 3 && out.size(0) == M && out.size(1) == H_q &&
                  out.size(2) == HD && out.stride(2) == 1 &&
                  (out.dtype() == torch::kHalf || out.dtype() == torch::kFloat),
              "q4s_nvfp4_qsa_attn: out must be CUDA [M, H_q, 256] fp16 or fp32");
  const bool out_is_fp32 = (out.dtype() == torch::kFloat);

  int W = 0;
  const int* idx_ptr = nullptr;
  int64_t idx_s0 = 0;
  if (!dense_short_context) {
    TORCH_CHECK(indices.has_value() && indices->defined() && indices->is_cuda() &&
                    indices->dtype() == torch::kInt32 && indices->dim() == 2 &&
                    indices->size(0) >= M && indices->stride(1) == 1,
                "q4s_nvfp4_qsa_attn: sparse mode requires CUDA indices [>=M, W] int32 with stride(1)==1");
    W = static_cast<int>(indices->size(1));
    idx_ptr = indices->data_ptr<int>();
    idx_s0 = indices->stride(0);
    if (W == 0) {
      out.zero_();
      if (lse_fp32.has_value() && lse_fp32->defined() && lse_fp32->numel() > 0) {
        lse_fp32->slice(0, 0, M).fill_(-INFINITY);
      }
      return;
    }
  }

  TORCH_CHECK(block_table.is_cuda() && block_table.dtype() == torch::kInt32 &&
                  block_table.dim() == 2 && block_table.stride(1) == 1,
              "q4s_nvfp4_qsa_attn: block_table must be CUDA [num_reqs, max_blocks] int32");
  TORCH_CHECK(token_to_req.is_cuda() && token_to_req.is_contiguous() &&
                  token_to_req.dtype() == torch::kInt32 && token_to_req.size(0) >= M,
              "q4s_nvfp4_qsa_attn: token_to_req must be contiguous CUDA [>=M] int32");
  TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.size(0) >= M &&
                  (positions.dtype() == torch::kInt64 || positions.dtype() == torch::kInt32),
              "q4s_nvfp4_qsa_attn: positions must be contiguous CUDA [>=M] int64/int32");
  TORCH_CHECK(lengths.is_cuda() && lengths.is_contiguous() && lengths.dtype() == torch::kInt32,
              "q4s_nvfp4_qsa_attn: lengths must be contiguous CUDA [num_reqs] int32");

  const int num_reqs = static_cast<int>(std::min<int64_t>(block_table.size(0), lengths.size(0)));
  const int max_blocks = static_cast<int>(block_table.size(1));

  const __half* gate_ptr = nullptr;
  int64_t gate_s0 = 0, gate_s1 = 0;
  torch::Tensor gate_view;
  if (gate_fp16.has_value() && gate_fp16->defined() && gate_fp16->numel() > 0) {
    gate_view = *gate_fp16;
    if (gate_view.dim() == 2) {
      TORCH_CHECK(gate_view.size(0) >= M && gate_view.size(1) == H_q * HD,
                  "q4s_nvfp4_qsa_attn: 2D gate_fp16 must be [>=M, H_q*256]");
      gate_view = gate_view.slice(0, 0, M);
      if (!gate_view.is_contiguous()) gate_view = gate_view.contiguous();
      gate_view = gate_view.view({M, H_q, HD});
    } else {
      TORCH_CHECK(gate_view.dim() == 3 && gate_view.size(0) >= M && gate_view.size(1) == H_q &&
                      gate_view.size(2) == HD,
                  "q4s_nvfp4_qsa_attn: 3D gate_fp16 must be [>=M, H_q, 256]");
      if (gate_view.stride(2) != 1) gate_view = gate_view.contiguous();
    }
    TORCH_CHECK(gate_view.is_cuda() && gate_view.dtype() == torch::kHalf,
                "q4s_nvfp4_qsa_attn: gate_fp16 must be CUDA fp16");
    gate_ptr = reinterpret_cast<const __half*>(gate_view.data_ptr<at::Half>());
    gate_s0 = gate_view.stride(0);
    gate_s1 = gate_view.stride(1);
  }

  float* lse_ptr = nullptr;
  int64_t lse_s0 = 0;
  if (lse_fp32.has_value() && lse_fp32->defined() && lse_fp32->numel() > 0) {
    TORCH_CHECK(lse_fp32->is_cuda() && lse_fp32->dtype() == torch::kFloat && lse_fp32->dim() == 2 &&
                    lse_fp32->size(0) >= M && lse_fp32->size(1) == H_q && lse_fp32->stride(1) == 1,
                "q4s_nvfp4_qsa_attn: lse_fp32 must be CUDA [>=M, H_q] float32 with stride(1)==1");
    lse_ptr = lse_fp32->data_ptr<float>();
    lse_s0 = lse_fp32->stride(0);
  }

  const int* map_ptr = nullptr;
  uint8_t* h_nvfp4_ptr = nullptr;
  float* h_gscale_ptr = nullptr;
  int num_phys_blocks = 0;
  const bool has_map = extract_map_ptrs(
      phys_to_gpu, host_nvfp4, host_gscale, block_size, gpu_blocks,
      "q4s_nvfp4_qsa_attn", map_ptr, h_nvfp4_ptr, h_gscale_ptr, num_phys_blocks);

  const at::cuda::CUDAGuard guard(q_fp16.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();

  const int num_splits = choose_num_splits(M, W, dense_short_context);
  const int64_t need_o = static_cast<int64_t>(M) * num_splits * H_q * HD;
  const int64_t need_ml = static_cast<int64_t>(M) * num_splits * H_q * 2;

  torch::Tensor po_tmp, pml_tmp;
  float* po_ptr = nullptr;
  float2* pml_ptr = nullptr;
  if (num_splits > 1) {
    if (part_o_ws.has_value() && part_o_ws->defined() && part_o_ws->numel() >= need_o &&
        part_ml_ws.has_value() && part_ml_ws->defined() && part_ml_ws->numel() >= need_ml) {
      po_ptr = part_o_ws->data_ptr<float>();
      pml_ptr = reinterpret_cast<float2*>(part_ml_ws->data_ptr<float>());
    } else {
      po_tmp = torch::empty({need_o}, q_fp16.options().dtype(torch::kFloat));
      pml_tmp = torch::empty({need_ml}, q_fp16.options().dtype(torch::kFloat));
      po_ptr = po_tmp.data_ptr<float>();
      pml_ptr = reinterpret_cast<float2*>(pml_tmp.data_ptr<float>());
    }
  }

  const auto* q_p = reinterpret_cast<const __half*>(q_fp16.data_ptr<at::Half>());
  const bool pos_i64 = (positions.dtype() == torch::kInt64);
  const bool use_h8 = (H_q == 8);
  const int h_blocks = use_h8 ? 1 : ((H_q + 3) / 4);
  const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(num_splits), static_cast<unsigned>(h_blocks));
  const int blk_shift = pow2_shift_or_neg1(block_size);
  const int blk_mask = block_size - 1;

  float* scores_ptr = nullptr;
  int scores_w = 0;
  if (scores_out.has_value() && scores_out->defined() && scores_out->numel() > 0) {
    TORCH_CHECK(scores_out->is_cuda() && scores_out->is_contiguous() &&
                    scores_out->dtype() == torch::kFloat && scores_out->dim() == 3 &&
                    scores_out->size(0) >= M && scores_out->size(2) == H_q,
                "q4s_nvfp4_qsa_attn: scores_out must be contiguous CUDA [>=M, W_cap, H_q] float32");
    scores_ptr = scores_out->data_ptr<float>();
    scores_w = static_cast<int>(scores_out->size(1));
  }
  const bool save_scores = (scores_ptr != nullptr);

#define LAUNCH_ATTN(HQ_T, DENSE_T, HMAP_T, SAVES_T)                                           \
  k_q4s_nvfp4_attn<HQ_T, DENSE_T, HMAP_T, SAVES_T><<<grid, 128, 0, st>>>(                     \
      q_p, q_fp16.stride(0), q_fp16.stride(1),                                                \
      idx_ptr, idx_s0, W,                                                                     \
      block_table.data_ptr<int>(), block_table.stride(0), num_reqs, max_blocks,               \
      token_to_req.data_ptr<int>(), positions.data_ptr(), pos_i64,                            \
      lengths.data_ptr<int>(),                                                                \
      kv_nvfp4.data_ptr<uint8_t>(), kv_gscale.data_ptr<float>(),                              \
      kv_blk_stride, gs_blk_stride,                                                           \
      map_ptr, h_nvfp4_ptr, h_gscale_ptr,                                                     \
      block_size, blk_shift, blk_mask, num_phys_blocks, H_q, static_cast<float>(scale_f32),   \
      out.data_ptr(), out.stride(0), out.stride(1), out_is_fp32,                              \
      gate_ptr, gate_s0, gate_s1, lse_ptr, lse_s0, lse_base2, po_ptr, pml_ptr,                \
      scores_ptr, scores_w)

  const int key = (use_h8 ? 8 : 0) | (dense_short_context ? 4 : 0) | (has_map ? 2 : 0) | (save_scores ? 1 : 0);
  switch (key) {
    case 0:  LAUNCH_ATTN(4, false, false, false); break;
    case 1:  LAUNCH_ATTN(4, false, false, true);  break;
    case 2:  LAUNCH_ATTN(4, false, true,  false); break;
    case 3:  LAUNCH_ATTN(4, false, true,  true);  break;
    case 4:  LAUNCH_ATTN(4, true,  false, false); break;
    case 5:  LAUNCH_ATTN(4, true,  false, true);  break;
    case 6:  LAUNCH_ATTN(4, true,  true,  false); break;
    case 7:  LAUNCH_ATTN(4, true,  true,  true);  break;
    case 8:  LAUNCH_ATTN(8, false, false, false); break;
    case 9:  LAUNCH_ATTN(8, false, false, true);  break;
    case 10: LAUNCH_ATTN(8, false, true,  false); break;
    case 11: LAUNCH_ATTN(8, false, true,  true);  break;
    case 12: LAUNCH_ATTN(8, true,  false, false); break;
    case 13: LAUNCH_ATTN(8, true,  false, true);  break;
    case 14: LAUNCH_ATTN(8, true,  true,  false); break;
    default: LAUNCH_ATTN(8, true,  true,  true);  break;
  }
#undef LAUNCH_ATTN

  if (num_splits > 1) {
    const dim3 cgrid(static_cast<unsigned>(M), static_cast<unsigned>(H_q));
    k_q4s_nvfp4_combine<<<cgrid, 128, 0, st>>>(
        po_ptr, pml_ptr, num_splits, H_q,
        out.data_ptr(), out.stride(0), out.stride(1), out_is_fp32,
        gate_ptr, gate_s0, gate_s1, lse_ptr, lse_s0, lse_base2);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_qsa_attn: kernel launch failed");
}

void q4s_nvfp4_gather_kv_fp16(
    torch::Tensor indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor positions,
    torch::Tensor lengths,
    torch::Tensor kv_nvfp4,
    torch::Tensor kv_gscale,
    torch::Tensor out_k_fp16,
    torch::Tensor out_v_fp16,
    c10::optional<torch::Tensor> phys_to_gpu = c10::nullopt,
    c10::optional<torch::Tensor> host_nvfp4 = c10::nullopt,
    c10::optional<torch::Tensor> host_gscale = c10::nullopt) {
  TORCH_CHECK(indices.is_cuda() && indices.dtype() == torch::kInt32 && indices.dim() == 2 &&
                  indices.stride(1) == 1,
              "q4s_nvfp4_gather_kv_fp16: indices must be CUDA [M, W] int32");
  const int M = static_cast<int>(indices.size(0));
  const int W = static_cast<int>(indices.size(1));
  if (M == 0 || W == 0) return;

  int gpu_blocks = 0, block_size = 0;
  int64_t kv_blk_stride = 0, gs_blk_stride = 0;
  check_nvfp4_storage(
      kv_nvfp4, kv_gscale, "q4s_nvfp4_gather_kv_fp16", gpu_blocks, block_size, kv_blk_stride, gs_blk_stride);

  TORCH_CHECK(out_k_fp16.is_cuda() && out_k_fp16.is_contiguous() && out_k_fp16.dtype() == torch::kHalf &&
                  out_k_fp16.numel() == static_cast<int64_t>(M) * W * HD &&
                  out_v_fp16.is_cuda() && out_v_fp16.is_contiguous() && out_v_fp16.dtype() == torch::kHalf &&
                  out_v_fp16.numel() == static_cast<int64_t>(M) * W * HD,
              "q4s_nvfp4_gather_kv_fp16: out_k_fp16/out_v_fp16 must be contiguous CUDA [M, W, 256] fp16");
  TORCH_CHECK(block_table.is_cuda() && block_table.dtype() == torch::kInt32 &&
                  block_table.dim() == 2 && block_table.stride(1) == 1,
              "q4s_nvfp4_gather_kv_fp16: block_table must be CUDA [num_reqs, max_blocks] int32");
  TORCH_CHECK(token_to_req.is_cuda() && token_to_req.is_contiguous() &&
                  token_to_req.dtype() == torch::kInt32 && token_to_req.size(0) >= M,
              "q4s_nvfp4_gather_kv_fp16: token_to_req must be contiguous CUDA [>=M] int32");
  TORCH_CHECK(positions.is_cuda() && positions.is_contiguous() && positions.size(0) >= M &&
                  (positions.dtype() == torch::kInt64 || positions.dtype() == torch::kInt32),
              "q4s_nvfp4_gather_kv_fp16: positions must be contiguous CUDA [>=M] int64/int32");
  TORCH_CHECK(lengths.is_cuda() && lengths.is_contiguous() && lengths.dtype() == torch::kInt32,
              "q4s_nvfp4_gather_kv_fp16: lengths must be contiguous CUDA [num_reqs] int32");

  const int* map_ptr = nullptr;
  uint8_t* h_nvfp4_ptr = nullptr;
  float* h_gscale_ptr = nullptr;
  int num_phys_blocks = 0;
  const bool has_map = extract_map_ptrs(
      phys_to_gpu, host_nvfp4, host_gscale, block_size, gpu_blocks,
      "q4s_nvfp4_gather_kv_fp16", map_ptr, h_nvfp4_ptr, h_gscale_ptr, num_phys_blocks);

  const int num_reqs = static_cast<int>(std::min<int64_t>(block_table.size(0), lengths.size(0)));
  const int max_blocks = static_cast<int>(block_table.size(1));
  const bool pos_i64 = (positions.dtype() == torch::kInt64);

  const at::cuda::CUDAGuard guard(kv_nvfp4.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(W));
  auto* ok_p = reinterpret_cast<__half*>(out_k_fp16.data_ptr<at::Half>());
  auto* ov_p = reinterpret_cast<__half*>(out_v_fp16.data_ptr<at::Half>());

#define LAUNCH_GATHER(PI64, HMAP)                                                             \
  k_q4s_nvfp4_gather_kv_fp16<PI64, HMAP><<<grid, 64, 0, st>>>(                                \
      indices.data_ptr<int>(), indices.stride(0), W,                                          \
      block_table.data_ptr<int>(), block_table.stride(0), num_reqs, max_blocks,               \
      token_to_req.data_ptr<int>(), positions.data_ptr(), lengths.data_ptr<int>(),            \
      kv_nvfp4.data_ptr<uint8_t>(), kv_gscale.data_ptr<float>(),                              \
      kv_blk_stride, gs_blk_stride,                                                           \
      map_ptr, h_nvfp4_ptr, h_gscale_ptr, block_size, num_phys_blocks, ok_p, ov_p)

  if (pos_i64) {
    if (has_map) LAUNCH_GATHER(true, true);
    else         LAUNCH_GATHER(true, false);
  } else {
    if (has_map) LAUNCH_GATHER(false, true);
    else         LAUNCH_GATHER(false, false);
  }
#undef LAUNCH_GATHER
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_gather_kv_fp16: kernel launch failed");
}

void q4s_nvfp4_dequant_slots_fp16(
    torch::Tensor slots,
    torch::Tensor kv_nvfp4,
    torch::Tensor kv_gscale,
    torch::Tensor out_k_fp16,
    torch::Tensor out_v_fp16,
    c10::optional<torch::Tensor> phys_to_gpu = c10::nullopt,
    c10::optional<torch::Tensor> host_nvfp4 = c10::nullopt,
    c10::optional<torch::Tensor> host_gscale = c10::nullopt) {
  const int64_t N = slots.size(0);
  if (N == 0) return;

  int gpu_blocks = 0, block_size = 0;
  int64_t kv_blk_stride = 0, gs_blk_stride = 0;
  check_nvfp4_storage(
      kv_nvfp4, kv_gscale, "q4s_nvfp4_dequant_slots_fp16", gpu_blocks, block_size, kv_blk_stride, gs_blk_stride);

  TORCH_CHECK(slots.is_cuda() && slots.is_contiguous() && slots.dim() == 1 &&
                  (slots.dtype() == torch::kInt64 || slots.dtype() == torch::kInt32),
              "q4s_nvfp4_dequant_slots_fp16: slots must be contiguous CUDA 1D int64/int32");
  TORCH_CHECK(out_k_fp16.is_cuda() && out_k_fp16.is_contiguous() && out_k_fp16.dtype() == torch::kHalf &&
                  out_k_fp16.numel() == N * HD &&
                  out_v_fp16.is_cuda() && out_v_fp16.is_contiguous() && out_v_fp16.dtype() == torch::kHalf &&
                  out_v_fp16.numel() == N * HD,
              "q4s_nvfp4_dequant_slots_fp16: out_k/out_v must be contiguous CUDA [N, 256] fp16");

  const int* map_ptr = nullptr;
  uint8_t* h_nvfp4_ptr = nullptr;
  float* h_gscale_ptr = nullptr;
  int num_phys_blocks = 0;
  const bool has_map = extract_map_ptrs(
      phys_to_gpu, host_nvfp4, host_gscale, block_size, gpu_blocks,
      "q4s_nvfp4_dequant_slots_fp16", map_ptr, h_nvfp4_ptr, h_gscale_ptr, num_phys_blocks);

  const at::cuda::CUDAGuard guard(kv_nvfp4.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const bool slot_i64 = (slots.dtype() == torch::kInt64);
  auto* ok_p = reinterpret_cast<__half*>(out_k_fp16.data_ptr<at::Half>());
  auto* ov_p = reinterpret_cast<__half*>(out_v_fp16.data_ptr<at::Half>());

#define LAUNCH_DEQ(SI64, HMAP)                                                                \
  k_q4s_nvfp4_dequant_slots_fp16<SI64, HMAP><<<static_cast<unsigned>(N), 64, 0, st>>>(        \
      slots.data_ptr(), kv_nvfp4.data_ptr<uint8_t>(), kv_gscale.data_ptr<float>(),            \
      kv_blk_stride, gs_blk_stride,                                                           \
      map_ptr, h_nvfp4_ptr, h_gscale_ptr, block_size, num_phys_blocks, ok_p, ov_p)

  if (slot_i64) {
    if (has_map) LAUNCH_DEQ(true, true);
    else         LAUNCH_DEQ(true, false);
  } else {
    if (has_map) LAUNCH_DEQ(false, true);
    else         LAUNCH_DEQ(false, false);
  }
#undef LAUNCH_DEQ
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_dequant_slots_fp16: kernel launch failed");
}

void q4s_nvfp4_dequant_blocks_fp16(
    torch::Tensor phys_block_ids,
    torch::Tensor kv_nvfp4,
    torch::Tensor kv_gscale,
    torch::Tensor out_kv_fp16) {
  const int U = static_cast<int>(phys_block_ids.size(0));
  if (U == 0) return;

  int gpu_blocks = 0, block_size = 0;
  int64_t kv_blk_stride = 0, gs_blk_stride = 0;
  check_nvfp4_storage(
      kv_nvfp4, kv_gscale, "q4s_nvfp4_dequant_blocks_fp16", gpu_blocks, block_size, kv_blk_stride, gs_blk_stride);

  TORCH_CHECK(phys_block_ids.is_cuda() && phys_block_ids.is_contiguous() &&
                  phys_block_ids.dim() == 1 && phys_block_ids.dtype() == torch::kInt32,
              "q4s_nvfp4_dequant_blocks_fp16: phys_block_ids must be contiguous CUDA 1D int32");
  TORCH_CHECK(out_kv_fp16.is_cuda() && out_kv_fp16.is_contiguous() &&
                  out_kv_fp16.dtype() == torch::kHalf &&
                  out_kv_fp16.numel() == static_cast<int64_t>(U) * 2 * block_size * HD,
              "q4s_nvfp4_dequant_blocks_fp16: out_kv_fp16 must be contiguous CUDA [U, 2, block_size, (1,) 256] fp16");

  const at::cuda::CUDAGuard guard(kv_nvfp4.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(U), static_cast<unsigned>((block_size + 3) / 4));
  k_q4s_nvfp4_dequant_blocks_fp16<<<grid, 256, 0, st>>>(
      phys_block_ids.data_ptr<int>(),
      kv_nvfp4.data_ptr<uint8_t>(),
      kv_gscale.data_ptr<float>(),
      kv_blk_stride,
      gs_blk_stride,
      block_size,
      gpu_blocks,
      reinterpret_cast<__half*>(out_kv_fp16.data_ptr<at::Half>()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_dequant_blocks_fp16: kernel launch failed");
}

void q4s_copy_host_kv16_blocks(
    torch::Tensor host_kv16,
    torch::Tensor src_blks,
    torch::Tensor dst_blks,
    int64_t block_size,
    int64_t planes,
    int64_t num_phys_blocks,
    int64_t slot_bytes = 0) {
  const int64_t n_pairs = src_blks.numel();
  const int64_t sb_eff = (slot_bytes > 0) ? slot_bytes : (planes * (HD * 2));
  if (n_pairs <= 0 || block_size <= 0 || sb_eff <= 0 || num_phys_blocks <= 0) return;
  TORCH_CHECK((sb_eff % 16) == 0, "q4s_copy_host_kv16_blocks: slot_bytes must be a multiple of 16");
  TORCH_CHECK(src_blks.is_cuda() && dst_blks.is_cuda() &&
                  src_blks.dtype() == torch::kInt32 && dst_blks.dtype() == torch::kInt32,
              "q4s_copy_host_kv16_blocks: src_blks/dst_blks must be CUDA int32");
  const at::cuda::CUDAGuard guard(src_blks.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  k_q4s_copy_host_kv16_blocks<<<static_cast<unsigned>(n_pairs * 8), 256, 0, st>>>(
      host_kv16.data_ptr<uint8_t>(),
      src_blks.data_ptr<int>(),
      dst_blks.data_ptr<int>(),
      static_cast<int>(block_size),
      static_cast<int>(sb_eff),
      static_cast<int>(num_phys_blocks));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_copy_host_kv16_blocks: kernel launch failed");
}

void q4s_nvfp4_host_refine(
    torch::Tensor q_fp16,
    c10::optional<torch::Tensor> indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor positions,
    torch::Tensor lengths,
    torch::Tensor kv_nvfp4,
    torch::Tensor kv_gscale,
    torch::Tensor host_kv16,
    int64_t host_kv16_planes,
    torch::Tensor lse_fp32,
    torch::Tensor out,
    torch::Tensor ref_meta,
    torch::Tensor ref_p,
    torch::Tensor ref_cnt,
    c10::optional<torch::Tensor> ref_stats = c10::nullopt,
    c10::optional<torch::Tensor> gate_fp16 = c10::nullopt,
    double scale_f32 = 0.0625,
    double eps_thresh = 0.001,
    bool dense_short_context = false,
    bool refine_k = false,
    bool update_lse = false,
    bool lse_base2 = true,
    c10::optional<torch::Tensor> phys_to_gpu = c10::nullopt,
    c10::optional<torch::Tensor> host_nvfp4 = c10::nullopt,
    c10::optional<torch::Tensor> host_gscale = c10::nullopt,
    int64_t host_k_prec = -1,
    int64_t host_v_prec = -1,
    c10::optional<torch::Tensor> dedup_ht_keys = c10::nullopt,
    c10::optional<torch::Tensor> dedup_ht_vals = c10::nullopt,
    c10::optional<torch::Tensor> dedup_uniq_idx = c10::nullopt,
    c10::optional<torch::Tensor> dedup_uniq_cnt = c10::nullopt,
    c10::optional<torch::Tensor> dedup_gpu_cache = c10::nullopt,
    c10::optional<torch::Tensor> precomp_scores = c10::nullopt,
    int64_t prefetch_ctas = 256,
    int64_t prefetch_smem = 0,
    int64_t stage_mask = 7) {
  TORCH_CHECK(q_fp16.is_cuda() && q_fp16.dtype() == torch::kHalf && q_fp16.dim() == 3 &&
                  q_fp16.size(2) == HD && q_fp16.stride(2) == 1,
              "q4s_nvfp4_host_refine: q_fp16 must be CUDA [M, H_q, 256] fp16");
  const int M = static_cast<int>(q_fp16.size(0));
  const int H_q = static_cast<int>(q_fp16.size(1));
  if (M == 0 || H_q == 0) return;
  TORCH_CHECK(H_q <= 8, "q4s_nvfp4_host_refine: requires H_q <= 8, got ", H_q);

  int hk_p = HOST_PREC_NONE, hv_p = HOST_PREC_NONE;
  resolve_host_precs(host_kv16_planes, host_k_prec, host_v_prec, true, "q4s_nvfp4_host_refine", hk_p, hv_p);
  TORCH_CHECK(hv_p == HOST_PREC_INT8 || hv_p == HOST_PREC_FP16,
              "q4s_nvfp4_host_refine: requires host_v_prec INT8(1) or FP16(2), got ", hv_p);
  TORCH_CHECK(!refine_k || hk_p == HOST_PREC_INT8 || hk_p == HOST_PREC_FP16,
              "q4s_nvfp4_host_refine: refine_k=True requires host_k_prec INT8(1) or FP16(2), got ", hk_p);
  const int k_bytes_rt = host_plane_bytes(hk_p);
  const int slot_bytes_rt = k_bytes_rt + host_plane_bytes(hv_p);

  int gpu_blocks = 0, block_size = 0;
  int64_t kv_blk_stride = 0, gs_blk_stride = 0;
  check_nvfp4_storage(
      kv_nvfp4, kv_gscale, "q4s_nvfp4_host_refine", gpu_blocks, block_size, kv_blk_stride, gs_blk_stride);

  TORCH_CHECK(out.is_cuda() && out.dim() == 3 && out.size(0) == M && out.size(1) == H_q &&
                  out.size(2) == HD && out.stride(2) == 1 &&
                  (out.dtype() == torch::kHalf || out.dtype() == torch::kFloat),
              "q4s_nvfp4_host_refine: out must be CUDA [M, H_q, 256] fp16 or fp32");
  const bool out_is_fp32 = (out.dtype() == torch::kFloat);

  TORCH_CHECK(lse_fp32.is_cuda() && lse_fp32.dtype() == torch::kFloat && lse_fp32.dim() == 2 &&
                  lse_fp32.size(0) >= M && lse_fp32.size(1) == H_q && lse_fp32.stride(1) == 1,
              "q4s_nvfp4_host_refine: lse_fp32 must be CUDA [>=M, H_q] float32");
  const int max_k = static_cast<int>(ref_meta.size(1));
  TORCH_CHECK(ref_meta.is_cuda() && ref_meta.dtype() == torch::kInt32 && ref_meta.dim() == 3 &&
                  ref_meta.size(0) >= M && ref_meta.size(2) == 4 && ref_meta.is_contiguous(),
              "q4s_nvfp4_host_refine: ref_meta must be contiguous CUDA [>=M, max_k, 4] int32");
  TORCH_CHECK(ref_p.is_cuda() && ref_p.dtype() == torch::kFloat && ref_p.dim() == 3 &&
                  ref_p.size(0) >= M && ref_p.size(1) >= max_k && ref_p.size(2) == H_q && ref_p.is_contiguous(),
              "q4s_nvfp4_host_refine: ref_p must be contiguous CUDA [>=M, >=max_k, H_q] float32");
  TORCH_CHECK(ref_cnt.is_cuda() && ref_cnt.dtype() == torch::kInt32 &&
                  ref_cnt.numel() >= 2 * M && ref_cnt.is_contiguous(),
              "q4s_nvfp4_host_refine: ref_cnt must be contiguous CUDA [>=2*M] int32");

  int W = 0;
  const int* idx_ptr = nullptr;
  int64_t idx_s0 = 0;
  if (!dense_short_context) {
    TORCH_CHECK(indices.has_value() && indices->defined() && indices->is_cuda() &&
                    indices->dtype() == torch::kInt32 && indices->dim() == 2 &&
                    indices->size(0) >= M && indices->stride(1) == 1,
                "q4s_nvfp4_host_refine: sparse mode requires CUDA indices [>=M, W] int32");
    W = static_cast<int>(indices->size(1));
    idx_ptr = indices->data_ptr<int>();
    idx_s0 = indices->stride(0);
    if (W == 0) return;
  }

  const int num_reqs = static_cast<int>(std::min<int64_t>(block_table.size(0), lengths.size(0)));
  const int max_blocks = static_cast<int>(block_table.size(1));

  const __half* gate_ptr = nullptr;
  int64_t gate_s0 = 0, gate_s1 = 0;
  torch::Tensor gate_view;
  if (gate_fp16.has_value() && gate_fp16->defined() && gate_fp16->numel() > 0) {
    gate_view = *gate_fp16;
    if (gate_view.dim() == 2) {
      gate_view = gate_view.slice(0, 0, M);
      if (!gate_view.is_contiguous()) gate_view = gate_view.contiguous();
      gate_view = gate_view.view({M, H_q, HD});
    } else if (gate_view.stride(2) != 1) {
      gate_view = gate_view.contiguous();
    }
    gate_ptr = reinterpret_cast<const __half*>(gate_view.data_ptr<at::Half>());
    gate_s0 = gate_view.stride(0);
    gate_s1 = gate_view.stride(1);
  }

  int64_t* stats_ptr = (ref_stats.has_value() && ref_stats->defined() && ref_stats->numel() >= 2)
                           ? ref_stats->data_ptr<int64_t>()
                           : nullptr;

  const int* map_ptr = nullptr;
  uint8_t* h_nvfp4_ptr = nullptr;
  float* h_gscale_ptr = nullptr;
  int num_phys_blocks = 0;
  const bool has_map = extract_map_ptrs(
      phys_to_gpu, host_nvfp4, host_gscale, block_size, gpu_blocks,
      "q4s_nvfp4_host_refine", map_ptr, h_nvfp4_ptr, h_gscale_ptr, num_phys_blocks);

  const at::cuda::CUDAGuard guard(q_fp16.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();

  const int S_ref = choose_num_splits(M, W, dense_short_context);
  const auto* q_p = reinterpret_cast<const __half*>(q_fp16.data_ptr<at::Half>());
  const bool pos_i64 = (positions.dtype() == torch::kInt64);
  const bool use_h8 = (H_q > 4);
  const int blk_shift = pow2_shift_or_neg1(block_size);
  const int blk_mask = block_size - 1;
  const dim3 sgrid(static_cast<unsigned>(M), static_cast<unsigned>(S_ref));

  const bool use_score_sieve =
      precomp_scores.has_value() && precomp_scores->defined() && precomp_scores->is_cuda() &&
      precomp_scores->is_contiguous() && precomp_scores->dtype() == torch::kFloat &&
      precomp_scores->dim() == 3 && precomp_scores->size(0) >= M && precomp_scores->size(2) == H_q &&
      (dense_short_context || precomp_scores->size(1) >= W);

  const bool do_sieve = (stage_mask & 1) != 0;
  const bool do_prefetch = (stage_mask & 2) != 0;
  const bool do_apply = (stage_mask & 4) != 0;

  const int skey = (use_h8 ? 4 : 0) | (dense_short_context ? 2 : 0) | (has_map ? 1 : 0);
  if (do_sieve) {
    if (use_score_sieve) {
      const int scores_w = static_cast<int>(precomp_scores->size(1));
      const int s_fast = (M >= 32) ? 1 : ((M >= 16) ? 2 : 4);
      const dim3 fgrid(static_cast<unsigned>(M), static_cast<unsigned>(s_fast));

#define LAUNCH_SCORE_SIEVE(HQ_T, DENSE_T, HMAP_T)                                             \
  k_q4s_score_sieve<HQ_T, DENSE_T, HMAP_T><<<fgrid, 256, 0, st>>>(                            \
      precomp_scores->data_ptr<float>(), scores_w,                                            \
      idx_ptr, idx_s0, W,                                                                     \
      block_table.data_ptr<int>(), block_table.stride(0), num_reqs, max_blocks,               \
      token_to_req.data_ptr<int>(), positions.data_ptr(), pos_i64,                            \
      lengths.data_ptr<int>(), map_ptr,                                                       \
      lse_fp32.data_ptr<float>(), lse_fp32.stride(0),                                         \
      reinterpret_cast<int4*>(ref_meta.data_ptr<int>()),                                      \
      ref_p.data_ptr<float>(), ref_cnt.data_ptr<int>(), stats_ptr,                            \
      block_size, blk_shift, blk_mask, num_phys_blocks, H_q, max_k,                           \
      static_cast<float>(eps_thresh))

      switch (skey) {
        case 0:  LAUNCH_SCORE_SIEVE(4, false, false); break;
        case 1:  LAUNCH_SCORE_SIEVE(4, false, true);  break;
        case 2:  LAUNCH_SCORE_SIEVE(4, true,  false); break;
        case 3:  LAUNCH_SCORE_SIEVE(4, true,  true);  break;
        case 4:  LAUNCH_SCORE_SIEVE(8, false, false); break;
        case 5:  LAUNCH_SCORE_SIEVE(8, false, true);  break;
        case 6:  LAUNCH_SCORE_SIEVE(8, true,  false); break;
        default: LAUNCH_SCORE_SIEVE(8, true,  true);  break;
      }
#undef LAUNCH_SCORE_SIEVE
    } else {
#define LAUNCH_SIEVE(HQ_T, DENSE_T, HMAP_T)                                                   \
  k_q4s_fp16v_sieve<HQ_T, DENSE_T, HMAP_T><<<sgrid, 128, 0, st>>>(                            \
      q_p, q_fp16.stride(0), q_fp16.stride(1),                                                \
      idx_ptr, idx_s0, W,                                                                     \
      block_table.data_ptr<int>(), block_table.stride(0), num_reqs, max_blocks,               \
      token_to_req.data_ptr<int>(), positions.data_ptr(), pos_i64,                            \
      lengths.data_ptr<int>(),                                                                \
      kv_nvfp4.data_ptr<uint8_t>(), kv_gscale.data_ptr<float>(),                              \
      kv_blk_stride, gs_blk_stride,                                                           \
      map_ptr, h_nvfp4_ptr, h_gscale_ptr,                                                     \
      lse_fp32.data_ptr<float>(), lse_fp32.stride(0),                                         \
      reinterpret_cast<int4*>(ref_meta.data_ptr<int>()),                                      \
      ref_p.data_ptr<float>(), ref_cnt.data_ptr<int>(), stats_ptr,                            \
      block_size, blk_shift, blk_mask, num_phys_blocks, H_q, max_k,                           \
      static_cast<float>(scale_f32), static_cast<float>(eps_thresh))

      switch (skey) {
        case 0:  LAUNCH_SIEVE(4, false, false); break;
        case 1:  LAUNCH_SIEVE(4, false, true);  break;
        case 2:  LAUNCH_SIEVE(4, true,  false); break;
        case 3:  LAUNCH_SIEVE(4, true,  true);  break;
        case 4:  LAUNCH_SIEVE(8, false, false); break;
        case 5:  LAUNCH_SIEVE(8, false, true);  break;
        case 6:  LAUNCH_SIEVE(8, true,  false); break;
        default: LAUNCH_SIEVE(8, true,  true);  break;
      }
#undef LAUNCH_SIEVE
    }
  }

  const bool use_dedup =
      (M >= 2) && ((slot_bytes_rt & 15) == 0) &&
      dedup_ht_keys.has_value() && dedup_ht_keys->defined() && dedup_ht_keys->is_cuda() &&
      dedup_ht_vals.has_value() && dedup_ht_vals->defined() && dedup_ht_vals->is_cuda() &&
      dedup_uniq_idx.has_value() && dedup_uniq_idx->defined() && dedup_uniq_idx->is_cuda() &&
      dedup_uniq_cnt.has_value() && dedup_uniq_cnt->defined() && dedup_uniq_cnt->is_cuda() &&
      dedup_gpu_cache.has_value() && dedup_gpu_cache->defined() && dedup_gpu_cache->is_cuda();

  int* d_ht_keys = nullptr;
  int* d_ht_vals = nullptr;
  int* d_uniq_idx = nullptr;
  int* d_uniq_cnt = nullptr;
  uint8_t* d_gpu_cache = nullptr;
  int ht_size = 0;
  int max_unique = 0;
  if (use_dedup) {
    ht_size = static_cast<int>(dedup_ht_keys->numel());
    max_unique = static_cast<int>(std::min<int64_t>(
        dedup_uniq_idx->numel(), dedup_gpu_cache->numel() / slot_bytes_rt));
    TORCH_CHECK(ht_size >= 256 && (ht_size & (ht_size - 1)) == 0 &&
                    dedup_ht_vals->numel() >= ht_size && max_unique > 0,
                "q4s_nvfp4_host_refine: invalid dedup workspace sizes");
    d_ht_keys = dedup_ht_keys->data_ptr<int>();
    d_ht_vals = dedup_ht_vals->data_ptr<int>();
    d_uniq_idx = dedup_uniq_idx->data_ptr<int>();
    d_uniq_cnt = dedup_uniq_cnt->data_ptr<int>();
    d_gpu_cache = dedup_gpu_cache->data_ptr<uint8_t>();

    if (do_sieve) {
      k_q4s_refine_dedup_insert<<<static_cast<unsigned>(M), 128, 0, st>>>(
          reinterpret_cast<int4*>(ref_meta.data_ptr<int>()),
          ref_cnt.data_ptr<int>(),
          d_ht_keys,
          d_ht_vals,
          d_uniq_idx,
          d_uniq_cnt,
          block_size,
          max_k,
          ht_size - 1,
          max_unique);
    }

    if (do_prefetch) {
      const unsigned pf_ctas = (prefetch_ctas > 0) ? static_cast<unsigned>(prefetch_ctas) : 256u;
      const int pf_smem = (prefetch_smem > 0)
          ? static_cast<int>(std::min<int64_t>(prefetch_smem, kMaxAuxDynSmem))
          : 0;
      ensure_qsa_dyn_smem_optin<k_q4s_refine_prefetch_host>(pf_smem);
      k_q4s_refine_prefetch_host<<<pf_ctas, 128u, pf_smem, st>>>(
          host_kv16.data_ptr<uint8_t>(),
          d_gpu_cache,
          d_uniq_idx,
          d_uniq_cnt,
          slot_bytes_rt,
          max_unique);
    }
  }

  if (do_apply) {
#define LAUNCH_GA(HQ_T, REFK_T, HMAP_T, KP_T, VP_T)                                           \
  k_q4s_fp16v_gather_apply<HQ_T, REFK_T, HMAP_T, KP_T, VP_T>                                  \
      <<<static_cast<unsigned>(M), HQ_T * 32, 0, st>>>(                                       \
          q_p, q_fp16.stride(0), q_fp16.stride(1),                                            \
          host_kv16.data_ptr<uint8_t>(), k_bytes_rt, slot_bytes_rt,                           \
          kv_nvfp4.data_ptr<uint8_t>(), kv_gscale.data_ptr<float>(),                          \
          kv_blk_stride, gs_blk_stride,                                                       \
          h_nvfp4_ptr, h_gscale_ptr,                                                          \
          reinterpret_cast<const int4*>(ref_meta.data_ptr<int>()),                            \
          ref_p.data_ptr<float>(), ref_cnt.data_ptr<int>(),                                   \
          d_gpu_cache, d_ht_vals,                                                             \
          out.data_ptr(), out.stride(0), out.stride(1), out_is_fp32,                          \
          gate_ptr, gate_s0, gate_s1,                                                         \
          lse_fp32.data_ptr<float>(), lse_fp32.stride(0), update_lse, lse_base2,              \
          block_size, H_q, max_k, static_cast<float>(scale_f32))

#define DISPATCH_GA_HM(HQ_T, REFK_T, KP_T, VP_T)                                              \
  do {                                                                                        \
    if (has_map) LAUNCH_GA(HQ_T, REFK_T, true,  KP_T, VP_T);                                  \
    else         LAUNCH_GA(HQ_T, REFK_T, false, KP_T, VP_T);                                  \
  } while (0)

#define DISPATCH_GA_PREC(HQ_T)                                                                \
  do {                                                                                        \
    if (!refine_k) {                                                                          \
      if (hv_p == HOST_PREC_FP16) DISPATCH_GA_HM(HQ_T, false, HOST_PREC_NONE, HOST_PREC_FP16);\
      else                        DISPATCH_GA_HM(HQ_T, false, HOST_PREC_NONE, HOST_PREC_INT8);\
    } else {                                                                                  \
      if (hk_p == HOST_PREC_FP16 && hv_p == HOST_PREC_FP16)                                   \
        DISPATCH_GA_HM(HQ_T, true, HOST_PREC_FP16, HOST_PREC_FP16);                           \
      else if (hk_p == HOST_PREC_INT8 && hv_p == HOST_PREC_FP16)                              \
        DISPATCH_GA_HM(HQ_T, true, HOST_PREC_INT8, HOST_PREC_FP16);                           \
      else if (hk_p == HOST_PREC_FP16 && hv_p == HOST_PREC_INT8)                              \
        DISPATCH_GA_HM(HQ_T, true, HOST_PREC_FP16, HOST_PREC_INT8);                           \
      else                                                                                    \
        DISPATCH_GA_HM(HQ_T, true, HOST_PREC_INT8, HOST_PREC_INT8);                           \
    }                                                                                         \
  } while (0)

    if (use_h8) DISPATCH_GA_PREC(8);
    else        DISPATCH_GA_PREC(4);
#undef DISPATCH_GA_PREC
#undef DISPATCH_GA_HM
#undef LAUNCH_GA

    if (use_dedup) {
      k_q4s_refine_dedup_reset<<<64u, 128u, 0, st>>>(d_ht_keys, d_uniq_cnt, ht_size);
    }
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_nvfp4_host_refine: kernel launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def(
      "alloc_mapped_pinned_u8",
      &alloc_mapped_pinned_u8,
      "Allocate zero-initialized mapped pinned host RAM byte slab via cudaHostAllocMapped",
      pybind11::arg("num_bytes"),
      pybind11::arg("dev_idx") = -1);
  m.def(
      "q4s_nvfp4_kv_write",
      &q4s_nvfp4_kv_write,
      "Quantize FP16 K/V to OCP NVFP4 (E2M1 + E4M3FN-g16 + FP32 gscale) into paged GPU cache (+ optional unified Host INT8/FP16 slab)",
      pybind11::arg("k_fp16"),
      pybind11::arg("v_fp16"),
      pybind11::arg("slot_mapping"),
      pybind11::arg("kv_nvfp4"),
      pybind11::arg("kv_gscale"),
      pybind11::arg("phys_to_gpu") = c10::nullopt,
      pybind11::arg("host_nvfp4") = c10::nullopt,
      pybind11::arg("host_gscale") = c10::nullopt,
      pybind11::arg("host_kv16") = c10::nullopt,
      pybind11::arg("host_kv16_planes") = 0,
      pybind11::arg("host_k_prec") = -1,
      pybind11::arg("host_v_prec") = -1);
  m.def(
      "q4s_nvfp4_prep_write",
      &q4s_nvfp4_prep_write,
      "Fused Q/K GemmaRMSNorm + NeoX partial RoPE + paged GPU NVFP4 KV write (+ optional unified Host INT8/FP16 slab)",
      pybind11::arg("raw_qkv"),
      pybind11::arg("positions"),
      pybind11::arg("cos_sin_cache"),
      pybind11::arg("q_norm_w"),
      pybind11::arg("k_norm_w"),
      pybind11::arg("eps"),
      pybind11::arg("out_q"),
      pybind11::arg("slot_mapping"),
      pybind11::arg("kv_nvfp4"),
      pybind11::arg("kv_gscale"),
      pybind11::arg("phys_to_gpu") = c10::nullopt,
      pybind11::arg("host_nvfp4") = c10::nullopt,
      pybind11::arg("host_gscale") = c10::nullopt,
      pybind11::arg("host_kv16") = c10::nullopt,
      pybind11::arg("host_kv16_planes") = 0,
      pybind11::arg("host_k_prec") = -1,
      pybind11::arg("host_v_prec") = -1);
  m.def(
      "q4s_nvfp4_ensure_blocks",
      &q4s_nvfp4_ensure_blocks,
      "CUDA-graph-safe GPU block residency manager for Pool Mode NVFP4 KV cache",
      pybind11::arg("slot_mapping"),
      pybind11::arg("block_table"),
      pybind11::arg("lengths"),
      pybind11::arg("phys_to_gpu"),
      pybind11::arg("gpu_to_phys"),
      pybind11::arg("gpu_epoch"),
      pybind11::arg("clock_epoch"),
      pybind11::arg("promote_queue"),
      pybind11::arg("gpu_nvfp4"),
      pybind11::arg("gpu_gscale"),
      pybind11::arg("host_nvfp4"),
      pybind11::arg("host_gscale"),
      pybind11::arg("promote_from_host") = true);
  m.def(
      "q4s_nvfp4_qsa_attn",
      &q4s_nvfp4_qsa_attn,
      "Native H=4/H=8 sm_70 split-KV NVFP4 sparse & dense QSA attention with fused sigmoid gate & LSE",
      pybind11::arg("q_fp16"),
      pybind11::arg("indices"),
      pybind11::arg("block_table"),
      pybind11::arg("token_to_req"),
      pybind11::arg("positions"),
      pybind11::arg("lengths"),
      pybind11::arg("kv_nvfp4"),
      pybind11::arg("kv_gscale"),
      pybind11::arg("out"),
      pybind11::arg("gate_fp16") = c10::nullopt,
      pybind11::arg("lse_fp32") = c10::nullopt,
      pybind11::arg("scale_f32") = 0.0625,
      pybind11::arg("dense_short_context") = false,
      pybind11::arg("lse_base2") = true,
      pybind11::arg("part_o_ws") = c10::nullopt,
      pybind11::arg("part_ml_ws") = c10::nullopt,
      pybind11::arg("phys_to_gpu") = c10::nullopt,
      pybind11::arg("host_nvfp4") = c10::nullopt,
      pybind11::arg("host_gscale") = c10::nullopt,
      pybind11::arg("scores_out") = c10::nullopt);
  m.def(
      "q4s_nvfp4_gather_kv_fp16",
      &q4s_nvfp4_gather_kv_fp16,
      "Gather and dequantize selected QSA KV slices from paged NVFP4 cache into FP16",
      pybind11::arg("indices"),
      pybind11::arg("block_table"),
      pybind11::arg("token_to_req"),
      pybind11::arg("positions"),
      pybind11::arg("lengths"),
      pybind11::arg("kv_nvfp4"),
      pybind11::arg("kv_gscale"),
      pybind11::arg("out_k_fp16"),
      pybind11::arg("out_v_fp16"),
      pybind11::arg("phys_to_gpu") = c10::nullopt,
      pybind11::arg("host_nvfp4") = c10::nullopt,
      pybind11::arg("host_gscale") = c10::nullopt);
  m.def(
      "q4s_nvfp4_dequant_slots_fp16",
      &q4s_nvfp4_dequant_slots_fp16,
      "Dequantize paged NVFP4 KV slots into FP16 for parity verification",
      pybind11::arg("slots"),
      pybind11::arg("kv_nvfp4"),
      pybind11::arg("kv_gscale"),
      pybind11::arg("out_k_fp16"),
      pybind11::arg("out_v_fp16"),
      pybind11::arg("phys_to_gpu") = c10::nullopt,
      pybind11::arg("host_nvfp4") = c10::nullopt,
      pybind11::arg("host_gscale") = c10::nullopt);
  m.def(
      "q4s_nvfp4_dequant_blocks_fp16",
      &q4s_nvfp4_dequant_blocks_fp16,
      "Fast transient block dequantizer from paged NVFP4 KV to FP16 for HMMA prefill",
      pybind11::arg("phys_block_ids"),
      pybind11::arg("kv_nvfp4"),
      pybind11::arg("kv_gscale"),
      pybind11::arg("out_kv_fp16"));
  m.def(
      "q4s_copy_host_kv16_blocks",
      &q4s_copy_host_kv16_blocks,
      "PartialPrefixCache CoW mirror for mapped pinned unified host slab blocks",
      pybind11::arg("host_kv16"),
      pybind11::arg("src_blks"),
      pybind11::arg("dst_blks"),
      pybind11::arg("block_size"),
      pybind11::arg("planes"),
      pybind11::arg("num_phys_blocks"),
      pybind11::arg("slot_bytes") = 0);
  m.def(
      "q4s_nvfp4_host_refine",
      &q4s_nvfp4_host_refine,
      "O(1) QSA selective Host-UVA INT8/FP16 V or K+V precision-recovery refinement on top of NVFP4 decode",
      pybind11::arg("q_fp16"),
      pybind11::arg("indices"),
      pybind11::arg("block_table"),
      pybind11::arg("token_to_req"),
      pybind11::arg("positions"),
      pybind11::arg("lengths"),
      pybind11::arg("kv_nvfp4"),
      pybind11::arg("kv_gscale"),
      pybind11::arg("host_kv16"),
      pybind11::arg("host_kv16_planes"),
      pybind11::arg("lse_fp32"),
      pybind11::arg("out"),
      pybind11::arg("ref_meta"),
      pybind11::arg("ref_p"),
      pybind11::arg("ref_cnt"),
      pybind11::arg("ref_stats") = c10::nullopt,
      pybind11::arg("gate_fp16") = c10::nullopt,
      pybind11::arg("scale_f32") = 0.0625,
      pybind11::arg("eps_thresh") = 0.001,
      pybind11::arg("dense_short_context") = false,
      pybind11::arg("refine_k") = false,
      pybind11::arg("update_lse") = false,
      pybind11::arg("lse_base2") = true,
      pybind11::arg("phys_to_gpu") = c10::nullopt,
      pybind11::arg("host_nvfp4") = c10::nullopt,
      pybind11::arg("host_gscale") = c10::nullopt,
      pybind11::arg("host_k_prec") = -1,
      pybind11::arg("host_v_prec") = -1,
      pybind11::arg("dedup_ht_keys") = c10::nullopt,
      pybind11::arg("dedup_ht_vals") = c10::nullopt,
      pybind11::arg("dedup_uniq_idx") = c10::nullopt,
      pybind11::arg("dedup_uniq_cnt") = c10::nullopt,
      pybind11::arg("dedup_gpu_cache") = c10::nullopt,
      pybind11::arg("precomp_scores") = c10::nullopt,
      pybind11::arg("prefetch_ctas") = 256,
      pybind11::arg("prefetch_smem") = 0,
      pybind11::arg("stage_mask") = 7);
  m.def(
      "q4s_nvfp4_host_slab_write",
      &q4s_nvfp4_host_slab_write,
      "Persistent SM-capped async Host-UVA INT8/FP16 slab write (prefill/kv_write overlap)",
      pybind11::arg("k_fp16"),
      pybind11::arg("v_fp16"),
      pybind11::arg("slot_mapping"),
      pybind11::arg("host_kv16"),
      pybind11::arg("block_size"),
      pybind11::arg("num_phys_blocks"),
      pybind11::arg("host_k_prec"),
      pybind11::arg("host_v_prec"),
      pybind11::arg("max_ctas") = 8,
      pybind11::arg("smem_bytes") = 0);
  m.def(
      "q4s_nvfp4_host_slab_prep_write",
      &q4s_nvfp4_host_slab_prep_write,
      "Persistent SM-capped async Host-UVA prep+write from raw_qkv (decode/verify CUDA-graph overlap)",
      pybind11::arg("raw_qkv"),
      pybind11::arg("positions"),
      pybind11::arg("cos_sin_cache"),
      pybind11::arg("k_norm_w"),
      pybind11::arg("eps"),
      pybind11::arg("H_q"),
      pybind11::arg("slot_mapping"),
      pybind11::arg("host_kv16"),
      pybind11::arg("block_size"),
      pybind11::arg("num_phys_blocks"),
      pybind11::arg("host_k_prec"),
      pybind11::arg("host_v_prec"),
      pybind11::arg("max_ctas") = 8,
      pybind11::arg("smem_bytes") = 0);
  m.def(
      "q4s_nvfp4_host_refine_prefetch",
      &q4s_nvfp4_host_refine_prefetch,
      "SM-capped Host-UVA deduplicated KV prefetch kernel for pipelined Stage-A || Stage-B overlap",
      pybind11::arg("host_kv16"),
      pybind11::arg("dedup_gpu_cache"),
      pybind11::arg("dedup_uniq_idx"),
      pybind11::arg("dedup_uniq_cnt"),
      pybind11::arg("slot_bytes"),
      pybind11::arg("prefetch_ctas") = 16,
      pybind11::arg("prefetch_smem") = 0);
}
