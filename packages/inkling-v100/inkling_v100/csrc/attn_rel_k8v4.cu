// SPDX-License-Identifier: Apache-2.0
// attn_rel_k8v4.cu - Zero-spill Volta (sm_70) K8V4 paged KV cache & relative-bias attention
// kernels (decode/verify HMMA.884, on-the-fly WMMA prefill, scatter-write, and DFly2 ctx attn)
// for Inkling-2-Mini global layers (L5, L11, L17, L23; HD=128, H_kv=2, G=3, H_q=6).
//
// In-block 16B-aligned K8V4 layout inside standard kv_cache [num_blocks, 2, page, H_kv=2, 100] uint8:
//   Total: 400 B/tok (1.28x KV capacity over 512 B/tok FP8 KV; 2.04x combined with ELR!).
//   Physical block `pg` (blk_bytes = 400 * page, always >= 256B-aligned for page % 16 == 0):
//     Region 0 (K8,      offset 0):              [page, H_kv, 128] uint8  (exact E4M3FN, 256B/tok)
//     Region 1 (V4,      offset 256 * page):     [page, H_kv, 64]  uint8  (packed INT4 [-7,7]+8, 128B/tok)
//     Region 2 (V_scale, offset 384 * page):     [page, H_kv, 4]   __half (per-group-32 FP16 scale, 16B/tok)
//
// Optional online H_32 Walsh-Hadamard smoothing on V (USE_H32=true):
//   - Applied in-register at scatter-write time to BOTH V4 and ExactVPool tiles.
//   - Zero H_32 butterflies in PV inner loops!
//   - Unrotated ONCE in attention epilogues: 1 shuffle (xor 2) in dec S==1, 3 shuffles in combine,
//     2 shuffles (xor 2, xor 8) in WMMA prefill!
//
// Optional Exact-FP8 Sinks + Recent Window pool (ExactVPool, ETILE=16 sub-tile granularity):
//   - Works with ALL supported block sizes (16, 32, 64, 128, 256).
//   - Race-free atomicCAS allocation across Zone 0 (sinks) and Zone 1 (recent).
//   - Verified on read via 64-bit K8[sub_tok0, h=0] signature (non-zero encoded) -> 100% safe under
//     APC, eviction, speculative rollback, RingAPC, and CPU KV offload.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int HD = 128;
constexpr int HALF_B = 100;
constexpr int TILE = 32;
constexpr int ETILE = 16;     // ExactVPool sub-tile granularity (supports page = 16, 32, 64, 128, 256)
constexpr int G_INK = 3;
constexpr int HQ_INK = 6;
constexpr int HKV_INK = 2;
constexpr int D_REL = 16;
constexpr int E_REL_GLOB = 1024;
constexpr int QS = HD + 8;    // 136 halfs (272B)
constexpr int PS = TILE + 8;  // 40 halfs (80B)
constexpr int LDK = HD + 8;   // 136 halfs (272B)
constexpr int TBS = 256;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
constexpr float INV_SQRT32 = 0.17677669529663687f;

// ---- Volta sm_70 primitives ----
__device__ __forceinline__ void mma_rc(float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_rr(float* d, unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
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
  __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<unsigned*>(&r);
}

__device__ __forceinline__ float ex2_fast(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm_fast(float x) { return 1.0f / (1.0f + ex2_fast(-x * LOG2E)); }

__device__ __forceinline__ float2 ld_h2_as_f2(const __half* p, bool aligned4) {
  if (aligned4) {
    unsigned u;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(u) : "l"(p));
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
  }
  return make_float2(__half2float(p[0]), __half2float(p[1]));
}

// Exact bit-unpack of 4 E4M3FN bytes -> two fp16x2 (each = E4M3 * 2^-8).
__device__ __forceinline__ void e4m3x4(unsigned w, unsigned& lo, unsigned& hi) {
  const unsigned x0 = __byte_perm(w, 0u, 0x1404);
  const unsigned x1 = __byte_perm(w, 0u, 0x3424);
  lo = (x0 & 0x80008000u) | ((x0 >> 1) & 0x3F803F80u);
  hi = (x1 & 0x80008000u) | ((x1 >> 1) & 0x3F803F80u);
}

// Exact bit-unpack of 4 E4M3FN bytes -> two fp16x2 at TRUE scale 1.0.
__device__ __forceinline__ void e4m3x4_unit(unsigned w, unsigned& lo, unsigned& hi) {
  constexpr unsigned H256 = 0x5C005C00u;
  e4m3x4(w, lo, hi);
  lo = hmul2u(lo, H256);
  hi = hmul2u(hi, H256);
}

// Unpack 8 packed INT4 codes from `w32` (byte0=u0|(u2<<4), byte1=u1|(u3<<4), byte2=u4|(u6<<4), byte3=u5|(u7<<4))
// into four fp16x2 at TRUE scale: (u - 8) * sc_h2.
__device__ __forceinline__ void i4x8_to_h2(unsigned w32, __half2 sc_h2,
                                           unsigned& b0, unsigned& b1, unsigned& b2, unsigned& b3) {
  constexpr unsigned MAGIC = 0x64006400u;
  constexpr unsigned NEG1032 = 0xE408E408u;
  const __half2 m1032 = *reinterpret_cast<const __half2*>(&NEG1032);
  const unsigned x0 = __byte_perm(w32, 0u, 0x4140);
  const unsigned x1 = __byte_perm(w32, 0u, 0x4342);
  auto dec = [&](unsigned bits) -> unsigned {
    const unsigned r = (bits & 0x000F000Fu) | MAGIC;
    const __half2 h = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&r), m1032), sc_h2);
    return *reinterpret_cast<const unsigned*>(&h);
  };
  b0 = dec(x0);
  b1 = dec(x0 >> 4);
  b2 = dec(x1);
  b3 = dec(x1 >> 4);
}

// Exact IEEE-754 RNE FP32 -> uint8 E4M3FN (saturating +-448.0), bit-identical to attn_rel_gla.cu.
__device__ __forceinline__ uint8_t f32_to_e4m3_u8(float x) {
  const uint32_t bits = __float_as_uint(x);
  const uint32_t sign = (bits >> 24) & 0x80u;
  const uint32_t abs_bits = bits & 0x7FFFFFFFu;
  if (abs_bits > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
  const uint32_t clamped = abs_bits < 0x43E00000u ? abs_bits : 0x43E00000u;
  const int32_t exp = static_cast<int32_t>(clamped >> 23);
  uint32_t code;
  if (exp >= 121) {
    const uint32_t mant = clamped & 0x007FFFFFu;
    const uint32_t norm_e = static_cast<uint32_t>(exp - 120);
    const uint32_t norm_round = ((mant >> 20) & 1u) + 0x7FFFFu;
    const uint32_t norm_rounded = (norm_e << 23) + mant + norm_round;
    code = norm_rounded >> 20;
    if (code > 0x7Eu) code = 0x7Eu;
  } else if (abs_bits < 0x3A800000u) {
    code = 0u;
  } else {
    const float abs_x = __uint_as_float(clamped);
    const float scaled = abs_x * 512.0f;
    code = __float_as_uint(scaled + 8388608.0f) - 0x4B000000u;
  }
  return static_cast<uint8_t>(sign | code);
}

// 5-stage UNNORMALIZED H_32 butterfly across 8 consecutive lanes (4 floats/lane -> 32-block).
__device__ __forceinline__ void h32_8lanes_4f_unnorm(float& a0, float& a1, float& a2, float& a3, int lane) {
  { float t0 = a0 + a1, t1 = a0 - a1, t2 = a2 + a3, t3 = a2 - a3; a0 = t0; a1 = t1; a2 = t2; a3 = t3; }
  { float t0 = a0 + a2, t2 = a0 - a2, t1 = a1 + a3, t3 = a1 - a3; a0 = t0; a1 = t1; a2 = t2; a3 = t3; }
  const bool hi1 = (lane & 1) != 0;
  const bool hi2 = (lane & 2) != 0;
  const bool hi4 = (lane & 4) != 0;
  auto step = [](float& v, int m, bool hi) {
    const float p = __shfl_xor_sync(0xffffffffu, v, m);
    v = hi ? (p - v) : (v + p);
  };
  step(a0, 1, hi1); step(a1, 1, hi1); step(a2, 1, hi1); step(a3, 1, hi1);
  step(a0, 2, hi2); step(a1, 2, hi2); step(a2, 2, hi2); step(a3, 2, hi2);
  step(a0, 4, hi4); step(a1, 4, hi4); step(a2, 4, hi4); step(a3, 4, hi4);
}

// 5-stage UNNORMALIZED H_32 butterfly on single-warp HD=128 MMA accumulators o[4][8] for sub-row `sr`.
// Only ONE warp shuffle (xor 2) across the entire 32-block!
__device__ __forceinline__ void h32_16f_2lanes_unnorm(float o[4][8], int sr, int lane) {
  const int b = 2 * sr;
  float f[16] = {
      o[0][b],     o[0][b + 1], o[1][b],     o[1][b + 1],
      o[2][b],     o[2][b + 1], o[3][b],     o[3][b + 1],
      o[0][b + 4], o[0][b + 5], o[1][b + 4], o[1][b + 5],
      o[2][b + 4], o[2][b + 5], o[3][b + 4], o[3][b + 5],
  };
  const bool hi2 = (lane & 2) != 0;
  // Stage 1 (stride 1)
#pragma unroll
  for (int e = 0; e < 16; e += 2) { float a = f[e], c = f[e + 1]; f[e] = a + c; f[e + 1] = a - c; }
  // Stage 2 (stride 2): xor 2
#pragma unroll
  for (int e = 0; e < 16; e++) {
    const float p = __shfl_xor_sync(0xffffffffu, f[e], 2);
    f[e] = hi2 ? (p - f[e]) : (f[e] + p);
  }
  // Stage 3 (stride 4)
#pragma unroll
  for (int g = 0; g < 16; g += 4) {
    float a0 = f[g], b0 = f[g + 2], a1 = f[g + 1], b1 = f[g + 3];
    f[g] = a0 + b0; f[g + 2] = a0 - b0; f[g + 1] = a1 + b1; f[g + 3] = a1 - b1;
  }
  // Stage 4 (stride 8)
#pragma unroll
  for (int g = 0; g < 16; g += 8) {
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float a = f[g + e], c = f[g + e + 4];
      f[g + e] = a + c; f[g + e + 4] = a - c;
    }
  }
  // Stage 5 (stride 16)
#pragma unroll
  for (int e = 0; e < 8; e++) {
    float a = f[e], c = f[e + 8];
    f[e] = a + c; f[e + 8] = a - c;
  }
  o[0][b] = f[0];     o[0][b + 1] = f[1];  o[1][b] = f[2];     o[1][b + 1] = f[3];
  o[2][b] = f[4];     o[2][b + 1] = f[5];  o[3][b] = f[6];     o[3][b + 1] = f[7];
  o[0][b + 4] = f[8]; o[0][b + 5] = f[9];  o[1][b + 4] = f[10]; o[1][b + 5] = f[11];
  o[2][b + 4] = f[12]; o[2][b + 5] = f[13]; o[3][b + 4] = f[14]; o[3][b + 5] = f[15];
}

template <int M_WARPS, int T_WARPS>
__device__ __forceinline__ void bar_tw_sync(int tw) {
  if constexpr (M_WARPS > 1) {
    if constexpr (T_WARPS == 1) __syncthreads();
    else {
      if (tw == 0) asm volatile("bar.sync 1, %0;" ::"r"(32 * M_WARPS) : "memory");
      else asm volatile("bar.sync 2, %0;" ::"r"(32 * M_WARPS) : "memory");
    }
  } else {
    __syncwarp();
  }
}

// ============================================================================
// Op 1: k8v4_scatter_write (1 CTA = 128 threads = 4 warps per token: K0, K1, V0, V1)
// ============================================================================
template <bool USE_H32, bool USE_EXACT_POOL>
__global__ void __launch_bounds__(128)
k_ink_k8v4_scatter_write(
    const __half* __restrict__ k_in,     // [T, H_kv=2, 128] contiguous fp16
    const __half* __restrict__ v_in,     // [T, H_kv=2, 128] contiguous fp16
    uint8_t* __restrict__ kv_base,       // [num_blocks, 2, page, 2, 100] uint8
    const int64_t* __restrict__ kv_slots,
    const int64_t* __restrict__ positions,
    const int* __restrict__ token_seq_lens,
    int* __restrict__ exact_map,
    int* __restrict__ exact_owner,
    uint64_t* __restrict__ exact_sig,
    uint8_t* __restrict__ exact_v,
    int* __restrict__ exact_cursors,
    int64_t blk_stride,
    int64_t max_slots,
    int page,
    int sinks,
    int recent,
    int n_sink_slots,
    int n_rec_slots) {
  __shared__ uint64_t s_k0_sig;
  __shared__ int s_eslot;

  const int t = (int)blockIdx.x;
  const int warp = threadIdx.x >> 5;   // 0=K0, 1=K1, 2=V0, 3=V1
  const int lane = threadIdx.x & 31;
  const int64_t slot = kv_slots[t];
  const bool valid = (slot >= 0 && slot < max_slots);
  const int64_t blk = valid ? (slot / page) : 0;
  const int64_t off = valid ? (slot - blk * page) : 0;
  uint8_t* blk_ptr = kv_base + blk * blk_stride;

  if (warp < 2 && valid) {
    // K head `warp`: exact E4M3FN -> Region 0 [page, 2, 128]
    const int h = warp;
    const __half* src = k_in + ((int64_t)t * HKV_INK + h) * HD + lane * 4;
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(src));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(src + 2));
    const uint32_t w0 = (uint32_t)f32_to_e4m3_u8(f01.x) | ((uint32_t)f32_to_e4m3_u8(f01.y) << 8) |
                        ((uint32_t)f32_to_e4m3_u8(f23.x) << 16) | ((uint32_t)f32_to_e4m3_u8(f23.y) << 24);
    uint8_t* dst = blk_ptr + (off * HKV_INK + h) * HD + lane * 4;
    *reinterpret_cast<uint32_t*>(dst) = w0;
    if constexpr (USE_EXACT_POOL) {
      if (h == 0) {
        const uint32_t w1 = __shfl_sync(0xffffffffu, w0, 1);
        if (lane == 0) s_k0_sig = encode_sig(((uint64_t)w1 << 32) | (uint64_t)w0);
      }
    }
  }

  if constexpr (USE_EXACT_POOL) {
    __syncthreads();
    if (warp == 2 && lane == 0) {
      int eslot = -1;
      if (valid) {
        const int pos = (positions != nullptr) ? (int)positions[t] : 0;
        const int sub_per_blk = page >> 4;   // ETILE = 16
        const int sub_id = (int)blk * sub_per_blk + (int)(off >> 4);
        const bool is_sink = (sinks > 0) && (pos >= 0) && (pos < sinks);
        bool is_rec = false;
        if (!is_sink && recent > 0 && pos >= 0) {
          if (token_seq_lens == nullptr) {
            is_rec = true;
          } else {
            const int sl = token_seq_lens[t];
            const int rec_start = max(0, (sl - recent) & ~15);
            is_rec = (pos >= rec_start);
          }
        }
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
            if ((off & 15) == 0 && eslot >= 0) {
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
      s_eslot = eslot;
    }
    __syncthreads();
  }

  if (warp >= 2 && valid) {
    // V head `warp - 2`: optional H_32 + INT4-g32-FP16 -> Regions 1 & 2 (+ optional ExactVPool)
    const int h = warp - 2;
    const __half* src = v_in + ((int64_t)t * HKV_INK + h) * HD + lane * 4;
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(src));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(src + 2));
    float a0 = f01.x, a1 = f01.y, a2 = f23.x, a3 = f23.y;

    if constexpr (USE_H32) {
      h32_8lanes_4f_unnorm(a0, a1, a2, a3, lane);
      a0 *= INV_SQRT32; a1 *= INV_SQRT32; a2 *= INV_SQRT32; a3 *= INV_SQRT32;
    }

    // Group-32 amax across 8 consecutive lanes (lane & 7 == 0..7)
    float am = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));

    const __half sc_h = __float2half_rn(am * (1.0f / 7.0f));
    const float sc_f = __half2float(sc_h);
    const float inv_sc = (sc_f > 0.f) ? (1.0f / sc_f) : 0.f;

    const unsigned u0 = (unsigned)((int)fminf(7.f, fmaxf(-7.f, rintf(a0 * inv_sc))) + 8);
    const unsigned u1 = (unsigned)((int)fminf(7.f, fmaxf(-7.f, rintf(a1 * inv_sc))) + 8);
    const unsigned u2 = (unsigned)((int)fminf(7.f, fmaxf(-7.f, rintf(a2 * inv_sc))) + 8);
    const unsigned u3 = (unsigned)((int)fminf(7.f, fmaxf(-7.f, rintf(a3 * inv_sc))) + 8);
    const uint16_t packed = (uint16_t)((u0 | (u2 << 4)) | ((u1 | (u3 << 4)) << 8));

    uint8_t* v4_dst = blk_ptr + (int64_t)page * HKV_INK * HD + (off * HKV_INK + h) * (HD / 2) + lane * 2;
    *reinterpret_cast<uint16_t*>(v4_dst) = packed;

    if ((lane & 7) == 0) {
      __half* vs_dst = reinterpret_cast<__half*>(
          blk_ptr + (int64_t)page * HKV_INK * (HD + HD / 2) + (off * HKV_INK + h) * 8);
      vs_dst[lane >> 3] = sc_h;
    }

    if constexpr (USE_EXACT_POOL) {
      const int eslot = s_eslot;
      if (eslot >= 0) {
        const uint32_t ew = (uint32_t)f32_to_e4m3_u8(a0) | ((uint32_t)f32_to_e4m3_u8(a1) << 8) |
                            ((uint32_t)f32_to_e4m3_u8(a2) << 16) | ((uint32_t)f32_to_e4m3_u8(a3) << 24);
        uint8_t* ev_dst = exact_v + (((int64_t)eslot * ETILE + (off & 15)) * HKV_INK + h) * HD + lane * 4;
        *reinterpret_cast<uint32_t*>(ev_dst) = ew;
      }
    }
  }
}

// ============================================================================
// Op 2: attn_rel_k8v4_dec (+ combine) - Zero-spill Volta HMMA.884 Decode/Verify
// ============================================================================
template <int M_WARPS, int T_WARPS>
struct DecSM {
  static constexpr int NT = 32 * M_WARPS * T_WARPS;
  static constexpr int R_CTA = 8 * M_WARPS;
  static constexpr int TB_OFF = 0;
  static constexpr int TB_BYTES = TBS * (int)sizeof(int);
  static constexpr int RP_OFF = TB_BYTES;
  static constexpr int RP_BYTES = ((R_CTA * (int)sizeof(const __half*) + 15) & ~15);
  static constexpr int Q_OFF = RP_OFF + RP_BYTES;
  static constexpr int Q_BYTES = R_CTA * QS * (int)sizeof(__half);
  static constexpr int P_OFF = (Q_OFF + Q_BYTES + 15) & ~15;
  static constexpr int P_BYTES = M_WARPS * T_WARPS * 8 * PS * (int)sizeof(__half);
  static constexpr int MAIN_END = (P_OFF + P_BYTES + 15) & ~15;
  static constexpr int O_BYTES = (T_WARPS > 1) ? (M_WARPS * T_WARPS * 8 * HD * (int)sizeof(float)) : 0;
  static constexpr int ML_OFF = (MAIN_END > O_BYTES ? MAIN_END : O_BYTES);
  static constexpr int ML_BYTES = (T_WARPS > 1) ? (M_WARPS * T_WARPS * 8 * 2 * (int)sizeof(float)) : 0;
  static constexpr int RS_OFF = ML_OFF + ML_BYTES;
  static constexpr int RS_BYTES = (T_WARPS > 1) ? (M_WARPS * 8 * 2 * (int)sizeof(float)) : 0;
  static constexpr int TOTAL = ((RS_OFF + RS_BYTES + 15) & ~15);
};

template <int M_WARPS, int T_WARPS>
__device__ __forceinline__ void write_empty_split(
    float2* __restrict__ ml_part, int num_splits, int s, int H_q, int G, int h,
    int q_start, int first_row, int eff_nr, int tid) {
  constexpr int NT = 32 * M_WARPS * T_WARPS;
  constexpr int R_CTA = 8 * M_WARPS;
  for (int r = tid; r < R_CTA; r += NT) {
    const int gr = first_row + r;
    if (gr < eff_nr) {
      const int tok = gr / G;
      const int head = h * G + (gr % G);
      const int token = q_start + tok;
      const size_t slot = ((size_t)token * H_q + head) * (size_t)num_splits + (size_t)s;
      __stcg(ml_part + slot, make_float2(-INFINITY, 0.f));
    }
  }
}

template <int M_WARPS, int T_WARPS, bool USE_H32, bool USE_EXACT_POOL>
__global__ void __launch_bounds__(32 * M_WARPS * T_WARPS)
k_rel_k8v4_dec(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ kv_base, int64_t blk_stride,
    const int* __restrict__ exact_map,
    const uint64_t* __restrict__ exact_sig,
    const uint8_t* __restrict__ exact_v,
    const __half* __restrict__ rel_logits,
    const __half* __restrict__ gate,
    const __half* __restrict__ sinks,
    __half* __restrict__ out,
    float* __restrict__ o_part,
    float2* __restrict__ ml_part,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    const int* __restrict__ cu_seqlens_q,
    int E, int E_pad, int page, int page_shift, int max_blocks,
    int num_actual_tokens, int num_splits,
    int64_t stride_q_t, int64_t stride_q_h,
    int64_t stride_rel_t, int64_t stride_rel_h,
    int64_t stride_bt, int64_t stride_gate, int64_t stride_sink,
    float sl2, float vsc_final, bool rel_aligned4, bool gate_aligned4, bool q_aligned16) {
  using L_ = DecSM<M_WARPS, T_WARPS>;
  constexpr int NT = L_::NT;
  constexpr int R_CTA = L_::R_CTA;
  extern __shared__ __align__(16) uint8_t sm[];

  int* Ts = reinterpret_cast<int*>(sm + L_::TB_OFF);
  const __half** RelPtrs = reinterpret_cast<const __half**>(sm + L_::RP_OFF);
  __half* Qs = reinterpret_cast<__half*>(sm + L_::Q_OFF);
  __half* Ps = reinterpret_cast<__half*>(sm + L_::P_OFF);

  const int s = blockIdx.x;
  const int h = blockIdx.y % HKV_INK;
  const int m_tile = blockIdx.y / HKV_INK;
  const int b = blockIdx.z;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int mw = warp / T_WARPS;
  const int tw = warp % T_WARPS;

  const int q_start = cu_seqlens_q[b];
  const int q_end = cu_seqlens_q[b + 1];
  const int q_len = q_end - q_start;
  const int eff_q_len = max(0, min(q_len, num_actual_tokens - q_start));
  const int eff_nr = eff_q_len * G_INK;
  const int first_row = m_tile * R_CTA;
  if (first_row >= eff_nr) return;

  const int seqlen_k = cache_seqlens[b];
  const int past = seqlen_k - q_len;
  const int last_row = min(first_row + R_CTA, eff_nr) - 1;
  const int last_tok = last_row / G_INK;
  const int pos_hi = past + last_tok;

  const int k_hi = min(pos_hi + 1, seqlen_k);
  const int T_tiles = max((k_hi + TILE - 1) / TILE, 0);

  if (T_tiles <= 0) {
    if (num_splits == 1) {
      for (int i = tid; i < R_CTA * (HD / 2); i += NT) {
        const int r = i / (HD / 2);
        const int gr = first_row + r;
        if (gr < eff_nr) {
          const int tok = gr / G_INK;
          const int head = h * G_INK + (gr % G_INK);
          const int token = q_start + tok;
          reinterpret_cast<__half2*>(out + ((size_t)token * HQ_INK + head) * HD)[i % (HD / 2)] =
              __floats2half2_rn(0.f, 0.f);
        }
      }
    } else {
      write_empty_split<M_WARPS, T_WARPS>(ml_part, num_splits, s, HQ_INK, G_INK, h, q_start, first_row, eff_nr, tid);
    }
    return;
  }

  const int Sb = max(1, min(num_splits, T_tiles));
  if (s >= Sb) {
    write_empty_split<M_WARPS, T_WARPS>(ml_part, num_splits, s, HQ_INK, G_INK, h, q_start, first_row, eff_nr, tid);
    return;
  }

  const int t_start = (int)((long long)T_tiles * s / Sb);
  const int t_end = (int)((long long)T_tiles * (s + 1) / Sb);

  const int* tb = block_table + (size_t)b * (size_t)stride_bt;
  for (int i = tid; i < min(max_blocks, TBS); i += NT) Ts[i] = tb[i];
  for (int r = tid; r < R_CTA; r += NT) {
    const int gr = first_row + r;
    if (gr < eff_nr) {
      const int tok = gr / G_INK;
      const int head = h * G_INK + (gr % G_INK);
      const int token = q_start + tok;
      RelPtrs[r] = rel_logits + (size_t)token * (size_t)stride_rel_t + (size_t)head * (size_t)stride_rel_h;
    } else {
      RelPtrs[r] = rel_logits;
    }
  }
  for (int i = tid; i < R_CTA * (HD / 8); i += NT) {
    const int r = i / (HD / 8);
    const int c = (i % (HD / 8)) * 8;
    const int gr = first_row + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (gr < eff_nr) {
      const int tok = gr / G_INK;
      const int head = h * G_INK + (gr % G_INK);
      const int token = q_start + tok;
      const __half* qp_src = q + (size_t)token * (size_t)stride_q_t + (size_t)head * (size_t)stride_q_h + c;
      if (q_aligned16) v = ldg16(qp_src);
      else {
        __half tmp[8];
#pragma unroll
        for (int u = 0; u < 8; u++) tmp[u] = qp_src[u];
        v = *reinterpret_cast<const uint4*>(tmp);
      }
    }
    *reinterpret_cast<uint4*>(Qs + r * QS + c) = v;
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int hi = (lane >> 4) & 1;
  const int l3 = lane & 3;
  const int arow = l3 + 4 * hi;
  const int r0 = (lane & 1) + 4 * hi;
  const int c0 = lane & 2;
  const int ktok = 8 * qp + arow;
  const int vdim = 32 * qp + 16 * hi;

  const int lrA = mw * 8 + r0;
  const int lrB = lrA + 2;
  const int grA = first_row + lrA;
  const int grB = first_row + lrB;
  const bool validA = grA < eff_nr;
  const bool validB = grB < eff_nr;

  int posA = -1, posB = -1, rel_baseA = 0, rel_baseB = 0;
  if (validA) {
    const int tokA = grA / G_INK;
    posA = past + tokA;
    const int tile_endA = min(((tokA / 128) + 1) * 128, q_len);
    rel_baseA = ((past + tile_endA + 127) / 128) * 128 - E_pad;
  }
  if (validB) {
    const int tokB = grB / G_INK;
    posB = past + tokB;
    const int tile_endB = min(((tokB / 128) + 1) * 128, q_len);
    rel_baseB = ((past + tile_endB + 127) / 128) * 128 - E_pad;
  }

  const __half* qrow = Qs + (mw * 8 + arow) * QS;
  __half* Pw = Ps + warp * 8 * PS;
  const int pmask = page - 1;
  const int sub_per_blk = page >> 4;
  const int64_t r1_off = (int64_t)page * HKV_INK * HD;
  const int64_t r2_off = (int64_t)page * HKV_INK * (HD + HD / 2);
  constexpr int64_t k_tok_st = HKV_INK * HD;         // 256
  constexpr int64_t v4_tok_st = HKV_INK * (HD / 2);  // 128
  constexpr int64_t vs_tok_st = HKV_INK * 8;         // 16

  auto get_pg = [&](int pi) -> int64_t { return (int64_t)(pi < TBS ? Ts[pi] : tb[pi]); };

  auto check_exact_sub = [&](int64_t pg, int s_off) -> int {
    if constexpr (!USE_EXACT_POOL) return -1;
    const int sub_id = (int)pg * sub_per_blk + (s_off >> 4);
    const int cand = exact_map[sub_id];
    if (cand >= 0) {
      const uint8_t* k0_ptr = kv_base + pg * blk_stride + (int64_t)(s_off & ~15) * k_tok_st;
      const uint64_t es = exact_sig[cand];
      if (es != 0ULL && es == encode_sig(ldg64(k0_ptr))) return cand;
    }
    return -1;
  };

  uint4 kr[8];
  uint4 vr[8];
  unsigned short vs[8];
  bool exact0 = false, exact1 = false;

  auto ldk = [&](int t) {
    const int tok0 = t * TILE;
    if (page_shift >= 4 && tok0 + 31 < seqlen_k) {
      const int pi0 = tok0 >> page_shift;
      const int s0 = tok0 & pmask;
      const int pi1 = (tok0 + 16) >> page_shift;
      const int s1 = (tok0 + 16) & pmask;
      const int64_t pg = (ktok < 16) ? get_pg(pi0) : get_pg(pi1);
      const int sl = (ktok < 16) ? (s0 + ktok) : (s1 + ktok - 16);
      const uint8_t* p = kv_base + pg * blk_stride + (int64_t)sl * k_tok_st + (int64_t)h * HD;
#pragma unroll
      for (int i = 0; i < 8; i++) kr[i] = ldg16(p + 16 * i);
    } else {
      const int k_idx = tok0 + ktok;
      if (k_idx < seqlen_k) {
        const int pi = (page_shift >= 0) ? (k_idx >> page_shift) : (k_idx / page);
        const int sl = (page_shift >= 0) ? (k_idx & pmask) : (k_idx - pi * page);
        const uint8_t* p = kv_base + get_pg(pi) * blk_stride + (int64_t)sl * k_tok_st + (int64_t)h * HD;
#pragma unroll
        for (int i = 0; i < 8; i++) kr[i] = ldg16(p + 16 * i);
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) kr[i] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto ldv_half = [&](int half_idx, int tok_base, bool& is_ex) {
    const int base_i = half_idx * 4;
    if (tok_base >= seqlen_k) {
      is_ex = false;
#pragma unroll
      for (int i = 0; i < 4; i++) { vr[base_i + i] = make_uint4(0u, 0u, 0u, 0u); vs[base_i + i] = 0; }
      return;
    }
    const int pi = (page_shift >= 0) ? (tok_base >> page_shift) : (tok_base / page);
    const int s0 = (page_shift >= 0) ? (tok_base & pmask) : (tok_base - pi * page);
    const int64_t pg = get_pg(pi);
    const int eslot = check_exact_sub(pg, s0);
    is_ex = (eslot >= 0);
    if (is_ex) {
      const uint8_t* ep = exact_v + ((int64_t)eslot * ETILE + l3) * k_tok_st + (int64_t)h * HD + vdim;
      if (tok_base + 15 < seqlen_k) {
#pragma unroll
        for (int i = 0; i < 4; i++) vr[base_i + i] = ldg16(ep + (int64_t)(4 * i) * k_tok_st);
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          vr[base_i + i] = (tok_base + l3 + 4 * i < seqlen_k)
                               ? ldg16(ep + (int64_t)(4 * i) * k_tok_st)
                               : make_uint4(0u, 0u, 0u, 0u);
        }
      }
    } else {
      const uint8_t* blk_ptr = kv_base + pg * blk_stride;
      const uint8_t* v4p = blk_ptr + r1_off + (int64_t)(s0 + l3) * v4_tok_st + (int64_t)h * (HD / 2) + (vdim >> 1);
      const uint8_t* vsp = blk_ptr + r2_off + (int64_t)(s0 + l3) * vs_tok_st + (int64_t)h * 8 + qp * 2;
      if (tok_base + 15 < seqlen_k) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint2 w = ldg8(v4p + (int64_t)(4 * i) * v4_tok_st);
          vr[base_i + i].x = w.x;
          vr[base_i + i].y = w.y;
          vs[base_i + i] = ldg2(vsp + (int64_t)(4 * i) * vs_tok_st);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          if (tok_base + l3 + 4 * i < seqlen_k) {
            const uint2 w = ldg8(v4p + (int64_t)(4 * i) * v4_tok_st);
            vr[base_i + i].x = w.x;
            vr[base_i + i].y = w.y;
            vs[base_i + i] = ldg2(vsp + (int64_t)(4 * i) * vs_tok_st);
          } else {
            vr[base_i + i].x = 0u; vr[base_i + i].y = 0u; vs[base_i + i] = 0;
          }
        }
      }
    }
  };

  auto ldv = [&](int t) {
    const int tok0 = t * TILE;
    ldv_half(0, tok0, exact0);
    ldv_half(1, tok0 + 16, exact1);
  };

  int t = t_start + tw;
  if (t < t_end) { ldk(t); ldv(t); }

  float o[4][8];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int e = 0; e < 8; e++) o[j][e] = 0.f;
  float m0 = -INFINITY, m2 = -INFINITY, l0 = 0.f, l2 = 0.f;

  for (; t < t_end; t += T_WARPS) {
    const int tok0 = t * TILE;
    const bool more = (t + T_WARPS) < t_end;

    // ---- QK (exact K8 E4M3FN) ----
    float sa[8], sb[8];
#pragma unroll
    for (int e = 0; e < 8; e++) { sa[e] = 0.f; sb[e] = 0.f; }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const unsigned w[4] = {kr[i].x, kr[i].y, kr[i].z, kr[i].w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint2 a = *reinterpret_cast<const uint2*>(qrow + 4 * (4 * i + j));
        unsigned b0, b1;
        e4m3x4(w[j], b0, b1);
        mma_rc((i & 1) ? sb : sa, a.x, a.y, b0, b1);
      }
    }
    if (more) ldk(t + T_WARPS);
#pragma unroll
    for (int e = 0; e < 8; e++) sa[e] += sb[e];

    // ---- Relative bias + causal mask ----
    const int cb = tok0 + 8 * qp + c0;
    {
      const int k_min_ext = posA - E + 1;
      if (!validA) {
        sa[0] = -INFINITY; sa[1] = -INFINITY; sa[4] = -INFINITY; sa[5] = -INFINITY;
      } else if (tok0 + 31 < k_min_ext && tok0 + 31 <= posA && tok0 + 31 < seqlen_k) {
        sa[0] *= sl2; sa[1] *= sl2; sa[4] *= sl2; sa[5] *= sl2;
      } else if (tok0 >= k_min_ext && tok0 + 31 <= posA && tok0 + 31 < seqlen_k) {
        const __half* rr = RelPtrs[lrA];
        const float2 b01 = ld_h2_as_f2(rr + (cb - rel_baseA), rel_aligned4);
        const float2 b45 = ld_h2_as_f2(rr + (cb + 4 - rel_baseA), rel_aligned4);
        sa[0] = fmaf(b01.x, LOG2E, sa[0] * sl2);
        sa[1] = fmaf(b01.y, LOG2E, sa[1] * sl2);
        sa[4] = fmaf(b45.x, LOG2E, sa[4] * sl2);
        sa[5] = fmaf(b45.y, LOG2E, sa[5] * sl2);
      } else {
        const __half* rr = RelPtrs[lrA];
        const int idxA[4] = {0, 1, 4, 5};
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int e = idxA[u];
          const int col = cb + (e & 1) + (e & 4);
          const int dist = posA - col;
          if (col < seqlen_k && dist >= 0) {
            float sv = sa[e] * sl2;
            if (dist < E) sv = fmaf(__half2float(rr[col - rel_baseA]), LOG2E, sv);
            sa[e] = sv;
          } else {
            sa[e] = -INFINITY;
          }
        }
      }
    }
    {
      const int k_min_ext = posB - E + 1;
      if (!validB) {
        sa[2] = -INFINITY; sa[3] = -INFINITY; sa[6] = -INFINITY; sa[7] = -INFINITY;
      } else if (tok0 + 31 < k_min_ext && tok0 + 31 <= posB && tok0 + 31 < seqlen_k) {
        sa[2] *= sl2; sa[3] *= sl2; sa[6] *= sl2; sa[7] *= sl2;
      } else if (tok0 >= k_min_ext && tok0 + 31 <= posB && tok0 + 31 < seqlen_k) {
        const __half* rr = RelPtrs[lrB];
        const float2 b01 = ld_h2_as_f2(rr + (cb - rel_baseB), rel_aligned4);
        const float2 b45 = ld_h2_as_f2(rr + (cb + 4 - rel_baseB), rel_aligned4);
        sa[2] = fmaf(b01.x, LOG2E, sa[2] * sl2);
        sa[3] = fmaf(b01.y, LOG2E, sa[3] * sl2);
        sa[6] = fmaf(b45.x, LOG2E, sa[6] * sl2);
        sa[7] = fmaf(b45.y, LOG2E, sa[7] * sl2);
      } else {
        const __half* rr = RelPtrs[lrB];
        const int idxB[4] = {2, 3, 6, 7};
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int e = idxB[u];
          const int col = cb + (e & 1) + (e & 4);
          const int dist = posB - col;
          if (col < seqlen_k && dist >= 0) {
            float sv = sa[e] * sl2;
            if (dist < E) sv = fmaf(__half2float(rr[col - rel_baseB]), LOG2E, sv);
            sa[e] = sv;
          } else {
            sa[e] = -INFINITY;
          }
        }
      }
    }

    // ---- Online Softmax ----
    float x0 = fmaxf(fmaxf(sa[0], sa[1]), fmaxf(sa[4], sa[5]));
    float x2 = fmaxf(fmaxf(sa[2], sa[3]), fmaxf(sa[6], sa[7]));
#pragma unroll
    for (int d = 2; d <= 8; d <<= 1) {
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, d));
      x2 = fmaxf(x2, __shfl_xor_sync(0xffffffffu, x2, d));
    }
    const float n0 = fmaxf(m0, x0), n2 = fmaxf(m2, x2);
    const float a0 = (m0 == -INFINITY) ? 0.f : ex2_fast(m0 - n0);
    const float a2 = (m2 == -INFINITY) ? 0.f : ex2_fast(m2 - n2);
    const float z0 = (n0 == -INFINITY) ? 0.f : n0;
    const float z2 = (n2 == -INFINITY) ? 0.f : n2;
#pragma unroll
    for (int e = 0; e < 8; e++) sa[e] = ex2_fast(sa[e] - ((e & 2) ? z2 : z0));
    l0 = l0 * a0 + (sa[0] + sa[1]) + (sa[4] + sa[5]);
    l2 = l2 * a2 + (sa[2] + sa[3]) + (sa[6] + sa[7]);
    m0 = n0; m2 = n2;

#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) o[j][e] *= (e & 2) ? a2 : a0;

    const int pc = 8 * qp + c0;
    *reinterpret_cast<__half2*>(Pw + r0 * PS + pc) = __floats2half2_rn(sa[0], sa[1]);
    *reinterpret_cast<__half2*>(Pw + r0 * PS + pc + 4) = __floats2half2_rn(sa[4], sa[5]);
    *reinterpret_cast<__half2*>(Pw + (r0 + 2) * PS + pc) = __floats2half2_rn(sa[2], sa[3]);
    *reinterpret_cast<__half2*>(Pw + (r0 + 2) * PS + pc + 4) = __floats2half2_rn(sa[6], sa[7]);
    __syncwarp();

    // ---- PV: two 16-token sub-tiles (ExactVPool FP8 or V4+FP16 scale) ----
    auto pv_half = [&](int base_i, bool is_ex) {
      if (is_ex) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint2 a = *reinterpret_cast<const uint2*>(Pw + arow * PS + 4 * (base_i + i));
          const unsigned w[4] = {vr[base_i + i].x, vr[base_i + i].y, vr[base_i + i].z, vr[base_i + i].w};
#pragma unroll
          for (int j = 0; j < 4; j++) {
            unsigned b0, b1;
            e4m3x4_unit(w[j], b0, b1);
            mma_rr(o[j], a.x, a.y, b0, b1);
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint2 a = *reinterpret_cast<const uint2*>(Pw + arow * PS + 4 * (base_i + i));
          const __half2 sc_h2 = __half2half2(__ushort_as_half(vs[base_i + i]));
          unsigned b0, b1, b2, b3;
          i4x8_to_h2(vr[base_i + i].x, sc_h2, b0, b1, b2, b3);
          mma_rr(o[0], a.x, a.y, b0, b1);
          mma_rr(o[1], a.x, a.y, b2, b3);
          i4x8_to_h2(vr[base_i + i].y, sc_h2, b0, b1, b2, b3);
          mma_rr(o[2], a.x, a.y, b0, b1);
          mma_rr(o[3], a.x, a.y, b2, b3);
        }
      }
    };
    pv_half(0, exact0);
    pv_half(4, exact1);
    if (more) ldv(t + T_WARPS);
    bar_tw_sync<M_WARPS, T_WARPS>(tw);
  }

#pragma unroll
  for (int d = 2; d <= 8; d <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, d);
    l2 += __shfl_xor_sync(0xffffffffu, l2, d);
  }

  // ---- Epilogue ----
  if constexpr (T_WARPS == 1) {
    if (num_splits == 1) {
      float rs0 = 0.f, rs2 = 0.f;
      if (validA && l0 > 0.f) {
        const int tokA = grA / G_INK, headA = h * G_INK + (grA % G_INK), tokenA = q_start + tokA;
        const float lse_e = (m0 + log2f(l0)) * LN2;
        const float sink_v = __half2float(sinks[(size_t)tokenA * (size_t)stride_sink + headA]);
        rs0 = (vsc_final / l0) * sigmoid_f32(lse_e - sink_v);
      }
      if (validB && l2 > 0.f) {
        const int tokB = grB / G_INK, headB = h * G_INK + (grB % G_INK), tokenB = q_start + tokB;
        const float lse_e = (m2 + log2f(l2)) * LN2;
        const float sink_v = __half2float(sinks[(size_t)tokenB * (size_t)stride_sink + headB]);
        rs2 = (vsc_final / l2) * sigmoid_f32(lse_e - sink_v);
      }
#pragma unroll
      for (int sr = 0; sr < 2; sr++) {
        if constexpr (USE_H32) {
          h32_16f_2lanes_unnorm(o, sr, lane);
        }
        const int gr = sr ? grB : grA;
        if (gr < eff_nr) {
          const float rsc = sr ? rs2 : rs0;
          const int tok = gr / G_INK, head = h * G_INK + (gr % G_INK), token = q_start + tok;
          const __half* gp = gate + (size_t)token * (size_t)stride_gate + (size_t)head * HD;
          __half* ob = out + ((size_t)token * HQ_INK + head) * HD;
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int dlo = 32 * qp + 4 * j + c0;
            const float2 g_lo = ld_h2_as_f2(gp + dlo, gate_aligned4);
            const float2 g_hi = ld_h2_as_f2(gp + dlo + 16, gate_aligned4);
            *reinterpret_cast<__half2*>(ob + dlo) = __floats2half2_rn(
                o[j][2 * sr] * rsc * sigmoid_f32(g_lo.x), o[j][2 * sr + 1] * rsc * sigmoid_f32(g_lo.y));
            *reinterpret_cast<__half2*>(ob + dlo + 16) = __floats2half2_rn(
                o[j][4 + 2 * sr] * rsc * sigmoid_f32(g_hi.x), o[j][5 + 2 * sr] * rsc * sigmoid_f32(g_hi.y));
          }
        }
      }
    } else {
#pragma unroll
      for (int sr = 0; sr < 2; sr++) {
        const int gr = sr ? grB : grA;
        if (gr < eff_nr) {
          const int tok = gr / G_INK, head = h * G_INK + (gr % G_INK), token = q_start + tok;
          const size_t slot = ((size_t)token * HQ_INK + head) * (size_t)num_splits + (size_t)s;
          float* pob = o_part + slot * HD;
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int dlo = 32 * qp + 4 * j + c0;
            __stcg(reinterpret_cast<float2*>(pob + dlo), make_float2(o[j][2 * sr], o[j][2 * sr + 1]));
            __stcg(reinterpret_cast<float2*>(pob + dlo + 16), make_float2(o[j][4 + 2 * sr], o[j][5 + 2 * sr]));
          }
          if ((lane & 14) == 0) {
            __stcg(ml_part + slot, make_float2(sr ? m2 : m0, sr ? l2 : l0));
          }
        }
      }
    }
  } else {
    float* Os = reinterpret_cast<float*>(sm);
    float* MLs = reinterpret_cast<float*>(sm + L_::ML_OFF);
    float* RSs = reinterpret_cast<float*>(sm + L_::RS_OFF);
    __syncthreads();
    if ((lane & 14) == 0) {
      const int ml_base = (mw * T_WARPS + tw) * 16;
      MLs[ml_base + 2 * r0] = m0; MLs[ml_base + 2 * r0 + 1] = l0;
      MLs[ml_base + 2 * (r0 + 2)] = m2; MLs[ml_base + 2 * (r0 + 2) + 1] = l2;
    }
    __syncthreads();
    float M0 = -INFINITY, M2 = -INFINITY;
#pragma unroll
    for (int k = 0; k < T_WARPS; k++) {
      M0 = fmaxf(M0, MLs[(mw * T_WARPS + k) * 16 + 2 * r0]);
      M2 = fmaxf(M2, MLs[(mw * T_WARPS + k) * 16 + 2 * (r0 + 2)]);
    }
    const float f0 = (m0 == -INFINITY) ? 0.f : ex2_fast(m0 - M0);
    const float f2 = (m2 == -INFINITY) ? 0.f : ex2_fast(m2 - M2);
    float* Op = Os + (size_t)(mw * T_WARPS + tw) * 8 * HD;
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int sr = 0; sr < 2; sr++) {
        const int local_r = r0 + 2 * sr;
        const float f = sr ? f2 : f0;
        const int dlo = 32 * qp + 4 * j + c0;
        *reinterpret_cast<float2*>(Op + local_r * HD + dlo) = make_float2(o[j][2 * sr] * f, o[j][2 * sr + 1] * f);
        *reinterpret_cast<float2*>(Op + local_r * HD + dlo + 16) = make_float2(o[j][4 + 2 * sr] * f, o[j][5 + 2 * sr] * f);
      }
    for (int r = tid; r < R_CTA; r += NT) {
      const int rm = r >> 3, lr = r & 7;
      float M = -INFINITY, Lt = 0.f;
#pragma unroll
      for (int k = 0; k < T_WARPS; k++) M = fmaxf(M, MLs[(rm * T_WARPS + k) * 16 + 2 * lr]);
#pragma unroll
      for (int k = 0; k < T_WARPS; k++) {
        const float mk = MLs[(rm * T_WARPS + k) * 16 + 2 * lr];
        if (mk != -INFINITY) Lt += MLs[(rm * T_WARPS + k) * 16 + 2 * lr + 1] * ex2_fast(mk - M);
      }
      RSs[2 * r] = M; RSs[2 * r + 1] = Lt;
    }
    __syncthreads();
    // 1 warp per complete row (32 lanes x 4 floats = 128 dims) -> clean H_32 unrotation!
    const int n_warps = NT >> 5;
    for (int r = warp; r < R_CTA; r += n_warps) {
      const int gr = first_row + r;
      if (gr >= eff_nr) continue;
      const int rm = r >> 3, lr = r & 7, d = lane * 4;
      float4 acc = *reinterpret_cast<const float4*>(Os + (size_t)(rm * T_WARPS) * 8 * HD + lr * HD + d);
#pragma unroll
      for (int k = 1; k < T_WARPS; k++) {
        const float4 c = *reinterpret_cast<const float4*>(Os + (size_t)(rm * T_WARPS + k) * 8 * HD + lr * HD + d);
        acc.x += c.x; acc.y += c.y; acc.z += c.z; acc.w += c.w;
      }
      const int tok = gr / G_INK, head = h * G_INK + (gr % G_INK), token = q_start + tok;
      if (num_splits == 1) {
        if constexpr (USE_H32) {
          h32_8lanes_4f_unnorm(acc.x, acc.y, acc.z, acc.w, lane);
        }
        const float M = RSs[2 * r], Lt = RSs[2 * r + 1];
        float rsc = 0.f;
        if (Lt > 0.f) {
          const float lse_e = (M + log2f(Lt)) * LN2;
          const float sink_v = __half2float(sinks[(size_t)token * (size_t)stride_sink + head]);
          rsc = (vsc_final / Lt) * sigmoid_f32(lse_e - sink_v);
        }
        const __half* gp = gate + (size_t)token * (size_t)stride_gate + (size_t)head * HD + d;
        const float2 g01 = ld_h2_as_f2(gp, gate_aligned4);
        const float2 g23 = ld_h2_as_f2(gp + 2, gate_aligned4);
        __half2* dst = reinterpret_cast<__half2*>(out + ((size_t)token * HQ_INK + head) * HD + d);
        dst[0] = __floats2half2_rn(acc.x * rsc * sigmoid_f32(g01.x), acc.y * rsc * sigmoid_f32(g01.y));
        dst[1] = __floats2half2_rn(acc.z * rsc * sigmoid_f32(g23.x), acc.w * rsc * sigmoid_f32(g23.y));
      } else {
        const size_t slot = ((size_t)token * HQ_INK + head) * (size_t)num_splits + (size_t)s;
        __stcg(reinterpret_cast<float4*>(o_part + slot * HD + d), acc);
        if (lane == 0) __stcg(ml_part + slot, make_float2(RSs[2 * r], RSs[2 * r + 1]));
      }
    }
  }
}

template <bool USE_H32>
__global__ void __launch_bounds__(32)
k_rel_k8v4_combine(
    const float* __restrict__ o_part,
    const float2* __restrict__ ml_part,
    const __half* __restrict__ gate,
    const __half* __restrict__ sinks,
    __half* __restrict__ out,
    float* __restrict__ lse_out,
    int num_actual_tokens,
    int num_splits,
    int64_t stride_gate,
    int64_t stride_sink,
    float vsc_final,
    bool gate_aligned4) {
  const int token = blockIdx.x;
  const int head = blockIdx.y;
  const int H_q = gridDim.y;
  const int lane = threadIdx.x;
  __half* ob = out + ((size_t)token * H_q + head) * HD;

  if (token >= num_actual_tokens) {
    *reinterpret_cast<uint2*>(ob + lane * 4) = make_uint2(0u, 0u);
    if (lse_out != nullptr && lane == 0) lse_out[(size_t)token * H_q + head] = -INFINITY;
    return;
  }

  const size_t base = ((size_t)token * H_q + head) * (size_t)num_splits;
  const float2* mlp = ml_part + base;
  const float* op = o_part + base * HD;

  float M = -INFINITY;
  for (int s = lane; s < num_splits; s += 32) M = fmaxf(M, __ldcg(mlp + s).x);
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, d));

  float L_tot = 0.f;
  for (int s = lane; s < num_splits; s += 32) {
    const float2 ml = __ldcg(mlp + s);
    if (ml.x != -INFINITY) L_tot += ml.y * ex2_fast(ml.x - M);
  }
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) L_tot += __shfl_xor_sync(0xffffffffu, L_tot, d);

  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int sb = 0; sb < num_splits; sb += 32) {
    const int idx = sb + lane;
    float w_lane = 0.f;
    if (idx < num_splits) {
      const float2 ml = __ldcg(mlp + idx);
      if (ml.x != -INFINITY) w_lane = ex2_fast(ml.x - M);
    }
    const int nk = min(32, num_splits - sb);
    for (int u = 0; u < nk; u++) {
      const float wk = __shfl_sync(0xffffffffu, w_lane, u);
      if (wk > 0.f) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(op + (size_t)(sb + u) * HD + lane * 4));
        acc.x = fmaf(wk, v.x, acc.x); acc.y = fmaf(wk, v.y, acc.y);
        acc.z = fmaf(wk, v.z, acc.z); acc.w = fmaf(wk, v.w, acc.w);
      }
    }
  }

  if constexpr (USE_H32) {
    h32_8lanes_4f_unnorm(acc.x, acc.y, acc.z, acc.w, lane);
  }

  const float lse_e = (L_tot > 0.f) ? (M + log2f(L_tot)) * LN2 : -INFINITY;
  if (lse_out != nullptr && lane == 0) lse_out[(size_t)token * H_q + head] = lse_e;

  float rsc = 0.f;
  if (L_tot > 0.f) {
    rsc = vsc_final / L_tot;
    if (sinks != nullptr) {
      const float sink_v = __half2float(sinks[(size_t)token * (size_t)stride_sink + head]);
      rsc *= sigmoid_f32(lse_e - sink_v);
    }
  }

  __half2* dst = reinterpret_cast<__half2*>(ob + lane * 4);
  if (gate != nullptr) {
    const __half* gp = gate + (size_t)token * (size_t)stride_gate + (size_t)head * HD + lane * 4;
    const float2 g01 = ld_h2_as_f2(gp, gate_aligned4);
    const float2 g23 = ld_h2_as_f2(gp + 2, gate_aligned4);
    dst[0] = __floats2half2_rn(acc.x * rsc * sigmoid_f32(g01.x), acc.y * rsc * sigmoid_f32(g01.y));
    dst[1] = __floats2half2_rn(acc.z * rsc * sigmoid_f32(g23.x), acc.w * rsc * sigmoid_f32(g23.y));
  } else {
    dst[0] = __floats2half2_rn(acc.x * rsc, acc.y * rsc);
    dst[1] = __floats2half2_rn(acc.z * rsc, acc.w * rsc);
  }
}

// ============================================================================
// Op 3: attn_rel_k8v4_pf_wmma - On-the-fly Tensor-Core R@rel_proj WMMA Prefill
// ============================================================================
__device__ __forceinline__ int acc_row(int lane, int e) {
  return (lane & 1) + 2 * ((e >> 1) & 1) + 4 * ((lane >> 4) & 1) + 8 * ((lane >> 2) & 1);
}

__device__ __forceinline__ int acc_col(int lane, int e) {
  return (e & 1) + 2 * ((lane >> 1) & 1) + 4 * ((e >> 2) & 1) + 8 * ((lane >> 3) & 1);
}

template <int NTT, int BN>
struct WmmaK8V4Smem {
  static constexpr int NW = 3 * NTT;
  static constexpr int NT = 32 * NW;
  static constexpr int BM = 16 * NTT;
  static constexpr int NF = BN / 16;
  static constexpr int LDS = BN + 4;
  static constexpr int LDP = BN + 8;
  static constexpr int NBF = (BN + 45) / 16;
  static constexpr int LDM = NBF * 16 + 4;

  static constexpr size_t K_OFF = 0;
  static constexpr size_t K_BYTES = (size_t)BN * LDK * sizeof(__half);
  static constexpr size_t V_OFF = K_OFF + K_BYTES;
  static constexpr size_t V_BYTES = (size_t)BN * LDK * sizeof(__half);
  static constexpr size_t S_OFF = V_OFF + V_BYTES;
  static constexpr size_t S_BYTES = (size_t)NW * 16 * LDS * sizeof(float);
  static constexpr size_t P_OFF = S_OFF + S_BYTES;
  static constexpr size_t P_BYTES = (size_t)NW * 16 * LDP * sizeof(__half);
  static constexpr size_t AUX_OFF = P_OFF + P_BYTES;
  static constexpr size_t AUX_BYTES = (size_t)NW * 48 * sizeof(float);
  static constexpr size_t M_OFF = AUX_OFF + AUX_BYTES;
  static constexpr size_t M_BYTES = (size_t)NW * 16 * LDM * sizeof(float);
  static constexpr size_t R_OFF = M_OFF + M_BYTES;
  static constexpr size_t R_BYTES = (size_t)NW * 16 * 24 * sizeof(__half);
  static constexpr size_t TOTAL = R_OFF + R_BYTES;
  static_assert(TOTAL <= 96 * 1024, "SMEM exceeds Volta 96 KB limit");
};

template <bool USE_H32, bool USE_EXACT_POOL, int NTT, int BN, int MINB>
__global__ void __launch_bounds__(96 * NTT, MINB)
k_ink_k8v4_pf_wmma(
    const __half* __restrict__ Q,
    const __half* __restrict__ Rr,
    const __half* __restrict__ Proj,
    const uint8_t* __restrict__ kv_base, int64_t blk_stride,
    const int* __restrict__ exact_map,
    const uint64_t* __restrict__ exact_sig,
    const uint8_t* __restrict__ exact_v,
    const int* __restrict__ BT,
    const int* __restrict__ SeqLens,
    const int* __restrict__ CuQ,
    const __half* __restrict__ Gate,
    const __half* __restrict__ Sink,
    __half* __restrict__ Out,
    int64_t stride_q_t, int64_t stride_r_t, int64_t stride_bt,
    int64_t stride_gate, int64_t stride_sink,
    int page, int page_shift, int max_blocks, int num_actual_tokens,
    int E, float scale, bool gate_aligned4) {
  using SM = WmmaK8V4Smem<NTT, BN>;
  constexpr int NT = SM::NT;
  constexpr int BM = SM::BM;
  constexpr int NF = SM::NF;
  constexpr int LDS = SM::LDS;
  constexpr int LDP = SM::LDP;
  constexpr int NBF = SM::NBF;
  constexpr int LDM = SM::LDM;
  // 8 K chunks (16B = 16 elems each) + 4 V chunks (32 elems = 1 group-32 each) = 12 chunks/row
  constexpr int CHUNKS_PER_ROW = 12;
  constexpr int TOTAL_CHUNKS = BN * CHUNKS_PER_ROW;
  constexpr int NLD = (TOTAL_CHUNKS + NT - 1) / NT;
  constexpr float VSC = USE_H32 ? INV_SQRT32 : 1.0f;

  extern __shared__ __align__(128) unsigned char smem_raw[];
  __half* sK = reinterpret_cast<__half*>(smem_raw + SM::K_OFF);
  __half* sV = reinterpret_cast<__half*>(smem_raw + SM::V_OFF);
  float* sS = reinterpret_cast<float*>(smem_raw + SM::S_OFF);
  __half* sP = reinterpret_cast<__half*>(smem_raw + SM::P_OFF);
  float* sAux = reinterpret_cast<float*>(smem_raw + SM::AUX_OFF);
  float* sM = reinterpret_cast<float*>(smem_raw + SM::M_OFF);
  __half* sR = reinterpret_cast<__half*>(smem_raw + SM::R_OFF);

  const int req = (int)blockIdx.z;
  const int kvh = (int)blockIdx.y;
  const int raw_m = (int)blockIdx.x;

  const int q_start = CuQ[req];
  const int q_len = CuQ[req + 1] - q_start;
  const int eff_q_len = max(0, min(q_len, num_actual_tokens - q_start));
  const int req_m_tiles = (eff_q_len + BM - 1) / BM;
  if (raw_m >= req_m_tiles) return;

  const int m_tile = req_m_tiles - 1 - raw_m;
  const int first_tok = m_tile * BM;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = warp % G_INK;
  const int wt = warp / G_INK;
  const int tok0 = first_tok + wt * 16;
  const int head = kvh * G_INK + g;
  const int64_t qrow = (int64_t)HQ_INK * HD;
  const bool warp_live = tok0 < eff_q_len;

  const int seqlen_k = SeqLens[req];
  const int past = seqlen_k - q_len;
  const int pos_hi = past + min(first_tok + BM, eff_q_len) - 1;
  const int k_hi = min(pos_hi + 1, seqlen_k);
  const int n_hi = (k_hi > 0) ? ((k_hi + BN - 1) / BN) : 0;

  if (k_hi <= 0 || n_hi <= 0) {
    if (warp_live) {
      const int n_rows = min(16, eff_q_len - tok0);
      for (int row = 0; row < n_rows; ++row) {
        const int64_t base = (int64_t)(q_start + tok0 + row) * qrow + (int64_t)head * HD;
        *reinterpret_cast<uint32_t*>(Out + base + lane * 2) = 0u;
        *reinterpret_cast<uint32_t*>(Out + base + (lane + 32) * 2) = 0u;
      }
    }
    return;
  }

  float* sSw = sS + warp * 16 * LDS;
  __half* sPw = sP + warp * 16 * LDP;
  float* sAlpha = sAux + warp * 48;
  float* sL = sAlpha + 16;
  float* sSink = sAlpha + 32;
  float* sMw = sM + warp * 16 * LDM;
  __half* sRw = sR + warp * 16 * 24;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[HD / 16];
  if (warp_live) {
    const int row = lane >> 1, hf = lane & 1, tok = tok0 + row;
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tok < eff_q_len) {
        v = ldg16(Q + (int64_t)(q_start + tok) * stride_q_t + (int64_t)head * HD + kk * 16 + hf * 8);
      }
      *reinterpret_cast<uint4*>(sPw + row * 24 + hf * 8) = v;
      __syncwarp();
      wmma::load_matrix_sync(qa[kk], sPw, 24);
      __syncwarp();
    }
    {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tok < eff_q_len) {
        v = ldg16(Rr + (int64_t)(q_start + tok) * stride_r_t + (int64_t)head * D_REL + hf * 8);
      }
      *reinterpret_cast<uint4*>(sRw + row * 24 + hf * 8) = v;
      __syncwarp();
    }
  }

  const int wpos_lo = past + tok0;
  const int wpos_hi = past + min(tok0 + 15, eff_q_len - 1);
  const float qk_scale = (scale * 256.0f) * LOG2E;

  const int srow = lane >> 1, shalf = lane & 1;
  const int stok = tok0 + srow, spos = past + stok;
  const bool rvalid = stok < eff_q_len;
  float m_reg = -INFINITY, l_reg = 0.f;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[HD / 16];
#pragma unroll
  for (int f = 0; f < HD / 16; ++f) wmma::fill_fragment(acc[f], 0.f);

  const int* bt = BT + (int64_t)req * stride_bt;
  const int sub_per_blk = page >> 4;
  const int64_t r1_off = (int64_t)page * HKV_INK * HD;
  const int64_t r2_off = (int64_t)page * HKV_INK * (HD + HD / 2);
  constexpr int64_t k_tok_st = HKV_INK * HD;
  constexpr int64_t v4_tok_st = HKV_INK * (HD / 2);
  constexpr int64_t vs_tok_st = HKV_INK * 8;

  // Stage K8 -> sK (2^-8 scale) and V4/ExactVPool -> sV (scale 1.0)
  auto stage_tile = [&](int n) {
#pragma unroll
    for (int it = 0; it < NLD; ++it) {
      const int idx = it * NT + tid;
      if (idx >= TOTAL_CHUNKS) continue;
      const int row = idx / CHUNKS_PER_ROW;
      const int c = idx % CHUNKS_PER_ROW;
      const int key = n * BN + row;
      const bool ok = (key < k_hi);
      int64_t pg = 0;
      int slot = 0;
      bool valid_blk = false;
      if (ok) {
        const int blk_idx = (page_shift >= 0) ? (key >> page_shift) : (key / page);
        slot = (page_shift >= 0) ? (key & (page - 1)) : (key % page);
        if (blk_idx < max_blocks) {
          pg = bt[blk_idx];
          valid_blk = true;
        }
      }
      if (c < 8) {
        // K8 chunk (16 bytes -> 16 halfs at 2^-8 scale)
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        if (valid_blk) {
          w = ldg16(kv_base + pg * blk_stride + (int64_t)slot * k_tok_st + (int64_t)kvh * HD + c * 16);
        }
        uint4 h0, h1;
        e4m3x4(w.x, h0.x, h0.y); e4m3x4(w.y, h0.z, h0.w);
        e4m3x4(w.z, h1.x, h1.y); e4m3x4(w.w, h1.z, h1.w);
        __half* dst = sK + row * LDK + c * 16;
        *reinterpret_cast<uint4*>(dst) = h0;
        *reinterpret_cast<uint4*>(dst + 8) = h1;
      } else {
        // V chunk (grp = 0..3 -> 32 elements = 32 halfs at scale 1.0!)
        const int grp = c - 8;
        __half* dst = sV + row * LDK + grp * 32;
        if (!valid_blk) {
#pragma unroll
          for (int u = 0; u < 4; u++) *reinterpret_cast<uint4*>(dst + u * 8) = make_uint4(0u, 0u, 0u, 0u);
        } else {
          int eslot = -1;
          if constexpr (USE_EXACT_POOL) {
            const int sub_id = (int)pg * sub_per_blk + (slot >> 4);
            const int cand = exact_map[sub_id];
            if (cand >= 0) {
              const uint8_t* k0_ptr = kv_base + pg * blk_stride + (int64_t)(slot & ~15) * k_tok_st;
              const uint64_t es = exact_sig[cand];
              if (es != 0ULL && es == encode_sig(ldg64(k0_ptr))) eslot = cand;
            }
          }
          if (eslot >= 0) {
            const uint8_t* ep = exact_v + (((int64_t)eslot * ETILE + (slot & 15)) * HKV_INK + kvh) * HD + grp * 32;
            const uint4 w0 = ldg16(ep);
            const uint4 w1 = ldg16(ep + 16);
            uint4 h0, h1, h2, h3;
            e4m3x4_unit(w0.x, h0.x, h0.y); e4m3x4_unit(w0.y, h0.z, h0.w);
            e4m3x4_unit(w0.z, h1.x, h1.y); e4m3x4_unit(w0.w, h1.z, h1.w);
            e4m3x4_unit(w1.x, h2.x, h2.y); e4m3x4_unit(w1.y, h2.z, h2.w);
            e4m3x4_unit(w1.z, h3.x, h3.y); e4m3x4_unit(w1.w, h3.z, h3.w);
            *reinterpret_cast<uint4*>(dst) = h0;
            *reinterpret_cast<uint4*>(dst + 8) = h1;
            *reinterpret_cast<uint4*>(dst + 16) = h2;
            *reinterpret_cast<uint4*>(dst + 24) = h3;
          } else {
            const uint8_t* blk_ptr = kv_base + pg * blk_stride;
            const uint4 w = ldg16(blk_ptr + r1_off + (int64_t)slot * v4_tok_st + (int64_t)kvh * (HD / 2) + grp * 16);
            const __half2 sc_h2 = __half2half2(__ushort_as_half(
                ldg2(blk_ptr + r2_off + (int64_t)slot * vs_tok_st + (int64_t)kvh * 8 + grp * 2)));
            uint4 h0, h1, h2, h3;
            i4x8_to_h2(w.x, sc_h2, h0.x, h0.y, h0.z, h0.w);
            i4x8_to_h2(w.y, sc_h2, h1.x, h1.y, h1.z, h1.w);
            i4x8_to_h2(w.z, sc_h2, h2.x, h2.y, h2.z, h2.w);
            i4x8_to_h2(w.w, sc_h2, h3.x, h3.y, h3.z, h3.w);
            *reinterpret_cast<uint4*>(dst) = h0;
            *reinterpret_cast<uint4*>(dst + 8) = h1;
            *reinterpret_cast<uint4*>(dst + 16) = h2;
            *reinterpret_cast<uint4*>(dst + 24) = h3;
          }
        }
      }
    }
  };

  for (int n = 0; n < n_hi; ++n) {
    __syncthreads();
    stage_tile(n);
    __syncthreads();

    const int tile_k0 = n * BN;
    const int tile_k1 = tile_k0 + BN - 1;
    const bool warp_active = warp_live && (tile_k0 <= wpos_hi) && (tile_k0 < k_hi);

    if (warp_active) {
      // 1. Q K^T on Tensor Cores
#pragma unroll
      for (int j = 0; j < NF; ++j) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc;
        wmma::fill_fragment(sc, 0.f);
#pragma unroll
        for (int kk = 0; kk < HD / 16; ++kk) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb_frag;
          wmma::load_matrix_sync(kb_frag, sK + j * 16 * LDK + kk * 16, LDK);
          wmma::mma_sync(sc, qa[kk], kb_frag, sc);
        }
        wmma::store_matrix_sync(sSw + j * 16, sc, LDS, wmma::mem_row_major);
      }

      // 2. On-the-fly relative bias R @ Proj
      const int d_min = wpos_lo - tile_k1;
      const int d_max = wpos_hi - tile_k0;
      const bool need_rel = (d_max >= 0) && (d_min < E);
      int d_base = 0;
      if (need_rel) {
        const int d_lo = max(0, d_min);
        d_base = d_lo & ~15;
        if (d_base + NBF * 16 > E) d_base = max(0, E - NBF * 16);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ra;
        wmma::load_matrix_sync(ra, sRw, 24);
#pragma unroll
        for (int bf = 0; bf < NBF; ++bf) {
          const int c_off = d_base + bf * 16;
          if (c_off < E && c_off <= d_max) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> pb;
            wmma::load_matrix_sync(pb, Proj + c_off, E);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> mb;
            wmma::fill_fragment(mb, 0.f);
            wmma::mma_sync(mb, ra, pb, mb);
            wmma::store_matrix_sync(sMw + bf * 16, mb, LDM, wmma::mem_row_major);
          }
        }
      }
      __syncwarp();

      // 3. Softmax
      constexpr int NQ4 = BN / 8;
      float* rowS = sSw + srow * LDS;
      __half* rowP = sPw + srow * LDP;
      float* rowM = sMw + srow * LDM;
      float r_max = -INFINITY;
      float s_loc[NQ4 * 4];
      const bool all_in = rvalid && (tile_k1 <= spos) && (tile_k1 < k_hi);
      if (all_in) {
        const int d0 = spos - tile_k0;
        const bool all_rel = need_rel && (d0 < E) && (spos - tile_k1 >= 0);
        const bool no_rel = (!need_rel) || (spos - tile_k1 >= E);
#pragma unroll
        for (int q4 = 0; q4 < NQ4; ++q4) {
          const int c = (2 * q4 + shalf) * 4;
          const float4 sv = *reinterpret_cast<const float4*>(rowS + c);
          float v0 = sv.x * qk_scale, v1 = sv.y * qk_scale, v2 = sv.z * qk_scale, v3 = sv.w * qk_scale;
          if (all_rel) {
            const int d = spos - (tile_k0 + c) - d_base;
            v0 = fmaf(rowM[d], LOG2E, v0);
            v1 = fmaf(rowM[d - 1], LOG2E, v1);
            v2 = fmaf(rowM[d - 2], LOG2E, v2);
            v3 = fmaf(rowM[d - 3], LOG2E, v3);
          } else if (!no_rel) {
            const int d = spos - (tile_k0 + c);
            if (d < E) v0 = fmaf(rowM[d - d_base], LOG2E, v0);
            if (d - 1 < E) v1 = fmaf(rowM[d - 1 - d_base], LOG2E, v1);
            if (d - 2 < E) v2 = fmaf(rowM[d - 2 - d_base], LOG2E, v2);
            if (d - 3 < E) v3 = fmaf(rowM[d - 3 - d_base], LOG2E, v3);
          }
          s_loc[4 * q4 + 0] = v0; s_loc[4 * q4 + 1] = v1; s_loc[4 * q4 + 2] = v2; s_loc[4 * q4 + 3] = v3;
          r_max = fmaxf(r_max, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
        }
      } else {
#pragma unroll
        for (int q4 = 0; q4 < NQ4; ++q4) {
          const int c = (2 * q4 + shalf) * 4;
          const float4 sv = *reinterpret_cast<const float4*>(rowS + c);
          const float vals[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const int k = tile_k0 + c + u;
            const int dist = spos - k;
            float v = -INFINITY;
            if (rvalid && k < k_hi && dist >= 0) {
              v = vals[u] * qk_scale;
              if (need_rel && dist < E) v = fmaf(rowM[dist - d_base], LOG2E, v);
            }
            s_loc[4 * q4 + u] = v;
            r_max = fmaxf(r_max, v);
          }
        }
      }
      r_max = fmaxf(r_max, __shfl_xor_sync(0xffffffffu, r_max, 1));
      const float m_new = fmaxf(m_reg, r_max);
      const float alpha = (m_reg == -INFINITY) ? 0.f : ex2_fast(m_reg - m_new);
      const float m_z = (m_new == -INFINITY) ? 0.f : m_new;
      float p_sum = 0.f;
#pragma unroll
      for (int q4 = 0; q4 < NQ4; ++q4) {
        const int c = (2 * q4 + shalf) * 4;
        const float p0 = ex2_fast(s_loc[4 * q4 + 0] - m_z);
        const float p1 = ex2_fast(s_loc[4 * q4 + 1] - m_z);
        const float p2 = ex2_fast(s_loc[4 * q4 + 2] - m_z);
        const float p3 = ex2_fast(s_loc[4 * q4 + 3] - m_z);
        p_sum += (p0 + p1) + (p2 + p3);
        *reinterpret_cast<__half2*>(rowP + c) = __floats2half2_rn(p0, p1);
        *reinterpret_cast<__half2*>(rowP + c + 2) = __floats2half2_rn(p2, p3);
      }
      m_reg = m_new;
      l_reg = l_reg * alpha + p_sum;
      if (shalf == 0) sAlpha[srow] = alpha;
      __syncwarp();

      float al[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) al[e] = sAlpha[acc_row(lane, e)];
#pragma unroll
      for (int f = 0; f < HD / 16; ++f)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[f].x[e] *= al[e];

      // 4. O += P V on Tensor Cores
#pragma unroll
      for (int j = 0; j < NF; ++j) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
        wmma::load_matrix_sync(pa, sPw + j * 16, LDP);
#pragma unroll
        for (int f = 0; f < HD / 16; ++f) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb_frag;
          wmma::load_matrix_sync(vb_frag, sV + j * 16 * LDK + f * 16, LDK);
          wmma::mma_sync(acc[f], pa, vb_frag, acc[f]);
        }
      }
      __syncwarp();
    }
  }

  // ---- Epilogue (+ register-only 2-shuffle H_32 unrotation when USE_H32!) ----
  if (warp_live) {
    const float l = l_reg + __shfl_xor_sync(0xffffffffu, l_reg, 1);
    if (shalf == 0) {
      float ss = 0.f;
      if (rvalid && l > 0.f) {
        const float sink = __half2float(Sink[(int64_t)(q_start + stok) * stride_sink + head]);
        const float lse = (m_reg + __log2f(l)) * LN2;
        ss = sigm_fast(lse - sink);
      }
      sL[srow] = (l == 0.f) ? 1.f : l;
      sSink[srow] = ss;
    }
    __syncwarp();

    if constexpr (USE_H32) {
      const bool hi2 = (lane & 2) != 0;
      const bool hi8 = (lane & 8) != 0;
#pragma unroll
      for (int b = 0; b < HD / 32; ++b) {
#pragma unroll
        for (int sr = 0; sr < 2; ++sr) {
          const int e0 = 2 * sr;
          float f[8] = {
              acc[2 * b].x[e0],     acc[2 * b].x[e0 + 1], acc[2 * b].x[e0 + 4],     acc[2 * b].x[e0 + 5],
              acc[2 * b + 1].x[e0], acc[2 * b + 1].x[e0 + 1], acc[2 * b + 1].x[e0 + 4], acc[2 * b + 1].x[e0 + 5],
          };
          // Stage 1 (stride 1)
#pragma unroll
          for (int u = 0; u < 8; u += 2) { float a = f[u], c = f[u + 1]; f[u] = a + c; f[u + 1] = a - c; }
          // Stage 2 (stride 2): xor 2
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const float p = __shfl_xor_sync(0xffffffffu, f[u], 2);
            f[u] = hi2 ? (p - f[u]) : (f[u] + p);
          }
          // Stage 3 (stride 4)
          {
            float a, c;
            a = f[0]; c = f[2]; f[0] = a + c; f[2] = a - c;
            a = f[1]; c = f[3]; f[1] = a + c; f[3] = a - c;
            a = f[4]; c = f[6]; f[4] = a + c; f[6] = a - c;
            a = f[5]; c = f[7]; f[5] = a + c; f[7] = a - c;
          }
          // Stage 4 (stride 8): xor 8
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const float p = __shfl_xor_sync(0xffffffffu, f[u], 8);
            f[u] = hi8 ? (p - f[u]) : (f[u] + p);
          }
          // Stage 5 (stride 16)
#pragma unroll
          for (int u = 0; u < 4; ++u) { float a = f[u], c = f[u + 4]; f[u] = a + c; f[u + 4] = a - c; }
          acc[2 * b].x[e0] = f[0];     acc[2 * b].x[e0 + 1] = f[1];
          acc[2 * b].x[e0 + 4] = f[2]; acc[2 * b].x[e0 + 5] = f[3];
          acc[2 * b + 1].x[e0] = f[4]; acc[2 * b + 1].x[e0 + 1] = f[5];
          acc[2 * b + 1].x[e0 + 4] = f[6]; acc[2 * b + 1].x[e0 + 5] = f[7];
        }
      }
    }

#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int r = acc_row(lane, e);
      const int c = acc_col(lane, e);
      const int tok = tok0 + r;
      if (tok < eff_q_len) {
        const float scale_o = VSC / sL[r];
        const float ss = sSink[r];
        const int64_t base = (int64_t)(q_start + tok);
#pragma unroll
        for (int f = 0; f < HD / 16; ++f) {
          const int col = f * 16 + c;
          const float2 gv = ld_h2_as_f2(Gate + base * stride_gate + (int64_t)head * HD + col, gate_aligned4);
          const float o0 = (acc[f].x[e] * scale_o * sigm_fast(gv.x)) * ss;
          const float o1 = (acc[f].x[e + 1] * scale_o * sigm_fast(gv.y)) * ss;
          *reinterpret_cast<__half2*>(Out + base * qrow + (int64_t)head * HD + col) = __floats2half2_rn(o0, o1);
        }
      }
    }
  }
}

// ============================================================================
// Op 4: dfly2_k8v4_ctx_attn - Shared-Target-KV Context Attention for Inkling DFly2-KV
// ============================================================================
template <int M_WARPS, int T_WARPS, bool USE_H32, bool USE_EXACT_POOL>
__global__ void __launch_bounds__(32 * M_WARPS * T_WARPS)
k_dfly2_k8v4_ctx_attn(
    const __half* __restrict__ q,          // [B * Q, 6, 128]
    const uint8_t* __restrict__ kv_base, int64_t blk_stride,
    const int* __restrict__ exact_map,
    const uint64_t* __restrict__ exact_sig,
    const uint8_t* __restrict__ exact_v,
    const __half* __restrict__ rel_all,    // [B * Q, 6, 1024]
    __half* __restrict__ out,
    float* __restrict__ lse_out,
    float* __restrict__ o_part,
    float2* __restrict__ ml_part,
    const int* __restrict__ block_table,
    const int* __restrict__ ctx_lens,
    const int* __restrict__ anchor_pos,
    int Q, int slot_fixed, int page, int page_shift, int max_blocks,
    int num_splits, int64_t stride_bt, float sl2, float vsc_final) {
  using L_ = DecSM<M_WARPS, T_WARPS>;
  constexpr int NT = L_::NT;
  constexpr int R_CTA = L_::R_CTA;
  extern __shared__ __align__(16) uint8_t sm[];

  int* Ts = reinterpret_cast<int*>(sm + L_::TB_OFF);
  const __half** RelPtrs = reinterpret_cast<const __half**>(sm + L_::RP_OFF);
  __half* Qs = reinterpret_cast<__half*>(sm + L_::Q_OFF);
  __half* Ps = reinterpret_cast<__half*>(sm + L_::P_OFF);

  const int s = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int mw = warp / T_WARPS;
  const int tw = warp % T_WARPS;

  const int eff_nr = Q * G_INK;
  const int seqlen_k = ctx_lens[b];
  const int anc = anchor_pos[b];
  const int T_tiles = max((seqlen_k + TILE - 1) / TILE, 0);

  if (T_tiles <= 0) {
    if (num_splits == 1) {
      for (int i = tid; i < eff_nr * (HD / 2); i += NT) {
        const int r = i / (HD / 2), tok = r / G_INK, head = h * G_INK + (r % G_INK), token = b * Q + tok;
        reinterpret_cast<__half2*>(out + ((size_t)token * HQ_INK + head) * HD)[i % (HD / 2)] = __floats2half2_rn(0.f, 0.f);
      }
      if (lse_out != nullptr && tid < eff_nr) {
        const int tok = tid / G_INK, head = h * G_INK + (tid % G_INK);
        lse_out[(size_t)(b * Q + tok) * HQ_INK + head] = -INFINITY;
      }
    } else {
      for (int r = tid; r < eff_nr; r += NT) {
        const int tok = r / G_INK, head = h * G_INK + (r % G_INK);
        __stcg(ml_part + ((size_t)(b * Q + tok) * HQ_INK + head) * (size_t)num_splits + (size_t)s, make_float2(-INFINITY, 0.f));
      }
    }
    return;
  }

  const int Sb = max(1, min(num_splits, T_tiles));
  if (s >= Sb) {
    for (int r = tid; r < eff_nr; r += NT) {
      const int tok = r / G_INK, head = h * G_INK + (r % G_INK);
      __stcg(ml_part + ((size_t)(b * Q + tok) * HQ_INK + head) * (size_t)num_splits + (size_t)s, make_float2(-INFINITY, 0.f));
    }
    return;
  }

  const int t_start = (int)((long long)T_tiles * s / Sb);
  const int t_end = (int)((long long)T_tiles * (s + 1) / Sb);

  const int* tb = block_table + (size_t)b * (size_t)stride_bt;
  for (int i = tid; i < min(max_blocks, TBS); i += NT) Ts[i] = tb[i];
  for (int r = tid; r < R_CTA; r += NT) {
    if (r < eff_nr) {
      const int tok = r / G_INK, head = h * G_INK + (r % G_INK), token = b * Q + tok;
      RelPtrs[r] = rel_all + ((size_t)token * HQ_INK + head) * E_REL_GLOB;
    } else {
      RelPtrs[r] = rel_all;
    }
  }
  for (int i = tid; i < R_CTA * (HD / 8); i += NT) {
    const int r = i / (HD / 8), c = (i % (HD / 8)) * 8;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (r < eff_nr) {
      const int tok = r / G_INK, head = h * G_INK + (r % G_INK), token = b * Q + tok;
      v = ldg16(q + ((size_t)token * HQ_INK + head) * HD + c);
    }
    *reinterpret_cast<uint4*>(Qs + r * QS + c) = v;
  }
  __syncthreads();

  const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, l3 = lane & 3;
  const int arow = l3 + 4 * hi, r0 = (lane & 1) + 4 * hi, c0 = lane & 2;
  const int ktok = 8 * qp + arow, vdim = 32 * qp + 16 * hi;

  const int lrA = mw * 8 + r0, lrB = lrA + 2;
  const bool validA = lrA < eff_nr, validB = lrB < eff_nr;
  const int posA = validA ? (anc + ((Q == 1) ? slot_fixed : (lrA / G_INK))) : -1;
  const int posB = validB ? (anc + ((Q == 1) ? slot_fixed : (lrB / G_INK))) : -1;

  const __half* qrow = Qs + (mw * 8 + arow) * QS;
  __half* Pw = Ps + warp * 8 * PS;
  const int pmask = page - 1, sub_per_blk = page >> 4;
  const int64_t r1_off = (int64_t)page * HKV_INK * HD;
  const int64_t r2_off = (int64_t)page * HKV_INK * (HD + HD / 2);
  constexpr int64_t k_tok_st = HKV_INK * HD, v4_tok_st = HKV_INK * (HD / 2), vs_tok_st = HKV_INK * 8;

  auto get_pg = [&](int pi) -> int64_t { return (int64_t)(pi < TBS ? Ts[pi] : tb[pi]); };
  auto check_exact_sub = [&](int64_t pg, int s_off) -> int {
    if constexpr (!USE_EXACT_POOL) return -1;
    const int cand = exact_map[(int)pg * sub_per_blk + (s_off >> 4)];
    if (cand >= 0) {
      const uint8_t* k0_ptr = kv_base + pg * blk_stride + (int64_t)(s_off & ~15) * k_tok_st;
      const uint64_t es = exact_sig[cand];
      if (es != 0ULL && es == encode_sig(ldg64(k0_ptr))) return cand;
    }
    return -1;
  };

  uint4 kr[8], vr[8];
  unsigned short vs[8];
  bool exact0 = false, exact1 = false;

  auto ldk = [&](int t) {
    const int tok0 = t * TILE;
    if (page_shift >= 4 && tok0 + 31 < seqlen_k) {
      const int pi0 = tok0 >> page_shift, s0 = tok0 & pmask;
      const int pi1 = (tok0 + 16) >> page_shift, s1 = (tok0 + 16) & pmask;
      const int64_t pg = (ktok < 16) ? get_pg(pi0) : get_pg(pi1);
      const int sl = (ktok < 16) ? (s0 + ktok) : (s1 + ktok - 16);
      const uint8_t* p = kv_base + pg * blk_stride + (int64_t)sl * k_tok_st + (int64_t)h * HD;
#pragma unroll
      for (int i = 0; i < 8; i++) kr[i] = ldg16(p + 16 * i);
    } else {
      const int k_idx = tok0 + ktok;
      if (k_idx < seqlen_k) {
        const int pi = (page_shift >= 0) ? (k_idx >> page_shift) : (k_idx / page);
        const int sl = (page_shift >= 0) ? (k_idx & pmask) : (k_idx - pi * page);
        const uint8_t* p = kv_base + get_pg(pi) * blk_stride + (int64_t)sl * k_tok_st + (int64_t)h * HD;
#pragma unroll
        for (int i = 0; i < 8; i++) kr[i] = ldg16(p + 16 * i);
      } else {
#pragma unroll
        for (int i = 0; i < 8; i++) kr[i] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto ldv_half = [&](int half_idx, int tok_base, bool& is_ex) {
    const int base_i = half_idx * 4;
    if (tok_base >= seqlen_k) {
      is_ex = false;
#pragma unroll
      for (int i = 0; i < 4; i++) { vr[base_i + i] = make_uint4(0u, 0u, 0u, 0u); vs[base_i + i] = 0; }
      return;
    }
    const int pi = (page_shift >= 0) ? (tok_base >> page_shift) : (tok_base / page);
    const int s0 = (page_shift >= 0) ? (tok_base & pmask) : (tok_base - pi * page);
    const int64_t pg = get_pg(pi);
    const int eslot = check_exact_sub(pg, s0);
    is_ex = (eslot >= 0);
    if (is_ex) {
      const uint8_t* ep = exact_v + ((int64_t)eslot * ETILE + l3) * k_tok_st + (int64_t)h * HD + vdim;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        vr[base_i + i] = (tok_base + l3 + 4 * i < seqlen_k) ? ldg16(ep + (int64_t)(4 * i) * k_tok_st)
                                                            : make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      const uint8_t* blk_ptr = kv_base + pg * blk_stride;
      const uint8_t* v4p = blk_ptr + r1_off + (int64_t)(s0 + l3) * v4_tok_st + (int64_t)h * (HD / 2) + (vdim >> 1);
      const uint8_t* vsp = blk_ptr + r2_off + (int64_t)(s0 + l3) * vs_tok_st + (int64_t)h * 8 + qp * 2;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        if (tok_base + l3 + 4 * i < seqlen_k) {
          const uint2 w = ldg8(v4p + (int64_t)(4 * i) * v4_tok_st);
          vr[base_i + i].x = w.x; vr[base_i + i].y = w.y;
          vs[base_i + i] = ldg2(vsp + (int64_t)(4 * i) * vs_tok_st);
        } else {
          vr[base_i + i].x = 0u; vr[base_i + i].y = 0u; vs[base_i + i] = 0;
        }
      }
    }
  };
  auto ldv = [&](int t) { ldv_half(0, t * TILE, exact0); ldv_half(1, t * TILE + 16, exact1); };

  int t = t_start + tw;
  if (t < t_end) { ldk(t); ldv(t); }

  float o[4][8];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int e = 0; e < 8; e++) o[j][e] = 0.f;
  float m0 = -INFINITY, m2 = -INFINITY, l0 = 0.f, l2 = 0.f;

  for (; t < t_end; t += T_WARPS) {
    const int tok0 = t * TILE;
    const bool more = (t + T_WARPS) < t_end;
    float sa[8], sb[8];
#pragma unroll
    for (int e = 0; e < 8; e++) { sa[e] = 0.f; sb[e] = 0.f; }
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const unsigned w[4] = {kr[i].x, kr[i].y, kr[i].z, kr[i].w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint2 a = *reinterpret_cast<const uint2*>(qrow + 4 * (4 * i + j));
        unsigned b0, b1;
        e4m3x4(w[j], b0, b1);
        mma_rc((i & 1) ? sb : sa, a.x, a.y, b0, b1);
      }
    }
    if (more) ldk(t + T_WARPS);
#pragma unroll
    for (int e = 0; e < 8; e++) sa[e] += sb[e];

    const int cb = tok0 + 8 * qp + c0;
    const __half* rrA = RelPtrs[lrA];
    const __half* rrB = RelPtrs[lrB];
    const int idxA[4] = {0, 1, 4, 5}, idxB[4] = {2, 3, 6, 7};
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int e = idxA[u], col = cb + (e & 1) + (e & 4), dist = posA - col;
      if (validA && col < seqlen_k && dist >= 0) {
        float sv = sa[e] * sl2;
        if (dist < E_REL_GLOB) sv = fmaf(__half2float(rrA[dist]), LOG2E, sv);
        sa[e] = sv;
      } else sa[e] = -INFINITY;
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int e = idxB[u], col = cb + (e & 1) + (e & 4), dist = posB - col;
      if (validB && col < seqlen_k && dist >= 0) {
        float sv = sa[e] * sl2;
        if (dist < E_REL_GLOB) sv = fmaf(__half2float(rrB[dist]), LOG2E, sv);
        sa[e] = sv;
      } else sa[e] = -INFINITY;
    }

    float x0 = fmaxf(fmaxf(sa[0], sa[1]), fmaxf(sa[4], sa[5]));
    float x2 = fmaxf(fmaxf(sa[2], sa[3]), fmaxf(sa[6], sa[7]));
#pragma unroll
    for (int d = 2; d <= 8; d <<= 1) {
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, d));
      x2 = fmaxf(x2, __shfl_xor_sync(0xffffffffu, x2, d));
    }
    const float n0 = fmaxf(m0, x0), n2 = fmaxf(m2, x2);
    const float a0 = (m0 == -INFINITY) ? 0.f : ex2_fast(m0 - n0);
    const float a2 = (m2 == -INFINITY) ? 0.f : ex2_fast(m2 - n2);
    const float z0 = (n0 == -INFINITY) ? 0.f : n0, z2 = (n2 == -INFINITY) ? 0.f : n2;
#pragma unroll
    for (int e = 0; e < 8; e++) sa[e] = ex2_fast(sa[e] - ((e & 2) ? z2 : z0));
    l0 = l0 * a0 + (sa[0] + sa[1]) + (sa[4] + sa[5]);
    l2 = l2 * a2 + (sa[2] + sa[3]) + (sa[6] + sa[7]);
    m0 = n0; m2 = n2;
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) o[j][e] *= (e & 2) ? a2 : a0;

    const int pc = 8 * qp + c0;
    *reinterpret_cast<__half2*>(Pw + r0 * PS + pc) = __floats2half2_rn(sa[0], sa[1]);
    *reinterpret_cast<__half2*>(Pw + r0 * PS + pc + 4) = __floats2half2_rn(sa[4], sa[5]);
    *reinterpret_cast<__half2*>(Pw + (r0 + 2) * PS + pc) = __floats2half2_rn(sa[2], sa[3]);
    *reinterpret_cast<__half2*>(Pw + (r0 + 2) * PS + pc + 4) = __floats2half2_rn(sa[6], sa[7]);
    __syncwarp();

    auto pv_half = [&](int base_i, bool is_ex) {
      if (is_ex) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint2 a = *reinterpret_cast<const uint2*>(Pw + arow * PS + 4 * (base_i + i));
          const unsigned w[4] = {vr[base_i + i].x, vr[base_i + i].y, vr[base_i + i].z, vr[base_i + i].w};
#pragma unroll
          for (int j = 0; j < 4; j++) { unsigned b0, b1; e4m3x4_unit(w[j], b0, b1); mma_rr(o[j], a.x, a.y, b0, b1); }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint2 a = *reinterpret_cast<const uint2*>(Pw + arow * PS + 4 * (base_i + i));
          const __half2 sc_h2 = __half2half2(__ushort_as_half(vs[base_i + i]));
          unsigned b0, b1, b2, b3;
          i4x8_to_h2(vr[base_i + i].x, sc_h2, b0, b1, b2, b3);
          mma_rr(o[0], a.x, a.y, b0, b1); mma_rr(o[1], a.x, a.y, b2, b3);
          i4x8_to_h2(vr[base_i + i].y, sc_h2, b0, b1, b2, b3);
          mma_rr(o[2], a.x, a.y, b0, b1); mma_rr(o[3], a.x, a.y, b2, b3);
        }
      }
    };
    pv_half(0, exact0);
    pv_half(4, exact1);
    if (more) ldv(t + T_WARPS);
    bar_tw_sync<M_WARPS, T_WARPS>(tw);
  }

#pragma unroll
  for (int d = 2; d <= 8; d <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, d);
    l2 += __shfl_xor_sync(0xffffffffu, l2, d);
  }

  // T_WARPS == 1 always for dfly2 ctx attn
  if (num_splits == 1) {
#pragma unroll
    for (int sr = 0; sr < 2; sr++) {
      if constexpr (USE_H32) h32_16f_2lanes_unnorm(o, sr, lane);
      const int lr = sr ? lrB : lrA;
      if (lr < eff_nr) {
        const float lv = sr ? l2 : l0, mv = sr ? m2 : m0;
        const float rsc = (lv > 0.f) ? (vsc_final / lv) : 0.f;
        const int tok = lr / G_INK, head = h * G_INK + (lr % G_INK), token = b * Q + tok;
        if (lse_out != nullptr && (lane & 14) == 0) {
          lse_out[(size_t)token * HQ_INK + head] = (lv > 0.f) ? (mv + log2f(lv)) * LN2 : -INFINITY;
        }
        __half* ob = out + ((size_t)token * HQ_INK + head) * HD;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int dlo = 32 * qp + 4 * j + c0;
          *reinterpret_cast<__half2*>(ob + dlo) = __floats2half2_rn(o[j][2 * sr] * rsc, o[j][2 * sr + 1] * rsc);
          *reinterpret_cast<__half2*>(ob + dlo + 16) = __floats2half2_rn(o[j][4 + 2 * sr] * rsc, o[j][5 + 2 * sr] * rsc);
        }
      }
    }
  } else {
#pragma unroll
    for (int sr = 0; sr < 2; sr++) {
      const int lr = sr ? lrB : lrA;
      if (lr < eff_nr) {
        const int tok = lr / G_INK, head = h * G_INK + (lr % G_INK), token = b * Q + tok;
        const size_t slot = ((size_t)token * HQ_INK + head) * (size_t)num_splits + (size_t)s;
        float* pob = o_part + slot * HD;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int dlo = 32 * qp + 4 * j + c0;
          __stcg(reinterpret_cast<float2*>(pob + dlo), make_float2(o[j][2 * sr], o[j][2 * sr + 1]));
          __stcg(reinterpret_cast<float2*>(pob + dlo + 16), make_float2(o[j][4 + 2 * sr], o[j][5 + 2 * sr]));
        }
        if ((lane & 14) == 0) __stcg(ml_part + slot, make_float2(sr ? m2 : m0, sr ? l2 : l0));
      }
    }
  }
}

static void check_ink_k8v4_cache(const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                                 const char* fn, int64_t& num_blocks, int64_t& page, int64_t& blk_stride) {
  TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda(), fn, ": caches must be CUDA");
  TORCH_CHECK(k_cache.dtype() == torch::kUInt8 && v_cache.dtype() == torch::kUInt8, fn, ": caches must be uint8");
  TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes(), fn, ": 4D mismatch");
  TORCH_CHECK(k_cache.size(2) == HKV_INK && k_cache.size(3) == HALF_B, fn, ": require [B, page, 2, 100]");
  num_blocks = k_cache.size(0);
  page = k_cache.size(1);
  TORCH_CHECK(page >= 16 && (page % ETILE) == 0, fn, ": page must be multiple of 16, got ", page);
  const int64_t half_slab = page * HKV_INK * HALF_B;
  const int64_t s0 = k_cache.stride(0);
  TORCH_CHECK(v_cache.data_ptr<uint8_t>() == k_cache.data_ptr<uint8_t>() + half_slab &&
                  s0 >= 2 * half_slab && v_cache.stride(0) == s0 && (s0 & 15) == 0 &&
                  k_cache.stride(1) == HKV_INK * HALF_B && v_cache.stride(1) == HKV_INK * HALF_B,
              fn, ": k_cache and v_cache must be 16B-aligned slices kv_cache[:,0] and kv_cache[:,1] (stride0=",
              s0, ", expected >=", 2 * half_slab, ")");
  blk_stride = s0;
}

static inline int page_shift_of(int page) {
  if (page > 0 && (page & (page - 1)) == 0) return __builtin_ctz(page);
  return -1;
}

}  // namespace

// ============================================================================
// Public Python / PyTorch API
// ============================================================================
void k8v4_scatter_write(
    torch::Tensor k_in, torch::Tensor v_in,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor kv_slot_mapping,
    c10::optional<torch::Tensor> positions,
    c10::optional<torch::Tensor> token_seq_lens,
    c10::optional<torch::Tensor> exact_map, c10::optional<torch::Tensor> exact_owner,
    c10::optional<torch::Tensor> exact_sig, c10::optional<torch::Tensor> exact_v,
    c10::optional<torch::Tensor> exact_cursors,
    int64_t sinks, int64_t recent, int64_t n_sink_slots, int64_t n_rec_slots,
    bool use_h32) {
  int64_t num_blocks = 0, page = 0, blk_stride = 0;
  check_ink_k8v4_cache(k_cache, v_cache, "k8v4_scatter_write", num_blocks, page, blk_stride);
  const int64_t T = kv_slot_mapping.size(0);
  if (T == 0) return;
  TORCH_CHECK(k_in.is_contiguous() && v_in.is_contiguous() && k_in.dtype() == torch::kHalf && v_in.dtype() == torch::kHalf);

  const int64_t sinks_al = (sinks > 0) ? ((sinks + 15) & ~15LL) : 0;
  const int64_t recent_al = (recent > 0) ? ((recent + 15) & ~15LL) : 0;
  const bool use_exact = exact_map.has_value() && exact_map->defined() && exact_map->numel() > 0 &&
                         exact_v.has_value() && exact_v->defined() && exact_v->numel() > 0 &&
                         (sinks_al > 0 || recent_al > 0);

  const int64_t* pos_p = (use_exact && positions.has_value() && positions->defined()) ? positions->data_ptr<int64_t>() : nullptr;
  const int* tsl_p = (use_exact && token_seq_lens.has_value() && token_seq_lens->defined() && token_seq_lens->numel() >= T)
                         ? token_seq_lens->data_ptr<int>()
                         : nullptr;
  int* em_p = use_exact ? exact_map->data_ptr<int>() : nullptr;
  int* eo_p = use_exact ? exact_owner->data_ptr<int>() : nullptr;
  uint64_t* es_p = use_exact ? reinterpret_cast<uint64_t*>(exact_sig->data_ptr<int64_t>()) : nullptr;
  uint8_t* ev_p = use_exact ? exact_v->data_ptr<uint8_t>() : nullptr;
  int* ec_p = use_exact ? exact_cursors->data_ptr<int>() : nullptr;

  const at::cuda::CUDAGuard guard(k_in.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const auto* kp = reinterpret_cast<const __half*>(k_in.data_ptr<at::Half>());
  const auto* vp = reinterpret_cast<const __half*>(v_in.data_ptr<at::Half>());
  auto* kvp = k_cache.data_ptr<uint8_t>();

  auto run = [&](auto h_tag, auto e_tag) {
    k_ink_k8v4_scatter_write<decltype(h_tag)::value, decltype(e_tag)::value><<<(unsigned)T, 128, 0, st>>>(
        kp, vp, kvp, kv_slot_mapping.data_ptr<int64_t>(), pos_p, tsl_p,
        em_p, eo_p, es_p, ev_p, ec_p, blk_stride, num_blocks * page, (int)page,
        (int)sinks_al, (int)recent_al, (int)n_sink_slots, (int)n_rec_slots);
  };
  if (use_h32 && use_exact) run(std::true_type{}, std::true_type{});
  else if (use_h32 && !use_exact) run(std::true_type{}, std::false_type{});
  else if (!use_h32 && use_exact) run(std::false_type{}, std::true_type{});
  else run(std::false_type{}, std::false_type{});
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "k8v4_scatter_write: launch failed");
}

void attn_rel_k8v4_dec_forward(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor rel_logits, torch::Tensor gate, torch::Tensor sinks, torch::Tensor out,
    torch::Tensor block_table, torch::Tensor cache_seqlens, torch::Tensor cu_seqlens_q,
    torch::Tensor o_part, torch::Tensor ml_part,
    int64_t max_query_len, int64_t num_actual_tokens, double softmax_scale, int64_t num_splits,
    bool use_h32,
    c10::optional<torch::Tensor> exact_map = c10::nullopt,
    c10::optional<torch::Tensor> exact_sig = c10::nullopt,
    c10::optional<torch::Tensor> exact_v = c10::nullopt) {
  int64_t num_blocks = 0, page = 0, blk_stride = 0;
  check_ink_k8v4_cache(k_cache, v_cache, "attn_rel_k8v4_dec_forward", num_blocks, page, blk_stride);
  const int64_t T_total = q.size(0);
  const int64_t B = cache_seqlens.size(0);
  if (T_total == 0 || B == 0) return;

  const bool use_exact = exact_map.has_value() && exact_map->defined() && exact_map->numel() > 0 &&
                         exact_sig.has_value() && exact_sig->defined() && exact_sig->numel() > 0 &&
                         exact_v.has_value() && exact_v->defined() && exact_v->numel() > 0;
  const int* em_p = use_exact ? exact_map->data_ptr<int>() : nullptr;
  const uint64_t* es_p = use_exact ? reinterpret_cast<const uint64_t*>(exact_sig->data_ptr<int64_t>()) : nullptr;
  const uint8_t* ev_p = use_exact ? exact_v->data_ptr<uint8_t>() : nullptr;

  const at::cuda::CUDAGuard guard(q.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int E_pad = (int)rel_logits.size(2);
  const int E = E_pad - 256;
  const int pshift = page_shift_of((int)page);
  const float sl2 = (float)(softmax_scale * 256.0 * (double)LOG2E);
  const float vsc_final = use_h32 ? INV_SQRT32 : 1.0f;
  const bool rel_al4 = (((uintptr_t)rel_logits.data_ptr() & 3u) == 0u) && ((rel_logits.stride(0) & 1) == 0) && ((rel_logits.stride(1) & 1) == 0);
  const bool gate_al4 = (((uintptr_t)gate.data_ptr() & 3u) == 0u) && ((gate.stride(0) & 1) == 0);
  const bool q_al16 = (((uintptr_t)q.data_ptr() & 15u) == 0u) && ((q.stride(0) & 7) == 0) && ((q.stride(1) & 7) == 0);

  const int max_nr = (int)max_query_len * G_INK;
  const int m_warps = (max_nr <= 8) ? 1 : ((max_nr <= 16) ? 2 : 3);
  const int t_warps = (m_warps == 1 && num_splits == 1) ? 2 : 1;
  const int r_cta = 8 * m_warps;
  const int num_m_tiles = (max_nr + r_cta - 1) / r_cta;

  auto launch = [&](auto mw_tag, auto tw_tag, auto h_tag, auto e_tag) {
    constexpr int MW = decltype(mw_tag)::value;
    constexpr int TW = decltype(tw_tag)::value;
    constexpr bool H = decltype(h_tag)::value;
    constexpr bool EX = decltype(e_tag)::value;
    constexpr int smem = DecSM<MW, TW>::TOTAL;
    auto kern = k_rel_k8v4_dec<MW, TW, H, EX>;
    if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    dim3 grid((unsigned)num_splits, (unsigned)(num_m_tiles * HKV_INK), (unsigned)B);
    kern<<<grid, 32 * MW * TW, smem, st>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        k_cache.data_ptr<uint8_t>(), blk_stride, em_p, es_p, ev_p,
        reinterpret_cast<const __half*>(rel_logits.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        num_splits > 1 ? o_part.data_ptr<float>() : nullptr,
        num_splits > 1 ? reinterpret_cast<float2*>(ml_part.data_ptr<float>()) : nullptr,
        block_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(),
        E, E_pad, (int)page, pshift, (int)block_table.size(1),
        (int)num_actual_tokens, (int)num_splits,
        q.stride(0), q.stride(1), rel_logits.stride(0), rel_logits.stride(1),
        block_table.stride(0), gate.stride(0), sinks.stride(0),
        sl2, vsc_final, rel_al4, gate_al4, q_al16);
  };

  auto dispatch_he = [&](auto mw_tag, auto tw_tag) {
    if (use_h32 && use_exact) launch(mw_tag, tw_tag, std::true_type{}, std::true_type{});
    else if (use_h32) launch(mw_tag, tw_tag, std::true_type{}, std::false_type{});
    else if (use_exact) launch(mw_tag, tw_tag, std::false_type{}, std::true_type{});
    else launch(mw_tag, tw_tag, std::false_type{}, std::false_type{});
  };
  if (m_warps == 1 && t_warps == 2) dispatch_he(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
  else if (m_warps == 1) dispatch_he(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
  else if (m_warps == 2) dispatch_he(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
  else dispatch_he(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});

  if (num_splits > 1) {
    dim3 cgrid((unsigned)T_total, (unsigned)HQ_INK);
    if (use_h32) {
      k_rel_k8v4_combine<true><<<cgrid, 32, 0, st>>>(
          o_part.data_ptr<float>(), reinterpret_cast<const float2*>(ml_part.data_ptr<float>()),
          reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()), nullptr,
          (int)num_actual_tokens, (int)num_splits, gate.stride(0), sinks.stride(0), vsc_final, gate_al4);
    } else {
      k_rel_k8v4_combine<false><<<cgrid, 32, 0, st>>>(
          o_part.data_ptr<float>(), reinterpret_cast<const float2*>(ml_part.data_ptr<float>()),
          reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
          reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
          reinterpret_cast<__half*>(out.data_ptr<at::Half>()), nullptr,
          (int)num_actual_tokens, (int)num_splits, gate.stride(0), sinks.stride(0), vsc_final, gate_al4);
    }
  } else if (num_actual_tokens < T_total) {
    cudaMemsetAsync(
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()) + (size_t)num_actual_tokens * HQ_INK * HD,
        0, (size_t)(T_total - num_actual_tokens) * HQ_INK * HD * sizeof(__half), st);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "attn_rel_k8v4_dec_forward: launch failed");
}

void attn_rel_k8v4_pf_wmma_forward(
    torch::Tensor q, torch::Tensor r, torch::Tensor rel_proj,
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor gate, torch::Tensor sinks, torch::Tensor out,
    torch::Tensor block_table, torch::Tensor cache_seqlens, torch::Tensor cu_seqlens_q,
    int64_t max_query_len, int64_t num_actual_tokens, double softmax_scale, bool use_h32,
    c10::optional<torch::Tensor> exact_map = c10::nullopt,
    c10::optional<torch::Tensor> exact_sig = c10::nullopt,
    c10::optional<torch::Tensor> exact_v = c10::nullopt) {
  int64_t num_blocks = 0, page = 0, blk_stride = 0;
  check_ink_k8v4_cache(k_cache, v_cache, "attn_rel_k8v4_pf_wmma_forward", num_blocks, page, blk_stride);
  const int64_t B = cache_seqlens.size(0);
  if (B == 0 || num_actual_tokens <= 0) {
    if (out.numel() > 0) out.zero_();
    return;
  }
  const bool use_exact = exact_map.has_value() && exact_map->defined() && exact_map->numel() > 0 &&
                         exact_sig.has_value() && exact_sig->defined() && exact_sig->numel() > 0 &&
                         exact_v.has_value() && exact_v->defined() && exact_v->numel() > 0;
  const int* em_p = use_exact ? exact_map->data_ptr<int>() : nullptr;
  const uint64_t* es_p = use_exact ? reinterpret_cast<const uint64_t*>(exact_sig->data_ptr<int64_t>()) : nullptr;
  const uint8_t* ev_p = use_exact ? exact_v->data_ptr<uint8_t>() : nullptr;

  const at::cuda::CUDAGuard guard(q.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int E = (int)rel_proj.size(1);
  const int pshift = page_shift_of((int)page);
  const bool gate_al4 = (((uintptr_t)gate.data_ptr() & 3u) == 0u) && ((gate.stride(0) & 1) == 0);

  auto run = [&](auto h_tag, auto e_tag) {
    constexpr bool H = decltype(h_tag)::value;
    constexpr bool EX = decltype(e_tag)::value;
    constexpr int NTT = 2, BN = 32, MINB = 1;
    using SM = WmmaK8V4Smem<NTT, BN>;
    constexpr size_t smem = SM::TOTAL;
    auto kern = k_ink_k8v4_pf_wmma<H, EX, NTT, BN, MINB>;
    static bool attr_set[16] = {false};
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || !attr_set[dev]) {
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
      if (dev >= 0 && dev < 16) attr_set[dev] = true;
    }
    const unsigned num_m_tiles = (unsigned)((max_query_len + SM::BM - 1) / SM::BM);
    dim3 grid(num_m_tiles, (unsigned)HKV_INK, (unsigned)B);
    kern<<<grid, SM::NT, smem, st>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(r.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(rel_proj.data_ptr<at::Half>()),
        k_cache.data_ptr<uint8_t>(), blk_stride, em_p, es_p, ev_p,
        block_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(),
        reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sinks.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        q.stride(0), r.stride(0), block_table.stride(0), gate.stride(0), sinks.stride(0),
        (int)page, pshift, (int)block_table.size(1), (int)num_actual_tokens,
        E, (float)softmax_scale, gate_al4);
  };
  if (use_h32 && use_exact) run(std::true_type{}, std::true_type{});
  else if (use_h32) run(std::true_type{}, std::false_type{});
  else if (use_exact) run(std::false_type{}, std::true_type{});
  else run(std::false_type{}, std::false_type{});

  if (num_actual_tokens < out.size(0)) {
    cudaMemsetAsync(
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()) + (size_t)num_actual_tokens * HQ_INK * HD,
        0, (size_t)(out.size(0) - num_actual_tokens) * HQ_INK * HD * sizeof(__half), st);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "attn_rel_k8v4_pf_wmma_forward: launch failed");
}

void dfly2_k8v4_ctx_attn_forward(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor rel_all, torch::Tensor out, c10::optional<torch::Tensor> lse_out,
    torch::Tensor block_table, torch::Tensor ctx_lens, torch::Tensor anchor_pos,
    torch::Tensor o_part, torch::Tensor ml_part,
    int64_t Q, int64_t slot_fixed, double softmax_scale, int64_t num_splits, bool use_h32,
    c10::optional<torch::Tensor> exact_map = c10::nullopt,
    c10::optional<torch::Tensor> exact_sig = c10::nullopt,
    c10::optional<torch::Tensor> exact_v = c10::nullopt) {
  int64_t num_blocks = 0, page = 0, blk_stride = 0;
  check_ink_k8v4_cache(k_cache, v_cache, "dfly2_k8v4_ctx_attn_forward", num_blocks, page, blk_stride);
  const int64_t B = ctx_lens.size(0);
  if (B == 0) return;

  const bool use_exact = exact_map.has_value() && exact_map->defined() && exact_map->numel() > 0 &&
                         exact_sig.has_value() && exact_sig->defined() && exact_sig->numel() > 0 &&
                         exact_v.has_value() && exact_v->defined() && exact_v->numel() > 0;
  const int* em_p = use_exact ? exact_map->data_ptr<int>() : nullptr;
  const uint64_t* es_p = use_exact ? reinterpret_cast<const uint64_t*>(exact_sig->data_ptr<int64_t>()) : nullptr;
  const uint8_t* ev_p = use_exact ? exact_v->data_ptr<uint8_t>() : nullptr;
  float* lse_p = (lse_out.has_value() && lse_out->defined() && lse_out->numel() > 0) ? lse_out->data_ptr<float>() : nullptr;

  const at::cuda::CUDAGuard guard(q.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int pshift = page_shift_of((int)page);
  const float sl2 = (float)(softmax_scale * 256.0 * (double)LOG2E);
  const float vsc_final = use_h32 ? INV_SQRT32 : 1.0f;

  auto run = [&](auto mw_tag, auto h_tag, auto e_tag) {
    constexpr int MW = decltype(mw_tag)::value;
    constexpr bool H = decltype(h_tag)::value;
    constexpr bool EX = decltype(e_tag)::value;
    constexpr int smem = DecSM<MW, 1>::TOTAL;
    dim3 grid((unsigned)num_splits, (unsigned)HKV_INK, (unsigned)B);
    k_dfly2_k8v4_ctx_attn<MW, 1, H, EX><<<grid, 32 * MW, smem, st>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        k_cache.data_ptr<uint8_t>(), blk_stride, em_p, es_p, ev_p,
        reinterpret_cast<const __half*>(rel_all.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), lse_p,
        num_splits > 1 ? o_part.data_ptr<float>() : nullptr,
        num_splits > 1 ? reinterpret_cast<float2*>(ml_part.data_ptr<float>()) : nullptr,
        block_table.data_ptr<int>(), ctx_lens.data_ptr<int>(), anchor_pos.data_ptr<int>(),
        (int)Q, (int)slot_fixed, (int)page, pshift, (int)block_table.size(1),
        (int)num_splits, block_table.stride(0), sl2, vsc_final);
  };

  auto dispatch_he = [&](auto mw_tag) {
    if (use_h32 && use_exact) run(mw_tag, std::true_type{}, std::true_type{});
    else if (use_h32) run(mw_tag, std::true_type{}, std::false_type{});
    else if (use_exact) run(mw_tag, std::false_type{}, std::true_type{});
    else run(mw_tag, std::false_type{}, std::false_type{});
  };
  if (Q * G_INK <= 8) dispatch_he(std::integral_constant<int, 1>{});
  else dispatch_he(std::integral_constant<int, 3>{});

  if (num_splits > 1) {
    dim3 cgrid((unsigned)(B * Q), (unsigned)HQ_INK);
    if (use_h32) {
      k_rel_k8v4_combine<true><<<cgrid, 32, 0, st>>>(
          o_part.data_ptr<float>(), reinterpret_cast<const float2*>(ml_part.data_ptr<float>()),
          nullptr, nullptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()), lse_p,
          (int)(B * Q), (int)num_splits, 0, 0, vsc_final, true);
    } else {
      k_rel_k8v4_combine<false><<<cgrid, 32, 0, st>>>(
          o_part.data_ptr<float>(), reinterpret_cast<const float2*>(ml_part.data_ptr<float>()),
          nullptr, nullptr, reinterpret_cast<__half*>(out.data_ptr<at::Half>()), lse_p,
          (int)(B * Q), (int)num_splits, 0, 0, vsc_final, true);
    }
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "dfly2_k8v4_ctx_attn_forward: launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("k8v4_scatter_write", &k8v4_scatter_write, "Scatter post-conv K/V into K8V4 paged cache (+ H32 & ExactVPool)");
  m.def("attn_rel_k8v4_dec_forward", &attn_rel_k8v4_dec_forward, "Volta sm_70 K8V4 relative-bias decode/verify attention");
  m.def("attn_rel_k8v4_pf_wmma_forward", &attn_rel_k8v4_pf_wmma_forward, "Volta sm_70 K8V4 WMMA on-the-fly rel-bias prefill");
  m.def("dfly2_k8v4_ctx_attn_forward", &dfly2_k8v4_ctx_attn_forward, "Volta sm_70 K8V4 DFly2 shared-KV context attention");
}
