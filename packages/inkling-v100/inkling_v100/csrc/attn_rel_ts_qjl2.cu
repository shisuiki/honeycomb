// SPDX-License-Identifier: Apache-2.0
// attn_rel_ts_qjl2.cu - Zero-spill Volta (sm_70) Tiered Two-Stage QJL2 + K6V4 paged KV cache &
// relative-bias attention kernels (scatter-write, HMMA.884 Stage-1 scorer, gen-pinned 3-zone
// hot-page LRU + PCIe miss fetch, T_WARPS=4/2 hybrid HMMA.884 decode/verify, WMMA prefill, and
// DFly2-KV ctx attn) for Inkling-2-Mini global layers (L5, L11, L17, L23; HD=128, H_kv=2, G=3, H_q=6).
//
// Tier-0 (GPU VRAM Stage-1 Index inside standard kv_cache [num_blocks, 2, page, H_kv=2, 40] uint8):
//   Total: 160 B/tok (3.20x denser than 512 B/tok FP8; exact 3.00x hybrid 64/192; 6.0x with ELR!).
//   Physical block `pg` (blk_stride = 160 * page, always 16B-aligned for page % 16 == 0):
//     Region 0 (K_lm1,  offset 0):          [page, 2, 16] uint8   1-bit sign of H_128(D_K k)         (32 B/tok)
//     Region 1 (K_qjl1, offset 32 * page):  [page, 2, 16] uint8   1-bit sign of H_128(D_QJL r_rot)   (32 B/tok)
//     Region 2 (V_2b,   offset 64 * page):  [page, 2, 32] uint8   2-bit Lloyd-Max of H_128(D_V v)    (64 B/tok)
//     Region 3 (meta,   offset 128 * page): [page, 2, 8]  __half  [k_rms, k_res_sc, v_rms, ...]      (32 B/tok)
//
// Tier-1 (GPU Hot-Page K6V4 3-Zone Generation-Pinned LRU Cache) &
// Tier-2 (Zero-Copy Mapped Pinned Host-RAM K6V4 Mirror via cudaHostAllocMapped):
//   Indexed PER (sub_id, h): sub_h_id = (pg * (page >> 4) + (off >> 4)) * 2 + h!
//   Per-(sub_id, h) K6V4 layout (PT=16 tokens, SUB_BYTES = 2688 B = 168 uint4s, 16B-aligned):
//     Offset 0:    K4_hi   [16, 64] uint8  (1024 B)
//     Offset 1024: K2_lo   [16, 32] uint8  (512 B)
//     Offset 1536: V4      [16, 64] uint8  (1024 B)
//     Offset 2560: KV_meta [16, 4]  __half (128 B: [k_rms, v_rms, 0, 0])
//   Per-head indexing halves PCIe miss traffic (2.625 KB vs 5.25 KB) and doubles hot-cache utility!
//   Zero CPU sync, 100% CUDA-graph safe, 64-bit K_lm1 signature verified on every hit!

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

using namespace nvcuda;

namespace {

constexpr int HD = 128;
constexpr int HALF_B = 40;        // 160 B/tok = 2 * 2 * 40
constexpr int TILE = 32;
constexpr int PT = 16;            // Stage-1 page size (16 tokens/sub-page)
constexpr int SUB_BYTES = 2688;   // 16 * 168 B per-(sub_id, h) K6V4 slab (168 uint4s)
constexpr int G_INK = 3;
constexpr int HQ_INK = 6;
constexpr int HKV_INK = 2;
constexpr int D_REL = 16;
constexpr int E_REL_GLOB = 1024;
constexpr int QS = HD + 8;        // 136 halfs (272 B)
constexpr int PS = TILE + 8;      // 40 halfs (80 B)
constexpr int LDK = HD + 8;       // 136 halfs (272 B)
constexpr int TBS = 256;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
constexpr float INV_SQRT128 = 0.08838834764831845f;

// Exact sphere S^{127} Lloyd-Max constants (verified via kv_methods.compute_sphere_lloyd_max)
constexpr float C_LM1_F32 = 0.7994444f;       // Exact S^{127} 1-bit Lloyd-Max centroid
constexpr float C_QJL_FAC = 0.110778366f;     // Exact sqrt(pi / (2 * 128))
constexpr float C_V2_BND = 0.9786766f;        // Exact S^{127} 2-bit Lloyd-Max boundary
constexpr uint16_t C_V2_LO_H16 = 0x373du;     // 0.4523566f in FP16
constexpr uint16_t C_V2_HI_H16 = 0x3e05u;     // 1.5049965f in FP16

__device__ __constant__ uint16_t C_LUT6_H16[32] = {
    0x27acu, 0x2dc5u, 0x30d4u, 0x32cbu, 0x3464u, 0x3565u, 0x366bu, 0x3774u,
    0x3841u, 0x38cbu, 0x3957u, 0x39e7u, 0x3a7au, 0x3b11u, 0x3bacu, 0x3c26u,
    0x3c79u, 0x3ccfu, 0x3d29u, 0x3d86u, 0x3de8u, 0x3e50u, 0x3ebdu, 0x3f33u,
    0x3fb1u, 0x401du, 0x406au, 0x40c0u, 0x4124u, 0x419du, 0x423cu, 0x432fu,
};

__device__ __constant__ float C_LUT6_F32[32] = {
    0.0299725f, 0.0901607f, 0.1509166f, 0.2123216f, 0.2743755f, 0.3372397f, 0.4010772f, 0.4658879f,
    0.5318324f, 0.5990744f, 0.6676137f, 0.7376099f, 0.8093866f, 0.8831084f, 0.9589336f, 1.0371852f,
    1.1181861f, 1.2022588f, 1.2897254f, 1.3810627f, 1.4769140f, 1.5779209f, 1.6850275f, 1.7995117f,
    1.9229428f, 2.0575116f, 2.2064455f, 2.3746119f, 2.5699029f, 2.8068285f, 3.1164274f, 3.5927253f,
};

__device__ __constant__ float C_BND6_F32[32] = {
    0.0600666f, 0.1205387f, 0.1816191f, 0.2433485f, 0.3058076f, 0.3691584f, 0.4334825f, 0.4988602f,
    0.5654534f, 0.6333441f, 0.7026117f, 0.7734982f, 0.8462475f, 0.9210210f, 0.9980594f, 1.0776857f,
    1.1602225f, 1.2459922f, 1.3353941f, 1.4289885f, 1.5274174f, 1.6314741f, 1.7422695f, 1.8612272f,
    1.9902272f, 2.1319785f, 2.2905288f, 2.4722574f, 2.6883657f, 2.9616280f, 3.3545763f, 1e30f,
};

__device__ __constant__ uint16_t C_LUT4_H16[8] = {
    0x300du, 0x3621u, 0x3931u, 0x3b73u, 0x3cf7u, 0x3e63u, 0x4014u, 0x415eu,
};

__device__ __constant__ float C_LUT4_F32[8] = {
    0.1265683f, 0.3829876f, 0.6489254f, 0.9312544f, 1.2408714f, 1.5970197f, 2.0388503f, 2.6826563f,
};

__device__ __constant__ float C_BND4_F32[8] = {
    0.2547779f, 0.5159565f, 0.7900899f, 1.0860629f, 1.4189456f, 1.8179350f, 2.3607533f, 1e30f,
};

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

__device__ __forceinline__ uint8_t ldg1(const void* p) {
  unsigned short v;
  asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(p));
  return (uint8_t)v;
}

__device__ __forceinline__ uint64_t ldg64(const void* p) {
  uint64_t v;
  asm volatile("ld.global.nc.u64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint64_t encode_sig(uint64_t raw) { return raw ? raw : 1ULL; }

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

__device__ __forceinline__ unsigned rademacher4_bits(uint32_t seed, int h, int lane) {
  unsigned x = seed ^ ((unsigned)h * 0x9E3779B1u) ^ ((unsigned)lane * 0x85EBCA6Bu);
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x & 0xFu;
}

__device__ __forceinline__ void apply_signs4(float& f0, float& f1, float& f2, float& f3, unsigned bits4) {
  if (bits4 & 1u) f0 = -f0;
  if (bits4 & 2u) f1 = -f1;
  if (bits4 & 4u) f2 = -f2;
  if (bits4 & 8u) f3 = -f3;
}

template <bool NORMALIZE = true>
__device__ __forceinline__ void fwht128_warp(float& a0, float& a1, float& a2, float& a3, int lane) {
  { float t0 = a0 + a1, t1 = a0 - a1, t2 = a2 + a3, t3 = a2 - a3; a0 = t0; a1 = t1; a2 = t2; a3 = t3; }
  { float t0 = a0 + a2, t2 = a0 - a2, t1 = a1 + a3, t3 = a1 - a3; a0 = t0; a1 = t1; a2 = t2; a3 = t3; }
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    auto step = [&](float& v) {
      const float p = __shfl_xor_sync(0xffffffffu, v, mask);
      v = hi ? (p - v) : (v + p);
    };
    step(a0); step(a1); step(a2); step(a3);
  }
  if constexpr (NORMALIZE) {
    a0 *= INV_SQRT128; a1 *= INV_SQRT128; a2 *= INV_SQRT128; a3 *= INV_SQRT128;
  }
}

__device__ __forceinline__ void sign4_to_h2(unsigned s4, unsigned& b0, unsigned& b1) {
  const unsigned e0 = 0x3C00u | ((s4 & 1u) << 15);
  const unsigned e1 = 0x3C00u | ((s4 & 2u) << 14);
  const unsigned e2 = 0x3C00u | ((s4 & 4u) << 13);
  const unsigned e3 = 0x3C00u | ((s4 & 8u) << 12);
  b0 = e0 | (e1 << 16);
  b1 = e2 | (e3 << 16);
}

__device__ __forceinline__ void v2x4_to_h2(unsigned c8, unsigned& b0, unsigned& b1) {
  auto dec1 = [](unsigned c2) -> unsigned {
    const unsigned mag = (c2 & 1u) ? (unsigned)C_V2_HI_H16 : (unsigned)C_V2_LO_H16;
    return mag | ((c2 & 2u) << 14);
  };
  b0 = dec1(c8 & 3u) | (dec1((c8 >> 2) & 3u) << 16);
  b1 = dec1((c8 >> 4) & 3u) | (dec1((c8 >> 6) & 3u) << 16);
}

__device__ __forceinline__ void k6x4_to_h2(unsigned hi16, unsigned lo8, unsigned lut6_mag_reg,
                                           unsigned& b0, unsigned& b1) {
  auto dec1 = [&](unsigned h4, unsigned l2) -> unsigned {
    const unsigned mag_idx = ((h4 & 7u) << 2) | (l2 & 3u);
    const unsigned mag = __shfl_sync(0xffffffffu, lut6_mag_reg, mag_idx);
    return mag ^ ((h4 & 8u) << 12);
  };
  b0 = dec1(hi16 & 0xFu, lo8) | (dec1((hi16 >> 4) & 0xFu, lo8 >> 2) << 16);
  b1 = dec1((hi16 >> 8) & 0xFu, lo8 >> 4) | (dec1((hi16 >> 12) & 0xFu, lo8 >> 6) << 16);
}

__device__ __forceinline__ void v4x4_to_h2(unsigned v16, unsigned lut4_mag_reg, unsigned& b0, unsigned& b1) {
  auto dec1 = [&](unsigned v4) -> unsigned {
    const unsigned mag = __shfl_sync(0xffffffffu, lut4_mag_reg, v4 & 7u);
    return mag ^ ((v4 & 8u) << 12);
  };
  b0 = dec1(v16 & 0xFu) | (dec1((v16 >> 4) & 0xFu) << 16);
  b1 = dec1((v16 >> 8) & 0xFu) | (dec1((v16 >> 12) & 0xFu) << 16);
}

__device__ __forceinline__ unsigned quant_k6_code(float z, float bnd6_reg) {
  const unsigned sgn = (z < 0.0f) ? 32u : 0u;
  const float a = fabsf(z);
  unsigned lo = (a >= __shfl_sync(0xffffffffu, bnd6_reg, 15)) ? 16u : 0u;
  lo += (a >= __shfl_sync(0xffffffffu, bnd6_reg, lo + 7u)) ? 8u : 0u;
  lo += (a >= __shfl_sync(0xffffffffu, bnd6_reg, lo + 3u)) ? 4u : 0u;
  lo += (a >= __shfl_sync(0xffffffffu, bnd6_reg, lo + 1u)) ? 2u : 0u;
  lo += (a >= __shfl_sync(0xffffffffu, bnd6_reg, lo)) ? 1u : 0u;
  return sgn | lo;
}

__device__ __forceinline__ unsigned quant_v4_code(float z, float bnd4_reg) {
  const unsigned sgn = (z < 0.0f) ? 8u : 0u;
  const float a = fabsf(z);
  unsigned lo = (a >= __shfl_sync(0xffffffffu, bnd4_reg, 3)) ? 4u : 0u;
  lo += (a >= __shfl_sync(0xffffffffu, bnd4_reg, lo + 1u)) ? 2u : 0u;
  lo += (a >= __shfl_sync(0xffffffffu, bnd4_reg, lo)) ? 1u : 0u;
  return sgn | lo;
}

// Lock-free generation-pinned 3-zone slot allocator (2-phase -cur_gen eviction guard!)
__device__ __forceinline__ int alloc_hot_slot_single(
    int sub_h_id, int zone, int z_base, int z_size, int cur_gen,
    int* __restrict__ hot_map, int* __restrict__ hot_owner,
    uint64_t* __restrict__ hot_sig, int* __restrict__ hot_ref, int* __restrict__ hot_cursors) {
  if (z_size <= 0) return -1;
  int new_slot = -1;
  if (cur_gen == 0) {
    const unsigned ticket = (unsigned)atomicAdd(&hot_cursors[zone], 1);
    new_slot = z_base + (int)(ticket % (unsigned)z_size);
    hot_sig[new_slot] = 0ULL;
    __threadfence();
    const int old_sub = atomicExch(&hot_owner[new_slot], sub_h_id);
    if (old_sub >= 0 && old_sub != sub_h_id) {
      atomicCAS(&hot_map[old_sub], new_slot, -1);
    }
    hot_ref[new_slot] = 0;
    __threadfence();
    return new_slot;
  }
  for (int pass = 0; pass < 2 && new_slot < 0; pass++) {
    for (int step = 0; step < z_size; step++) {
      const unsigned ticket = (unsigned)atomicAdd(&hot_cursors[zone], 1);
      const int cand = z_base + (int)(ticket % (unsigned)z_size);
      const int r = atomicAdd(&hot_ref[cand], 0);
      if (r < 0 || r == cur_gen) continue;
      if (pass == 0 && zone == 2 && r == cur_gen - 1) {
        atomicCAS(&hot_ref[cand], r, 0);
        continue;
      }
      if (atomicCAS(&hot_ref[cand], r, -cur_gen) == r) {
        new_slot = cand;
        break;
      }
    }
  }
  if (new_slot < 0) return -1;
  hot_sig[new_slot] = 0ULL;
  __threadfence();
  const int old_sub = atomicExch(&hot_owner[new_slot], sub_h_id);
  if (old_sub >= 0 && old_sub != sub_h_id) {
    atomicCAS(&hot_map[old_sub], new_slot, -1);
  }
  __threadfence();
  atomicExch(&hot_ref[new_slot], cur_gen);
  return new_slot;
}

// ============================================================================
// Op 1: ts_qjl2_scatter_write (1 CTA = 128 threads = 4 warps/tok: K0, K1, V0, V1)
// ============================================================================
__global__ void __launch_bounds__(128)
k_ink_ts_qjl2_scatter_write(
    const __half* __restrict__ k_in,     // [T, H_kv=2, 128] fp16
    const __half* __restrict__ v_in,     // [T, H_kv=2, 128] fp16
    uint8_t* __restrict__ kv_base,       // [num_blocks, 2, page, 2, 40] uint8
    const int64_t* __restrict__ kv_slots,
    const int64_t* __restrict__ positions,
    const int* __restrict__ token_seq_lens,
    uint8_t* __restrict__ host_k6v4,
    uint8_t* __restrict__ hot_k6v4,
    int* __restrict__ hot_map,
    int* __restrict__ hot_owner,
    uint64_t* __restrict__ hot_sig,
    int* __restrict__ hot_ref,
    int* __restrict__ hot_cursors,
    int64_t blk_stride, int64_t max_slots, int page,
    int sinks, int recent, int n_sink_slots, int n_rec_slots,
    uint32_t seed_k, uint32_t seed_qjl, uint32_t seed_v) {
  __shared__ int s_hslot[HKV_INK];

  const int t = (int)blockIdx.x;
  const int warp = threadIdx.x >> 5;   // 0=K0, 1=K1, 2=V0, 3=V1
  const int lane = threadIdx.x & 31;
  const int64_t slot = kv_slots[t];
  const bool valid = (slot >= 0 && slot < max_slots);
  const int64_t blk = valid ? (slot / page) : 0;
  const int64_t off = valid ? (slot - blk * page) : 0;
  const int sub_per_blk = page >> 4;
  const int sub_id = valid ? ((int)blk * sub_per_blk + (int)(off >> 4)) : 0;
  const int sub_off = (int)(off & 15);
  uint8_t* blk_ptr = kv_base + blk * blk_stride;

  uint16_t k6_hi_h = 0u;
  uint8_t k6_lo_b = 0u;
  __half k_rms_h = __float2half_rn(0.f);

  if (warp < HKV_INK) {
    const int h = warp;
    int hslot = -1;
    if (valid) {
      const int sub_h_id = sub_id * HKV_INK + h;
      uint8_t* host_sub = host_k6v4 + (int64_t)sub_h_id * SUB_BYTES;

      const __half* src = k_in + ((int64_t)t * HKV_INK + h) * HD + lane * 4;
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(src));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(src + 2));
      float a0 = f01.x, a1 = f01.y, a2 = f23.x, a3 = f23.y;

      float n2 = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)));
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, d);
      k_rms_h = __float2half_rn(sqrtf(n2 * (1.0f / 128.0f)));
      const float k_rms_q = __half2float(k_rms_h);
      const float inv_rms = (k_rms_q > 1e-12f) ? (1.0f / k_rms_q) : 0.f;

      apply_signs4(a0, a1, a2, a3, rademacher4_bits(seed_k, h, lane));
      fwht128_warp<true>(a0, a1, a2, a3, lane);

      // 1. K6 -> mapped host_k6v4[sub_h_id]
      const float bnd6_reg = C_BND6_F32[lane];
      const unsigned c0 = quant_k6_code(a0 * inv_rms, bnd6_reg);
      const unsigned c1 = quant_k6_code(a1 * inv_rms, bnd6_reg);
      const unsigned c2 = quant_k6_code(a2 * inv_rms, bnd6_reg);
      const unsigned c3 = quant_k6_code(a3 * inv_rms, bnd6_reg);
      const unsigned h0 = ((c0 & 32u) >> 2) | ((c0 & 31u) >> 2);
      const unsigned h1 = ((c1 & 32u) >> 2) | ((c1 & 31u) >> 2);
      const unsigned h2 = ((c2 & 32u) >> 2) | ((c2 & 31u) >> 2);
      const unsigned h3 = ((c3 & 32u) >> 2) | ((c3 & 31u) >> 2);
      k6_hi_h = (uint16_t)((h0 | (h1 << 4)) | ((h2 | (h3 << 4)) << 8));
      k6_lo_b = (uint8_t)((c0 & 3u) | ((c1 & 3u) << 2) | ((c2 & 3u) << 4) | ((c3 & 3u) << 6));
      *reinterpret_cast<uint16_t*>(host_sub + sub_off * 64 + lane * 2) = k6_hi_h;
      host_sub[1024 + sub_off * 32 + lane] = k6_lo_b;
      if (lane == 0) reinterpret_cast<__half*>(host_sub + 2560 + sub_off * 8)[0] = k_rms_h;

      // 2. K_lm1 + K_qjl1 -> Tier-0 VRAM kv_cache
      const float c1_rms = C_LM1_F32 * k_rms_q;
      const unsigned lm4 = ((a0 < 0.f) ? 1u : 0u) | ((a1 < 0.f) ? 2u : 0u)
                         | ((a2 < 0.f) ? 4u : 0u) | ((a3 < 0.f) ? 8u : 0u);
      float r0 = a0 - ((a0 < 0.f) ? -c1_rms : c1_rms);
      float r1 = a1 - ((a1 < 0.f) ? -c1_rms : c1_rms);
      float r2 = a2 - ((a2 < 0.f) ? -c1_rms : c1_rms);
      float r3 = a3 - ((a3 < 0.f) ? -c1_rms : c1_rms);
      float rn2 = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) rn2 += __shfl_xor_sync(0xffffffffu, rn2, d);
      const __half k_res_sc_h = __float2half_rn(sqrtf(rn2) * C_QJL_FAC);

      apply_signs4(r0, r1, r2, r3, rademacher4_bits(seed_qjl, h, lane));
      fwht128_warp<true>(r0, r1, r2, r3, lane);
      const unsigned qj4 = ((r0 < 0.f) ? 1u : 0u) | ((r1 < 0.f) ? 2u : 0u)
                         | ((r2 < 0.f) ? 4u : 0u) | ((r3 < 0.f) ? 8u : 0u);

      const unsigned lm4_p = __shfl_xor_sync(0xffffffffu, lm4, 1);
      const unsigned qj4_p = __shfl_xor_sync(0xffffffffu, qj4, 1);
      const unsigned lm_byte = lm4 | (lm4_p << 4);
      const unsigned qj_byte = qj4 | (qj4_p << 4);
      if ((lane & 1) == 0) {
        blk_ptr[(off * HKV_INK + h) * 16 + (lane >> 1)] = (uint8_t)lm_byte;
        blk_ptr[(int64_t)page * HKV_INK * 16 + (off * HKV_INK + h) * 16 + (lane >> 1)] = (uint8_t)qj_byte;
      }
      if (lane == 0) {
        __half* mp = reinterpret_cast<__half*>(blk_ptr + (int64_t)page * HKV_INK * 64 + (off * HKV_INK + h) * 16);
        mp[0] = k_rms_h;
        mp[1] = k_res_sc_h;
      }

      // Build 64-bit K_lm1 signature (bytes 0..7 = even lanes 0,2,4,6,8,10,12,14)
      const unsigned b0 = lm_byte;
      const unsigned b1 = __shfl_sync(0xffffffffu, lm_byte, 2);
      const unsigned b2 = __shfl_sync(0xffffffffu, lm_byte, 4);
      const unsigned b3 = __shfl_sync(0xffffffffu, lm_byte, 6);
      const unsigned b4 = __shfl_sync(0xffffffffu, lm_byte, 8);
      const unsigned b5 = __shfl_sync(0xffffffffu, lm_byte, 10);
      const unsigned b6 = __shfl_sync(0xffffffffu, lm_byte, 12);
      const unsigned b7 = __shfl_sync(0xffffffffu, lm_byte, 14);
      if (lane == 0) {
        const uint64_t lo32 = (uint64_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        const uint64_t hi32 = (uint64_t)(b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        const uint64_t k0_sig = encode_sig(lo32 | (hi32 << 32));

        const int pos = (positions != nullptr) ? (int)positions[t] : 0;
        const bool is_sink = (sinks > 0) && (pos >= 0) && (pos < sinks);
        bool is_rec = false;
        if (!is_sink && recent > 0 && pos >= 0) {
          if (token_seq_lens == nullptr) is_rec = true;
          else {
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
            int cur = atomicAdd(&hot_map[sub_h_id], 0);
            while (cur < 0) {
              if (cur == -1) {
                const int prev = atomicCAS(&hot_map[sub_h_id], -1, -2);
                if (prev == -1) {
                  const int ns = alloc_hot_slot_single(sub_h_id, zone, z_base, z_size, 0,
                                                       hot_map, hot_owner, hot_sig, hot_ref, hot_cursors);
                  atomicExch(&hot_map[sub_h_id], ns);
                  cur = ns;
                  break;
                }
                cur = prev;
              } else {
                __nanosleep(32);
                cur = atomicAdd(&hot_map[sub_h_id], 0);
              }
            }
            hslot = cur;
            if (hslot >= 0 && sub_off == 0) hot_sig[hslot] = k0_sig;
          }
        } else if (sub_off == 0) {
          const int old_s = atomicExch(&hot_map[sub_h_id], -1);
          if (old_s >= 0) atomicCAS(&hot_owner[old_s], sub_h_id, -1);
        }
        s_hslot[h] = hslot;
      }
    } else if (lane == 0) {
      s_hslot[h] = -1;
    }
  }

  __syncthreads();

  if (warp < HKV_INK) {
    const int hslot = s_hslot[warp];
    if (valid && hslot >= 0) {
      uint8_t* hot_sub = hot_k6v4 + (int64_t)hslot * SUB_BYTES;
      *reinterpret_cast<uint16_t*>(hot_sub + sub_off * 64 + lane * 2) = k6_hi_h;
      hot_sub[1024 + sub_off * 32 + lane] = k6_lo_b;
      if (lane == 0) reinterpret_cast<__half*>(hot_sub + 2560 + sub_off * 8)[0] = k_rms_h;
    }
    return;
  }

  // Warps 2, 3: V0, V1 -> V_2b (VRAM) + V4 (host_k6v4 + optional hot_k6v4)
  if (valid) {
    const int h = warp - HKV_INK;
    const int sub_h_id = sub_id * HKV_INK + h;
    uint8_t* host_sub = host_k6v4 + (int64_t)sub_h_id * SUB_BYTES;
    const __half* src = v_in + ((int64_t)t * HKV_INK + h) * HD + lane * 4;
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(src));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(src + 2));
    float a0 = f01.x, a1 = f01.y, a2 = f23.x, a3 = f23.y;

    float n2 = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)));
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, d);
    const __half v_rms_h = __float2half_rn(sqrtf(n2 * (1.0f / 128.0f)));
    const float v_rms_q = __half2float(v_rms_h);
    const float inv_rms = (v_rms_q > 1e-12f) ? (1.0f / v_rms_q) : 0.f;

    apply_signs4(a0, a1, a2, a3, rademacher4_bits(seed_v, h, lane));
    fwht128_warp<true>(a0, a1, a2, a3, lane);

    // 1. V_2b -> VRAM kv_cache Region 2 & meta[2]
    const float z0 = a0 * inv_rms, z1 = a1 * inv_rms, z2 = a2 * inv_rms, z3 = a3 * inv_rms;
    const unsigned u0 = ((z0 < 0.f) ? 2u : 0u) | ((fabsf(z0) >= C_V2_BND) ? 1u : 0u);
    const unsigned u1 = ((z1 < 0.f) ? 2u : 0u) | ((fabsf(z1) >= C_V2_BND) ? 1u : 0u);
    const unsigned u2 = ((z2 < 0.f) ? 2u : 0u) | ((fabsf(z2) >= C_V2_BND) ? 1u : 0u);
    const unsigned u3 = ((z3 < 0.f) ? 2u : 0u) | ((fabsf(z3) >= C_V2_BND) ? 1u : 0u);
    blk_ptr[(int64_t)page * HKV_INK * 32 + (off * HKV_INK + h) * 32 + lane] =
        (uint8_t)(u0 | (u1 << 2) | (u2 << 4) | (u3 << 6));
    if (lane == 0) {
      reinterpret_cast<__half*>(blk_ptr + (int64_t)page * HKV_INK * 64 + (off * HKV_INK + h) * 16)[2] = v_rms_h;
    }

    // 2. V4 -> host_k6v4 & optional hot_k6v4
    const float bnd4_reg = C_BND4_F32[lane & 7];
    const unsigned v0 = quant_v4_code(z0, bnd4_reg);
    const unsigned v1 = quant_v4_code(z1, bnd4_reg);
    const unsigned v2 = quant_v4_code(z2, bnd4_reg);
    const unsigned v3 = quant_v4_code(z3, bnd4_reg);
    const uint16_t v4_h = (uint16_t)((v0 | (v1 << 4)) | ((v2 | (v3 << 4)) << 8));
    *reinterpret_cast<uint16_t*>(host_sub + 1536 + sub_off * 64 + lane * 2) = v4_h;
    if (lane == 0) reinterpret_cast<__half*>(host_sub + 2560 + sub_off * 8)[1] = v_rms_h;

    const int hslot = s_hslot[h];
    if (hslot >= 0) {
      uint8_t* hot_sub = hot_k6v4 + (int64_t)hslot * SUB_BYTES;
      *reinterpret_cast<uint16_t*>(hot_sub + 1536 + sub_off * 64 + lane * 2) = v4_h;
      if (lane == 0) reinterpret_cast<__half*>(hot_sub + 2560 + sub_off * 8)[1] = v_rms_h;
    }
  }
}

// ============================================================================
// Op 2A: k_ink_ts_stage1_score - Volta HMMA.884 Tensor-Core Stage-1 P=16 Page Scorer
//   Includes exact Inkling relative attention bias (rel_logits / rel_all) in Stage-1 scoring!
//   Grid: (S1, HKV=2, B), 128 threads = 4 warps/CTA. Bumps hot_cursors[3] on CTA (0,0,0).
// ============================================================================
template <bool IS_DFLY2>
__global__ void __launch_bounds__(128)
k_ink_ts_stage1_score(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ kv_base, int64_t blk_stride, int page, int page_shift,
    const __half* __restrict__ rel_buf,
    const int* __restrict__ block_table, int64_t stride_bt,
    const int* __restrict__ cache_seqlens,
    const int* __restrict__ cu_seqlens_q,   // nullptr if IS_DFLY2
    const int* __restrict__ anchor_pos,     // non-null if IS_DFLY2
    float* __restrict__ page_scores, int max_pages,
    int* __restrict__ hot_cursors,
    int max_q_len, int slot_fixed, int num_actual_tokens,
    int E, int E_pad, int sinks, int recent, float q_scale,
    int64_t stride_q_t, int64_t stride_q_h,
    int64_t stride_rel_t, int64_t stride_rel_h,
    uint32_t seed_k, uint32_t seed_qjl) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int s = blockIdx.x, S1 = gridDim.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int bh = b * HKV_INK + h;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (s == 0 && h == 0 && b == 0 && tid == 0) {
    const int prev = atomicAdd(&hot_cursors[3], 1);
    if (prev <= 0 || prev >= 1000000000) atomicExch(&hot_cursors[3], 1);
  }

  int q_start = 0, q_len = max_q_len, eff_q_len = max_q_len;
  const int seqlen_k = cache_seqlens[b];
  if constexpr (!IS_DFLY2) {
    q_start = cu_seqlens_q[b];
    q_len = cu_seqlens_q[b + 1] - q_start;
    eff_q_len = max(0, min(q_len, num_actual_tokens - q_start));
  } else {
    q_start = b * max_q_len;
  }
  const int eff_nr = eff_q_len * G_INK;
  if (seqlen_k <= 0 || eff_nr <= 0) return;

  const int n_pages = min(max_pages, (seqlen_k + PT - 1) / PT);
  const int p_sink = min(n_pages, sinks / PT);
  const int rec_start = max(0, seqlen_k - recent);
  const int p_rec = min(n_pages, max(p_sink, rec_start / PT));
  if (p_rec <= p_sink) return;

  const int RG = (eff_nr + 7) >> 3;
  const int R = RG << 3;
  // SMEM: Qr[R, QS] + Qj[R, QS] + K1s[4, 32] + Q1s[4, 32] + RelPtrs[R]
  __half* Qr = reinterpret_cast<__half*>(sm);
  __half* Qj = Qr + (size_t)R * QS;
  float* K1s = reinterpret_cast<float*>(Qj + (size_t)R * QS);
  float* Q1s = K1s + 128;
  const __half** RelPtrs = reinterpret_cast<const __half**>(Q1s + 128);

  const unsigned sbits_k = rademacher4_bits(seed_k, h, lane);
  const unsigned sbits_qjl = rademacher4_bits(seed_qjl, h, lane);
  for (int r = warp; r < R; r += 4) {
    if (r < eff_nr) {
      const int tok = r / G_INK, head = h * G_INK + (r % G_INK), token = q_start + tok;
      const __half* qp_src = q + (size_t)token * (size_t)stride_q_t + (size_t)head * (size_t)stride_q_h + lane * 4;
      float f0 = __half2float(qp_src[0]) * q_scale, f1 = __half2float(qp_src[1]) * q_scale;
      float f2 = __half2float(qp_src[2]) * q_scale, f3 = __half2float(qp_src[3]) * q_scale;
      apply_signs4(f0, f1, f2, f3, sbits_k);
      fwht128_warp<true>(f0, f1, f2, f3, lane);
      __half2* dr = reinterpret_cast<__half2*>(Qr + r * QS + lane * 4);
      dr[0] = __floats2half2_rn(f0, f1); dr[1] = __floats2half2_rn(f2, f3);

      apply_signs4(f0, f1, f2, f3, sbits_qjl);
      fwht128_warp<true>(f0, f1, f2, f3, lane);
      __half2* dj = reinterpret_cast<__half2*>(Qj + r * QS + lane * 4);
      dj[0] = __floats2half2_rn(f0, f1); dj[1] = __floats2half2_rn(f2, f3);

      if (lane == 0) {
        RelPtrs[r] = rel_buf + (size_t)token * (size_t)stride_rel_t + (size_t)head * (size_t)stride_rel_h;
      }
    } else {
      *reinterpret_cast<uint2*>(Qr + r * QS + lane * 4) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(Qj + r * QS + lane * 4) = make_uint2(0u, 0u);
      if (lane == 0) RelPtrs[r] = rel_buf;
    }
  }
  __syncthreads();

  const int* tb = block_table + (size_t)b * (size_t)stride_bt;
  const int pmask = page - 1;
  const int64_t r1_off = (int64_t)page * HKV_INK * 16;
  const int64_t r3_off = (int64_t)page * HKV_INK * 64;
  constexpr int64_t k1_st = HKV_INK * 16;   // 32
  constexpr int64_t meta_st = HKV_INK * 16; // 32
  const int past = seqlen_k - q_len;
  const int anc = IS_DFLY2 ? anchor_pos[b] : 0;

  const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, l3 = lane & 3;
  const int arow = l3 + 4 * hi, r0 = (lane & 1) + 4 * hi, c0 = lane & 2;
  const int ktok = 8 * qp + arow, pc = 8 * qp + c0;
  float* K1w = K1s + warp * 32;
  float* Q1w = Q1s + warp * 32;

  const int pair_stride = 2 * S1 * 4;
  for (int p0 = p_sink + 2 * (s * 4 + warp); p0 < p_rec; p0 += pair_stride) {
    const int p1 = p0 + 1;
    const bool has_p1 = (p1 < p_rec);

    uint4 lm_v = make_uint4(0u, 0u, 0u, 0u);
    uint4 qj_v = make_uint4(0u, 0u, 0u, 0u);
    {
      const int my_p = (ktok < 16) ? p0 : p1;
      const int my_tok = my_p * PT + (ktok & 15);
      if (my_p < p_rec && my_tok < seqlen_k) {
        const int pi = (page_shift >= 0) ? (my_tok >> page_shift) : (my_tok / page);
        const int sl = (page_shift >= 0) ? (my_tok & pmask) : (my_tok - pi * page);
        const uint8_t* blk_p = kv_base + (int64_t)tb[pi] * blk_stride;
        lm_v = ldg16(blk_p + (int64_t)sl * k1_st + (int64_t)h * 16);
        qj_v = ldg16(blk_p + r1_off + (int64_t)sl * k1_st + (int64_t)h * 16);
      }
    }
    {
      const int lp = (lane < 16) ? p0 : p1;
      const int ltok = lp * PT + (lane & 15);
      if (lp < p_rec && ltok < seqlen_k) {
        const int pi = (page_shift >= 0) ? (ltok >> page_shift) : (ltok / page);
        const int sl = (page_shift >= 0) ? (ltok & pmask) : (ltok - pi * page);
        const uint8_t* mp = kv_base + (int64_t)tb[pi] * blk_stride + r3_off + (int64_t)sl * meta_st + (int64_t)h * 16;
        K1w[lane] = C_LM1_F32 * __half2float(__ushort_as_half(ldg2(mp)));
        Q1w[lane] = __half2float(__ushort_as_half(ldg2(mp + 2)));
      } else {
        K1w[lane] = 0.f; Q1w[lane] = 0.f;
      }
    }
    __syncwarp();

    const float c1_0 = K1w[pc], c1_1 = K1w[pc + 1], c1_4 = K1w[pc + 4], c1_5 = K1w[pc + 5];
    const float kr_0 = Q1w[pc], kr_1 = Q1w[pc + 1], kr_4 = Q1w[pc + 4], kr_5 = Q1w[pc + 5];
    const float c1v[8] = {c1_0, c1_1, c1_0, c1_1, c1_4, c1_5, c1_4, c1_5};
    const float krv[8] = {kr_0, kr_1, kr_0, kr_1, kr_4, kr_5, kr_4, kr_5};
    const int lane_p = (lane & 8) ? p1 : p0;
    const int tok_base_lane = lane_p * PT + (pc & 15);
    const unsigned lm_w[4] = {lm_v.x, lm_v.y, lm_v.z, lm_v.w};
    const unsigned qj_w[4] = {qj_v.x, qj_v.y, qj_v.z, qj_v.w};

    float pmax = -INFINITY;
    for (int g = 0; g < RG; g++) {
      const __half* qa = Qr + (g * 8 + arow) * QS;
      const __half* qja = Qj + (g * 8 + arow) * QS;
      float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < 4; w++) {
        const unsigned lw = lm_w[w], qw = qj_w[w];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int kcol = 32 * w + 8 * j;
          const unsigned lb = (lw >> (8 * j)) & 0xFFu;
          const unsigned qb = (qw >> (8 * j)) & 0xFFu;
          unsigned b0, b1;
          const uint2 ar0 = *reinterpret_cast<const uint2*>(qa + kcol);
          sign4_to_h2(lb & 0xFu, b0, b1);
          mma_rc(d1, ar0.x, ar0.y, b0, b1);
          const uint2 ar1 = *reinterpret_cast<const uint2*>(qa + kcol + 4);
          sign4_to_h2(lb >> 4, b0, b1);
          mma_rc(d1, ar1.x, ar1.y, b0, b1);

          const uint2 aj0 = *reinterpret_cast<const uint2*>(qja + kcol);
          sign4_to_h2(qb & 0xFu, b0, b1);
          mma_rc(d2, aj0.x, aj0.y, b0, b1);
          const uint2 aj1 = *reinterpret_cast<const uint2*>(qja + kcol + 4);
          sign4_to_h2(qb >> 4, b0, b1);
          mma_rc(d2, aj1.x, aj1.y, b0, b1);
        }
      }
      const int rA = g * 8 + r0, rB = rA + 2;
      int posA = -1, posB = -1, rbaseA = 0, rbaseB = 0;
      if (rA < eff_nr) {
        const int tokA = rA / G_INK;
        if constexpr (!IS_DFLY2) {
          posA = past + tokA;
          const int teA = min(((tokA / 128) + 1) * 128, q_len);
          rbaseA = ((past + teA + 127) / 128) * 128 - E_pad;
        } else {
          posA = anc + ((max_q_len == 1) ? slot_fixed : tokA);
        }
      }
      if (rB < eff_nr) {
        const int tokB = rB / G_INK;
        if constexpr (!IS_DFLY2) {
          posB = past + tokB;
          const int teB = min(((tokB / 128) + 1) * 128, q_len);
          rbaseB = ((past + teB + 127) / 128) * 128 - E_pad;
        } else {
          posB = anc + ((max_q_len == 1) ? slot_fixed : tokB);
        }
      }
      const __half* rrA = (rA < eff_nr) ? RelPtrs[rA] : nullptr;
      const __half* rrB = (rB < eff_nr) ? RelPtrs[rB] : nullptr;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const bool isB = (e & 2) != 0;
        const int rr = isB ? rB : rA;
        const int tg = tok_base_lane + (e & 1) + (e & 4);
        const int pos = isB ? posB : posA;
        const int dist = pos - tg;
        if (rr < eff_nr && lane_p < p_rec && tg < seqlen_k && dist >= 0) {
          float sc = fmaf(d1[e], c1v[e], d2[e] * krv[e]);
          if (dist < E) {
            const __half* rp = isB ? rrB : rrA;
            if constexpr (!IS_DFLY2) {
              sc += __half2float(rp[tg - (isB ? rbaseB : rbaseA)]);
            } else {
              sc += __half2float(rp[dist]);
            }
          }
          pmax = fmaxf(pmax, sc);
        }
      }
    }

    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 4));
    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 16));
    if (lane == 0) page_scores[(size_t)bh * max_pages + p0] = pmax;
    if (lane == 8 && has_p1) page_scores[(size_t)bh * max_pages + p1] = pmax;
  }
}

// ============================================================================
// Op 2B: k_ink_ts_stage15_select_fetch - Top-K Select + Per-Head Hot-LRU + PCIe Miss Fetch
//   Grid: (HKV=2, B), 256 threads/CTA. Copies 2688 B (168 uint4s) per missed (sub_id, h)!
// ============================================================================
__global__ void __launch_bounds__(256)
k_ink_ts_stage15_select_fetch(
    const uint8_t* __restrict__ kv_base, int64_t blk_stride, int page, int page_shift,
    const int* __restrict__ block_table, int64_t stride_bt,
    const int* __restrict__ cache_seqlens,
    const float* __restrict__ page_scores,
    int* __restrict__ page_slot,     // [B * 2, max_pages] int32 output (-1 = cold, >=0 = hot slot)
    int* __restrict__ miss_pages,    // [B * 2, max_pages] int32 scratch
    const uint8_t* __restrict__ host_k6v4,
    uint8_t* __restrict__ hot_k6v4,
    int* __restrict__ hot_map,
    int* __restrict__ hot_owner,
    uint64_t* __restrict__ hot_sig,
    int* __restrict__ hot_ref,
    int* __restrict__ hot_cursors,
    int64_t* __restrict__ hot_stats,
    int max_pages, int sinks, int recent, float top_frac,
    int n_sink_slots, int n_rec_slots, int n_cold_slots) {
  __shared__ float s_red[8];
  __shared__ int s_cnt[8];
  __shared__ int s_tie_rem;
  __shared__ int s_miss_cnt;
  __shared__ int s_cur_slot;
  __shared__ int s_cur_subh;
  __shared__ int s_cur_need_copy;
  __shared__ uint64_t s_cur_sig;

  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int bh = b * HKV_INK + h;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  const int seqlen_k = cache_seqlens[b];
  if (seqlen_k <= 0) return;
  const int n_pages = min(max_pages, (seqlen_k + PT - 1) / PT);
  const int p_sink = min(n_pages, sinks / PT);
  const int rec_start = max(0, seqlen_k - recent);
  const int p_rec = min(n_pages, max(p_sink, rec_start / PT));
  const int n_cand = max(0, p_rec - p_sink);

  const float* sc_row = page_scores + (size_t)bh * max_pages;
  int* ps_row = page_slot + (size_t)bh * max_pages;
  int* mp_row = miss_pages + (size_t)bh * max_pages;

  float thr = INFINITY;
  int k_keep = 0;
  if (n_cand > 0) {
    k_keep = max(1, min(n_cand, (int)ceilf(top_frac * (float)n_cand)));
    if (n_cold_slots > 4 && k_keep > n_cold_slots - 4) k_keep = n_cold_slots - 4;
    if (k_keep >= n_cand) {
      thr = -INFINITY;
    } else {
      float lo_l = INFINITY, hi_l = -INFINITY;
      for (int p = p_sink + tid; p < p_rec; p += 256) {
        const float v = sc_row[p];
        lo_l = fminf(lo_l, v);
        hi_l = fmaxf(hi_l, v);
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        lo_l = fminf(lo_l, __shfl_xor_sync(0xffffffffu, lo_l, d));
        hi_l = fmaxf(hi_l, __shfl_xor_sync(0xffffffffu, hi_l, d));
      }
      if (lane == 0) s_red[warp] = lo_l;
      __syncthreads();
      float lo = s_red[0];
      for (int w = 1; w < 8; w++) lo = fminf(lo, s_red[w]);
      __syncthreads();
      if (lane == 0) s_red[warp] = hi_l;
      __syncthreads();
      float hi = s_red[0];
      for (int w = 1; w < 8; w++) hi = fmaxf(hi, s_red[w]);
      __syncthreads();

      for (int it = 0; it < 22; it++) {
        const float mid = 0.5f * (lo + hi);
        int c = 0;
        for (int p = p_sink + tid; p < p_rec; p += 256) {
          if (sc_row[p] >= mid) c++;
        }
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) c += __shfl_xor_sync(0xffffffffu, c, d);
        if (lane == 0) s_cnt[warp] = c;
        __syncthreads();
        int tot = 0;
        for (int w = 0; w < 8; w++) tot += s_cnt[w];
        __syncthreads();
        if (tot >= k_keep) lo = mid;
        else hi = mid;
      }
      thr = lo;
    }
  }

  int gt_l = 0;
  for (int p = p_sink + tid; p < p_rec; p += 256) {
    if (sc_row[p] > thr) gt_l++;
  }
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) gt_l += __shfl_xor_sync(0xffffffffu, gt_l, d);
  if (lane == 0) s_cnt[warp] = gt_l;
  __syncthreads();
  if (tid == 0) {
    int gt = 0;
    for (int w = 0; w < 8; w++) gt += s_cnt[w];
    s_tie_rem = max(0, k_keep - gt);
    s_miss_cnt = 0;
  }
  __syncthreads();

  const int cur_gen = max(1, atomicAdd(&hot_cursors[3], 0));
  const int* tb = block_table + (size_t)b * (size_t)stride_bt;
  const int pmask = page - 1;
  const int sub_per_blk = page >> 4;
  constexpr int64_t k1_st = HKV_INK * 16;
  int local_hits = 0;

  auto try_pin_hit = [&](int cand, int sub_h_id, uint64_t sig) -> bool {
    if (cand < 0) return false;
    int r = atomicAdd(&hot_ref[cand], 0);
    while (r >= 0 && r != cur_gen) {
      const int prev = atomicCAS(&hot_ref[cand], r, cur_gen);
      if (prev == r) break;
      r = prev;
    }
    if (r < 0) return false;
    __threadfence();
    return (hot_owner[cand] == sub_h_id) && (hot_sig[cand] == sig);
  };

  for (int p = tid; p < n_pages; p += 256) {
    bool sel = (p < p_sink) || (p >= p_rec);
    if (!sel && n_cand > 0) {
      const float v = sc_row[p];
      if (v > thr) sel = true;
      else if (v == thr) {
        if (atomicSub(&s_tie_rem, 1) > 0) sel = true;
      }
    }
    if (!sel) {
      ps_row[p] = -1;
    } else {
      const int tok0 = p * PT;
      const int pi = (page_shift >= 0) ? (tok0 >> page_shift) : (tok0 / page);
      const int poff = (page_shift >= 0) ? (tok0 & pmask) : (tok0 - pi * page);
      const int pg = tb[pi];
      const int sub_h_id = (pg * sub_per_blk + (poff >> 4)) * HKV_INK + h;
      const uint8_t* k0_p = kv_base + (int64_t)pg * blk_stride + (int64_t)poff * k1_st + (int64_t)h * 16;
      const uint64_t sig = encode_sig(ldg64(k0_p));
      const int cand = atomicAdd(&hot_map[sub_h_id], 0);
      if (try_pin_hit(cand, sub_h_id, sig)) {
        ps_row[p] = cand;
        local_hits++;
      } else {
        ps_row[p] = -1;
        const int mi = atomicAdd(&s_miss_cnt, 1);
        mp_row[mi] = p;
      }
    }
  }
  __syncthreads();

  if (hot_stats != nullptr) {
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) local_hits += __shfl_xor_sync(0xffffffffu, local_hits, d);
    if (lane == 0) s_cnt[warp] = local_hits;
    __syncthreads();
    if (tid == 0) {
      int th = 0;
      for (int w = 0; w < 8; w++) th += s_cnt[w];
      if (th > 0) atomicAdd(reinterpret_cast<unsigned long long*>(&hot_stats[0]), (unsigned long long)th);
      if (s_miss_cnt > 0) atomicAdd(reinterpret_cast<unsigned long long*>(&hot_stats[1]), (unsigned long long)s_miss_cnt);
    }
  }

  // Cooperative 256-thread PCIe fetch: 2688 B = 168 uint4s (single wave of 168 threads!)
  const int n_miss = s_miss_cnt;
  for (int m = 0; m < n_miss; m++) {
    const int p = mp_row[m];
    if (tid == 0) {
      const int tok0 = p * PT;
      const int pi = (page_shift >= 0) ? (tok0 >> page_shift) : (tok0 / page);
      const int poff = (page_shift >= 0) ? (tok0 & pmask) : (tok0 - pi * page);
      const int pg = tb[pi];
      const int sub_h_id = (pg * sub_per_blk + (poff >> 4)) * HKV_INK + h;
      const uint8_t* k0_p = kv_base + (int64_t)pg * blk_stride + (int64_t)poff * k1_st + (int64_t)h * 16;
      const uint64_t sig = encode_sig(ldg64(k0_p));
      const int zone = (p < p_sink && n_sink_slots > 0) ? 0
                     : ((p >= p_rec && n_rec_slots > 0) ? 1 : 2);
      const int z_base = (zone == 0) ? 0 : ((zone == 1) ? n_sink_slots : (n_sink_slots + n_rec_slots));
      const int z_size = (zone == 0) ? n_sink_slots : ((zone == 1) ? n_rec_slots : n_cold_slots);

      int slot = -1;
      int need_copy = 0;
      if (z_size > 0) {
        int cur = atomicAdd(&hot_map[sub_h_id], 0);
        while (true) {
          if (try_pin_hit(cur, sub_h_id, sig)) {
            slot = cur;
            need_copy = 0;
            break;
          }
          if (cur == -2) {
            __nanosleep(64);
            cur = atomicAdd(&hot_map[sub_h_id], 0);
            continue;
          }
          const int prev = atomicCAS(&hot_map[sub_h_id], cur, -2);
          if (prev == cur) {
            slot = alloc_hot_slot_single(sub_h_id, zone, z_base, z_size, cur_gen,
                                         hot_map, hot_owner, hot_sig, hot_ref, hot_cursors);
            if (slot < 0) {
              atomicExch(&hot_map[sub_h_id], -1);
              need_copy = 0;
            } else {
              need_copy = 1;
            }
            break;
          }
          cur = prev;
        }
      }
      s_cur_slot = slot;
      s_cur_subh = sub_h_id;
      s_cur_sig = sig;
      s_cur_need_copy = need_copy;
    }
    __syncthreads();

    const int slot = s_cur_slot;
    if (s_cur_need_copy && slot >= 0) {
      constexpr int N_U4 = SUB_BYTES / 16;   // 168 uint4s
      const uint4* src = reinterpret_cast<const uint4*>(host_k6v4 + (int64_t)s_cur_subh * SUB_BYTES);
      uint4* dst = reinterpret_cast<uint4*>(hot_k6v4 + (int64_t)slot * SUB_BYTES);
      if (tid < N_U4) dst[tid] = src[tid];
      __syncthreads();
      if (tid == 0) {
        hot_sig[slot] = s_cur_sig;
        __threadfence();
        atomicExch(&hot_map[s_cur_subh], slot);
      }
    }
    if (tid == 0) ps_row[p] = slot;
    __syncthreads();
  }
}

// ============================================================================
// Op 2C: k_ink_ts_stage2_dec (+ k_rel_ts_combine) - Volta T_WARPS=4/2 Hybrid HMMA.884 Decode
//   Reads K6V4 from GPU hot_k6v4[slot] for selected pages, K_lm1+K_qjl1+V_2b from VRAM for cold pages!
// ============================================================================
template <int M_WARPS, int T_WARPS>
struct DecTSSM {
  static constexpr int NW = M_WARPS * T_WARPS;
  static constexpr int NT = 32 * NW;
  static constexpr int R_CTA = 8 * M_WARPS;
  static constexpr int TB_OFF = 0;
  static constexpr int TB_BYTES = TBS * (int)sizeof(int);
  static constexpr int RP_OFF = (TB_OFF + TB_BYTES + 15) & ~15;
  static constexpr int RP_BYTES = R_CTA * (int)sizeof(const __half*);
  static constexpr int Q_OFF = (RP_OFF + RP_BYTES + 15) & ~15;
  static constexpr int Q_BYTES = R_CTA * QS * (int)sizeof(__half);
  static constexpr int QJ_OFF = (Q_OFF + Q_BYTES + 15) & ~15;
  static constexpr int QJ_BYTES = R_CTA * QS * (int)sizeof(__half);
  static constexpr int P_OFF = (QJ_OFF + QJ_BYTES + 15) & ~15;
  static constexpr int P_BYTES = NW * 8 * PS * (int)sizeof(__half);
  static constexpr int KV_OFF = (P_OFF + P_BYTES + 15) & ~15;
  static constexpr int KV_BYTES = NW * 3 * TILE * (int)sizeof(float);   // per-warp Knw + Qnw + Vnw
  static constexpr int MAIN_END = (KV_OFF + KV_BYTES + 15) & ~15;
  static constexpr int O_BYTES = NW * 8 * HD * (int)sizeof(float);
  static constexpr int ML_OFF = (MAIN_END > O_BYTES ? MAIN_END : O_BYTES);
  static constexpr int ML_BYTES = NW * 8 * 2 * (int)sizeof(float);
  static constexpr int RS_OFF = ML_OFF + ML_BYTES;
  static constexpr int RS_BYTES = R_CTA * 2 * (int)sizeof(float);
  static constexpr int TOTAL = ((RS_OFF + RS_BYTES + 15) & ~15);
  static_assert(TOTAL <= 96 * 1024, "DecTSSM exceeds Volta 96 KB SMEM");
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

template <int M_WARPS, int T_WARPS, bool IS_DFLY2>
__global__ void __launch_bounds__(32 * M_WARPS * T_WARPS)
k_ink_ts_stage2_dec(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ kv_base, int64_t blk_stride,
    const uint8_t* __restrict__ hot_k6v4,
    const int* __restrict__ page_slot, int max_pages,
    const __half* __restrict__ rel_buf,
    const __half* __restrict__ gate,      // nullptr if IS_DFLY2
    const __half* __restrict__ sinks,     // nullptr if IS_DFLY2
    __half* __restrict__ out,
    float* __restrict__ lse_out,          // non-null if IS_DFLY2
    float* __restrict__ o_part,
    float2* __restrict__ ml_part,
    const int* __restrict__ block_table,
    const int* __restrict__ cache_seqlens,
    const int* __restrict__ cu_seqlens_q, // nullptr if IS_DFLY2
    const int* __restrict__ anchor_pos,   // non-null if IS_DFLY2
    int E, int E_pad, int page, int page_shift, int max_blocks,
    int num_actual_tokens, int num_splits, int dfly_q, int slot_fixed,
    int64_t stride_q_t, int64_t stride_q_h,
    int64_t stride_rel_t, int64_t stride_rel_h,
    int64_t stride_bt, int64_t stride_gate, int64_t stride_sink,
    float sl2, float vsc_final,
    uint32_t seed_k, uint32_t seed_qjl, uint32_t seed_v,
    bool rel_aligned4, bool gate_aligned4) {
  using L_ = DecTSSM<M_WARPS, T_WARPS>;
  constexpr int NT = L_::NT, NW = L_::NW, R_CTA = L_::R_CTA;
  extern __shared__ __align__(16) uint8_t sm[];

  int* Ts = reinterpret_cast<int*>(sm + L_::TB_OFF);
  const __half** RelPtrs = reinterpret_cast<const __half**>(sm + L_::RP_OFF);
  __half* Qs = reinterpret_cast<__half*>(sm + L_::Q_OFF);
  __half* Qjs = reinterpret_cast<__half*>(sm + L_::QJ_OFF);
  __half* Ps = reinterpret_cast<__half*>(sm + L_::P_OFF);
  float* KVs = reinterpret_cast<float*>(sm + L_::KV_OFF);

  const int s = blockIdx.x;
  const int h = blockIdx.y % HKV_INK;
  const int m_tile = IS_DFLY2 ? 0 : (blockIdx.y / HKV_INK);
  const int b = blockIdx.z;
  const int bh = b * HKV_INK + h;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int mw = warp / T_WARPS, tw = warp % T_WARPS;

  int q_start = 0, q_len = dfly_q, eff_q_len = dfly_q;
  if constexpr (!IS_DFLY2) {
    q_start = cu_seqlens_q[b];
    q_len = cu_seqlens_q[b + 1] - q_start;
    eff_q_len = max(0, min(q_len, num_actual_tokens - q_start));
  } else {
    q_start = b * dfly_q;
  }
  const int eff_nr = eff_q_len * G_INK;
  const int first_row = m_tile * R_CTA;
  if (first_row >= eff_nr) return;

  const int seqlen_k = cache_seqlens[b];
  const int past = seqlen_k - q_len;
  const int k_hi = IS_DFLY2 ? seqlen_k : min(past + (min(first_row + R_CTA, eff_nr) - 1) / G_INK + 1, seqlen_k);
  const int T_tiles = max((k_hi + TILE - 1) / TILE, 0);

  if (T_tiles <= 0) {
    if (num_splits == 1) {
      for (int i = tid; i < R_CTA * (HD / 2); i += NT) {
        const int r = i / (HD / 2), gr = first_row + r;
        if (gr < eff_nr) {
          const int tok = gr / G_INK, head = h * G_INK + (gr % G_INK), token = q_start + tok;
          reinterpret_cast<__half2*>(out + ((size_t)token * HQ_INK + head) * HD)[i % (HD / 2)] = __floats2half2_rn(0.f, 0.f);
        }
      }
      if (lse_out != nullptr) {
        for (int r = tid; r < R_CTA; r += NT) {
          const int gr = first_row + r;
          if (gr < eff_nr) {
            const int tok = gr / G_INK, head = h * G_INK + (gr % G_INK);
            lse_out[(size_t)(q_start + tok) * HQ_INK + head] = -INFINITY;
          }
        }
      }
    } else {
      write_empty_split<M_WARPS, T_WARPS>(ml_part, num_splits, s, HQ_INK, G_INK, h, q_start, first_row, eff_nr, tid);
    }
    return;
  }

  const int Sb = max(1, min(num_splits, max(1, T_tiles / T_WARPS)));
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
      const int tok = gr / G_INK, head = h * G_INK + (gr % G_INK), token = q_start + tok;
      RelPtrs[r] = rel_buf + (size_t)token * (size_t)stride_rel_t + (size_t)head * (size_t)stride_rel_h;
    } else {
      RelPtrs[r] = rel_buf;
    }
  }

  const unsigned sbits_k = rademacher4_bits(seed_k, h, lane);
  const unsigned sbits_qjl = rademacher4_bits(seed_qjl, h, lane);
  for (int r = warp; r < R_CTA; r += NW) {
    const int gr = first_row + r;
    if (gr < eff_nr) {
      const int tok = gr / G_INK, head = h * G_INK + (gr % G_INK), token = q_start + tok;
      const __half* qp_src = q + (size_t)token * (size_t)stride_q_t + (size_t)head * (size_t)stride_q_h + lane * 4;
      float q0 = __half2float(qp_src[0]), q1 = __half2float(qp_src[1]);
      float q2 = __half2float(qp_src[2]), q3 = __half2float(qp_src[3]);
      apply_signs4(q0, q1, q2, q3, sbits_k);
      fwht128_warp<true>(q0, q1, q2, q3, lane);
      __half2* dr = reinterpret_cast<__half2*>(Qs + r * QS + lane * 4);
      dr[0] = __floats2half2_rn(q0, q1); dr[1] = __floats2half2_rn(q2, q3);

      apply_signs4(q0, q1, q2, q3, sbits_qjl);
      fwht128_warp<true>(q0, q1, q2, q3, lane);
      __half2* dj = reinterpret_cast<__half2*>(Qjs + r * QS + lane * 4);
      dj[0] = __floats2half2_rn(q0, q1); dj[1] = __floats2half2_rn(q2, q3);
    } else {
      *reinterpret_cast<uint2*>(Qs + r * QS + lane * 4) = make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(Qjs + r * QS + lane * 4) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();

  const unsigned lut6_mag_reg = (unsigned)C_LUT6_H16[lane];
  const unsigned lut4_mag_reg = (unsigned)C_LUT4_H16[lane & 7];

  const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, l3 = lane & 3;
  const int arow = l3 + 4 * hi, r0 = (lane & 1) + 4 * hi, c0 = lane & 2;
  const int ktok = 8 * qp + arow, vdim = 32 * qp + 16 * hi;

  const int lrA = mw * 8 + r0, lrB = lrA + 2;
  const int grA = first_row + lrA, grB = first_row + lrB;
  const bool validA = grA < eff_nr, validB = grB < eff_nr;

  int posA = -1, posB = -1, rel_baseA = 0, rel_baseB = 0;
  const int anc = IS_DFLY2 ? anchor_pos[b] : 0;
  if (validA) {
    const int tokA = grA / G_INK;
    if constexpr (!IS_DFLY2) {
      posA = past + tokA;
      const int teA = min(((tokA / 128) + 1) * 128, q_len);
      rel_baseA = ((past + teA + 127) / 128) * 128 - E_pad;
    } else {
      posA = anc + ((dfly_q == 1) ? slot_fixed : tokA);
    }
  }
  if (validB) {
    const int tokB = grB / G_INK;
    if constexpr (!IS_DFLY2) {
      posB = past + tokB;
      const int teB = min(((tokB / 128) + 1) * 128, q_len);
      rel_baseB = ((past + teB + 127) / 128) * 128 - E_pad;
    } else {
      posB = anc + ((dfly_q == 1) ? slot_fixed : tokB);
    }
  }

  const __half* qrow = Qs + (mw * 8 + arow) * QS;
  const __half* qjrow = Qjs + (mw * 8 + arow) * QS;
  __half* Pw = Ps + warp * 8 * PS;
  float* Knw = KVs + warp * 3 * TILE;
  float* Qnw = Knw + TILE;
  float* Vnw = Qnw + TILE;

  const int* ps_row = page_slot + (size_t)bh * max_pages;
  const int pmask = page - 1;
  const int64_t r1_off = (int64_t)page * HKV_INK * 16;   // K_qjl1
  const int64_t r2_off = (int64_t)page * HKV_INK * 32;   // V_2b
  const int64_t r3_off = (int64_t)page * HKV_INK * 64;   // meta
  constexpr int64_t k1_st = HKV_INK * 16;     // 32
  constexpr int64_t v2_st = HKV_INK * 32;     // 64
  constexpr int64_t meta_st = HKV_INK * 16;   // 32

  auto get_pg = [&](int pi) -> int64_t { return (int64_t)(pi < TBS ? Ts[pi] : tb[pi]); };

  uint4 kr_hi[4];
  uint2 kr_lo[4];
  uint4 kr_lm1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 kr_qjl = make_uint4(0u, 0u, 0u, 0u);
  float kn_reg = 0.f, qn_reg = 0.f, vn_reg = 0.f;
  int slot0 = -1, slot1 = -1;
  uint2 vr[8];

  auto ldk = [&](int t) {
    const int p0 = 2 * t, p1 = p0 + 1;
    slot0 = (p0 < max_pages) ? ps_row[p0] : -1;
    slot1 = (p1 < max_pages && (p1 * PT) < seqlen_k) ? ps_row[p1] : -1;
    const int my_slot = (ktok < 16) ? slot0 : slot1;
    const int tok_in_sub = ktok & 15;
    if (my_slot >= 0) {
      const uint8_t* hsub = hot_k6v4 + (int64_t)my_slot * SUB_BYTES;
      const uint8_t* khi_p = hsub + (int64_t)tok_in_sub * 64;
      const uint8_t* klo_p = hsub + 1024 + (int64_t)tok_in_sub * 32;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        kr_hi[i] = ldg16(khi_p + 16 * i);
        kr_lo[i] = ldg8(klo_p + 8 * i);
      }
      kr_lm1 = make_uint4(0u, 0u, 0u, 0u);
      kr_qjl = make_uint4(0u, 0u, 0u, 0u);
    } else {
      const int tok_g = t * TILE + ktok;
      if (tok_g < seqlen_k) {
        const int pi = (page_shift >= 0) ? (tok_g >> page_shift) : (tok_g / page);
        const int sl = (page_shift >= 0) ? (tok_g & pmask) : (tok_g - pi * page);
        const uint8_t* blk_p = kv_base + get_pg(pi) * blk_stride;
        kr_lm1 = ldg16(blk_p + (int64_t)sl * k1_st + (int64_t)h * 16);
        kr_qjl = ldg16(blk_p + r1_off + (int64_t)sl * k1_st + (int64_t)h * 16);
      } else {
        kr_lm1 = make_uint4(0u, 0u, 0u, 0u);
        kr_qjl = make_uint4(0u, 0u, 0u, 0u);
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        kr_hi[i] = make_uint4(0u, 0u, 0u, 0u);
        kr_lo[i] = make_uint2(0u, 0u);
      }
    }
    const int l_slot = (lane < 16) ? slot0 : slot1;
    const int tok_g = t * TILE + lane;
    if (tok_g >= seqlen_k) {
      kn_reg = 0.f; qn_reg = 0.f; vn_reg = 0.f;
    } else if (l_slot >= 0) {
      const uint8_t* mp = hot_k6v4 + (int64_t)l_slot * SUB_BYTES + 2560 + (int64_t)(lane & 15) * 8;
      kn_reg = __half2float(__ushort_as_half(ldg2(mp)));
      qn_reg = 0.f;
      vn_reg = __half2float(__ushort_as_half(ldg2(mp + 2)));
    } else {
      const int pi = (page_shift >= 0) ? (tok_g >> page_shift) : (tok_g / page);
      const int sl = (page_shift >= 0) ? (tok_g & pmask) : (tok_g - pi * page);
      const uint8_t* mp = kv_base + get_pg(pi) * blk_stride + r3_off + (int64_t)sl * meta_st + (int64_t)h * 16;
      kn_reg = C_LM1_F32 * __half2float(__ushort_as_half(ldg2(mp)));
      qn_reg = __half2float(__ushort_as_half(ldg2(mp + 2)));
      vn_reg = __half2float(__ushort_as_half(ldg2(mp + 4)));
    }
  };

  auto ldv_half = [&](int half_idx, int tok_base, int sub_slot) {
    const int base_i = half_idx * 4;
    if (tok_base >= seqlen_k) {
#pragma unroll
      for (int i = 0; i < 4; i++) vr[base_i + i] = make_uint2(0u, 0u);
      return;
    }
    if (sub_slot >= 0) {
      const uint8_t* v4p = hot_k6v4 + (int64_t)sub_slot * SUB_BYTES + 1536 + (int64_t)l3 * 64 + (vdim >> 1);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        vr[base_i + i] = (tok_base + l3 + 4 * i < seqlen_k) ? ldg8(v4p + (int64_t)(4 * i) * 64) : make_uint2(0u, 0u);
      }
    } else {
      const int pi = (page_shift >= 0) ? (tok_base >> page_shift) : (tok_base / page);
      const int poff = (page_shift >= 0) ? (tok_base & pmask) : (tok_base - pi * page);
      const uint8_t* v2p = kv_base + get_pg(pi) * blk_stride + r2_off + (int64_t)(poff + l3) * v2_st + (int64_t)h * 32 + (vdim >> 2);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        vr[base_i + i].x = (tok_base + l3 + 4 * i < seqlen_k) ? ldg4(v2p + (int64_t)(4 * i) * v2_st) : 0u;
        vr[base_i + i].y = 0u;
      }
    }
  };

  auto ldv = [&](int t) {
    ldv_half(0, t * TILE, slot0);
    ldv_half(1, t * TILE + 16, slot1);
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
    const int cur_s0 = slot0, cur_s1 = slot1;
    const bool any_hot = (cur_s0 >= 0) || (cur_s1 >= 0);
    const bool any_cold = (cur_s0 < 0) || (cur_s1 < 0);
    const bool my_hot = (ktok < 16) ? (cur_s0 >= 0) : (cur_s1 >= 0);

    Knw[lane] = kn_reg;
    Qnw[lane] = qn_reg;
    Vnw[lane] = vn_reg;
    __syncwarp();

    // ---- Pass 1 QK (K6 on hot lanes, K_lm1 on cold lanes) ----
    float sa[8], sb[8];
#pragma unroll
    for (int e = 0; e < 8; e++) { sa[e] = 0.f; sb[e] = 0.f; }
    const unsigned lm_w[4] = {kr_lm1.x, kr_lm1.y, kr_lm1.z, kr_lm1.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const unsigned hw[4] = {kr_hi[i].x, kr_hi[i].y, kr_hi[i].z, kr_hi[i].w};
      const unsigned lw[2] = {kr_lo[i].x, kr_lo[i].y};
      const unsigned lm1_w = lm_w[i];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const unsigned hi_w = hw[j];
        const unsigned lo_16 = (j & 1) ? (lw[j >> 1] >> 16) : (lw[j >> 1] & 0xFFFFu);
        const unsigned lm1_b = (lm1_w >> (8 * j)) & 0xFFu;
        unsigned b0, b1;
        if (any_hot) {
          unsigned k6_0, k6_1, l_0, l_1;
          k6x4_to_h2(hi_w & 0xFFFFu, lo_16 & 0xFFu, lut6_mag_reg, k6_0, k6_1);
          sign4_to_h2(lm1_b & 0xFu, l_0, l_1);
          b0 = my_hot ? k6_0 : l_0; b1 = my_hot ? k6_1 : l_1;
        } else {
          sign4_to_h2(lm1_b & 0xFu, b0, b1);
        }
        const uint2 a0 = *reinterpret_cast<const uint2*>(qrow + 32 * i + 8 * j);
        mma_rc((j & 1) ? sb : sa, a0.x, a0.y, b0, b1);
        if (any_hot) {
          unsigned k6_0, k6_1, l_0, l_1;
          k6x4_to_h2(hi_w >> 16, lo_16 >> 8, lut6_mag_reg, k6_0, k6_1);
          sign4_to_h2(lm1_b >> 4, l_0, l_1);
          b0 = my_hot ? k6_0 : l_0; b1 = my_hot ? k6_1 : l_1;
        } else {
          sign4_to_h2(lm1_b >> 4, b0, b1);
        }
        const uint2 a1 = *reinterpret_cast<const uint2*>(qrow + 32 * i + 8 * j + 4);
        mma_rc((j & 1) ? sb : sa, a1.x, a1.y, b0, b1);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) sa[e] += sb[e];

    // ---- Pass 2 QK (QJL residual on cold lanes, reusing sb[8]!) ----
    const int pc = 8 * qp + c0;
    const float kn0 = Knw[pc], kn1 = Knw[pc + 1], kn4 = Knw[pc + 4], kn5 = Knw[pc + 5];
    const float knv[8] = {kn0, kn1, kn0, kn1, kn4, kn5, kn4, kn5};
    if (any_cold) {
#pragma unroll
      for (int e = 0; e < 8; e++) sb[e] = 0.f;
      const unsigned qj_w[4] = {kr_qjl.x, kr_qjl.y, kr_qjl.z, kr_qjl.w};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const unsigned qw = qj_w[i];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const unsigned qb = (qw >> (8 * j)) & 0xFFu;
          unsigned q0, q1;
          sign4_to_h2(qb & 0xFu, q0, q1);
          if (my_hot) { q0 = 0u; q1 = 0u; }
          const uint2 a0 = *reinterpret_cast<const uint2*>(qjrow + 32 * i + 8 * j);
          mma_rc(sb, a0.x, a0.y, q0, q1);
          sign4_to_h2(qb >> 4, q0, q1);
          if (my_hot) { q0 = 0u; q1 = 0u; }
          const uint2 a1 = *reinterpret_cast<const uint2*>(qjrow + 32 * i + 8 * j + 4);
          mma_rc(sb, a1.x, a1.y, q0, q1);
        }
      }
      if (more) ldk(t + T_WARPS);
      const float qn0 = Qnw[pc], qn1 = Qnw[pc + 1], qn4 = Qnw[pc + 4], qn5 = Qnw[pc + 5];
      const float qnv[8] = {qn0, qn1, qn0, qn1, qn4, qn5, qn4, qn5};
#pragma unroll
      for (int e = 0; e < 8; e++) sa[e] = fmaf(sa[e], knv[e], sb[e] * qnv[e]);
    } else {
      if (more) ldk(t + T_WARPS);
#pragma unroll
      for (int e = 0; e < 8; e++) sa[e] *= knv[e];
    }

    // ---- Relative bias + causal mask ----
    const int cb = tok0 + pc;
    auto apply_rel_row = [&](bool valid, int pos, int lr, int rel_base, const int idx[4]) {
      if (!valid) {
        sa[idx[0]] = -INFINITY; sa[idx[1]] = -INFINITY; sa[idx[2]] = -INFINITY; sa[idx[3]] = -INFINITY;
        return;
      }
      const int k_min_ext = pos - E + 1;
      if (tok0 + 31 < k_min_ext && tok0 + 31 <= pos && tok0 + 31 < seqlen_k) {
        sa[idx[0]] *= sl2; sa[idx[1]] *= sl2; sa[idx[2]] *= sl2; sa[idx[3]] *= sl2;
      } else if (!IS_DFLY2 && tok0 >= k_min_ext && tok0 + 31 <= pos && tok0 + 31 < seqlen_k) {
        const __half* rr = RelPtrs[lr];
        const float2 b01 = ld_h2_as_f2(rr + (cb - rel_base), rel_aligned4);
        const float2 b45 = ld_h2_as_f2(rr + (cb + 4 - rel_base), rel_aligned4);
        sa[idx[0]] = fmaf(b01.x, LOG2E, sa[idx[0]] * sl2);
        sa[idx[1]] = fmaf(b01.y, LOG2E, sa[idx[1]] * sl2);
        sa[idx[2]] = fmaf(b45.x, LOG2E, sa[idx[2]] * sl2);
        sa[idx[3]] = fmaf(b45.y, LOG2E, sa[idx[3]] * sl2);
      } else {
        const __half* rr = RelPtrs[lr];
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const int e = idx[u];
          const int col = cb + (e & 1) + (e & 4);
          const int dist = pos - col;
          if (col < seqlen_k && dist >= 0) {
            float sv = sa[e] * sl2;
            if (dist < E) {
              const float rb = IS_DFLY2 ? __half2float(rr[dist]) : __half2float(rr[col - rel_base]);
              sv = fmaf(rb, LOG2E, sv);
            }
            sa[e] = sv;
          } else {
            sa[e] = -INFINITY;
          }
        }
      }
    };
    const int idxA[4] = {0, 1, 4, 5}, idxB[4] = {2, 3, 6, 7};
    apply_rel_row(validA, posA, lrA, rel_baseA, idxA);
    apply_rel_row(validB, posB, lrB, rel_baseB, idxB);

    // ---- Online Softmax (folds scalar Vnw[tok] into Pw!) ----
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

    const float vn0 = Vnw[pc], vn1 = Vnw[pc + 1], vn4 = Vnw[pc + 4], vn5 = Vnw[pc + 5];
    *reinterpret_cast<__half2*>(Pw + r0 * PS + pc) = __floats2half2_rn(sa[0] * vn0, sa[1] * vn1);
    *reinterpret_cast<__half2*>(Pw + r0 * PS + pc + 4) = __floats2half2_rn(sa[4] * vn4, sa[5] * vn5);
    *reinterpret_cast<__half2*>(Pw + (r0 + 2) * PS + pc) = __floats2half2_rn(sa[2] * vn0, sa[3] * vn1);
    *reinterpret_cast<__half2*>(Pw + (r0 + 2) * PS + pc + 4) = __floats2half2_rn(sa[6] * vn4, sa[7] * vn5);
    __syncwarp();

    // ---- PV: two 16-token sub-tiles (V4 from GPU hot_k6v4 or zero-shuffle V_2b from VRAM!) ----
    auto pv_half = [&](int base_i, bool is_hot) {
      if (is_hot) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint2 a = *reinterpret_cast<const uint2*>(Pw + arow * PS + 4 * (base_i + i));
          const unsigned wx = vr[base_i + i].x, wy = vr[base_i + i].y;
          unsigned b0, b1;
          v4x4_to_h2(wx & 0xFFFFu, lut4_mag_reg, b0, b1); mma_rr(o[0], a.x, a.y, b0, b1);
          v4x4_to_h2(wx >> 16,     lut4_mag_reg, b0, b1); mma_rr(o[1], a.x, a.y, b0, b1);
          v4x4_to_h2(wy & 0xFFFFu, lut4_mag_reg, b0, b1); mma_rr(o[2], a.x, a.y, b0, b1);
          v4x4_to_h2(wy >> 16,     lut4_mag_reg, b0, b1); mma_rr(o[3], a.x, a.y, b0, b1);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const uint2 a = *reinterpret_cast<const uint2*>(Pw + arow * PS + 4 * (base_i + i));
          const unsigned vw = vr[base_i + i].x;
          unsigned b0, b1;
          v2x4_to_h2(vw & 0xFFu,         b0, b1); mma_rr(o[0], a.x, a.y, b0, b1);
          v2x4_to_h2((vw >> 8) & 0xFFu,  b0, b1); mma_rr(o[1], a.x, a.y, b0, b1);
          v2x4_to_h2((vw >> 16) & 0xFFu, b0, b1); mma_rr(o[2], a.x, a.y, b0, b1);
          v2x4_to_h2(vw >> 24,           b0, b1); mma_rr(o[3], a.x, a.y, b0, b1);
        }
      }
    };
    pv_half(0, cur_s0 >= 0);
    pv_half(4, cur_s1 >= 0);
    if (more) ldv(t + T_WARPS);
    __syncwarp();
  }

#pragma unroll
  for (int d = 2; d <= 8; d <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, d);
    l2 += __shfl_xor_sync(0xffffffffu, l2, d);
  }

  // ---- Epilogue: merge across T_WARPS -> H_128 + D_V (+ sink & gate when !IS_DFLY2) ----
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
  const unsigned sbits_v = rademacher4_bits(seed_v, h, lane);
  for (int r = warp; r < R_CTA; r += NW) {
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
      fwht128_warp<false>(acc.x, acc.y, acc.z, acc.w, lane);
      apply_signs4(acc.x, acc.y, acc.z, acc.w, sbits_v);
      const float M = RSs[2 * r], Lt = RSs[2 * r + 1];
      const float lse_e = (Lt > 0.f) ? (M + log2f(Lt)) * LN2 : -INFINITY;
      if (lse_out != nullptr && lane == 0) lse_out[(size_t)token * HQ_INK + head] = lse_e;
      float rsc = 0.f;
      if (Lt > 0.f) {
        rsc = vsc_final / Lt;
        if constexpr (!IS_DFLY2) {
          const float sink_v = __half2float(sinks[(size_t)token * (size_t)stride_sink + head]);
          rsc *= sigmoid_f32(lse_e - sink_v);
        }
      }
      __half2* dst = reinterpret_cast<__half2*>(out + ((size_t)token * HQ_INK + head) * HD + d);
      if constexpr (!IS_DFLY2) {
        const __half* gp = gate + (size_t)token * (size_t)stride_gate + (size_t)head * HD + d;
        const float2 g01 = ld_h2_as_f2(gp, gate_aligned4);
        const float2 g23 = ld_h2_as_f2(gp + 2, gate_aligned4);
        dst[0] = __floats2half2_rn(acc.x * rsc * sigmoid_f32(g01.x), acc.y * rsc * sigmoid_f32(g01.y));
        dst[1] = __floats2half2_rn(acc.z * rsc * sigmoid_f32(g23.x), acc.w * rsc * sigmoid_f32(g23.y));
      } else {
        dst[0] = __floats2half2_rn(acc.x * rsc, acc.y * rsc);
        dst[1] = __floats2half2_rn(acc.z * rsc, acc.w * rsc);
      }
    } else {
      const size_t slot = ((size_t)token * HQ_INK + head) * (size_t)num_splits + (size_t)s;
      __stcg(reinterpret_cast<float4*>(o_part + slot * HD + d), acc);
      if (lane == 0) __stcg(ml_part + slot, make_float2(RSs[2 * r], RSs[2 * r + 1]));
    }
  }
}

__global__ void __launch_bounds__(32)
k_rel_ts_combine(
    const float* __restrict__ o_part,
    const float2* __restrict__ ml_part,
    const __half* __restrict__ gate,
    const __half* __restrict__ sinks,
    __half* __restrict__ out,
    float* __restrict__ lse_out,
    int num_actual_tokens, int num_splits,
    int64_t stride_gate, int64_t stride_sink,
    float vsc_final, uint32_t seed_v, bool gate_aligned4) {
  const int token = blockIdx.x, head = blockIdx.y, H_q = gridDim.y, h_kv = head / G_INK, lane = threadIdx.x;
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
  fwht128_warp<false>(acc.x, acc.y, acc.z, acc.w, lane);
  apply_signs4(acc.x, acc.y, acc.z, acc.w, rademacher4_bits(seed_v, h_kv, lane));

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
// Op 3: attn_rel_ts_qjl2_pf_wmma - On-the-fly Tensor-Core R@Proj WMMA Prefill (Full K6V4!)
//   Reads K6V4 from GPU hot_k6v4 (if sig-verified) else directly from zero-copy mapped host_k6v4!
// ============================================================================
__device__ __forceinline__ int acc_row(int lane, int e) {
  return (lane & 1) + 2 * ((e >> 1) & 1) + 4 * ((lane >> 4) & 1) + 8 * ((lane >> 2) & 1);
}

template <int NTT, int BN>
struct WmmaTSSmem {
  static constexpr int NW = 3 * NTT;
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
  static constexpr size_t MAIN_TOTAL = R_OFF + R_BYTES;
  static constexpr size_t O_BYTES = (size_t)NW * 16 * HD * sizeof(float);
  static constexpr size_t TOTAL = (MAIN_TOTAL > (O_BYTES + AUX_BYTES) ? MAIN_TOTAL : (O_BYTES + AUX_BYTES));
  static_assert(TOTAL <= 96 * 1024, "WmmaTSSmem exceeds Volta 96 KB SMEM");
};

template <int NTT, int BN, int MINB>
__global__ void __launch_bounds__(96 * NTT, MINB)
k_ink_ts_pf_wmma(
    const __half* __restrict__ Q,
    const __half* __restrict__ Rr,
    const __half* __restrict__ Proj,
    const uint8_t* __restrict__ kv_base, int64_t blk_stride,
    const uint8_t* __restrict__ host_k6v4,
    const uint8_t* __restrict__ hot_k6v4,
    const int* __restrict__ hot_map,
    const uint64_t* __restrict__ hot_sig,
    const int* __restrict__ BT,
    const int* __restrict__ SeqLens,
    const int* __restrict__ CuQ,
    const __half* __restrict__ Gate,
    const __half* __restrict__ Sink,
    __half* __restrict__ Out,
    int64_t stride_q_t, int64_t stride_r_t, int64_t stride_bt,
    int64_t stride_gate, int64_t stride_sink,
    int page, int page_shift, int max_blocks, int num_actual_tokens,
    int E, float scale, uint32_t seed_k, uint32_t seed_v, bool gate_aligned4) {
  using SM = WmmaTSSmem<NTT, BN>;
  constexpr int NW = SM::NW, BM = SM::BM, NF = SM::NF, LDS = SM::LDS, LDP = SM::LDP, NBF = SM::NBF, LDM = SM::LDM;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  __half* sK = reinterpret_cast<__half*>(smem_raw + SM::K_OFF);
  __half* sV = reinterpret_cast<__half*>(smem_raw + SM::V_OFF);
  float* sS = reinterpret_cast<float*>(smem_raw + SM::S_OFF);
  __half* sP = reinterpret_cast<__half*>(smem_raw + SM::P_OFF);
  float* sAux = reinterpret_cast<float*>(smem_raw + SM::AUX_OFF);
  float* sM = reinterpret_cast<float*>(smem_raw + SM::M_OFF);
  __half* sR = reinterpret_cast<__half*>(smem_raw + SM::R_OFF);

  const int req = (int)blockIdx.z, kvh = (int)blockIdx.y, raw_m = (int)blockIdx.x;
  const int q_start = CuQ[req], q_len = CuQ[req + 1] - q_start;
  const int eff_q_len = max(0, min(q_len, num_actual_tokens - q_start));
  const int req_m_tiles = (eff_q_len + BM - 1) / BM;
  if (raw_m >= req_m_tiles) return;

  const int m_tile = req_m_tiles - 1 - raw_m, first_tok = m_tile * BM;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = warp % G_INK, wt = warp / G_INK, tok0 = first_tok + wt * 16, head = kvh * G_INK + g;
  const int64_t qrow = (int64_t)HQ_INK * HD;
  const bool warp_live = tok0 < eff_q_len;

  const int seqlen_k = SeqLens[req], past = seqlen_k - q_len;
  const int pos_hi = past + min(first_tok + BM, eff_q_len) - 1;
  const int k_hi = min(pos_hi + 1, seqlen_k);
  const int n_hi = (k_hi > 0) ? ((k_hi + BN - 1) / BN) : 0;

  if (k_hi <= 0 || n_hi <= 0) {
    if (warp_live) {
      const int n_rows = min(16, eff_q_len - tok0);
      for (int row = 0; row < n_rows; ++row) {
        const int64_t base = (int64_t)(q_start + tok0 + row) * qrow + (int64_t)head * HD;
        *reinterpret_cast<uint2*>(Out + base + lane * 4) = make_uint2(0u, 0u);
      }
    }
    return;
  }

  float* sSw = sS + warp * 16 * LDS;
  __half* sPw = sP + warp * 16 * LDP;
  float* sAlpha = sAux + warp * 48;
  float* sMw = sM + warp * 16 * LDM;
  __half* sRw = sR + warp * 16 * 24;

  const unsigned sbits_k = rademacher4_bits(seed_k, kvh, lane);
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qa[HD / 16];
  if (warp_live) {
    __half* sQw = reinterpret_cast<__half*>(sMw);
    for (int row = 0; row < 16; ++row) {
      const int tok = tok0 + row;
      float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
      if (tok < eff_q_len) {
        const __half* qp_src = Q + (int64_t)(q_start + tok) * stride_q_t + (int64_t)head * HD + lane * 4;
        q0 = __half2float(qp_src[0]); q1 = __half2float(qp_src[1]);
        q2 = __half2float(qp_src[2]); q3 = __half2float(qp_src[3]);
        apply_signs4(q0, q1, q2, q3, sbits_k);
        fwht128_warp<true>(q0, q1, q2, q3, lane);
      }
      __half2* dst = reinterpret_cast<__half2*>(sQw + row * LDK + lane * 4);
      dst[0] = __floats2half2_rn(q0, q1); dst[1] = __floats2half2_rn(q2, q3);
    }
    __syncwarp();
#pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk) wmma::load_matrix_sync(qa[kk], sQw + kk * 16, LDK);
    __syncwarp();
    {
      const int row = lane >> 1, hf = lane & 1, tok = tok0 + row;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tok < eff_q_len) v = ldg16(Rr + (int64_t)(q_start + tok) * stride_r_t + (int64_t)head * D_REL + hf * 8);
      *reinterpret_cast<uint4*>(sRw + row * 24 + hf * 8) = v;
      __syncwarp();
    }
  }

  const float lut6_f = C_LUT6_F32[lane];
  const float lut4_f = C_LUT4_F32[lane & 7];
  const int wpos_lo = past + tok0, wpos_hi = past + min(tok0 + 15, eff_q_len - 1);
  const float qk_scale = scale * LOG2E;
  const int srow = lane >> 1, shalf = lane & 1, stok = tok0 + srow, spos = past + stok;
  const bool rvalid = stok < eff_q_len;
  float m_reg = -INFINITY, l_reg = 0.f;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[HD / 16];
#pragma unroll
  for (int f = 0; f < HD / 16; ++f) wmma::fill_fragment(acc[f], 0.f);

  const int* bt = BT + (int64_t)req * stride_bt;
  const int sub_per_blk = page >> 4;
  constexpr int64_t k1_st = HKV_INK * 16;

  auto stage_tile = [&](int n) {
    for (int row = warp; row < BN; row += NW) {
      const int key = n * BN + row;
      bool valid_blk = false;
      int64_t pg = 0;
      int slot = 0;
      if (key < k_hi) {
        const int blk_idx = (page_shift >= 0) ? (key >> page_shift) : (key / page);
        slot = (page_shift >= 0) ? (key & (page - 1)) : (key % page);
        if (blk_idx < max_blocks) { pg = bt[blk_idx]; valid_blk = true; }
      }
      __half2* kd = reinterpret_cast<__half2*>(sK + row * LDK + lane * 4);
      __half2* vd = reinterpret_cast<__half2*>(sV + row * LDK + lane * 4);
      if (!valid_blk) {
        kd[0] = __floats2half2_rn(0.f, 0.f); kd[1] = __floats2half2_rn(0.f, 0.f);
        vd[0] = __floats2half2_rn(0.f, 0.f); vd[1] = __floats2half2_rn(0.f, 0.f);
      } else {
        const int sub_h_id = ((int)pg * sub_per_blk + (slot >> 4)) * HKV_INK + kvh;
        const int sub_off = slot & 15;
        const uint8_t* sub_p = host_k6v4 + (int64_t)sub_h_id * SUB_BYTES;
        const int cand = hot_map[sub_h_id];
        if (cand >= 0) {
          const uint8_t* k0_p = kv_base + pg * blk_stride + (int64_t)(slot & ~15) * k1_st + (int64_t)kvh * 16;
          const uint64_t es = hot_sig[cand];
          if (es != 0ULL && es == encode_sig(ldg64(k0_p))) {
            sub_p = hot_k6v4 + (int64_t)cand * SUB_BYTES;
          }
        }
        const uint8_t* mp = sub_p + 2560 + (int64_t)sub_off * 8;
        const float k_rms = __half2float(__ushort_as_half(ldg2(mp)));
        const float v_rms = __half2float(__ushort_as_half(ldg2(mp + 2)));

        const unsigned hi_h = (unsigned)ldg2(sub_p + (int64_t)sub_off * 64 + lane * 2);
        const unsigned lo_b = (unsigned)ldg1(sub_p + 1024 + (int64_t)sub_off * 32 + lane);
        auto dec_k6 = [&](unsigned h4, unsigned l2) -> float {
          const float mag = __shfl_sync(0xffffffffu, lut6_f, ((h4 & 7u) << 2) | (l2 & 3u));
          return ((h4 & 8u) ? -mag : mag) * k_rms;
        };
        kd[0] = __floats2half2_rn(dec_k6(hi_h & 0xFu, lo_b), dec_k6((hi_h >> 4) & 0xFu, lo_b >> 2));
        kd[1] = __floats2half2_rn(dec_k6((hi_h >> 8) & 0xFu, lo_b >> 4), dec_k6((hi_h >> 12) & 0xFu, lo_b >> 6));

        const unsigned vh = (unsigned)ldg2(sub_p + 1536 + (int64_t)sub_off * 64 + lane * 2);
        auto dec_v4 = [&](unsigned v4) -> float {
          const float mag = __shfl_sync(0xffffffffu, lut4_f, v4 & 7u);
          return ((v4 & 8u) ? -mag : mag) * v_rms;
        };
        vd[0] = __floats2half2_rn(dec_v4(vh & 0xFu), dec_v4((vh >> 4) & 0xFu));
        vd[1] = __floats2half2_rn(dec_v4((vh >> 8) & 0xFu), dec_v4((vh >> 12) & 0xFu));
      }
    }
  };

  for (int n = 0; n < n_hi; ++n) {
    __syncthreads();
    stage_tile(n);
    __syncthreads();

    const int tile_k0 = n * BN, tile_k1 = tile_k0 + BN - 1;
    const bool warp_active = warp_live && (tile_k0 <= wpos_hi) && (tile_k0 < k_hi);
    if (warp_active) {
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

      const int d_min = wpos_lo - tile_k1, d_max = wpos_hi - tile_k0;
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
            v0 = fmaf(rowM[d], LOG2E, v0); v1 = fmaf(rowM[d - 1], LOG2E, v1);
            v2 = fmaf(rowM[d - 2], LOG2E, v2); v3 = fmaf(rowM[d - 3], LOG2E, v3);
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
            const int k = tile_k0 + c + u, dist = spos - k;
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

  __syncthreads();
  float* sO = reinterpret_cast<float*>(smem_raw);
  float* sEpiAux = reinterpret_cast<float*>(smem_raw + SM::O_BYTES) + warp * 48;
  float* sL_e = sEpiAux, *sSink_e = sEpiAux + 16;

  if (warp_live) {
    const float l = l_reg + __shfl_xor_sync(0xffffffffu, l_reg, 1);
    if (shalf == 0) {
      float ss = 0.f;
      if (rvalid && l > 0.f) {
        const float sink = __half2float(Sink[(int64_t)(q_start + stok) * stride_sink + head]);
        const float lse = (m_reg + __log2f(l)) * LN2;
        ss = sigm_fast(lse - sink);
      }
      sL_e[srow] = (l == 0.f) ? 1.f : l;
      sSink_e[srow] = ss;
    }
    float* sOw = sO + (size_t)warp * 16 * HD;
#pragma unroll
    for (int f = 0; f < HD / 16; ++f) wmma::store_matrix_sync(sOw + f * 16, acc[f], HD, wmma::mem_row_major);
    __syncwarp();

    const unsigned sbits_v = rademacher4_bits(seed_v, kvh, lane);
    const int d = lane * 4, n_rows = min(16, eff_q_len - tok0);
    for (int r = 0; r < n_rows; ++r) {
      float4 ov = *reinterpret_cast<const float4*>(sOw + r * HD + d);
      fwht128_warp<false>(ov.x, ov.y, ov.z, ov.w, lane);
      apply_signs4(ov.x, ov.y, ov.z, ov.w, sbits_v);
      const float rsc = (INV_SQRT128 / sL_e[r]) * sSink_e[r];
      const int64_t base = (int64_t)(q_start + tok0 + r);
      const __half* gp = Gate + base * stride_gate + (int64_t)head * HD + d;
      const float2 g01 = ld_h2_as_f2(gp, gate_aligned4);
      const float2 g23 = ld_h2_as_f2(gp + 2, gate_aligned4);
      __half2* dst = reinterpret_cast<__half2*>(Out + base * qrow + (int64_t)head * HD + d);
      dst[0] = __floats2half2_rn(ov.x * rsc * sigm_fast(g01.x), ov.y * rsc * sigm_fast(g01.y));
      dst[1] = __floats2half2_rn(ov.z * rsc * sigm_fast(g23.x), ov.w * rsc * sigm_fast(g23.y));
    }
  }
}

static inline int compute_page_shift(int page) {
  if (page > 0 && (page & (page - 1)) == 0) {
    int sh = 0;
    while ((1 << sh) < page) sh++;
    return sh;
  }
  return -1;
}

static void check_ts_cache(const torch::Tensor& key_cache, const torch::Tensor& value_cache,
                           const char* fn, int64_t& num_blocks, int64_t& page, int64_t& blk_stride) {
  TORCH_CHECK(key_cache.is_cuda() && value_cache.is_cuda(), fn, ": caches must be CUDA");
  TORCH_CHECK(key_cache.dtype() == torch::kUInt8 && value_cache.dtype() == torch::kUInt8, fn, ": require uint8");
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4 && key_cache.sizes() == value_cache.sizes(), fn, ": 4D mismatch");
  TORCH_CHECK(key_cache.size(2) == HKV_INK && key_cache.size(3) == HALF_B, fn, ": require H_kv=2, head_size=40 (160 B/tok)");
  num_blocks = key_cache.size(0);
  page = key_cache.size(1);
  TORCH_CHECK(page >= 16 && (page % 16) == 0, fn, ": page must be multiple of 16, got ", page);
  const int64_t half_slab = page * HKV_INK * HALF_B;
  const int64_t s0 = key_cache.stride(0);
  TORCH_CHECK(key_cache.stride(3) == 1 && key_cache.stride(2) == HALF_B && key_cache.stride(1) == HKV_INK * HALF_B &&
                  value_cache.data_ptr<uint8_t>() == key_cache.data_ptr<uint8_t>() + half_slab &&
                  s0 >= 2 * half_slab && value_cache.stride(0) == s0 && (s0 & 15) == 0,
              fn, ": require 16B-aligned kv_cache[:,0] & kv_cache[:,1] (s0 >= 2*half_slab)");
  blk_stride = s0;
}

}  // namespace

// ============================================================================
// Public PyTorch API
// ============================================================================
torch::Tensor alloc_mapped_pinned_u8(int64_t num_bytes, int64_t dev_idx) {
  TORCH_CHECK(num_bytes > 0, "alloc_mapped_pinned_u8: num_bytes must be > 0");
  int dev = (int)dev_idx;
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  const at::cuda::CUDAGuard guard(dev);
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  cudaError_t err = cudaHostAlloc(&host_ptr, (size_t)num_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  TORCH_CHECK(err == cudaSuccess, "alloc_mapped_pinned_u8: cudaHostAlloc failed (", cudaGetErrorString(err), ")");
  err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
  if (err != cudaSuccess) {
    cudaFreeHost(host_ptr);
    TORCH_CHECK(false, "alloc_mapped_pinned_u8: cudaHostGetDevicePointer failed (", cudaGetErrorString(err), ")");
  }
  auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, (c10::DeviceIndex)dev);
  return torch::from_blob(dev_ptr, {num_bytes}, [host_ptr](void*) { cudaFreeHost(host_ptr); }, opts);
}

void ts_qjl2_scatter_write(
    torch::Tensor k_in, torch::Tensor v_in,
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor kv_slot_mapping,
    c10::optional<torch::Tensor> positions,
    c10::optional<torch::Tensor> token_seq_lens,
    torch::Tensor host_k6v4, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_owner, torch::Tensor hot_sig,
    torch::Tensor hot_ref, torch::Tensor hot_cursors,
    int64_t sinks, int64_t recent, int64_t n_sink_slots, int64_t n_rec_slots,
    int64_t seed_k, int64_t seed_qjl, int64_t seed_v) {
  int64_t num_blocks = 0, page = 0, blk_stride = 0;
  check_ts_cache(key_cache, value_cache, "ts_qjl2_scatter_write", num_blocks, page, blk_stride);
  const int64_t T = k_in.size(0);
  if (T == 0) return;

  const at::cuda::CUDAGuard guard(k_in.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int64_t* pos_p = (positions.has_value() && positions->defined() && positions->numel() >= T)
                             ? positions->data_ptr<int64_t>() : nullptr;
  const int* tsl_p = (token_seq_lens.has_value() && token_seq_lens->defined() && token_seq_lens->numel() >= T)
                         ? token_seq_lens->data_ptr<int>() : nullptr;
  const int sinks_al = (sinks > 0) ? (int)((sinks + 15) & ~15LL) : 0;
  const int recent_al = (recent > 0) ? (int)((recent + 15) & ~15LL) : 0;

  k_ink_ts_qjl2_scatter_write<<<(unsigned)T, 128, 0, st>>>(
      reinterpret_cast<const __half*>(k_in.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(v_in.data_ptr<at::Half>()),
      key_cache.data_ptr<uint8_t>(),
      kv_slot_mapping.data_ptr<int64_t>(), pos_p, tsl_p,
      host_k6v4.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),
      hot_map.data_ptr<int>(), hot_owner.data_ptr<int>(),
      reinterpret_cast<uint64_t*>(hot_sig.data_ptr<int64_t>()),
      hot_ref.data_ptr<int>(), hot_cursors.data_ptr<int>(),
      blk_stride, num_blocks * page, (int)page,
      sinks_al, recent_al, (int)n_sink_slots, (int)n_rec_slots,
      (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "ts_qjl2_scatter_write: launch failed");
}

void attn_rel_ts_qjl2_dec_forward(
    torch::Tensor q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor rel_logits, torch::Tensor gate, torch::Tensor sinks_t, torch::Tensor out,
    torch::Tensor block_table, torch::Tensor cache_seqlens, torch::Tensor cu_seqlens_q,
    torch::Tensor o_part, torch::Tensor ml_part,
    torch::Tensor page_scores, torch::Tensor page_slot, torch::Tensor miss_pages,
    torch::Tensor host_k6v4, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_owner, torch::Tensor hot_sig,
    torch::Tensor hot_ref, torch::Tensor hot_cursors,
    c10::optional<torch::Tensor> hot_stats,
    int64_t max_query_len, int64_t num_actual_tokens, double softmax_scale, int64_t num_splits,
    int64_t ts_sinks, int64_t ts_recent, double top_frac,
    int64_t n_sink_slots, int64_t n_rec_slots, int64_t n_cold_slots,
    int64_t seed_k, int64_t seed_qjl, int64_t seed_v) {
  int64_t num_blocks = 0, page = 0, blk_stride = 0;
  check_ts_cache(key_cache, value_cache, "attn_rel_ts_qjl2_dec_forward", num_blocks, page, blk_stride);
  const int B = (int)cache_seqlens.size(0);
  if (B == 0 || q.size(0) == 0) return;

  const at::cuda::CUDAGuard guard(q.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int page_shift = compute_page_shift((int)page);
  const int E = E_REL_GLOB;
  const int E_pad = (int)rel_logits.size(2);
  const int max_pages = (int)page_scores.size(1);
  const int sinks_al = (ts_sinks > 0) ? (int)((ts_sinks + 15) & ~15LL) : 0;
  const int recent_al = (ts_recent > 0) ? (int)((ts_recent + 15) & ~15LL) : 0;
  int64_t* stats_p = (hot_stats.has_value() && hot_stats->defined() && hot_stats->numel() >= 2)
                         ? hot_stats->data_ptr<int64_t>() : nullptr;

  const auto* q_p = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  const auto* kv_p = key_cache.data_ptr<uint8_t>();
  const auto* rel_p = reinterpret_cast<const __half*>(rel_logits.data_ptr<at::Half>());
  const auto* gate_p = reinterpret_cast<const __half*>(gate.data_ptr<at::Half>());
  const auto* sink_p = reinterpret_cast<const __half*>(sinks_t.data_ptr<at::Half>());
  auto* out_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  // 1. Stage-1 HMMA.884 page scorer (with exact sheared rel_logits!)
  const int S1 = std::max(1, std::min(64, 320 / std::max(1, B * HKV_INK)));
  const int R_s1 = (((int)(max_query_len * G_INK) + 7) & ~7);
  const size_t s1_smem = (size_t)(2 * R_s1 * QS * sizeof(__half) + 256 * sizeof(float) + R_s1 * sizeof(const __half*));
  cudaFuncSetAttribute(k_ink_ts_stage1_score<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  k_ink_ts_stage1_score<false><<<dim3(S1, HKV_INK, B), 128, s1_smem, st>>>(
      q_p, kv_p, blk_stride, (int)page, page_shift, rel_p,
      block_table.data_ptr<int>(), block_table.stride(0),
      cache_seqlens.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(), nullptr,
      page_scores.data_ptr<float>(), max_pages, hot_cursors.data_ptr<int>(),
      (int)max_query_len, 0, (int)num_actual_tokens,
      E, E_pad, sinks_al, recent_al, (float)softmax_scale,
      q.stride(0), q.stride(1), rel_logits.stride(0), rel_logits.stride(1),
      (uint32_t)seed_k, (uint32_t)seed_qjl);

  // 2. Stage-1.5 Top-K select + per-head Hot-LRU + PCIe fetch
  k_ink_ts_stage15_select_fetch<<<dim3(HKV_INK, B), 256, 0, st>>>(
      kv_p, blk_stride, (int)page, page_shift,
      block_table.data_ptr<int>(), block_table.stride(0), cache_seqlens.data_ptr<int>(),
      page_scores.data_ptr<float>(), page_slot.data_ptr<int>(), miss_pages.data_ptr<int>(),
      host_k6v4.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),
      hot_map.data_ptr<int>(), hot_owner.data_ptr<int>(),
      reinterpret_cast<uint64_t*>(hot_sig.data_ptr<int64_t>()), hot_ref.data_ptr<int>(),
      hot_cursors.data_ptr<int>(), stats_p,
      max_pages, sinks_al, recent_al, (float)top_frac,
      (int)n_sink_slots, (int)n_rec_slots, (int)n_cold_slots);

  // 3. Stage-2 Volta T_WARPS=4/2 hybrid HMMA.884 decode + combine
  const int max_nr = (int)max_query_len * G_INK;
  const int m_warps = (max_nr <= 8) ? 1 : ((max_nr <= 16) ? 2 : 3);
  const int r_cta = 8 * m_warps;
  const int m_tiles = (max_nr + r_cta - 1) / r_cta;
  const int S_eff = std::max(1, (int)num_splits);
  const float sl2 = (float)(softmax_scale * (double)LOG2E);
  const float vsc_final = INV_SQRT128;
  const bool rel_al4 = (((uintptr_t)rel_p & 3u) == 0) && ((rel_logits.stride(0) & 1) == 0) && ((rel_logits.stride(1) & 1) == 0);
  const bool gate_al4 = (((uintptr_t)gate_p & 3u) == 0) && ((gate.stride(0) & 1) == 0);
  float* op_p = (S_eff > 1) ? o_part.data_ptr<float>() : nullptr;
  float2* ml_p = (S_eff > 1) ? reinterpret_cast<float2*>(ml_part.data_ptr<float>()) : nullptr;

#define LAUNCH_DEC_TS(MW, TW) do { \
    constexpr int smem = DecTSSM<MW, TW>::TOTAL; \
    cudaFuncSetAttribute(k_ink_ts_stage2_dec<MW, TW, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024); \
    k_ink_ts_stage2_dec<MW, TW, false><<<dim3(S_eff, HKV_INK * m_tiles, B), 32 * MW * TW, smem, st>>>( \
        q_p, kv_p, blk_stride, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(), max_pages, \
        rel_p, gate_p, sink_p, out_p, nullptr, op_p, ml_p, \
        block_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(), nullptr, \
        E, E_pad, (int)page, page_shift, (int)block_table.size(1), \
        (int)num_actual_tokens, S_eff, (int)max_query_len, 0, \
        q.stride(0), q.stride(1), rel_logits.stride(0), rel_logits.stride(1), \
        block_table.stride(0), gate.stride(0), sinks_t.stride(0), \
        sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v, rel_al4, gate_al4); \
  } while (0)

  if (m_warps == 1) LAUNCH_DEC_TS(1, 4);
  else if (m_warps == 2) LAUNCH_DEC_TS(2, 2);
  else LAUNCH_DEC_TS(3, 2);
#undef LAUNCH_DEC_TS

  if (S_eff > 1) {
    k_rel_ts_combine<<<dim3((unsigned)q.size(0), HQ_INK), 32, 0, st>>>(
        op_p, ml_p, gate_p, sink_p, out_p, nullptr, (int)num_actual_tokens, S_eff,
        gate.stride(0), sinks_t.stride(0), vsc_final, (uint32_t)seed_v, gate_al4);
  } else if (num_actual_tokens < q.size(0)) {
    cudaMemsetAsync(
        out_p + (size_t)num_actual_tokens * HQ_INK * HD, 0,
        (size_t)(q.size(0) - num_actual_tokens) * HQ_INK * HD * sizeof(__half), st);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "attn_rel_ts_qjl2_dec_forward: launch failed");
}

void attn_rel_ts_qjl2_pf_wmma_forward(
    torch::Tensor q, torch::Tensor r, torch::Tensor rel_proj,
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor host_k6v4, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_sig,
    torch::Tensor gate, torch::Tensor sinks_t, torch::Tensor out,
    torch::Tensor block_table, torch::Tensor cache_seqlens, torch::Tensor cu_seqlens_q,
    int64_t max_query_len, int64_t num_actual_tokens, double softmax_scale,
    int64_t seed_k, int64_t seed_v) {
  int64_t num_blocks = 0, page = 0, blk_stride = 0;
  check_ts_cache(key_cache, value_cache, "attn_rel_ts_qjl2_pf_wmma_forward", num_blocks, page, blk_stride);
  const int B = (int)cache_seqlens.size(0);
  if (B == 0 || num_actual_tokens <= 0) return;

  const at::cuda::CUDAGuard guard(q.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int page_shift = compute_page_shift((int)page);
  const int E = (int)rel_proj.size(1);
  const auto* gate_p = reinterpret_cast<const __half*>(gate.data_ptr<at::Half>());
  const bool gate_al4 = (((uintptr_t)gate_p & 3u) == 0) && ((gate.stride(0) & 1) == 0);

  constexpr int NTT = 2, BN = 32, MINB = 1;
  constexpr size_t smem = WmmaTSSmem<NTT, BN>::TOTAL;
  cudaFuncSetAttribute(k_ink_ts_pf_wmma<NTT, BN, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  const int m_tiles = (int)((max_query_len + 16 * NTT - 1) / (16 * NTT));
  k_ink_ts_pf_wmma<NTT, BN, MINB><<<dim3(m_tiles, HKV_INK, B), 96 * NTT, smem, st>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(r.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(rel_proj.data_ptr<at::Half>()),
      key_cache.data_ptr<uint8_t>(), blk_stride,
      host_k6v4.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),
      hot_map.data_ptr<int>(), reinterpret_cast<const uint64_t*>(hot_sig.data_ptr<int64_t>()),
      block_table.data_ptr<int>(), cache_seqlens.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(),
      gate_p, reinterpret_cast<const __half*>(sinks_t.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      q.stride(0), r.stride(0), block_table.stride(0), gate.stride(0), sinks_t.stride(0),
      (int)page, page_shift, (int)block_table.size(1), (int)num_actual_tokens,
      E, (float)softmax_scale, (uint32_t)seed_k, (uint32_t)seed_v, gate_al4);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "attn_rel_ts_qjl2_pf_wmma_forward: launch failed");
}

void dfly2_ts_qjl2_ctx_attn_forward(
    torch::Tensor q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor rel_all, torch::Tensor out, c10::optional<torch::Tensor> lse_out,
    torch::Tensor block_table, torch::Tensor ctx_lens, torch::Tensor anchor_pos,
    torch::Tensor o_part, torch::Tensor ml_part,
    torch::Tensor page_scores, torch::Tensor page_slot, torch::Tensor miss_pages,
    torch::Tensor host_k6v4, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_owner, torch::Tensor hot_sig,
    torch::Tensor hot_ref, torch::Tensor hot_cursors,
    c10::optional<torch::Tensor> hot_stats,
    int64_t Q, int64_t slot_fixed, double softmax_scale, int64_t num_splits,
    int64_t ts_sinks, int64_t ts_recent, double top_frac,
    int64_t n_sink_slots, int64_t n_rec_slots, int64_t n_cold_slots,
    int64_t seed_k, int64_t seed_qjl, int64_t seed_v) {
  int64_t num_blocks = 0, page = 0, blk_stride = 0;
  check_ts_cache(key_cache, value_cache, "dfly2_ts_qjl2_ctx_attn_forward", num_blocks, page, blk_stride);
  const int B = (int)ctx_lens.size(0);
  if (B == 0 || Q <= 0) return;

  const at::cuda::CUDAGuard guard(q.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int page_shift = compute_page_shift((int)page);
  const int max_pages = (int)page_scores.size(1);
  const int sinks_al = (ts_sinks > 0) ? (int)((ts_sinks + 15) & ~15LL) : 0;
  const int recent_al = (ts_recent > 0) ? (int)((ts_recent + 15) & ~15LL) : 0;
  int64_t* stats_p = (hot_stats.has_value() && hot_stats->defined() && hot_stats->numel() >= 2)
                         ? hot_stats->data_ptr<int64_t>() : nullptr;
  float* lse_p = (lse_out.has_value() && lse_out->defined() && lse_out->numel() > 0)
                     ? lse_out->data_ptr<float>() : nullptr;

  const auto* q_p = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  const auto* kv_p = key_cache.data_ptr<uint8_t>();
  const auto* rel_p = reinterpret_cast<const __half*>(rel_all.data_ptr<at::Half>());
  auto* out_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  const int S1 = std::max(1, std::min(64, 320 / std::max(1, B * HKV_INK)));
  const int R_s1 = (((int)(Q * G_INK) + 7) & ~7);
  const size_t s1_smem = (size_t)(2 * R_s1 * QS * sizeof(__half) + 256 * sizeof(float) + R_s1 * sizeof(const __half*));
  cudaFuncSetAttribute(k_ink_ts_stage1_score<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  k_ink_ts_stage1_score<true><<<dim3(S1, HKV_INK, B), 128, s1_smem, st>>>(
      q_p, kv_p, blk_stride, (int)page, page_shift, rel_p,
      block_table.data_ptr<int>(), block_table.stride(0),
      ctx_lens.data_ptr<int>(), nullptr, anchor_pos.data_ptr<int>(),
      page_scores.data_ptr<float>(), max_pages, hot_cursors.data_ptr<int>(),
      (int)Q, (int)slot_fixed, (int)(B * Q),
      E_REL_GLOB, E_REL_GLOB, sinks_al, recent_al, (float)softmax_scale,
      q.stride(0), q.stride(1), rel_all.stride(0), rel_all.stride(1),
      (uint32_t)seed_k, (uint32_t)seed_qjl);

  k_ink_ts_stage15_select_fetch<<<dim3(HKV_INK, B), 256, 0, st>>>(
      kv_p, blk_stride, (int)page, page_shift,
      block_table.data_ptr<int>(), block_table.stride(0), ctx_lens.data_ptr<int>(),
      page_scores.data_ptr<float>(), page_slot.data_ptr<int>(), miss_pages.data_ptr<int>(),
      host_k6v4.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),
      hot_map.data_ptr<int>(), hot_owner.data_ptr<int>(),
      reinterpret_cast<uint64_t*>(hot_sig.data_ptr<int64_t>()), hot_ref.data_ptr<int>(),
      hot_cursors.data_ptr<int>(), stats_p,
      max_pages, sinks_al, recent_al, (float)top_frac,
      (int)n_sink_slots, (int)n_rec_slots, (int)n_cold_slots);

  const int S_eff = std::max(1, (int)num_splits);
  const float sl2 = (float)(softmax_scale * (double)LOG2E);
  const float vsc_final = INV_SQRT128;
  float* op_p = (S_eff > 1) ? o_part.data_ptr<float>() : nullptr;
  float2* ml_p = (S_eff > 1) ? reinterpret_cast<float2*>(ml_part.data_ptr<float>()) : nullptr;

#define LAUNCH_DFLY_TS(MW, TW) do { \
    constexpr int smem = DecTSSM<MW, TW>::TOTAL; \
    cudaFuncSetAttribute(k_ink_ts_stage2_dec<MW, TW, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024); \
    k_ink_ts_stage2_dec<MW, TW, true><<<dim3(S_eff, HKV_INK, B), 32 * MW * TW, smem, st>>>( \
        q_p, kv_p, blk_stride, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(), max_pages, \
        rel_p, nullptr, nullptr, out_p, lse_p, op_p, ml_p, \
        block_table.data_ptr<int>(), ctx_lens.data_ptr<int>(), nullptr, anchor_pos.data_ptr<int>(), \
        E_REL_GLOB, E_REL_GLOB, (int)page, page_shift, (int)block_table.size(1), \
        (int)(B * Q), S_eff, (int)Q, (int)slot_fixed, \
        q.stride(0), q.stride(1), rel_all.stride(0), rel_all.stride(1), \
        block_table.stride(0), 0, 0, \
        sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v, false, false); \
  } while (0)

  if (Q <= 2) LAUNCH_DFLY_TS(1, 4);
  else if (Q <= 5) LAUNCH_DFLY_TS(2, 2);
  else LAUNCH_DFLY_TS(3, 2);
#undef LAUNCH_DFLY_TS

  if (S_eff > 1) {
    k_rel_ts_combine<<<dim3((unsigned)(B * Q), HQ_INK), 32, 0, st>>>(
        op_p, ml_p, nullptr, nullptr, out_p, lse_p, (int)(B * Q), S_eff,
        0, 0, vsc_final, (uint32_t)seed_v, false);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "dfly2_ts_qjl2_ctx_attn_forward: launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_mapped_pinned_u8", &alloc_mapped_pinned_u8, "Allocate zero-copy mapped pinned host RAM slab");
  m.def("ts_qjl2_scatter_write", &ts_qjl2_scatter_write, "Scatter-write Tier-0 VRAM index + Tier-1/2 per-head K6V4");
  m.def("attn_rel_ts_qjl2_dec_forward", &attn_rel_ts_qjl2_dec_forward, "Volta sm_70 TS-QJL2(K6V4) relative-bias decode/verify");
  m.def("attn_rel_ts_qjl2_pf_wmma_forward", &attn_rel_ts_qjl2_pf_wmma_forward, "Volta sm_70 TS-QJL2(K6V4) on-the-fly WMMA prefill");
  m.def("dfly2_ts_qjl2_ctx_attn_forward", &dfly2_ts_qjl2_ctx_attn_forward, "Volta sm_70 DFly2-KV TS-QJL2(K6V4) ctx attn");
}
