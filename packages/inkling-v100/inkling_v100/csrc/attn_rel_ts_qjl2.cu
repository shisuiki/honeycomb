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
#include <cstring>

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

// Unified Host-Slab precision enum (shared across Q27, Q4S, and Inkling-2-Mini; HD=128):
//   HOST_PREC_NONE = 0: 0 B
//   HOST_PREC_INT8 = 1: 144 B/tok/h (128 B sym int8 + 16 B 4xFP32 group-32 scales, 16B-aligned)
//   HOST_PREC_FP16 = 2: 256 B/tok/h (128 x FP16, 16B-aligned)
//   HOST_PREC_K6V4 = 3: 2688 B / (16-tok sub_id, h) compact K6V4 slab (168 B/tok/h)
constexpr int HOST_PREC_NONE = 0;
constexpr int HOST_PREC_INT8 = 1;
constexpr int HOST_PREC_FP16 = 2;
constexpr int HOST_PREC_K6V4 = 3;

__host__ __device__ constexpr int host_plane_bytes(int prec) {
  return (prec == HOST_PREC_FP16) ? 256 : ((prec == HOST_PREC_INT8) ? 144 : 0);
}

__host__ __device__ constexpr int host_sub_bytes(int k_prec, int v_prec) {
  return (k_prec == HOST_PREC_K6V4 || v_prec == HOST_PREC_K6V4)
             ? SUB_BYTES
             : (PT * (host_plane_bytes(k_prec) + host_plane_bytes(v_prec)));
}

// Exact sphere S^{127} Lloyd-Max constants (verified via kv_methods.compute_sphere_lloyd_max)
constexpr float C_LM1_F32 = 0.7994444f;       // Exact S^{127} 1-bit Lloyd-Max centroid
constexpr float C_QJL_FAC = 0.110778366f;     // Exact sqrt(pi / (2 * 128))
constexpr float C_V2_BND = 0.9786766f;        // Exact S^{127} 2-bit Lloyd-Max boundary
constexpr uint16_t C_V2_LO_H16 = 0x373du;     // 0.4523566f in FP16
constexpr uint16_t C_V2_HI_H16 = 0x3e05u;     // 1.5049965f in FP16

// IEEE-aligned FP6 E2M3 constants for Tier-1/Tier-2 K6 (30.82 dB Gaussian SQNR, zero-SHFL decode)
constexpr float E2M3_SC = 0.25744337f;
constexpr float INV_E2M3_SC = 3.8843496f;
constexpr float E2M3_DEQ_SCALE = 8435.9043f;  // E2M3_SC * 32768.0f (exact 2^15 compensation for Stage-2)
constexpr float E2M3_SMEM_SCALE = 2.059547f;  // E2M3_SC * 8.0f (used after hmul2u(..., 0x6C006C00u) in WMMA prefill)

// Sphere S^{127} 4-bit Lloyd-Max positive boundaries for branchless register-compare V4 encoding
constexpr float C_BND4_0 = 0.2547779f;
constexpr float C_BND4_1 = 0.5159565f;
constexpr float C_BND4_2 = 0.7900899f;
constexpr float C_BND4_3 = 1.0860629f;
constexpr float C_BND4_4 = 1.4189456f;
constexpr float C_BND4_5 = 1.8179350f;
constexpr float C_BND4_6 = 2.3607533f;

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

__device__ __forceinline__ unsigned hmul2u(unsigned a, unsigned b) {
  const __half2 ha = *reinterpret_cast<const __half2*>(&a);
  const __half2 hb = *reinterpret_cast<const __half2*>(&b);
  const __half2 r = __hmul2(ha, hb);
  return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ unsigned hadd2u(unsigned a, unsigned b) {
  const __half2 ha = *reinterpret_cast<const __half2*>(&a);
  const __half2 hb = *reinterpret_cast<const __half2*>(&b);
  const __half2 r = __hadd2(ha, hb);
  return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ unsigned hfma2u(unsigned a, unsigned b, unsigned c) {
  const __half2 ha = *reinterpret_cast<const __half2*>(&a);
  const __half2 hb = *reinterpret_cast<const __half2*>(&b);
  const __half2 hc = *reinterpret_cast<const __half2*>(&c);
  const __half2 r = __hfma2(ha, hb, hc);
  return *reinterpret_cast<const unsigned*>(&r);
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

// Zero-SHFL pure-ALU FP6 E2M3 decoder (scale 2^-15 in IEEE FP16) for byte-paired 4-tuples:
//   hi16 = hi4[0] | (hi4[2] << 4) | (hi4[1] << 8) | (hi4[3] << 12)
//   lo8  = lo2[0] | (lo2[2] << 2) | (lo2[1] << 4) | (lo2[3] << 6)
__device__ __forceinline__ void k6x4_to_h2(unsigned hi16, unsigned lo8, unsigned& b0, unsigned& b1) {
  const unsigned hp = __byte_perm(hi16, 0u, 0x4140);
  const unsigned lp = (lo8 & 0xFu) | ((lo8 & 0xF0u) << 12);
  b0 = ((hp & 0x00080008u) << 12) | ((hp & 0x00070007u) << 9) | ((lp & 0x00030003u) << 7);
  b1 = ((hp & 0x00800080u) << 8)  | ((hp & 0x00700070u) << 5) | ((lp & 0x000C000Cu) << 5);
}

// Zero-SHFL FP16x2 0x3C40 odd deg-5 polynomial V4 decoder (20.185 dB) for byte-paired 4-tuples:
//   v16 = v0 | (v2 << 4) | (v1 << 8) | (v3 << 12)
__device__ __forceinline__ void v4x4_to_h2(unsigned v16, unsigned& b0, unsigned& b1) {
  constexpr unsigned C1 = 0x401E401Eu;
  constexpr unsigned C3 = 0x31E531E5u;
  constexpr unsigned C5 = 0x3AAC3AACu;
  constexpr unsigned NEG1 = 0xBC00BC00u;
  constexpr unsigned BIAS = 0x3C403C40u;

  const unsigned vp = __byte_perm(v16, 0u, 0x4140);
  const unsigned x0 = hadd2u(((vp & 0x00070007u) << 7) | BIAS, NEG1);
  const unsigned x0_2 = hmul2u(x0, x0);
  const unsigned x0_s = x0 ^ ((vp & 0x00080008u) << 12);
  b0 = hmul2u(hfma2u(hfma2u(C5, x0_2, C3), x0_2, C1), x0_s);

  const unsigned x1 = hadd2u(((vp & 0x00700070u) << 3) | BIAS, NEG1);
  const unsigned x1_2 = hmul2u(x1, x1);
  const unsigned x1_s = x1 ^ ((vp & 0x00800080u) << 8);
  b1 = hmul2u(hfma2u(hfma2u(C5, x1_2, C3), x1_2, C1), x1_s);
}

// Branchless pure-ALU RNE FP6 E2M3 encoder (returns 6-bit sign-magnitude code 0..63)
__device__ __forceinline__ unsigned quant_k6_e2m3(float z) {
  const unsigned sgn = (z < 0.0f) ? 32u : 0u;
  const float a = fminf(fabsf(z) * INV_E2M3_SC, 15.0f);
  const unsigned sub_c = (unsigned)__float2int_rn(a * 4.0f);
  const unsigned u = __float_as_uint(a);
  const unsigned rounded = u + 0x0007FFFFu + ((u >> 20) & 1u);
  const unsigned e = (rounded >> 23) - 127u;
  const unsigned m = (rounded >> 20) & 7u;
  const unsigned norm_c = min((e << 3) | m, 31u);
  const unsigned code = (a < 2.0f) ? sub_c : norm_c;
  return sgn | code;
}

// Branchless zero-SHFL 3-compare register-select V4 encoder against C_BND4
__device__ __forceinline__ unsigned quant_v4_code(float z) {
  const unsigned sgn = (z < 0.0f) ? 8u : 0u;
  const float a = fabsf(z);
  const bool ge3 = (a >= C_BND4_3);
  const float b1 = ge3 ? C_BND4_5 : C_BND4_1;
  const bool ge_m = (a >= b1);
  const float b2 = ge3 ? (ge_m ? C_BND4_6 : C_BND4_4)
                       : (ge_m ? C_BND4_2 : C_BND4_0);
  const unsigned lo = (ge3 ? 4u : 0u) | (ge_m ? 2u : 0u) | ((a >= b2) ? 1u : 0u);
  return sgn | lo;
}

// Lock-free generation-pinned 3-zone slot allocator (2-phase -cur_gen eviction guard & O(1) full-zone bailout!)
// hot_cursors layout [8]: [0..2] = zone clock hands, [3] = step cur_gen, [4..6] = zone_full_gen[0..2].
__device__ __forceinline__ int alloc_hot_slot_single(
    int sub_h_id, int zone, int z_base, int z_size, int cur_gen,
    int* __restrict__ hot_map, int* __restrict__ hot_owner,
    uint64_t* __restrict__ hot_sig, int* __restrict__ hot_ref, int* __restrict__ hot_cursors) {
  if (z_size <= 0 || cur_gen <= 0) return -1;
  if (__ldcg(&hot_cursors[4 + zone]) == cur_gen) return -1;

  int new_slot = -1;
  const unsigned base_t = (unsigned)atomicAdd(&hot_cursors[zone], 1);
  int adv_steps = 0;
  const int p0_lim = min(z_size, 64);
  for (int pass = 0; pass < 2 && new_slot < 0; pass++) {
    const int lim = (pass == 0) ? p0_lim : z_size;
    for (int step = 0; step < lim; step++) {
      const int cand = z_base + (int)((base_t + (unsigned)step) % (unsigned)z_size);
      const int r = __ldcg(&hot_ref[cand]);
      if (r < 0 || r == cur_gen) continue;
      if (pass == 0 && zone == 2 && r == cur_gen - 1) {
        atomicCAS(&hot_ref[cand], r, 0);
        continue;
      }
      if (atomicCAS(&hot_ref[cand], r, -cur_gen) == r) {
        new_slot = cand;
        adv_steps = step;
        break;
      }
    }
  }
  if (new_slot < 0) {
    atomicExch(&hot_cursors[4 + zone], cur_gen);
    return -1;
  }
  if (adv_steps > 0) {
    atomicAdd(&hot_cursors[zone], adv_steps);
  }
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
// Unified Host-Slab (HD=128) Warp Store / Coalesced PCIe Issue / Decode & Hot-K6V4 Promotion
// ============================================================================
struct HostPlaneRaw {
  uint2 v;
  float sc;
};

template <int PREC>
__device__ __forceinline__ void store_host_plane(
    uint8_t* dst, float a0, float a1, float a2, float a3, int lane) {
  if constexpr (PREC == HOST_PREC_FP16) {
    uint2 p;
    __half2* h2 = reinterpret_cast<__half2*>(&p);
    h2[0] = __floats2half2_rn(a0, a1);
    h2[1] = __floats2half2_rn(a2, a3);
    *reinterpret_cast<uint2*>(dst + lane * 8) = p;
  } else if constexpr (PREC == HOST_PREC_INT8) {
    float amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc = amax * (1.0f / 127.0f);
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(a0 * inv_sc)));
    const int q1 = max(-127, min(127, __float2int_rn(a1 * inv_sc)));
    const int q2 = max(-127, min(127, __float2int_rn(a2 * inv_sc)));
    const int q3 = max(-127, min(127, __float2int_rn(a3 * inv_sc)));
    const uint32_t packed =
        ((uint32_t)(uint8_t)(int8_t)q0) |
        ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
        ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
        ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    *reinterpret_cast<uint32_t*>(dst + lane * 4) = packed;
    const float sc_out = __shfl_sync(0xffffffffu, sc, (lane & 3) << 3);
    if (lane < 4) {
      reinterpret_cast<float*>(dst + 128)[lane] = sc_out;
    }
  }
}

template <int PREC>
__device__ __forceinline__ HostPlaneRaw issue_host_plane(const uint8_t* src, int lane) {
  HostPlaneRaw r;
  if constexpr (PREC == HOST_PREC_FP16) {
    r.v = ldg8(src + lane * 8);
    r.sc = 0.0f;
  } else if constexpr (PREC == HOST_PREC_INT8) {
    r.v.x = ldg4(src + lane * 4);
    r.v.y = 0u;
    r.sc = (lane < 4) ? __ldg(reinterpret_cast<const float*>(src + 128) + lane) : 0.0f;
  } else {
    r.v = make_uint2(0u, 0u);
    r.sc = 0.0f;
  }
  return r;
}

template <int PREC>
__device__ __forceinline__ void decode_host_plane_f4(
    const HostPlaneRaw& r, int lane, float& f0, float& f1, float& f2, float& f3) {
  if constexpr (PREC == HOST_PREC_FP16) {
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&r.v.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&r.v.y));
    f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
  } else if constexpr (PREC == HOST_PREC_INT8) {
    const float sc = __shfl_sync(0xffffffffu, r.sc, lane >> 3);
    const uint32_t w = r.v.x;
    f0 = (float)(int8_t)(w & 0xFFu) * sc;
    f1 = (float)(int8_t)((w >> 8) & 0xFFu) * sc;
    f2 = (float)(int8_t)((w >> 16) & 0xFFu) * sc;
    f3 = (float)(int8_t)(w >> 24) * sc;
  } else {
    f0 = f1 = f2 = f3 = 0.0f;
  }
}

template <int PREC>
__device__ __forceinline__ uint2 decode_host_plane_h2(const HostPlaneRaw& r, int lane) {
  if constexpr (PREC == HOST_PREC_FP16) {
    return r.v;
  } else if constexpr (PREC == HOST_PREC_INT8) {
    float f0, f1, f2, f3;
    decode_host_plane_f4<HOST_PREC_INT8>(r, lane, f0, f1, f2, f3);
    uint2 out;
    __half2* h2 = reinterpret_cast<__half2*>(&out);
    h2[0] = __floats2half2_rn(f0, f1);
    h2[1] = __floats2half2_rn(f2, f3);
    return out;
  } else {
    return make_uint2(0u, 0u);
  }
}

template <int K_PREC, int V_PREC>
__device__ __forceinline__ void quant_host_tok_to_k6v4(
    const uint8_t* __restrict__ host_sub,
    uint8_t* __restrict__ dst_sub,
    int tok, int h, uint32_t seed_k, uint32_t seed_v, int lane) {
  constexpr int kb = host_plane_bytes(K_PREC);
  constexpr int vb = host_plane_bytes(V_PREC);
  const HostPlaneRaw rk = issue_host_plane<K_PREC>(host_sub + (int64_t)tok * kb, lane);
  const HostPlaneRaw rv = issue_host_plane<V_PREC>(host_sub + (int64_t)PT * kb + (int64_t)tok * vb, lane);

  float k0, k1, k2, k3;
  decode_host_plane_f4<K_PREC>(rk, lane, k0, k1, k2, k3);
  float kn2 = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) kn2 += __shfl_xor_sync(0xffffffffu, kn2, d);
  const __half k_rms_h = __float2half_rn(sqrtf(kn2 * (1.0f / 128.0f)));
  const float k_rms_q = __half2float(k_rms_h);
  const float inv_k = (k_rms_q > 1e-12f) ? (1.0f / k_rms_q) : 0.0f;
  apply_signs4(k0, k1, k2, k3, rademacher4_bits(seed_k, h, lane));
  fwht128_warp<true>(k0, k1, k2, k3, lane);
  const unsigned c0 = quant_k6_e2m3(k0 * inv_k);
  const unsigned c1 = quant_k6_e2m3(k1 * inv_k);
  const unsigned c2 = quant_k6_e2m3(k2 * inv_k);
  const unsigned c3 = quant_k6_e2m3(k3 * inv_k);
  const uint16_t k6_hi_h = (uint16_t)(((c0 >> 2) & 0xFu) | (((c2 >> 2) & 0xFu) << 4)
                                    | (((c1 >> 2) & 0xFu) << 8) | (((c3 >> 2) & 0xFu) << 12));
  const uint8_t k6_lo_b = (uint8_t)((c0 & 3u) | ((c2 & 3u) << 2) | ((c1 & 3u) << 4) | ((c3 & 3u) << 6));
  *reinterpret_cast<uint16_t*>(dst_sub + tok * 64 + lane * 2) = k6_hi_h;
  dst_sub[1024 + tok * 32 + lane] = k6_lo_b;

  float v0, v1, v2, v3;
  decode_host_plane_f4<V_PREC>(rv, lane, v0, v1, v2, v3);
  float vn2 = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) vn2 += __shfl_xor_sync(0xffffffffu, vn2, d);
  const __half v_rms_h = __float2half_rn(sqrtf(vn2 * (1.0f / 128.0f)));
  const float v_rms_q = __half2float(v_rms_h);
  const float inv_v = (v_rms_q > 1e-12f) ? (1.0f / v_rms_q) : 0.0f;
  apply_signs4(v0, v1, v2, v3, rademacher4_bits(seed_v, h, lane));
  fwht128_warp<true>(v0, v1, v2, v3, lane);
  const unsigned u0 = quant_v4_code(v0 * inv_v);
  const unsigned u1 = quant_v4_code(v1 * inv_v);
  const unsigned u2 = quant_v4_code(v2 * inv_v);
  const unsigned u3 = quant_v4_code(v3 * inv_v);
  const uint16_t v4_h = (uint16_t)(u0 | (u2 << 4) | (u1 << 8) | (u3 << 12));
  *reinterpret_cast<uint16_t*>(dst_sub + 1536 + tok * 64 + lane * 2) = v4_h;

  if (lane == 0) {
    __half* mp = reinterpret_cast<__half*>(dst_sub + 2560 + tok * 8);
    mp[0] = k_rms_h;
    mp[1] = v_rms_h;
    mp[2] = __float2half_rn(0.0f);
    mp[3] = __float2half_rn(0.0f);
  }
}

// ============================================================================
// Op 1: ts_qjl2_scatter_write (1 CTA = 128 threads = 4 warps/tok: K0, K1, V0, V1)
//   ZERO Host-RAM duplication: writes a SINGLE host_slab (compact K6V4 OR raw INT8/FP16).
// ============================================================================
template <int K_PREC, int V_PREC>
__global__ void __launch_bounds__(128)
k_ink_ts_qjl2_scatter_write(
    const __half* __restrict__ k_in,     // [T, H_kv=2, 128] fp16
    const __half* __restrict__ v_in,     // [T, H_kv=2, 128] fp16
    uint8_t* __restrict__ kv_base,       // [num_blocks, 2, page, 2, 40] uint8
    const int64_t* __restrict__ kv_slots,
    const int64_t* __restrict__ positions,
    const int* __restrict__ token_seq_lens,
    uint8_t* __restrict__ host_slab,
    uint8_t* __restrict__ hot_k6v4,
    int* __restrict__ hot_map,
    int* __restrict__ hot_owner,
    uint64_t* __restrict__ hot_sig,
    int* __restrict__ hot_ref,
    int* __restrict__ hot_cursors,
    int64_t blk_stride, int64_t max_slots, int page,
    int sinks, int recent, int n_sink_slots, int n_rec_slots,
    uint32_t seed_k, uint32_t seed_qjl, uint32_t seed_v) {
  constexpr bool HOST_IS_K6V4 = (K_PREC == HOST_PREC_K6V4);
  constexpr int H_KB = host_plane_bytes(K_PREC);
  constexpr int H_VB = host_plane_bytes(V_PREC);
  constexpr int64_t H_SUB = (int64_t)host_sub_bytes(K_PREC, V_PREC);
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

  float k_rot0 = 0.f, k_rot1 = 0.f, k_rot2 = 0.f, k_rot3 = 0.f;
  float k_inv_rms = 0.f;
  __half k_rms_h = __float2half_rn(0.f);

  if (warp < HKV_INK) {
    const int h = warp;
    int hslot = -1;
    if (valid) {
      const int sub_h_id = sub_id * HKV_INK + h;
      uint8_t* host_sub = host_slab + (int64_t)sub_h_id * H_SUB;

      const __half* src = k_in + ((int64_t)t * HKV_INK + h) * HD + lane * 4;
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(src));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(src + 2));
      float a0 = f01.x, a1 = f01.y, a2 = f23.x, a3 = f23.y;

      // 0. If unified host slab (INT8/FP16), write raw unrotated K before FWHT!
      if constexpr (!HOST_IS_K6V4) {
        store_host_plane<K_PREC>(host_sub + (int64_t)sub_off * H_KB, a0, a1, a2, a3, lane);
      }

      float n2 = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)));
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, d);
      k_rms_h = __float2half_rn(sqrtf(n2 * (1.0f / 128.0f)));
      const float k_rms_q = __half2float(k_rms_h);
      k_inv_rms = (k_rms_q > 1e-12f) ? (1.0f / k_rms_q) : 0.f;

      apply_signs4(a0, a1, a2, a3, rademacher4_bits(seed_k, h, lane));
      fwht128_warp<true>(a0, a1, a2, a3, lane);
      k_rot0 = a0; k_rot1 = a1; k_rot2 = a2; k_rot3 = a3;

      // 1. Compact K6 -> mapped host_slab when HOST_IS_K6V4
      if constexpr (HOST_IS_K6V4) {
        const unsigned c0 = quant_k6_e2m3(a0 * k_inv_rms);
        const unsigned c1 = quant_k6_e2m3(a1 * k_inv_rms);
        const unsigned c2 = quant_k6_e2m3(a2 * k_inv_rms);
        const unsigned c3 = quant_k6_e2m3(a3 * k_inv_rms);
        const uint16_t k6_hi_h = (uint16_t)(((c0 >> 2) & 0xFu) | (((c2 >> 2) & 0xFu) << 4)
                                          | (((c1 >> 2) & 0xFu) << 8) | (((c3 >> 2) & 0xFu) << 12));
        const uint8_t k6_lo_b = (uint8_t)((c0 & 3u) | ((c2 & 3u) << 2) | ((c1 & 3u) << 4) | ((c3 & 3u) << 6));
        *reinterpret_cast<uint16_t*>(host_sub + sub_off * 64 + lane * 2) = k6_hi_h;
        host_sub[1024 + sub_off * 32 + lane] = k6_lo_b;
        if (lane == 0) reinterpret_cast<__half*>(host_sub + 2560 + sub_off * 8)[0] = k_rms_h;
      }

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

      if (lane == 0) {
        if (token_seq_lens != nullptr || sub_off == 0) {
          const int cur = __ldcg(&hot_map[sub_h_id]);
          if (cur >= 0) {
            const int old_s = atomicExch(&hot_map[sub_h_id], -1);
            if (old_s >= 0 && atomicCAS(&hot_owner[old_s], sub_h_id, -1) == sub_h_id) {
              hot_sig[old_s] = 0ULL;
            }
          }
          hslot = -1;
        } else {
          const int cur = __ldcg(&hot_map[sub_h_id]);
          if (cur >= 0 && __ldcg(&hot_owner[cur]) == sub_h_id &&
              (uint64_t)__ldcg(reinterpret_cast<const unsigned long long*>(&hot_sig[cur])) != 0ULL) {
            hslot = cur;
          } else {
            hslot = -1;
          }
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
      const unsigned c0 = quant_k6_e2m3(k_rot0 * k_inv_rms);
      const unsigned c1 = quant_k6_e2m3(k_rot1 * k_inv_rms);
      const unsigned c2 = quant_k6_e2m3(k_rot2 * k_inv_rms);
      const unsigned c3 = quant_k6_e2m3(k_rot3 * k_inv_rms);
      const uint16_t k6_hi_h = (uint16_t)(((c0 >> 2) & 0xFu) | (((c2 >> 2) & 0xFu) << 4)
                                        | (((c1 >> 2) & 0xFu) << 8) | (((c3 >> 2) & 0xFu) << 12));
      const uint8_t k6_lo_b = (uint8_t)((c0 & 3u) | ((c2 & 3u) << 2) | ((c1 & 3u) << 4) | ((c3 & 3u) << 6));
      uint8_t* hot_sub = hot_k6v4 + (int64_t)hslot * SUB_BYTES;
      *reinterpret_cast<uint16_t*>(hot_sub + sub_off * 64 + lane * 2) = k6_hi_h;
      hot_sub[1024 + sub_off * 32 + lane] = k6_lo_b;
      if (lane == 0) reinterpret_cast<__half*>(hot_sub + 2560 + sub_off * 8)[0] = k_rms_h;
    }
    return;
  }

  // Warps 2, 3: V0, V1 -> V_2b (VRAM) + host_slab (K6V4 or raw INT8/FP16) + optional hot_k6v4
  if (valid) {
    const int h = warp - HKV_INK;
    const int sub_h_id = sub_id * HKV_INK + h;
    uint8_t* host_sub = host_slab + (int64_t)sub_h_id * H_SUB;
    const __half* src = v_in + ((int64_t)t * HKV_INK + h) * HD + lane * 4;
    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(src));
    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(src + 2));
    float a0 = f01.x, a1 = f01.y, a2 = f23.x, a3 = f23.y;

    if constexpr (!HOST_IS_K6V4) {
      store_host_plane<V_PREC>(host_sub + (int64_t)PT * H_KB + (int64_t)sub_off * H_VB, a0, a1, a2, a3, lane);
    }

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

    // 2. V4 -> host_slab (when HOST_IS_K6V4) & optional hot_k6v4 write-through
    const int hslot = s_hslot[h];
    if (HOST_IS_K6V4 || hslot >= 0) {
      const unsigned v0 = quant_v4_code(z0);
      const unsigned v1 = quant_v4_code(z1);
      const unsigned v2 = quant_v4_code(z2);
      const unsigned v3 = quant_v4_code(z3);
      const uint16_t v4_h = (uint16_t)(v0 | (v2 << 4) | (v1 << 8) | (v3 << 12));
      if constexpr (HOST_IS_K6V4) {
        *reinterpret_cast<uint16_t*>(host_sub + 1536 + sub_off * 64 + lane * 2) = v4_h;
        if (lane == 0) reinterpret_cast<__half*>(host_sub + 2560 + sub_off * 8)[1] = v_rms_h;
      }
      if (hslot >= 0) {
        uint8_t* hot_sub = hot_k6v4 + (int64_t)hslot * SUB_BYTES;
        *reinterpret_cast<uint16_t*>(hot_sub + 1536 + sub_off * 64 + lane * 2) = v4_h;
        if (lane == 0) reinterpret_cast<__half*>(hot_sub + 2560 + sub_off * 8)[1] = v_rms_h;
      }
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
//   Grid: (HKV=2, B), 256 threads/CTA.
//   Compact host_k6v4: 168-uint4 burst memcpy (2688 B); Unified INT8/FP16: in-register FWHT->K6V4!
// ============================================================================
template <int K_PREC, int V_PREC>
__global__ void __launch_bounds__(256, 2)
k_ink_ts_stage15_select_fetch(
    const uint8_t* __restrict__ kv_base, int64_t blk_stride, int page, int page_shift,
    const int* __restrict__ block_table, int64_t stride_bt,
    const int* __restrict__ cache_seqlens,
    const float* __restrict__ page_scores,
    int* __restrict__ page_slot,     // [B * 2, max_pages] int32 output (-1 = cold, >=0 = hot slot)
    int* __restrict__ miss_pages,    // [B * 2, max_pages] int32 scratch
    const uint8_t* __restrict__ host_slab,
    uint8_t* __restrict__ hot_k6v4,
    int* __restrict__ hot_map,
    int* __restrict__ hot_owner,
    uint64_t* __restrict__ hot_sig,
    int* __restrict__ hot_ref,
    int* __restrict__ hot_cursors,
    int64_t* __restrict__ hot_stats,
    int max_pages, int sinks, int recent, float top_frac,
    int n_sink_slots, int n_rec_slots, int n_cold_slots,
    uint32_t seed_k, uint32_t seed_v) {
  constexpr bool HOST_IS_K6V4 = (K_PREC == HOST_PREC_K6V4);
  constexpr int64_t H_SUB = (int64_t)host_sub_bytes(K_PREC, V_PREC);
  constexpr int BATCH = 8;
  __shared__ float s_red[8];
  __shared__ int s_cnt[8];
  __shared__ int s_tie_rem;
  __shared__ int s_miss_cnt;
  __shared__ int s_b_p[BATCH];
  __shared__ int s_b_slot[BATCH];
  __shared__ int s_b_subh[BATCH];
  __shared__ int s_b_need_copy[BATCH];
  __shared__ uint64_t s_b_sig[BATCH];
  __shared__ int s_batch_cnt;

  const int h = blockIdx.x;
  const int b = blockIdx.y;
  const int bh = b * HKV_INK + h;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  const int seqlen_k = cache_seqlens[b];
  if (seqlen_k <= 0) return;
  const int n_pages = min(max_pages, (seqlen_k + PT - 1) / PT);
  const int p_sink = min(n_pages, sinks / PT);
  const int rec_start = max(0, seqlen_k - recent);
  const int p_rec = (recent > 0) ? min(n_pages, max(p_sink, rec_start / PT)) : n_pages;
  const int n_cand = max(0, p_rec - p_sink);

  const float* sc_row = page_scores + (size_t)bh * max_pages;
  int* ps_row = page_slot + (size_t)bh * max_pages;
  int* mp_row = miss_pages + (size_t)bh * max_pages;

  float thr = INFINITY;
  int k_keep = 0;
  if (n_cand > 0 && top_frac > 0.0f) {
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
    if (__ldcg(&hot_owner[cand]) != sub_h_id ||
        (uint64_t)__ldcg(reinterpret_cast<const unsigned long long*>(&hot_sig[cand])) != sig) {
      return false;
    }
    int r = __ldcg(&hot_ref[cand]);
    while (r >= 0 && r != cur_gen) {
      const int prev = atomicCAS(&hot_ref[cand], r, cur_gen);
      if (prev == r) break;
      r = prev;
    }
    if (r < 0) return false;
    __threadfence();
    return (__ldcg(&hot_owner[cand]) == sub_h_id) &&
           ((uint64_t)__ldcg(reinterpret_cast<const unsigned long long*>(&hot_sig[cand])) == sig);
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

  // Deadlock-free batched 8-warp parallel PCIe fetch: up to 8 misses simultaneously,
  // 1 warp (32 lanes) per missed page copying 2688 B = 168 uint4s (5-6 loads/lane).
  const int n_miss = s_miss_cnt;
  int m0 = 0;
  while (m0 < n_miss) {
    // Phase A (tid == 0): Acquire up to BATCH=8 slots/locks without hold-and-wait deadlock.
    // If cur == -2 and k > 0 (locks already held for 0..k-1), immediately break with s_batch_cnt = k
    // so 0..k-1 copy and publish before retrying from m0 + k.
    if (tid == 0) {
      const int rem = min(BATCH, n_miss - m0);
      int cnt = 0;
      for (int k = 0; k < rem; k++) {
        const int p = mp_row[m0 + k];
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
        bool deferred = false;
        if (z_size > 0) {
          int cur = atomicAdd(&hot_map[sub_h_id], 0);
          while (true) {
            if (try_pin_hit(cur, sub_h_id, sig)) {
              slot = cur;
              need_copy = 0;
              break;
            }
            if (cur == -2) {
              if (k > 0) {
                deferred = true;
                break;
              }
              __nanosleep(64);
              cur = atomicAdd(&hot_map[sub_h_id], 0);
              continue;
            }
            const int prev = atomicCAS(&hot_map[sub_h_id], cur, -2);
            if (prev == cur) {
              if (cur >= 0 && atomicCAS(&hot_owner[cur], sub_h_id, -1) == sub_h_id) {
                hot_sig[cur] = 0ULL;
              }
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
        if (deferred) break;
        s_b_p[cnt] = p;
        s_b_slot[cnt] = slot;
        s_b_subh[cnt] = sub_h_id;
        s_b_sig[cnt] = sig;
        s_b_need_copy[cnt] = need_copy;
        cnt++;
      }
      s_batch_cnt = cnt;
    }
    __syncthreads();

    const int batch_cnt = s_batch_cnt;
    // Phase B: 8 warps promote up to 8 missed pages in parallel over PCIe.
    if (warp < batch_cnt) {
      const int slot = s_b_slot[warp];
      if (s_b_need_copy[warp] && slot >= 0) {
        if constexpr (HOST_IS_K6V4) {
          constexpr int N_U4 = SUB_BYTES / 16;   // 168 uint4s
          const uint4* __restrict__ src =
              reinterpret_cast<const uint4*>(host_slab + (int64_t)s_b_subh[warp] * SUB_BYTES);
          uint4* __restrict__ dst =
              reinterpret_cast<uint4*>(hot_k6v4 + (int64_t)slot * SUB_BYTES);
#pragma unroll
          for (int i = lane; i < N_U4; i += 32) {
            dst[i] = src[i];
          }
        } else {
          const uint8_t* __restrict__ host_sub = host_slab + (int64_t)s_b_subh[warp] * H_SUB;
          uint8_t* __restrict__ hot_sub = hot_k6v4 + (int64_t)slot * SUB_BYTES;
          for (int tk = 0; tk < PT; tk++) {
            quant_host_tok_to_k6v4<K_PREC, V_PREC>(host_sub, hot_sub, tk, h, seed_k, seed_v, lane);
          }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          hot_sig[slot] = s_b_sig[warp];
          __threadfence();
          atomicExch(&hot_map[s_b_subh[warp]], slot);
        }
      }
      if (lane == 0) {
        ps_row[s_b_p[warp]] = slot;
      }
    }
    __syncthreads();
    m0 += batch_cnt;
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
      const unsigned kv_m = ldg4(mp);
      const float2 kv_f = __half22float2(*reinterpret_cast<const __half2*>(&kv_m));
      kn_reg = kv_f.x * E2M3_DEQ_SCALE;
      qn_reg = 0.f;
      vn_reg = kv_f.y;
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
    const bool any_cold = (cur_s0 < 0) || (cur_s1 < 0);
    const bool my_hot = (ktok < 16) ? (cur_s0 >= 0) : (cur_s1 >= 0);

    Knw[lane] = kn_reg;
    Qnw[lane] = qn_reg;
    Vnw[lane] = vn_reg;
    __syncwarp();

    // ---- Pass 1 QK (zero-SHFL FP6 E2M3 K6 on hot lanes, K_lm1 on cold lanes) ----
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
        if (my_hot) {
          k6x4_to_h2(hi_w & 0xFFFFu, lo_16 & 0xFFu, b0, b1);
        } else {
          sign4_to_h2(lm1_b & 0xFu, b0, b1);
        }
        const uint2 a0 = *reinterpret_cast<const uint2*>(qrow + 32 * i + 8 * j);
        mma_rc((j & 1) ? sb : sa, a0.x, a0.y, b0, b1);
        if (my_hot) {
          k6x4_to_h2(hi_w >> 16, lo_16 >> 8, b0, b1);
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
          v4x4_to_h2(wx & 0xFFFFu, b0, b1); mma_rr(o[0], a.x, a.y, b0, b1);
          v4x4_to_h2(wx >> 16,     b0, b1); mma_rr(o[1], a.x, a.y, b0, b1);
          v4x4_to_h2(wy & 0xFFFFu, b0, b1); mma_rr(o[2], a.x, a.y, b0, b1);
          v4x4_to_h2(wy >> 16,     b0, b1); mma_rr(o[3], a.x, a.y, b0, b1);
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
          if (sinks != nullptr) {
            const float sink_v = __half2float(sinks[(size_t)token * (size_t)stride_sink + head]);
            rsc *= sigmoid_f32(lse_e - sink_v);
          }
        }
      }
      __half2* dst = reinterpret_cast<__half2*>(out + ((size_t)token * HQ_INK + head) * HD + d);
      if constexpr (!IS_DFLY2) {
        if (gate != nullptr) {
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
// Op 3: attn_rel_ts_qjl2_pf_wmma - O(L) Coalesced Staging + On-the-fly R@Proj WMMA Prefill (Full K6V4!)
//   1. k_ink_ts_stage_pf_k6v4 copies each (sub_page, kvh) ONCE in O(L) from GPU hot_k6v4 (if
//      sig-verified) or mapped host_k6v4 (single 168-uint4 PCIe burst) into contiguous HBM2 staged_k6v4.
//   2. k_ink_ts_pf_wmma runs the O(L^2) WMMA loop purely in HBM2 with zero PCIe traffic, zero hot_map/sig
//      checks, lane-0 single ldg4 broadcast of (k_rms, v_rms), and zero-SHFL FP6 E2M3 K6 + deg-5 poly V4!
// ============================================================================
template <int K_PREC, int V_PREC>
__global__ void __launch_bounds__(256)
k_ink_ts_stage_pf_k6v4(
    const uint8_t* __restrict__ kv_base, int64_t blk_stride,
    const uint8_t* __restrict__ host_slab,
    const uint8_t* __restrict__ hot_k6v4,
    const int* __restrict__ hot_map,
    const int* __restrict__ hot_owner,
    const uint64_t* __restrict__ hot_sig,
    const int* __restrict__ BT, int64_t stride_bt,
    const int* __restrict__ cu_sub_offsets,
    uint8_t* __restrict__ staged_k6v4,
    int num_reqs, int num_blocks, int page, int page_shift, int max_blocks,
    uint32_t seed_k, uint32_t seed_v) {
  constexpr bool HOST_IS_K6V4 = (K_PREC == HOST_PREC_K6V4);
  constexpr int64_t H_SUB = (int64_t)host_sub_bytes(K_PREC, V_PREC);
  __shared__ const uint8_t* s_src;
  __shared__ int s_is_k6v4;
  __shared__ int s_kvh;

  const int dst_sub_h = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;

  if (tid == 0) {
    const int dst_sub = dst_sub_h >> 1;
    const int kvh = dst_sub_h & 1;
    int lo = 0, hi = num_reqs - 1;
    while (lo < hi) {
      const int mid = (lo + hi + 1) >> 1;
      if (cu_sub_offsets[mid] <= dst_sub) lo = mid;
      else hi = mid - 1;
    }
    const int req = lo;
    const int local_sub = dst_sub - cu_sub_offsets[req];
    const int tok0 = local_sub << 4;
    const int blk_idx = (page_shift >= 0) ? (tok0 >> page_shift) : (tok0 / page);
    const int slot0 = (page_shift >= 0) ? (tok0 & (page - 1)) : (tok0 - blk_idx * page);
    const uint8_t* src_p = nullptr;
    int is_k6v4 = HOST_IS_K6V4 ? 1 : 0;
    if (blk_idx < max_blocks) {
      const int64_t pg = (int64_t)BT[(int64_t)req * stride_bt + blk_idx];
      if (pg >= 0 && pg < num_blocks) {
        const int sub_per_blk = page >> 4;
        const int sub_h_id = ((int)pg * sub_per_blk + (slot0 >> 4)) * HKV_INK + kvh;
        src_p = host_slab + (int64_t)sub_h_id * H_SUB;
        const int cand = __ldcg(&hot_map[sub_h_id]);
        if (cand >= 0 && __ldcg(&hot_owner[cand]) == sub_h_id) {
          constexpr int64_t k1_st = HKV_INK * 16;
          const uint8_t* k0_p = kv_base + pg * blk_stride + (int64_t)slot0 * k1_st + (int64_t)kvh * 16;
          const uint64_t es = (uint64_t)__ldcg(reinterpret_cast<const unsigned long long*>(&hot_sig[cand]));
          if (es != 0ULL && es == encode_sig(ldg64(k0_p))) {
            src_p = hot_k6v4 + (int64_t)cand * SUB_BYTES;
            is_k6v4 = 1;
          }
        }
      }
    }
    s_src = src_p;
    s_is_k6v4 = is_k6v4;
    s_kvh = kvh;
  }
  __syncthreads();

  uint8_t* dst_sub = staged_k6v4 + (int64_t)dst_sub_h * SUB_BYTES;
  if (s_src == nullptr || s_is_k6v4) {
    constexpr int N_U4 = SUB_BYTES / 16;   // 168 uint4s
    if (tid < N_U4) {
      const uint4* __restrict__ src = reinterpret_cast<const uint4*>(s_src);
      uint4* __restrict__ dst = reinterpret_cast<uint4*>(dst_sub);
      dst[tid] = (src != nullptr) ? src[tid] : make_uint4(0u, 0u, 0u, 0u);
    }
  } else if constexpr (!HOST_IS_K6V4) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kvh = s_kvh;
    quant_host_tok_to_k6v4<K_PREC, V_PREC>(s_src, dst_sub, warp, kvh, seed_k, seed_v, lane);
    quant_host_tok_to_k6v4<K_PREC, V_PREC>(s_src, dst_sub, warp + 8, kvh, seed_k, seed_v, lane);
  }
}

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
    const uint8_t* __restrict__ staged_k6v4,
    const int* __restrict__ req_sub_base,
    const int* __restrict__ SeqLens,
    const int* __restrict__ CuQ,
    const __half* __restrict__ Gate,
    const __half* __restrict__ Sink,
    __half* __restrict__ Out,
    int64_t stride_q_t, int64_t stride_r_t,
    int64_t stride_gate, int64_t stride_sink,
    int num_actual_tokens,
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

  const int wpos_lo = past + tok0, wpos_hi = past + min(tok0 + 15, eff_q_len - 1);
  const float qk_scale = scale * E2M3_SMEM_SCALE * LOG2E;
  const int srow = lane >> 1, shalf = lane & 1, stok = tok0 + srow, spos = past + stok;
  const bool rvalid = stok < eff_q_len;
  float m_reg = -INFINITY, l_reg = 0.f;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[HD / 16];
#pragma unroll
  for (int f = 0; f < HD / 16; ++f) wmma::fill_fragment(acc[f], 0.f);

  const int sub_base = req_sub_base[req];

  auto stage_tile = [&](int n) {
    for (int row = warp; row < BN; row += NW) {
      const int key = n * BN + row;
      uint2* kd = reinterpret_cast<uint2*>(sK + row * LDK + lane * 4);
      uint2* vd = reinterpret_cast<uint2*>(sV + row * LDK + lane * 4);
      if (key >= k_hi) {
        *kd = make_uint2(0u, 0u);
        *vd = make_uint2(0u, 0u);
      } else {
        const int sub_off = key & 15;
        const uint8_t* sub_p = staged_k6v4 + ((int64_t)(sub_base + (key >> 4)) * HKV_INK + kvh) * SUB_BYTES;
        unsigned kv_meta = 0u;
        if (lane == 0) kv_meta = ldg4(sub_p + 2560 + (int64_t)sub_off * 8);
        kv_meta = __shfl_sync(0xffffffffu, kv_meta, 0);
        const unsigned h_krms = __byte_perm(kv_meta, kv_meta, 0x1010);
        const unsigned h_vrms = __byte_perm(kv_meta, kv_meta, 0x3232);

        const unsigned hi_h = (unsigned)ldg2(sub_p + (int64_t)sub_off * 64 + lane * 2);
        const unsigned lo_b = (unsigned)ldg1(sub_p + 1024 + (int64_t)sub_off * 32 + lane);
        unsigned b0, b1;
        k6x4_to_h2(hi_h, lo_b, b0, b1);
        b0 = hmul2u(hmul2u(b0, 0x6C006C00u), h_krms);
        b1 = hmul2u(hmul2u(b1, 0x6C006C00u), h_krms);
        *kd = make_uint2(b0, b1);

        const unsigned vh = (unsigned)ldg2(sub_p + 1536 + (int64_t)sub_off * 64 + lane * 2);
        v4x4_to_h2(vh, b0, b1);
        b0 = hmul2u(b0, h_vrms);
        b1 = hmul2u(b1, h_vrms);
        *vd = make_uint2(b0, b1);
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

// ============================================================================
// Op 4: Selective Host-UVA Precision-Recovery Refinement (Stage-2b after Stage-2a)
//   - k_ink_ts_sieve: scans ONLY Stage-1 promoted Tier-1 hot_k6v4 pages, reconstructs exact K6 +
//     sheared relative-bias softmax weights across all G_INK=3 GQA heads per h_kv, and records
//     tokens with max_g p_{g,i} >= eps_thresh into two-bucket (needles + tail) buffers.
//   - k_ink_ts_host_refine_gather_apply: streams coalesced Host-UVA INT8/FP16 K/V overlapped with
//     Tier-1 hot_k6v4 V4 loads, performs V-only OR exact shifted-Z K+V (with sheared rel_bias)
//     renormalization, unrotates V4 once per head, applies exact sigmoid(lse_new - sink) * sigmoid(gate),
//     and self-resets ref_cnt = 0 (zero cudaMemsetAsync, zero CPU sync, 100% CUDA-graph safe!).
// ============================================================================
__global__ void __launch_bounds__(256)
k_ink_ts_sieve(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ hot_k6v4,
    const int* __restrict__ page_slot,
    const __half* __restrict__ rel_buf,
    const int* __restrict__ block_table, int64_t stride_bt,
    const int* __restrict__ cache_seqlens,
    const int* __restrict__ cu_seqlens_q,
    const float* __restrict__ lse,
    int4* __restrict__ ref_meta,
    float* __restrict__ ref_p,
    int* __restrict__ ref_cnt,
    int64_t* __restrict__ ref_stats,
    int B, int E, int E_pad, int page, int page_shift,
    int max_pages, int max_k,
    int64_t stride_q_t, int64_t stride_q_h,
    int64_t stride_rel_t, int64_t stride_rel_h,
    float sl2, float eps_thresh, uint32_t seed_k) {
  __shared__ __half s_qrot[G_INK][HD];
  __shared__ float s_lse2[G_INK];
  __shared__ const __half* s_rel_ptr[G_INK];
  __shared__ int s_info[5];  // [b, pos, rel_base, tok_lim, seqlen_k]

  const int s = blockIdx.x, S_ref = gridDim.x;
  const int h = blockIdx.y;
  const int token = blockIdx.z;
  const int th = token * HKV_INK + h;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (tid == 0) {
    int b = -1, pos = -1, rel_base = 0, tok_lim = 0, seqlen_k = 0;
    if (B > 0 && token < cu_seqlens_q[B]) {
      int lo = 0, hi = B;
      while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens_q[mid] <= token) lo = mid;
        else hi = mid;
      }
      b = lo;
      const int q_start = cu_seqlens_q[b];
      const int q_len = cu_seqlens_q[b + 1] - q_start;
      const int tok = token - q_start;
      seqlen_k = cache_seqlens[b];
      if (tok >= 0 && tok < q_len && seqlen_k > 0) {
        const int past = seqlen_k - q_len;
        pos = past + tok;
        const int te = min(((tok / 128) + 1) * 128, q_len);
        rel_base = ((past + te + 127) / 128) * 128 - E_pad;
        tok_lim = min(pos + 1, seqlen_k);
      }
    }
    s_info[0] = b;
    s_info[1] = pos;
    s_info[2] = rel_base;
    s_info[3] = tok_lim;
    s_info[4] = seqlen_k;
  }
  __syncthreads();

  const int b = s_info[0];
  const int pos = s_info[1];
  const int rel_base = s_info[2];
  const int tok_lim = s_info[3];
  if (b < 0 || tok_lim <= 0) return;

  const int n_pages = min(max_pages, (tok_lim + PT - 1) / PT);

  const unsigned sbits_k = rademacher4_bits(seed_k, h, lane);
  if (warp < G_INK) {
    const int head = h * G_INK + warp;
    const __half* qp = q + (size_t)token * (size_t)stride_q_t + (size_t)head * (size_t)stride_q_h + lane * 4;
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(qp));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(qp + 2));
    float q0 = p0.x, q1 = p0.y, q2 = p1.x, q3 = p1.y;
    apply_signs4(q0, q1, q2, q3, sbits_k);
    fwht128_warp<true>(q0, q1, q2, q3, lane);
    __half2* dst = reinterpret_cast<__half2*>(&s_qrot[warp][lane * 4]);
    dst[0] = __floats2half2_rn(q0, q1);
    dst[1] = __floats2half2_rn(q2, q3);
  }
  if (tid < G_INK) {
    const int head = h * G_INK + tid;
    s_lse2[tid] = lse[(size_t)token * HQ_INK + head] * LOG2E;
    s_rel_ptr[tid] = rel_buf + (size_t)token * (size_t)stride_rel_t + (size_t)head * (size_t)stride_rel_h;
  }
  __syncthreads();

  const int bh = b * HKV_INK + h;
  const int* ps_row = page_slot + (size_t)bh * max_pages;
  const int* tb = block_table + (size_t)b * (size_t)stride_bt;
  const int pmask = page - 1;
  const int sub_per_blk = page >> 4;
  constexpr unsigned H4096 = 0x6C006C00u;
  const int hi_cap = max(1, max_k >> 1);
  const int lo_cap = max_k - hi_cap;

  for (int p = s; p < n_pages; p += S_ref) {
    const int slot = ps_row[p];
    if (slot < 0) continue;

    const int tok0 = p * PT;
    const int pi = (page_shift >= 0) ? (tok0 >> page_shift) : (tok0 / page);
    const int poff = (page_shift >= 0) ? (tok0 & pmask) : (tok0 - pi * page);
    const int pg = tb[pi];
    const int sub_h_id = (pg * sub_per_blk + (poff >> 4)) * HKV_INK + h;
    const uint8_t* hsub = hot_k6v4 + (int64_t)slot * SUB_BYTES;

    for (int sub_off = warp; sub_off < PT; sub_off += 8) {
      const int col = tok0 + sub_off;
      if (col >= tok_lim) break;

      const unsigned hi16 = (unsigned)ldg2(hsub + (int64_t)sub_off * 64 + lane * 2);
      const unsigned lo8 = (unsigned)ldg1(hsub + 1024 + (int64_t)sub_off * 32 + lane);
      unsigned kb0, kb1;
      k6x4_to_h2(hi16, lo8, kb0, kb1);
      kb0 = hmul2u(kb0, H4096);
      kb1 = hmul2u(kb1, H4096);
      const __half2 kh0 = *reinterpret_cast<const __half2*>(&kb0);
      const __half2 kh1 = *reinterpret_cast<const __half2*>(&kb1);

      const float k_rms = __half2float(__ushort_as_half(ldg2(hsub + 2560 + (int64_t)sub_off * 8)));
      const float k_fac = k_rms * E2M3_SMEM_SCALE * sl2;

      float dots[G_INK];
#pragma unroll
      for (int g = 0; g < G_INK; g++) {
        const uint2 qv = *reinterpret_cast<const uint2*>(&s_qrot[g][lane * 4]);
        const __half2* qh = reinterpret_cast<const __half2*>(&qv);
        __half2 acc2 = __hmul2(kh0, qh[0]);
        acc2 = __hfma2(kh1, qh[1], acc2);
        const float2 af = __half22float2(acc2);
        float dot = af.x + af.y;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
          dot += __shfl_xor_sync(0xffffffffu, dot, d);
        }
        dots[g] = dot;
      }

      if (lane == 0) {
        const int dist = pos - col;
        float p_arr[G_INK];
        float p_max = 0.0f;
        float p_sum = 0.0f;
#pragma unroll
        for (int g = 0; g < G_INK; g++) {
          const float lse2 = s_lse2[g];
          float prob = 0.0f;
          if (isfinite(lse2)) {
            const float rb = (dist < E) ? __half2float(s_rel_ptr[g][col - rel_base]) : 0.0f;
            prob = exp2f(fmaf(rb, LOG2E, dots[g] * k_fac) - lse2);
          }
          p_arr[g] = prob;
          p_max = fmaxf(p_max, prob);
          p_sum += prob;
        }
        if (p_max >= eps_thresh) {
          int dst_idx = -1;
          if (p_max >= 0.01f || lo_cap <= 0) {
            const int hi_i = atomicAdd(&ref_cnt[2 * th + 0], 1);
            if (hi_i < hi_cap) dst_idx = hi_i;
          } else {
            const int lo_i = atomicAdd(&ref_cnt[2 * th + 1], 1);
            if (lo_i < lo_cap) dst_idx = hi_cap + lo_i;
          }
          if (dst_idx >= 0) {
            ref_meta[(size_t)th * max_k + dst_idx] = make_int4(sub_h_id, sub_off, slot, col);
            float* rp = ref_p + ((size_t)th * max_k + dst_idx) * G_INK;
#pragma unroll
            for (int g = 0; g < G_INK; g++) rp[g] = p_arr[g];
            if (ref_stats != nullptr) {
              atomicAdd(reinterpret_cast<unsigned long long*>(&ref_stats[0]), 1ULL);
              const unsigned long long mass_u =
                  (unsigned long long)llroundf(fminf(p_sum, (float)G_INK) * (1000000.0f / (float)G_INK));
              atomicAdd(reinterpret_cast<unsigned long long*>(&ref_stats[1]), mass_u);
            }
          }
        }
      }
    }
  }
}

// Batch-wide GPU-HBM deduplication for Inkling Host-UVA KV refinement.
// Uses a separate `dedup_ht_pos` [M*2, max_k] int32 buffer so `ref_meta.w` (`col` for rel-bias)
// remains untouched, and packs planar host sub-page [16xK, 16xV] into contiguous per-unique-token
// GPU HBM cache slots `[K (if copy_k) | V]` via coalesced uint4 PCIe loads.
__global__ void __launch_bounds__(128)
k_ink_ts_refine_dedup_insert(
    const int4* __restrict__ ref_meta,
    const int* __restrict__ ref_cnt,
    int* __restrict__ dedup_ht_pos,
    int* __restrict__ ht_keys,
    int* __restrict__ ht_vals,
    int* __restrict__ uniq_tok_idx,
    int* __restrict__ uniq_cnt,
    int max_k,
    int ht_mask,
    int max_unique) {
  const int th = blockIdx.x;
  const int tid = threadIdx.x;
  const int hi_cap = max(1, max_k >> 1);
  const int lo_cap = max_k - hi_cap;
  const int k_hi = min(ref_cnt[2 * th + 0], hi_cap);
  const int k_lo = min(ref_cnt[2 * th + 1], lo_cap);
  const int K = k_hi + k_lo;

  for (int k_ord = tid; k_ord < K; k_ord += 128) {
    const int idx = (k_ord < k_hi) ? k_ord : (hi_cap + (k_ord - k_hi));
    const size_t m_off = (size_t)th * max_k + idx;
    const int4 meta = ref_meta[m_off];
    const int tok_idx = meta.x * PT + meta.y;
    int out_pos = -1;
    if (tok_idx >= 0) {
      const uint32_t h0 = ((uint32_t)tok_idx * 2654435761u) & (uint32_t)ht_mask;
      for (int step = 0; step < 64; step++) {
        const int pos = (int)((h0 + (uint32_t)step) & (uint32_t)ht_mask);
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
    dedup_ht_pos[m_off] = out_pos;
  }
}

__global__ void __launch_bounds__(128)
k_ink_ts_refine_prefetch_host(
    const uint8_t* __restrict__ host_slab,
    uint8_t* __restrict__ gpu_cache,
    const int* __restrict__ uniq_tok_idx,
    const int* __restrict__ uniq_cnt,
    int h_kb,
    int h_vb,
    bool copy_k,
    int max_unique) {
  const int U = min(uniq_cnt[0], max_unique);
  if (U <= 0) return;
  const int gw = (int)blockIdx.x * 4 + ((int)threadIdx.x >> 5);
  const int total_warps = (int)gridDim.x * 4;
  const int lane = (int)threadIdx.x & 31;
  const int64_t h_sub = (int64_t)PT * (h_kb + h_vb);
  const int cache_v_off = copy_k ? h_kb : 0;
  const int cache_stride = cache_v_off + h_vb;
  const int nk4 = h_kb >> 4;
  const int nv4 = h_vb >> 4;

  for (int u = gw; u < U; u += total_warps) {
    const int tok_idx = __ldg(uniq_tok_idx + u);
    const int sub_h_id = tok_idx >> 4;
    const int sub_off = tok_idx & 15;
    const uint8_t* host_sub = host_slab + (int64_t)sub_h_id * h_sub;
    uint8_t* dst = gpu_cache + (int64_t)u * cache_stride;
    if (copy_k) {
      const uint4* sk4 = reinterpret_cast<const uint4*>(host_sub + (int64_t)sub_off * h_kb);
      uint4* dk4 = reinterpret_cast<uint4*>(dst);
      for (int i = lane; i < nk4; i += 32) {
        dk4[i] = ldg16(sk4 + i);
      }
    }
    const uint4* sv4 = reinterpret_cast<const uint4*>(host_sub + (int64_t)PT * h_kb + (int64_t)sub_off * h_vb);
    uint4* dv4 = reinterpret_cast<uint4*>(dst + cache_v_off);
    for (int i = lane; i < nv4; i += 32) {
      dv4[i] = ldg16(sv4 + i);
    }
  }
}

__global__ void __launch_bounds__(128)
k_ink_ts_refine_dedup_reset(
    int* __restrict__ ht_keys,
    int* __restrict__ uniq_cnt,
    int ht_size) {
  const int idx = (int)blockIdx.x * 128 + (int)threadIdx.x;
  const int n4 = ht_size >> 2;
  const int stride = (int)gridDim.x * 128;
  int4* k4 = reinterpret_cast<int4*>(ht_keys);
  const int4 neg1 = make_int4(-1, -1, -1, -1);
  for (int i = idx; i < n4; i += stride) {
    k4[i] = neg1;
  }
  if (idx == 0) {
    uniq_cnt[0] = 0;
  }
}

template <int K_PREC, int V_PREC, bool REFINE_K>
__global__ void __launch_bounds__(96, 8)
k_ink_ts_host_refine_gather_apply(
    const __half* __restrict__ q,
    const float* __restrict__ lse,
    const uint8_t* __restrict__ host_slab,
    const uint8_t* __restrict__ hot_k6v4,
    const __half* __restrict__ rel_buf,
    const int* __restrict__ cache_seqlens,
    const int* __restrict__ cu_seqlens_q,
    const int4* __restrict__ ref_meta,
    const float* __restrict__ ref_p,
    int* __restrict__ ref_cnt,
    const uint8_t* __restrict__ dedup_gpu_cache,
    const int* __restrict__ dedup_ht_pos,
    const int* __restrict__ dedup_ht_vals,
    const __half* __restrict__ gate,
    const __half* __restrict__ sinks,
    __half* __restrict__ out,
    int B, int E, int E_pad, int max_k,
    int64_t stride_q_t, int64_t stride_q_h,
    int64_t stride_rel_t, int64_t stride_rel_h,
    int64_t stride_gate, int64_t stride_sink,
    float sl2, float vsc_final, uint32_t seed_v, bool gate_aligned4) {
  constexpr int H_KB = host_plane_bytes(K_PREC);
  constexpr int H_VB = host_plane_bytes(V_PREC);
  constexpr int64_t H_SUB = (int64_t)host_sub_bytes(K_PREC, V_PREC);
  constexpr int BATCH = REFINE_K ? 12 : 18;
  constexpr int TPW = BATCH / G_INK;   // 4 when REFINE_K, 6 when V-only

  __shared__ __half s_v_host[BATCH][HD];
  __shared__ __half s_k_host[REFINE_K ? BATCH : 1][HD];
  __shared__ uint16_t s_v4p[BATCH][32];
  __shared__ float s_vrms[BATCH];
  __shared__ int s_col[REFINE_K ? BATCH : 1];
  __shared__ float s_p[BATCH][G_INK];
  __shared__ int s_pos_rel[2];

  const int h = blockIdx.x;
  const int token = blockIdx.y;
  const int th = token * HKV_INK + h;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int head = h * G_INK + warp;

  if constexpr (REFINE_K) {
    if (threadIdx.x == 0) {
      int pos = -1, rel_base = 0;
      if (B > 0 && token < cu_seqlens_q[B]) {
        int lo = 0, hi = B;
        while (lo + 1 < hi) {
          const int mid = (lo + hi) >> 1;
          if (cu_seqlens_q[mid] <= token) lo = mid;
          else hi = mid;
        }
        const int b = lo;
        const int q_start = cu_seqlens_q[b];
        const int q_len = cu_seqlens_q[b + 1] - q_start;
        const int tok = token - q_start;
        const int seqlen_k = cache_seqlens[b];
        if (tok >= 0 && tok < q_len && seqlen_k > 0) {
          const int past = seqlen_k - q_len;
          pos = past + tok;
          const int te = min(((tok / 128) + 1) * 128, q_len);
          rel_base = ((past + te + 127) / 128) * 128 - E_pad;
        }
      }
      s_pos_rel[0] = pos;
      s_pos_rel[1] = rel_base;
    }
    __syncthreads();
  }

  const int hi_cap = max(1, max_k >> 1);
  const int lo_cap = max_k - hi_cap;
  const int k_hi = min(ref_cnt[2 * th + 0], hi_cap);
  const int k_lo = min(ref_cnt[2 * th + 1], lo_cap);
  const int K = k_hi + k_lo;

  auto map_slot = [&](int k_ord) -> int {
    return (k_ord < k_hi) ? k_ord : (hi_cap + (k_ord - k_hi));
  };

  const float lse_old_e = lse[(size_t)token * HQ_INK + head];
  const float lse_old_l2 = lse_old_e * LOG2E;

  __half2 qh2[2];
  int pos = -1, rel_base = 0;
  const __half* rr = nullptr;
  if constexpr (REFINE_K) {
    pos = s_pos_rel[0];
    rel_base = s_pos_rel[1];
    rr = rel_buf + (size_t)token * (size_t)stride_rel_t + (size_t)head * (size_t)stride_rel_h;
    const __half* qp = q + (size_t)token * (size_t)stride_q_t + (size_t)head * (size_t)stride_q_h + lane * 4;
    qh2[0] = *reinterpret_cast<const __half2*>(qp);
    qh2[1] = *reinterpret_cast<const __half2*>(qp + 2);
  }

  float acc_vhost[4] = {0.f, 0.f, 0.f, 0.f};
  float acc_v4rot[4] = {0.f, 0.f, 0.f, 0.f};
  float max_shift = 0.0f;
  float scale_base = 1.0f;
  float dZ = 0.0f;

  for (int k0 = 0; k0 < K; k0 += BATCH) {
    const int nb = min(BATCH, K - k0);
    int4 meta_t[TPW];
    int idx_t[TPW];
    bool val_t[TPW];
    HostPlaneRaw rv_t[TPW];
    HostPlaneRaw rk_t[REFINE_K ? TPW : 1];

    // 1. Issue concurrent coalesced Host-UVA PCIe reads upfront
#pragma unroll
    for (int t = 0; t < TPW; t++) {
      const int bi = warp * TPW + t;
      val_t[t] = (bi < nb);
      idx_t[t] = val_t[t] ? map_slot(k0 + bi) : 0;
      meta_t[t] = val_t[t] ? ref_meta[(size_t)th * max_k + idx_t[t]] : make_int4(0, 0, 0, 0);
      if (val_t[t]) {
        const int u_id = (dedup_gpu_cache != nullptr)
                             ? [&]() {
                                 const int hp = dedup_ht_pos[(size_t)th * max_k + idx_t[t]];
                                 return (hp >= 0) ? __ldg(dedup_ht_vals + hp) : -1;
                               }()
                             : -1;
        if (u_id >= 0) {
          constexpr int CACHE_V_OFF = REFINE_K ? H_KB : 0;
          constexpr int CACHE_STRIDE = CACHE_V_OFF + H_VB;
          const uint8_t* cptr = dedup_gpu_cache + (int64_t)u_id * CACHE_STRIDE;
          if constexpr (REFINE_K) {
            rk_t[t] = issue_host_plane<K_PREC>(cptr, lane);
          }
          rv_t[t] = issue_host_plane<V_PREC>(cptr + CACHE_V_OFF, lane);
        } else {
          const uint8_t* host_sub = host_slab + (int64_t)meta_t[t].x * H_SUB;
          if constexpr (REFINE_K) {
            rk_t[t] = issue_host_plane<K_PREC>(host_sub + (int64_t)meta_t[t].y * H_KB, lane);
          }
          rv_t[t] = issue_host_plane<V_PREC>(host_sub + (int64_t)PT * H_KB + (int64_t)meta_t[t].y * H_VB, lane);
        }
      }
    }

    // 2. Overlap GPU Tier-1 hot_k6v4 V4 + v_rms + ref_p loads while PCIe reads resolve
#pragma unroll
    for (int t = 0; t < TPW; t++) {
      if (!val_t[t]) continue;
      const int bi = warp * TPW + t;
      const uint8_t* hsub = hot_k6v4 + (int64_t)meta_t[t].z * SUB_BYTES;
      s_v4p[bi][lane] = ldg2(hsub + 1536 + (int64_t)meta_t[t].y * 64 + lane * 2);
      if (lane == 0) {
        s_vrms[bi] = __half2float(__ushort_as_half(ldg2(hsub + 2560 + (int64_t)meta_t[t].y * 8 + 2)));
        if constexpr (REFINE_K) s_col[bi] = meta_t[t].w;
      }
      if (lane < G_INK) {
        s_p[bi][lane] = ref_p[((size_t)th * max_k + idx_t[t]) * G_INK + lane];
      }
    }

    // 3. Decode & stage Host K/V into SMEM (val_t[t] is warp-uniform)
#pragma unroll
    for (int t = 0; t < TPW; t++) {
      if (!val_t[t]) continue;
      const int bi = warp * TPW + t;
      if constexpr (REFINE_K) {
        *reinterpret_cast<uint2*>(&s_k_host[bi][lane * 4]) = decode_host_plane_h2<K_PREC>(rk_t[t], lane);
      }
      *reinterpret_cast<uint2*>(&s_v_host[bi][lane * 4]) = decode_host_plane_h2<V_PREC>(rv_t[t], lane);
    }
    __syncthreads();

    // 4. Accumulate across all `nb` staged tokens (3x GQA PCIe amortization!)
    for (int bi = 0; bi < nb; bi++) {
      const float p_old = s_p[bi][warp];
      if constexpr (!REFINE_K) {
        if (p_old > 0.0f) {
          const uint2 vv = *reinterpret_cast<const uint2*>(&s_v_host[bi][lane * 4]);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
          acc_vhost[0] = fmaf(p_old, f0.x, acc_vhost[0]);
          acc_vhost[1] = fmaf(p_old, f0.y, acc_vhost[1]);
          acc_vhost[2] = fmaf(p_old, f1.x, acc_vhost[2]);
          acc_vhost[3] = fmaf(p_old, f1.y, acc_vhost[3]);

          const float pv = p_old * s_vrms[bi];
          unsigned vb0, vb1;
          v4x4_to_h2((unsigned)s_v4p[bi][lane], vb0, vb1);
          const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&vb0));
          const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&vb1));
          acc_v4rot[0] = fmaf(pv, q0.x, acc_v4rot[0]);
          acc_v4rot[1] = fmaf(pv, q0.y, acc_v4rot[1]);
          acc_v4rot[2] = fmaf(pv, q1.x, acc_v4rot[2]);
          acc_v4rot[3] = fmaf(pv, q1.y, acc_v4rot[3]);
        }
      } else {
        if (isfinite(lse_old_l2)) {
          const uint2 kv = *reinterpret_cast<const uint2*>(&s_k_host[bi][lane * 4]);
          const __half2* kh = reinterpret_cast<const __half2*>(&kv);
          __half2 d2 = __hmul2(qh2[0], kh[0]);
          d2 = __hfma2(qh2[1], kh[1], d2);
          const float2 df = __half22float2(d2);
          float dot = df.x + df.y;
#pragma unroll
          for (int sh = 16; sh >= 1; sh >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, sh);
          }
          const int dist = pos - s_col[bi];
          const float rb = (dist >= 0 && dist < E) ? __half2float(rr[s_col[bi] - rel_base]) : 0.0f;
          const float delta_s = fmaf(rb, LOG2E, dot * sl2) - lse_old_l2;
          float p_new_s;
          if (delta_s > max_shift) {
            const float fac = exp2f(max_shift - delta_s);
            scale_base *= fac;
            dZ *= fac;
#pragma unroll
            for (int e = 0; e < 4; e++) {
              acc_vhost[e] *= fac;
              acc_v4rot[e] *= fac;
            }
            max_shift = delta_s;
            p_new_s = 1.0f;
          } else {
            p_new_s = exp2f(delta_s - max_shift);
          }
          const float p_old_s = p_old * scale_base;
          dZ += (p_new_s - p_old_s);

          const uint2 vv = *reinterpret_cast<const uint2*>(&s_v_host[bi][lane * 4]);
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
          acc_vhost[0] = fmaf(p_new_s, f0.x, acc_vhost[0]);
          acc_vhost[1] = fmaf(p_new_s, f0.y, acc_vhost[1]);
          acc_vhost[2] = fmaf(p_new_s, f1.x, acc_vhost[2]);
          acc_vhost[3] = fmaf(p_new_s, f1.y, acc_vhost[3]);

          if (p_old_s > 0.0f) {
            const float pv = p_old_s * s_vrms[bi];
            unsigned vb0, vb1;
            v4x4_to_h2((unsigned)s_v4p[bi][lane], vb0, vb1);
            const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&vb0));
            const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&vb1));
            acc_v4rot[0] = fmaf(pv, q0.x, acc_v4rot[0]);
            acc_v4rot[1] = fmaf(pv, q0.y, acc_v4rot[1]);
            acc_v4rot[2] = fmaf(pv, q1.x, acc_v4rot[2]);
            acc_v4rot[3] = fmaf(pv, q1.y, acc_v4rot[3]);
          }
        }
      }
    }
    __syncthreads();
  }

  // ---- Epilogue: single inverse FWHT for V4 delta + exact updated sink & sigmoid gate ----
  if (K > 0) {
    fwht128_warp<false>(acc_v4rot[0], acc_v4rot[1], acc_v4rot[2], acc_v4rot[3], lane);
    apply_signs4(acc_v4rot[0], acc_v4rot[1], acc_v4rot[2], acc_v4rot[3], rademacher4_bits(seed_v, h, lane));
  }

  __half* ob = out + ((size_t)token * HQ_INK + head) * HD + lane * 4;
  const uint2 ov = *reinterpret_cast<const uint2*>(ob);
  const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&ov.x));
  const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&ov.y));
  float u0, u1, u2, u3;
  float lse_new_e = lse_old_e;

  if constexpr (!REFINE_K) {
    u0 = o01.x + (acc_vhost[0] - acc_v4rot[0] * vsc_final);
    u1 = o01.y + (acc_vhost[1] - acc_v4rot[1] * vsc_final);
    u2 = o23.x + (acc_vhost[2] - acc_v4rot[2] * vsc_final);
    u3 = o23.y + (acc_vhost[3] - acc_v4rot[3] * vsc_final);
  } else {
    const float denom = fmaxf(scale_base + dZ, 1e-12f);
    const float inv_den = 1.0f / denom;
    u0 = (fmaf(o01.x, scale_base, acc_vhost[0]) - acc_v4rot[0] * vsc_final) * inv_den;
    u1 = (fmaf(o01.y, scale_base, acc_vhost[1]) - acc_v4rot[1] * vsc_final) * inv_den;
    u2 = (fmaf(o23.x, scale_base, acc_vhost[2]) - acc_v4rot[2] * vsc_final) * inv_den;
    u3 = (fmaf(o23.y, scale_base, acc_vhost[3]) - acc_v4rot[3] * vsc_final) * inv_den;
    lse_new_e = isfinite(lse_old_e) ? ((lse_old_l2 + max_shift + log2f(denom)) * LN2) : -INFINITY;
  }

  float sink_fac = 1.0f;
  if (sinks != nullptr) {
    if (isfinite(lse_new_e)) {
      const float sink_v = __half2float(sinks[(size_t)token * (size_t)stride_sink + head]);
      sink_fac = sigmoid_f32(lse_new_e - sink_v);
    } else {
      sink_fac = 0.0f;
    }
  }

  __half2* dst = reinterpret_cast<__half2*>(ob);
  if (gate != nullptr) {
    const __half* gp = gate + (size_t)token * (size_t)stride_gate + (size_t)head * HD + lane * 4;
    const float2 g01 = ld_h2_as_f2(gp, gate_aligned4);
    const float2 g23 = ld_h2_as_f2(gp + 2, gate_aligned4);
    dst[0] = __floats2half2_rn(u0 * sink_fac * sigmoid_f32(g01.x), u1 * sink_fac * sigmoid_f32(g01.y));
    dst[1] = __floats2half2_rn(u2 * sink_fac * sigmoid_f32(g23.x), u3 * sink_fac * sigmoid_f32(g23.y));
  } else {
    dst[0] = __floats2half2_rn(u0 * sink_fac, u1 * sink_fac);
    dst[1] = __floats2half2_rn(u2 * sink_fac, u3 * sink_fac);
  }

  if (warp == 0 && lane < 2) {
    ref_cnt[2 * th + lane] = 0;
  }
}

}  // namespace

#define DISPATCH_HOST_KV(KP, VP, CALL)                                                  \
  do {                                                                                  \
    if ((KP) == HOST_PREC_K6V4 && (VP) == HOST_PREC_K6V4) {                             \
      CALL(HOST_PREC_K6V4, HOST_PREC_K6V4);                                             \
    } else if ((KP) == HOST_PREC_INT8 && (VP) == HOST_PREC_INT8) {                      \
      CALL(HOST_PREC_INT8, HOST_PREC_INT8);                                             \
    } else if ((KP) == HOST_PREC_INT8 && (VP) == HOST_PREC_FP16) {                      \
      CALL(HOST_PREC_INT8, HOST_PREC_FP16);                                             \
    } else if ((KP) == HOST_PREC_FP16 && (VP) == HOST_PREC_INT8) {                      \
      CALL(HOST_PREC_FP16, HOST_PREC_INT8);                                             \
    } else if ((KP) == HOST_PREC_FP16 && (VP) == HOST_PREC_FP16) {                      \
      CALL(HOST_PREC_FP16, HOST_PREC_FP16);                                             \
    } else {                                                                            \
      TORCH_CHECK(false, "Unsupported (host_k_prec, host_v_prec)=(", (KP), ", ", (VP), ")"); \
    }                                                                                   \
  } while (0)

#define DISPATCH_HOST_UNIFIED(KP, VP, RK, CALL)                                          \
  do {                                                                                   \
    if (RK) {                                                                            \
      if ((KP) == HOST_PREC_INT8 && (VP) == HOST_PREC_INT8) {                            \
        CALL(HOST_PREC_INT8, HOST_PREC_INT8, true);                                      \
      } else if ((KP) == HOST_PREC_INT8 && (VP) == HOST_PREC_FP16) {                     \
        CALL(HOST_PREC_INT8, HOST_PREC_FP16, true);                                      \
      } else if ((KP) == HOST_PREC_FP16 && (VP) == HOST_PREC_INT8) {                     \
        CALL(HOST_PREC_FP16, HOST_PREC_INT8, true);                                      \
      } else if ((KP) == HOST_PREC_FP16 && (VP) == HOST_PREC_FP16) {                     \
        CALL(HOST_PREC_FP16, HOST_PREC_FP16, true);                                      \
      } else {                                                                           \
        TORCH_CHECK(false, "Host refine requires unified INT8/FP16 host slab");          \
      }                                                                                  \
    } else {                                                                             \
      if ((KP) == HOST_PREC_INT8 && (VP) == HOST_PREC_INT8) {                            \
        CALL(HOST_PREC_INT8, HOST_PREC_INT8, false);                                     \
      } else if ((KP) == HOST_PREC_INT8 && (VP) == HOST_PREC_FP16) {                     \
        CALL(HOST_PREC_INT8, HOST_PREC_FP16, false);                                     \
      } else if ((KP) == HOST_PREC_FP16 && (VP) == HOST_PREC_INT8) {                     \
        CALL(HOST_PREC_FP16, HOST_PREC_INT8, false);                                     \
      } else if ((KP) == HOST_PREC_FP16 && (VP) == HOST_PREC_FP16) {                     \
        CALL(HOST_PREC_FP16, HOST_PREC_FP16, false);                                     \
      } else {                                                                           \
        TORCH_CHECK(false, "Host refine requires unified INT8/FP16 host slab");          \
      }                                                                                  \
    }                                                                                    \
  } while (0)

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
  std::memset(host_ptr, 0, (size_t)num_bytes);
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
    torch::Tensor host_slab, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_owner, torch::Tensor hot_sig,
    torch::Tensor hot_ref, torch::Tensor hot_cursors,
    int64_t sinks, int64_t recent, int64_t n_sink_slots, int64_t n_rec_slots,
    int64_t seed_k, int64_t seed_qjl, int64_t seed_v,
    int64_t host_k_prec = HOST_PREC_K6V4, int64_t host_v_prec = HOST_PREC_K6V4) {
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

#define LAUNCH_SW(KP, VP)                                                               \
  k_ink_ts_qjl2_scatter_write<KP, VP><<<(unsigned)T, 128, 0, st>>>(                     \
      reinterpret_cast<const __half*>(k_in.data_ptr<at::Half>()),                       \
      reinterpret_cast<const __half*>(v_in.data_ptr<at::Half>()),                       \
      key_cache.data_ptr<uint8_t>(),                                                    \
      kv_slot_mapping.data_ptr<int64_t>(), pos_p, tsl_p,                                \
      host_slab.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),                      \
      hot_map.data_ptr<int>(), hot_owner.data_ptr<int>(),                               \
      reinterpret_cast<uint64_t*>(hot_sig.data_ptr<int64_t>()),                         \
      hot_ref.data_ptr<int>(), hot_cursors.data_ptr<int>(),                             \
      blk_stride, num_blocks * page, (int)page,                                         \
      sinks_al, recent_al, (int)n_sink_slots, (int)n_rec_slots,                         \
      (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v)
  DISPATCH_HOST_KV((int)host_k_prec, (int)host_v_prec, LAUNCH_SW);
#undef LAUNCH_SW
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "ts_qjl2_scatter_write: launch failed");
}

void attn_rel_ts_qjl2_dec_forward(
    torch::Tensor q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor rel_logits, torch::Tensor gate, torch::Tensor sinks_t, torch::Tensor out,
    torch::Tensor block_table, torch::Tensor cache_seqlens, torch::Tensor cu_seqlens_q,
    torch::Tensor o_part, torch::Tensor ml_part,
    torch::Tensor page_scores, torch::Tensor page_slot, torch::Tensor miss_pages,
    torch::Tensor host_slab, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_owner, torch::Tensor hot_sig,
    torch::Tensor hot_ref, torch::Tensor hot_cursors,
    c10::optional<torch::Tensor> hot_stats,
    int64_t max_query_len, int64_t num_actual_tokens, double softmax_scale, int64_t num_splits,
    int64_t ts_sinks, int64_t ts_recent, double top_frac,
    int64_t n_sink_slots, int64_t n_rec_slots, int64_t n_cold_slots,
    int64_t seed_k, int64_t seed_qjl, int64_t seed_v,
    int64_t host_k_prec = HOST_PREC_K6V4, int64_t host_v_prec = HOST_PREC_K6V4,
    int64_t refine_mode = 0, double refine_eps = 0.001, int64_t refine_max_k = 256,
    c10::optional<torch::Tensor> lse_buf = c10::nullopt,
    c10::optional<torch::Tensor> ref_meta = c10::nullopt,
    c10::optional<torch::Tensor> ref_p = c10::nullopt,
    c10::optional<torch::Tensor> ref_cnt = c10::nullopt,
    c10::optional<torch::Tensor> ref_stats = c10::nullopt,
    c10::optional<torch::Tensor> dedup_ht_pos = c10::nullopt,
    c10::optional<torch::Tensor> dedup_ht_keys = c10::nullopt,
    c10::optional<torch::Tensor> dedup_ht_vals = c10::nullopt,
    c10::optional<torch::Tensor> dedup_uniq_idx = c10::nullopt,
    c10::optional<torch::Tensor> dedup_uniq_cnt = c10::nullopt,
    c10::optional<torch::Tensor> dedup_gpu_cache = c10::nullopt) {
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

  const bool do_refine = (refine_mode > 0) && (num_actual_tokens > 0);
  const bool refine_k = (refine_mode >= 2);
  float* lse_p = nullptr;
  if (do_refine) {
    TORCH_CHECK(host_k_prec != HOST_PREC_K6V4 && host_v_prec != HOST_PREC_K6V4,
                "attn_rel_ts_qjl2_dec_forward: refine_mode>0 requires unified INT8/FP16 host_slab");
    TORCH_CHECK(lse_buf.has_value() && lse_buf->defined() && ref_meta.has_value() && ref_meta->defined() &&
                    ref_p.has_value() && ref_p->defined() && ref_cnt.has_value() && ref_cnt->defined(),
                "attn_rel_ts_qjl2_dec_forward: refine_mode>0 requires lse_buf, ref_meta, ref_p, ref_cnt");
    lse_p = lse_buf->data_ptr<float>();
  }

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

  // 2. Stage-1.5 Top-K select + per-head Hot-LRU + PCIe fetch (or unified FWHT->K6V4 promote)
#define LAUNCH_S15(KP, VP)                                                              \
  k_ink_ts_stage15_select_fetch<KP, VP><<<dim3(HKV_INK, B), 256, 0, st>>>(              \
      kv_p, blk_stride, (int)page, page_shift,                                          \
      block_table.data_ptr<int>(), block_table.stride(0), cache_seqlens.data_ptr<int>(),\
      page_scores.data_ptr<float>(), page_slot.data_ptr<int>(), miss_pages.data_ptr<int>(), \
      host_slab.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),                      \
      hot_map.data_ptr<int>(), hot_owner.data_ptr<int>(),                               \
      reinterpret_cast<uint64_t*>(hot_sig.data_ptr<int64_t>()), hot_ref.data_ptr<int>(),\
      hot_cursors.data_ptr<int>(), stats_p,                                             \
      max_pages, sinks_al, recent_al, (float)top_frac,                                  \
      (int)n_sink_slots, (int)n_rec_slots, (int)n_cold_slots,                           \
      (uint32_t)seed_k, (uint32_t)seed_v)
  DISPATCH_HOST_KV((int)host_k_prec, (int)host_v_prec, LAUNCH_S15);
#undef LAUNCH_S15

  // 3. Stage-2a Volta T_WARPS=4/2 hybrid HMMA.884 decode + combine
  //    When do_refine==true, emit un-sinked, un-gated out + natural-log lse_buf;
  //    Stage-2b applies exact updated sigmoid(lse_new - sink) * sigmoid(gate)!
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
  const __half* s2a_gate = do_refine ? nullptr : gate_p;
  const __half* s2a_sink = do_refine ? nullptr : sink_p;

#define LAUNCH_DEC_TS(MW, TW) do { \
    constexpr int smem = DecTSSM<MW, TW>::TOTAL; \
    cudaFuncSetAttribute(k_ink_ts_stage2_dec<MW, TW, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024); \
    k_ink_ts_stage2_dec<MW, TW, false><<<dim3(S_eff, HKV_INK * m_tiles, B), 32 * MW * TW, smem, st>>>( \
        q_p, kv_p, blk_stride, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(), max_pages, \
        rel_p, s2a_gate, s2a_sink, out_p, lse_p, op_p, ml_p, \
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
        op_p, ml_p, s2a_gate, s2a_sink, out_p, lse_p, (int)num_actual_tokens, S_eff,
        gate.stride(0), sinks_t.stride(0), vsc_final, (uint32_t)seed_v, gate_al4);
  } else if (num_actual_tokens < q.size(0)) {
    cudaMemsetAsync(
        out_p + (size_t)num_actual_tokens * HQ_INK * HD, 0,
        (size_t)(q.size(0) - num_actual_tokens) * HQ_INK * HD * sizeof(__half), st);
  }

  // 4. Stage-2b Selective Host-UVA Precision Recovery (sieve -> coalesced gather+apply+sink+gate)
  if (do_refine) {
    int64_t* rstats_p = (ref_stats.has_value() && ref_stats->defined() && ref_stats->numel() >= 2)
                            ? ref_stats->data_ptr<int64_t>() : nullptr;
    const int S_ref = std::max(1, std::min(32, 160 / std::max(1, (int)num_actual_tokens * HKV_INK)));
    k_ink_ts_sieve<<<dim3(S_ref, HKV_INK, (unsigned)num_actual_tokens), 256, 0, st>>>(
        q_p, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(),
        rel_p, block_table.data_ptr<int>(), block_table.stride(0),
        cache_seqlens.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(), lse_p,
        reinterpret_cast<int4*>(ref_meta->data_ptr<int>()),
        ref_p->data_ptr<float>(), ref_cnt->data_ptr<int>(), rstats_p,
        B, E, E_pad, (int)page, page_shift, max_pages, (int)refine_max_k,
        q.stride(0), q.stride(1), rel_logits.stride(0), rel_logits.stride(1),
        sl2, (float)refine_eps, (uint32_t)seed_k);

    const int h_kb = host_plane_bytes((int)host_k_prec);
    const int h_vb = host_plane_bytes((int)host_v_prec);
    const int cache_stride = (refine_k ? h_kb : 0) + h_vb;
    const bool use_dedup =
        (num_actual_tokens >= 2) && ((h_kb & 15) == 0) && ((h_vb & 15) == 0) &&
        dedup_ht_pos.has_value() && dedup_ht_pos->defined() && dedup_ht_pos->is_cuda() &&
        dedup_ht_keys.has_value() && dedup_ht_keys->defined() && dedup_ht_keys->is_cuda() &&
        dedup_ht_vals.has_value() && dedup_ht_vals->defined() && dedup_ht_vals->is_cuda() &&
        dedup_uniq_idx.has_value() && dedup_uniq_idx->defined() && dedup_uniq_idx->is_cuda() &&
        dedup_uniq_cnt.has_value() && dedup_uniq_cnt->defined() && dedup_uniq_cnt->is_cuda() &&
        dedup_gpu_cache.has_value() && dedup_gpu_cache->defined() && dedup_gpu_cache->is_cuda();

    int* d_ht_pos = nullptr;
    int* d_ht_keys = nullptr;
    int* d_ht_vals = nullptr;
    int* d_uniq_idx = nullptr;
    int* d_uniq_cnt = nullptr;
    uint8_t* d_gpu_cache = nullptr;
    int ht_size = 0;
    int max_unique = 0;
    if (use_dedup) {
      ht_size = (int)dedup_ht_keys->numel();
      max_unique = (int)std::min<int64_t>(
          dedup_uniq_idx->numel(), dedup_gpu_cache->numel() / cache_stride);
      TORCH_CHECK(ht_size >= 256 && (ht_size & (ht_size - 1)) == 0 &&
                      dedup_ht_vals->numel() >= ht_size && max_unique > 0 &&
                      dedup_ht_pos->numel() >= num_actual_tokens * HKV_INK * refine_max_k,
                  "attn_rel_ts_qjl2_dec_forward: invalid dedup workspace sizes");
      d_ht_pos = dedup_ht_pos->data_ptr<int>();
      d_ht_keys = dedup_ht_keys->data_ptr<int>();
      d_ht_vals = dedup_ht_vals->data_ptr<int>();
      d_uniq_idx = dedup_uniq_idx->data_ptr<int>();
      d_uniq_cnt = dedup_uniq_cnt->data_ptr<int>();
      d_gpu_cache = dedup_gpu_cache->data_ptr<uint8_t>();

      k_ink_ts_refine_dedup_insert<<<(unsigned)(num_actual_tokens * HKV_INK), 128, 0, st>>>(
          reinterpret_cast<const int4*>(ref_meta->data_ptr<int>()),
          ref_cnt->data_ptr<int>(),
          d_ht_pos, d_ht_keys, d_ht_vals, d_uniq_idx, d_uniq_cnt,
          (int)refine_max_k, ht_size - 1, max_unique);

      k_ink_ts_refine_prefetch_host<<<256u, 128u, 0, st>>>(
          host_slab.data_ptr<uint8_t>(),
          d_gpu_cache, d_uniq_idx, d_uniq_cnt,
          h_kb, h_vb, refine_k, max_unique);
    }

#define LAUNCH_REFINE(KP, VP, RK)                                                       \
  k_ink_ts_host_refine_gather_apply<KP, VP, RK>                                         \
      <<<dim3(HKV_INK, (unsigned)num_actual_tokens), 96, 0, st>>>(                      \
          q_p, lse_p, host_slab.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),      \
          rel_p, cache_seqlens.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(),           \
          reinterpret_cast<const int4*>(ref_meta->data_ptr<int>()),                     \
          ref_p->data_ptr<float>(), ref_cnt->data_ptr<int>(),                           \
          d_gpu_cache, d_ht_pos, d_ht_vals,                                             \
          gate_p, sink_p, out_p,                                                        \
          B, E, E_pad, (int)refine_max_k,                                               \
          q.stride(0), q.stride(1), rel_logits.stride(0), rel_logits.stride(1),         \
          gate.stride(0), sinks_t.stride(0),                                            \
          sl2, vsc_final, (uint32_t)seed_v, gate_al4)
    DISPATCH_HOST_UNIFIED((int)host_k_prec, (int)host_v_prec, refine_k, LAUNCH_REFINE);
#undef LAUNCH_REFINE
    if (use_dedup) {
      k_ink_ts_refine_dedup_reset<<<64u, 128u, 0, st>>>(d_ht_keys, d_uniq_cnt, ht_size);
    }
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "attn_rel_ts_qjl2_dec_forward: launch failed");
}

void attn_rel_ts_qjl2_pf_wmma_forward(
    torch::Tensor q, torch::Tensor r, torch::Tensor rel_proj,
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor host_slab, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_owner, torch::Tensor hot_sig,
    torch::Tensor gate, torch::Tensor sinks_t, torch::Tensor out,
    torch::Tensor block_table, torch::Tensor cache_seqlens, torch::Tensor cu_seqlens_q,
    int64_t max_query_len, int64_t num_actual_tokens, double softmax_scale,
    int64_t seed_k, int64_t seed_v,
    c10::optional<torch::Tensor> staged_k6v4 = c10::nullopt,
    c10::optional<torch::Tensor> cu_sub_offsets = c10::nullopt,
    int64_t host_k_prec = HOST_PREC_K6V4, int64_t host_v_prec = HOST_PREC_K6V4) {
  int64_t num_blocks = 0, page = 0, blk_stride = 0;
  check_ts_cache(key_cache, value_cache, "attn_rel_ts_qjl2_pf_wmma_forward", num_blocks, page, blk_stride);
  const int B = (int)cache_seqlens.size(0);
  if (B == 0 || num_actual_tokens <= 0 || max_query_len <= 0) return;

  const at::cuda::CUDAGuard guard(q.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int page_shift = compute_page_shift((int)page);
  const int E = (int)rel_proj.size(1);
  const auto* gate_p = reinterpret_cast<const __half*>(gate.data_ptr<at::Half>());
  const bool gate_al4 = (((uintptr_t)gate_p & 3u) == 0) && ((gate.stride(0) & 1) == 0);

  torch::Tensor staged_t, cu_sub_t;
  int64_t total_sub_h = 0;
  if (staged_k6v4.has_value() && staged_k6v4->defined() &&
      cu_sub_offsets.has_value() && cu_sub_offsets->defined()) {
    staged_t = *staged_k6v4;
    cu_sub_t = *cu_sub_offsets;
    TORCH_CHECK(staged_t.is_cuda() && staged_t.dtype() == torch::kUInt8 && staged_t.is_contiguous(),
                "attn_rel_ts_qjl2_pf_wmma_forward: staged_k6v4 must be contiguous CUDA uint8");
    TORCH_CHECK((staged_t.numel() % SUB_BYTES) == 0,
                "attn_rel_ts_qjl2_pf_wmma_forward: staged_k6v4 size must be multiple of SUB_BYTES");
    TORCH_CHECK(cu_sub_t.is_cuda() && cu_sub_t.dtype() == torch::kInt32 && cu_sub_t.is_contiguous() &&
                    cu_sub_t.numel() >= B + 1,
                "attn_rel_ts_qjl2_pf_wmma_forward: cu_sub_offsets must be contiguous CUDA int32 of len >= B+1");
    total_sub_h = staged_t.numel() / SUB_BYTES;
  } else {
    torch::Tensor sl_cpu = cache_seqlens.to(torch::kCPU, torch::kInt32).contiguous();
    const int* sl_ptr = sl_cpu.data_ptr<int>();
    torch::Tensor cu_cpu = torch::empty({B + 1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
    int* cu_ptr = cu_cpu.data_ptr<int>();
    int64_t acc_subs = 0;
    cu_ptr[0] = 0;
    for (int r_i = 0; r_i < B; ++r_i) {
      const int sl = sl_ptr[r_i];
      if (sl > 0) acc_subs += (sl + PT - 1) / PT;
      cu_ptr[r_i + 1] = (int)acc_subs;
    }
    cu_sub_t = cu_cpu.to(q.device(), /*non_blocking=*/false);
    total_sub_h = acc_subs * HKV_INK;
    staged_t = torch::empty({total_sub_h, SUB_BYTES},
                            torch::TensorOptions().dtype(torch::kUInt8).device(q.device()));
  }

  // 1. O(L) coalesced staging: 1 CTA of 256 threads per (sub_page, kvh) -> contiguous HBM2 staged_k6v4
  if (total_sub_h > 0) {
#define LAUNCH_STG(KP, VP)                                                              \
  k_ink_ts_stage_pf_k6v4<KP, VP><<<(unsigned)total_sub_h, 256, 0, st>>>(                \
      key_cache.data_ptr<uint8_t>(), blk_stride,                                        \
      host_slab.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),                      \
      hot_map.data_ptr<int>(), hot_owner.data_ptr<int>(),                               \
      reinterpret_cast<const uint64_t*>(hot_sig.data_ptr<int64_t>()),                   \
      block_table.data_ptr<int>(), block_table.stride(0),                               \
      cu_sub_t.data_ptr<int>(), staged_t.data_ptr<uint8_t>(),                           \
      B, (int)num_blocks, (int)page, page_shift, (int)block_table.size(1),              \
      (uint32_t)seed_k, (uint32_t)seed_v)
    DISPATCH_HOST_KV((int)host_k_prec, (int)host_v_prec, LAUNCH_STG);
#undef LAUNCH_STG
  }

  // 2. O(L^2) WMMA prefill purely from HBM2 staged_k6v4 (zero PCIe traffic, zero hot_map/sig checks!)
  constexpr int NTT = 2, BN = 32, MINB = 1;
  constexpr size_t smem = WmmaTSSmem<NTT, BN>::TOTAL;
  cudaFuncSetAttribute(k_ink_ts_pf_wmma<NTT, BN, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  const int m_tiles = (int)((max_query_len + 16 * NTT - 1) / (16 * NTT));
  if (m_tiles > 0) {
    k_ink_ts_pf_wmma<NTT, BN, MINB><<<dim3(m_tiles, HKV_INK, B), 96 * NTT, smem, st>>>(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(r.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(rel_proj.data_ptr<at::Half>()),
        staged_t.data_ptr<uint8_t>(), cu_sub_t.data_ptr<int>(),
        cache_seqlens.data_ptr<int>(), cu_seqlens_q.data_ptr<int>(),
        gate_p, reinterpret_cast<const __half*>(sinks_t.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        q.stride(0), r.stride(0), gate.stride(0), sinks_t.stride(0),
        (int)num_actual_tokens,
        E, (float)softmax_scale, (uint32_t)seed_k, (uint32_t)seed_v, gate_al4);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "attn_rel_ts_qjl2_pf_wmma_forward: launch failed");
}

void dfly2_ts_qjl2_ctx_attn_forward(
    torch::Tensor q, torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor rel_all, torch::Tensor out, c10::optional<torch::Tensor> lse_out,
    torch::Tensor block_table, torch::Tensor ctx_lens, torch::Tensor anchor_pos,
    torch::Tensor o_part, torch::Tensor ml_part,
    torch::Tensor page_scores, torch::Tensor page_slot, torch::Tensor miss_pages,
    torch::Tensor host_slab, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_owner, torch::Tensor hot_sig,
    torch::Tensor hot_ref, torch::Tensor hot_cursors,
    c10::optional<torch::Tensor> hot_stats,
    int64_t Q, int64_t slot_fixed, double softmax_scale, int64_t num_splits,
    int64_t ts_sinks, int64_t ts_recent, double top_frac,
    int64_t n_sink_slots, int64_t n_rec_slots, int64_t n_cold_slots,
    int64_t seed_k, int64_t seed_qjl, int64_t seed_v,
    int64_t host_k_prec = HOST_PREC_K6V4, int64_t host_v_prec = HOST_PREC_K6V4) {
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

#define LAUNCH_DFLY_S15(KP, VP)                                                         \
  k_ink_ts_stage15_select_fetch<KP, VP><<<dim3(HKV_INK, B), 256, 0, st>>>(              \
      kv_p, blk_stride, (int)page, page_shift,                                          \
      block_table.data_ptr<int>(), block_table.stride(0), ctx_lens.data_ptr<int>(),     \
      page_scores.data_ptr<float>(), page_slot.data_ptr<int>(), miss_pages.data_ptr<int>(), \
      host_slab.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),                      \
      hot_map.data_ptr<int>(), hot_owner.data_ptr<int>(),                               \
      reinterpret_cast<uint64_t*>(hot_sig.data_ptr<int64_t>()), hot_ref.data_ptr<int>(),\
      hot_cursors.data_ptr<int>(), stats_p,                                             \
      max_pages, sinks_al, recent_al, (float)top_frac,                                  \
      (int)n_sink_slots, (int)n_rec_slots, (int)n_cold_slots,                           \
      (uint32_t)seed_k, (uint32_t)seed_v)
  DISPATCH_HOST_KV((int)host_k_prec, (int)host_v_prec, LAUNCH_DFLY_S15);
#undef LAUNCH_DFLY_S15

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

#undef DISPATCH_HOST_KV
#undef DISPATCH_HOST_UNIFIED

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_mapped_pinned_u8", &alloc_mapped_pinned_u8, "Allocate zero-copy mapped pinned host RAM slab");
  m.def("ts_qjl2_scatter_write", &ts_qjl2_scatter_write,
        "Scatter-write Tier-0 VRAM index + unified Host-Slab (K6V4/INT8/FP16) + Tier-1 write-through",
        pybind11::arg("k_in"), pybind11::arg("v_in"),
        pybind11::arg("key_cache"), pybind11::arg("value_cache"),
        pybind11::arg("kv_slot_mapping"), pybind11::arg("positions"),
        pybind11::arg("token_seq_lens"), pybind11::arg("host_slab"), pybind11::arg("hot_k6v4"),
        pybind11::arg("hot_map"), pybind11::arg("hot_owner"), pybind11::arg("hot_sig"),
        pybind11::arg("hot_ref"), pybind11::arg("hot_cursors"),
        pybind11::arg("sinks"), pybind11::arg("recent"),
        pybind11::arg("n_sink_slots"), pybind11::arg("n_rec_slots"),
        pybind11::arg("seed_k"), pybind11::arg("seed_qjl"), pybind11::arg("seed_v"),
        pybind11::arg("host_k_prec") = HOST_PREC_K6V4,
        pybind11::arg("host_v_prec") = HOST_PREC_K6V4);
  m.def("attn_rel_ts_qjl2_dec_forward", &attn_rel_ts_qjl2_dec_forward,
        "Volta sm_70 TS-QJL2(K6V4) relative-bias decode/verify + optional Stage-2b Host-UVA refinement",
        pybind11::arg("q"), pybind11::arg("key_cache"), pybind11::arg("value_cache"),
        pybind11::arg("rel_logits"), pybind11::arg("gate"), pybind11::arg("sinks_t"), pybind11::arg("out"),
        pybind11::arg("block_table"), pybind11::arg("cache_seqlens"), pybind11::arg("cu_seqlens_q"),
        pybind11::arg("o_part"), pybind11::arg("ml_part"),
        pybind11::arg("page_scores"), pybind11::arg("page_slot"), pybind11::arg("miss_pages"),
        pybind11::arg("host_slab"), pybind11::arg("hot_k6v4"),
        pybind11::arg("hot_map"), pybind11::arg("hot_owner"), pybind11::arg("hot_sig"),
        pybind11::arg("hot_ref"), pybind11::arg("hot_cursors"), pybind11::arg("hot_stats"),
        pybind11::arg("max_query_len"), pybind11::arg("num_actual_tokens"),
        pybind11::arg("softmax_scale"), pybind11::arg("num_splits"),
        pybind11::arg("ts_sinks"), pybind11::arg("ts_recent"), pybind11::arg("top_frac"),
        pybind11::arg("n_sink_slots"), pybind11::arg("n_rec_slots"), pybind11::arg("n_cold_slots"),
        pybind11::arg("seed_k"), pybind11::arg("seed_qjl"), pybind11::arg("seed_v"),
        pybind11::arg("host_k_prec") = HOST_PREC_K6V4,
        pybind11::arg("host_v_prec") = HOST_PREC_K6V4,
        pybind11::arg("refine_mode") = 0,
        pybind11::arg("refine_eps") = 0.001,
        pybind11::arg("refine_max_k") = 256,
        pybind11::arg("lse_buf") = c10::nullopt,
        pybind11::arg("ref_meta") = c10::nullopt,
        pybind11::arg("ref_p") = c10::nullopt,
        pybind11::arg("ref_cnt") = c10::nullopt,
        pybind11::arg("ref_stats") = c10::nullopt,
        pybind11::arg("dedup_ht_pos") = c10::nullopt,
        pybind11::arg("dedup_ht_keys") = c10::nullopt,
        pybind11::arg("dedup_ht_vals") = c10::nullopt,
        pybind11::arg("dedup_uniq_idx") = c10::nullopt,
        pybind11::arg("dedup_uniq_cnt") = c10::nullopt,
        pybind11::arg("dedup_gpu_cache") = c10::nullopt);
  m.def("attn_rel_ts_qjl2_pf_wmma_forward", &attn_rel_ts_qjl2_pf_wmma_forward,
        "Volta sm_70 TS-QJL2(K6V4) O(L)-staged on-the-fly WMMA prefill",
        pybind11::arg("q"), pybind11::arg("r"), pybind11::arg("rel_proj"),
        pybind11::arg("key_cache"), pybind11::arg("value_cache"),
        pybind11::arg("host_slab"), pybind11::arg("hot_k6v4"),
        pybind11::arg("hot_map"), pybind11::arg("hot_owner"), pybind11::arg("hot_sig"),
        pybind11::arg("gate"), pybind11::arg("sinks_t"), pybind11::arg("out"),
        pybind11::arg("block_table"), pybind11::arg("cache_seqlens"), pybind11::arg("cu_seqlens_q"),
        pybind11::arg("max_query_len"), pybind11::arg("num_actual_tokens"),
        pybind11::arg("softmax_scale"), pybind11::arg("seed_k"), pybind11::arg("seed_v"),
        pybind11::arg("staged_k6v4") = c10::nullopt,
        pybind11::arg("cu_sub_offsets") = c10::nullopt,
        pybind11::arg("host_k_prec") = HOST_PREC_K6V4,
        pybind11::arg("host_v_prec") = HOST_PREC_K6V4);
  m.def("dfly2_ts_qjl2_ctx_attn_forward", &dfly2_ts_qjl2_ctx_attn_forward,
        "Volta sm_70 DFly2-KV TS-QJL2(K6V4) ctx attn",
        pybind11::arg("q"), pybind11::arg("key_cache"), pybind11::arg("value_cache"),
        pybind11::arg("rel_all"), pybind11::arg("out"), pybind11::arg("lse_out"),
        pybind11::arg("block_table"), pybind11::arg("ctx_lens"), pybind11::arg("anchor_pos"),
        pybind11::arg("o_part"), pybind11::arg("ml_part"),
        pybind11::arg("page_scores"), pybind11::arg("page_slot"), pybind11::arg("miss_pages"),
        pybind11::arg("host_slab"), pybind11::arg("hot_k6v4"),
        pybind11::arg("hot_map"), pybind11::arg("hot_owner"), pybind11::arg("hot_sig"),
        pybind11::arg("hot_ref"), pybind11::arg("hot_cursors"), pybind11::arg("hot_stats"),
        pybind11::arg("Q"), pybind11::arg("slot_fixed"),
        pybind11::arg("softmax_scale"), pybind11::arg("num_splits"),
        pybind11::arg("ts_sinks"), pybind11::arg("ts_recent"), pybind11::arg("top_frac"),
        pybind11::arg("n_sink_slots"), pybind11::arg("n_rec_slots"), pybind11::arg("n_cold_slots"),
        pybind11::arg("seed_k"), pybind11::arg("seed_qjl"), pybind11::arg("seed_v"),
        pybind11::arg("host_k_prec") = HOST_PREC_K6V4,
        pybind11::arg("host_v_prec") = HOST_PREC_K6V4);
}
