// SPDX-License-Identifier: Apache-2.0
// attn_ts_qjl2_mq.cu - Zero-spill Volta (sm_70) Tiered Two-Stage QJL2 + K6V4 paged KV cache &
// hybrid split-KV HMMA.884 decode/verify attention extension for Qwen3.8-27B (HD=256, NQ=6, TP4 Hkv=1).
//
// Tier-0 (GPU VRAM Stage-1 Index inside standard vLLM kv_cache [num_blocks, 2, page, Hkv=1, 72] uint8):
//   Total: 144 B/tok (3.556x denser than 512 B/tok FP8 KV in GPU VRAM!).
//     Region 0 (K_lm1,  offset 0):              [page, Hkv, 32] uint8  1-bit sign of H_256(D_K k)
//     Region 1 (K_qjl1, offset 32*page*Hkv):    [page, Hkv, 32] uint8  1-bit sign of H_256(D_QJL (y - c1*k_rms*z1))
//     Region 2 (V_2b,   offset 64*page*Hkv):    [page, Hkv, 64] uint8  2-bit Lloyd-Max of H_256(D_V v)
//     Region 3 (meta,   offset 128*page*Hkv):   [page, Hkv, 8]  __half [k_rms, k_res_sc, v_rms, ...]
//
// Tier-1 (GPU Hot-Page K6V4 LRU Cache, 3-Zone: Sinks / Recent / Cold-Hit Clock-Hand LRU) +
// Tier-2 (Zero-Copy Mapped Pinned Host-RAM K6V4 Mirror via cudaHostAllocMapped, 16-token sub-pages):
//   Sub-page layout (PT=16 tokens, SUB_BYTES = 5376 B/sub-page, 16B-aligned):
//     Offset 0:    K4_hi   [16, 128] uint8  (2048 B)
//     Offset 2048: K2_lo   [16, 64]  uint8  (1024 B)
//     Offset 3072: V4      [16, 128] uint8  (2048 B)
//     Offset 5120: KV_meta [16, 8]   __half (256 B: [k_rms, v_rms, ...])
//   Zero CPU synchronization, 100% CUDA-graph safe, 64-bit K_lm1 signature verified on every hit!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <tuple>

namespace {

constexpr int HD = 256;
constexpr int NQ = 6;
constexpr int TILE = 32;
constexpr int PT = 16;          // Stage-1 page size (16 tokens/sub-page)
constexpr int HALF_B = 72;      // 144 B/tok VRAM Stage-1 index (3.556x vs FP8)
constexpr int SUB_BYTES = 5376; // 16 * 336 B K6V4 per sub-page (Tier-1 GPU hot cache & Tier-2 mapped host slab)
constexpr int QS = HD + 8;
constexpr int PS = TILE + 8;
constexpr int SMAX = 128;
constexpr int QMAX = 8;
constexpr int TBS = 64;
constexpr float INV_SQRT256 = 0.0625f;
constexpr float C_LM1_F32 = 0.7986642f;       // Exact S^{255} 1-bit Lloyd-Max centroid
constexpr float C_QJL_FAC = 0.078332134f;     // Exact sqrt(pi / (2 * 256))
constexpr float C_V2_BND = 0.9800122f;        // Exact S^{255} 2-bit Lloyd-Max boundary
constexpr uint16_t C_V2_LO_H16 = 0x373du;     // 0.4524872f in FP16
constexpr uint16_t C_V2_HI_H16 = 0x3e08u;     // 1.5075372f in FP16
constexpr double LOG2E = 1.44269504088896340736;

// Exact S^{255} 6-bit K6 & 4-bit V4 Lloyd-Max tables
__device__ __constant__ uint16_t C_LUT6_H16[32] = {
    0x27b7u, 0x2dcdu, 0x30dbu, 0x32d5u, 0x346au, 0x356du, 0x3673u, 0x377eu,
    0x3847u, 0x38d1u, 0x395fu, 0x39efu, 0x3a84u, 0x3b1cu, 0x3bb9u, 0x3c2du,
    0x3c81u, 0x3cd7u, 0x3d32u, 0x3d90u, 0x3df3u, 0x3e5bu, 0x3ecau, 0x3f40u,
    0x3fc0u, 0x4026u, 0x4073u, 0x40cbu, 0x4131u, 0x41adu, 0x4250u, 0x434bu,
};

__device__ __constant__ float C_LUT6_F32[32] = {
    0.0301347f, 0.0906474f, 0.1517278f, 0.2134572f, 0.2758356f, 0.3390241f, 0.4031860f, 0.4683211f,
    0.5345899f, 0.6021561f, 0.6711796f, 0.7418244f, 0.8142497f, 0.8886201f, 0.9650936f, 1.0439935f,
    1.1256425f, 1.2103631f, 1.2984774f, 1.3904624f, 1.4869611f, 1.5887686f, 1.6968458f, 1.8124511f,
    1.9373240f, 2.0738007f, 2.2251356f, 2.3962951f, 2.5955165f, 2.8376576f, 3.1553404f, 3.6474008f,
};

__device__ __constant__ float C_BND6_F32[32] = {
    0.0603911f, 0.1211876f, 0.1825925f, 0.2446464f, 0.3074299f, 0.3711051f, 0.4357535f, 0.5014555f,
    0.5683730f, 0.6366679f, 0.7065020f, 0.7780371f, 0.8514349f, 0.9268568f, 1.0045435f, 1.0848180f,
    1.1680028f, 1.2544203f, 1.3444699f, 1.4387117f, 1.5378648f, 1.6428072f, 1.7546485f, 1.8748876f,
    2.0055624f, 2.1494681f, 2.3107153f, 2.4959058f, 2.7165870f, 2.9964990f, 3.4013706f, 1e30f,
};

__device__ __constant__ uint16_t C_LUT4_H16[8] = {
    0x300du, 0x3621u, 0x3932u, 0x3b76u, 0x3cfau, 0x3e6au, 0x401au, 0x4169u,
};

__device__ __constant__ float C_LUT4_F32[8] = {
    0.1265603f, 0.3829633f, 0.6491883f, 0.9327221f, 1.2444925f, 1.6036304f, 2.0503882f, 2.7046037f,
};

__device__ __constant__ float C_BND4_F32[8] = {
    0.2547618f, 0.5160758f, 0.7909552f, 1.0886073f, 1.4240615f, 1.8270093f, 2.3774959f, 1e30f,
};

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
__device__ __forceinline__ float ex2(float x) { return exp2f(x); }
__device__ __forceinline__ float sigm_f32(float x) { return 1.0f / (1.0f + expf(-x)); }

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

template <bool NORMALIZE = true>
__device__ __forceinline__ void fwht256_warp(float f[8], int lane) {
#pragma unroll
  for (int e = 0; e < 8; e += 2) {
    const float a = f[e], b = f[e + 1];
    f[e] = a + b; f[e + 1] = a - b;
  }
#pragma unroll
  for (int base = 0; base < 8; base += 4) {
    const float a0 = f[base], b0 = f[base + 2];
    f[base] = a0 + b0; f[base + 2] = a0 - b0;
    const float a1 = f[base + 1], b1 = f[base + 3];
    f[base + 1] = a1 + b1; f[base + 3] = a1 - b1;
  }
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const float a = f[e], b = f[e + 4];
    f[e] = a + b; f[e + 4] = a - b;
  }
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

// 4 sign bits (0 = +1.0h, 1 = -1.0h) -> two fp16x2 (0x3C00 / 0xBC00)
__device__ __forceinline__ void sign4_to_h2(unsigned s4, unsigned& b0, unsigned& b1) {
  const unsigned e0 = 0x3C00u | ((s4 & 1u) << 15);
  const unsigned e1 = 0x3C00u | ((s4 & 2u) << 14);
  const unsigned e2 = 0x3C00u | ((s4 & 4u) << 13);
  const unsigned e3 = 0x3C00u | ((s4 & 8u) << 12);
  b0 = e0 | (e1 << 16);
  b1 = e2 | (e3 << 16);
}

// 4 2-bit V_2b codes (bit1 = sign, bit0 = mag_idx) -> two fp16x2 (zero shuffles!)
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

// Lock-free generation-pinned Zone 0/1/2 slot allocator (with 2-phase -cur_gen eviction guard!).
// When cur_gen > 0 (called from stage15), NEVER evicts any slot pinned to cur_gen (returns -1 if full).
// When cur_gen == 0 (called from prep_write with no concurrent stage15), round-robins Zone 0/1 directly.
__device__ __forceinline__ int alloc_hot_slot_single(
    int sub_id, int zone, int z_base, int z_size, int cur_gen,
    int* __restrict__ hot_map, int* __restrict__ hot_owner,
    uint64_t* __restrict__ hot_sig, int* __restrict__ hot_ref, int* __restrict__ hot_cursors) {
  if (z_size <= 0) return -1;
  int new_slot = -1;
  if (cur_gen == 0) {
    const unsigned ticket = (unsigned)atomicAdd(&hot_cursors[zone], 1);
    new_slot = z_base + (int)(ticket % (unsigned)z_size);
    hot_sig[new_slot] = 0ULL;
    __threadfence();
    const int old_sub = atomicExch(&hot_owner[new_slot], sub_id);
    if (old_sub >= 0 && old_sub != sub_id) {
      atomicCAS(&hot_map[old_sub], new_slot, -1);
    }
    hot_ref[new_slot] = 0;
    __threadfence();
    return new_slot;
  }

  // Stage-1.5 concurrent eviction: 2-pass scan (Pass 0 prefers cold/old slots & gives second chance to cur_gen-1;
  // Pass 1 accepts any slot not pinned to cur_gen). Never evicts hot_ref == cur_gen or negative (in-eviction)!
  for (int pass = 0; pass < 2 && new_slot < 0; pass++) {
    for (int step = 0; step < z_size; step++) {
      const unsigned ticket = (unsigned)atomicAdd(&hot_cursors[zone], 1);
      const int cand = z_base + (int)(ticket % (unsigned)z_size);
      const int r = atomicAdd(&hot_ref[cand], 0);
      if (r < 0 || r == cur_gen) continue;
      if (pass == 0 && zone == 2 && r == cur_gen - 1) {
        // Second-chance clock-hand clear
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
  const int old_sub = atomicExch(&hot_owner[new_slot], sub_id);
  if (old_sub >= 0 && old_sub != sub_id) {
    atomicCAS(&hot_map[old_sub], new_slot, -1);
  }
  __threadfence();
  atomicExch(&hot_ref[new_slot], cur_gen);
  return new_slot;
}

// =================================================================================================
// Op 1: ts_qjl2_prep_write (1 CTA = 256 threads = 8 warps per token: 0..5 Q, 6 K, 7 V)
//   - Writes Stage-1 VRAM index (K_lm1, K_qjl1, V_2b, meta) to kv_cache
//   - Writes Stage-2 K6V4 directly to mapped pinned host_k6v4[sub_id]
//   - For Sinks & Recent pages, also populates Tier-1 GPU hot_k6v4[slot] (0 PCIe reads on decode!)
// =================================================================================================
template <bool SLOT64, bool POS64, bool WRITE_KV_OUT>
__global__ void __launch_bounds__(256)
k_ts_qjl2_prep_write(
    const __half* __restrict__ qkv, int64_t stride_qkv,
    const void* __restrict__ pos_ptr, int pos_planes, int64_t pos_row_stride, int64_t pos_col_stride,
    const float* __restrict__ q_norm_w1p, const float* __restrict__ k_norm_w1p,
    const __half* __restrict__ cs_cache, int64_t cache_rows,
    const void* __restrict__ slot_ptr,
    uint8_t* __restrict__ kv_base, int64_t blk_stride,
    __half* __restrict__ q_full,
    __half* __restrict__ k_full_out,
    __half* __restrict__ v_full_out,
    uint8_t* __restrict__ host_k6v4,
    uint8_t* __restrict__ hot_k6v4,
    int* __restrict__ hot_map,
    int* __restrict__ hot_owner,
    uint64_t* __restrict__ hot_sig,
    int* __restrict__ hot_ref,
    int* __restrict__ hot_cursors,
    const int* __restrict__ token_seq_lens,
    int sinks, int recent, int n_sink_slots, int n_rec_slots,
    int page_size, int64_t max_slots, float eps_f, float inv_k_scale, float inv_v_scale,
    uint32_t seed_k, uint32_t seed_qjl, uint32_t seed_v) {
  __shared__ int s_hslot;

  const int64_t n = (int64_t)blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int base = lane * 8;
  const __half* row_qkv = qkv + n * stride_qkv;

  if (warp < NQ) {
    const uint4 qv = ldg16(row_qkv + warp * 512 + base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&qv);
    float f[8];
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float2 p = __half22float2(h2[e]);
      f[2 * e] = p.x; f[2 * e + 1] = p.y;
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

  // Warps 6 (K) and 7 (V)
  const int64_t slot = SLOT64 ? reinterpret_cast<const int64_t*>(slot_ptr)[n]
                              : (int64_t)reinterpret_cast<const int32_t*>(slot_ptr)[n];
  const bool valid_slot = (slot >= 0 && slot < max_slots);
  const int64_t blk = valid_slot ? (slot / page_size) : 0;
  const int64_t off = valid_slot ? (slot % page_size) : 0;
  const int sub_per_blk = page_size >> 4;   // PT = 16
  const int sub_id = valid_slot ? ((int)blk * sub_per_blk + (int)(off >> 4)) : 0;
  const int sub_off = (int)(off & 15);
  uint8_t* blk_ptr = kv_base + blk * blk_stride;
  uint8_t* host_sub = host_k6v4 + (int64_t)sub_id * SUB_BYTES;

  // Warp 6 runs K norm + M-RoPE + H_256 + K_lm1 + K_qjl1 + K6 + hot-slot allocation!
  uint32_t k6_hi_w = 0u;
  uint16_t k6_lo_h = 0u;
  __half k_rms_h = __float2half_rn(0.f);
  if (warp == 6) {
    const uint4 kv = ldg16(row_qkv + 3072 + base);
    const __half2* h2 = reinterpret_cast<const __half2*>(&kv);
    float f[8];
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float2 p = __half22float2(h2[e]);
      f[2 * e] = p.x; f[2 * e + 1] = p.y;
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

    int hslot = -1;
    if (valid_slot) {
      float n2 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        f[e] *= inv_k_scale;
        n2 = fmaf(f[e], f[e], n2);
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, d);
      k_rms_h = __float2half_rn(sqrtf(n2 * (1.0f / 256.0f)));
      const float k_rms_q = __half2float(k_rms_h);
      const float inv_rms = (k_rms_q > 1e-12f) ? __fdiv_rn(1.0f, k_rms_q) : 0.f;

      apply_signs8(f, rademacher8_bits(seed_k, 0, lane));
      fwht256_warp<true>(f, lane);

      // 1. K6 codes (for host_k6v4 and optional hot_k6v4)
      const float bnd6_reg = C_BND6_F32[lane];
      unsigned hi_u[8], lo_u[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const unsigned code = quant_k6_code(f[e] * inv_rms, bnd6_reg);
        hi_u[e] = ((code & 32u) >> 2) | ((code & 31u) >> 2);
        lo_u[e] = code & 3u;
      }
      k6_hi_w = (hi_u[0] | (hi_u[1] << 4)) | ((hi_u[2] | (hi_u[3] << 4)) << 8)
              | ((hi_u[4] | (hi_u[5] << 4)) << 16) | ((hi_u[6] | (hi_u[7] << 4)) << 24);
      k6_lo_h = (uint16_t)((lo_u[0] | (lo_u[1] << 2) | (lo_u[2] << 4) | (lo_u[3] << 6))
              | ((lo_u[4] | (lo_u[5] << 2) | (lo_u[6] << 4) | (lo_u[7] << 6)) << 8));

      // Write K6 through to mapped pinned host_k6v4[sub_id]
      *reinterpret_cast<uint32_t*>(host_sub + sub_off * 128 + lane * 4) = k6_hi_w;
      *reinterpret_cast<uint16_t*>(host_sub + 2048 + sub_off * 64 + lane * 2) = k6_lo_h;
      if (lane == 0) reinterpret_cast<__half*>(host_sub + 5120 + sub_off * 16)[0] = k_rms_h;

      // 2. K_lm1 (1-bit signs of y) + residual r_rot = y - c1*k_rms*sign(y) -> K_qjl1 (1-bit signs of H_256(D_QJL r_rot))
      const float c1_rms = C_LM1_F32 * k_rms_q;
      unsigned lm1_b = 0u;
      float r[8];
      float r2 = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const bool neg = (f[e] < 0.0f);
        if (neg) lm1_b |= (1u << e);
        r[e] = f[e] - (neg ? -c1_rms : c1_rms);
        r2 = fmaf(r[e], r[e], r2);
      }
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) r2 += __shfl_xor_sync(0xffffffffu, r2, d);
      const __half k_res_sc_h = __float2half_rn(sqrtf(r2) * C_QJL_FAC);

      apply_signs8(r, rademacher8_bits(seed_qjl, 0, lane));
      fwht256_warp<true>(r, lane);
      unsigned qjl_b = 0u;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        if (r[e] < 0.0f) qjl_b |= (1u << e);
      }

      // Store Tier-0 Stage-1 index in GPU VRAM kv_cache!
      blk_ptr[off * 32 + lane] = (uint8_t)lm1_b;
      blk_ptr[(int64_t)page_size * 32 + off * 32 + lane] = (uint8_t)qjl_b;
      if (lane == 0) {
        __half* mp = reinterpret_cast<__half*>(blk_ptr + (int64_t)page_size * 128 + off * 16);
        mp[0] = k_rms_h;
        mp[1] = k_res_sc_h;
      }

      // Build 64-bit K_lm1 signature from lanes 0..7 for hot-cache integrity
      uint64_t k0_sig = 1ULL;
      unsigned b0 = lm1_b;
      unsigned b1 = __shfl_sync(0xffffffffu, lm1_b, 1);
      unsigned b2 = __shfl_sync(0xffffffffu, lm1_b, 2);
      unsigned b3 = __shfl_sync(0xffffffffu, lm1_b, 3);
      unsigned b4 = __shfl_sync(0xffffffffu, lm1_b, 4);
      unsigned b5 = __shfl_sync(0xffffffffu, lm1_b, 5);
      unsigned b6 = __shfl_sync(0xffffffffu, lm1_b, 6);
      unsigned b7 = __shfl_sync(0xffffffffu, lm1_b, 7);
      if (lane == 0) {
        const uint64_t lo32 = (uint64_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        const uint64_t hi32 = (uint64_t)(b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        k0_sig = encode_sig(lo32 | (hi32 << 32));

        const int64_t pos_idx = n * pos_col_stride;
        const int pos = (int)(POS64 ? reinterpret_cast<const int64_t*>(pos_ptr)[pos_idx]
                                    : (int64_t)reinterpret_cast<const int32_t*>(pos_ptr)[pos_idx]);
        const bool is_sink = (sinks > 0) && (pos >= 0) && (pos < sinks);
        bool is_rec = false;
        if (!is_sink && recent > 0 && pos >= 0) {
          if (token_seq_lens == nullptr) is_rec = true;
          else {
            const int sl = token_seq_lens[n];
            const int rec_start = max(0, (sl - recent) & ~15);
            is_rec = (pos >= rec_start);
          }
        }
        if (is_sink || is_rec) {
          const int zone = is_sink ? 0 : 1;
          const int z_base = is_sink ? 0 : n_sink_slots;
          const int z_size = is_sink ? n_sink_slots : n_rec_slots;
          if (z_size > 0) {
            int cur = atomicAdd(&hot_map[sub_id], 0);
            while (cur < 0) {
              if (cur == -1) {
                const int prev = atomicCAS(&hot_map[sub_id], -1, -2);
                if (prev == -1) {
                  const int ns = alloc_hot_slot_single(sub_id, zone, z_base, z_size, 0,
                                                       hot_map, hot_owner, hot_sig, hot_ref, hot_cursors);
                  atomicExch(&hot_map[sub_id], ns);
                  cur = ns;
                  break;
                }
                cur = prev;
              } else {
                __nanosleep(32);
                cur = atomicAdd(&hot_map[sub_id], 0);
              }
            }
            hslot = cur;
            if (hslot >= 0) {
              if (sub_off == 0) hot_sig[hslot] = k0_sig;
            }
          }
        } else if (sub_off == 0) {
          const int old_s = atomicExch(&hot_map[sub_id], -1);
          if (old_s >= 0) atomicCAS(&hot_owner[old_s], sub_id, -1);
        }
        s_hslot = hslot;
      }
    } else if (lane == 0) {
      s_hslot = -1;
    }
  }

  asm volatile("bar.sync 1, 64;" ::: "memory");
  const int hslot = s_hslot;

  if (warp == 6) {
    if (valid_slot && hslot >= 0) {
      uint8_t* hot_sub = hot_k6v4 + (int64_t)hslot * SUB_BYTES;
      *reinterpret_cast<uint32_t*>(hot_sub + sub_off * 128 + lane * 4) = k6_hi_w;
      *reinterpret_cast<uint16_t*>(hot_sub + 2048 + sub_off * 64 + lane * 2) = k6_lo_h;
      if (lane == 0) reinterpret_cast<__half*>(hot_sub + 5120 + sub_off * 16)[0] = k_rms_h;
    }
    return;
  }

  // Warp 7: V -> H_256(D_V v) -> V_2b (VRAM) + V4 (host_k6v4 + optional hot_k6v4)
  if (warp == 7) {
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
    const __half v_rms_h = __float2half_rn(sqrtf(n2 * (1.0f / 256.0f)));
    const float v_rms_q = __half2float(v_rms_h);
    const float inv_rms = (v_rms_q > 1e-12f) ? __fdiv_rn(1.0f, v_rms_q) : 0.f;

    apply_signs8(f, rademacher8_bits(seed_v, 0, lane));
    fwht256_warp<true>(f, lane);

    // 1. V_2b (2-bit Lloyd-Max) -> VRAM kv_cache Region 2 & meta[2]
    unsigned v2_u[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const float z = f[e] * inv_rms;
      v2_u[e] = ((z < 0.0f) ? 2u : 0u) | ((fabsf(z) >= C_V2_BND) ? 1u : 0u);
    }
    const uint16_t v2_h = (uint16_t)((v2_u[0] | (v2_u[1] << 2) | (v2_u[2] << 4) | (v2_u[3] << 6))
                        | ((v2_u[4] | (v2_u[5] << 2) | (v2_u[6] << 4) | (v2_u[7] << 6)) << 8));
    *reinterpret_cast<uint16_t*>(blk_ptr + (int64_t)page_size * 64 + off * 64 + lane * 2) = v2_h;
    if (lane == 0) {
      reinterpret_cast<__half*>(blk_ptr + (int64_t)page_size * 128 + off * 16)[2] = v_rms_h;
    }

    // 2. V4 (4-bit Lloyd-Max) -> host_k6v4 & optional hot_k6v4
    const float bnd4_reg = C_BND4_F32[lane & 7];
    unsigned vu[8];
#pragma unroll
    for (int e = 0; e < 8; e++) vu[e] = quant_v4_code(f[e] * inv_rms, bnd4_reg);
    const uint32_t v4_w = (vu[0] | (vu[1] << 4)) | ((vu[2] | (vu[3] << 4)) << 8)
                        | ((vu[4] | (vu[5] << 4)) << 16) | ((vu[6] | (vu[7] << 4)) << 24);
    *reinterpret_cast<uint32_t*>(host_sub + 3072 + sub_off * 128 + lane * 4) = v4_w;
    if (lane == 0) reinterpret_cast<__half*>(host_sub + 5120 + sub_off * 16)[1] = v_rms_h;
    if (hslot >= 0) {
      uint8_t* hot_sub = hot_k6v4 + (int64_t)hslot * SUB_BYTES;
      *reinterpret_cast<uint32_t*>(hot_sub + 3072 + sub_off * 128 + lane * 4) = v4_w;
      if (lane == 0) reinterpret_cast<__half*>(hot_sub + 5120 + sub_off * 16)[1] = v_rms_h;
    }
  }
}

// =================================================================================================
// Op 2A: k_ts_stage1_score - Volta HMMA.884 Tensor-Core Stage-1 P=16 Page Scorer (64 B/tok VRAM!)
//   Grid: (S1, Hkv, B), 128 threads = 4 warps/CTA.
//   Each warp scores TWO 16-token pages (32 tokens) at once using HMMA.884 m8n8k4 across HD=256!
//   Also bumps hot_cursors[3] (step generation counter, CUDA-graph safe) once per call on CTA (0,0,0).
// =================================================================================================
__global__ void __launch_bounds__(128)
k_ts_stage1_score(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ kv_base, int64_t blk_stride, int page,
    const int* __restrict__ table, int tstride,
    const int* __restrict__ lens,
    float* __restrict__ page_scores, int max_pages,
    int* __restrict__ hot_cursors,
    int Q, int sinks, int recent, float q_scale,
    uint32_t seed_k, uint32_t seed_qjl) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int s = blockIdx.x, S1 = gridDim.x;
  const int h = blockIdx.y, Hkv = gridDim.y;
  const int b = blockIdx.z;
  const int bh = b * Hkv + h;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  if (s == 0 && h == 0 && b == 0 && tid == 0) {
    // Keep generation positive (wrap cleanly around 1..1e9 if ever long-running)
    const int prev = atomicAdd(&hot_cursors[3], 1);
    if (prev <= 0 || prev >= 1000000000) atomicExch(&hot_cursors[3], 1);
  }

  const int* lr = lens + (size_t)b * Q;
  int Lmax = 0;
  for (int i = 0; i < Q; i++) Lmax = max(Lmax, lr[i]);
  if (Lmax <= 0) return;
  const int n_pages = min(max_pages, (Lmax + PT - 1) / PT);
  const int p_sink = min(n_pages, sinks / PT);
  const int rec_start = max(0, Lmax - recent);
  const int p_rec = min(n_pages, max(p_sink, rec_start / PT));
  if (p_rec <= p_sink) return;

  const int NR = NQ * Q;
  const int RG = (NR + 7) >> 3;
  const int R = RG << 3;

  // SMEM: Qr [R, QS] fp16 + Qj [R, QS] fp16 + K1s [4, 32] f32 + Q1s [4, 32] f32
  __half* Qr = reinterpret_cast<__half*>(sm);
  __half* Qj = Qr + (size_t)R * QS;
  float* K1s = reinterpret_cast<float*>(Qj + (size_t)R * QS);
  float* Q1s = K1s + 128;

  const unsigned sbits_k = rademacher8_bits(seed_k, h, lane);
  const unsigned sbits_qjl = rademacher8_bits(seed_qjl, h, lane);
  for (int r = warp; r < R; r += 4) {
    if (r < NR) {
      const size_t orow = (((size_t)b * Q + r / NQ) * Hkv + h) * NQ + (r % NQ);
      const uint4 qv = *reinterpret_cast<const uint4*>(q + orow * HD + lane * 8);
      const __half2* h2 = reinterpret_cast<const __half2*>(&qv);
      float f[8];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 p = __half22float2(h2[e]);
        f[2 * e] = p.x * q_scale; f[2 * e + 1] = p.y * q_scale;
      }
      apply_signs8(f, sbits_k);
      fwht256_warp<true>(f, lane);
      __half2* dr = reinterpret_cast<__half2*>(Qr + r * QS + lane * 8);
      dr[0] = __floats2half2_rn(f[0], f[1]); dr[1] = __floats2half2_rn(f[2], f[3]);
      dr[2] = __floats2half2_rn(f[4], f[5]); dr[3] = __floats2half2_rn(f[6], f[7]);

      apply_signs8(f, sbits_qjl);
      fwht256_warp<true>(f, lane);
      __half2* dj = reinterpret_cast<__half2*>(Qj + r * QS + lane * 8);
      dj[0] = __floats2half2_rn(f[0], f[1]); dj[1] = __floats2half2_rn(f[2], f[3]);
      dj[2] = __floats2half2_rn(f[4], f[5]); dj[3] = __floats2half2_rn(f[6], f[7]);
    } else {
      *reinterpret_cast<uint4*>(Qr + r * QS + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(Qj + r * QS + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  const int* tb = table + (size_t)b * tstride;
  const int64_t r1_off = (int64_t)page * Hkv * 32;
  const int64_t r3_off = (int64_t)page * Hkv * 128;
  const int64_t k1_st = (int64_t)Hkv * 32;
  const int64_t meta_st = (int64_t)Hkv * 16;

  const int qp = (lane >> 2) & 3;
  const int hi = (lane >> 4) & 1;
  const int l3 = lane & 3;
  const int arow = l3 + 4 * hi;
  const int r0 = (lane & 1) + 4 * hi;
  const int c0 = lane & 2;
  const int ktok = 8 * qp + arow;
  const int pc = 8 * qp + c0;
  float* K1w = K1s + warp * 32;
  float* Q1w = Q1s + warp * 32;

  // Each warp processes TWO consecutive pages (p0, p1 = p0+1) = 32 tokens per iteration via HMMA.884!
  const int pair_stride = 2 * S1 * 4;
  for (int p0 = p_sink + 2 * (s * 4 + warp); p0 < p_rec; p0 += pair_stride) {
    const int p1 = p0 + 1;
    const bool has_p1 = (p1 < p_rec);

    // Load 32 tokens' K_lm1 (32B/tok) & K_qjl1 (32B/tok) ONCE into registers (16 regs total)!
    uint4 lm0 = make_uint4(0u, 0u, 0u, 0u), lm1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 qj0 = make_uint4(0u, 0u, 0u, 0u), qj1 = make_uint4(0u, 0u, 0u, 0u);
    {
      const int my_p = (ktok < 16) ? p0 : p1;
      const int my_tok = my_p * PT + (ktok & 15);
      if (my_p < p_rec && my_tok < Lmax) {
        const int pg = tb[my_tok / page];
        const int poff = my_tok % page;
        const uint8_t* blk_p = kv_base + (int64_t)pg * blk_stride;
        const uint8_t* lp = blk_p + (int64_t)poff * k1_st + (int64_t)h * 32;
        const uint8_t* qp_ptr = blk_p + r1_off + (int64_t)poff * k1_st + (int64_t)h * 32;
        lm0 = ldg16(lp);
        lm1 = ldg16(lp + 16);
        qj0 = ldg16(qp_ptr);
        qj1 = ldg16(qp_ptr + 16);
      }
    }
    // Load scalar c1_krms & kres for all 32 tokens into per-warp SMEM
    {
      const int lp = (lane < 16) ? p0 : p1;
      const int ltok = lp * PT + (lane & 15);
      if (lp < p_rec && ltok < Lmax) {
        const int pg = tb[ltok / page];
        const int poff = ltok % page;
        const uint8_t* mp = kv_base + (int64_t)pg * blk_stride + r3_off + (int64_t)poff * meta_st + (int64_t)h * 16;
        K1w[lane] = C_LM1_F32 * __half2float(__ushort_as_half(ldg2(mp)));
        Q1w[lane] = __half2float(__ushort_as_half(ldg2(mp + 2)));
      } else {
        K1w[lane] = 0.f;
        Q1w[lane] = 0.f;
      }
    }
    __syncwarp();

    const float c1_0 = K1w[pc], c1_1 = K1w[pc + 1], c1_4 = K1w[pc + 4], c1_5 = K1w[pc + 5];
    const float kr_0 = Q1w[pc], kr_1 = Q1w[pc + 1], kr_4 = Q1w[pc + 4], kr_5 = Q1w[pc + 5];
    const float c1v[8] = {c1_0, c1_1, c1_0, c1_1, c1_4, c1_5, c1_4, c1_5};
    const float krv[8] = {kr_0, kr_1, kr_0, kr_1, kr_4, kr_5, kr_4, kr_5};
    const int lane_p = (lane & 8) ? p1 : p0;
    const int tok_base_lane = lane_p * PT + (pc & 15);

    const unsigned lm_w[8] = {lm0.x, lm0.y, lm0.z, lm0.w, lm1.x, lm1.y, lm1.z, lm1.w};
    const unsigned qj_w[8] = {qj0.x, qj0.y, qj0.z, qj0.w, qj1.x, qj1.y, qj1.z, qj1.w};

    float pmax = -INFINITY;
    for (int g = 0; g < RG; g++) {
      const __half* qa = Qr + (g * 8 + arow) * QS;
      const __half* qja = Qj + (g * 8 + arow) * QS;
      float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float d2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const unsigned lw = lm_w[w];
        const unsigned qw = qj_w[w];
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
      const int rA = g * 8 + r0;
      const int rB = rA + 2;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int rr = (e & 2) ? rB : rA;
        const int tg = tok_base_lane + (e & 1) + (e & 4);
        if (rr < NR && lane_p < p_rec && tg < Lmax) {
          pmax = fmaxf(pmax, fmaf(d1[e], c1v[e], d2[e] * krv[e]));
        }
      }
    }

    // Separate warp-max over bit3==0 (p0, lanes 0..7,16..23) and bit3==1 (p1, lanes 8..15,24..31)!
    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 4));
    pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 16));
    if (lane == 0) page_scores[(size_t)bh * max_pages + p0] = pmax;
    if (lane == 8 && has_p1) page_scores[(size_t)bh * max_pages + p1] = pmax;
  }
}

// =================================================================================================
// Op 2B: k_ts_stage15_select_fetch - Parallel Top-K Threshold Select + GPU Hot-Page Lookup & PCIe Fetch
//   Grid: (Hkv, B), 256 threads/CTA. 100% zero-sync & CUDA-graph safe!
// =================================================================================================
__global__ void __launch_bounds__(256)
k_ts_stage15_select_fetch(
    const uint8_t* __restrict__ kv_base, int64_t blk_stride, int page,
    const int* __restrict__ table, int tstride,
    const int* __restrict__ lens,
    const float* __restrict__ page_scores,
    int* __restrict__ page_slot,     // [B * Hkv, max_pages] int32 output (-1 = cold bg, >=0 = GPU hot_k6v4 slot)
    int* __restrict__ miss_pages,    // [B * Hkv, max_pages] int32 scratch for misses
    const uint8_t* __restrict__ host_k6v4,
    uint8_t* __restrict__ hot_k6v4,
    int* __restrict__ hot_map,
    int* __restrict__ hot_owner,
    uint64_t* __restrict__ hot_sig,
    int* __restrict__ hot_ref,
    int* __restrict__ hot_cursors,
    int64_t* __restrict__ hot_stats, // optional [2]: [hits, misses]
    int max_pages, int Q, int sinks, int recent, float top_frac,
    int n_sink_slots, int n_rec_slots, int n_cold_slots) {
  __shared__ float s_red[8];
  __shared__ int s_cnt[8];
  __shared__ int s_tie_rem;
  __shared__ int s_miss_cnt;
  __shared__ int s_cur_slot;
  __shared__ int s_cur_sub;
  __shared__ int s_cur_need_copy;
  __shared__ uint64_t s_cur_sig;

  const int h = blockIdx.x, Hkv = gridDim.x;
  const int b = blockIdx.y;
  const int bh = b * Hkv + h;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  const int* lr = lens + (size_t)b * Q;
  int Lmax = 0;
  for (int i = 0; i < Q; i++) Lmax = max(Lmax, lr[i]);
  if (Lmax <= 0) return;
  const int n_pages = min(max_pages, (Lmax + PT - 1) / PT);
  const int p_sink = min(n_pages, sinks / PT);
  const int rec_start = max(0, Lmax - recent);
  const int p_rec = min(n_pages, max(p_sink, rec_start / PT));
  const int n_cand = max(0, p_rec - p_sink);

  const float* sc_row = page_scores + (size_t)bh * max_pages;
  int* ps_row = page_slot + (size_t)bh * max_pages;
  int* mp_row = miss_pages + (size_t)bh * max_pages;

  // 1. Find exact Top-K threshold over middle candidates [p_sink, p_rec) via 22-step parallel binary search
  float thr = INFINITY;
  int k_keep = 0;
  if (n_cand > 0) {
    k_keep = max(1, min(n_cand, (int)ceilf(top_frac * (float)n_cand)));
    // Cap k_keep at n_cold_slots - 4 so we never thrash within a single step!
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

  // Count strictly greater than thr so ties at thr get exact remaining budget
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

  // 2. Resolve GPU Hot-Page cache hits & collect misses across ALL selected pages (Sinks + Top-K Mid + Recent)
  const int cur_gen = max(1, atomicAdd(&hot_cursors[3], 0));
  const int* tb = table + (size_t)b * tstride;
  const int sub_per_blk = page >> 4;
  const int64_t k1_st = (int64_t)Hkv * 32;
  int local_hits = 0;

  // Helper: linearizable pin of hot_ref[cand] -> cur_gen (fails if cand is currently being evicted!)
  auto try_pin_hit = [&](int cand, int sub_id, uint64_t sig) -> bool {
    if (cand < 0) return false;
    int r = atomicAdd(&hot_ref[cand], 0);
    while (r >= 0 && r != cur_gen) {
      const int prev = atomicCAS(&hot_ref[cand], r, cur_gen);
      if (prev == r) break;
      r = prev;
    }
    if (r < 0) return false;
    __threadfence();
    return (hot_owner[cand] == sub_id) && (hot_sig[cand] == sig);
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
      const int pg = tb[tok0 / page];
      const int poff = tok0 % page;
      const int sub_id = pg * sub_per_blk + (poff >> 4);
      const uint8_t* k0_p = kv_base + (int64_t)pg * blk_stride + (int64_t)poff * k1_st + (int64_t)h * 32;
      const uint64_t sig = encode_sig(ldg64(k0_p));
      const int cand = atomicAdd(&hot_map[sub_id], 0);
      if (try_pin_hit(cand, sub_id, sig)) {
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

  // 3. Cooperative PCIe miss fetch: ALL 256 threads copy 5376 B (336 uint4s) per missed page!
  const int n_miss = s_miss_cnt;
  for (int m = 0; m < n_miss; m++) {
    const int p = mp_row[m];
    if (tid == 0) {
      const int tok0 = p * PT;
      const int pg = tb[tok0 / page];
      const int poff = tok0 % page;
      const int sub_id = pg * sub_per_blk + (poff >> 4);
      const uint8_t* k0_p = kv_base + (int64_t)pg * blk_stride + (int64_t)poff * k1_st + (int64_t)h * 32;
      const uint64_t sig = encode_sig(ldg64(k0_p));
      const int zone = (p < p_sink && n_sink_slots > 0) ? 0
                     : ((p >= p_rec && n_rec_slots > 0) ? 1 : 2);
      const int z_base = (zone == 0) ? 0 : ((zone == 1) ? n_sink_slots : (n_sink_slots + n_rec_slots));
      const int z_size = (zone == 0) ? n_sink_slots : ((zone == 1) ? n_rec_slots : n_cold_slots);

      int slot = -1;
      int need_copy = 0;
      if (z_size > 0) {
        int cur = atomicAdd(&hot_map[sub_id], 0);
        while (true) {
          if (try_pin_hit(cur, sub_id, sig)) {
            slot = cur;
            need_copy = 0;
            break;
          }
          if (cur == -2) {
            __nanosleep(64);
            cur = atomicAdd(&hot_map[sub_id], 0);
            continue;
          }
          // Try to lock sub_id (either -1 or stale cur >= 0)
          const int prev = atomicCAS(&hot_map[sub_id], cur, -2);
          if (prev == cur) {
            slot = alloc_hot_slot_single(sub_id, zone, z_base, z_size, cur_gen,
                                         hot_map, hot_owner, hot_sig, hot_ref, hot_cursors);
            if (slot < 0) {
              // Hot cache zone 100% pinned to current batch -> release lock & fall back to Tier-0 VRAM!
              atomicExch(&hot_map[sub_id], -1);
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
      s_cur_sub = sub_id;
      s_cur_sig = sig;
      s_cur_need_copy = need_copy;
    }
    __syncthreads();

    const int slot = s_cur_slot;
    if (s_cur_need_copy && slot >= 0) {
      const uint4* src = reinterpret_cast<const uint4*>(host_k6v4 + (int64_t)s_cur_sub * SUB_BYTES);
      uint4* dst = reinterpret_cast<uint4*>(hot_k6v4 + (int64_t)slot * SUB_BYTES);
      constexpr int N_U4 = SUB_BYTES / 16;  // 336 uint4s
      for (int i = tid; i < N_U4; i += 256) {
        dst[i] = src[i];
      }
      __syncthreads();
      if (tid == 0) {
        hot_sig[slot] = s_cur_sig;
        __threadfence();
        atomicExch(&hot_map[s_cur_sub], slot);
      }
    }
    if (tid == 0) {
      ps_row[p] = slot;
    }
    __syncthreads();
  }
}

// =================================================================================================
// Op 2C: k_ts_stage2_mq (+ k_comb_ts) - Split-KV HMMA.884 Hybrid Attention
//   Reads K6V4 from GPU hot_k6v4[slot] for selected pages & K_lm1+K_qjl1+V_2b from VRAM for cold pages!
// =================================================================================================
template <int NW, int RG, int NG>
struct TS_MQ {
  static constexpr int NT = 32 * NW * NG;
  static constexpr int D = HD / NW;           // 64 (NW=4) or 32 (NW=8)
  static constexpr int KU = D / 32;           // 2 (NW=4) or 1 (NW=8)
  static constexpr int DQ = D / 4;            // 16 or 8
  static constexpr int DH = D / 8;            // 8 or 4
  static constexpr int NB = D / 32;           // 2 or 1
  static constexpr int R = 8 * RG;
  static constexpr int RGW = (RG + NW - 1) / NW;
  static constexpr int XRG = (RG > 5 && NW == 8) ? 3 : RG;
  static constexpr bool MERGE = (NG > 1);

  static constexpr int Q_ = 0, QB = R * QS * 2;
  static constexpr int QJ_ = QB, QJB = R * QS * 2;   // Q_qjl in SMEM alongside Q_rot!
  static constexpr int XB = NW * XRG * 32 * 8 * 4;   // Single Xs reused across chunks & Pass 1/2!
  static constexpr int PB = R * PS * 2;
  static constexpr int AB = R * 4;
  static constexpr int KVB = 3 * TILE * 4;           // Kns[32] + Qns[32] + Vns[32]
  static constexpr int SETB = XB + PB + AB + KVB, SET_ = QJ_ + QJB;
  static constexpr int OB = R * HD * 4;
  static constexpr int ML_ = (SET_ + NG * SETB > OB ? SET_ + NG * SETB : OB), MLB = NG * R * 2 * 4;
  static constexpr int RS_ = ML_ + MLB, RSB = R * 2 * 4;
  static constexpr int TB_ = RS_ + RSB, TBB = TBS * 4;
  static constexpr int MAIN = TB_ + TBB + 16;
  static_assert(MAIN <= 96 * 1024, "TS_MQ SMEM exceeds Volta 96 KB limit");
};

template <int NG>
__device__ __forceinline__ void bar_set(int sg, int nthreads) {
  if constexpr (NG == 1) __syncthreads();
  else {
    if (sg == 0) asm volatile("bar.sync 1, %0;" ::"r"(nthreads) : "memory");
    else asm volatile("bar.sync 2, %0;" ::"r"(nthreads) : "memory");
  }
}

template <int NW, int RG, int NG>
__global__ void __launch_bounds__(32 * NW * NG)
k_ts_stage2_mq(
    const __half* __restrict__ q,
    const uint8_t* __restrict__ kv_base, int64_t blk_stride, int page,
    const uint8_t* __restrict__ hot_k6v4,
    const int* __restrict__ page_slot, int max_pages,
    const int* __restrict__ table, int tstride, int tw,
    const int* __restrict__ lens,
    const __half* __restrict__ qkv_gate, int64_t stride_qkv,
    __half* __restrict__ out, float* __restrict__ lse,
    float* __restrict__ po, float* __restrict__ pml,
    int Q, int S, int min_tiles, float sl2, float vsc_final,
    uint32_t seed_k, uint32_t seed_qjl, uint32_t seed_v) {
  using C = TS_MQ<NW, RG, NG>;
  constexpr int TS = NG;
  constexpr int NT = C::NT, D = C::D, KU = C::KU, DQ = C::DQ, DH = C::DH, NB = C::NB, RGW = C::RGW;
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, sg = warp / NW, wi = warp % NW;

  __half* Qs = reinterpret_cast<__half*>(sm + C::Q_);
  __half* Qjs = reinterpret_cast<__half*>(sm + C::QJ_);
  float* Xs = reinterpret_cast<float*>(sm + C::SET_ + sg * C::SETB);
  __half* Ps = reinterpret_cast<__half*>(sm + C::SET_ + sg * C::SETB + C::XB);
  float* As = reinterpret_cast<float*>(sm + C::SET_ + sg * C::SETB + C::XB + C::PB);
  float* Kns = reinterpret_cast<float*>(sm + C::SET_ + sg * C::SETB + C::XB + C::PB + C::AB);
  float* Qns = Kns + TILE;
  float* Vns = Qns + TILE;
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

  // Rotate Q once into Qs (H_256 D_K q) and Qjs (H_256 D_QJL Q_rot)
  const unsigned sbits_k = rademacher8_bits(seed_k, h, lane);
  const unsigned sbits_qjl = rademacher8_bits(seed_qjl, h, lane);
  const int n_warps = NT >> 5;
  for (int r = warp; r < C::R; r += n_warps) {
    if (r < NR) {
      const uint4 qv = *reinterpret_cast<const uint4*>(q + orow(r) * HD + lane * 8);
      const __half2* h2 = reinterpret_cast<const __half2*>(&qv);
      float qf[8];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 p = __half22float2(h2[e]);
        qf[2 * e] = p.x; qf[2 * e + 1] = p.y;
      }
      apply_signs8(qf, sbits_k);
      fwht256_warp<true>(qf, lane);
      __half2* dr = reinterpret_cast<__half2*>(Qs + r * QS + lane * 8);
      dr[0] = __floats2half2_rn(qf[0], qf[1]); dr[1] = __floats2half2_rn(qf[2], qf[3]);
      dr[2] = __floats2half2_rn(qf[4], qf[5]); dr[3] = __floats2half2_rn(qf[6], qf[7]);

      apply_signs8(qf, sbits_qjl);
      fwht256_warp<true>(qf, lane);
      __half2* dj = reinterpret_cast<__half2*>(Qjs + r * QS + lane * 8);
      dj[0] = __floats2half2_rn(qf[0], qf[1]); dj[1] = __floats2half2_rn(qf[2], qf[3]);
      dj[2] = __floats2half2_rn(qf[4], qf[5]); dj[3] = __floats2half2_rn(qf[6], qf[7]);
    } else {
      *reinterpret_cast<uint4*>(Qs + r * QS + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(Qjs + r * QS + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid < TBS) Ts[tid] = tbv;

  const unsigned lut6_mag_reg = (unsigned)C_LUT6_H16[lane];
  const unsigned lut4_mag_reg = (unsigned)C_LUT4_H16[lane & 7];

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
  const __half* qja = Qjs + arow * QS + dim0;

  const int* ps_row = page_slot + (size_t)bh * max_pages;
  const int64_t r1_off = (int64_t)page * Hkv * 32;    // K_qjl1
  const int64_t r2_off = (int64_t)page * Hkv * 64;    // V_2b
  const int64_t r3_off = (int64_t)page * Hkv * 128;   // meta
  const int64_t k1_st = (int64_t)Hkv * 32;
  const int64_t v2_st = (int64_t)Hkv * 64;
  const int64_t meta_st = (int64_t)Hkv * 16;

  uint4 kr_hi[KU];
  uint2 kr_lo[KU];
  unsigned kr_lm1[KU], kr_qjl[KU];
  float kn_reg = 0.f, qn_reg = 0.f, vn_reg = 0.f;
  int slot0 = -1, slot1 = -1;
  unsigned vr0[8];   // V4 (32b/16b) or V_2b (16b/8b)

  auto get_blk = [&](int pi) -> const uint8_t* {
    const int64_t pg = (pi < TBS) ? (int64_t)Ts[pi] : (int64_t)tb[pi];
    return kv_base + pg * blk_stride;
  };

  auto ldk = [&](int t) {
    const int p0 = 2 * t, p1 = p0 + 1;
    slot0 = (p0 < max_pages) ? ps_row[p0] : -1;
    slot1 = (p1 < max_pages && (p1 * PT) < Lmax) ? ps_row[p1] : -1;
    const int my_slot = (ktok < 16) ? slot0 : slot1;
    const int tok_in_sub = ktok & 15;
    if (my_slot >= 0) {
      const uint8_t* hsub = hot_k6v4 + (int64_t)my_slot * SUB_BYTES;
      const uint8_t* khi_p = hsub + (int64_t)tok_in_sub * 128 + (dim0 >> 1);
      const uint8_t* klo_p = hsub + 2048 + (int64_t)tok_in_sub * 64 + (dim0 >> 2);
#pragma unroll
      for (int i = 0; i < KU; i++) {
        kr_hi[i] = ldg16(khi_p + 16 * i);
        kr_lo[i] = ldg8(klo_p + 8 * i);
        kr_lm1[i] = 0u;
        kr_qjl[i] = 0u;
      }
    } else {
      const int tok_g = t * TILE + ktok;
      if (tok_g < Lmax) {
        const uint8_t* blk_p = get_blk(tok_g / page);
        const int poff = tok_g % page;
        const uint8_t* lm1_p = blk_p + (int64_t)poff * k1_st + (int64_t)h * 32 + (dim0 >> 3);
        const uint8_t* qjl_p = blk_p + r1_off + (int64_t)poff * k1_st + (int64_t)h * 32 + (dim0 >> 3);
#pragma unroll
        for (int i = 0; i < KU; i++) {
          kr_lm1[i] = ldg4(lm1_p + 4 * i);
          kr_qjl[i] = ldg4(qjl_p + 4 * i);
          kr_hi[i] = make_uint4(0u, 0u, 0u, 0u);
          kr_lo[i] = make_uint2(0u, 0u);
        }
      } else {
#pragma unroll
        for (int i = 0; i < KU; i++) {
          kr_lm1[i] = 0u; kr_qjl[i] = 0u;
          kr_hi[i] = make_uint4(0u, 0u, 0u, 0u);
          kr_lo[i] = make_uint2(0u, 0u);
        }
      }
    }
    if (wi == 0) {
      const int l_slot = (lane < 16) ? slot0 : slot1;
      const int tok_g = t * TILE + lane;
      if (tok_g >= Lmax) {
        kn_reg = 0.f; qn_reg = 0.f; vn_reg = 0.f;
      } else if (l_slot >= 0) {
        const uint8_t* mp = hot_k6v4 + (int64_t)l_slot * SUB_BYTES + 5120 + (int64_t)(lane & 15) * 16;
        kn_reg = __half2float(__ushort_as_half(ldg2(mp)));
        qn_reg = 0.f;
        vn_reg = __half2float(__ushort_as_half(ldg2(mp + 2)));
      } else {
        const uint8_t* blk_p = get_blk(tok_g / page);
        const int poff = tok_g % page;
        const uint8_t* mp = blk_p + r3_off + (int64_t)poff * meta_st + (int64_t)h * 16;
        kn_reg = C_LM1_F32 * __half2float(__ushort_as_half(ldg2(mp)));
        qn_reg = __half2float(__ushort_as_half(ldg2(mp + 2)));
        vn_reg = __half2float(__ushort_as_half(ldg2(mp + 4)));
      }
    }
  };

  auto ldv_half = [&](int half_idx, int tok_base, int sub_slot) {
    const int base_i = half_idx * 4;
    if (tok_base >= Lmax) {
#pragma unroll
      for (int i = 0; i < 4; i++) vr0[base_i + i] = 0u;
      return;
    }
    if (sub_slot >= 0) {
      const uint8_t* v4p = hot_k6v4 + (int64_t)sub_slot * SUB_BYTES + 3072 + (int64_t)l3 * 128 + (vdim >> 1);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        if constexpr (NB == 2) vr0[base_i + i] = ldg4(v4p + (int64_t)(4 * i) * 128);
        else vr0[base_i + i] = (unsigned)ldg2(v4p + (int64_t)(4 * i) * 128);
      }
    } else {
      const uint8_t* blk_p = get_blk(tok_base / page);
      const int poff = tok_base % page;
      const uint8_t* v2p = blk_p + r2_off + (int64_t)(poff + l3) * v2_st + (int64_t)h * 64 + (vdim >> 2);
#pragma unroll
      for (int i = 0; i < 4; i++) {
        if (tok_base + l3 + 4 * i < Lmax) {
          if constexpr (NB == 2) vr0[base_i + i] = (unsigned)ldg2(v2p + (int64_t)(4 * i) * v2_st);
          else vr0[base_i + i] = (unsigned)ldg1(v2p + (int64_t)(4 * i) * v2_st);
        } else {
          vr0[base_i + i] = 0u;
        }
      }
    }
  };

  auto ldv = [&](int t) {
    ldv_half(0, t * TILE, slot0);
    ldv_half(1, t * TILE + 16, slot1);
  };

  int t = t0 + sg;
  if (t < t1) { ldk(t); ldv(t); }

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
    const int cur_s0 = slot0, cur_s1 = slot1;
    const bool any_hot = (cur_s0 >= 0) || (cur_s1 >= 0);
    const bool any_cold = (cur_s0 < 0) || (cur_s1 < 0);
    const bool my_hot = (ktok < 16) ? (cur_s0 >= 0) : (cur_s1 >= 0);

    if (wi == 0) {
      Kns[lane] = kn_reg;
      Qns[lane] = qn_reg;
      Vns[lane] = vn_reg;
    }

    // ---- Pass 1 QK (K6 for hot lanes, K_lm1 for cold lanes, against Q_rot!) ----
    float sc[RG][8];
#pragma unroll
    for (int g = 0; g < RG; g++)
#pragma unroll
      for (int e = 0; e < 8; e++) sc[g][e] = 0.f;

#pragma unroll
    for (int i = 0; i < KU; i++) {
      const unsigned hw[4] = {kr_hi[i].x, kr_hi[i].y, kr_hi[i].z, kr_hi[i].w};
      const unsigned lw[2] = {kr_lo[i].x, kr_lo[i].y};
      const unsigned lm1_w = kr_lm1[i];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const unsigned hi_w = hw[j];
        const unsigned lo_16 = (j & 1) ? (lw[j >> 1] >> 16) : (lw[j >> 1] & 0xFFFFu);
        const unsigned lm1_b = (lm1_w >> (8 * j)) & 0xFFu;
        unsigned b0, b1;
        if (any_hot) {
          unsigned k6_0, k6_1;
          k6x4_to_h2(hi_w & 0xFFFFu, lo_16 & 0xFFu, lut6_mag_reg, k6_0, k6_1);
          unsigned l_0, l_1;
          sign4_to_h2(lm1_b & 0xFu, l_0, l_1);
          b0 = my_hot ? k6_0 : l_0;
          b1 = my_hot ? k6_1 : l_1;
        } else {
          sign4_to_h2(lm1_b & 0xFu, b0, b1);
        }
#pragma unroll
        for (int g = 0; g < RG; g++) {
          const uint2 a = *reinterpret_cast<const uint2*>(qa + g * 8 * QS + 32 * i + 8 * j);
          mma_rc(sc[g], a.x, a.y, b0, b1);
        }
        if (any_hot) {
          unsigned k6_0, k6_1;
          k6x4_to_h2(hi_w >> 16, lo_16 >> 8, lut6_mag_reg, k6_0, k6_1);
          unsigned l_0, l_1;
          sign4_to_h2(lm1_b >> 4, l_0, l_1);
          b0 = my_hot ? k6_0 : l_0;
          b1 = my_hot ? k6_1 : l_1;
        } else {
          sign4_to_h2(lm1_b >> 4, b0, b1);
        }
#pragma unroll
        for (int g = 0; g < RG; g++) {
          const uint2 a = *reinterpret_cast<const uint2*>(qa + g * 8 * QS + 32 * i + 8 * j + 4);
          mma_rc(sc[g], a.x, a.y, b0, b1);
        }
      }
    }

    // Reduce Pass 1 across NW warps via Xs (chunked by XRG for RG==6,NW==8 -> fits 80 KB SMEM, 0 spills!)
    float sv_all[RGW][8];
    constexpr int XRG = C::XRG;
#pragma unroll
    for (int g0 = 0; g0 < RG; g0 += XRG) {
      if (g0 > 0) bar_set<NG>(sg, 32 * NW);
#pragma unroll
      for (int dg = 0; dg < XRG; dg++) {
        const int g = g0 + dg;
        if (g < RG) {
          float* xw = Xs + ((wi * XRG + dg) * 32 + lane) * 8;
          *reinterpret_cast<float4*>(xw) = make_float4(sc[g][0], sc[g][1], sc[g][2], sc[g][3]);
          *reinterpret_cast<float4*>(xw + 4) = make_float4(sc[g][4], sc[g][5], sc[g][6], sc[g][7]);
        }
      }
      bar_set<NG>(sg, 32 * NW);
#pragma unroll
      for (int u = 0; u < RGW; u++) {
        const int g = wi + u * NW;
        if (g >= g0 && g < g0 + XRG && g < RG) {
          const int dg = g - g0;
          const float* x0 = Xs + (dg * 32 + lane) * 8;
          const float4 a = *reinterpret_cast<const float4*>(x0), c = *reinterpret_cast<const float4*>(x0 + 4);
          sv_all[u][0] = a.x; sv_all[u][1] = a.y; sv_all[u][2] = a.z; sv_all[u][3] = a.w;
          sv_all[u][4] = c.x; sv_all[u][5] = c.y; sv_all[u][6] = c.z; sv_all[u][7] = c.w;
#pragma unroll
          for (int w2 = 1; w2 < NW; w2++) {
            const float* x = Xs + ((w2 * XRG + dg) * 32 + lane) * 8;
            const float4 a2 = *reinterpret_cast<const float4*>(x), c2 = *reinterpret_cast<const float4*>(x + 4);
            sv_all[u][0] += a2.x; sv_all[u][1] += a2.y; sv_all[u][2] += a2.z; sv_all[u][3] += a2.w;
            sv_all[u][4] += c2.x; sv_all[u][5] += c2.y; sv_all[u][6] += c2.z; sv_all[u][7] += c2.w;
          }
        }
      }
    }

    // ---- Pass 2 QK (QJL residual on cold lanes only, reusing sc[RG][8] & Xs!) ----
    const int pc = 8 * qp + c0;
    const float kn0 = Kns[pc], kn1 = Kns[pc + 1], kn4 = Kns[pc + 4], kn5 = Kns[pc + 5];
    const float knv[8] = {kn0, kn1, kn0, kn1, kn4, kn5, kn4, kn5};
    if (any_cold) {
#pragma unroll
      for (int g = 0; g < RG; g++)
#pragma unroll
        for (int e = 0; e < 8; e++) sc[g][e] = 0.f;
#pragma unroll
      for (int i = 0; i < KU; i++) {
        const unsigned qjl_w = kr_qjl[i];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const unsigned qjl_b = (qjl_w >> (8 * j)) & 0xFFu;
          unsigned q0, q1;
          sign4_to_h2(qjl_b & 0xFu, q0, q1);
          if (my_hot) { q0 = 0u; q1 = 0u; }
#pragma unroll
          for (int g = 0; g < RG; g++) {
            const uint2 a = *reinterpret_cast<const uint2*>(qja + g * 8 * QS + 32 * i + 8 * j);
            mma_rc(sc[g], a.x, a.y, q0, q1);
          }
          sign4_to_h2(qjl_b >> 4, q0, q1);
          if (my_hot) { q0 = 0u; q1 = 0u; }
#pragma unroll
          for (int g = 0; g < RG; g++) {
            const uint2 a = *reinterpret_cast<const uint2*>(qja + g * 8 * QS + 32 * i + 8 * j + 4);
            mma_rc(sc[g], a.x, a.y, q0, q1);
          }
        }
      }
      if (more) ldk(tn);
      const float qn0 = Qns[pc], qn1 = Qns[pc + 1], qn4 = Qns[pc + 4], qn5 = Qns[pc + 5];
      const float qnv[8] = {qn0, qn1, qn0, qn1, qn4, qn5, qn4, qn5};
#pragma unroll
      for (int g0 = 0; g0 < RG; g0 += XRG) {
        bar_set<NG>(sg, 32 * NW);
#pragma unroll
        for (int dg = 0; dg < XRG; dg++) {
          const int g = g0 + dg;
          if (g < RG) {
            float* xw = Xs + ((wi * XRG + dg) * 32 + lane) * 8;
            *reinterpret_cast<float4*>(xw) = make_float4(sc[g][0], sc[g][1], sc[g][2], sc[g][3]);
            *reinterpret_cast<float4*>(xw + 4) = make_float4(sc[g][4], sc[g][5], sc[g][6], sc[g][7]);
          }
        }
        bar_set<NG>(sg, 32 * NW);
#pragma unroll
        for (int u = 0; u < RGW; u++) {
          const int g = wi + u * NW;
          if (g >= g0 && g < g0 + XRG && g < RG) {
            const int dg = g - g0;
            float sq[8];
            const float* x0 = Xs + (dg * 32 + lane) * 8;
            const float4 a = *reinterpret_cast<const float4*>(x0), c = *reinterpret_cast<const float4*>(x0 + 4);
            sq[0] = a.x; sq[1] = a.y; sq[2] = a.z; sq[3] = a.w; sq[4] = c.x; sq[5] = c.y; sq[6] = c.z; sq[7] = c.w;
#pragma unroll
            for (int w2 = 1; w2 < NW; w2++) {
              const float* x = Xs + ((w2 * XRG + dg) * 32 + lane) * 8;
              const float4 a2 = *reinterpret_cast<const float4*>(x), c2 = *reinterpret_cast<const float4*>(x + 4);
              sq[0] += a2.x; sq[1] += a2.y; sq[2] += a2.z; sq[3] += a2.w;
              sq[4] += c2.x; sq[5] += c2.y; sq[6] += c2.z; sq[7] += c2.w;
            }
#pragma unroll
            for (int e = 0; e < 8; e++) sv_all[u][e] = fmaf(sv_all[u][e], knv[e], sq[e] * qnv[e]);
          }
        }
      }
    } else {
      if (more) ldk(tn);
#pragma unroll
      for (int u = 0; u < RGW; u++) {
        if (wi + u * NW < RG) {
#pragma unroll
          for (int e = 0; e < 8; e++) sv_all[u][e] *= knv[e];
        }
      }
    }

    // ---- Softmax (folds Vns[tok] into Ps!) ----
#pragma unroll
    for (int u = 0; u < RGW; u++) {
      const int g = wi + u * NW;
      if (g < RG) {
        const int cb = tok0 + pc;
        float* sv = sv_all[u];
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int col = cb + (e & 1) + (e & 4);
          sv[e] = col < ((e & 2) ? lenB[u] : lenA[u]) ? (sv[e] * sl2) : -INFINITY;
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

    // ---- PV (per-half V4 from GPU hot_k6v4 or zero-shuffle V_2b from VRAM!) ----
#pragma unroll
    for (int g = 0; g < RG; g++) {
      const float a0 = As[g * 8 + r0], a2 = As[g * 8 + r0 + 2];
#pragma unroll
      for (int j = 0; j < NB; j++)
#pragma unroll
        for (int e = 0; e < 8; e++) o[g][j][e] *= (e & 2) ? a2 : a0;
    }
    auto pv_half = [&](int base_i, bool is_hot) {
      if (is_hot) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          uint2 a[RG];
#pragma unroll
          for (int g = 0; g < RG; g++) a[g] = *reinterpret_cast<const uint2*>(Ps + (g * 8 + arow) * PS + 4 * (base_i + i));
          const unsigned vw = vr0[base_i + i];
          unsigned b0, b1;
          v4x4_to_h2(vw & 0xFFFFu, lut4_mag_reg, b0, b1);
#pragma unroll
          for (int g = 0; g < RG; g++) mma_rr(o[g][0], a[g].x, a[g].y, b0, b1);
          if constexpr (NB == 2) {
            v4x4_to_h2(vw >> 16, lut4_mag_reg, b0, b1);
#pragma unroll
            for (int g = 0; g < RG; g++) mma_rr(o[g][1], a[g].x, a[g].y, b0, b1);
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) {
          uint2 a[RG];
#pragma unroll
          for (int g = 0; g < RG; g++) a[g] = *reinterpret_cast<const uint2*>(Ps + (g * 8 + arow) * PS + 4 * (base_i + i));
          const unsigned vw = vr0[base_i + i];
          unsigned b0, b1;
          v2x4_to_h2(vw & 0xFFu, b0, b1);
#pragma unroll
          for (int g = 0; g < RG; g++) mma_rr(o[g][0], a[g].x, a[g].y, b0, b1);
          if constexpr (NB == 2) {
            v2x4_to_h2(vw >> 8, b0, b1);
#pragma unroll
            for (int g = 0; g < RG; g++) mma_rr(o[g][1], a[g].x, a[g].y, b0, b1);
          }
        }
      }
    };
    pv_half(0, cur_s0 >= 0);
    pv_half(4, cur_s1 >= 0);
    if (more) ldv(tn);
  }

  // ---- Finalize per-set row sums & Epilogue (identical to k_k6v4_mq) ----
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
      const int tok = b * Q + row / NQ, h_q = row % NQ;
      const float* src = Os + row * HD + lane * 8;
      const float4 a = *reinterpret_cast<const float4*>(src), c = *reinterpret_cast<const float4*>(src + 4);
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
        const int tok = b * Q + row / NQ, h_q = row % NQ;
        const float* src = Os + row * HD + lane * 8;
        const float4 a = *reinterpret_cast<const float4*>(src), c = *reinterpret_cast<const float4*>(src + 4);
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

__global__ void __launch_bounds__(128)
k_comb_ts(const float* __restrict__ po, const float* __restrict__ pml, const int* __restrict__ lens,
          const __half* __restrict__ qkv_gate, int64_t stride_qkv,
          __half* __restrict__ out, float* __restrict__ lse,
          int Q, int S, int SG, int ts_mt, float vsc_final, uint32_t seed_v) {
  constexpr float LN2 = 0.6931471805599453f;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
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
  if (lse != nullptr && lane == 0) lse[orow_idx] = (Lt > 0.f) ? (Mz + log2f(Lt)) * LN2 : -INFINITY;
  const float inv_l = (Lt > 0.f) ? (vsc_final / Lt) : 0.f;
  const int tok = b * Q + row / NQ, h_q = row % NQ, col = lane * 8;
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
  fwht256_warp<false>(acc, lane);
  apply_signs8(acc, rademacher8_bits(seed_v, h, lane));
  __half2* d = reinterpret_cast<__half2*>(ob);
  d[0] = maybe_gate_h2(acc[0], acc[1], qkv_gate, stride_qkv, tok, h_q, col);
  d[1] = maybe_gate_h2(acc[2], acc[3], qkv_gate, stride_qkv, tok, h_q, col + 2);
  d[2] = maybe_gate_h2(acc[4], acc[5], qkv_gate, stride_qkv, tok, h_q, col + 4);
  d[3] = maybe_gate_h2(acc[6], acc[7], qkv_gate, stride_qkv, tok, h_q, col + 6);
}

// =================================================================================================
// Op 3: ts_qjl2_gather_dequant (Route B2 warm/chunked prefill -> reads K6V4 from hot_k6v4 or host_k6v4!)
// =================================================================================================
__global__ void __launch_bounds__(128)
k_ts_qjl2_gather_dequant(
    const uint8_t* __restrict__ kv_base, int64_t blk_stride, int page_size, int num_blocks,
    const uint8_t* __restrict__ host_k6v4,
    const uint8_t* __restrict__ hot_k6v4,
    const int* __restrict__ hot_map,
    const uint64_t* __restrict__ hot_sig,
    const int* __restrict__ block_table, int tb_stride, int max_blocks,
    const int* __restrict__ seq_lens, const int* __restrict__ cu_seq_lens,
    __half* __restrict__ out_k, __half* __restrict__ out_v,
    int B, int64_t total_kv, float k_scale, float v_scale, uint32_t seed_k, uint32_t seed_v) {
  const int64_t gtok = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (gtok >= total_kv || gtok >= (int64_t)cu_seq_lens[B]) return;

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
  const int sub_id = pg * (page_size >> 4) + (off >> 4);
  const int sub_off = off & 15;

  // Prefer Tier-1 GPU hot_k6v4 if sig-verified, else read directly from Tier-2 mapped host_k6v4!
  const uint8_t* sub_p = host_k6v4 + (int64_t)sub_id * SUB_BYTES;
  const int cand = hot_map[sub_id];
  if (cand >= 0) {
    const uint8_t* k0_p = kv_base + (int64_t)pg * blk_stride + (int64_t)(off & ~15) * 32;
    const uint64_t es = hot_sig[cand];
    if (es != 0ULL && es == encode_sig(ldg64(k0_p))) {
      sub_p = hot_k6v4 + (int64_t)cand * SUB_BYTES;
    }
  }

  const uint8_t* mp = sub_p + 5120 + (int64_t)sub_off * 16;
  const float k_rms = __half2float(__ushort_as_half(ldg2(mp))) * k_scale;
  const float v_rms = __half2float(__ushort_as_half(ldg2(mp + 2))) * v_scale;

  const uint32_t hi_w = ldg4(sub_p + (int64_t)sub_off * 128 + lane * 4);
  const uint32_t lo_h = (uint32_t)ldg2(sub_p + 2048 + (int64_t)sub_off * 64 + lane * 2);
  const float lut6_f = C_LUT6_F32[lane];
  float fk[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const unsigned h4 = (hi_w >> (4 * e)) & 0xFu;
    const unsigned l2 = (lo_h >> (2 * e)) & 3u;
    const float mag = __shfl_sync(0xffffffffu, lut6_f, ((h4 & 7u) << 2) | l2);
    fk[e] = ((h4 & 8u) ? -mag : mag) * k_rms;
  }
  fwht256_warp<true>(fk, lane);
  apply_signs8(fk, rademacher8_bits(seed_k, 0, lane));
  __half2* ok = reinterpret_cast<__half2*>(out_k + gtok * HD + lane * 8);
  ok[0] = __floats2half2_rn(fk[0], fk[1]); ok[1] = __floats2half2_rn(fk[2], fk[3]);
  ok[2] = __floats2half2_rn(fk[4], fk[5]); ok[3] = __floats2half2_rn(fk[6], fk[7]);

  const uint32_t vw = ldg4(sub_p + 3072 + (int64_t)sub_off * 128 + lane * 4);
  const float lut4_f = C_LUT4_F32[lane & 7];
  float fv[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const unsigned v4 = (vw >> (4 * e)) & 0xFu;
    const float mag = __shfl_sync(0xffffffffu, lut4_f, v4 & 7u);
    fv[e] = ((v4 & 8u) ? -mag : mag) * v_rms;
  }
  fwht256_warp<true>(fv, lane);
  apply_signs8(fv, rademacher8_bits(seed_v, 0, lane));
  __half2* ov = reinterpret_cast<__half2*>(out_v + gtok * HD + lane * 8);
  ov[0] = __floats2half2_rn(fv[0], fv[1]); ov[1] = __floats2half2_rn(fv[2], fv[3]);
  ov[2] = __floats2half2_rn(fv[4], fv[5]); ov[3] = __floats2half2_rn(fv[6], fv[7]);
}

__global__ void __launch_bounds__(192)
k_ts_gate_only(const __half* attn_tmp, const __half* __restrict__ qkv, int64_t stride_qkv, __half* out) {
  const int64_t n = (int64_t)blockIdx.x;
  const int h = threadIdx.x >> 5, lane = threadIdx.x & 31, off = lane * 8;
  const uint4 av = *reinterpret_cast<const uint4*>(attn_tmp + (n * NQ + h) * HD + off);
  const uint4 gv = ldg16(qkv + n * stride_qkv + h * 512 + 256 + off);
  const __half2* ah = reinterpret_cast<const __half2*>(&av);
  const __half2* gh = reinterpret_cast<const __half2*>(&gv);
  uint4 ov;
  __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; e++) {
    const float2 af = __half22float2(ah[e]), gf = __half22float2(gh[e]);
    oh[e] = __floats2half2_rn(af.x * sigm_f32(gf.x), af.y * sigm_f32(gf.y));
  }
  *reinterpret_cast<uint4*>(out + (n * NQ + h) * HD + off) = ov;
}

// ---- Capacity / split planning ----
constexpr int MAX_DEVS = 32;
struct DevCaps {
  std::once_flag once;
  int sms = 80;
  int cap[7] = {};
};
DevCaps g_caps[MAX_DEVS];

static inline int cfg_for_q(int Q) {
  if (Q == 1) return 0;
  if (Q == 2) return 1;
  if (Q == 3) return 2;
  if (Q <= 5) return 3;
  if (Q == 6) return 4;
  return 5;
}

template <int NW, int RG, int NG>
static int init_one_kernel(int sms) {
  auto f = k_ts_stage2_mq<NW, RG, NG>;
  constexpr int smem = TS_MQ<NW, RG, NG>::MAIN;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  int occ = 1;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, f, 32 * NW * NG, smem);
  return std::max(1, occ * sms);
}

static void ensure_init(int dev) {
  TORCH_CHECK(dev >= 0 && dev < MAX_DEVS, "attn_ts_qjl2_mq: invalid dev ", dev);
  std::call_once(g_caps[dev].once, [dev]() {
    int prev = 0; cudaGetDevice(&prev);
    if (prev != dev) cudaSetDevice(dev);
    int sms = 80;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    g_caps[dev].sms = sms;
    cudaFuncSetAttribute(k_ts_stage1_score, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    g_caps[dev].cap[0] = init_one_kernel<4, 1, 2>(sms);  // Q=1
    g_caps[dev].cap[1] = init_one_kernel<4, 2, 1>(sms);  // Q=2
    g_caps[dev].cap[2] = init_one_kernel<8, 3, 1>(sms);  // Q=3
    g_caps[dev].cap[3] = init_one_kernel<8, 4, 1>(sms);  // Q=4,5 (MTP4)
    g_caps[dev].cap[4] = init_one_kernel<8, 5, 1>(sms);  // Q=6 (DFly2-KV)
    g_caps[dev].cap[5] = init_one_kernel<8, 6, 1>(sms);  // Q=7,8 (0 spills!)
    if (prev != dev) cudaSetDevice(prev);
  });
}

static int plan_splits_dev(int dev, int64_t bh, int S, int Q) {
  ensure_init(dev);
  S = std::max(1, std::min(S, SMAX));
  if (S > 1 && bh > 0) {
    const int cap = g_caps[dev].cap[cfg_for_q(Q)];
    if (bh * S > cap) S = std::max<int64_t>(1, cap / bh);
  }
  return S;
}

template <int NW, int RG, int NG>
static void launch_ts_stage2(
    const __half* q_p, const uint8_t* kv_p, int64_t blk_stride, int page,
    const uint8_t* hot_p, const int* ps_p, int max_pages,
    const int* table, int tstride, int tw, const int* lens,
    const __half* gate_p, int64_t stride_qkv,
    __half* out_p, float* lse_p, float* po_p, float* pml_p,
    int B, int Hkv, int Q, int S, int min_tiles, float sl2, float vsc_final,
    uint32_t seed_k, uint32_t seed_qjl, uint32_t seed_v, cudaStream_t st) {
  constexpr int smem = TS_MQ<NW, RG, NG>::MAIN;
  dim3 grid(S, Hkv, B);
  k_ts_stage2_mq<NW, RG, NG><<<grid, 32 * NW * NG, smem, st>>>(
      q_p, kv_p, blk_stride, page, hot_p, ps_p, max_pages,
      table, tstride, tw, lens, gate_p, stride_qkv, out_p, lse_p, po_p, pml_p,
      Q, S, min_tiles, sl2, vsc_final, seed_k, seed_qjl, seed_v);
  if (S > 1) {
    const int NR = NQ * Q;
    dim3 cgrid((NR + 3) / 4, Hkv, B);
    k_comb_ts<<<cgrid, 128, 0, st>>>(
        po_p, pml_p, lens, gate_p, stride_qkv, out_p, lse_p, Q, S, S, NG * min_tiles, vsc_final, seed_v);
  }
}

static void check_ts_cache_pair(const torch::Tensor& k_cache, const torch::Tensor& v_cache,
                                const char* fn, int64_t& num_blocks, int64_t& page, int64_t& Hkv,
                                int64_t& blk_stride) {
  TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda(), fn, ": caches must be CUDA tensors");
  TORCH_CHECK(k_cache.dtype() == torch::kUInt8 && v_cache.dtype() == torch::kUInt8, fn, ": caches must be uint8");
  TORCH_CHECK(k_cache.dim() == 4 && v_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes(), fn, ": 4D mismatch");
  TORCH_CHECK(k_cache.size(3) == HALF_B && k_cache.stride(3) == 1 && v_cache.stride(3) == 1, fn,
              ": require head_size=72 (144 B/tok TS-QJL2) and dense stride 1");
  num_blocks = k_cache.size(0);
  page = k_cache.size(1);
  Hkv = k_cache.size(2);
  TORCH_CHECK(page > 0 && (page % TILE) == 0, fn, ": page size must be multiple of 32, got ", page);
  const int64_t half_slab = page * Hkv * HALF_B;
  TORCH_CHECK((Hkv == 1 || k_cache.stride(2) == HALF_B) && k_cache.stride(1) == Hkv * HALF_B &&
                  (Hkv == 1 || v_cache.stride(2) == HALF_B) && v_cache.stride(1) == Hkv * HALF_B,
              fn, ": inner KV layout must be contiguous [page, Hkv, 72]");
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

torch::Tensor alloc_mapped_pinned_u8(int64_t num_bytes, int64_t dev_idx) {
  TORCH_CHECK(num_bytes > 0, "alloc_mapped_pinned_u8: num_bytes must be > 0");
  int dev = (int)dev_idx;
  if (dev < 0) TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  const at::cuda::CUDAGuard guard(dev);
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  cudaError_t err = cudaHostAlloc(&host_ptr, (size_t)num_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  TORCH_CHECK(err == cudaSuccess, "alloc_mapped_pinned_u8: cudaHostAlloc failed (", cudaGetErrorString(err), ") for ", num_bytes, " B");
  err = cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0);
  if (err != cudaSuccess) {
    cudaFreeHost(host_ptr);
    TORCH_CHECK(false, "alloc_mapped_pinned_u8: cudaHostGetDevicePointer failed (", cudaGetErrorString(err), ")");
  }
  auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, (c10::DeviceIndex)dev);
  return torch::from_blob(dev_ptr, {num_bytes}, [host_ptr](void*) { cudaFreeHost(host_ptr); }, opts);
}

int64_t ts_qjl2_splits(int64_t bh, int64_t S, int64_t Q) {
  int dev = 0; TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  return (int64_t)plan_splits_dev(dev, bh, (int)S, (int)Q);
}

std::tuple<int64_t, int64_t> ts_qjl2_workspace(int64_t bh, int64_t S, int64_t Q) {
  const int64_t s = ts_qjl2_splits(bh, S, Q);
  if (s <= 1 || bh <= 0) return {0, 0};
  return {bh * s * NQ * Q * HD, bh * s * NQ * Q * 2};
}

void ts_qjl2_prep_write(
    torch::Tensor qkv, torch::Tensor positions,
    torch::Tensor q_norm_w1p, torch::Tensor k_norm_w1p, torch::Tensor cos_sin_cache,
    torch::Tensor slot_mapping, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor q_full,
    c10::optional<torch::Tensor> k_full_out, c10::optional<torch::Tensor> v_full_out,
    torch::Tensor host_k6v4, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_owner, torch::Tensor hot_sig,
    torch::Tensor hot_ref, torch::Tensor hot_cursors,
    c10::optional<torch::Tensor> token_seq_lens,
    int64_t sinks, int64_t recent, int64_t n_sink_slots, int64_t n_rec_slots,
    double eps, double k_scale, double v_scale, int64_t seed_k, int64_t seed_qjl, int64_t seed_v) {
  int64_t num_blocks = 0, page = 0, Hkv = 0, blk_stride = 0;
  check_ts_cache_pair(k_cache, v_cache, "ts_qjl2_prep_write", num_blocks, page, Hkv, blk_stride);
  TORCH_CHECK(Hkv == 1, "ts_qjl2_prep_write: requires Hkv == 1 (TP4 Qwen3.8)");
  const int64_t N = qkv.size(0);
  if (N == 0) return;

  int pos_planes = 1;
  int64_t pos_row_st = 0, pos_col_st = 0;
  if (positions.dim() == 1) {
    pos_col_st = positions.stride(0);
  } else {
    pos_planes = 3;
    pos_row_st = positions.stride(0);
    pos_col_st = positions.stride(1);
  }
  const bool pos64 = (positions.dtype() == torch::kLong);
  const bool slot64 = (slot_mapping.dtype() == torch::kLong);
  const bool write_kv = k_full_out.has_value() && k_full_out->defined() && k_full_out->numel() > 0 &&
                        v_full_out.has_value() && v_full_out->defined() && v_full_out->numel() > 0;
  const int64_t sinks_al = (sinks > 0) ? ((sinks + 15) & ~15LL) : 0;
  const int64_t recent_al = (recent > 0) ? ((recent + 15) & ~15LL) : 0;

  __half* kf_ptr = write_kv ? reinterpret_cast<__half*>(k_full_out->data_ptr<at::Half>()) : nullptr;
  __half* vf_ptr = write_kv ? reinterpret_cast<__half*>(v_full_out->data_ptr<at::Half>()) : nullptr;
  const int* tsl_ptr = (token_seq_lens.has_value() && token_seq_lens->defined() && token_seq_lens->numel() >= N)
                           ? token_seq_lens->data_ptr<int>()
                           : nullptr;

  const at::cuda::CUDAGuard guard(qkv.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const auto* qkv_p = reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>());
  const auto* cs_p = reinterpret_cast<const __half*>(cos_sin_cache.data_ptr<at::Half>());
  auto* qf_p = reinterpret_cast<__half*>(q_full.data_ptr<at::Half>());

#define DISPATCH_TS_PREP(S64, P64, WKV)                                                                                \
  k_ts_qjl2_prep_write<S64, P64, WKV><<<(unsigned)N, 256, 0, st>>>(                                                    \
      qkv_p, qkv.stride(0), positions.data_ptr(), pos_planes, pos_row_st, pos_col_st,                                  \
      q_norm_w1p.data_ptr<float>(), k_norm_w1p.data_ptr<float>(), cs_p, cos_sin_cache.size(0),                         \
      slot_mapping.data_ptr(), k_cache.data_ptr<uint8_t>(), blk_stride, qf_p, kf_ptr, vf_ptr,                          \
      host_k6v4.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),                                                     \
      hot_map.data_ptr<int>(), hot_owner.data_ptr<int>(),                                                              \
      reinterpret_cast<uint64_t*>(hot_sig.data_ptr<int64_t>()), hot_ref.data_ptr<int>(), hot_cursors.data_ptr<int>(),  \
      tsl_ptr, (int)sinks_al, (int)recent_al, (int)n_sink_slots, (int)n_rec_slots, (int)page, num_blocks * page,       \
      (float)eps, (float)(1.0 / k_scale), (float)(1.0 / v_scale),                                                      \
      (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v)

  if (write_kv) {
    if (slot64 && pos64) DISPATCH_TS_PREP(true, true, true);
    else if (slot64) DISPATCH_TS_PREP(true, false, true);
    else if (pos64) DISPATCH_TS_PREP(false, true, true);
    else DISPATCH_TS_PREP(false, false, true);
  } else {
    if (slot64 && pos64) DISPATCH_TS_PREP(true, true, false);
    else if (slot64) DISPATCH_TS_PREP(true, false, false);
    else if (pos64) DISPATCH_TS_PREP(false, true, false);
    else DISPATCH_TS_PREP(false, false, false);
  }
#undef DISPATCH_TS_PREP
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "ts_qjl2_prep_write: launch failed");
}

void attn_ts_qjl2_mq(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seq_lens,
    torch::Tensor out, torch::Tensor po, torch::Tensor pml,
    torch::Tensor page_scores, torch::Tensor page_slot, torch::Tensor miss_pages,
    torch::Tensor host_k6v4, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_owner, torch::Tensor hot_sig,
    torch::Tensor hot_ref, torch::Tensor hot_cursors,
    c10::optional<torch::Tensor> hot_stats,
    double scale, double k_scale, double v_scale,
    int64_t Q, int64_t S, int64_t min_tiles,
    int64_t sinks, int64_t recent, double top_frac,
    int64_t n_sink_slots, int64_t n_rec_slots, int64_t n_cold_slots,
    int64_t seed_k, int64_t seed_qjl, int64_t seed_v,
    c10::optional<torch::Tensor> qkv_gate = c10::nullopt,
    c10::optional<torch::Tensor> lse_out = c10::nullopt) {
  int64_t num_blocks = 0, page = 0, Hkv = 0, blk_stride = 0;
  check_ts_cache_pair(k_cache, v_cache, "attn_ts_qjl2_mq", num_blocks, page, Hkv, blk_stride);
  const int64_t B = block_table.size(0);
  if (B == 0) return;

  const __half* gate_ptr = nullptr;
  int64_t stride_qkv = 0;
  if (qkv_gate.has_value() && qkv_gate->defined() && qkv_gate->numel() > 0) {
    gate_ptr = reinterpret_cast<const __half*>(qkv_gate->data_ptr<at::Half>());
    stride_qkv = qkv_gate->stride(0);
  }
  float* lse_ptr = (lse_out.has_value() && lse_out->defined() && lse_out->numel() > 0) ? lse_out->data_ptr<float>() : nullptr;
  int64_t* stats_ptr = (hot_stats.has_value() && hot_stats->defined() && hot_stats->numel() >= 2) ? hot_stats->data_ptr<int64_t>() : nullptr;

  const at::cuda::CUDAGuard guard(q.device());
  int dev = q.device().index();
  if (dev < 0) cudaGetDevice(&dev);
  ensure_init(dev);
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();

  const int max_pages = (int)page_scores.size(1);
  const int sinks_al = (sinks > 0) ? (int)((sinks + 15) & ~15LL) : 0;
  const int recent_al = (recent > 0) ? (int)((recent + 15) & ~15LL) : 0;
  const auto* q_p = reinterpret_cast<const __half*>(q.data_ptr<at::Half>());
  const auto* kv_p = k_cache.data_ptr<uint8_t>();

  // 1. Stage-1 HMMA.884 GPU VRAM page scoring (K_lm1 + K_qjl1) + step gen bump
  const int S1 = std::max(1, std::min(64, (int)(320 / std::max<int64_t>(1, B * Hkv))));
  const int R_s1 = (((int)(NQ * Q) + 7) & ~7);
  const size_t s1_smem = (size_t)(2 * R_s1 * QS * sizeof(__half) + 256 * sizeof(float));
  k_ts_stage1_score<<<dim3(S1, (unsigned)Hkv, (unsigned)B), 128, s1_smem, st>>>(
      q_p, kv_p, blk_stride, (int)page, block_table.data_ptr<int>(), (int)block_table.stride(0),
      seq_lens.data_ptr<int>(), page_scores.data_ptr<float>(), max_pages,
      hot_cursors.data_ptr<int>(),
      (int)Q, sinks_al, recent_al, (float)(scale * k_scale), (uint32_t)seed_k, (uint32_t)seed_qjl);

  // 2. Stage-1.5 Top-K select + Tier-1 GPU hot-page lookup + Tier-2 mapped PCIe miss fetch
  k_ts_stage15_select_fetch<<<dim3((unsigned)Hkv, (unsigned)B), 256, 0, st>>>(
      kv_p, blk_stride, (int)page, block_table.data_ptr<int>(), (int)block_table.stride(0),
      seq_lens.data_ptr<int>(), page_scores.data_ptr<float>(),
      page_slot.data_ptr<int>(), miss_pages.data_ptr<int>(),
      host_k6v4.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),
      hot_map.data_ptr<int>(), hot_owner.data_ptr<int>(),
      reinterpret_cast<uint64_t*>(hot_sig.data_ptr<int64_t>()), hot_ref.data_ptr<int>(),
      hot_cursors.data_ptr<int>(), stats_ptr,
      max_pages, (int)Q, sinks_al, recent_al, (float)top_frac,
      (int)n_sink_slots, (int)n_rec_slots, (int)n_cold_slots);

  // 3. Stage-2 Hybrid Split-KV HMMA.884 attention (K6V4 on hot/selected, K_qjl2+V_2b on cold bg)
  const int S_eff = plan_splits_dev(dev, B * Hkv, (int)S, (int)Q);
  const float sl2 = (float)(scale * k_scale * LOG2E);
  const float vsc_final = (float)(v_scale * (double)INV_SQRT256);
  auto* out_p = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  float* po_p = (S_eff > 1) ? po.data_ptr<float>() : nullptr;
  float* pml_p = (S_eff > 1) ? pml.data_ptr<float>() : nullptr;

  switch (cfg_for_q((int)Q)) {
    case 0: launch_ts_stage2<4, 1, 2>(q_p, kv_p, blk_stride, (int)page, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(), max_pages, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v, st); break;
    case 1: launch_ts_stage2<4, 2, 1>(q_p, kv_p, blk_stride, (int)page, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(), max_pages, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v, st); break;
    case 2: launch_ts_stage2<8, 3, 1>(q_p, kv_p, blk_stride, (int)page, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(), max_pages, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v, st); break;
    case 3: launch_ts_stage2<8, 4, 1>(q_p, kv_p, blk_stride, (int)page, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(), max_pages, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v, st); break;
    case 4: launch_ts_stage2<8, 5, 1>(q_p, kv_p, blk_stride, (int)page, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(), max_pages, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v, st); break;
    default: launch_ts_stage2<8, 6, 1>(q_p, kv_p, blk_stride, (int)page, hot_k6v4.data_ptr<uint8_t>(), page_slot.data_ptr<int>(), max_pages, block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1), seq_lens.data_ptr<int>(), gate_ptr, stride_qkv, out_p, lse_ptr, po_p, pml_p, (int)B, (int)Hkv, (int)Q, S_eff, (int)min_tiles, sl2, vsc_final, (uint32_t)seed_k, (uint32_t)seed_qjl, (uint32_t)seed_v, st); break;
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "attn_ts_qjl2_mq: launch failed");
}

void ts_qjl2_gather_dequant(
    torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor host_k6v4, torch::Tensor hot_k6v4,
    torch::Tensor hot_map, torch::Tensor hot_sig,
    torch::Tensor block_table, torch::Tensor seq_lens, torch::Tensor cu_seq_lens,
    torch::Tensor out_k, torch::Tensor out_v,
    double k_scale, double v_scale, int64_t seed_k, int64_t seed_v) {
  int64_t num_blocks = 0, page = 0, Hkv = 0, blk_stride = 0;
  check_ts_cache_pair(k_cache, v_cache, "ts_qjl2_gather_dequant", num_blocks, page, Hkv, blk_stride);
  const int64_t B = block_table.size(0);
  const int64_t total_kv = out_k.size(0);
  if (B == 0 || total_kv == 0) return;

  const at::cuda::CUDAGuard guard(k_cache.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int grid = (int)((total_kv + 3) / 4);
  k_ts_qjl2_gather_dequant<<<grid, 128, 0, st>>>(
      k_cache.data_ptr<uint8_t>(), blk_stride, (int)page, (int)num_blocks,
      host_k6v4.data_ptr<uint8_t>(), hot_k6v4.data_ptr<uint8_t>(),
      hot_map.data_ptr<int>(), reinterpret_cast<const uint64_t*>(hot_sig.data_ptr<int64_t>()),
      block_table.data_ptr<int>(), (int)block_table.stride(0), (int)block_table.size(1),
      seq_lens.data_ptr<int>(), cu_seq_lens.data_ptr<int>(),
      reinterpret_cast<__half*>(out_k.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(out_v.data_ptr<at::Half>()),
      (int)B, total_kv, (float)k_scale, (float)v_scale, (uint32_t)seed_k, (uint32_t)seed_v);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "ts_qjl2_gather_dequant: launch failed");
}

void ts_qjl2_gate_only(torch::Tensor attn_tmp, torch::Tensor qkv, torch::Tensor out) {
  const int64_t N = qkv.size(0);
  if (N == 0) return;
  const at::cuda::CUDAGuard guard(qkv.device());
  const cudaStream_t st = at::cuda::getCurrentCUDAStream();
  k_ts_gate_only<<<(unsigned)N, 192, 0, st>>>(
      reinterpret_cast<const __half*>(attn_tmp.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(qkv.data_ptr<at::Half>()),
      qkv.stride(0),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "ts_qjl2_gate_only: launch failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &init, "Initialize TS-QJL2 kernel attributes and occupancy cache");
  m.def("alloc_mapped_pinned_u8", &alloc_mapped_pinned_u8, "Allocate zero-copy mapped pinned host RAM slab");
  m.def("ts_qjl2_splits", &ts_qjl2_splits, "Plan resident split count S");
  m.def("ts_qjl2_workspace", &ts_qjl2_workspace, "Required (po, pml) workspace floats");
  m.def("ts_qjl2_prep_write", &ts_qjl2_prep_write, "Fused Q/K norm + M-RoPE + Tier-0 VRAM index + Tier-1/2 K6V4 write");
  m.def("attn_ts_qjl2_mq", &attn_ts_qjl2_mq, "Volta sm_70 Tiered TS-QJL2(K6V4) Stage-1 + Hot-LRU + Stage-2 hybrid attention");
  m.def("ts_qjl2_gather_dequant", &ts_qjl2_gather_dequant, "Route B2 gather & dequant K6V4 from GPU hot cache or mapped host slab");
  m.def("ts_qjl2_gate_only", &ts_qjl2_gate_only, "Fused sigmoid output gate from qkv");
}
