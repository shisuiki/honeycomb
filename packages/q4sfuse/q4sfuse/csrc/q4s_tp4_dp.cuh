// SPDX-License-Identifier: Apache-2.0
// q4s_tp4_dp.cuh - 2-slot NaN-sentinel TP4 NVLink P2P DirectPush mailbox (Volta sm_70, CUDA-graph safe)
// for Q4S DFly2-KV (H = 2048, BLK = 8, M = 1..256).
//
// Shared header for producer GEMMs (q4s_dfly2_w4.cu, q4s_dfly2_ops.cu) and consumer receive+norm/combine
// kernels (q4s_tp4_dp.cu).
//
// Layout per rank: [2 slots][4 source ranks][DP_MAX_ELEMS fp16]
//   DP_H = 2048, DP_MAX_M = 256 -> DP_MAX_ELEMS = 524,288 fp16s (1,048,576 B = 1.0 MiB/rank/slot)
//   Total per rank: 2 * 4 * 1.0 MiB = 8.0 MiB/rank, cudaMalloc'd (immune to expandable_segments:True),
//   pre-filled with 0x7F7F sentinel on init.
//
// Race-freedom & CUDA-graph safety:
//   - Device-side monotonic uint64_t epoch (Tp4DpState { uint64_t epoch; uint32_t done; }) -> zero host
//     state across odd/even graph chains and varying M.
//   - Producer reads epoch (slot = epoch & 1), sanitizes 0x7F7F -> 0x7E00, and pushes uint4 (8 fp16s)
//     via st.volatile.global.v4.u32 to all 4 ranks' [slot][my_rank][elem_off] (remote peers first).
//   - Consumer reads same epoch, polls all 4 local [slot][r][elem_off] with ld.volatile.global.v4.u32
//     until no half equals 0x7F7F (5s %globaltimer trap guard), reduces in rank order 0..3 in FP32,
//     resets all 4 local [slot][r][elem_off] to 0x7F7F7F7F via st.volatile.global.v4.u32, syncs,
//     and the last arriving CTA updates epoch = ep + 1.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

namespace q4sdp {

constexpr int DP_NRANK = 4;
constexpr int DP_H = 2048;
constexpr int DP_MAX_M = 256;
constexpr size_t DP_MAX_ELEMS = (size_t)DP_MAX_M * DP_H;          // 524,288 halves
constexpr size_t DP_RANK_BYTES = DP_MAX_ELEMS * sizeof(__half);   // 1,048,576 B (1 MiB, 4 KiB aligned)
constexpr size_t DP_SLOT_BYTES = (size_t)DP_NRANK * DP_RANK_BYTES;
constexpr size_t DP_BUF_BYTES = 2 * DP_SLOT_BYTES;                // 8,388,608 B (8.0 MiB)
constexpr uint32_t DP_SENT16 = 0x7F7Fu;
constexpr uint32_t DP_SENT32 = 0x7F7F7F7Fu;
constexpr uint32_t DP_SANIT16 = 0x7E00u;
constexpr unsigned long long DP_TRAP_NS = 5000000000ull;          // 5 s deadlock guard

struct Tp4DpState {
  uint64_t epoch;
  uint32_t done;
};

struct Tp4DpArgs {
  uint64_t peers[DP_NRANK];
  uint64_t state;
  int rank;
};

__device__ __forceinline__ unsigned long long dp_gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ uint64_t dp_ld_epoch(uint64_t state_addr) {
  uint64_t v;
  const uint64_t* p = &reinterpret_cast<const Tp4DpState*>((uintptr_t)state_addr)->epoch;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void dp_advance_epoch_last_cta(uint64_t state_addr, uint64_t ep, uint32_t n_ctas) {
  Tp4DpState* st = reinterpret_cast<Tp4DpState*>((uintptr_t)state_addr);
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(&st->done), "r"(1u)
               : "memory");
  if (old == n_ctas - 1u) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(&st->done), "r"(0u) : "memory");
    asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(&st->epoch), "l"(ep + 1ull) : "memory");
  }
}

__device__ __forceinline__ uint32_t dp_sanitize_h2(uint32_t u) {
  if ((u & 0xFFFFu) == DP_SENT16) u = (u & 0xFFFF0000u) | DP_SANIT16;
  if ((u >> 16) == DP_SENT16) u = (u & 0x0000FFFFu) | (DP_SANIT16 << 16);
  return u;
}

__device__ __forceinline__ uint4 dp_sanitize_u4(uint4 v) {
  v.x = dp_sanitize_h2(v.x);
  v.y = dp_sanitize_h2(v.y);
  v.z = dp_sanitize_h2(v.z);
  v.w = dp_sanitize_h2(v.w);
  return v;
}

__device__ __forceinline__ bool dp_has_sent_h2(uint32_t u) {
  return ((u & 0xFFFFu) == DP_SENT16) || ((u >> 16) == DP_SENT16);
}

__device__ __forceinline__ bool dp_has_sent_u4(const uint4& v) {
  return dp_has_sent_h2(v.x) || dp_has_sent_h2(v.y) || dp_has_sent_h2(v.z) || dp_has_sent_h2(v.w);
}

__device__ __forceinline__ void dp_st_vol_v4(void* p, const uint4& v) {
  asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ uint4 dp_ld_vol_v4(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

// Push one 16-byte (8 fp16) vector at `elem_off_halves` (multiple of 8) to all 4 peers (remote first).
__device__ __forceinline__ void dp_push_u4(const Tp4DpArgs& dp, int slot, size_t elem_off_halves, uint4 v) {
  v = dp_sanitize_u4(v);
  const size_t byte_off = ((size_t)slot * DP_NRANK + (size_t)dp.rank) * DP_RANK_BYTES + elem_off_halves * 2;
#pragma unroll
  for (int i = 1; i <= DP_NRANK; i++) {
    const int d = (dp.rank + i) & (DP_NRANK - 1);
    dp_st_vol_v4(reinterpret_cast<char*>((uintptr_t)dp.peers[d]) + byte_off, v);
  }
}

// Poll all 4 source slots for `elem_off_halves` (multiple of 8), return in pvs[0..3], and reset to sentinel.
__device__ __forceinline__ void dp_poll_and_reset_u4(
    const Tp4DpArgs& dp, int slot, size_t elem_off_halves, uint4 (&pvs)[DP_NRANK]) {
  char* local = reinterpret_cast<char*>((uintptr_t)dp.peers[dp.rank]);
  const size_t base_off = (size_t)slot * DP_SLOT_BYTES + elem_off_halves * 2;
  bool empty = false;
#pragma unroll
  for (int r = 0; r < DP_NRANK; r++) {
    pvs[r] = dp_ld_vol_v4(local + base_off + (size_t)r * DP_RANK_BYTES);
    empty |= dp_has_sent_u4(pvs[r]);
  }
  if (empty) {
    const unsigned long long t0 = dp_gtime();
    do {
      if (dp_gtime() - t0 > DP_TRAP_NS) __trap();
      empty = false;
#pragma unroll
      for (int r = 0; r < DP_NRANK; r++) {
        pvs[r] = dp_ld_vol_v4(local + base_off + (size_t)r * DP_RANK_BYTES);
        empty |= dp_has_sent_u4(pvs[r]);
      }
    } while (empty);
  }
  const uint4 sent = make_uint4(DP_SENT32, DP_SENT32, DP_SENT32, DP_SENT32);
#pragma unroll
  for (int r = 0; r < DP_NRANK; r++) {
    dp_st_vol_v4(local + base_off + (size_t)r * DP_RANK_BYTES, sent);
  }
}

__device__ __forceinline__ void dp_unpack8(const uint4& u, float (&f)[8]) {
  const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 t = __half22float2(h[i]);
    f[2 * i] = t.x;
    f[2 * i + 1] = t.y;
  }
}

__device__ __forceinline__ uint4 dp_pack8(const float (&f)[8]) {
  uint4 u;
  __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) h[i] = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
  return u;
}

__device__ __forceinline__ void dp_sum4_f32(const uint4 (&pvs)[DP_NRANK], float (&acc)[8]) {
  dp_unpack8(pvs[0], acc);
#pragma unroll
  for (int r = 1; r < DP_NRANK; r++) {
    float b[8];
    dp_unpack8(pvs[r], b);
#pragma unroll
    for (int e = 0; e < 8; e++) acc[e] += b[e];
  }
}

}  // namespace q4sdp
