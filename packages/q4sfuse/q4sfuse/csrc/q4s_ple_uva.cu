// SPDX-License-Identifier: Apache-2.0
// Volta (sm_70) zero-spill UVA PLE gather & fast BF16->FP8-g32/Q8_0 quantization kernels
// for Qwen4-35B-A3B (Q4S, embedding_dim = 128).
//
// Supported pinned-host / device row formats (all 100% coalesced, 0 register spills):
//   mode = 0 (BF16):     256 B/row = 128 x uint16 IEEE-754 BF16 -> exact FP16
//   mode = 1 (FP8_G32):  136 B/row = [4 x fp16 scale (8B), 128 x uint8 OCP E4M3FN (128B)] -> FP16
//   mode = 2 (Q8_0):     136 B/row = 4 x [fp16 scale (2B), 32 x int8 (32B)] (exact GGUF Q8_0) -> FP16

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int kDim = 128;
constexpr int kFp8RowBytes = 136;  // 8B (4x half scales) + 128B (128x E4M3FN)
constexpr int kQ8RowBytes = 136;   // 4 x 34B (native GGUF Q8_0)
constexpr int kBf16RowBytes = 256; // 128 x 2B

// Exact OCP FP8 E4M3FN decode LUT (256 entries = 1024B in __constant__ memory).
// E4M3FN: 1 sign, 4 exp (bias 7), 3 mantissa; 0x7F/0xFF -> 0.0f (never emitted by quantizer).
__constant__ float kFp8E4M3FnLut[256] = {
    // 0x00..0x0F (e=0 subnormals: m*2^-9, e=1: (1+m/8)*2^-6)
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    // 0x10..0x1F (e=2, e=3)
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    // 0x20..0x2F (e=4, e=5)
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    // 0x30..0x3F (e=6, e=7)
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    // 0x40..0x4F (e=8, e=9)
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    // 0x50..0x5F (e=10, e=11)
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    // 0x60..0x6F (e=12, e=13)
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    // 0x70..0x7F (e=14, e=15; 0x7F is NaN -> 0.0f sentinel)
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    // 0x80..0x8F (negative)
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    // 0x90..0x9F
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    // 0xA0..0xAF
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    // 0xB0..0xBF
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    // 0xC0..0xCF
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    // 0xD0..0xDF
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    // 0xE0..0xEF
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    // 0xF0..0xFF
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f,
};

// Exact round-to-nearest-even FP32 -> OCP FP8 E4M3FN (saturated to +-448.0, never emits NaN).
__device__ __forceinline__ uint8_t float_to_fp8_e4m3fn_rne(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (!(ax > 0.0f)) {
        return sign;
    }
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    // Subnormal range: ax < 2^-6 = 0.015625f -> representable as m * 2^-9 (m in 0..8)
    if (ax < 0.015625f) {
        int m = __float2int_rn(ax * 512.0f);  // round-to-nearest-even
        // If m == 8, overflows smoothly into e=1, m=0 (0x08)!
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    // Normal range: 2^-6 <= ax < 448.0
    uint32_t abits = bits & 0x7FFFFFFFu;
    int exp_unbiased = static_cast<int>(abits >> 23) - 127;
    int e_fp8 = exp_unbiased + 7;  // in [1, 15]
    uint32_t mant23 = abits & 0x7FFFFFu;
    // Keep top 3 bits of mant23, round-to-nearest-even on remaining 20 bits.
    uint32_t top3 = mant23 >> 20;
    uint32_t rem = mant23 & 0xFFFFFu;
    uint32_t halfway = 0x80000u;
    if (rem > halfway || (rem == halfway && (top3 & 1u))) {
        top3 += 1u;
        if (top3 == 8u) {
            top3 = 0u;
            e_fp8 += 1;
        }
    }
    uint32_t mag = (static_cast<uint32_t>(e_fp8) << 3) | top3;
    if (mag > 0x7Eu) {
        mag = 0x7Eu;
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(mag));
}

template <typename IndexT>
__device__ __forceinline__ int64_t load_index(const IndexT* ids, int row) {
    return static_cast<int64_t>(ids[row]);
}

// ============================================================================
// Mode 0: BF16 (256 B/row) -> FP16 (4 warps/CTA = 4 rows/iter, 0 spills)
// Supports optional mask_ptr (skips out-of-shard PCIe reads -> writes 0) and
// persistent grid-stride SM-capped launches (e.g. 4..8 CTAs on aux UVA stream).
// ============================================================================
template <typename IndexT>
__global__ __launch_bounds__(128, 8) void ple_uva_gather_bf16_kernel(
    const uint8_t* __restrict__ table_ptr,
    const IndexT* __restrict__ ids,
    const uint8_t* __restrict__ mask_ptr,
    half* __restrict__ out,
    int num_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stride = static_cast<int>(gridDim.x) * 4;

    for (int row_idx = static_cast<int>(blockIdx.x) * 4 + warp; row_idx < num_rows; row_idx += stride) {
        uint2* dst = reinterpret_cast<uint2*>(out + static_cast<int64_t>(row_idx) * kDim);
        if (mask_ptr != nullptr && mask_ptr[row_idx] != 0u) {
            dst[lane] = make_uint2(0u, 0u);
            continue;
        }
        const int64_t local_id = load_index(ids, row_idx);
        // 256 bytes = 32 x uint2 (100% coalesced 256B load across warp)
        const uint2* src = reinterpret_cast<const uint2*>(table_ptr + local_id * kBf16RowBytes);
        const uint2 raw = src[lane];

        const float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        const float v1 = __uint_as_float((raw.x >> 16) << 16);
        const float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        const float v3 = __uint_as_float((raw.y >> 16) << 16);

        const half2 h01 = __floats2half2_rn(v0, v1);
        const half2 h23 = __floats2half2_rn(v2, v3);

        uint2 packed_out;
        packed_out.x = *reinterpret_cast<const uint32_t*>(&h01);
        packed_out.y = *reinterpret_cast<const uint32_t*>(&h23);
        dst[lane] = packed_out;
    }
}

// ============================================================================
// Mode 1: FP8_G32 (136 B/row: [4x fp16 scale (8B), 128x E4M3FN (128B)]) -> FP16
// 100% coalesced 8B + 128B UVA reads, 0 spills, mask skip + persistent SM cap!
// ============================================================================
template <typename IndexT>
__global__ __launch_bounds__(128, 8) void ple_uva_gather_fp8_g32_kernel(
    const uint8_t* __restrict__ table_ptr,
    const IndexT* __restrict__ ids,
    const uint8_t* __restrict__ mask_ptr,
    half* __restrict__ out,
    int num_rows) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 3;  // 0, 1, 2, 3 (each lane handles 4 contiguous elems inside group)
    const int stride = static_cast<int>(gridDim.x) * 4;

    for (int row_idx = static_cast<int>(blockIdx.x) * 4 + warp; row_idx < num_rows; row_idx += stride) {
        uint2* dst = reinterpret_cast<uint2*>(out + static_cast<int64_t>(row_idx) * kDim);
        if (mask_ptr != nullptr && mask_ptr[row_idx] != 0u) {
            dst[lane] = make_uint2(0u, 0u);
            continue;
        }
        const int64_t local_id = load_index(ids, row_idx);
        const uint8_t* row_ptr = table_ptr + local_id * kFp8RowBytes;

        // Every row starts on an 8-byte boundary (136 = 17 * 8).
        // Lane 0 loads all 4 half scales (8B) and broadcasts via warp shuffle.
        uint32_t sc_lo = 0u, sc_hi = 0u;
        if (lane == 0) {
            const uint2 sc2 = *reinterpret_cast<const uint2*>(row_ptr);
            sc_lo = sc2.x;
            sc_hi = sc2.y;
        }
        sc_lo = __shfl_sync(0xFFFFFFFFu, sc_lo, 0);
        sc_hi = __shfl_sync(0xFFFFFFFFu, sc_hi, 0);

        const uint32_t sc_pair = (grp < 2) ? sc_lo : sc_hi;
        const uint16_t sc_u16 = static_cast<uint16_t>((grp & 1) ? (sc_pair >> 16) : (sc_pair & 0xFFFFu));
        const float sc = __half2float(__ushort_as_half(sc_u16));

        // Coalesced 128-byte load of all 128 FP8 bytes across the 32 warp lanes (row_ptr + 8 is 8B aligned).
        const uint32_t q4 = reinterpret_cast<const uint32_t*>(row_ptr + 8)[lane];
        const float v0 = kFp8E4M3FnLut[q4 & 0xFFu] * sc;
        const float v1 = kFp8E4M3FnLut[(q4 >> 8) & 0xFFu] * sc;
        const float v2 = kFp8E4M3FnLut[(q4 >> 16) & 0xFFu] * sc;
        const float v3 = kFp8E4M3FnLut[(q4 >> 24) & 0xFFu] * sc;

        const half2 h01 = __floats2half2_rn(v0, v1);
        const half2 h23 = __floats2half2_rn(v2, v3);

        uint2 packed_out;
        packed_out.x = *reinterpret_cast<const uint32_t*>(&h01);
        packed_out.y = *reinterpret_cast<const uint32_t*>(&h23);
        dst[lane] = packed_out;
    }
}

// ============================================================================
// Mode 2: Native GGUF Q8_0 (136 B/row: 4 x [half d (2B), int8 qs[32] (32B)]) -> FP16
// Coalesced 128B + 8B UVA read into tiny 576B SMEM, bit-exact Q8_0 decode, 0 spills!
// ============================================================================
template <typename IndexT>
__global__ __launch_bounds__(128, 8) void ple_uva_gather_q8_0_kernel(
    const uint8_t* __restrict__ table_ptr,
    const IndexT* __restrict__ ids,
    const uint8_t* __restrict__ mask_ptr,
    half* __restrict__ out,
    int num_rows) {
    __shared__ uint32_t smem[4][36];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 3;          // 0..3
    const int off = (lane & 7) * 4;     // 0, 4, ..., 28
    const uint8_t* blk = reinterpret_cast<const uint8_t*>(smem[warp]) + grp * 34;
    const int stride = static_cast<int>(gridDim.x) * 4;

    for (int row_idx = static_cast<int>(blockIdx.x) * 4 + warp; row_idx < num_rows; row_idx += stride) {
        uint2* dst = reinterpret_cast<uint2*>(out + static_cast<int64_t>(row_idx) * kDim);
        if (mask_ptr != nullptr && mask_ptr[row_idx] != 0u) {
            dst[lane] = make_uint2(0u, 0u);
            continue;
        }
        const int64_t local_id = load_index(ids, row_idx);
        // 136 bytes = 34 x uint32_t; row_ptr is 8-byte aligned (136 = 17 * 8).
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(table_ptr + local_id * kQ8RowBytes);
        smem[warp][lane] = src_u32[lane];
        if (lane < 2) {
            smem[warp][32 + lane] = src_u32[32 + lane];
        }
        __syncwarp();

        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = __half2float(__ushort_as_half(d_bits));

        const float v0 = static_cast<float>(static_cast<int8_t>(blk[2 + off + 0])) * d;
        const float v1 = static_cast<float>(static_cast<int8_t>(blk[2 + off + 1])) * d;
        const float v2 = static_cast<float>(static_cast<int8_t>(blk[2 + off + 2])) * d;
        const float v3 = static_cast<float>(static_cast<int8_t>(blk[2 + off + 3])) * d;

        const half2 h01 = __floats2half2_rn(v0, v1);
        const half2 h23 = __floats2half2_rn(v2, v3);

        uint2 packed_out;
        packed_out.x = *reinterpret_cast<const uint32_t*>(&h01);
        packed_out.y = *reinterpret_cast<const uint32_t*>(&h23);
        dst[lane] = packed_out;
    }
}

// ============================================================================
// Fast GPU Quantizers: BF16 [R, 128] -> FP8_G32 [R, 136] or Q8_0 [R, 136]
// 1 CTA = 128 threads = 4 warps = 1 row (each warp quantizes 1 group of 32 elems).
// ============================================================================
__global__ __launch_bounds__(128, 8) void quantize_bf16_to_fp8_g32_kernel(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_u8,
    int64_t num_rows) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) return;
    const int grp = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;  // 0..31

    const uint16_t raw = src_bf16[row * kDim + threadIdx.x];
    const float v = __uint_as_float(static_cast<uint32_t>(raw) << 16);
    float amax = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    uint16_t sc_u16 = 0u;
    float inv_sc = 0.0f;
    if (amax > 0.0f) {
        half sc_h = __float2half(amax * (1.0f / 448.0f));
        sc_u16 = __half_as_ushort(sc_h);
        // Prevent subnormal underflow to exact zero when amax > 0.
        if ((sc_u16 & 0x7FFFu) == 0u) {
            sc_u16 = 0x0001u;
        }
        inv_sc = 1.0f / __half2float(__ushort_as_half(sc_u16));
    }

    uint8_t* out_row = dst_u8 + row * kFp8RowBytes;
    if (lane == 0) {
        reinterpret_cast<uint16_t*>(out_row)[grp] = sc_u16;
    }
    const uint8_t code = (amax > 0.0f) ? float_to_fp8_e4m3fn_rne(v * inv_sc) : 0u;
    out_row[8 + threadIdx.x] = code;
}

__global__ __launch_bounds__(128, 8) void quantize_bf16_to_q8_0_kernel(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_u8,
    int64_t num_rows) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) return;
    const int grp = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;  // 0..31

    const uint16_t raw = src_bf16[row * kDim + threadIdx.x];
    const float v = __uint_as_float(static_cast<uint32_t>(raw) << 16);
    float amax = fabsf(v);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }

    uint16_t d_u16 = 0u;
    float inv_d = 0.0f;
    if (amax > 0.0f) {
        half d_h = __float2half(amax * (1.0f / 127.0f));
        d_u16 = __half_as_ushort(d_h);
        if ((d_u16 & 0x7FFFu) == 0u) {
            d_u16 = 0x0001u;
        }
        inv_d = 1.0f / __half2float(__ushort_as_half(d_u16));
    }

    uint8_t* blk = dst_u8 + row * kQ8RowBytes + grp * 34;
    if (lane == 0) {
        blk[0] = static_cast<uint8_t>(d_u16 & 0xFFu);
        blk[1] = static_cast<uint8_t>(d_u16 >> 8);
    }
    int q = 0;
    if (amax > 0.0f) {
        q = __float2int_rn(fminf(fmaxf(v * inv_d, -127.0f), 127.0f));
    }
    blk[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
}

constexpr int kMaxOptInDynSmem = 53248;  // 52 KiB (> 96 KiB / 2 on sm_70 -> 1 CTA/SM exclusivity)

template <auto KernelFn>
inline void ensure_dyn_smem_optin(int smem_bytes) {
    if (smem_bytes <= 49152) return;
    static int s_configured = 0;
    if (s_configured < smem_bytes) {
        cudaError_t err = cudaFuncSetAttribute(
            KernelFn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        TORCH_CHECK(err == cudaSuccess, "q4s_ple_uva: cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
        s_configured = smem_bytes;
    }
}

template <typename IndexT>
void launch_gather_typed(
    int64_t weight_ptr_i64,
    const IndexT* ids_ptr,
    const uint8_t* mask_ptr,
    half* out_ptr,
    int num_rows,
    int mode,
    int max_ctas,
    int smem_bytes,
    cudaStream_t stream) {
    const uint8_t* table_ptr = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(weight_ptr_i64));
    int blocks = (num_rows + 3) / 4;
    if (max_ctas > 0 && blocks > max_ctas) {
        blocks = max_ctas;
    }
    const int dyn_smem = (smem_bytes > 0) ? (smem_bytes > kMaxOptInDynSmem ? kMaxOptInDynSmem : smem_bytes) : 0;
    if (mode == 0) {
        ensure_dyn_smem_optin<ple_uva_gather_bf16_kernel<IndexT>>(dyn_smem);
        ple_uva_gather_bf16_kernel<IndexT><<<blocks, 128, dyn_smem, stream>>>(
            table_ptr, ids_ptr, mask_ptr, out_ptr, num_rows);
    } else if (mode == 1) {
        ensure_dyn_smem_optin<ple_uva_gather_fp8_g32_kernel<IndexT>>(dyn_smem);
        ple_uva_gather_fp8_g32_kernel<IndexT><<<blocks, 128, dyn_smem, stream>>>(
            table_ptr, ids_ptr, mask_ptr, out_ptr, num_rows);
    } else if (mode == 2) {
        ensure_dyn_smem_optin<ple_uva_gather_q8_0_kernel<IndexT>>(dyn_smem);
        ple_uva_gather_q8_0_kernel<IndexT><<<blocks, 128, dyn_smem, stream>>>(
            table_ptr, ids_ptr, mask_ptr, out_ptr, num_rows);
    } else {
        TORCH_CHECK(false, "q4s_ple_uva_gather: unsupported mode=", mode, " (expected 0=bf16, 1=fp8_g32, 2=q8_0)");
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "q4s_ple_uva_gather: kernel launch failed");
}

void ple_uva_gather_ex(
    int64_t weight_ptr,
    torch::Tensor ids,
    torch::Tensor out,
    int64_t mode,
    c10::optional<torch::Tensor> mask_opt = c10::nullopt,
    int64_t max_ctas = 0,
    int64_t smem_bytes = 0) {
    TORCH_CHECK(ids.is_cuda() && out.is_cuda(), "ids and out must be CUDA tensors");
    TORCH_CHECK(ids.is_contiguous() && out.is_contiguous(), "ids and out must be contiguous");
    TORCH_CHECK(out.scalar_type() == torch::kFloat16, "out must be float16");
    const int64_t num_rows = ids.numel();
    if (num_rows == 0) return;
    TORCH_CHECK(out.numel() == num_rows * kDim, "out shape mismatch for embedding_dim=128");

    const uint8_t* mask_ptr = nullptr;
    if (mask_opt.has_value() && mask_opt->defined()) {
        TORCH_CHECK(mask_opt->is_cuda() && mask_opt->is_contiguous(), "mask must be contiguous CUDA tensor");
        TORCH_CHECK(mask_opt->numel() == num_rows, "mask numel must match ids numel");
        TORCH_CHECK(
            mask_opt->scalar_type() == torch::kBool || mask_opt->scalar_type() == torch::kUInt8,
            "mask must be bool or uint8");
        mask_ptr = reinterpret_cast<const uint8_t*>(mask_opt->data_ptr());
    }

    at::cuda::CUDAGuard guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());

    if (ids.scalar_type() == torch::kInt64) {
        launch_gather_typed<int64_t>(
            weight_ptr, ids.data_ptr<int64_t>(), mask_ptr, out_ptr,
            static_cast<int>(num_rows), static_cast<int>(mode),
            static_cast<int>(max_ctas), static_cast<int>(smem_bytes), stream);
    } else if (ids.scalar_type() == torch::kInt32) {
        launch_gather_typed<int32_t>(
            weight_ptr, ids.data_ptr<int32_t>(), mask_ptr, out_ptr,
            static_cast<int>(num_rows), static_cast<int>(mode),
            static_cast<int>(max_ctas), static_cast<int>(smem_bytes), stream);
    } else {
        TORCH_CHECK(false, "q4s_ple_uva_gather: ids must be int32 or int64");
    }
}

void ple_uva_gather(
    int64_t weight_ptr,
    torch::Tensor ids,
    torch::Tensor out,
    int64_t mode) {
    ple_uva_gather_ex(weight_ptr, ids, out, mode, c10::nullopt, 0, 0);
}

void quantize_bf16_to_fp8_g32(torch::Tensor src_i16, torch::Tensor dst_u8) {
    TORCH_CHECK(src_i16.is_cuda() && dst_u8.is_cuda(), "tensors must be on CUDA");
    TORCH_CHECK(src_i16.is_contiguous() && dst_u8.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(src_i16.dim() == 2 && src_i16.size(1) == kDim, "src must be [R, 128]");
    TORCH_CHECK(dst_u8.dim() == 2 && dst_u8.size(0) == src_i16.size(0) && dst_u8.size(1) == kFp8RowBytes,
                "dst must be [R, 136] uint8");
    const int64_t rows = src_i16.size(0);
    if (rows == 0) return;
    at::cuda::CUDAGuard guard(src_i16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    quantize_bf16_to_fp8_g32_kernel<<<static_cast<unsigned int>(rows), 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src_i16.data_ptr()),
        dst_u8.data_ptr<uint8_t>(),
        rows);
}

void quantize_bf16_to_q8_0(torch::Tensor src_i16, torch::Tensor dst_u8) {
    TORCH_CHECK(src_i16.is_cuda() && dst_u8.is_cuda(), "tensors must be on CUDA");
    TORCH_CHECK(src_i16.is_contiguous() && dst_u8.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(src_i16.dim() == 2 && src_i16.size(1) == kDim, "src must be [R, 128]");
    TORCH_CHECK(dst_u8.dim() == 2 && dst_u8.size(0) == src_i16.size(0) && dst_u8.size(1) == kQ8RowBytes,
                "dst must be [R, 136] uint8");
    const int64_t rows = src_i16.size(0);
    if (rows == 0) return;
    at::cuda::CUDAGuard guard(src_i16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    quantize_bf16_to_q8_0_kernel<<<static_cast<unsigned int>(rows), 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src_i16.data_ptr()),
        dst_u8.data_ptr<uint8_t>(),
        rows);
}

std::vector<int64_t> kernel_info() {
    cudaFuncAttributes a0{}, a1{}, a2{}, aq1{}, aq2{};
    cudaFuncGetAttributes(&a0, ple_uva_gather_bf16_kernel<int64_t>);
    cudaFuncGetAttributes(&a1, ple_uva_gather_fp8_g32_kernel<int64_t>);
    cudaFuncGetAttributes(&a2, ple_uva_gather_q8_0_kernel<int64_t>);
    cudaFuncGetAttributes(&aq1, quantize_bf16_to_fp8_g32_kernel);
    cudaFuncGetAttributes(&aq2, quantize_bf16_to_q8_0_kernel);
    return {
        a0.numRegs, static_cast<int64_t>(a0.localSizeBytes),
        a1.numRegs, static_cast<int64_t>(a1.localSizeBytes),
        a2.numRegs, static_cast<int64_t>(a2.localSizeBytes),
        aq1.numRegs, static_cast<int64_t>(aq1.localSizeBytes),
        aq2.numRegs, static_cast<int64_t>(aq2.localSizeBytes),
    };
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ple_uva_gather", &ple_uva_gather, "SM70 zero-spill UVA PLE gather (0=bf16, 1=fp8_g32, 2=q8_0)");
    m.def(
        "ple_uva_gather_ex",
        &ple_uva_gather_ex,
        "SM70 zero-spill UVA PLE gather with optional mask skip, persistent SM cap (max_ctas), and dynamic SMEM exclusivity",
        pybind11::arg("weight_ptr"),
        pybind11::arg("ids"),
        pybind11::arg("out"),
        pybind11::arg("mode"),
        pybind11::arg("mask") = c10::nullopt,
        pybind11::arg("max_ctas") = 0,
        pybind11::arg("smem_bytes") = 0);
    m.def("quantize_bf16_to_fp8_g32", &quantize_bf16_to_fp8_g32, "Quantize [R, 128] BF16 -> [R, 136] FP8-g32");
    m.def("quantize_bf16_to_q8_0", &quantize_bf16_to_q8_0, "Quantize [R, 128] BF16 -> [R, 136] GGUF Q8_0");
    m.def("kernel_info", &kernel_info, "Return (regs, localBytes) for all 5 PLE kernels");
}
