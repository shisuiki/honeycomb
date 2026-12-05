// SPDX-License-Identifier: Apache-2.0
// q4s_dfly2_w4.cu - Unified zero-spill Volta (sm_70) W4 (INT4-g32) GEMM/GEMV + Gated SiLU + DirectPush
// for Q4S DFly2-KV (H=2048, I_local=1536, I_hc_local=512, BLK=8, M=1..256 single-pass!).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

#include "q4s_tp4_dp.cuh"
#include "q4s_w4_g32_gemm.cuh"

namespace {
using namespace q4sw4;
using namespace q4sdp;

// EPI:
//   0 = plain row-major FP16 [M, N]
//   1 = row-major FP16 + bias matrix [M, N]
//   2 = gated silu(gate) * up -> row-major FP16 [M, N / 2] (paired 16-gate/16-up tile prepack)
//   3 = Sentinel DirectPush [M, 2048] straight to TP4 NVLink mailbox
template <int RB, int CB, int WK, int NCOL, int NROW, int MB, int EPI>
__global__ void __launch_bounds__(KP<RB, CB, WK, NCOL, NROW>::NTH, MB)
k_w4_gemm(
    const uint8_t* __restrict__ W,
    const __half* __restrict__ X,
    const __half* __restrict__ Bias,
    __half* __restrict__ Y,
    Tp4DpArgs dp,
    int M, int N, int K, int zero) {
  using P = KP<RB, CB, WK, NCOL, NROW>;
  constexpr int NCW = P::NCW, TC = 32 * CB;
  extern __shared__ __align__(16) uint8_t sm[];

  w4_tile_core<RB, CB, WK, NCOL, NROW>(W, X, M, N, K, zero, sm, [&](auto rv, auto ridx, int row0, int rows, unsigned xr) {
    if (xr == 0x9E3779B9u && zero == 1 && Y != nullptr) Y[0] = __float2half_rn(0.f);
    if constexpr (EPI == 3) {
      __shared__ int s_slot;
      if (threadIdx.x == 0) s_slot = (int)(dp_ld_epoch(dp.state) & 1ull);
      __syncthreads();
      const int sl = s_slot;
      for (int idx = threadIdx.x; idx < NCOL * rows * (TC / 8); idx += NCW * 32) {
        const int c = idx / (rows * (TC / 8)), rr = idx % (rows * (TC / 8));
        const int row = rr / (TC / 8), col = (rr % (TC / 8)) * 8;
        const int gcol = (blockIdx.x * NCOL + c) * TC + col;
        uint4 ov;
        __half2* oh = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int p = 0; p < 4; p++) {
          oh[p] = __floats2half2_rn(rv(ridx(c, row, col + 2 * p)), rv(ridx(c, row, col + 2 * p + 1)));
        }
        dp_push_u4(dp, sl, (size_t)(row0 + row) * N + gcol, ov);
      }
    } else if constexpr (EPI == 2) {
      // Paired 16-gate / 16-up tile prepack -> row-major silu(gate) * up [M, N/2]
      constexpr int TCO = TC / 2;
      const int NO = N / 2;
      for (int idx = threadIdx.x; idx < NCOL * rows * (TCO / 2); idx += NCW * 32) {
        const int c = idx / (rows * (TCO / 2)), rr = idx % (rows * (TCO / 2));
        const int row = rr / (TCO / 2), ocol = (rr % (TCO / 2)) * 2;
        const int gcol0 = (ocol >> 4) * 32 + (ocol & 15);
        const float g0 = rv(ridx(c, row, gcol0));
        const float u0 = rv(ridx(c, row, gcol0 + 16));
        const float g1 = rv(ridx(c, row, gcol0 + 1));
        const float u1 = rv(ridx(c, row, gcol0 + 17));
        const float y0 = (g0 / (1.f + __expf(-g0))) * u0;
        const float y1 = (g1 / (1.f + __expf(-g1))) * u1;
        const int out_col = (blockIdx.x * NCOL + c) * TCO + ocol;
        *reinterpret_cast<__half2*>(Y + (size_t)(row0 + row) * NO + out_col) = __floats2half2_rn(y0, y1);
      }
    } else {
      for (int idx = threadIdx.x; idx < NCOL * rows * (TC / 2); idx += NCW * 32) {
        const int c = idx / (rows * (TC / 2)), rr = idx % (rows * (TC / 2));
        const int row = rr / (TC / 2), col = (rr % (TC / 2)) * 2;
        const int gcol = (blockIdx.x * NCOL + c) * TC + col;
        float v0 = rv(ridx(c, row, col));
        float v1 = rv(ridx(c, row, col + 1));
        if constexpr (EPI == 1) {
          const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(Bias + (size_t)(row0 + row) * N + gcol));
          v0 += bf.x;
          v1 += bf.y;
        }
        *reinterpret_cast<__half2*>(Y + (size_t)(row0 + row) * N + gcol) = __floats2half2_rn(v0, v1);
      }
    }
  });
}

template <int RB, int CB, int WK, int NCOL, int NROW, int MB, int EPI>
void launch_w4(
    const uint8_t* W, const __half* X, const __half* Bias, __half* Y,
    const Tp4DpArgs& dp, int M, int N, int K, cudaStream_t st) {
  using P = KP<RB, CB, WK, NCOL, NROW>;
  auto fn = k_w4_gemm<RB, CB, WK, NCOL, NROW, MB, EPI>;
  static bool init = false;
  if (!init) {
    TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, P::SMEM) == cudaSuccess);
    TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess);
    int occ = 0;
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, P::NTH, P::SMEM) == cudaSuccess);
    const int pct = std::min(100, (int)((100LL * std::max(occ, 1) * P::SMEM + 98303) / 98304));
    TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct) == cudaSuccess);
    init = true;
  }
  const int gx = N / (32 * CB * NCOL);
  const int gy = (M + P::R8 - 1) / P::R8;
  fn<<<dim3(gx, gy), P::NTH, P::SMEM, st>>>(W, X, Bias, Y, dp, M, N, K, 0);
}

template <int EPI>
void dispatch_w4(
    const uint8_t* W, const __half* X, const __half* Bias, __half* Y,
    const Tp4DpArgs& dp, int M, int N, int K, cudaStream_t st) {
  if (M <= 8) {
    if (K <= 1536) {
      launch_w4<1, 1, 4, 1, 1, 4, EPI>(W, X, Bias, Y, dp, M, N, K, st);
    } else {
      launch_w4<1, 1, 8, 1, 1, 2, EPI>(W, X, Bias, Y, dp, M, N, K, st);
    }
  } else if (M <= 16) {
    if (K <= 1536) {
      launch_w4<2, 1, 4, 2, 1, 2, EPI>(W, X, Bias, Y, dp, M, N, K, st);
    } else {
      launch_w4<2, 1, 8, 2, 1, 1, EPI>(W, X, Bias, Y, dp, M, N, K, st);
    }
  } else if (M <= 32) {
    launch_w4<4, 1, 4, 2, 1, 2, EPI>(W, X, Bias, Y, dp, M, N, K, st);
  } else if (M <= 48) {
    launch_w4<6, 1, 4, 2, 1, 1, EPI>(W, X, Bias, Y, dp, M, N, K, st);
  } else {
    // M >= 49 (covers M=64 for B=8*BLK=8 in 1 y-tile, up to M=256 in 4 y-tiles in ONE launch!)
    launch_w4<4, 1, 3, 2, 2, 1, EPI>(W, X, Bias, Y, dp, M, N, K, st);
  }
}

}  // namespace

torch::Tensor prepack_w4(torch::Tensor w_fp16, bool gated) {
  TORCH_CHECK(w_fp16.is_cuda() && w_fp16.dtype() == torch::kHalf && w_fp16.dim() == 2 && w_fp16.is_contiguous());
  const int N_orig = (int)w_fp16.size(0);
  const int K = (int)w_fp16.size(1);
  TORCH_CHECK(K % 32 == 0, "q4s w4 prepack requires K % 32 == 0, got ", K);
  TORCH_CHECK(!gated || N_orig % 64 == 0, "q4s w4 gated prepack requires N % 64 == 0, got ", N_orig);
  const int N_pad = (N_orig + 63) & ~63;
  const at::cuda::CUDAGuard guard(w_fp16.device());
  auto out = torch::empty({(long long)(N_pad / 32) * (K / 32) * CHUNK}, w_fp16.options().dtype(torch::kUInt8));
  const long long total = (long long)(N_pad / 32) * (K / 32) * 32;
  k_prepack_fp16_w4<<<(unsigned)((total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(w_fp16.data_ptr<at::Half>()),
      out.data_ptr<uint8_t>(), N_orig, N_pad, K, gated ? 1 : 0);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return out;
}

void w4_linear(torch::Tensor x, torch::Tensor w_packed, torch::Tensor out, int64_t N_pad) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf && out.dim() == 2 && out.is_contiguous());
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)N_pad;
  if (M <= 0) return;
  TORCH_CHECK(out.size(0) == M && out.size(1) == N && N % 64 == 0 && K % 32 == 0);
  TORCH_CHECK(w_packed.numel() == (long long)(N / 32) * (K / 32) * CHUNK);
  const at::cuda::CUDAGuard guard(x.device());
  Tp4DpArgs dp = {{0, 0, 0, 0}, 0, 0};
  dispatch_w4<0>(w_packed.data_ptr<uint8_t>(),
                 reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
                 nullptr,
                 reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
                 dp, M, N, K, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void w4_linear_add(torch::Tensor x, torch::Tensor w_packed, torch::Tensor bias_mat, torch::Tensor out, int64_t N_pad) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(bias_mat.is_cuda() && bias_mat.dtype() == torch::kHalf && bias_mat.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf && out.dim() == 2 && out.is_contiguous());
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)N_pad;
  if (M <= 0) return;
  TORCH_CHECK(out.size(0) == M && out.size(1) == N && bias_mat.size(0) == M && bias_mat.size(1) == N);
  TORCH_CHECK(N % 64 == 0 && K % 32 == 0);
  TORCH_CHECK(w_packed.numel() == (long long)(N / 32) * (K / 32) * CHUNK);
  const at::cuda::CUDAGuard guard(x.device());
  Tp4DpArgs dp = {{0, 0, 0, 0}, 0, 0};
  dispatch_w4<1>(w_packed.data_ptr<uint8_t>(),
                 reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
                 reinterpret_cast<const __half*>(bias_mat.data_ptr<at::Half>()),
                 reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
                 dp, M, N, K, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void w4_linear_gated(torch::Tensor x, torch::Tensor w_packed, torch::Tensor out, int64_t N_pad) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kHalf && out.dim() == 2 && out.is_contiguous());
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)N_pad;
  if (M <= 0) return;
  TORCH_CHECK(out.size(0) == M && out.size(1) == N / 2 && N % 64 == 0 && K % 32 == 0);
  TORCH_CHECK(w_packed.numel() == (long long)(N / 32) * (K / 32) * CHUNK);
  const at::cuda::CUDAGuard guard(x.device());
  Tp4DpArgs dp = {{0, 0, 0, 0}, 0, 0};
  dispatch_w4<2>(w_packed.data_ptr<uint8_t>(),
                 reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
                 nullptr,
                 reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
                 dp, M, N, K, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void w4_linear_dp(
    torch::Tensor x, torch::Tensor w_packed, int64_t N_pad,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3, int64_t state_ptr, int64_t rank) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf && x.dim() == 2 && x.is_contiguous());
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)N_pad;
  if (M <= 0) return;
  TORCH_CHECK(M <= DP_MAX_M && N == DP_H && K % 32 == 0);
  TORCH_CHECK(w_packed.numel() == (long long)(N / 32) * (K / 32) * CHUNK);
  const at::cuda::CUDAGuard guard(x.device());
  Tp4DpArgs dp = {{(uint64_t)p0, (uint64_t)p1, (uint64_t)p2, (uint64_t)p3}, (uint64_t)state_ptr, (int)rank};
  dispatch_w4<3>(w_packed.data_ptr<uint8_t>(),
                 reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
                 nullptr, nullptr,
                 dp, M, N, K, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prepack_w4", &prepack_w4, py::arg("w_fp16"), py::arg("gated") = false);
  m.def("w4_linear", &w4_linear);
  m.def("w4_linear_add", &w4_linear_add);
  m.def("w4_linear_gated", &w4_linear_gated);
  m.def("w4_linear_dp", &w4_linear_dp);
}
