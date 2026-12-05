// SPDX-License-Identifier: Apache-2.0
// q4s_tp4_dp.cu - TP4 DirectPush sentinel mailbox lifecycle + zero-spill consumer kernels for Q4S DFly2-KV
// (Stage A/B/C M=1..256, H=2048, BLK=8, Volta sm_70).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "q4s_tp4_dp.cuh"

#define DP_CK(x) TORCH_CHECK((x) == cudaSuccess, #x " failed: ", cudaGetErrorString(cudaGetLastError()))

namespace {
using namespace q4sdp;

constexpr int NV = DP_H / 8;                // 256 threads/CTA = 8 warps, 1 uint4 (8 halves)/thread
constexpr int NWARPS = NV / 32;             // 8 warps
constexpr int BLK = 8;                      // Q4S DFly2-KV block_size = 8 (gamma = 7)
constexpr int PACK_EMB_STRIDE = 8 + DP_H;   // 2056 fp16s (4112 B, 16B aligned)

Tp4DpArgs g_dp = {{0, 0, 0, 0}, 0, -1};
bool g_init = false;

__device__ __forceinline__ float dp_wsum(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float dp_bsum256(float v, float (&sm)[NWARPS]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = dp_wsum(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float tot = 0.f;
  if (warp == 0) {
    tot = (lane < NWARPS) ? sm[lane] : 0.f;
#pragma unroll
    for (int o = 4; o >= 1; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  return sm[0];
}

// =================================================================================================
// 1. Consumer: DirectPush Receive + Residual Add (FP16 or FP32) + Zero-Centered Gemma RMSNorm
//    Grid: (M,), Block: 256 (8 warps). Works for ALL M in 1..256!
// =================================================================================================
template <bool RES_FP16>
__global__ void __launch_bounds__(NV, 4)
k_dp_recv_gemma_rmsnorm_res(
    Tp4DpArgs dp,
    const void* __restrict__ res_in,
    float* __restrict__ res_out,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    float eps,
    int M) {
  __shared__ uint64_t s_ep;
  __shared__ float sm[NWARPS];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int col = tid * 8;

  if (tid == 0) s_ep = dp_ld_epoch(dp.state);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int slot = (int)(ep & 1ull);

  // Prefetch weight and residual while polling NVLink mailbox
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w) + tid);
  float rf[8];
  if constexpr (RES_FP16) {
    const uint4 rv = *reinterpret_cast<const uint4*>(
        reinterpret_cast<const __half*>(res_in) + (size_t)row * DP_H + col);
    dp_unpack8(rv, rf);
  } else {
    const float4* rp = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(res_in) + (size_t)row * DP_H + col);
    const float4 r0 = rp[0], r1 = rp[1];
    rf[0] = r0.x; rf[1] = r0.y; rf[2] = r0.z; rf[3] = r0.w;
    rf[4] = r1.x; rf[5] = r1.y; rf[6] = r1.z; rf[7] = r1.w;
  }

  uint4 pvs[DP_NRANK];
  dp_poll_and_reset_u4(dp, slot, (size_t)row * DP_H + col, pvs);

  float acc[8];
  dp_sum4_f32(pvs, acc);

  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    acc[e] += rf[e];
    ss = fmaf(acc[e], acc[e], ss);
  }

  float4* ro = reinterpret_cast<float4*>(res_out + (size_t)row * DP_H + col);
  ro[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  ro[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);

  const float inv = rsqrtf(dp_bsum256(ss, sm) * (1.0f / (float)DP_H) + eps);
  float wf[8], ov[8];
  dp_unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = acc[e] * inv * (1.0f + wf[e]);
  *reinterpret_cast<uint4*>(out + (size_t)row * DP_H + col) = dp_pack8(ov);

  __syncthreads();
  if (tid == 0) dp_advance_epoch_last_cta(dp.state, ep, (uint32_t)M);
}

// =================================================================================================
// 2. Consumer: Bare DirectPush Receive (AllReduce fallback safety net)
//    Grid: (M,), Block: 256.
// =================================================================================================
__global__ void __launch_bounds__(NV, 4)
k_dp_recv_ar(Tp4DpArgs dp, __half* __restrict__ out, int M) {
  __shared__ uint64_t s_ep;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int col = tid * 8;

  if (tid == 0) s_ep = dp_ld_epoch(dp.state);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int slot = (int)(ep & 1ull);

  uint4 pvs[DP_NRANK];
  dp_poll_and_reset_u4(dp, slot, (size_t)row * DP_H + col, pvs);
  float acc[8];
  dp_sum4_f32(pvs, acc);
  *reinterpret_cast<uint4*>(out + (size_t)row * DP_H + col) = dp_pack8(acc);

  __syncthreads();
  if (tid == 0) dp_advance_epoch_last_cta(dp.state, ep, (uint32_t)M);
}

// =================================================================================================
// 3. Consumer: DFly2 Stage A Receive eh_out + Gate/Residual Fuse + Mask Broadcast + LN0
//    Grid: (B * 8,), Block: 256. Only s == 0 CTAs (B CTAs) poll/reset mailbox & advance epoch!
//    Slot 0 = add_anchor_res * anchor_emb + eh_out * gate_w (FP16-rounded intermediate).
//    Slots 1..7 = mask_emb.
// =================================================================================================
__global__ void __launch_bounds__(NV, 4)
k_dp_recv_stage_a_fuse_norm(
    Tp4DpArgs dp,
    const __half* __restrict__ anchor_emb,
    const __half* __restrict__ gate_w,
    const __half* __restrict__ mask_emb,
    const __half* __restrict__ ln0_w,
    float* __restrict__ res_f32,
    __half* __restrict__ x_norm,
    float add_anchor_res,
    float eps,
    int B) {
  __shared__ uint64_t s_ep;
  __shared__ float sm[NWARPS];
  const int row = blockIdx.x;
  const int b = row / BLK;
  const int s = row % BLK;
  const int tid = threadIdx.x;
  const int col = tid * 8;

  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(ln0_w) + tid);
  float f[8];
  uint64_t ep = 0;

  if (s == 0) {
    if (tid == 0) s_ep = dp_ld_epoch(dp.state);
    __syncthreads();
    ep = s_ep;
    const int slot = (int)(ep & 1ull);

    const uint4 aev = *reinterpret_cast<const uint4*>(anchor_emb + (size_t)b * DP_H + col);
    const uint4 gwv = __ldg(reinterpret_cast<const uint4*>(gate_w) + tid);

    uint4 pvs[DP_NRANK];
    dp_poll_and_reset_u4(dp, slot, (size_t)b * DP_H + col, pvs);
    float eh[8], ae[8], gw[8];
    dp_sum4_f32(pvs, eh);
    dp_unpack8(aev, ae);
    dp_unpack8(gwv, gw);

    float raw[8];
#pragma unroll
    for (int e = 0; e < 8; e++) raw[e] = fmaf(eh[e], gw[e], add_anchor_res * ae[e]);
    const uint4 hv = dp_pack8(raw);
    dp_unpack8(hv, f);
  } else {
    const uint4 mkv = __ldg(reinterpret_cast<const uint4*>(mask_emb) + tid);
    dp_unpack8(mkv, f);
  }

  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(f[e], f[e], ss);

  float4* ro = reinterpret_cast<float4*>(res_f32 + (size_t)row * DP_H + col);
  ro[0] = make_float4(f[0], f[1], f[2], f[3]);
  ro[1] = make_float4(f[4], f[5], f[6], f[7]);

  const float inv = rsqrtf(dp_bsum256(ss, sm) * (1.0f / (float)DP_H) + eps);
  float wf[8], ov[8];
  dp_unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = f[e] * inv * (1.0f + wf[e]);
  *reinterpret_cast<uint4*>(x_norm + (size_t)row * DP_H + col) = dp_pack8(ov);

  if (s == 0) {
    __syncthreads();
    if (tid == 0) dp_advance_epoch_last_cta(dp.state, ep, (uint32_t)B);
  }
}

// =================================================================================================
// 4. Consumer: DFly2 Stage C Receive hc_out_proj + Add h_bb[b*8 + slot] -> h_corr[b]
//    Grid: (B,), Block: 256.
// =================================================================================================
__global__ void __launch_bounds__(NV, 4)
k_dp_recv_add_slot_residual(
    Tp4DpArgs dp,
    const __half* __restrict__ h_bb,
    __half* __restrict__ h_corr,
    int slot_idx,
    int B) {
  __shared__ uint64_t s_ep;
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int col = tid * 8;

  if (tid == 0) s_ep = dp_ld_epoch(dp.state);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int sl = (int)(ep & 1ull);

  const uint4 hv = *reinterpret_cast<const uint4*>(h_bb + (size_t)(b * BLK + slot_idx) * DP_H + col);
  uint4 pvs[DP_NRANK];
  dp_poll_and_reset_u4(dp, sl, (size_t)b * DP_H + col, pvs);

  float acc[8], hf[8];
  dp_sum4_f32(pvs, acc);
  dp_unpack8(hv, hf);
#pragma unroll
  for (int e = 0; e < 8; e++) acc[e] += hf[e];
  *reinterpret_cast<uint4*>(h_corr + (size_t)b * DP_H + col) = dp_pack8(acc);

  __syncthreads();
  if (tid == 0) dp_advance_epoch_last_cta(dp.state, ep, (uint32_t)B);
}

// =================================================================================================
// 5. Consumer: DFly2 Stage C 1x-Payload Receive Token + Winner's Normalized Embedding
//    Grid: (B,), Block: 256. Polls [B, 2056] (header at +0, e_norm at +8..2055), writes
//    draft_tokens[b, step] and e_norm_out[b, :], resets all 4 ranks' slots to sentinel.
// =================================================================================================
__global__ void __launch_bounds__(NV, 4)
k_dp_recv_unpack_tok_and_e(
    Tp4DpArgs dp,
    int64_t* __restrict__ draft_tokens,
    __half* __restrict__ e_norm_out,
    int draft_stride,
    int step,
    int B) {
  __shared__ uint64_t s_ep;
  __shared__ int s_best_r;
  const int b = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid == 0) s_ep = dp_ld_epoch(dp.state);
  __syncthreads();
  const uint64_t ep = s_ep;
  const int sl = (int)(ep & 1ull);

  // Thread 0 polls & resets the 16-byte header (offset b * 2056 + 0)
  if (tid == 0) {
    uint4 hdrs[DP_NRANK];
    dp_poll_and_reset_u4(dp, sl, (size_t)b * PACK_EMB_STRIDE, hdrs);
    float best_v = -INFINITY;
    int64_t best_t = 0;
    int best_r = 0;
#pragma unroll
    for (int r = 0; r < DP_NRANK; r++) {
      const __half* p = reinterpret_cast<const __half*>(&hdrs[r]);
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
    draft_tokens[(size_t)b * draft_stride + step] = best_t;
    s_best_r = best_r;
  }

  // All 256 threads poll & reset the 2048-half embedding payload in parallel with header
  uint4 pvs[DP_NRANK];
  dp_poll_and_reset_u4(dp, sl, (size_t)b * PACK_EMB_STRIDE + 8 + (size_t)tid * 8, pvs);
  __syncthreads();

  const int best_r = s_best_r;
  const uint4 win = (best_r == 0) ? pvs[0] : (best_r == 1) ? pvs[1] : (best_r == 2) ? pvs[2] : pvs[3];
  *reinterpret_cast<uint4*>(e_norm_out + (size_t)b * DP_H + (size_t)tid * 8) = win;

  if (tid == 0) dp_advance_epoch_last_cta(dp.state, ep, (uint32_t)B);
}

// =================================================================================================
// 6. Test helper: standalone producer push (for unit/parity testing)
// =================================================================================================
__global__ void __launch_bounds__(NV, 4)
k_dp_test_push(Tp4DpArgs dp, const __half* __restrict__ x) {
  __shared__ int s_slot;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid == 0) s_slot = (int)(dp_ld_epoch(dp.state) & 1ull);
  __syncthreads();
  const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)row * DP_H + (size_t)tid * 8);
  dp_push_u4(dp, s_slot, (size_t)row * DP_H + (size_t)tid * 8, v);
}

}  // namespace

// =================================================================================================
// Python / C++ API
// =================================================================================================
int64_t alloc_buf() {
  void* p = nullptr;
  DP_CK(cudaMalloc(&p, DP_BUF_BYTES));
  DP_CK(cudaMemset(p, 0x7F, DP_BUF_BYTES));
  return (int64_t)(uintptr_t)p;
}

py::bytes ipc_handle(int64_t ptr) {
  cudaIpcMemHandle_t h;
  DP_CK(cudaIpcGetMemHandle(&h, (void*)(uintptr_t)ptr));
  return py::bytes(reinterpret_cast<const char*>(&h), sizeof(h));
}

int64_t ipc_open(const std::string& raw) {
  TORCH_CHECK(raw.size() == sizeof(cudaIpcMemHandle_t), "bad IPC handle size");
  cudaIpcMemHandle_t h;
  std::memcpy(&h, raw.data(), sizeof(h));
  void* p = nullptr;
  DP_CK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess));
  return (int64_t)(uintptr_t)p;
}

std::vector<int64_t> init(std::vector<int64_t> ptrs, int64_t rank) {
  TORCH_CHECK(ptrs.size() == DP_NRANK && rank >= 0 && rank < DP_NRANK);
  for (int i = 0; i < DP_NRANK; i++) g_dp.peers[i] = (uint64_t)ptrs[i];
  g_dp.rank = (int)rank;
  if (!g_dp.state) {
    Tp4DpState* st = nullptr;
    DP_CK(cudaMalloc(&st, sizeof(Tp4DpState)));
    DP_CK(cudaMemset(st, 0, sizeof(Tp4DpState)));
    g_dp.state = (uint64_t)(uintptr_t)st;
  }
  g_init = true;
  return {
      (int64_t)g_dp.peers[0], (int64_t)g_dp.peers[1],
      (int64_t)g_dp.peers[2], (int64_t)g_dp.peers[3],
      (int64_t)g_dp.state, (int64_t)g_dp.rank,
  };
}

std::vector<int64_t> handles() {
  TORCH_CHECK(g_init, "q4s_tp4_dp not initialized");
  return {
      (int64_t)g_dp.peers[0], (int64_t)g_dp.peers[1],
      (int64_t)g_dp.peers[2], (int64_t)g_dp.peers[3],
      (int64_t)g_dp.state, (int64_t)g_dp.rank,
  };
}

int64_t max_rows() { return DP_MAX_M; }
int64_t buf_bytes() { return (int64_t)DP_BUF_BYTES; }

std::tuple<torch::Tensor, torch::Tensor> recv_gemma_rmsnorm_res(
    torch::Tensor residual, torch::Tensor weight, double eps,
    c10::optional<torch::Tensor> out_opt, c10::optional<torch::Tensor> res_out_opt) {
  TORCH_CHECK(g_init, "q4s_tp4_dp not initialized");
  const int M = (int)residual.size(0);
  TORCH_CHECK(M >= 1 && M <= DP_MAX_M && residual.size(1) == DP_H && residual.is_contiguous());
  TORCH_CHECK(weight.dtype() == torch::kHalf && weight.numel() == DP_H && weight.is_contiguous());
  const at::cuda::CUDAGuard guard(residual.device());
  auto st = at::cuda::getCurrentCUDAStream();

  torch::Tensor out = out_opt.has_value()
      ? *out_opt
      : torch::empty({M, DP_H}, residual.options().dtype(torch::kHalf));
  torch::Tensor res_out = res_out_opt.has_value()
      ? *res_out_opt
      : torch::empty({M, DP_H}, residual.options().dtype(torch::kFloat));

  if (residual.dtype() == torch::kHalf) {
    k_dp_recv_gemma_rmsnorm_res<true><<<M, NV, 0, st>>>(
        g_dp, residual.data_ptr(), res_out.data_ptr<float>(),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), (float)eps, M);
  } else {
    TORCH_CHECK(residual.dtype() == torch::kFloat);
    k_dp_recv_gemma_rmsnorm_res<false><<<M, NV, 0, st>>>(
        g_dp, residual.data_ptr(), res_out.data_ptr<float>(),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()), (float)eps, M);
  }
  DP_CK(cudaGetLastError());
  return {out, res_out};
}

torch::Tensor recv_ar(torch::Tensor out) {
  TORCH_CHECK(g_init, "q4s_tp4_dp not initialized");
  const int M = (int)out.size(0);
  TORCH_CHECK(M >= 1 && M <= DP_MAX_M && out.size(1) == DP_H && out.dtype() == torch::kHalf && out.is_contiguous());
  const at::cuda::CUDAGuard guard(out.device());
  k_dp_recv_ar<<<M, NV, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_dp, reinterpret_cast<__half*>(out.data_ptr<at::Half>()), M);
  DP_CK(cudaGetLastError());
  return out;
}

void recv_stage_a_fuse_norm(
    torch::Tensor anchor_emb, torch::Tensor gate_w, torch::Tensor mask_emb, torch::Tensor ln0_w,
    torch::Tensor res_f32, torch::Tensor x_norm, double add_anchor_res, double eps) {
  TORCH_CHECK(g_init, "q4s_tp4_dp not initialized");
  const int B = (int)anchor_emb.size(0);
  TORCH_CHECK(B >= 1 && B * BLK <= DP_MAX_M);
  const at::cuda::CUDAGuard guard(anchor_emb.device());
  k_dp_recv_stage_a_fuse_norm<<<B * BLK, NV, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_dp,
      reinterpret_cast<const __half*>(anchor_emb.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(gate_w.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(mask_emb.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(ln0_w.data_ptr<at::Half>()),
      res_f32.data_ptr<float>(),
      reinterpret_cast<__half*>(x_norm.data_ptr<at::Half>()),
      (float)add_anchor_res, (float)eps, B);
  DP_CK(cudaGetLastError());
}

void recv_add_slot_residual(
    torch::Tensor h_bb, torch::Tensor h_corr, int64_t slot_idx) {
  TORCH_CHECK(g_init, "q4s_tp4_dp not initialized");
  const int B = (int)h_corr.size(0);
  TORCH_CHECK(B >= 1 && B <= DP_MAX_M);
  const at::cuda::CUDAGuard guard(h_corr.device());
  k_dp_recv_add_slot_residual<<<B, NV, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_dp,
      reinterpret_cast<const __half*>(h_bb.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(h_corr.data_ptr<at::Half>()),
      (int)slot_idx, B);
  DP_CK(cudaGetLastError());
}

void recv_unpack_tok_and_e(
    torch::Tensor draft_tokens, torch::Tensor e_norm_out, int64_t step) {
  TORCH_CHECK(g_init, "q4s_tp4_dp not initialized");
  const int B = (int)e_norm_out.size(0);
  TORCH_CHECK(B >= 1 && B <= 64 && e_norm_out.size(1) == DP_H && e_norm_out.is_contiguous());
  TORCH_CHECK(draft_tokens.dtype() == torch::kInt64 && draft_tokens.stride(1) == 1);
  const at::cuda::CUDAGuard guard(e_norm_out.device());
  k_dp_recv_unpack_tok_and_e<<<B, NV, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_dp,
      draft_tokens.data_ptr<int64_t>(),
      reinterpret_cast<__half*>(e_norm_out.data_ptr<at::Half>()),
      (int)draft_tokens.stride(0), (int)step, B);
  DP_CK(cudaGetLastError());
}

void test_push(torch::Tensor x) {
  TORCH_CHECK(g_init, "q4s_tp4_dp not initialized");
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 1 && M <= DP_MAX_M && x.size(1) == DP_H && x.dtype() == torch::kHalf && x.is_contiguous());
  const at::cuda::CUDAGuard guard(x.device());
  k_dp_test_push<<<M, NV, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_dp, reinterpret_cast<const __half*>(x.data_ptr<at::Half>()));
  DP_CK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_buf", &alloc_buf);
  m.def("ipc_handle", &ipc_handle);
  m.def("ipc_open", &ipc_open);
  m.def("init", &init);
  m.def("handles", &handles);
  m.def("max_rows", &max_rows);
  m.def("buf_bytes", &buf_bytes);
  m.def("recv_gemma_rmsnorm_res", &recv_gemma_rmsnorm_res,
        py::arg("residual"), py::arg("weight"), py::arg("eps"),
        py::arg("out") = py::none(), py::arg("res_out") = py::none());
  m.def("recv_ar", &recv_ar);
  m.def("recv_stage_a_fuse_norm", &recv_stage_a_fuse_norm);
  m.def("recv_add_slot_residual", &recv_add_slot_residual);
  m.def("recv_unpack_tok_and_e", &recv_unpack_tok_and_e);
  m.def("test_push", &test_push);
}
