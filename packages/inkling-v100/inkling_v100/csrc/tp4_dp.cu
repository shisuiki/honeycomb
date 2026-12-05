// SPDX-License-Identifier: Apache-2.0
// tp4_dp.cu - TP4 DirectPush sentinel mailbox lifecycle + zero-spill consumer kernels for
// Inkling-2-Mini DFly2-KV V2 (H=2304, M=1..256, Volta sm_70, CUDA-graph safe).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "tp4_dp.cuh"

#define DP_CK(x) TORCH_CHECK((x) == cudaSuccess, #x " failed: ", cudaGetErrorString(cudaGetLastError()))

namespace {
using namespace inkdp;

constexpr int NV = DP_H / 8;                // 288 threads/CTA = 9 warps, 1 uint4 (8 halves)/thread
constexpr int NWARPS = NV / 32;             // 9 warps
constexpr int BLK = 8;
constexpr int PACK_EMB_STRIDE = 8 + DP_H;   // 2312 fp16s (16B aligned!)

Tp4DpArgs g_dp = {{0, 0, 0, 0}, 0, -1};
bool g_init = false;

__device__ __forceinline__ float dp_wsum(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float dp_bsum288(float v, float (&sm)[NWARPS]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  v = dp_wsum(v);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  float tot = 0.f;
  if (warp == 0) {
    tot = (lane < NWARPS) ? sm[lane] : 0.f;
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    if (lane == 0) sm[0] = tot;
  }
  __syncthreads();
  return sm[0];
}

// =================================================================================================
// 1. Consumer: DirectPush Receive + FP32 Residual Add + Standard RMSNorm (x * inv * w)
//    Grid: (M,), Block: 288 (9 warps). Supports M = 1..256 (in-place res_f32 safe!).
// =================================================================================================
__global__ void __launch_bounds__(NV, 4)
k_dp_recv_rmsnorm_res(
    Tp4DpArgs dp,
    float* __restrict__ res_f32,
    const __half* __restrict__ norm_w,
    __half* __restrict__ x_norm,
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

  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w) + tid);
  float4* rp = reinterpret_cast<float4*>(res_f32 + (size_t)row * DP_H + col);
  const float4 r0 = rp[0], r1 = rp[1];

  uint4 pvs[DP_NRANK];
  dp_poll_and_reset_u4(dp, slot, (size_t)row * DP_H + col, pvs);

  float acc[8];
  dp_sum4_f32(pvs, acc);
  acc[0] += r0.x; acc[1] += r0.y; acc[2] += r0.z; acc[3] += r0.w;
  acc[4] += r1.x; acc[5] += r1.y; acc[6] += r1.z; acc[7] += r1.w;

  rp[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  rp[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);

  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss = fmaf(acc[e], acc[e], ss);
  const float inv = rsqrtf(dp_bsum288(ss, sm) * (1.0f / (float)DP_H) + eps);

  float wf[8], ov[8];
  dp_unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = acc[e] * inv * wf[e];
  *reinterpret_cast<uint4*>(x_norm + (size_t)row * DP_H + col) = dp_pack8(ov);

  __syncthreads();
  if (tid == 0) dp_advance_epoch_last_cta(dp.state, ep, (uint32_t)M);
}

// =================================================================================================
// 2. Consumer: Stage A Receive eh_out + Gate Fuse + Mask Broadcast + L0 Input RMSNorm
//    Grid: (B * 8,), Block: 288. Only slot==0 CTAs (B CTAs) poll/reset mailbox & advance epoch!
// =================================================================================================
__global__ void __launch_bounds__(NV, 4)
k_dp_recv_stage_a_fuse_norm(
    Tp4DpArgs dp,
    const __half* __restrict__ e0,
    const __half* __restrict__ mtp_gate,
    const __half* __restrict__ mask_emb,
    const __half* __restrict__ ln0_w,
    float* __restrict__ res_f32,
    __half* __restrict__ x_norm,
    float eps,
    int B) {
  __shared__ uint64_t s_ep;
  __shared__ float sm[NWARPS];
  const int row = blockIdx.x;
  const int b = row / BLK;
  const int s = row - b * BLK;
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

    const uint4 ev = *reinterpret_cast<const uint4*>(e0 + (size_t)b * DP_H + col);
    const uint4 gv = __ldg(reinterpret_cast<const uint4*>(mtp_gate) + tid);

    uint4 pvs[DP_NRANK];
    dp_poll_and_reset_u4(dp, slot, (size_t)b * DP_H + col, pvs);
    float eh[8], ef[8], gf[8];
    dp_sum4_f32(pvs, eh);
    dp_unpack8(ev, ef);
    dp_unpack8(gv, gf);
#pragma unroll
    for (int e = 0; e < 8; e++) f[e] = fmaf(eh[e], gf[e], ef[e]);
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

  const float inv = rsqrtf(dp_bsum288(ss, sm) * (1.0f / (float)DP_H) + eps);
  float wf[8], ov[8];
  dp_unpack8(wv, wf);
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = f[e] * inv * wf[e];
  *reinterpret_cast<uint4*>(x_norm + (size_t)row * DP_H + col) = dp_pack8(ov);

  if (s == 0) {
    __syncthreads();
    if (tid == 0) dp_advance_epoch_last_cta(dp.state, ep, (uint32_t)B);
  }
}

// =================================================================================================
// 3. Consumer: Stage C Receive hc_out_proj + Add h_bb[b*8 + slot] -> h_corr[b]
//    Grid: (B,), Block: 288.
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
// 4. Consumer: Stage C 1x-Payload Receive Token (FP64 score) + Winner's Normalized Embedding
//    Grid: (B,), Block: 288.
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

  if (tid == 0) {
    uint4 hdrs[DP_NRANK];
    dp_poll_and_reset_u4(dp, sl, (size_t)b * PACK_EMB_STRIDE, hdrs);
    double best_v = -INFINITY;
    int64_t best_t = 0;
    int best_r = 0;
#pragma unroll
    for (int r = 0; r < DP_NRANK; r++) {
      const __half* p = reinterpret_cast<const __half*>(&hdrs[r]);
      const uint64_t bits =
          ((uint64_t)__half2int_rn(p[0]))
          | ((uint64_t)__half2int_rn(p[1]) << 11)
          | ((uint64_t)__half2int_rn(p[2]) << 22)
          | ((uint64_t)__half2int_rn(p[3]) << 33)
          | ((uint64_t)__half2int_rn(p[4]) << 44)
          | ((uint64_t)__half2int_rn(p[5]) << 55);
      const double v = __longlong_as_double((long long)bits);
      const int64_t t = ((int64_t)__half2int_rn(p[6])) | ((int64_t)__half2int_rn(p[7]) << 11);
      if (r == 0 || v > best_v || (v == best_v && t < best_t)) {
        best_v = v;
        best_t = t;
        best_r = r;
      }
    }
    draft_tokens[(size_t)b * draft_stride + step] = best_t;
    s_best_r = best_r;
  }

  uint4 pvs[DP_NRANK];
  dp_poll_and_reset_u4(dp, sl, (size_t)b * PACK_EMB_STRIDE + 8 + (size_t)tid * 8, pvs);
  __syncthreads();

  const int best_r = s_best_r;
  const uint4 win = (best_r == 0) ? pvs[0] : (best_r == 1) ? pvs[1] : (best_r == 2) ? pvs[2] : pvs[3];
  *reinterpret_cast<uint4*>(e_norm_out + (size_t)b * DP_H + (size_t)tid * 8) = win;

  if (tid == 0) dp_advance_epoch_last_cta(dp.state, ep, (uint32_t)B);
}

// =================================================================================================
// 5. Consumer: Final-Slot Token-Only Receive (16-byte header only, NO embedding payload!)
//    Grid: (B,), Block: 32 (only lane 0 polls header -> ultra-low latency!).
// =================================================================================================
__global__ void __launch_bounds__(32)
k_dp_recv_tok_only(
    Tp4DpArgs dp,
    int64_t* __restrict__ draft_tokens,
    int draft_stride,
    int step,
    int B) {
  const int b = blockIdx.x;
  if (threadIdx.x != 0) return;
  const uint64_t ep = dp_ld_epoch(dp.state);
  const int sl = (int)(ep & 1ull);
  uint4 hdrs[DP_NRANK];
  dp_poll_and_reset_u4(dp, sl, (size_t)b * 8, hdrs);
  double best_v = -INFINITY;
  int64_t best_t = 0;
#pragma unroll
  for (int r = 0; r < DP_NRANK; r++) {
    const __half* p = reinterpret_cast<const __half*>(&hdrs[r]);
    const uint64_t bits =
        ((uint64_t)__half2int_rn(p[0]))
        | ((uint64_t)__half2int_rn(p[1]) << 11)
        | ((uint64_t)__half2int_rn(p[2]) << 22)
        | ((uint64_t)__half2int_rn(p[3]) << 33)
        | ((uint64_t)__half2int_rn(p[4]) << 44)
        | ((uint64_t)__half2int_rn(p[5]) << 55);
    const double v = __longlong_as_double((long long)bits);
    const int64_t t = ((int64_t)__half2int_rn(p[6])) | ((int64_t)__half2int_rn(p[7]) << 11);
    if (r == 0 || v > best_v || (v == best_v && t < best_t)) {
      best_v = v;
      best_t = t;
    }
  }
  draft_tokens[(size_t)b * draft_stride + step] = best_t;
  dp_advance_epoch_last_cta(dp.state, ep, (uint32_t)B);
}

}  // namespace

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
  TORCH_CHECK(g_init, "ink_tp4_dp not initialized");
  return {
      (int64_t)g_dp.peers[0], (int64_t)g_dp.peers[1],
      (int64_t)g_dp.peers[2], (int64_t)g_dp.peers[3],
      (int64_t)g_dp.state, (int64_t)g_dp.rank,
  };
}

int64_t max_rows() { return DP_MAX_M; }
int64_t buf_bytes() { return (int64_t)DP_BUF_BYTES; }

void recv_rmsnorm_res(torch::Tensor res_f32, torch::Tensor norm_w, torch::Tensor x_norm, double eps) {
  TORCH_CHECK(g_init, "ink_tp4_dp not initialized");
  const int M = (int)res_f32.size(0);
  TORCH_CHECK(M >= 1 && M <= DP_MAX_M && res_f32.size(1) == DP_H && res_f32.is_contiguous());
  const at::cuda::CUDAGuard guard(res_f32.device());
  k_dp_recv_rmsnorm_res<<<M, NV, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_dp, res_f32.data_ptr<float>(),
      reinterpret_cast<const __half*>(norm_w.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(x_norm.data_ptr<at::Half>()),
      (float)eps, M);
  DP_CK(cudaGetLastError());
}

void recv_stage_a_fuse_norm(
    torch::Tensor e0, torch::Tensor mtp_gate, torch::Tensor mask_emb, torch::Tensor ln0_w,
    torch::Tensor res_f32, torch::Tensor x_norm, double eps) {
  TORCH_CHECK(g_init, "ink_tp4_dp not initialized");
  const int B = (int)e0.size(0);
  TORCH_CHECK(B >= 1 && B * BLK <= DP_MAX_M);
  const at::cuda::CUDAGuard guard(e0.device());
  k_dp_recv_stage_a_fuse_norm<<<B * BLK, NV, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_dp,
      reinterpret_cast<const __half*>(e0.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(mtp_gate.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(mask_emb.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(ln0_w.data_ptr<at::Half>()),
      res_f32.data_ptr<float>(),
      reinterpret_cast<__half*>(x_norm.data_ptr<at::Half>()),
      (float)eps, B);
  DP_CK(cudaGetLastError());
}

void recv_add_slot_residual(torch::Tensor h_bb, torch::Tensor h_corr, int64_t slot_idx) {
  TORCH_CHECK(g_init, "ink_tp4_dp not initialized");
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

void recv_unpack_tok_and_e(torch::Tensor draft_tokens, torch::Tensor e_norm_out, int64_t step) {
  TORCH_CHECK(g_init, "ink_tp4_dp not initialized");
  const int B = (int)e_norm_out.size(0);
  TORCH_CHECK(B >= 1 && B <= 32 && e_norm_out.size(1) == DP_H && e_norm_out.is_contiguous());
  const at::cuda::CUDAGuard guard(e_norm_out.device());
  k_dp_recv_unpack_tok_and_e<<<B, NV, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_dp, draft_tokens.data_ptr<int64_t>(),
      reinterpret_cast<__half*>(e_norm_out.data_ptr<at::Half>()),
      (int)draft_tokens.stride(0), (int)step, B);
  DP_CK(cudaGetLastError());
}

void recv_tok_only(torch::Tensor draft_tokens, int64_t B, int64_t step) {
  TORCH_CHECK(g_init, "ink_tp4_dp not initialized");
  TORCH_CHECK(B >= 1 && B <= 32);
  const at::cuda::CUDAGuard guard(draft_tokens.device());
  k_dp_recv_tok_only<<<(int)B, 32, 0, at::cuda::getCurrentCUDAStream()>>>(
      g_dp, draft_tokens.data_ptr<int64_t>(),
      (int)draft_tokens.stride(0), (int)step, (int)B);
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
  m.def("recv_rmsnorm_res", &recv_rmsnorm_res);
  m.def("recv_stage_a_fuse_norm", &recv_stage_a_fuse_norm);
  m.def("recv_add_slot_residual", &recv_add_slot_residual);
  m.def("recv_unpack_tok_and_e", &recv_unpack_tok_and_e);
  m.def("recv_tok_only", &recv_tok_only);
}
