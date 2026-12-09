# SPDX-License-Identifier: Apache-2.0
"""q4sfuse.dfly2 - Q4S DFly2-KV block-diffusion + AttentiveCorrection drafter runtime (TP4, Volta sm_70).

Targets `Qwen4-35B-A3B-NVFP4` (`qwen4_moe` -> `qwen4_exp`) on 4x Tesla V100-SXM2-16GB (`1Cat-vLLM v1.5.5b`).
Activated when `Q4S_DFLY2_CKPT=<dir or model.safetensors>` (or `Q4S_DFLY2_SYNTHETIC_TEST=1`) is set
alongside `--speculative-config '{"method":"mtp","num_speculative_tokens":7}'` (zero impact otherwise).

Architecture (`Q4S DFly2-KV`, ~319-323M params, `block_size = 8 / gamma = 7`):
  - **0 bytes of draft KV cache, 0 extra indexer compute, constant O(1) cost up to 1M context.**
  - **Stage A (`mtp_fusion`, 2 x 2048 -> 2048, ~8.39M params):**
      * Fuses target's post-`hyper_connection_mixer` hidden state (`[B, 2048]`) and anchor token embedding
        (`[B, 2048]`). Warm-startable directly from `Qwen4-35B-A3B`'s `mtp.fc_embedding`, `mtp.fc_hidden`,
        `mtp.pre_fc_norm_embedding`, and `mtp.pre_fc_norm_hidden` (auto-contracting `[8192] -> [2048]`
        if loaded from target MTP), OR fused `(mtp_fusion.eh_proj, enorm, hnorm, gate)`.
  - **Stage B (4 parallel backbone layers over `block_size = 8`, ~260.07M params):**
      * `H = 2048`, `I = 6144` (TP4 -> `I_local = 1536`), `16 Q heads / 2 KV heads / D = 256`
        (TP4 -> `4 Q heads / 1 KV head` local, KV head `kv_rank = tp_rank // 2`).
      * Auto-detects gated Q (`q_proj [8192, 2048]`, Q + sigmoid gate) vs standard Q (`[4096, 2048]`).
      * Paired with target QSA layers `[27, 31, 35, 39]`: each layer reads target layer `L`'s already-computed
        `topk_indices` at `anchor_pos - 1` (`<= 2,051` selected NVFP4 KV entries) + `8` ephemeral intra-block
        FP16 KV tokens (`<= 2,059` keys total). Supports both GPU NVFP4 QSA KV (`qsa_nvfp4`) and fallback
        `1Cat` `HostQSAKV` (`Q4S_NVFP4_KV=0`).
  - **Stage C (`AttentiveCorrection`, sequential `k = 0..6`, `I_hc = 2048` / TP4 `512`, ~50.40M params):**
      * Paired with target layer `L39`'s QSA-selected KV slice (`<= 2,051` entries) + causal intra-block `[0..k]`
        with `block_rel_bias`, `block_sink`, and `block_gate`.
      * Online `W4-g32` INT4 projections (`q4s_dfly2_w4.cu`) + TP4 sentinel DirectPush (`q4s_tp4_dp.cu`) +
        fused single-AR Stage C `(val, tok, hc_embed_norm(E(tok)))` + online `W4-g32` draft-only `lm_head`
        (`~71.5 MB/GPU`) + rotated 1-bit `8 x H_256` `draftscreen` (`~16.4 MB/GPU`, `T = 0` greedy).
  - **Checkpoint formats:** `bf16` (online quantized to `W4-g32` or `FP8 QPN8`), `fp8_all`, `nvfp4_fp8`, `w4_g32`.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from vllm.logger import init_logger

    log = init_logger("vllm.q4sfuse.dfly2")
except Exception:
    log = logging.getLogger("q4sfuse.dfly2")

try:
    from vllm.config import VllmConfig
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
except Exception:  # Allow standalone unit testing outside vLLM runtime
    VllmConfig = Any  # type: ignore[misc,assignment]
    CUDAGraphMode = Any  # type: ignore[misc,assignment]

    class BaseSpeculator:  # type: ignore[no-redef]
        pass


# =================================================================================================
# Exact Q4S DFly2-KV Geometry Constants
# =================================================================================================
TARGET_KV_LAYERS: tuple[int, ...] = (27, 31, 35, 39)
NUM_LAYERS = 4
BLK = 8
MAX_GAMMA = 7
H_DIM = 2048
I_FULL = 6144
I_LOCAL = 1536
HC_I_FULL = 2048
HC_I_LOCAL = 512
NQ_FULL = 16
NKV_FULL = 2
NQ_LOCAL = 4
NKV_LOCAL = 1
HD = 256
ROTARY_DIM = 64
ROPE_THETA = 10_000_000.0
EPS = 1e-6
SCALE = 1.0 / math.sqrt(HD)  # 0.0625
VOCAB_SIZE_DEFAULT = 248320
V_LOCAL_TP4 = 62080
HC_MEGA_OUT_LOCAL = HC_I_LOCAL * 2 + NQ_LOCAL * HD + HD * 2 + 64  # 512+512+1024+256+256+64 = 2624
HC_GATE_RAW_OFF = HC_I_LOCAL * 2 + NQ_LOCAL * HD + HD * 2          # 2560
HC_OUT_IN_LOCAL = HC_I_LOCAL + NQ_LOCAL * HD                       # 512 + 1024 = 1536
TOPK_MAX_DEFAULT = 2051

# 1-bit rotated Hadamard screen constants (H = 2048 = 8 x H_256)
SCREEN_NG = 8
SCREEN_BLK = 256
SCREEN_SEED = 1234

_EXTS: dict[str, Any] = {}
_DP_HANDLES: list[int] | None = None
_DP_READY = False
_SEEN: set[tuple[Any, ...]] = set()


# =================================================================================================
# Environment / Feature Toggles
# =================================================================================================
def ckpt_path() -> str:
    return os.environ.get("Q4S_DFLY2_CKPT", "").strip()


def synthetic_test_enabled() -> bool:
    return (os.environ.get("Q4S_DFLY2_SYNTHETIC_TEST", "0") or "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def enabled() -> bool:
    return bool(ckpt_path()) or synthetic_test_enabled()


def use_nvfp4_kv() -> bool:
    return (os.environ.get("Q4S_NVFP4_KV", "1") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _is_q4s_config(hf_cfg: Any) -> bool:
    if hf_cfg is None:
        return False
    archs = set(getattr(hf_cfg, "architectures", None) or ())
    if archs & {
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
    }:
        return True
    tc = getattr(hf_cfg, "text_config", hf_cfg)
    mt = str(getattr(tc, "model_type", "") or "").lower()
    hs = int(getattr(tc, "hidden_size", 0) or 0)
    return ("qwen4_moe" in mt or "qwen4_exp" in mt) and hs == H_DIM


# =================================================================================================
# Self-Contained Volta sm_70 CUDA Extension Loader
# =================================================================================================
def _ensure_cuda_in_path() -> None:
    if os.environ.get("CUDA_HOME"):
        return
    for cand in ("/usr/local/cuda-12.9", "/usr/local/cuda-12.8", "/usr/local/cuda-12", "/usr/local/cuda"):
        if (Path(cand) / "bin" / "nvcc").exists():
            os.environ["CUDA_HOME"] = cand
            path = os.environ.get("PATH", "")
            bin_dir = str(Path(cand) / "bin")
            if bin_dir not in path.split(os.pathsep):
                os.environ["PATH"] = f"{bin_dir}{os.pathsep}{path}" if path else bin_dir
            return


def _ext_root() -> Path:
    env_dir = os.environ.get("Q4S_EXT_DIR", "").strip()
    p = Path(env_dir) if env_dir else (Path.home() / ".cache" / "q4sfuse_ext")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_ext(name: str, src_file: str, header_deps: tuple[str, ...] = ()) -> Any:
    cached = _EXTS.get(name)
    if cached is not None:
        return cached
    csrc_dir = Path(__file__).resolve().parent / "csrc"
    src_path = csrc_dir / src_file
    assert src_path.is_file(), f"Missing CUDA source: {src_path}"
    deps = [src_path] + [csrc_dir / h for h in header_deps if (csrc_dir / h).is_file()]
    newest_mtime = max(p.stat().st_mtime for p in deps)

    build_dir = _ext_root() / name
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"{name}.so"
    rebuild = (os.environ.get("Q4S_REBUILD_EXT", "0") or "0").strip() == "1"

    if not rebuild and so_path.is_file() and so_path.stat().st_mtime >= newest_mtime:
        spec = importlib.util.spec_from_file_location(name, str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXTS[name] = mod
            return mod

    _ensure_cuda_in_path()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.0")
    from torch.utils.cpp_extension import load

    mod = load(
        name=name,
        sources=[str(src_path)],
        build_directory=str(build_dir),
        extra_include_paths=[str(csrc_dir)],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_70,code=sm_70",
            "-std=c++17",
            "--use_fast_math",
        ],
        extra_cflags=["-O3", "-std=c++17"],
        verbose=bool(os.environ.get("Q4S_EXT_VERBOSE")),
    )
    _EXTS[name] = mod
    return mod


def tp4_dp_ext() -> Any:
    return _load_ext("q4sfuse_tp4_dp", "q4s_tp4_dp.cu", ("q4s_tp4_dp.cuh",))


def dfly2_w4_ext() -> Any:
    return _load_ext(
        "q4sfuse_dfly2_w4",
        "q4s_dfly2_w4.cu",
        ("q4s_w4_g32_gemm.cuh", "q4s_tp4_dp.cuh"),
    )


def dfly2_ops_ext() -> Any:
    return _load_ext("q4sfuse_dfly2_ops", "q4s_dfly2_ops.cu", ("q4s_tp4_dp.cuh",))


def draft_screen_ext() -> Any:
    return _load_ext("q4sfuse_draft_screen", "q4s_draft_screen.cu")


# =================================================================================================
# TP4 Sentinel DirectPush Mailbox Lifecycle
# =================================================================================================
def dp_ready() -> bool:
    return _DP_READY and _DP_HANDLES is not None


def dp_handles() -> list[int]:
    assert _DP_HANDLES is not None, "q4sfuse TP4 DirectPush not initialized"
    return _DP_HANDLES


def init_tp4_dp(device: torch.device | None = None) -> bool:
    """Initialize 2-slot NaN-sentinel NVLink P2P DirectPush mailbox across TP4 ranks."""
    global _DP_READY, _DP_HANDLES
    if _DP_READY:
        return True
    if (os.environ.get("Q4S_DFLY2_DP", "1") or "1").strip() == "0":
        return False
    try:
        import torch.distributed as dist
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            get_tp_group,
        )

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        if tp_size != 4:
            return False
        ext = tp4_dp_ext()
        if device is not None:
            torch.cuda.set_device(device)
        local_ptr = int(ext.alloc_buf())
        local_handle = bytes(ext.ipc_handle(local_ptr))
        tp_group = get_tp_group()
        cpu_group = getattr(tp_group, "cpu_group", None) or tp_group.device_group
        all_handles: list[bytes | None] = [None] * tp_size
        dist.all_gather_object(all_handles, local_handle, group=cpu_group)
        ptrs: list[int] = []
        for r, raw in enumerate(all_handles):
            assert raw is not None
            if r == tp_rank:
                ptrs.append(local_ptr)
            else:
                ptrs.append(int(ext.ipc_open(raw)))
        _DP_HANDLES = [int(x) for x in ext.init(ptrs, tp_rank)]
        _DP_READY = True
        if tp_rank == 0:
            log.info(
                "q4sfuse.dfly2: TP4 sentinel DirectPush active (%.1f MiB/GPU, H=%d, max_rows=%d)",
                ext.buf_bytes() / (1024.0 * 1024.0),
                H_DIM,
                ext.max_rows(),
            )
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning("q4sfuse.dfly2: TP4 DirectPush unavailable (%r); using AllReduce fallback", exc)
        _DP_READY = False
        _DP_HANDLES = None
        return False


# =================================================================================================
# Rotated 1-Bit Hadamard Screen Builder (H = 2048 = 8 x H_256)
# =================================================================================================
def _rotation_signs(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(SCREEN_SEED)
    d = (torch.randint(0, 2, (SCREEN_NG, SCREEN_BLK), generator=g) * 2 - 1).float().to(device)
    neg = (d < 0).view(SCREEN_NG * 8, 32).to(torch.int64)
    sh = torch.arange(32, device=device, dtype=torch.int64).view(1, 32)
    w = (neg << sh).sum(dim=1)
    dbits = torch.where(w >= (1 << 31), w - (1 << 32), w).to(torch.int32).contiguous()
    return d, dbits


def _hadamard_256(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < SCREEN_BLK:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h * (1.0 / 16.0)


def _pack_codes_256(neg: torch.Tensor) -> torch.Tensor:
    """Pack `[V_pad, 2048]` bool (`r < 0`) -> `[V_pad/8, 8, 32, 2]` int32 for `q4s_draft_screen.cu`."""
    v = int(neg.shape[0])
    assert v % 8 == 0 and int(neg.shape[1]) == H_DIM
    b = neg.view(v, SCREEN_NG, 2, 8, 4, 2, 2).to(torch.int64)
    sh = (
        16 * torch.arange(2, device=neg.device).view(1, 2)
        + 2 * torch.arange(8, device=neg.device).view(8, 1, 1)
        + torch.arange(2, device=neg.device).view(1, 2, 1)
    ).view(8, 1, 2, 2)
    words = (b << sh).sum(dim=(3, 5, 6))  # [V, g=8, t=2, q=4]
    words = torch.where(words >= (1 << 31), words - (1 << 32), words).to(torch.int32)
    u = v // 8
    words = words.view(u, 2, 4, SCREEN_NG, 2, 4)
    return words.permute(0, 3, 1, 5, 2, 4).reshape(u, SCREEN_NG, 32, 2).contiguous()


@torch.no_grad()
def build_screen_codes(
    rows_fn: Callable[[int, int], torch.Tensor],
    v_valid: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(dbits [64], codes [V_pad/8, 8, 32, 2], rowf [V_pad], rowpb [V_pad])` on GPU."""
    v_pad = ((v_valid + 7) // 8) * 8
    d, dbits = _rotation_signs(device)
    h256 = _hadamard_256(device)
    codes = torch.zeros((v_pad // 8, SCREEN_NG, 32, 2), dtype=torch.int32, device=device)
    rowf = torch.zeros((v_pad,), dtype=torch.float32, device=device)
    rowpb = torch.zeros((v_pad,), dtype=torch.float32, device=device)

    step = 4096
    for s0 in range(0, v_valid, step):
        s1 = min(s0 + step, v_valid)
        wf = rows_fn(s0, s1).to(device=device, dtype=torch.float32)
        n = s1 - s0
        n_pad = ((n + 7) // 8) * 8
        if n_pad != n:
            wf_pad = torch.zeros((n_pad, H_DIM), dtype=torch.float32, device=device)
            wf_pad[:n].copy_(wf)
            wf = wf_pad
        rot = torch.matmul(wf.view(n_pad, SCREEN_NG, SCREEN_BLK) * d.unsqueeze(0), h256.t()).reshape(n_pad, H_DIM)
        rf = rot.pow(2).sum(dim=1) / rot.abs().sum(dim=1).clamp_min(1e-30)
        neg = rot < 0
        pb = neg.sum(dim=1).float()
        rowf[s0:s1].copy_(rf[:n])
        rowpb[s0:s1].copy_(pb[:n])
        codes[s0 // 8 : (s0 + n_pad) // 8].copy_(_pack_codes_256(neg))
    return dbits, codes, rowf, rowpb


# =================================================================================================
# Quantization Helpers (bf16, fp8_all, nvfp4_fp8, w4_g32)
# =================================================================================================
_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_nvfp4_weight(
    w_packed: torch.Tensor,
    w_scale: torch.Tensor,
    w_global_scale: torch.Tensor | float,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 weight `[N, K/2] uint8` + `[N, K/16] fp8_e4m3fn` + global_scale -> FP32."""
    n, k_half = int(w_packed.shape[0]), int(w_packed.shape[1])
    k = k_half * 2
    u8 = w_packed.to(torch.int64)
    lo = u8 & 0x0F
    hi = (u8 >> 4) & 0x0F
    lut = _E2M1_LUT.to(w_packed.device)
    out = torch.empty((n, k), dtype=torch.float32, device=w_packed.device)
    out[:, 0::2] = lut[lo]
    out[:, 1::2] = lut[hi]
    sc = w_scale.view(torch.float8_e4m3fn).float() if w_scale.dtype == torch.uint8 else w_scale.float()
    gs = float(w_global_scale.max().item()) if isinstance(w_global_scale, torch.Tensor) else float(w_global_scale)
    inv_gs = 1.0 / max(gs, 1e-12)
    return (out.view(n, k // 16, 16) * (sc.unsqueeze(-1) * inv_gs)).reshape(n, k)


def _dequant_w4_unpacked(qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize unpacked per-32-group INT4 checkpoint (`qweight` int8/uint8 + `scales [N, K/32]`) -> FP32."""
    n = int(scales.shape[0])
    ng = int(scales.shape[1])
    k = ng * 32
    if qweight.shape[1] == k // 2 and qweight.dtype == torch.uint8:
        u8 = qweight.to(torch.int32)
        lo = (u8 & 0x0F) - 8
        hi = ((u8 >> 4) & 0x0F) - 8
        q = torch.empty((n, k), dtype=torch.float32, device=qweight.device)
        q[:, 0::2] = lo.float()
        q[:, 1::2] = hi.float()
    else:
        q = qweight.float()
    return (q.view(n, ng, 32) * scales.float().unsqueeze(-1)).reshape(n, k)


class W4Linear(nn.Module):
    """Symmetric INT4-g32 linear backed by `q4s_dfly2_w4.cu` (M=1..256 single-pass, gated & DirectPush)."""

    def __init__(self, w_packed: torch.Tensor, in_features: int, out_features: int, gated: bool = False):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.gated = bool(gated)
        self.n_pad = (self.out_features + 63) & ~63
        self.register_buffer("w_packed", w_packed, persistent=False)

    @classmethod
    def from_fp16(cls, w_fp16: torch.Tensor, device: torch.device, gated: bool = False) -> "W4Linear":
        out_f, in_f = int(w_fp16.shape[0]), int(w_fp16.shape[1])
        wg = w_fp16.to(device=device, dtype=torch.float16).contiguous()
        wp = dfly2_w4_ext().prepack_w4(wg, bool(gated))
        return cls(wp, in_f, out_f, gated=gated)

    @classmethod
    def from_dense(cls, w: torch.Tensor, device: torch.device, gated: bool = False) -> "W4Linear":
        return cls.from_fp16(w.to(device=device, dtype=torch.float16), device, gated=gated)

    @classmethod
    def from_prepacked(
        cls, w_packed: torch.Tensor, in_features: int, out_features: int, device: torch.device, gated: bool = False
    ) -> "W4Linear":
        return cls(w_packed.to(device=device, dtype=torch.uint8).contiguous(), in_features, out_features, gated=gated)

    def forward_into(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return out
        dfly2_w4_ext().w4_linear(x, self.w_packed, out, self.n_pad)
        return out

    def forward_add_into(self, x: torch.Tensor, bias_mat: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return out
        dfly2_w4_ext().w4_linear_add(x, self.w_packed, bias_mat, out, self.n_pad)
        return out

    def forward_gated_into(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return out
        assert self.gated
        dfly2_w4_ext().w4_linear_gated(x, self.w_packed, out, self.n_pad)
        return out

    def forward_dp(self, x: torch.Tensor) -> None:
        if x.shape[0] == 0:
            return
        dfly2_w4_ext().w4_linear_dp(x, self.w_packed, self.n_pad, *dp_handles())


class QPN8Linear(nn.Module):
    """Per-channel FP8 E4M3FN linear backed by 1Cat-vLLM's native SM70 QPN8 kernels (fallback when W4=0)."""

    def __init__(self, codes: torch.Tensor, s16: torch.Tensor, in_features: int, out_features: int, n_pad: int):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.n_pad = int(n_pad)
        self.split_k = self._pick_split_k(self.in_features)
        self.register_buffer("codes", codes.reshape(self.in_features, self.n_pad).contiguous(), persistent=False)
        self.register_buffer("s16", s16.reshape(1, self.n_pad).contiguous(), persistent=False)

    @staticmethod
    def _pick_split_k(k: int) -> int:
        for sk in (32, 16, 12, 8, 4, 2, 1):
            if k % (16 * sk) == 0:
                return sk
        return 1

    @classmethod
    def from_fp8(cls, w8: torch.Tensor, scale: torch.Tensor, device: torch.device) -> "QPN8Linear":
        import vllm._C  # noqa: F401

        out_f, in_f = int(w8.shape[0]), int(w8.shape[1])
        n_pad = (out_f + 63) & ~63
        w8_g = w8.to(device=device, dtype=torch.float8_e4m3fn).contiguous()
        sc_g = scale.to(device=device, dtype=torch.float32).reshape(out_f, 1).contiguous()
        if n_pad > out_f:
            w8_p = torch.zeros((n_pad, in_f), dtype=torch.float8_e4m3fn, device=device)
            sc_p = torch.ones((n_pad, 1), dtype=torch.float32, device=device)
            w8_p[:out_f].copy_(w8_g)
            sc_p[:out_f].copy_(sc_g)
            w8_g, sc_g = w8_p, sc_p
        codes, s16 = torch.ops._C.fp8_qpn8_prepare_sm70(w8_g, sc_g)[:2]
        return cls(codes, s16, in_f, out_f, n_pad)

    @classmethod
    def from_dense(cls, w: torch.Tensor, device: torch.device) -> "QPN8Linear":
        wf = w.to(device=device, dtype=torch.float32)
        sc = (wf.abs().amax(dim=1) / 448.0).clamp_min(1e-12)
        w8 = (wf / sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return cls.from_fp8(w8, sc, device)

    def forward_into(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        m = int(x.shape[0])
        if m == 0:
            return out
        from vllm.model_executor.kernels.linear.qpn.fp8 import dispatch_channel_rows

        dispatch_channel_rows(out, x, self.codes, self.s16, self.split_k, 1, False, False, None)
        return out

    def forward_add_into(self, x: torch.Tensor, bias_mat: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        self.forward_into(x, out)
        out.add_(bias_mat)
        return out


class FP16Linear(nn.Module):
    """Exact FP16 dense linear fallback (useful for unit tests / debugging when QPN8 unavailable)."""

    def __init__(self, w_fp16: torch.Tensor, device: torch.device):
        super().__init__()
        self.out_features = int(w_fp16.shape[0])
        self.in_features = int(w_fp16.shape[1])
        self.n_pad = (self.out_features + 63) & ~63
        wt = torch.zeros((self.in_features, self.n_pad), dtype=torch.float16, device=device)
        wt[:, : self.out_features].copy_(w_fp16.to(device=device, dtype=torch.float16).t())
        self.register_buffer("weight_t", wt.contiguous(), persistent=False)

    def forward_into(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:
            return out
        torch.mm(x, self.weight_t, out=out)
        return out

    def forward_add_into(self, x: torch.Tensor, bias_mat: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        self.forward_into(x, out)
        out.add_(bias_mat)
        return out


class W4GatedMLP(nn.Module):
    """Fused W4-g32 SwiGLU backbone MLP: single-launch gated `silu(gate)*up` + `down_proj` (with DP)."""

    def __init__(self, gate_up: W4Linear, down: W4Linear):
        super().__init__()
        self.gate_up = gate_up
        self.down = down

    def forward_into(self, x: torch.Tensor, mid: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        self.gate_up.forward_gated_into(x, mid)
        return self.down.forward_into(mid, out)

    def forward_dp(self, x: torch.Tensor, mid: torch.Tensor) -> None:
        self.gate_up.forward_gated_into(x, mid)
        self.down.forward_dp(mid)


class DenseMLP(nn.Module):
    """Fallback backbone MLP for FP8 QPN8 / FP16 mode."""

    def __init__(self, gate_up: nn.Module, down: nn.Module):
        super().__init__()
        self.gate_up = gate_up
        self.down = down

    def forward_into(self, x: torch.Tensor, mid: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        m = int(x.shape[0])
        gu = torch.empty((m, self.gate_up.n_pad), dtype=x.dtype, device=x.device)
        self.gate_up.forward_into(x, gu)
        half = self.gate_up.out_features // 2
        mid.copy_((F.silu(gu[:, :half].float()) * gu[:, half : 2 * half].float()).to(x.dtype))
        return self.down.forward_into(mid, out)


class Q4SDFly2BackboneLayer(nn.Module):
    def __init__(
        self,
        idx: int,
        target_kv_layer: int,
        gated_q: bool,
        qkv_proj: nn.Module,
        o_proj: nn.Module,
        mlp: nn.Module,
        input_ln: torch.Tensor,
        post_ln: torch.Tensor,
        q_norm: torch.Tensor,
        k_norm: torch.Tensor,
    ) -> None:
        super().__init__()
        self.idx = int(idx)
        self.target_kv_layer = int(target_kv_layer)
        self.gated_q = bool(gated_q)
        self.qkv_proj = qkv_proj
        self.o_proj = o_proj
        self.mlp = mlp
        self.register_buffer("input_ln", input_ln, persistent=False)
        self.register_buffer("post_ln", post_ln, persistent=False)
        self.register_buffer("q_norm", q_norm, persistent=False)
        self.register_buffer("k_norm", k_norm, persistent=False)


# =================================================================================================
# Checkpoint Loader Helpers (Supporting bf16, fp8_all, nvfp4_fp8, w4_g32 + Split/Fused mtp_fusion)
# =================================================================================================
def _extract_linear_f32_shard(
    sd: dict[str, torch.Tensor],
    base: str,
    dim: int,
    start: int,
    end: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return `(dense_f32_shard, fp8_shard, fp8_scale)` for any of bf16/fp8/nvfp4/w4 checkpoint keys."""
    if f"{base}.weight_packed" in sd:
        wp = sd[f"{base}.weight_packed"]
        ws = sd[f"{base}.weight_scale"]
        wg = sd[f"{base}.weight_global_scale"]
        if dim == 0:
            wf = _dequant_nvfp4_weight(wp[start:end, :], ws[start:end, :], wg)
        else:
            wf = _dequant_nvfp4_weight(wp[:, start // 2 : end // 2], ws[:, start // 16 : end // 16], wg)
        return wf, None, None

    if f"{base}.qweight" in sd and f"{base}.scales" in sd:
        qw = sd[f"{base}.qweight"]
        sc = sd[f"{base}.scales"]
        if dim == 0:
            wf = _dequant_w4_unpacked(qw[start:end, :], sc[start:end, :])
        else:
            step = 2 if (qw.dtype == torch.uint8 and qw.shape[1] * 2 == sc.shape[1] * 32) else 1
            wf = _dequant_w4_unpacked(qw[:, start // step : end // step], sc[:, start // 32 : end // 32])
        return wf, None, None

    w = sd[f"{base}.weight"]
    sc_key = f"{base}.weight_scale"
    if dim == 0:
        ws = w[start:end, :].contiguous()
        sc = sd[sc_key][start:end].contiguous() if sc_key in sd else None
    else:
        ws = w[:, start:end].contiguous()
        sc = sd[sc_key].contiguous() if sc_key in sd else None

    if sc is not None and ws.dtype == torch.float8_e4m3fn:
        return None, ws, sc
    return ws.float(), None, None


def _shard_to_f32(part: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]) -> torch.Tensor:
    df, w8, sc = part
    if df is not None:
        return df
    assert w8 is not None and sc is not None
    return w8.float() * sc.float()[:, None]


def _build_linear(
    part: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    device: torch.device,
    mode: str,
    gated: bool = False,
) -> nn.Module:
    df, w8, sc = part
    if mode == "w4":
        wf = _shard_to_f32(part)
        return W4Linear.from_dense(wf, device, gated=gated)
    if mode == "fp8":
        if w8 is not None and sc is not None:
            return QPN8Linear.from_fp8(w8, sc, device)
        assert df is not None
        return QPN8Linear.from_dense(df, device)
    return FP16Linear(_shard_to_f32(part), device)


def _concat_linears(
    parts: list[tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]],
    dim: int,
    device: torch.device,
    mode: str,
    gated: bool = False,
) -> nn.Module:
    if mode == "fp8" and dim == 0 and all(p[1] is not None and p[2] is not None for p in parts):
        w8 = torch.cat([p[1] for p in parts], dim=0).contiguous()  # type: ignore[misc]
        sc = torch.cat([p[2] for p in parts], dim=0).contiguous()  # type: ignore[misc]
        return QPN8Linear.from_fp8(w8, sc, device)
    wf = torch.cat([_shard_to_f32(p) for p in parts], dim=dim).contiguous()
    if mode == "w4":
        return W4Linear.from_dense(wf, device, gated=gated)
    if mode == "fp8":
        return QPN8Linear.from_dense(wf, device)
    return FP16Linear(wf, device)


def _norm_to_fp16(t: torch.Tensor, device: torch.device, expected_dim: int = H_DIM) -> torch.Tensor:
    """Convert norm weight to FP16 `[expected_dim]`, auto-contracting `[8192] -> [2048]` if needed."""
    if t.numel() == 4 * expected_dim and expected_dim == H_DIM:
        t = t.view(4, H_DIM).float().mean(dim=0)
    assert t.numel() == expected_dim, f"Expected norm numel {expected_dim}, got {t.numel()}"
    return t.reshape(expected_dim).to(device=device, dtype=torch.float16).contiguous()


def _detect_checkpoint_format(sd: dict[str, torch.Tensor], cfg: dict[str, Any]) -> str:
    fmt = str(cfg.get("quant_format", "") or "").strip().lower()
    if fmt in ("bf16", "fp16", "fp8_all", "nvfp4_fp8", "w4_g32"):
        return fmt
    keys = set(sd.keys())
    if any(k.endswith(".w4_packed") or k.endswith(".qweight") for k in keys):
        return "w4_g32"
    if any(k.endswith(".weight_packed") for k in keys):
        return "nvfp4_fp8"
    if any(v.dtype == torch.float8_e4m3fn for v in sd.values()):
        return "fp8_all"
    return "bf16"


def build_synthetic_q4s_dfly2_state_dict(
    gated_q: bool = True,
    split_mtp_fusion: bool = True,
    nkv_heads: int = NKV_FULL,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Build an exact-shape synthetic Q4S DFly2-KV state_dict (~319-323M params) on CPU."""
    g = torch.Generator().manual_seed(seed)

    def _w(shape: tuple[int, ...], std: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(dtype)

    def _z(shape: tuple[int, ...]) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype)

    sd: dict[str, torch.Tensor] = {}
    sd["mask_embedding"] = _w((H_DIM,), 0.02)

    if split_mtp_fusion:
        sd["mtp_fusion.pre_fc_norm_embedding.weight"] = _z((H_DIM,))
        sd["mtp_fusion.pre_fc_norm_hidden.weight"] = _z((H_DIM,))
        sd["mtp_fusion.fc_embedding.weight"] = _w((H_DIM, H_DIM), 0.02)
        sd["mtp_fusion.fc_hidden.weight"] = _w((H_DIM, H_DIM), 0.02)
        sd["mtp_fusion.gate"] = torch.ones((H_DIM,), dtype=dtype) * 0.5
    else:
        sd["mtp_fusion.enorm.weight"] = _z((H_DIM,))
        sd["mtp_fusion.hnorm.weight"] = _z((H_DIM,))
        sd["mtp_fusion.eh_proj.weight"] = _w((H_DIM, 2 * H_DIM), 0.02)
        sd["mtp_fusion.gate"] = torch.ones((H_DIM,), dtype=dtype) * 0.5

    q_out = NQ_FULL * HD * (2 if gated_q else 1)  # 8192 (gated) or 4096 (standard)
    kv_out = nkv_heads * HD                        # 512 (2 KV heads) or 1024 (4 KV heads)

    for li in range(NUM_LAYERS):
        p = f"layers.{li}"
        sd[f"{p}.input_layernorm.weight"] = _z((H_DIM,))
        sd[f"{p}.post_attention_layernorm.weight"] = _z((H_DIM,))
        sd[f"{p}.self_attn.q_proj.weight"] = _w((q_out, H_DIM), 0.02)
        sd[f"{p}.self_attn.k_proj.weight"] = _w((kv_out, H_DIM), 0.02)
        sd[f"{p}.self_attn.v_proj.weight"] = _w((kv_out, H_DIM), 0.02)
        sd[f"{p}.self_attn.o_proj.weight"] = _w((H_DIM, NQ_FULL * HD), 0.02)
        sd[f"{p}.self_attn.q_norm.weight"] = _z((HD,))
        sd[f"{p}.self_attn.k_norm.weight"] = _z((HD,))
        sd[f"{p}.mlp.gate_proj.weight"] = _w((I_FULL, H_DIM), 0.02)
        sd[f"{p}.mlp.up_proj.weight"] = _w((I_FULL, H_DIM), 0.02)
        sd[f"{p}.mlp.down_proj.weight"] = _w((H_DIM, I_FULL), 0.02)

    sd["norm.weight"] = _z((H_DIM,))

    # Stage C: AttentiveCorrection / HiddenCorrection (I_hc = 2048, 16 Q heads, nkv_heads KV heads)
    hc = "hidden_correction"
    sd[f"{hc}.hidden_norm.weight"] = _z((H_DIM,))
    sd[f"{hc}.embed_norm.weight"] = _z((H_DIM,))
    sd[f"{hc}.gate_proj.weight"] = _w((HC_I_FULL, 2 * H_DIM), 0.02)
    sd[f"{hc}.up_proj.weight"] = _w((HC_I_FULL, 2 * H_DIM), 0.02)
    sd[f"{hc}.down_proj.weight"] = _w((H_DIM, HC_I_FULL), 0.02)
    sd[f"{hc}.attention.q_in.weight"] = _w((NQ_FULL * HD, 2 * H_DIM), 0.02)
    sd[f"{hc}.attention.k_blk_proj.weight"] = _w((kv_out, 2 * H_DIM), 0.02)
    sd[f"{hc}.attention.v_blk_proj.weight"] = _w((kv_out, 2 * H_DIM), 0.02)
    sd[f"{hc}.attention.o_proj.weight"] = _w((H_DIM, NQ_FULL * HD), 0.02)
    sd[f"{hc}.attention.block_gate.weight"] = _w((NQ_FULL, 2 * H_DIM), 0.02)
    sd[f"{hc}.attention.q_norm.weight"] = _z((HD,))
    sd[f"{hc}.attention.k_blk_norm.weight"] = _z((HD,))
    sd[f"{hc}.attention.block_gate_bias"] = _z((NQ_FULL, BLK))
    sd[f"{hc}.attention.block_rel_bias"] = _z((NQ_FULL, BLK))
    sd[f"{hc}.attention.block_sink"] = _z((NQ_FULL,))

    cfg = {
        "architecture": "Q4SDFly2DraftModel",
        "hidden_size": H_DIM,
        "intermediate_size": I_FULL,
        "hc_intermediate_size": HC_I_FULL,
        "num_hidden_layers": NUM_LAYERS,
        "num_attention_heads": NQ_FULL,
        "num_key_value_heads": nkv_heads,
        "head_dim": HD,
        "partial_rotary_factor": 0.25,
        "rope_theta": ROPE_THETA,
        "rms_norm_eps": EPS,
        "block_size": BLK,
        "gamma": MAX_GAMMA,
        "gated_q": gated_q,
        "causal_intra_block": False,
        "target_kv_layers": list(TARGET_KV_LAYERS),
        "quant_format": "bf16",
    }
    return sd, cfg


# =================================================================================================
# Q4S DFly2-KV Draft Model (~319-323M params, 0 B Draft KV Cache)
# =================================================================================================
class Q4SDFly2DraftModel(nn.Module):
    """TP4 Volta sm_70 Q4S DFly2-KV draft model (zero draft KV, W4-g32/FP8 projections, hoisted W_mega_h)."""

    def __init__(
        self,
        ckpt: str | None,
        device: torch.device,
        tp_rank: int,
        tp_size: int,
        *,
        state_dict: dict[str, torch.Tensor] | None = None,
        config: dict[str, Any] | None = None,
        linear_mode: str | None = None,
    ) -> None:
        super().__init__()
        assert tp_size == 4, f"q4sfuse.dfly2 requires TP4 geometry (tp_size=4), got tp_size={tp_size}"
        self.device = device
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)

        if linear_mode is not None:
            self.linear_mode = linear_mode
        elif (os.environ.get("Q4S_DFLY2_FP16", "0") or "0").strip() not in ("0", "false", "no", "off", ""):
            self.linear_mode = "fp16"
        else:
            use_w4 = (os.environ.get("Q4S_DFLY2_W4", "1") or "1").strip() != "0"
            self.linear_mode = "w4" if use_w4 else "fp8"

        if state_dict is not None:
            sd = state_dict
            cfg = dict(config or {})
            ckpt_label = "synthetic_in_memory"
        else:
            assert ckpt, "Q4SDFly2DraftModel requires ckpt path or state_dict"
            p = Path(ckpt)
            st_path = (p / "model.safetensors") if p.is_dir() else p
            cfg_path = (p / "config.json") if p.is_dir() else (p.parent / "config.json")
            assert st_path.is_file(), f"Q4S_DFLY2_CKPT file not found: {st_path}"
            cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
            from safetensors.torch import load_file

            sd = load_file(str(st_path), device="cpu")
            ckpt_label = st_path.name

        self.ckpt_format = _detect_checkpoint_format(sd, cfg)
        self.target_kv_layers = tuple(int(x) for x in cfg.get("target_kv_layers", TARGET_KV_LAYERS))
        self.gamma = int(cfg.get("gamma", MAX_GAMMA))
        self.block_size = int(cfg.get("block_size", BLK))
        self.causal_intra_block = bool(cfg.get("causal_intra_block", False))
        assert self.block_size == BLK and self.gamma == MAX_GAMMA
        assert len(self.target_kv_layers) == NUM_LAYERS

        if self.linear_mode == "w4":
            dfly2_w4_ext()

        r = self.tp_rank
        mode = self.linear_mode

        # ------------------------------------------------------------------ Stage A: mtp_fusion + mask_embedding
        self.register_buffer("mask_embedding", _norm_to_fp16(sd["mask_embedding"], device, H_DIM), persistent=False)

        # Support BOTH split (fc_embedding/fc_hidden/pre_fc_norm_*) AND fused (eh_proj/enorm/hnorm) layouts!
        if "mtp_fusion.enorm.weight" in sd:
            enorm_t = sd["mtp_fusion.enorm.weight"]
        elif "mtp_fusion.pre_fc_norm_embedding.weight" in sd:
            enorm_t = sd["mtp_fusion.pre_fc_norm_embedding.weight"]
        else:
            enorm_t = sd["mtp.pre_fc_norm_embedding.weight"]

        if "mtp_fusion.hnorm.weight" in sd:
            hnorm_t = sd["mtp_fusion.hnorm.weight"]
        elif "mtp_fusion.pre_fc_norm_hidden.weight" in sd:
            hnorm_t = sd["mtp_fusion.pre_fc_norm_hidden.weight"]
        else:
            hnorm_t = sd["mtp.pre_fc_norm_hidden.weight"]

        self.register_buffer("mtp_enorm", _norm_to_fp16(enorm_t, device, H_DIM), persistent=False)
        self.register_buffer("mtp_hnorm", _norm_to_fp16(hnorm_t, device, H_DIM), persistent=False)

        if "mtp_fusion.gate" in sd:
            self.register_buffer("mtp_gate", _norm_to_fp16(sd["mtp_fusion.gate"], device, H_DIM), persistent=False)
            self.stage_a_add_anchor_res = 1.0
        else:
            # Direct Q4S MTP split fusion (no anchor_emb residual): eh_out * 1.0 + 0.0 * anchor_emb
            self.register_buffer("mtp_gate", torch.ones((H_DIM,), dtype=torch.float16, device=device), persistent=False)
            self.stage_a_add_anchor_res = 0.0

        # TP4 column sharding of [2048, 4096] -> ranks 0,1 own fc_embedding[:, 0:1024 / 1024:2048],
        # ranks 2,3 own fc_hidden[:, 0:1024 / 1024:2048].
        if any(f"mtp_fusion.eh_proj.{s}" in sd for s in ("weight", "weight_packed", "qweight")):
            eh_part = _extract_linear_f32_shard(sd, "mtp_fusion.eh_proj", 1, r * 1024, (r + 1) * 1024)
            self.eh_proj = _build_linear(eh_part, device, mode)
        else:
            emb_base = (
                "mtp_fusion.fc_embedding"
                if any(f"mtp_fusion.fc_embedding.{s}" in sd for s in ("weight", "weight_packed", "qweight"))
                else "mtp.fc_embedding"
            )
            hid_base = (
                "mtp_fusion.fc_hidden"
                if any(f"mtp_fusion.fc_hidden.{s}" in sd for s in ("weight", "weight_packed", "qweight"))
                else "mtp.fc_hidden"
            )
            base_sel = emb_base if r < 2 else hid_base
            col0 = (r & 1) * 1024
            eh_part = _extract_linear_f32_shard(sd, base_sel, 1, col0, col0 + 1024)
            self.eh_proj = _build_linear(eh_part, device, mode)

        # ------------------------------------------------------------------ Stage B: 4 Backbone Layers
        layers: list[Q4SDFly2BackboneLayer] = []
        self.gated_q: bool | None = None
        for li in range(NUM_LAYERS):
            pfx = f"layers.{li}"
            # Auto-detect gated Q ([8192, 2048]) vs standard Q ([4096, 2048])
            q_base = f"{pfx}.self_attn.q_proj"
            q_key = next(
                f"{q_base}.{s}" for s in ("weight", "weight_packed", "qweight") if f"{q_base}.{s}" in sd
            )
            q_total_out = int(sd[q_key].shape[0])
            if q_total_out == 2 * NQ_FULL * HD:
                gated_q = True
                q_local = 2 * NQ_LOCAL * HD  # 2048
            elif q_total_out == NQ_FULL * HD:
                gated_q = False
                q_local = NQ_LOCAL * HD      # 1024
            else:
                raise ValueError(f"{q_key}: expected out_features 8192 (gated) or 4096 (std), got {q_total_out}")
            if self.gated_q is None:
                self.gated_q = gated_q

            # Auto-detect 2 KV heads (replicated across TP pairs r//2) vs 4 KV heads (sharded by r)
            k_base = f"{pfx}.self_attn.k_proj"
            k_key = next(
                f"{k_base}.{s}" for s in ("weight", "weight_packed", "qweight") if f"{k_base}.{s}" in sd
            )
            kv_total_out = int(sd[k_key].shape[0])
            if kv_total_out == 2 * HD:
                kv_rank = r // 2
            elif kv_total_out == 4 * HD:
                kv_rank = r
            else:
                raise ValueError(f"{k_key}: expected 512 (2 KV heads) or 1024 (4 KV heads), got {kv_total_out}")

            q_part = _extract_linear_f32_shard(sd, f"{pfx}.self_attn.q_proj", 0, r * q_local, (r + 1) * q_local)
            k_part = _extract_linear_f32_shard(sd, f"{pfx}.self_attn.k_proj", 0, kv_rank * HD, (kv_rank + 1) * HD)
            v_part = _extract_linear_f32_shard(sd, f"{pfx}.self_attn.v_proj", 0, kv_rank * HD, (kv_rank + 1) * HD)
            qkv_proj = _concat_linears([q_part, k_part, v_part], 0, device, mode)

            o_part = _extract_linear_f32_shard(sd, f"{pfx}.self_attn.o_proj", 1, r * (NQ_LOCAL * HD), (r + 1) * (NQ_LOCAL * HD))
            o_proj = _build_linear(o_part, device, mode)

            g_part = _extract_linear_f32_shard(sd, f"{pfx}.mlp.gate_proj", 0, r * I_LOCAL, (r + 1) * I_LOCAL)
            u_part = _extract_linear_f32_shard(sd, f"{pfx}.mlp.up_proj", 0, r * I_LOCAL, (r + 1) * I_LOCAL)
            d_part = _extract_linear_f32_shard(sd, f"{pfx}.mlp.down_proj", 1, r * I_LOCAL, (r + 1) * I_LOCAL)
            if mode == "w4":
                gu_lin = _concat_linears([g_part, u_part], 0, device, "w4", gated=True)
                d_lin = _build_linear(d_part, device, "w4")
                assert isinstance(gu_lin, W4Linear) and isinstance(d_lin, W4Linear)
                mlp_mod: nn.Module = W4GatedMLP(gu_lin, d_lin)
            else:
                gu_lin = _concat_linears([g_part, u_part], 0, device, mode, gated=False)
                d_lin = _build_linear(d_part, device, mode)
                mlp_mod = DenseMLP(gu_lin, d_lin)

            layers.append(
                Q4SDFly2BackboneLayer(
                    idx=li,
                    target_kv_layer=self.target_kv_layers[li],
                    gated_q=gated_q,
                    qkv_proj=qkv_proj,
                    o_proj=o_proj,
                    mlp=mlp_mod,
                    input_ln=_norm_to_fp16(sd[f"{pfx}.input_layernorm.weight"], device, H_DIM),
                    post_ln=_norm_to_fp16(sd[f"{pfx}.post_attention_layernorm.weight"], device, H_DIM),
                    q_norm=_norm_to_fp16(sd[f"{pfx}.self_attn.q_norm.weight"], device, HD),
                    k_norm=_norm_to_fp16(sd[f"{pfx}.self_attn.k_norm.weight"], device, HD),
                )
            )
        self.layers = nn.ModuleList(layers)
        self.register_buffer("final_norm", _norm_to_fp16(sd["norm.weight"], device, H_DIM), persistent=False)

        # ------------------------------------------------------------------ Stage C: AttentiveCorrection
        hc = "hidden_correction"
        self.register_buffer("hc_hidden_norm", _norm_to_fp16(sd[f"{hc}.hidden_norm.weight"], device, H_DIM), persistent=False)
        self.register_buffer("hc_embed_norm", _norm_to_fp16(sd[f"{hc}.embed_norm.weight"], device, H_DIM), persistent=False)
        self.register_buffer("hc_q_norm", _norm_to_fp16(sd[f"{hc}.attention.q_norm.weight"], device, HD), persistent=False)
        self.register_buffer("hc_k_blk_norm", _norm_to_fp16(sd[f"{hc}.attention.k_blk_norm.weight"], device, HD), persistent=False)

        self.register_buffer(
            "hc_block_gate_bias",
            sd[f"{hc}.attention.block_gate_bias"][r * NQ_LOCAL : (r + 1) * NQ_LOCAL, :BLK]
            .to(device=device, dtype=torch.float16)
            .contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "hc_block_rel_bias",
            sd[f"{hc}.attention.block_rel_bias"][r * NQ_LOCAL : (r + 1) * NQ_LOCAL, :BLK]
            .to(device=device, dtype=torch.float16)
            .contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "hc_block_sink",
            sd[f"{hc}.attention.block_sink"][r * NQ_LOCAL : (r + 1) * NQ_LOCAL]
            .to(device=device, dtype=torch.float16)
            .contiguous(),
            persistent=False,
        )

        # Auto-detect 2 KV heads vs 4 KV heads for Stage C k_blk_proj / v_blk_proj
        hc_k_key = next(
            f"{hc}.attention.k_blk_proj.{s}"
            for s in ("weight", "weight_packed", "qweight")
            if f"{hc}.attention.k_blk_proj.{s}" in sd
        )
        hc_kv_rank = (r // 2) if int(sd[hc_k_key].shape[0]) == 2 * HD else r

        hc_g = _extract_linear_f32_shard(sd, f"{hc}.gate_proj", 0, r * HC_I_LOCAL, (r + 1) * HC_I_LOCAL)
        hc_u = _extract_linear_f32_shard(sd, f"{hc}.up_proj", 0, r * HC_I_LOCAL, (r + 1) * HC_I_LOCAL)
        hc_q = _extract_linear_f32_shard(sd, f"{hc}.attention.q_in", 0, r * (NQ_LOCAL * HD), (r + 1) * (NQ_LOCAL * HD))
        hc_k = _extract_linear_f32_shard(sd, f"{hc}.attention.k_blk_proj", 0, hc_kv_rank * HD, (hc_kv_rank + 1) * HD)
        hc_v = _extract_linear_f32_shard(sd, f"{hc}.attention.v_blk_proj", 0, hc_kv_rank * HD, (hc_kv_rank + 1) * HD)

        bg_w = _shard_to_f32(_extract_linear_f32_shard(sd, f"{hc}.attention.block_gate", 0, r * NQ_LOCAL, (r + 1) * NQ_LOCAL))
        bg_pad = torch.zeros((64, 2 * H_DIM), dtype=torch.float32)
        bg_pad[:NQ_LOCAL].copy_(bg_w)

        # Hoisted split: W_mega [2624, 4096] -> W_mega_h [2624, 2048] + W_mega_e [2624, 2048]
        mega_full = torch.cat(
            [_shard_to_f32(p) for p in (hc_g, hc_u, hc_q, hc_k, hc_v)] + [bg_pad],
            dim=0,
        )
        assert tuple(mega_full.shape) == (HC_MEGA_OUT_LOCAL, 2 * H_DIM)
        self.hc_mega_h = _build_linear((mega_full[:, :H_DIM].contiguous(), None, None), device, mode)
        self.hc_mega_e = _build_linear((mega_full[:, H_DIM:].contiguous(), None, None), device, mode)
        del mega_full
        self.hc_kv0_proj = _concat_linears([hc_k, hc_v], 0, device, mode)

        # Merged output projection: [hc_down(512) | hc_o(1024)] -> [2048, 1536]
        hc_dn = _extract_linear_f32_shard(sd, f"{hc}.down_proj", 1, r * HC_I_LOCAL, (r + 1) * HC_I_LOCAL)
        hc_o = _extract_linear_f32_shard(sd, f"{hc}.attention.o_proj", 1, r * (NQ_LOCAL * HD), (r + 1) * (NQ_LOCAL * HD))
        self.hc_out_proj = _concat_linears([hc_dn, hc_o], 1, device, mode)

        if r == 0:
            nbytes = sum(b.numel() * b.element_size() for b in self.buffers() if b is not None)
            log.info(
                "q4sfuse.dfly2: loaded %s (fmt=%s, mode=%s, gated_q=%s, kv_layers=%s, %.1f MB/GPU TP4, 0 B draft KV)",
                ckpt_label,
                self.ckpt_format,
                self.linear_mode,
                self.gated_q,
                self.target_kv_layers,
                nbytes / 1e6,
            )


def _resolve_target_lm(target_model: nn.Module) -> nn.Module:
    if hasattr(target_model, "get_language_model"):
        return target_model.get_language_model()
    lm = getattr(target_model, "language_model", None)
    return lm if lm is not None else target_model


# =================================================================================================
# Q4S DFly2-KV vLLM v1.5.5b BaseSpeculator
# =================================================================================================
class Q4SDFly2Speculator(BaseSpeculator):
    """vLLM v1.5.5b BaseSpeculator driving Q4SDFly2DraftModel with shared QSA KV and FULL CUDA graphs."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        self.device = device
        sc = vllm_config.speculative_config
        assert sc is not None
        self.speculative_config = sc
        self.method = sc.method
        self.num_speculative_steps = int(sc.num_speculative_tokens)
        assert 1 <= self.num_speculative_steps <= MAX_GAMMA, (
            f"Q4S DFly2-KV supports K in 1..{MAX_GAMMA}, got {self.num_speculative_steps}"
        )

        self.max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        self.vocab_size = int(vllm_config.model_config.get_vocab_size())
        self.dtype = vllm_config.model_config.dtype
        self.use_fp64_gumbel = bool(getattr(vllm_config.model_config, "use_fp64_gumbel", False))
        self.supports_mm_inputs = False
        self.draft_step_listener = None
        self.query_cudagraph_manager = None

        self._last_k = self.num_speculative_steps
        self.model: Q4SDFly2DraftModel | None = None
        self.target_model: nn.Module | None = None
        self.target_lm: nn.Module | None = None
        self.target_attn_mods: list[Any] = []   # Target QSA layers [27, 31, 35, 39]
        self.target_kv_group_ids: list[int] = []
        self.block_tables = None
        self.kv_cache_config = None
        self.model_state = None
        self.req_states = None
        self.tp_rank = 0
        self.tp_size = 4

        # Captured post-hyper_connection_mixer [M, 2048] hidden state from TargetSamplingHooks
        self._last_post_hc_hidden: torch.Tensor | None = None

        # Per-layer topk_indices snapshots for v1.6.0 GPU-FP16 device QSA KV (and HostQSAKV fallback)
        self._dev_topk_bufs: list[torch.Tensor] = []
        self._dev_topk_eager: list[torch.Tensor | None] = [None] * NUM_LAYERS
        self._dev_hooks_installed = False
        self._fallback_topk_bufs: list[torch.Tensor] = []
        self._fallback_hooks_installed = False

        # Draft-only W4-g32 lm_head + rotated 1-bit H_256 draftscreen
        self._use_w4_head = (os.environ.get("Q4S_DFLY2_W4_HEAD", "1") or "1").strip() != "0"
        self._use_screen = (os.environ.get("Q4S_DFLY2_SCREEN", "1") or "1").strip() != "0"
        self._screen_keep = int(os.environ.get("Q4S_DFLY2_SCREEN_KEEP", "64"))
        self._lm_w4_packed: torch.Tensor | None = None
        self._lm_w4_scales: torch.Tensor | None = None
        self._lm_v_valid = 0
        self._lm_id_base = 0
        self._screen_dbits: torch.Tensor | None = None
        self._screen_codes: torch.Tensor | None = None
        self._screen_rowf: torch.Tensor | None = None
        self._screen_rowpb: torch.Tensor | None = None
        self._screen_n_ctas = 80

        # Fused single-AR Stage C token + normalized embedding exchange
        self._fuse_emb_ar = (os.environ.get("Q4S_DFLY2_FUSE_EMB_AR", "1") or "1").strip() != "0"
        self._can_fuse_emb_ar = False
        self._emb_w: torch.Tensor | None = None
        self._emb_uva_ptr_gpu: torch.Tensor | None = None
        self._emb_vsize = 0
        self._emb_vstart = 0

        # Sampling state buffers
        self.draft_tokens = torch.zeros(
            self.max_num_reqs, self.num_speculative_steps, dtype=torch.int64, device=device
        )
        self.temperature = torch.zeros(self.max_num_reqs, dtype=torch.float32, device=device)
        self.seeds = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.draft_logits: torch.Tensor | None = None
        if sc.draft_sample_method == "probabilistic":
            self.draft_logits = torch.zeros(
                self.max_num_reqs,
                self.num_speculative_steps,
                self.vocab_size,
                dtype=vllm_config.model_config.head_dtype,
                device=device,
            )

        self._bufs: dict[str, torch.Tensor] = {}
        self._slot_idx_tensors: list[torch.Tensor] = []
        self._graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._graph_pool = None
        self._capture_counts: list[int] = []
        self._capture_counts_by_k: dict[int, list[int]] = {}
        self._cudagraph_mode = CUDAGraphMode.NONE if hasattr(CUDAGraphMode, "NONE") else None
        self._capture_context = None
        self._use_graphs = (os.environ.get("Q4S_DFLY2_GRAPH", "1") or "1").strip() != "0"
        self._sparse_target_enabled = (os.environ.get("Q4S_SPARSE_TARGET", "1") or "1").strip() != "0"
        from . import spec_k as _spec_k
        self._spec_k_cfg = _spec_k.config()

    def set_req_states(self, req_states) -> None:
        self.req_states = req_states

    def next_num_draft_tokens(self) -> int:
        return self._last_k

    # TargetSamplingHooks: grab exact post-hyper_connection_mixer [M, 2048] hidden states (zero copy!)
    def prepare_target_context(
        self,
        input_batch: Any,
        hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> None:
        del input_batch, aux_hidden_states
        if hidden_states.ndim == 2 and hidden_states.shape[1] == H_DIM:
            self._last_post_hc_hidden = hidden_states

    # ------------------------------------------------------------------
    # Compact Top-K Non-Greedy Target Sampling (1Cat sm70_sparse_target)
    # Eliminates full-vocab 248K AllGather (up to 31.8 MB/step at B=8 K=7)
    # and full-vocab 15.9M-element sort/softmax for T>0 top_k<=48 requests
    # (100% bit-exact with reference tie/cutoff guard; ~1.5-2.0 ms/step win).
    # Opt-out via Q4S_SPARSE_TARGET=0.
    # ------------------------------------------------------------------
    def try_sample_target(
        self,
        model: nn.Module,
        rejection_sampler: Any,
        hidden_states: torch.Tensor,
        input_batch: Any,
        grammar_output: Any,
        *,
        allow_graph: bool = True,
    ):
        if (
            self.draft_logits is not None
            or not self._sparse_target_enabled
            or rejection_sampler is None
        ):
            return None
        try:
            from vllm.v1.worker.gpu.spec_decode import sm70_sparse_target as _st
        except Exception:
            return None
        return _st.maybe_sample_sparse_target(
            self,
            model,
            rejection_sampler,
            hidden_states,
            input_batch,
            grammar_output,
            allow_graph=allow_graph,
        )

    def load_model(self, target_model: nn.Module) -> None:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.target_model = target_model
        self.target_lm = _resolve_target_lm(target_model)

        # Release unused pre-HC [max_tokens, 8192] native MTP buffer so model_runner passes
        # post-hyper_connection_mixer [M, 2048] sample_hidden_states directly!
        inner = getattr(self.target_lm, "model", self.target_lm)
        if getattr(inner, "_mtp_hidden_buffer", None) is not None:
            inner._mtp_hidden_buffer = None

        # Pre-compile CUDA extensions outside CUDA-graph capture
        dfly2_ops_ext()
        dfly2_w4_ext()
        init_tp4_dp(self.device)

        if ckpt_path():
            self.model = Q4SDFly2DraftModel(ckpt_path(), self.device, self.tp_rank, self.tp_size)
        else:
            sd, cfg = build_synthetic_q4s_dfly2_state_dict()
            self.model = Q4SDFly2DraftModel(
                None, self.device, self.tp_rank, self.tp_size, state_dict=sd, config=cfg
            )
            del sd

        decoder_layers = self.target_lm.model.layers
        self.target_attn_mods = [decoder_layers[li].self_attn for li in self.model.target_kv_layers]

        if not use_nvfp4_kv():
            if self.target_attn_mods and getattr(self.target_attn_mods[0], "host_kv_enabled", False):
                self._install_host_qsa_topk_hooks()
            else:
                self._install_device_qsa_topk_hooks()

        self._init_draft_lm_head()
        self._init_fused_embed_ar()
        self._alloc_scratch_buffers()

    def _install_device_qsa_topk_hooks(self) -> None:
        """Snapshot per-layer QSA topk_indices on layers [27, 31, 35, 39] for v1.6.0 GPU-FP16 device QSA KV.

        Uses only ~2.1 MB/GPU persistent VRAM (4 x 64 x 2051 int32) for CUDA-graph-safe decode/verify
        and transient eager snapshots for long prefill steps (`M > tap_cap`); dense short-context
        (`clen <= 2048`) skips copying completely since CUDA iterates `0..clen-1` directly.
        """
        if self._dev_hooks_installed:
            return
        self._dev_hooks_installed = True
        tap_cap = max(64, self.max_num_reqs * BLK)
        self._dev_topk_bufs = []
        self._dev_topk_eager = [None] * NUM_LAYERS

        for li, attn_mod in enumerate(self.target_attn_mods):
            idx_mod = attn_mod.indexer
            width = int(getattr(idx_mod, "output_width", TOPK_MAX_DEFAULT))
            buf = torch.full((tap_cap, width), -1, dtype=torch.int32, device=self.device)
            self._dev_topk_bufs.append(buf)
            orig_fwd = idx_mod.forward

            def _make_idx_hook(orig_fn, dst_buf: torch.Tensor, slot_li: int):
                eager_list = self._dev_topk_eager

                def _hooked_indexer_forward(hidden_states, positions, out=None, select=True):
                    res = orig_fn(hidden_states, positions, out=out, select=select)
                    if select and isinstance(res, torch.Tensor) and res.ndim == 2:
                        n = int(res.shape[0])
                        w = min(int(res.shape[1]), int(dst_buf.shape[1]))
                        if n > 0 and w > 0:
                            if n <= int(dst_buf.shape[0]):
                                dst_buf[:n, :w].copy_(res[:, :w])
                                eager_list[slot_li] = None
                            elif not torch.cuda.is_current_stream_capturing():
                                eager_list[slot_li] = res.clone()
                    elif not select and not torch.cuda.is_current_stream_capturing():
                        eager_list[slot_li] = None
                    return res

                return _hooked_indexer_forward

            idx_mod.forward = _make_idx_hook(orig_fwd, buf, li)
        if self.tp_rank == 0:
            mb = sum(t.numel() * t.element_size() for t in self._dev_topk_bufs) / 1e6
            log.info(
                "q4sfuse.dfly2: installed v1.6.0 GPU-FP16 device QSA topk tap on layers %s (%.2f MB/GPU)",
                list(self.model.target_kv_layers) if self.model is not None else list(TARGET_KV_LAYERS),
                mb,
            )

    def _install_host_qsa_topk_hooks(self) -> None:
        """Snapshot per-layer QSA topk_indices on layers [27, 31, 35, 39] when using HostQSAKV fallback."""
        if self._fallback_hooks_installed:
            return
        self._fallback_hooks_installed = True
        max_tokens = int(self.vllm_config.scheduler_config.max_num_batched_tokens)
        self._fallback_topk_bufs = []

        for li, attn_mod in enumerate(self.target_attn_mods):
            width = int(getattr(getattr(attn_mod, "indexer", None), "output_width", TOPK_MAX_DEFAULT))
            buf = torch.full((max_tokens, width), -1, dtype=torch.int32, device=self.device)
            self._fallback_topk_bufs.append(buf)
            orig_fwd = attn_mod.host_kv_forward

            def _make_hook(orig_fn, dst_buf: torch.Tensor):
                def _hooked_host_kv_forward(
                    query, indices, table, requests, positions, lengths, output, gate, metadata=None
                ):
                    n = min(int(indices.shape[0]), int(dst_buf.shape[0]))
                    w = min(int(indices.shape[1]), int(dst_buf.shape[1]))
                    if n > 0 and w > 0:
                        dst_buf[:n, :w].copy_(indices[:n, :w])
                    return orig_fn(query, indices, table, requests, positions, lengths, output, gate, metadata=metadata)

                return _hooked_host_kv_forward

            attn_mod.host_kv_forward = _make_hook(orig_fwd, buf)

    @torch.no_grad()
    def _materialize_lm_head_fp16(self, lm_head: nn.Module) -> tuple[torch.Tensor, int, int] | None:
        """Return `(w_valid_fp16 [v_valid, H_DIM], v_valid, id_base)` from FP16 or GGUF Q8_0 lm_head."""
        sh = getattr(lm_head, "shard_indices", None)
        w = getattr(lm_head, "weight", None)
        if (
            w is not None
            and isinstance(w, torch.Tensor)
            and w.dim() == 2
            and int(w.shape[1]) == H_DIM
            and int(w.shape[0]) > 0
        ):
            if sh is not None:
                id_base = int(sh.org_vocab_start_index)
                v_valid = int(sh.org_vocab_end_index) - id_base
            else:
                v_valid = int(w.shape[0])
                id_base = self.tp_rank * v_valid
            return w[:v_valid].to(device=self.device, dtype=torch.float16).contiguous(), v_valid, id_base

        # Split-plane Q8_0 lm_head prepared by q4sfuse.gguf_dense.
        q_i8 = getattr(lm_head, "_q4s_q8_0_q", None)
        d_f16 = getattr(lm_head, "_q4s_q8_0_d", None)
        if (
            isinstance(q_i8, torch.Tensor)
            and isinstance(d_f16, torch.Tensor)
            and q_i8.dim() == 2
            and int(q_i8.shape[1]) == H_DIM
        ):
            if sh is not None:
                id_base = int(sh.org_vocab_start_index)
                v_valid = int(sh.org_vocab_end_index) - id_base
            else:
                v_valid = int(q_i8.shape[0])
                id_base = self.tp_rank * v_valid
            w_valid = torch.empty((v_valid, H_DIM), dtype=torch.float16, device=self.device)
            chunk = 8192
            for r0 in range(0, v_valid, chunk):
                r1 = min(r0 + chunk, v_valid)
                qc = q_i8[r0:r1].to(device=self.device, dtype=torch.float32).view(r1 - r0, H_DIM // 32, 32)
                dc = d_f16[r0:r1].to(device=self.device, dtype=torch.float32).unsqueeze(-1)
                w_valid[r0:r1].copy_((qc * dc).view(r1 - r0, H_DIM).half())
            return w_valid, v_valid, id_base

        # Raw GGUF lm_head fallback (when Q4S_GGUF_DENSE=0 or non-Q8_0 GGUF head).
        qw = getattr(lm_head, "qweight", None)
        qwt = getattr(lm_head, "qweight_type", None)
        if isinstance(qw, torch.Tensor) and qw.dim() == 2 and qwt is not None:
            weight_type = int(getattr(qwt, "weight_type", 0) or 0)
            if weight_type > 0:
                if sh is not None:
                    id_base = int(sh.org_vocab_start_index)
                    v_valid = int(sh.org_vocab_end_index) - id_base
                else:
                    v_valid = int(qw.shape[0])
                    id_base = self.tp_rank * v_valid
                from vllm.model_executor.layers.quantization.gguf import dequantize_gguf_rows

                w_valid = torch.empty((v_valid, H_DIM), dtype=torch.float16, device=self.device)
                chunk = 8192
                for r0 in range(0, v_valid, chunk):
                    r1 = min(r0 + chunk, v_valid)
                    w_valid[r0:r1].copy_(
                        dequantize_gguf_rows(
                            qw[r0:r1].contiguous(),
                            weight_type,
                            H_DIM,
                            dtype=torch.float16,
                        )
                    )
                return w_valid, v_valid, id_base
        return None

    @torch.no_grad()
    def _init_draft_lm_head(self) -> None:
        """Build draft-only W4-g32 lm_head (~71.5 MB/GPU) + 1-bit H_256 screen (~16.4 MB/GPU)."""
        if not self._use_w4_head or self.target_lm is None:
            return
        lm_head = getattr(self.target_lm, "lm_head", None)
        if lm_head is None:
            return
        mat = self._materialize_lm_head_fp16(lm_head)
        if mat is None:
            return
        w_valid, v_valid, id_base = mat

        ext = draft_screen_ext()
        packed, scales = ext.prepack_lm_head_w4(w_valid)
        self._lm_w4_packed = packed
        self._lm_w4_scales = scales
        self._lm_v_valid = v_valid
        self._lm_id_base = id_base
        self._screen_n_ctas = int(torch.cuda.get_device_properties(self.device).multi_processor_count)

        if self._use_screen and v_valid <= 65535 and self.draft_logits is None:
            dbits, scodes, rowf, rowpb = build_screen_codes(lambda s0, s1: w_valid[s0:s1], v_valid, self.device)
            self._screen_dbits = dbits
            self._screen_codes = scodes
            self._screen_rowf = rowf
            self._screen_rowpb = rowpb

        # Free temporary FP16 materialization if lm_head is quantized (GGUF Q8_0).
        if getattr(lm_head, "weight", None) is None:
            del w_valid
            torch.cuda.empty_cache()

        if self.tp_rank == 0:
            w4_mb = (packed.numel() * 4 + scales.numel() * 2) / 1e6
            sc_mb = (
                (self._screen_codes.numel() * 4 + self._screen_rowf.numel() * 8) / 1e6
                if self._screen_codes is not None
                else 0.0
            )
            log.info(
                "q4sfuse.dfly2: draft-only W4-g32 lm_head active (%.1f MB/GPU%s, V_local=%d, exact target verify)",
                w4_mb,
                f" + 1-bit 8xH_256 screen {sc_mb:.1f} MB/GPU (keep={self._screen_keep})" if sc_mb > 0 else "",
                v_valid,
            )

    def _init_fused_embed_ar(self) -> None:
        """Detect VocabParallelEmbedding matching lm_head shard for single-AR Stage C token+embed exchange."""
        self._can_fuse_emb_ar = False
        if not self._fuse_emb_ar or self.draft_logits is not None or self.tp_size <= 1 or self.target_lm is None:
            return
        emb_mod = getattr(self.target_lm.model, "embed_tokens", None)
        emb_w = getattr(emb_mod, "weight", None)
        emb_uva_ptr = getattr(emb_mod, "_sm70_uva_host_weight_ptr_gpu", None)
        emb_uva_rows = int(getattr(emb_mod, "_sm70_uva_vocab_rows", 0) or 0)
        emb_uva_hidden = int(getattr(emb_mod, "_sm70_uva_hidden_size", 0) or 0)
        emb_sh = getattr(emb_mod, "shard_indices", None)
        lm_head = getattr(self.target_lm, "lm_head", None)
        sh = getattr(lm_head, "shard_indices", None)

        has_gpu_emb = (
            emb_w is not None
            and emb_w.is_cuda
            and emb_w.dtype == torch.float16
            and emb_w.dim() == 2
            and emb_w.shape[0] > 0
            and emb_w.shape[1] == H_DIM
        )
        has_uva_emb = (
            isinstance(emb_uva_ptr, torch.Tensor)
            and emb_uva_ptr.is_cuda
            and emb_uva_ptr.dtype == torch.int64
            and emb_uva_ptr.numel() > 0
            and emb_uva_rows > 0
            and emb_uva_hidden == H_DIM
        )
        if (
            (has_gpu_emb or has_uva_emb)
            and sh is not None
            and emb_sh is not None
            and int(emb_sh.org_vocab_start_index) == int(sh.org_vocab_start_index)
            and int(emb_sh.org_vocab_end_index) >= int(sh.org_vocab_end_index)
            and not getattr(emb_mod, "num_added_embeddings", 0)
        ):
            if has_uva_emb:
                self._emb_w = (
                    emb_w if emb_w is not None else torch.empty((0, H_DIM), dtype=torch.float16, device=self.device)
                )
                self._emb_uva_ptr_gpu = emb_uva_ptr
                self._emb_vsize = emb_uva_rows
            else:
                assert emb_w is not None
                self._emb_w = emb_w.contiguous()
                self._emb_uva_ptr_gpu = None
                self._emb_vsize = int(self._emb_w.shape[0])
            self._emb_vstart = int(sh.org_vocab_start_index)
            self._can_fuse_emb_ar = True
            if self.tp_rank == 0:
                log.info(
                    "q4sfuse.dfly2: fused single-AR Stage C token+embed exchange active (src=%s)",
                    "uva_pinned" if has_uva_emb else "gpu_hbm",
                )

    def _alloc_scratch_buffers(self) -> None:
        dev = self.device
        B = self.max_num_reqs
        N8 = B * BLK
        assert self.model is not None
        qkv_out = (2 * NQ_LOCAL * HD + 2 * HD) if self.model.gated_q else (NQ_LOCAL * HD + 2 * HD)
        max_bs = max(64, B)

        bufs: dict[str, torch.Tensor] = {
            # Extracted per-request inputs
            "anchor_tok": torch.zeros(B, dtype=torch.int32, device=dev),
            "ctx_len": torch.zeros(B, dtype=torch.int32, device=dev),
            "ctx_len_8": torch.zeros(N8, dtype=torch.int32, device=dev),
            "anchor_pos": torch.zeros(B, dtype=torch.int32, device=dev),
            "prev_hidden": torch.zeros(B, H_DIM, dtype=torch.float16, device=dev),
            "req_slots": torch.zeros(B, dtype=torch.int32, device=dev),
            "last_tok_idx": torch.zeros(B, dtype=torch.int32, device=dev),
            "zero_row_idx": torch.zeros(B, dtype=torch.int32, device=dev),
            # Stage A
            "eh_in_local": torch.empty(B, H_DIM // 2, dtype=torch.float16, device=dev),
            # Stage B
            "h_block": torch.empty(N8, H_DIM, dtype=torch.float16, device=dev),
            "res_f32": torch.empty(N8, H_DIM, dtype=torch.float32, device=dev),
            "x_norm": torch.empty(N8, H_DIM, dtype=torch.float16, device=dev),
            "qkv_b": torch.empty(N8, qkv_out, dtype=torch.float16, device=dev),
            "q_b": torch.empty(N8, NQ_LOCAL, HD, dtype=torch.float16, device=dev),
            "k_blk_b": torch.empty(B, BLK, HD, dtype=torch.float16, device=dev),
            "v_blk_b": torch.empty(B, BLK, HD, dtype=torch.float16, device=dev),
            "attn_out_b": torch.empty(N8, NQ_LOCAL * HD, dtype=torch.float16, device=dev),
            "mlp_mid_b": torch.empty(N8, I_LOCAL, dtype=torch.float16, device=dev),
            # NVFP4 QSA split-K attention workspace (shared between Stage B and Stage C!)
            "nvfp4_po": torch.empty(max_bs * BLK * NQ_LOCAL * HD, dtype=torch.float32, device=dev),
            "nvfp4_plse": torch.empty(max_bs * BLK * NQ_LOCAL, dtype=torch.float32, device=dev),
            # HostQSAKV fallback buffers
            "o_ctx_b": torch.empty(N8, NQ_LOCAL, HD, dtype=torch.float16, device=dev),
            "lse_ctx_b": torch.empty(N8, NQ_LOCAL, dtype=torch.float32, device=dev),
            "o_ctx_c": torch.empty(B, NQ_LOCAL, HD, dtype=torch.float16, device=dev),
            # Stage C (hoisted W_mega_h + fused hc_out_in_c = [mid_c(512) | attn_out_c(1024)])
            "inp_c": torch.empty(B, 2 * H_DIM, dtype=torch.float16, device=dev),
            "h_norm_all": torch.empty(self.num_speculative_steps * B, H_DIM, dtype=torch.float16, device=dev),
            "mega_h_all": torch.empty(self.num_speculative_steps * B, HC_MEGA_OUT_LOCAL, dtype=torch.float16, device=dev),
            "e_norm_c": torch.empty(B, H_DIM, dtype=torch.float16, device=dev),
            "kv0_c": torch.empty(B, 2 * HD, dtype=torch.float16, device=dev),
            "mega_c": torch.empty(B, HC_MEGA_OUT_LOCAL, dtype=torch.float16, device=dev),
            "hc_out_in_c": torch.empty(B, HC_OUT_IN_LOCAL, dtype=torch.float16, device=dev),
            "q_c": torch.empty(B, NQ_LOCAL, HD, dtype=torch.float16, device=dev),
            "blk_k_c": torch.empty(B, BLK, HD, dtype=torch.float16, device=dev),
            "blk_v_c": torch.empty(B, BLK, HD, dtype=torch.float16, device=dev),
            "h_corr": torch.empty(B, H_DIM, dtype=torch.float16, device=dev),
            # Draft screen / W4 top-1 scratch
            "top1_pairs": torch.empty(B, 2, dtype=torch.float32, device=dev),
            "screen_cand": torch.empty(B * max(1024, self._screen_n_ctas * 16), dtype=torch.int32, device=dev),
            "w4_top1_v": torch.empty(B * self._screen_n_ctas, dtype=torch.float32, device=dev),
            "w4_top1_i": torch.empty(B * self._screen_n_ctas, dtype=torch.int32, device=dev),
            "slot_pos_tmp": torch.empty(B, dtype=torch.int32, device=dev),
        }
        self._bufs = bufs
        self._slot_idx_tensors = [torch.tensor(i, dtype=torch.int64, device=dev) for i in range(self.num_speculative_steps)]
        if self.tp_rank == 0:
            mb = sum(t.numel() * t.element_size() for t in bufs.values()) / 1e6
            log.info("q4sfuse.dfly2: preallocated %.1f MB scratch buffers (max_num_reqs=%d)", mb, B)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode, capture_context=None) -> None:
        self._cudagraph_mode = cudagraph_mode
        self._capture_context = capture_context

    def set_attn(self, model_state, kv_cache_config, block_tables, *extra) -> None:
        del extra
        self.model_state = model_state
        self.kv_cache_config = kv_cache_config
        self.block_tables = block_tables
        gids = []
        for m in self.target_attn_mods:
            lname = m.layer_name
            found = -1
            for gi, grp in enumerate(kv_cache_config.kv_cache_groups):
                if lname in grp.layer_names:
                    found = gi
                    break
            assert found >= 0, f"q4sfuse.dfly2: target QSA layer {lname} not found in kv_cache_groups"
            gids.append(found)
        self.target_kv_group_ids = gids
        if self.tp_rank == 0:
            log.info(
                "q4sfuse.dfly2: bound shared target QSA layers %s -> kv groups %s (0 extra draft KV groups)",
                [m.layer_name for m in self.target_attn_mods],
                gids,
            )

    def _get_nvfp4_state(self, layer_idx_in_list: int) -> Any | None:
        """Query `qsa_nvfp4.get_q4s_qsa_nvfp4_state(L, raw_pool_state=True)` for GPU-HBM NVFP4 KV."""
        if not use_nvfp4_kv() or self.model is None:
            return None
        try:
            from . import qsa_nvfp4

            getter = getattr(qsa_nvfp4, "get_q4s_qsa_nvfp4_state", None)
            if getter is None:
                return None
            target_l = self.model.target_kv_layers[layer_idx_in_list]
            try:
                st = getter(target_l, raw_pool_state=True)
            except TypeError:
                st = getter(target_l)
            if st is None:
                return None
            # Unwrap Q4SNvFp4DirectView if a caller/shim returned a view so we stay in GPU HBM
            raw_st = getattr(st, "state", None)
            if raw_st is not None and getattr(raw_st, "kv_nvfp4", None) is not None:
                st = raw_st
            kv = getattr(st, "kv_nvfp4", None)
            gs = getattr(st, "kv_gscale", None)
            tk = getattr(st, "last_topk_indices", None)
            if kv is not None and gs is not None and tk is not None:
                return st
        except Exception:
            return None
        return None

    def _resolve_topk_row_idx(self, state: Any, B: int) -> torch.Tensor | None:
        mode = str(getattr(state, "topk_indexed_by", "token") or "token").lower()
        if mode == "req_slot":
            return self._bufs["req_slots"][:B]
        if mode == "batch":
            return None
        return self._bufs["last_tok_idx"][:B]

    def _select_nvfp4_topk(self, state: Any, B: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return `(topk_indices, topk_row_idx)` safe for both CUDA-graph capture and large eager prefills."""
        if torch.cuda.is_current_stream_capturing():
            return state.last_topk_indices, self._resolve_topk_row_idx(state, B)
        active = getattr(state, "last_topk_active", None)
        topk = active if (active is not None and active.shape[0] > 0) else state.last_topk_indices
        # In eager dense short-context prefills larger than tap_cap, all rows share the identical
        # dense 0..2047 template -> index row 0 via static zero_row_idx to avoid OOB on large last_tok_idx.
        if getattr(state, "last_dense_flag", False) and int(topk.shape[0]) < int(
            getattr(state, "last_num_tokens", 0) or 0
        ):
            return topk, self._bufs["zero_row_idx"][:B]
        return topk, self._resolve_topk_row_idx(state, B)

    def _run_stage_b_attn(
        self,
        li: int,
        q_b: torch.Tensor,
        k_blk_b: torch.Tensor,
        v_blk_b: torch.Tensor,
        qkv_b: torch.Tensor,
        attn_out_b: torch.Tensor,
        B: int,
        skip_attn: bool,
    ) -> None:
        ext = dfly2_ops_ext()
        assert self.model is not None
        layer = self.model.layers[li]
        if skip_attn or self.block_tables is None:
            o_ctx = self._bufs["o_ctx_b"][: B * BLK]
            lse_ctx = self._bufs["lse_ctx_b"][: B * BLK]
            o_ctx.zero_()
            lse_ctx.fill_(float("-inf"))
            ext.stage_b_merge(
                o_ctx, lse_ctx, q_b, k_blk_b, v_blk_b, qkv_b, attn_out_b,
                SCALE, layer.gated_q, self.model.causal_intra_block, False,
            )
            return
        bt = self.block_tables.input_block_tables[self.target_kv_group_ids[li]][:B]
        ctx_len = self._bufs["ctx_len"][:B]

        # Path 1: GPU-resident NVFP4 QSA KV (Direct Mode & Pool Mode GPU-HBM hit + zero-copy miss!)
        nv_st = self._get_nvfp4_state(li)
        if nv_st is not None:
            topk_tbl, topk_ridx = self._select_nvfp4_topk(nv_st, B)
            p2g = getattr(nv_st, "phys_to_gpu", None)
            hkv = getattr(nv_st, "host_nvfp4", None) if p2g is not None else None
            hgs = getattr(nv_st, "host_gscale", None) if p2g is not None else None
            ext.stage_b_attn_nvfp4(
                q_b,
                k_blk_b,
                v_blk_b,
                qkv_b,
                nv_st.kv_nvfp4,
                nv_st.kv_gscale,
                bt,
                topk_tbl,
                topk_ridx,
                ctx_len,
                self._bufs["nvfp4_po"],
                self._bufs["nvfp4_plse"],
                attn_out_b,
                SCALE,
                layer.gated_q,
                self.model.causal_intra_block,
                skip_attn,
                bool(getattr(nv_st, "gscale_is_inv", False)),
                p2g,
                hkv,
                hgs,
            )
            return

        # Path 2: Native GPU-FP16 Device QSA KV (1Cat-vLLM v1.6.0 default!)
        target_attn = self.target_attn_mods[li] if self.target_attn_mods else None
        kv_dev = getattr(target_attn, "kv_cache", None) if target_attn is not None else None
        if (
            kv_dev is not None
            and isinstance(kv_dev, torch.Tensor)
            and kv_dev.numel() > 0
            and kv_dev.is_cuda
            and kv_dev.dtype == torch.float16
            and not getattr(target_attn, "host_kv_enabled", False)
        ):
            if torch.cuda.is_current_stream_capturing() or self._dev_topk_eager[li] is None:
                tk_tbl = self._dev_topk_bufs[li] if li < len(self._dev_topk_bufs) else None
            else:
                tk_tbl = self._dev_topk_eager[li]
            ext.stage_b_attn_fp16(
                q_b,
                k_blk_b,
                v_blk_b,
                qkv_b,
                kv_dev,
                bt,
                tk_tbl,
                self._bufs["last_tok_idx"][:B],
                ctx_len,
                self._bufs["nvfp4_po"],
                self._bufs["nvfp4_plse"],
                attn_out_b,
                SCALE,
                layer.gated_q,
                self.model.causal_intra_block,
                skip_attn,
            )
            return

        # Path 3: Fallback to 1Cat's HostQSAKV (int8_per_token_head / fp8_e4m3)
        o_ctx = self._bufs["o_ctx_b"][: B * BLK]
        lse_ctx = self._bufs["lse_ctx_b"][: B * BLK]
        if skip_attn or target_attn is None or getattr(target_attn, "host_kv", None) is None:
            o_ctx.zero_()
            lse_ctx.fill_(float("-inf"))
            ext.stage_b_merge(
                o_ctx, lse_ctx, q_b, k_blk_b, v_blk_b, qkv_b, attn_out_b,
                SCALE, layer.gated_q, self.model.causal_intra_block, False,
            )
            return

        from vllm.models.qwen4_exp.nvidia.ops.host_kv_attention import host_qsa_attention

        target_attn = self.target_attn_mods[li]
        topk_snap = self._fallback_topk_bufs[li]
        last_idx = self._bufs["last_tok_idx"][:B].clamp_min(0)
        # Repeat each request's anchor topk row 8x for the 8 block slots
        idx_b = topk_snap.index_select(0, last_idx)  # [B, W]
        idx_8 = idx_b.unsqueeze(1).expand(B, BLK, -1).reshape(B * BLK, -1).contiguous()
        reqs_8 = torch.arange(B, dtype=torch.int32, device=self.device).repeat_interleave(BLK)
        pos_8 = (ctx_len - 1).clamp_min(0).to(torch.int64).repeat_interleave(BLK)
        host_qsa_attention(
            q_b,
            target_attn.host_kv,
            idx_8,
            bt,
            reqs_8,
            pos_8,
            ctx_len,
            o_ctx,
            gate=None,
            lse=lse_ctx,
        )
        # 1Cat's host_qsa_attention writes base-2 LSE -> set lse_is_log2=True!
        ext.stage_b_merge(
            o_ctx, lse_ctx, q_b, k_blk_b, v_blk_b, qkv_b, attn_out_b,
            SCALE, layer.gated_q, self.model.causal_intra_block, True,
        )

    def _run_stage_c_attn(
        self,
        q_c: torch.Tensor,
        blk_k_c: torch.Tensor,
        blk_v_c: torch.Tensor,
        gate_raw: torch.Tensor,
        attn_out_c: torch.Tensor,
        slot: int,
        B: int,
        skip_attn: bool,
    ) -> None:
        ext = dfly2_ops_ext()
        assert self.model is not None
        li = NUM_LAYERS - 1  # Target L39
        if skip_attn or self.block_tables is None:
            o_ctx = self._bufs["o_ctx_c"][:B]
            o_ctx.zero_()
            ext.stage_c_combine(
                o_ctx,
                q_c,
                blk_k_c,
                blk_v_c,
                gate_raw,
                self.model.hc_block_gate_bias,
                self.model.hc_block_rel_bias,
                self.model.hc_block_sink,
                attn_out_c,
                slot,
                SCALE,
            )
            return
        bt = self.block_tables.input_block_tables[self.target_kv_group_ids[li]][:B]
        ctx_len = self._bufs["ctx_len"][:B]

        # Path 1: GPU-resident NVFP4 QSA KV (Direct Mode & Pool Mode GPU-HBM hit + zero-copy miss!)
        nv_st = self._get_nvfp4_state(li)
        if nv_st is not None:
            topk_tbl, topk_ridx = self._select_nvfp4_topk(nv_st, B)
            p2g = getattr(nv_st, "phys_to_gpu", None)
            hkv = getattr(nv_st, "host_nvfp4", None) if p2g is not None else None
            hgs = getattr(nv_st, "host_gscale", None) if p2g is not None else None
            ext.stage_c_attn_nvfp4(
                q_c,
                blk_k_c,
                blk_v_c,
                gate_raw,
                self.model.hc_block_gate_bias,
                self.model.hc_block_rel_bias,
                self.model.hc_block_sink,
                nv_st.kv_nvfp4,
                nv_st.kv_gscale,
                bt,
                topk_tbl,
                topk_ridx,
                ctx_len,
                self._bufs["nvfp4_po"],
                self._bufs["nvfp4_plse"],
                attn_out_c,
                slot,
                SCALE,
                skip_attn,
                bool(getattr(nv_st, "gscale_is_inv", False)),
                p2g,
                hkv,
                hgs,
            )
            return

        # Path 2: Native GPU-FP16 Device QSA KV (1Cat-vLLM v1.6.0 default!)
        target_attn = self.target_attn_mods[li] if self.target_attn_mods else None
        kv_dev = getattr(target_attn, "kv_cache", None) if target_attn is not None else None
        if (
            kv_dev is not None
            and isinstance(kv_dev, torch.Tensor)
            and kv_dev.numel() > 0
            and kv_dev.is_cuda
            and kv_dev.dtype == torch.float16
            and not getattr(target_attn, "host_kv_enabled", False)
        ):
            if torch.cuda.is_current_stream_capturing() or self._dev_topk_eager[li] is None:
                tk_tbl = self._dev_topk_bufs[li] if li < len(self._dev_topk_bufs) else None
            else:
                tk_tbl = self._dev_topk_eager[li]
            ext.stage_c_attn_fp16(
                q_c,
                blk_k_c,
                blk_v_c,
                gate_raw,
                self.model.hc_block_gate_bias,
                self.model.hc_block_rel_bias,
                self.model.hc_block_sink,
                kv_dev,
                bt,
                tk_tbl,
                self._bufs["last_tok_idx"][:B],
                ctx_len,
                self._bufs["nvfp4_po"],
                self._bufs["nvfp4_plse"],
                attn_out_c,
                slot,
                SCALE,
                skip_attn,
            )
            return

        # Path 3: Fallback to 1Cat's HostQSAKV
        o_ctx = self._bufs["o_ctx_c"][:B]
        if skip_attn or target_attn is None or getattr(target_attn, "host_kv", None) is None:
            o_ctx.zero_()
        else:
            from vllm.models.qwen4_exp.nvidia.ops.host_kv_attention import host_qsa_attention

            target_attn = self.target_attn_mods[li]
            topk_snap = self._fallback_topk_bufs[li]
            last_idx = self._bufs["last_tok_idx"][:B].clamp_min(0)
            idx_b = topk_snap.index_select(0, last_idx).contiguous()
            reqs_b = torch.arange(B, dtype=torch.int32, device=self.device)
            pos_b = (ctx_len - 1).clamp_min(0).to(torch.int64)
            host_qsa_attention(
                q_c,
                target_attn.host_kv,
                idx_b,
                bt,
                reqs_b,
                pos_b,
                ctx_len,
                o_ctx,
                gate=None,
                lse=None,
            )
        ext.stage_c_combine(
            o_ctx,
            q_c,
            blk_k_c,
            blk_v_c,
            gate_raw,
            self.model.hc_block_gate_bias,
            self.model.hc_block_rel_bias,
            self.model.hc_block_sink,
            attn_out_c,
            slot,
            SCALE,
        )

    def _local_top1_pair(self, h_corr: torch.Tensor, B: int) -> torch.Tensor | None:
        """Compute rank-local `(best_score_f32, global_tok_f32) [B, 2]` with zero TP comms."""
        if self._lm_w4_packed is not None and self._lm_w4_scales is not None:
            pairs = self._bufs["top1_pairs"][:B]
            ext = draft_screen_ext()
            if self._screen_codes is not None:
                ext.screen_rerank_w4(
                    h_corr,
                    self._screen_dbits,
                    self._screen_codes,
                    self._screen_rowf,
                    self._screen_rowpb,
                    self._bufs["screen_cand"],
                    self._lm_w4_packed,
                    self._lm_w4_scales,
                    pairs,
                    self._lm_v_valid,
                    self._lm_id_base,
                    self._screen_n_ctas,
                    self._screen_keep,
                )
            else:
                ext.w4_lm_head_top1(
                    h_corr,
                    self._lm_w4_packed,
                    self._lm_w4_scales,
                    self._bufs["w4_top1_v"],
                    self._bufs["w4_top1_i"],
                    pairs,
                    self._lm_v_valid,
                    self._lm_id_base,
                    self._screen_n_ctas,
                )
            return pairs
        return None

    def _top1_draft_token(self, h_corr: torch.Tensor, B: int, slot_idx: int) -> torch.Tensor:
        if self.draft_logits is not None:
            from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

            logits = self.target_lm.compute_logits(h_corr)
            pos = self._bufs["slot_pos_tmp"][:B]
            pos.copy_(self._bufs["anchor_pos"][:B]).add_(slot_idx)
            return gumbel_sample(
                logits,
                self._bufs["req_slots"][:B],
                self.temperature,
                self.seeds,
                pos,
                apply_temperature=True,
                is_drafting=True,
                output_processed_logits=self.draft_logits,
                output_processed_logits_col=self._slot_idx_tensors[slot_idx],
                use_fp64=self.use_fp64_gumbel,
            )

        pairs = self._local_top1_pair(h_corr, B)
        if pairs is not None:
            lp = getattr(self.target_lm, "logits_processor", None)
            if lp is not None and hasattr(lp, "_maybe_custom_top1_argmax"):
                custom = lp._maybe_custom_top1_argmax(pairs)
                if custom is not None:
                    return custom
            from vllm.distributed import tensor_model_parallel_all_gather

            gathered = tensor_model_parallel_all_gather(pairs, dim=-1).view(B, self.tp_size, 2)
            return (
                gathered[:, :, 1]
                .gather(dim=-1, index=gathered[:, :, 0].argmax(dim=-1, keepdim=True))
                .squeeze(-1)
                .to(torch.int64)
            )
        return self.target_lm.get_top_tokens(h_corr)

    def _run_dfly2_core(self, B: int, K_active: int, skip_attn: bool = False) -> None:
        """Execute full Q4S DFly2-KV draft step (Stage A + B + C + lm_head) on static buffers."""
        from vllm.distributed import tensor_model_parallel_all_reduce

        ext = dfly2_ops_ext()
        m = self.model
        assert m is not None and self.target_lm is not None
        bufs = self._bufs
        N8 = B * BLK
        use_dp = bool(dp_ready() and N8 <= tp4_dp_ext().max_rows())

        anchor_tok = bufs["anchor_tok"][:B]
        anchor_pos = bufs["anchor_pos"][:B]
        prev_hidden = bufs["prev_hidden"][:B]

        # ---- Stage A: anchor embedding + mtp_fusion + 8-token block init + Layer 0 input_ln ----
        e0 = self.target_lm.model.embed_tokens(anchor_tok)  # [B, 2048] fp16
        eh_in = bufs["eh_in_local"][:B]
        res_f32 = bufs["res_f32"][:N8]
        x_norm = bufs["x_norm"][:N8]
        ext.stage_a_prep(prev_hidden, e0, m.mtp_hnorm, m.mtp_enorm, eh_in, self.tp_rank, EPS)
        if use_dp and hasattr(m.eh_proj, "forward_dp"):
            m.eh_proj.forward_dp(eh_in)
            tp4_dp_ext().recv_stage_a_fuse_norm(
                e0, m.mtp_gate, m.mask_embedding, m.layers[0].input_ln,
                res_f32, x_norm, m.stage_a_add_anchor_res, EPS,
            )
        else:
            eh_out = torch.empty((B, H_DIM), dtype=torch.float16, device=self.device)
            m.eh_proj.forward_into(eh_in, eh_out)
            eh_red = tensor_model_parallel_all_reduce(eh_out)
            h_block = bufs["h_block"][:N8]
            ext.stage_a_fuse_norm(
                e0, eh_red, m.mtp_gate, m.mask_embedding, m.layers[0].input_ln,
                h_block, res_f32, x_norm, m.stage_a_add_anchor_res, EPS,
            )

        # ---- Stage B: 4x block-parallel backbone layers reading target QSA layers [27, 31, 35, 39] ----
        qkv_b = bufs["qkv_b"][:N8]
        q_b = bufs["q_b"][:N8]
        k_blk_b = bufs["k_blk_b"][:B]
        v_blk_b = bufs["v_blk_b"][:B]
        attn_out_b = bufs["attn_out_b"][:N8]
        mlp_mid_b = bufs["mlp_mid_b"][:N8]

        for li in range(NUM_LAYERS):
            layer = m.layers[li]
            layer.qkv_proj.forward_into(x_norm, qkv_b)
            ext.stage_b_qk_prep(qkv_b, anchor_pos, layer.q_norm, layer.k_norm, q_b, k_blk_b, v_blk_b, layer.gated_q, EPS)
            self._run_stage_b_attn(li, q_b, k_blk_b, v_blk_b, qkv_b, attn_out_b, B, skip_attn=skip_attn)

            if use_dp and hasattr(layer.o_proj, "forward_dp"):
                layer.o_proj.forward_dp(attn_out_b)
                tp4_dp_ext().recv_gemma_rmsnorm_res(res_f32, layer.post_ln, EPS, x_norm, res_f32)
            else:
                o_part = torch.empty((N8, H_DIM), dtype=torch.float16, device=self.device)
                layer.o_proj.forward_into(attn_out_b, o_part)
                o_red = tensor_model_parallel_all_reduce(o_part)
                ext.gemma_rmsnorm_res(o_red, res_f32, layer.post_ln, x_norm, EPS)

            next_ln = m.layers[li + 1].input_ln if li < NUM_LAYERS - 1 else m.final_norm
            if use_dp and isinstance(layer.mlp, W4GatedMLP):
                layer.mlp.forward_dp(x_norm, mlp_mid_b)
                tp4_dp_ext().recv_gemma_rmsnorm_res(res_f32, next_ln, EPS, x_norm, res_f32)
            else:
                mlp_part = torch.empty((N8, H_DIM), dtype=torch.float16, device=self.device)
                layer.mlp.forward_into(x_norm, mlp_mid_b, mlp_part)
                mlp_red = tensor_model_parallel_all_reduce(mlp_part)
                ext.gemma_rmsnorm_res(mlp_red, res_f32, next_ln, x_norm, EPS)

        h_bb = x_norm  # [B*8, 2048] fp16

        # ---- Stage C Init: batched norm h_bb[0..K_active] + e0, slot-0 KV, hoist W_mega_h ----
        inp0_c = bufs["inp_c"][:B]
        h_norm_all = bufs["h_norm_all"][: K_active * B].view(K_active, B, H_DIM)
        mega_h_all = bufs["mega_h_all"][: K_active * B].view(K_active, B, HC_MEGA_OUT_LOCAL)
        e_norm_c = bufs["e_norm_c"][:B]
        kv0_c = bufs["kv0_c"][:B]
        blk_k_c = bufs["blk_k_c"][:B]
        blk_v_c = bufs["blk_v_c"][:B]

        ext.stage_c_prep_init(h_bb, e0, m.hc_hidden_norm, m.hc_embed_norm, h_norm_all, e_norm_c, inp0_c, K_active, EPS)
        m.hc_kv0_proj.forward_into(inp0_c, kv0_c)
        ext.stage_c_slot0_kv(kv0_c, anchor_pos, m.hc_k_blk_norm, blk_k_c, blk_v_c, EPS)
        m.hc_mega_h.forward_into(h_norm_all.view(K_active * B, H_DIM), mega_h_all.view(K_active * B, HC_MEGA_OUT_LOCAL))

        # ---- Stage C: Autoregressive AttentiveCorrection slots 1..K_active (k = 0..6) ----
        mega_c = bufs["mega_c"][:B]
        gate_raw = mega_c[:, HC_GATE_RAW_OFF : HC_GATE_RAW_OFF + NQ_LOCAL]
        hc_out_in_c = bufs["hc_out_in_c"][:B]
        mid_c = hc_out_in_c[:, :HC_I_LOCAL]
        attn_out_c = hc_out_in_c[:, HC_I_LOCAL:]
        q_c = bufs["q_c"][:B]
        h_corr = bufs["h_corr"][:B]

        use_dp_emb = bool(self._can_fuse_emb_ar and use_dp and self.tp_size == 4 and B <= 64)

        for slot in range(1, K_active + 1):
            m.hc_mega_e.forward_add_into(e_norm_c, mega_h_all[slot - 1], mega_c)
            ext.stage_c_qk_silu(
                mega_c, anchor_pos, m.hc_q_norm, m.hc_k_blk_norm,
                q_c, blk_k_c, blk_v_c, mid_c, slot, EPS,
            )
            self._run_stage_c_attn(q_c, blk_k_c, blk_v_c, gate_raw, attn_out_c, slot, B, skip_attn=skip_attn)

            if use_dp and hasattr(m.hc_out_proj, "forward_dp"):
                m.hc_out_proj.forward_dp(hc_out_in_c)
                tp4_dp_ext().recv_add_slot_residual(h_bb, h_corr, slot)
            else:
                delta_c = torch.empty((B, H_DIM), dtype=torch.float16, device=self.device)
                m.hc_out_proj.forward_into(hc_out_in_c, delta_c)
                delta_red = tensor_model_parallel_all_reduce(delta_c)
                ext.add_slot_residual(h_bb, delta_red, h_corr, slot)

            pairs = self._local_top1_pair(h_corr, B) if (slot < K_active and use_dp_emb) else None
            if pairs is not None:
                assert self._emb_w is not None
                ext.pick_pack_direct_push(
                    pairs, self._emb_w, self._emb_uva_ptr_gpu, self._emb_vsize,
                    m.hc_embed_norm, self._emb_vstart, EPS, *dp_handles(),
                )
                tp4_dp_ext().recv_unpack_tok_and_e(self.draft_tokens, e_norm_c, slot - 1)
            else:
                tok = self._top1_draft_token(h_corr, B, slot - 1)
                self.draft_tokens[:B, slot - 1].copy_(tok)
                if slot < K_active:
                    e_prev = self.target_lm.model.embed_tokens(tok.to(torch.int32))
                    ext.stage_c_norm_e(e_prev, m.hc_embed_norm, e_norm_c, EPS)

    def _build_capture_buckets(self) -> list[int]:
        base = [b for b in (1, 2, 4, 6, 8, 10, 12, 16) if b <= self.max_num_reqs]
        if self.max_num_reqs > 16:
            b = 24
            while b < self.max_num_reqs:
                base.append(b)
                b = b + 8 if b < 32 else b * 2
        if self.max_num_reqs not in base:
            base.append(self.max_num_reqs)
        return sorted(set(base))

    def _active_k_for(self, num_reqs: int) -> int:
        if self._spec_k_cfg is None:
            return self.num_speculative_steps
        from . import spec_k as _spec_k
        return _spec_k.k_for(num_reqs, self.num_speculative_steps, self._spec_k_cfg)

    def capture(self, captured_attn_states=None) -> None:
        del captured_attn_states
        if not self._use_graphs or self.draft_logits is not None:
            return
        if self._cudagraph_mode is not None and getattr(CUDAGraphMode, "NONE", None) == self._cudagraph_mode:
            return

        from . import spec_k as _spec_k
        pairs: list[tuple[int, int]] = []
        self._capture_counts_by_k = {}
        if self._spec_k_cfg is not None:
            rng = _spec_k.ranges(self._spec_k_cfg, self.num_speculative_steps, self.max_num_reqs)
            for k_val, lo, hi in rng:
                if k_val <= 0:
                    continue
                counts = _spec_k.capture_counts(lo, hi)
                prev = self._capture_counts_by_k.get(k_val, [])
                merged = sorted(set(prev) | set(counts))
                self._capture_counts_by_k[k_val] = merged
            for k_val, counts in self._capture_counts_by_k.items():
                for b in counts:
                    pairs.append((b, k_val))
            self._capture_counts = sorted({b for b, _ in pairs})
        else:
            self._capture_counts = self._build_capture_buckets()
            k_val = self.num_speculative_steps
            self._capture_counts_by_k[k_val] = list(self._capture_counts)
            pairs = [(b, k_val) for b in self._capture_counts]

        if not pairs:
            return

        # Zero static inputs for safe capture (ctx_len=0 -> valid intra-block attention)
        for name in ("anchor_tok", "ctx_len", "ctx_len_8", "anchor_pos", "prev_hidden", "req_slots", "last_tok_idx"):
            self._bufs[name].zero_()

        from vllm.distributed.parallel_state import graph_capture

        ordered = sorted(pairs, key=lambda bk: (bk[0], bk[1]), reverse=True)
        for b, k_val in ordered:
            self._run_dfly2_core(b, k_val, skip_attn=False)
        torch.cuda.synchronize(self.device)

        self._graph_pool = torch.cuda.graph_pool_handle()
        with graph_capture(device=self.device, context=self._capture_context) as ctx:
            for b, k_val in ordered:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._graph_pool, stream=ctx.stream):
                    self._run_dfly2_core(b, k_val, skip_attn=False)
                self._graphs[(b, k_val)] = g
        torch.cuda.synchronize(self.device)
        if self.tp_rank == 0:
            log.info(
                "q4sfuse.dfly2: captured %d FULL CUDA graphs (buckets_by_k=%s)",
                len(self._graphs),
                self._capture_counts_by_k,
            )
        if self._sparse_target_enabled and self.draft_logits is None:
            try:
                from vllm.v1.worker.gpu.spec_decode import sm70_sparse_target as _st
                _st.maybe_warmup_sparse_target(self)
            except Exception as exc:  # noqa: BLE001
                log.debug("q4sfuse.dfly2: sparse target warmup skipped (%s)", exc)

    def _pick_graph_b(self, num_reqs: int, k: int) -> int | None:
        if self.draft_logits is not None or not self._graphs:
            return None
        counts = self._capture_counts_by_k.get(k, self._capture_counts)
        for b in counts:
            if b >= num_reqs and (b, k) in self._graphs:
                return b
        return None

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states: torch.Tensor,
        aux_hidden_states,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        num_tokens_across_dp=None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs=None,
        is_profile: bool = False,
        output_copy_event=None,
        sampled_token_ids_cpu=None,
        num_sampled_tokens_cpu=None,
        all_token_ids_cpu=None,
        active_spec_steps: int | None = None,
    ) -> torch.Tensor:
        del attn_metadata, slot_mappings, aux_hidden_states, num_tokens_across_dp
        del mm_inputs, output_copy_event, sampled_token_ids_cpu, num_sampled_tokens_cpu, all_token_ids_cpu

        num_reqs = int(input_batch.num_reqs)
        k = self._active_k_for(num_reqs)
        if active_spec_steps is not None:
            k = min(k, int(active_spec_steps))
        self._last_k = k

        if num_reqs <= 0 or k <= 0:
            return self.draft_tokens[:num_reqs]

        if is_profile or skip_attn_for_dummy_run:
            b_run = min(num_reqs, self.max_num_reqs)
            for name in ("anchor_tok", "ctx_len", "anchor_pos", "prev_hidden", "last_tok_idx"):
                self._bufs[name][:b_run].zero_()
            self._bufs["ctx_len_8"][: b_run * BLK].zero_()
            self._run_dfly2_core(b_run, k, skip_attn=True)
            return self.draft_tokens[:num_reqs]

        if self.draft_logits is not None:
            self.temperature.copy_(temperature)
            self.seeds.copy_(seeds)

        # Prefer exact post-hyper_connection_mixer [M, 2048] hidden state when available
        hid = last_hidden_states
        if (
            hid.shape[-1] != H_DIM
            and self._last_post_hc_hidden is not None
            and self._last_post_hc_hidden.shape[0] >= hid.shape[0]
            and self._last_post_hc_hidden.shape[-1] == H_DIM
        ):
            hid = self._last_post_hc_hidden[: hid.shape[0]]

        has_eager_topk = any(t is not None for t in self._dev_topk_eager)
        nv_eager_states: list[Any] = []
        if use_nvfp4_kv():
            for li in range(NUM_LAYERS):
                nv_st = self._get_nvfp4_state(li)
                if nv_st is not None:
                    cap = int(nv_st.last_topk_indices.shape[0])
                    act = getattr(nv_st, "last_topk_active", None)
                    is_ext = (
                        act is not None
                        and act.data_ptr() != nv_st.last_topk_indices.data_ptr()
                    )
                    if is_ext or int(getattr(nv_st, "last_num_tokens", 0) or 0) > cap:
                        has_eager_topk = True
                        nv_eager_states.append(nv_st)
        b_graph = None if (dummy_run or has_eager_topk) else self._pick_graph_b(num_reqs, k)
        b_pad = b_graph if b_graph is not None else num_reqs

        dfly2_ops_ext().extract_inputs(
            input_batch.query_start_loc,
            input_batch.seq_lens,
            input_batch.idx_mapping,
            input_batch.positions,
            hid,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            self._bufs["anchor_tok"],
            self._bufs["ctx_len"],
            self._bufs["ctx_len_8"],
            self._bufs["anchor_pos"],
            self._bufs["prev_hidden"],
            self._bufs["req_slots"],
            self._bufs["last_tok_idx"],
            num_reqs,
            b_pad,
            self.max_model_len,
        )

        if b_graph is not None:
            self._graphs[(b_graph, k)].replay()
            if ("graph", b_graph, k) not in _SEEN and self.tp_rank == 0 and len(_SEEN) < 32:
                _SEEN.add(("graph", b_graph, k))
                log.info("q4sfuse.dfly2: FULL graph replay B=%d (pad=%d) K=%d", num_reqs, b_graph, k)
        else:
            self._run_dfly2_core(b_pad, k, skip_attn=False)
            if has_eager_topk:
                for i_li in range(len(self._dev_topk_eager)):
                    self._dev_topk_eager[i_li] = None
                for nv_st in nv_eager_states:
                    nv_st.last_topk_active = None
                    nv_st.last_num_tokens = 0
            if ("eager", b_pad, k) not in _SEEN and self.tp_rank == 0 and len(_SEEN) < 32:
                _SEEN.add(("eager", b_pad, k))
                log.info("q4sfuse.dfly2: eager run B=%d K=%d (dummy=%s, eager_topk=%s)", b_pad, k, dummy_run, has_eager_topk)

        return self.draft_tokens[:num_reqs]


# =================================================================================================
# Plugin Installation Hook (Callable by Coordinator / __init__.py)
# =================================================================================================
def install() -> None:
    """Install Q4SDFly2Speculator hook onto vLLM when Q4S_DFLY2_CKPT or Q4S_DFLY2_SYNTHETIC_TEST is set."""
    if not enabled():
        return
    from vllm.v1.worker.gpu import model_runner as MR
    from vllm.v1.worker.gpu import spec_decode as SD

    if getattr(SD, "_q4s_dfly2_patched", False):
        return

    orig_init = SD.init_speculator

    def _init_speculator(vllm_config: VllmConfig, device: torch.device):
        sc = vllm_config.speculative_config
        if sc is not None and sc.method == "mtp" and enabled():
            src = os.path.basename(ckpt_path().rstrip("/")) if ckpt_path() else "SYNTHETIC_TEST"
            log.info(
                "q4sfuse.dfly2: replacing EagleSpeculator/Qwen4ExpMTP with Q4SDFly2Speculator (%s, K=%d, 0 B draft KV)",
                src,
                sc.num_speculative_tokens,
            )
            return Q4SDFly2Speculator(vllm_config, device)
        return orig_init(vllm_config, device)

    SD.init_speculator = _init_speculator
    MR.init_speculator = _init_speculator

    # Default DCP=1 under Q4S DFly2-KV so all 4 TP ranks read their local QSA NVFP4 KV with zero DCP comms
    try:
        import vllm.sm70_profiles.auto_profile as ap

        if not getattr(ap.resolve_sm70_auto_profile, "_q4s_dfly2_dcp1", False):
            orig_resolve = ap.resolve_sm70_auto_profile

            def _wrapped_resolve(engine_args: Any, model_config: Any, *args: Any, **kwargs: Any):
                report = orig_resolve(engine_args, model_config, *args, **kwargs)
                if _is_q4s_config(getattr(model_config, "hf_config", None)) and enabled():
                    explicit_flags, _ = ap._extract_explicit_cli_flags(kwargs.get("argv"))
                    if "decode_context_parallel_size" not in explicit_flags:
                        engine_args.decode_context_parallel_size = 1
                        report.applied_defaults["decode_context_parallel_size"] = 1
                return report

            _wrapped_resolve._q4s_dfly2_dcp1 = True  # type: ignore[attr-defined]
            ap.resolve_sm70_auto_profile = _wrapped_resolve
    except Exception as exc:  # noqa: BLE001
        log.debug("q4sfuse.dfly2: auto_profile DCP=1 hook skipped (%s)", exc)

    # Disable EntMTP-Async depth shrinkage by default (Stage B is block-parallel over all 7 slots)
    if (os.environ.get("Q4S_DFLY2_ADAPTIVE_MTP", "0") or "0").strip() == "0":
        try:
            from vllm.v1.core.sched.async_scheduler import AsyncScheduler

            if not getattr(AsyncScheduler, "_q4s_dfly2_no_amtp", False):
                orig_as_init = AsyncScheduler.__init__

                def _dfly2_as_init(self, *args, **kwargs):
                    orig_as_init(self, *args, **kwargs)
                    if getattr(self, "_adaptive_mtp", False):
                        self._adaptive_mtp = False
                        log.info("q4sfuse.dfly2: disabled EntMTP-Async shrinkage (keeping fixed K)")

                AsyncScheduler.__init__ = _dfly2_as_init
                AsyncScheduler._q4s_dfly2_no_amtp = True
        except Exception as exc:  # noqa: BLE001
            log.debug("q4sfuse.dfly2: could not disable EntMTP-Async (%r)", exc)

    SD._q4s_dfly2_patched = True
    log.info("q4sfuse.dfly2: installed Q4SDFly2Speculator hook (ckpt=%s)", ckpt_path() or "SYNTHETIC_TEST")


# Alias matching q27fuse.dfly2.apply() convention
apply = install


# =================================================================================================
# Standalone Unit Test, Parity Verification & Microbenchmark (Callable on GPU 0!)
# =================================================================================================
def _py_dequant_nvfp4_rows(kv_u8: torch.Tensor, gscale: torch.Tensor) -> torch.Tensor:
    """Pure FP32 PyTorch reference decoder for `[N, 144] uint8` + `[N] fp32` NVFP4 KV."""
    n = int(kv_u8.shape[0])
    dev = kv_u8.device
    codes = kv_u8[:, :128].to(torch.int64)
    sc_u8 = kv_u8[:, 128:144].to(torch.int32) & 0x7F
    sc_u8 = torch.where(sc_u8 == 0x7F, torch.full_like(sc_u8, 0x7E), sc_u8)
    # Exact UE4M3FN via FP16 shift trick
    sc_f = (sc_u8 << 7).to(torch.uint16).view(torch.float16).float() * 256.0
    lut = _E2M1_LUT.to(dev)
    vals = torch.empty((n, HD), dtype=torch.float32, device=dev)
    vals[:, 0::2] = lut[codes & 0x0F]
    vals[:, 1::2] = lut[(codes >> 4) & 0x0F]
    return (vals.view(n, 16, 16) * (sc_f * gscale[:, None]).unsqueeze(-1)).reshape(n, HD)


@torch.no_grad()
def verify_synthetic_unit_test(
    device: str | torch.device = "cuda:0",
    ctx_len_total: int = 20000,
    topk_width: int = TOPK_MAX_DEFAULT,
    block_size: int = 16,
    bench_iters: int = 50,
) -> dict[str, Any]:
    """Comprehensive standalone GPU verification & latency microbenchmark for Q4S DFly2-KV.

    Verifies:
      1. Exact parameter count (~318.9M with 2 KV heads, ~323.1M with 4 KV heads).
      2. Stage B `stage_b_attn_nvfp4` parity vs FP32 PyTorch reference across B in {1, 4, 8},
         L = 20,000 (2,051 selected context tokens + 8 intra-block tokens), gated & ungated Q,
         bidirectional & causal intra-block masks, and empty-context (ctx_len=0) edge case.
      3. Stage C `stage_c_attn_nvfp4` parity vs FP32 PyTorch reference across B in {1, 4, 8},
         L = 20,000 (2,051 selected tokens + causal [0..slot] for slot in 1..7).
      4. Rotated 1-bit `draftscreen` (`8 x H_256`) + W4-g32 rerank vs exact W4-g32 top-1 (`V_local=62080`).
      5. Full Stage A + Stage B (4 layers) + Stage C (7 slots) + W4/screen `lm_head` CUDA-graph
         capture & replay parity across B in {1, 2, 4, 8}.
      6. End-to-end draft step latency microbenchmark (ms) for B in {1, 2, 4, 8}.
    """
    dev = torch.device(device)
    assert torch.cuda.is_available(), "CUDA GPU required for verify_synthetic_unit_test"
    torch.cuda.set_device(dev)

    ops = dfly2_ops_ext()
    w4 = dfly2_w4_ext()
    scr = draft_screen_ext()
    del w4

    results: dict[str, Any] = {}

    # ---- 1. Exact Parameter Count Breakdown ----
    sd, cfg = build_synthetic_q4s_dfly2_state_dict(gated_q=True, split_mtp_fusion=True, nkv_heads=NKV_FULL)
    p_stage_a = sum(t.numel() for k, t in sd.items() if k.startswith("mtp_fusion.") or k == "mask_embedding")
    p_stage_b = sum(t.numel() for k, t in sd.items() if k.startswith("layers.") or k == "norm.weight")
    p_stage_c = sum(t.numel() for k, t in sd.items() if k.startswith("hidden_correction."))
    p_total = p_stage_a + p_stage_b + p_stage_c
    results["param_count"] = {
        "stage_a": p_stage_a,
        "stage_b": p_stage_b,
        "stage_c": p_stage_c,
        "total": p_total,
        "total_millions": round(p_total / 1e6, 3),
    }
    assert 315_000_000 <= p_total <= 325_000_000, f"Unexpected param count: {p_total}"
    print(
        f"[PASS] Param count: total={p_total:,} ({p_total / 1e6:.2f}M) "
        f"[Stage A={p_stage_a / 1e6:.2f}M, Stage B={p_stage_b / 1e6:.2f}M, Stage C={p_stage_c / 1e6:.2f}M]"
    )

    # Instantiate rank-0 TP4 W4-g32 draft model
    model = Q4SDFly2DraftModel(None, dev, tp_rank=0, tp_size=4, state_dict=sd, config=cfg, linear_mode="w4")
    vram_model_mb = sum(b.numel() * b.element_size() for b in model.buffers() if b is not None) / 1e6
    results["model_vram_mb_per_gpu"] = round(vram_model_mb, 2)
    print(f"[PASS] Q4SDFly2DraftModel loaded (W4-g32 TP4 shard): {vram_model_mb:.2f} MB/GPU, 0 B draft KV")

    # ---- 2 & 3. Stage B & Stage C NVFP4 Attention Parity at L = 20,000 (2,051 selected + 8 intra) ----
    torch.manual_seed(123)
    blocks_per_seq = (ctx_len_total + block_size - 1) // block_size
    max_b = 8
    # Allocate shared physical NVFP4 KV pool (reuse blocks across sequences with unique permutation per seq)
    num_blocks = blocks_per_seq + 32
    k_raw = torch.randn((num_blocks * block_size, HD), dtype=torch.float16, device=dev) * 0.5
    v_raw = torch.randn((num_blocks * block_size, HD), dtype=torch.float16, device=dev) * 0.5
    k_u8, k_gs = ops.nvfp4_quantize_rows(k_raw)
    v_u8, v_gs = ops.nvfp4_quantize_rows(v_raw)

    kv_nvfp4 = torch.empty((num_blocks, 2, block_size, 144), dtype=torch.uint8, device=dev)
    kv_nvfp4[:, 0].copy_(k_u8.view(num_blocks, block_size, 144))
    kv_nvfp4[:, 1].copy_(v_u8.view(num_blocks, block_size, 144))
    kv_gscale = torch.empty((num_blocks, block_size, 2), dtype=torch.float32, device=dev)
    kv_gscale[:, :, 0].copy_(k_gs.view(num_blocks, block_size))
    kv_gscale[:, :, 1].copy_(v_gs.view(num_blocks, block_size))

    # FP32 dequantized reference table of the NVFP4 cache
    k_dq_all = _py_dequant_nvfp4_rows(k_u8, k_gs).view(num_blocks, block_size, HD)
    v_dq_all = _py_dequant_nvfp4_rows(v_u8, v_gs).view(num_blocks, block_size, HD)

    po_ws = torch.empty(64 * BLK * NQ_LOCAL * HD, dtype=torch.float32, device=dev)
    plse_ws = torch.empty(64 * BLK * NQ_LOCAL, dtype=torch.float32, device=dev)

    stage_b_errs: dict[str, float] = {}
    stage_c_errs: dict[str, float] = {}

    for B in (1, 4, 8):
        # Random block tables and 2,051 selected logical positions from [0, ctx_len_total) + some -1 padding
        bt = torch.stack([torch.randperm(num_blocks, device=dev, dtype=torch.int32)[:blocks_per_seq] for _ in range(B)])
        topk = torch.stack(
            [torch.randperm(ctx_len_total, device=dev, dtype=torch.int32)[:topk_width] for _ in range(B)]
        )
        # Inject realistic -1 padding at the tail on last request to test invalid-index masking
        if B > 1:
            topk[B - 1, -19:] = -1
        ctx_len = torch.full((B,), ctx_len_total, dtype=torch.int32, device=dev)
        if B == 8:
            ctx_len[B - 1] = 0  # Test ctx_len=0 edge case inside batch!

        q_b = (torch.randn((B * BLK, NQ_LOCAL, HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        k_blk = (torch.randn((B, BLK, HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        v_blk = (torch.randn((B, BLK, HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        qkv = (torch.randn((B * BLK, 2 * NQ_LOCAL * HD + 2 * HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        out_b = torch.empty((B * BLK, NQ_LOCAL * HD), dtype=torch.float16, device=dev)

        for gated_q, causal_intra in ((True, False), (False, True)):
            ops.stage_b_attn_nvfp4(
                q_b, k_blk, v_blk, qkv, kv_nvfp4, kv_gscale, bt, topk, None, ctx_len,
                po_ws, plse_ws, out_b, SCALE, gated_q, causal_intra, False, False,
            )
            # FP32 PyTorch reference
            ref_b = torch.empty_like(out_b, dtype=torch.float32)
            for b in range(B):
                cl = int(ctx_len[b].item())
                sel = topk[b]
                valid_mask = (sel >= 0) & (sel < cl)
                valid_pos = sel[valid_mask]
                if valid_pos.numel() > 0:
                    pblk = bt[b, valid_pos // block_size].long()
                    poff = (valid_pos % block_size).long()
                    k_ctx = k_dq_all[pblk, poff]  # [M_sel, 256]
                    v_ctx = v_dq_all[pblk, poff]
                    k_all = torch.cat([k_ctx, k_blk[b].float()], dim=0)
                    v_all = torch.cat([v_ctx, v_blk[b].float()], dim=0)
                    n_ctx = int(valid_pos.numel())
                else:
                    k_all = k_blk[b].float()
                    v_all = v_blk[b].float()
                    n_ctx = 0
                for s in range(BLK):
                    q_row = q_b[b * BLK + s].float()  # [4, 256]
                    scores = torch.matmul(q_row, k_all.t()) * SCALE  # [4, n_ctx + 8]
                    if causal_intra and s + 1 < BLK:
                        scores[:, n_ctx + s + 1 :] = float("-inf")
                    probs = torch.softmax(scores, dim=-1)
                    o_row = torch.matmul(probs, v_all)  # [4, 256]
                    if gated_q:
                        for h in range(NQ_LOCAL):
                            g_vec = qkv[b * BLK + s, h * 512 + 256 : h * 512 + 512].float()
                            o_row[h] *= torch.sigmoid(g_vec)
                    ref_b[b * BLK + s] = o_row.reshape(-1)
            err = (out_b.float() - ref_b).abs().max().item()
            tag = f"B={B},gated={int(gated_q)},causal={int(causal_intra)}"
            stage_b_errs[tag] = round(err, 6)
            assert err < 5e-3, f"Stage B NVFP4 parity failed ({tag}): max_err={err}"

        # Stage C parity across slot in {1, 4, 7}
        q_c = (torch.randn((B, NQ_LOCAL, HD), dtype=torch.float16, device=dev) * 0.5).contiguous()
        gate_raw = (torch.randn((B, NQ_LOCAL), dtype=torch.float16, device=dev) * 0.5).contiguous()
        bg_bias = (torch.randn((NQ_LOCAL, BLK), dtype=torch.float16, device=dev) * 0.3).contiguous()
        rel_bias = (torch.randn((NQ_LOCAL, BLK), dtype=torch.float16, device=dev) * 0.3).contiguous()
        b_sink = (torch.randn((NQ_LOCAL,), dtype=torch.float16, device=dev) * 0.3).contiguous()
        out_c = torch.empty((B, NQ_LOCAL * HD), dtype=torch.float16, device=dev)

        for slot in (1, 4, 7):
            ops.stage_c_attn_nvfp4(
                q_c, k_blk, v_blk, gate_raw, bg_bias, rel_bias, b_sink,
                kv_nvfp4, kv_gscale, bt, topk, None, ctx_len,
                po_ws, plse_ws, out_c, slot, SCALE, False, False,
            )
            ref_c = torch.empty_like(out_c, dtype=torch.float32)
            for b in range(B):
                cl = int(ctx_len[b].item())
                sel = topk[b]
                valid_pos = sel[(sel >= 0) & (sel < cl)]
                q_row = q_c[b].float()  # [4, 256]
                if valid_pos.numel() > 0:
                    pblk = bt[b, valid_pos // block_size].long()
                    poff = (valid_pos % block_size).long()
                    k_ctx = k_dq_all[pblk, poff]
                    v_ctx = v_dq_all[pblk, poff]
                    o_ctx = torch.matmul(torch.softmax(torch.matmul(q_row, k_ctx.t()) * SCALE, dim=-1), v_ctx)
                else:
                    o_ctx = torch.zeros((NQ_LOCAL, HD), dtype=torch.float32, device=dev)
                k_vis = k_blk[b, : slot + 1].float()
                v_vis = v_blk[b, : slot + 1].float()
                sc_blk = torch.matmul(q_row, k_vis.t()) * SCALE  # [4, slot+1]
                for j in range(slot + 1):
                    sc_blk[:, j] += rel_bias[:, slot - j].float()
                sc_with_sink = torch.cat([b_sink.float()[:, None], sc_blk], dim=-1)
                w_blk = torch.softmax(sc_with_sink, dim=-1)[:, 1:]
                br = torch.matmul(w_blk, v_vis)
                g_val = torch.tanh(gate_raw[b].float() + bg_bias[:, slot].float())[:, None]
                ref_c[b] = (o_ctx + g_val * br).reshape(-1)
            err = (out_c.float() - ref_c).abs().max().item()
            tag = f"B={B},slot={slot}"
            stage_c_errs[tag] = round(err, 6)
            assert err < 5e-3, f"Stage C NVFP4 parity failed ({tag}): max_err={err}"

    results["stage_b_nvfp4_max_err"] = stage_b_errs
    results["stage_c_nvfp4_max_err"] = stage_c_errs
    print(f"[PASS] Stage B NVFP4 parity (L={ctx_len_total}, topk={topk_width}): max_err={max(stage_b_errs.values()):.5f}")
    print(f"[PASS] Stage C NVFP4 parity (L={ctx_len_total}, topk={topk_width}): max_err={max(stage_c_errs.values()):.5f}")

    # ---- 3b. Pool-Mode Indirection Parity (50% GPU HBM hits + 50% host-pinned UVA fallback) ----
    gpu_pool_blocks = max(1, num_blocks // 2)
    p2g = torch.full((num_blocks,), -1, dtype=torch.int32, device=dev)
    gpu_perm = torch.randperm(num_blocks, device=dev)[:gpu_pool_blocks]
    p2g[gpu_perm] = torch.arange(gpu_pool_blocks, dtype=torch.int32, device=dev)
    gpu_kv_pool = kv_nvfp4[gpu_perm].contiguous()
    gpu_gs_pool = kv_gscale[gpu_perm].contiguous()
    host_kv_pin = kv_nvfp4.to("cpu", non_blocking=False).pin_memory()
    host_gs_pin = kv_gscale.to("cpu", non_blocking=False).pin_memory()

    out_b_pool = torch.empty_like(out_b)
    ops.stage_b_attn_nvfp4(
        q_b, k_blk, v_blk, qkv, gpu_kv_pool, gpu_gs_pool, bt, topk, None, ctx_len,
        po_ws, plse_ws, out_b_pool, SCALE, False, True, False, False,
        p2g, host_kv_pin, host_gs_pin,
    )
    pool_b_err = (out_b_pool.float() - out_b.float()).abs().max().item()
    assert pool_b_err == 0.0, f"Pool-Mode Stage B mismatch vs Direct Mode: {pool_b_err}"

    out_c_pool = torch.empty_like(out_c)
    ops.stage_c_attn_nvfp4(
        q_c, k_blk, v_blk, gate_raw, bg_bias, rel_bias, b_sink,
        gpu_kv_pool, gpu_gs_pool, bt, topk, None, ctx_len,
        po_ws, plse_ws, out_c_pool, 7, SCALE, False, False,
        p2g, host_kv_pin, host_gs_pin,
    )
    pool_c_err = (out_c_pool.float() - out_c.float()).abs().max().item()
    assert pool_c_err == 0.0, f"Pool-Mode Stage C mismatch vs Direct Mode: {pool_c_err}"
    results["pool_mode_vs_direct_max_err"] = {"stage_b": pool_b_err, "stage_c": pool_c_err}
    print(f"[PASS] Pool-Mode NVFP4 indirection (50% GPU HBM + 50% UVA host): bit-exact match (err=0.0)")

    # ---- 4. Draft-Only W4-g32 lm_head + 1-Bit 8xH_256 Draftscreen Parity ----
    v_local = V_LOCAL_TP4
    lm_w = (torch.randn((v_local, H_DIM), dtype=torch.float16, device=dev) * 0.03).contiguous()
    w4_p, w4_s = scr.prepack_lm_head_w4(lm_w)
    dbits, scodes, rowf, rowpb = build_screen_codes(lambda s0, s1: lm_w[s0:s1], v_local, dev)
    n_ctas = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    cand_ws = torch.empty((max_b * max(1024, n_ctas * 16),), dtype=torch.int32, device=dev)
    ws_v = torch.empty((max_b * n_ctas,), dtype=torch.float32, device=dev)
    ws_i = torch.empty((max_b * n_ctas,), dtype=torch.int32, device=dev)

    screen_hits = 0
    screen_total = 0
    for B in (1, 2, 4, 8):
        # Construct queries aligned to distinct random vocab rows + noise (realistic peaked logits!)
        target_ids = torch.randint(0, v_local, (B,), device=dev)
        hx = (lm_w[target_ids].float() * 4.0 + torch.randn((B, H_DIM), device=dev) * 0.25).half().contiguous()
        pairs_exact = torch.empty((B, 2), dtype=torch.float32, device=dev)
        pairs_screen = torch.empty((B, 2), dtype=torch.float32, device=dev)
        scr.w4_lm_head_top1(hx, w4_p, w4_s, ws_v, ws_i, pairs_exact, v_local, 0, n_ctas)
        scr.screen_rerank_w4(hx, dbits, scodes, rowf, rowpb, cand_ws, w4_p, w4_s, pairs_screen, v_local, 0, n_ctas, 64)
        exact_ids = pairs_exact[:, 1].round().long()
        screen_ids = pairs_screen[:, 1].round().long()
        screen_hits += int((exact_ids == screen_ids).sum().item())
        screen_total += B
    assert screen_hits == screen_total, f"Draftscreen top-1 mismatch: {screen_hits}/{screen_total}"
    results["draftscreen_top1_exact_match"] = f"{screen_hits}/{screen_total}"
    print(f"[PASS] Draftscreen 1-bit 8xH_256 + W4-g32 rerank: {screen_hits}/{screen_total} exact match (V_local={v_local})")

    # ---- 5 & 6. Full Stage A+B+C+lm_head CUDA-Graph Capture, Replay Parity & Latency Microbenchmark ----
    emb_table = (torch.randn((v_local, H_DIM), dtype=torch.float16, device=dev) * 0.02).contiguous()
    bt_max = torch.stack([torch.randperm(num_blocks, device=dev, dtype=torch.int32)[:blocks_per_seq] for _ in range(max_b)])
    topk_max = torch.stack([torch.randperm(ctx_len_total, device=dev, dtype=torch.int32)[:topk_width] for _ in range(max_b)])
    ctx_len_max = torch.full((max_b,), ctx_len_total, dtype=torch.int32, device=dev)
    apos_max = torch.full((max_b,), ctx_len_total, dtype=torch.int32, device=dev)
    prev_hid_max = (torch.randn((max_b, H_DIM), dtype=torch.float16, device=dev) * 0.5).contiguous()
    anchor_tok_max = torch.randint(0, v_local, (max_b,), dtype=torch.int32, device=dev)

    # Preallocated scratch for full step
    eh_in_buf = torch.empty((max_b, H_DIM // 2), dtype=torch.float16, device=dev)
    eh_out_buf = torch.empty((max_b, H_DIM), dtype=torch.float16, device=dev)
    h_blk_buf = torch.empty((max_b * BLK, H_DIM), dtype=torch.float16, device=dev)
    res_f32_buf = torch.empty((max_b * BLK, H_DIM), dtype=torch.float32, device=dev)
    x_norm_buf = torch.empty((max_b * BLK, H_DIM), dtype=torch.float16, device=dev)
    qkv_b_buf = torch.empty((max_b * BLK, 2 * NQ_LOCAL * HD + 2 * HD), dtype=torch.float16, device=dev)
    q_b_buf = torch.empty((max_b * BLK, NQ_LOCAL, HD), dtype=torch.float16, device=dev)
    k_blk_b_buf = torch.empty((max_b, BLK, HD), dtype=torch.float16, device=dev)
    v_blk_b_buf = torch.empty((max_b, BLK, HD), dtype=torch.float16, device=dev)
    attn_out_b_buf = torch.empty((max_b * BLK, NQ_LOCAL * HD), dtype=torch.float16, device=dev)
    o_part_buf = torch.empty((max_b * BLK, H_DIM), dtype=torch.float16, device=dev)
    mlp_mid_buf = torch.empty((max_b * BLK, I_LOCAL), dtype=torch.float16, device=dev)
    mlp_part_buf = torch.empty((max_b * BLK, H_DIM), dtype=torch.float16, device=dev)

    inp0_c_buf = torch.empty((max_b, 2 * H_DIM), dtype=torch.float16, device=dev)
    h_norm_all_buf = torch.empty((MAX_GAMMA * max_b, H_DIM), dtype=torch.float16, device=dev)
    mega_h_all_buf = torch.empty((MAX_GAMMA * max_b, HC_MEGA_OUT_LOCAL), dtype=torch.float16, device=dev)
    e_norm_c_buf = torch.empty((max_b, H_DIM), dtype=torch.float16, device=dev)
    kv0_c_buf = torch.empty((max_b, 2 * HD), dtype=torch.float16, device=dev)
    mega_c_buf = torch.empty((max_b, HC_MEGA_OUT_LOCAL), dtype=torch.float16, device=dev)
    hc_out_in_buf = torch.empty((max_b, HC_OUT_IN_LOCAL), dtype=torch.float16, device=dev)
    q_c_buf = torch.empty((max_b, NQ_LOCAL, HD), dtype=torch.float16, device=dev)
    blk_k_c_buf = torch.empty((max_b, BLK, HD), dtype=torch.float16, device=dev)
    blk_v_c_buf = torch.empty((max_b, BLK, HD), dtype=torch.float16, device=dev)
    delta_c_buf = torch.empty((max_b, H_DIM), dtype=torch.float16, device=dev)
    h_corr_buf = torch.empty((max_b, H_DIM), dtype=torch.float16, device=dev)
    pairs_out_buf = torch.empty((max_b, 2), dtype=torch.float32, device=dev)
    draft_tok_out = torch.zeros((max_b, MAX_GAMMA), dtype=torch.int64, device=dev)

    def _run_step_rank0(B: int) -> None:
        N8 = B * BLK
        e0 = emb_table.index_select(0, anchor_tok_max[:B])
        eh_in = eh_in_buf[:B]
        eh_out = eh_out_buf[:B]
        h_blk = h_blk_buf[:N8]
        res_f32 = res_f32_buf[:N8]
        x_norm = x_norm_buf[:N8]
        ops.stage_a_prep(prev_hid_max[:B], e0, model.mtp_hnorm, model.mtp_enorm, eh_in, 0, EPS)
        model.eh_proj.forward_into(eh_in, eh_out)
        ops.stage_a_fuse_norm(
            e0, eh_out, model.mtp_gate, model.mask_embedding, model.layers[0].input_ln,
            h_blk, res_f32, x_norm, model.stage_a_add_anchor_res, EPS,
        )

        qkv_b = qkv_b_buf[:N8]
        q_b = q_b_buf[:N8]
        k_blk_b = k_blk_b_buf[:B]
        v_blk_b = v_blk_b_buf[:B]
        attn_out_b = attn_out_b_buf[:N8]
        o_part = o_part_buf[:N8]
        mlp_mid = mlp_mid_buf[:N8]
        mlp_part = mlp_part_buf[:N8]

        for li in range(NUM_LAYERS):
            layer = model.layers[li]
            layer.qkv_proj.forward_into(x_norm, qkv_b)
            ops.stage_b_qk_prep(qkv_b, apos_max[:B], layer.q_norm, layer.k_norm, q_b, k_blk_b, v_blk_b, layer.gated_q, EPS)
            ops.stage_b_attn_nvfp4(
                q_b, k_blk_b, v_blk_b, qkv_b, kv_nvfp4, kv_gscale, bt_max[:B], topk_max[:B], None,
                ctx_len_max[:B], po_ws, plse_ws, attn_out_b, SCALE, layer.gated_q, False, False, False,
            )
            layer.o_proj.forward_into(attn_out_b, o_part)
            ops.gemma_rmsnorm_res(o_part, res_f32, layer.post_ln, x_norm, EPS)
            next_ln = model.layers[li + 1].input_ln if li < NUM_LAYERS - 1 else model.final_norm
            layer.mlp.forward_into(x_norm, mlp_mid, mlp_part)
            ops.gemma_rmsnorm_res(mlp_part, res_f32, next_ln, x_norm, EPS)

        h_bb = x_norm
        inp0_c = inp0_c_buf[:B]
        h_norm_all = h_norm_all_buf[: MAX_GAMMA * B].view(MAX_GAMMA, B, H_DIM)
        mega_h_all = mega_h_all_buf[: MAX_GAMMA * B].view(MAX_GAMMA, B, HC_MEGA_OUT_LOCAL)
        e_norm_c = e_norm_c_buf[:B]
        kv0_c = kv0_c_buf[:B]
        blk_k_c = blk_k_c_buf[:B]
        blk_v_c = blk_v_c_buf[:B]

        ops.stage_c_prep_init(h_bb, e0, model.hc_hidden_norm, model.hc_embed_norm, h_norm_all, e_norm_c, inp0_c, MAX_GAMMA, EPS)
        model.hc_kv0_proj.forward_into(inp0_c, kv0_c)
        ops.stage_c_slot0_kv(kv0_c, apos_max[:B], model.hc_k_blk_norm, blk_k_c, blk_v_c, EPS)
        model.hc_mega_h.forward_into(
            h_norm_all.view(MAX_GAMMA * B, H_DIM), mega_h_all.view(MAX_GAMMA * B, HC_MEGA_OUT_LOCAL)
        )

        mega_c = mega_c_buf[:B]
        gate_raw = mega_c[:, HC_GATE_RAW_OFF : HC_GATE_RAW_OFF + NQ_LOCAL]
        hc_out_in = hc_out_in_buf[:B]
        mid_c = hc_out_in[:, :HC_I_LOCAL]
        attn_out_c = hc_out_in[:, HC_I_LOCAL:]
        q_c = q_c_buf[:B]
        delta_c = delta_c_buf[:B]
        h_corr = h_corr_buf[:B]
        pairs = pairs_out_buf[:B]

        for slot in range(1, MAX_GAMMA + 1):
            model.hc_mega_e.forward_add_into(e_norm_c, mega_h_all[slot - 1], mega_c)
            ops.stage_c_qk_silu(
                mega_c, apos_max[:B], model.hc_q_norm, model.hc_k_blk_norm,
                q_c, blk_k_c, blk_v_c, mid_c, slot, EPS,
            )
            ops.stage_c_attn_nvfp4(
                q_c, blk_k_c, blk_v_c, gate_raw,
                model.hc_block_gate_bias, model.hc_block_rel_bias, model.hc_block_sink,
                kv_nvfp4, kv_gscale, bt_max[:B], topk_max[:B], None, ctx_len_max[:B],
                po_ws, plse_ws, attn_out_c, slot, SCALE, False, False,
            )
            model.hc_out_proj.forward_into(hc_out_in, delta_c)
            ops.add_slot_residual(h_bb, delta_c, h_corr, slot)
            scr.screen_rerank_w4(
                h_corr, dbits, scodes, rowf, rowpb, cand_ws, w4_p, w4_s, pairs, v_local, 0, n_ctas, 64
            )
            tok = pairs[:, 1].round().to(torch.int64)
            draft_tok_out[:B, slot - 1].copy_(tok)
            if slot < MAX_GAMMA:
                e_next = emb_table.index_select(0, tok.clamp(0, v_local - 1))
                ops.stage_c_norm_e(e_next, model.hc_embed_norm, e_norm_c, EPS)

    latency_ms: dict[int, float] = {}
    for B in (1, 2, 4, 8):
        # Eager reference run
        _run_step_rank0(B)
        torch.cuda.synchronize(dev)
        eager_toks = draft_tok_out[:B].clone()
        eager_h = h_corr_buf[:B].clone()

        # CUDA-graph capture & replay
        draft_tok_out[:B].zero_()
        h_corr_buf[:B].zero_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _run_step_rank0(B)
        g.replay()
        torch.cuda.synchronize(dev)

        assert torch.equal(draft_tok_out[:B], eager_toks), f"CUDA-graph token mismatch at B={B}"
        h_diff = (h_corr_buf[:B].float() - eager_h.float()).abs().max().item()
        assert h_diff == 0.0, f"CUDA-graph hidden mismatch at B={B}: {h_diff}"

        # Latency microbenchmark (full Stage A + 4L Stage B + 7-slot Stage C + 7x draftscreen W4 lm_head)
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize(dev)
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(bench_iters):
            g.replay()
        e_ev.record()
        torch.cuda.synchronize(dev)
        ms = s_ev.elapsed_time(e_ev) / bench_iters
        latency_ms[B] = round(ms, 3)
        print(
            f"[PASS] Full CUDA-graph capture & replay B={B} (gamma=7, L={ctx_len_total}, topk={topk_width}): "
            f"bit-exact match, draft_step = {ms:.3f} ms ({ms / MAX_GAMMA:.3f} ms/token)"
        )

    results["draft_step_ms_rank0"] = latency_ms
    return results


if __name__ == "__main__":
    res = verify_synthetic_unit_test()
    print("SUMMARY:", json.dumps(res, indent=2))
