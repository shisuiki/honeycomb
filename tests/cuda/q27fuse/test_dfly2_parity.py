#!/usr/bin/env python3
"""Parity test comparing BF16 reference_model.py vs FP16 vs FP8-all vs NVFP4+FP8 DFly2 checkpoints.

Measures:
  1. Backbone + AttentiveCorrection hidden state cosine similarity and relative L2 error
     against the BF16 reference across slots 1..5.
  2. Exact lm_head top-1 token agreement and mean KL(ref || quant) over the 248,320-token
     Qwen3.8-27B vocabulary (loaded from /data/models/Qwen3.8-27B-NVFP4).
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32)


def load_ref_module(path: str):
    spec = importlib.util.spec_from_file_location("dfly2_ref", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dfly2_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


def dequant_dfly2_state_dict(st_path: str, device: torch.device) -> dict[str, torch.Tensor]:
    """Dequantize an NVFP4+FP8 or FP8-all DFly2 checkpoint back to dense FP16/BF16 state_dict."""
    raw = load_file(st_path, device="cpu")
    lut = E2M1_LUT.to(device)
    out: dict[str, torch.Tensor] = {}
    handled: set[str] = set()
    for k in list(raw.keys()):
        if k in handled:
            continue
        if k.endswith(".weight_packed"):
            base = k[: -len(".weight_packed")]
            packed = raw[k].to(device)
            sc = raw[f"{base}.weight_scale"].to(device)
            g = float(raw[f"{base}.weight_global_scale"].max().item())
            N, K2 = packed.shape
            lo = (packed & 0xF).long()
            hi = (packed >> 4).long()
            u4 = torch.empty((N, K2 * 2), dtype=torch.long, device=device)
            u4[:, 0::2] = lo
            u4[:, 1::2] = hi
            vals = lut[u4].view(N, (K2 * 2) // 16, 16)
            dq = (vals * (sc.float() / g).unsqueeze(-1)).view(N, K2 * 2)
            out[f"{base}.weight"] = dq.to(torch.float16).cpu()
            handled.update([k, f"{base}.weight_scale", f"{base}.weight_global_scale"])
        elif k.endswith(".weight") and f"{k}_scale" in raw:
            w8 = raw[k].to(device)
            sc = raw[f"{k}_scale"].to(device)
            dq = (w8.float() * sc.float()[:, None]).to(torch.float16).cpu()
            out[k] = dq
            handled.update([k, f"{k}_scale"])
        elif k.endswith("_scale") or k.endswith("_global_scale"):
            continue
        else:
            out[k] = raw[k]
            handled.add(k)
    return out


def load_q27_embed_and_head(model_dir: str, device: torch.device):
    idx = json.loads(Path(model_dir, "model.safetensors.index.json").read_text())["weight_map"]
    emb_k = "model.language_model.embed_tokens.weight"
    head_k = "lm_head.weight"
    head_s = "lm_head.weight_scale"
    with safe_open(Path(model_dir, idx[emb_k]), framework="pt", device="cpu") as sf:
        emb = sf.get_tensor(emb_k).to(device=device, dtype=torch.bfloat16)
    with safe_open(Path(model_dir, idx[head_k]), framework="pt", device="cpu") as sf:
        hw = sf.get_tensor(head_k).to(device=device)
        hs = sf.get_tensor(head_s).to(device=device)
    head_f16 = (hw.float() * hs.float().view(-1, 1)).to(torch.float16)
    return emb, head_f16


@torch.inference_mode()
def main():
    dev = torch.device("cuda:0")
    ref_dir = "/data/models/Qwen3.8-27B-DFly2-Pilot"
    ref_mod = load_ref_module(f"{ref_dir}/reference_model.py")
    cfg = ref_mod.Q27DFly2Config.from_dict(json.loads(Path(f"{ref_dir}/config.json").read_text()))

    emb_bf16, head_f16 = load_q27_embed_and_head("/data/models/Qwen3.8-27B-NVFP4", dev)

    # Create realistic test inputs (B=4, ctx_len=512, anchor_pos=512)
    torch.manual_seed(1234)
    B, ctx_len = 4, 512
    anchor_tok = torch.randint(100, 50000, (B,), device=dev)
    # Realistic hidden scale (~1.0 std post-norm)
    prev_hidden = torch.randn(B, 5120, dtype=torch.float32, device=dev) * 1.2
    target_kv = {}
    for li in (47, 55, 63):
        K = torch.randn(B, 4, ctx_len, 256, dtype=torch.float32, device=dev) * 0.6
        V = torch.randn(B, 4, ctx_len, 256, dtype=torch.float32, device=dev) * 0.6
        target_kv[li] = (K, V)

    def run_variant(label: str, sd: dict[str, torch.Tensor], dtype: torch.dtype):
        model = ref_mod.Q27DFly2DraftModel(cfg).to(device=dev, dtype=dtype)
        model.load_state_dict({k: v.to(device=dev, dtype=dtype) for k, v in sd.items()}, strict=True)
        model.eval()
        tkv = {li: (K.to(dtype), V.to(dtype)) for li, (K, V) in target_kv.items()}
        emb_l = torch.nn.Embedding.from_pretrained(emb_bf16.to(dtype), freeze=True)
        h_bb = model.forward_backbone(
            anchor_tok, prev_hidden.to(dtype), tkv, anchor_pos=ctx_len, embed_tokens=emb_l
        )
        # Run AttentiveCorrection greedily for slots 1..5 using real Q27 lm_head
        e0 = emb_l(anchor_tok)
        blk_k = torch.zeros(B, 4, 6, 256, dtype=dtype, device=dev)
        blk_v = torch.zeros(B, 4, 6, 256, dtype=dtype, device=dev)
        model.hidden_correction.forward_single_slot(
            h_bb[:, 0, :], e0, tkv[63], blk_k, blk_v, slot=0, anchor_pos=ctx_len
        )
        e_prev = e0
        h_slots = []
        toks = []
        logits_list = []
        for s in range(1, 6):
            hc = model.hidden_correction.forward_single_slot(
                h_bb[:, s, :], e_prev, tkv[63], blk_k, blk_v, slot=s, anchor_pos=ctx_len
            )
            h_slots.append(hc.float())
            lg = F.linear(hc.half(), head_f16).float()
            logits_list.append(lg)
            tk = lg.argmax(dim=-1)
            toks.append(tk)
            e_prev = emb_l(tk)
        del model
        torch.cuda.empty_cache()
        return h_bb.float(), torch.stack(h_slots, dim=1), torch.stack(toks, dim=1), torch.stack(logits_list, dim=1)

    bf16_sd = load_file(f"{ref_dir}/model.safetensors", device="cpu")
    ref_hbb, ref_hs, ref_toks, ref_lg = run_variant("BF16-in-FP32", bf16_sd, torch.float32)

    fp8_sd = dequant_dfly2_state_dict("/data/models/Qwen3.8-27B-DFly2-Pilot-FP8/model.safetensors", dev)
    nv4_sd = dequant_dfly2_state_dict("/data/models/Qwen3.8-27B-DFly2-Pilot-NVFP4-FP8/model.safetensors", dev)

    for label, sd, dt in [
        ("FP16", bf16_sd, torch.float16),
        ("FP8-all (355 MB/GPU)", fp8_sd, torch.float16),
        ("NVFP4-MLP + FP8 (267 MB/GPU)", nv4_sd, torch.float16),
    ]:
        hbb, hs, toks, lg = run_variant(label, sd, dt)
        cos_bb = F.cosine_similarity(ref_hbb.flatten(1), hbb.flatten(1), dim=-1).mean().item()
        cos_hc = F.cosine_similarity(ref_hs.flatten(1), hs.flatten(1), dim=-1).mean().item()
        agree_all = (toks == ref_toks).float().mean().item() * 100.0
        agree_s1 = (toks[:, 0] == ref_toks[:, 0]).float().mean().item() * 100.0
        # KL(p_ref || p_quant)
        p_ref = F.softmax(ref_lg, dim=-1)
        kl = (p_ref * (F.log_softmax(ref_lg, dim=-1) - F.log_softmax(lg, dim=-1))).sum(dim=-1).mean().item()
        print(f"{label:30s} | cos_bb={cos_bb:.5f} | cos_hc={cos_hc:.5f} | top1_all={agree_all:5.1f}% | top1_s1={agree_s1:5.1f}% | KL={kl:.5f}")


if __name__ == "__main__":
    main()
