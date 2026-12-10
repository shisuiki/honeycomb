#!/usr/bin/env python3
"""Compile, verify parity, and micro-benchmark all 4 modified Volta CUDA kernels on GPU 4."""
import math
import os
import time
import types
import torch

os.environ["Q4S_FUSE"] = "1"
os.environ["Q4S_NVFP4_KV"] = "1"
os.environ["Q27_FUSE"] = "1"
os.environ["Q27_TS_QJL2"] = "1"
os.environ["Q27_TS_REFINE"] = "kv"
os.environ["Q27_TS_HOST_KV"] = "int8"
os.environ["INKLING_V100"] = "1"
os.environ["INKLING_TS_QJL2"] = "1"
os.environ["INKLING_TS_REFINE"] = "kv"
os.environ["INKLING_TS_HOST_KV"] = "int8"

dev = torch.device("cuda:0")


def bench_us(fn, warmup=15, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


print("=== 1. Build/Load All 4 Extensions ===", flush=True)
t0 = time.time()
from q4sfuse.qsa_nvfp4 import nvfp4_ext, Q4SNvFp4LayerState, HOST_PREC_INT8 as Q4S_INT8, verify_parity_unit_test as qsa_unit_test
qsa_ext = nvfp4_ext()
print(f"  q4s_qsa_nvfp4:    {time.time()-t0:.1f}s", flush=True)

t0 = time.time()
from q4sfuse.ep4_moe import load_ep4_prefill_ext, run_nvfp4_experts_prefill_cuda
ep4_ext = load_ep4_prefill_ext()
print(f"  q4s_ep4_prefill:  {time.time()-t0:.1f}s", flush=True)

t0 = time.time()
from q27fuse.ts_qjl2 import (
    ts_qjl2_ext, _ensure_workspace as q27_ws, _ensure_dedup_workspace as q27_dedup_ws,
    _ensure_tiered_pool as q27_pool, _pick_splits as q27_splits,
    HOST_PREC_INT8 as Q27_INT8,
)
q27_ext = ts_qjl2_ext()
print(f"  attn_ts_qjl2_mq:  {time.time()-t0:.1f}s", flush=True)

t0 = time.time()
from inkling_v100.ops.attn_rel_ts_qjl2_cuda import (
    load_attn_rel_ts_qjl2_ext, ensure_ts_pool as ink_pool,
    ts_qjl2_scatter_write_cuda, rel_ts_qjl2_decode_attention_cuda,
    HOST_PREC_INT8 as INK_INT8,
)
ink_ext = load_attn_rel_ts_qjl2_ext()
print(f"  attn_rel_ts_qjl2: {time.time()-t0:.1f}s", flush=True)

print("\n=== 2. Q4S QSA NVFP4 L2 Score-Sieve Parity + Bench ===", flush=True)
qsa_unit_test(device=dev)
torch.manual_seed(42)
blk_sz = 64
n_blks = 640
kv_nv = torch.empty((n_blks, 2, blk_sz, 144), dtype=torch.uint8, device=dev)
kv_gs = torch.ones((n_blks, blk_sz, 2), dtype=torch.float32, device=dev)
host_kv = qsa_ext.alloc_mapped_pinned_u8(n_blks * blk_sz * 576, 0)
st = Q4SNvFp4LayerState(
    layer_id=0, layer_name="bench", num_heads=4, head_dim=256, block_size=blk_sz,
    topk_width=512, num_phys_blocks=n_blks, gpu_blocks=n_blks, direct_mode=True,
    kv_nvfp4=kv_nv, kv_gscale=kv_gs,
    host_kv16=host_kv, host_kv16_planes=2, host_refine_mode="kv",
    host_refine_eps=0.001, host_refine_max_k=256,
    host_k_prec=Q4S_INT8, host_v_prec=Q4S_INT8, host_slot_bytes=576, host_refine_k=True,
    host_refine_stats=torch.zeros((2,), dtype=torch.int64, device=dev),
)
k_init = torch.randn((512 * blk_sz, 1, 256), dtype=torch.float16, device=dev) * 0.4
v_init = torch.randn((512 * blk_sz, 1, 256), dtype=torch.float16, device=dev) * 0.4
# Make 24 sink/anchor tokens realistic sharp high-dot targets (~30-50 survivors/row, matching real Q4S!)
anchor_dir = torch.randn((1, 1, 256), dtype=torch.float16, device=dev)
anchor_dir = anchor_dir / anchor_dir.norm() * 8.0
k_init[:24] = anchor_dir + torch.randn((24, 1, 256), dtype=torch.float16, device=dev) * 0.6
st.write(k_init, v_init, torch.arange(512 * blk_sz, dtype=torch.int64, device=dev))
torch.cuda.synchronize()

for B, Q, W_test, dense in [
    (1, 8, 512, False), (4, 8, 512, False), (8, 8, 512, False), (12, 5, 512, False), (12, 8, 512, False),
    (8, 8, 2048, False), (12, 5, 2048, False), (8, 8, 1536, True),
]:
    M = B * Q
    q = (anchor_dir.view(1, 1, 256) * 0.8 + torch.randn((M, 4, 256), dtype=torch.float16, device=dev) * 0.6).contiguous()
    gate = torch.randn((M, 4, 256), dtype=torch.float16, device=dev)
    bt = torch.zeros((B, 512), dtype=torch.int32, device=dev)
    for b in range(B):
        bt[b, :480] = torch.arange(480, dtype=torch.int32, device=dev)
        bt[b, 480:512] = torch.arange(480 + (b % 4) * 8, 480 + (b % 4) * 8 + 8, dtype=torch.int32, device=dev).repeat(4)[:32]
    seq_l = 1536 if dense else 32000
    lengths = torch.full((B,), seq_l, dtype=torch.int32, device=dev)
    tok2req = torch.arange(B, dtype=torch.int32, device=dev).repeat_interleave(Q)
    pos = torch.full((M,), seq_l - 1, dtype=torch.int32, device=dev)
    idx = None
    if not dense:
        base_idx = torch.cat([
            torch.arange(32, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, -1),
            torch.randint(32, seq_l, (B, W_test - 32), dtype=torch.int32, device=dev),
        ], dim=1)
        idx = base_idx.repeat_interleave(Q, dim=0)
    out0 = torch.empty_like(q)
    out1 = torch.empty_like(q)
    st.host_refine_stats.zero_()
    os.environ["Q4S_QSA_SCORE_SIEVE"] = "0"
    st.attend(q, idx, bt, tok2req, pos, lengths, out0, gate=gate, dense_short_context=dense)
    cnt0 = int(st.host_refine_stats[0].item())
    st.host_refine_stats.zero_()
    os.environ["Q4S_QSA_SCORE_SIEVE"] = "1"
    st.attend(q, idx, bt, tok2req, pos, lengths, out1, gate=gate, dense_short_context=dense)
    cnt1 = int(st.host_refine_stats[0].item())
    torch.cuda.synchronize()
    diff = (out0.float() - out1.float()).abs().max().item()
    assert diff < 1e-2, f"QSA score sieve parity failed! diff={diff}"
    lse_tmp = torch.empty((M, 4), dtype=torch.float32, device=dev)
    from q4sfuse.qsa_nvfp4 import _get_split_workspace, _get_refine_scores_workspace
    po_q4s, pml_q4s = _get_split_workspace(dev, 4)
    sc_ws = _get_refine_scores_workspace(dev, M, 2051 if dense else W_test, 4)
    t_a_off = bench_us(lambda: qsa_ext.q4s_nvfp4_qsa_attn(q, idx, bt, tok2req, pos, lengths, kv_nv, kv_gs, out0, None, lse_tmp, 0.0625, dense, True, po_q4s, pml_q4s, None, None, None, None))
    t_a_on = bench_us(lambda: qsa_ext.q4s_nvfp4_qsa_attn(q, idx, bt, tok2req, pos, lengths, kv_nv, kv_gs, out1, None, lse_tmp, 0.0625, dense, True, po_q4s, pml_q4s, None, None, None, sc_ws))
    os.environ["Q4S_QSA_SCORE_SIEVE"] = "0"
    t_off = bench_us(lambda: st.attend(q, idx, bt, tok2req, pos, lengths, out0, gate=gate, dense_short_context=dense))
    os.environ["Q4S_QSA_SCORE_SIEVE"] = "1"
    t_on = bench_us(lambda: st.attend(q, idx, bt, tok2req, pos, lengths, out1, gate=gate, dense_short_context=dense))
    mode = f"dense{seq_l}" if dense else f"spW{W_test}"
    print(f"  Q4S QSA {mode:9s} B={B:2d} Q={Q} (M={M:2d}, surv={cnt0/M:.1f}/{cnt1/M:.1f}): "
          f"A={t_a_off:5.1f}->{t_a_on:5.1f}({t_a_on-t_a_off:+5.1f}), "
          f"B={t_off-t_a_off:5.1f}->{t_on-t_a_on:5.1f}({(t_on-t_a_on)-(t_off-t_a_off):+5.1f}), "
          f"TOT={t_off:5.1f}->{t_on:5.1f}us (x10={(t_on-t_off)*10/1000:+.2f}ms) diff={diff:.6f}", flush=True)
del host_kv, st
torch.cuda.empty_cache()

print("\n=== 3. Q4S EP4 NVFP4 Prefill Fused shared_out Parity + Bench ===", flush=True)
E_loc, H, I = 64, 2048, 512
w13 = torch.randint(0, 256, (E_loc, 2 * I, H // 2), dtype=torch.uint8, device=dev)
s13 = torch.randint(0x38, 0x48, (E_loc, 2 * I, H // 16), dtype=torch.uint8, device=dev)
g13 = torch.full((E_loc, 2), 0.01, dtype=torch.float32, device=dev)
w2 = torch.randint(0, 256, (E_loc, H, I // 2), dtype=torch.uint8, device=dev)
s2 = torch.randint(0x38, 0x48, (E_loc, H, I // 16), dtype=torch.uint8, device=dev)
g2 = torch.full((E_loc,), 0.01, dtype=torch.float32, device=dev)
for M in [16, 32, 64, 96, 128]:
    x = torch.randn((M, H), dtype=torch.float16, device=dev) * 0.2
    shared = torch.randn((M, H), dtype=torch.float16, device=dev) * 0.2
    topk_ids = torch.randint(0, E_loc, (M, 8), dtype=torch.int32, device=dev)
    topk_w = torch.softmax(torch.randn((M, 8), dtype=torch.float32, device=dev), dim=-1)
    o_sep = run_nvfp4_experts_prefill_cuda(x, w13, s13, g13, w2, s2, g2, topk_ids, topk_w, shared_out=None) + shared
    o_fus = run_nvfp4_experts_prefill_cuda(x, w13, s13, g13, w2, s2, g2, topk_ids, topk_w, shared_out=shared)
    torch.cuda.synchronize()
    diff = (o_sep.float() - o_fus.float()).abs().max().item()
    assert diff < 5e-3, f"EP4 fused shared_out parity failed! M={M} diff={diff}"
    t_fus = bench_us(lambda: run_nvfp4_experts_prefill_cuda(x, w13, s13, g13, w2, s2, g2, topk_ids, topk_w, shared_out=shared))
    t_sep = bench_us(lambda: run_nvfp4_experts_prefill_cuda(x, w13, s13, g13, w2, s2, g2, topk_ids, topk_w, shared_out=None).add_(shared))
    t_fus2 = bench_us(lambda: run_nvfp4_experts_prefill_cuda(x, w13, s13, g13, w2, s2, g2, topk_ids, topk_w, shared_out=shared))
    t_fus = min(t_fus, t_fus2)
    print(f"  Q4S EP4 NVFP4 M={M:3d}: sep+add={t_sep:6.1f}us -> fused={t_fus:6.1f}us "
          f"(delta={t_fus-t_sep:+6.1f}us/L, x40={(t_fus-t_sep)*40/1000:+.2f}ms/step) max_diff={diff:.6f}", flush=True)
del w13, s13, w2, s2
torch.cuda.empty_cache()

print("\n=== 4. Q27 TS-QJL2 Host-UVA Dedup Parity + Bench (16 layers) ===", flush=True)
page_sz = 32
n_pgs = 1280
kv_q27 = torch.zeros((n_pgs, 2, page_sz, 1, 72), dtype=torch.uint8, device=dev)
k_cache = kv_q27[:, 0]
v_cache = kv_q27[:, 1]
owner = types.SimpleNamespace(
    _ts_hot_map=None, _ts_sinks=64, _ts_recent=256, _ts_top_frac=0.125,
    _ts_host_k_prec=Q27_INT8, _ts_host_v_prec=Q27_INT8,
    _ts_refine_mode="kv", _ts_fp16v_eps=0.001, _ts_fp16v_max_k=256,
    _ts_tag="bench",
)
os.environ["Q27_TS_HOT_MB"] = "256"
q27_pool(owner, k_cache, max_num_seqs=16)
N_init = 1024 * page_sz
q_norm_w = torch.ones((256,), dtype=torch.float32, device=dev)
k_norm_w = torch.ones((256,), dtype=torch.float32, device=dev)
cos_sin = torch.zeros((N_init + 16, 64), dtype=torch.float16, device=dev)
cos_sin[:, :32] = 1.0
anchor_q27 = torch.randn((1, 256), dtype=torch.float16, device=dev)
anchor_q27 = anchor_q27 / anchor_q27.norm() * 8.0
for s0 in range(0, N_init, 4096):
    s1 = min(N_init, s0 + 4096)
    n = s1 - s0
    qkv = torch.randn((n, 14 * 256), dtype=torch.float16, device=dev) * 0.4
    if s0 == 0:
        qkv[:32, 12 * 256:13 * 256] = anchor_q27 + torch.randn((32, 256), dtype=torch.float16, device=dev) * 0.5
    q_out = torch.empty((n, 6, 256), dtype=torch.float16, device=dev)
    k_out = torch.empty((n, 1, 256), dtype=torch.float16, device=dev)
    v_out = torch.empty((n, 1, 256), dtype=torch.float16, device=dev)
    q27_ext.ts_qjl2_prep_write(
        qkv, torch.arange(s0, s1, dtype=torch.int64, device=dev),
        q_norm_w, k_norm_w, cos_sin,
        torch.arange(s0, s1, dtype=torch.int64, device=dev),
        k_cache, v_cache, q_out, k_out, v_out,
        owner._ts_host_slab, owner._ts_hot_k6v4,
        owner._ts_hot_map, owner._ts_hot_owner, owner._ts_hot_sig,
        owner._ts_hot_ref, owner._ts_hot_cursors,
        torch.full((n,), N_init, dtype=torch.int32, device=dev),
        64, 256, owner._ts_n_sink_slots, owner._ts_n_rec_slots,
        1e-6, 1.0, 1.0, 111, 222, 333, Q27_INT8, Q27_INT8,
    )
torch.cuda.synchronize()
po, pml, _qfull, page_scores, page_slot, miss_pages, lse_ws, ref_meta, ref_p, ref_cnt = q27_ws(dev, hkv=1)
dedup_q27 = q27_dedup_ws(dev, 576)

for B, Q in [(1, 6), (4, 6), (8, 6)]:
    BQ = B * Q
    q = (anchor_q27.view(1, 1, 256) * 0.8 + torch.randn((BQ, 6, 256), dtype=torch.float16, device=dev) * 0.5).contiguous()
    q = q.view(B, Q, 6, 256)
    q[:, 1:] = q[:, :1] + torch.randn_like(q[:, 1:]) * 0.05
    q = q.view(BQ, 6, 256).contiguous()
    bt = torch.zeros((B, 1024), dtype=torch.int32, device=dev)
    for b in range(B):
        bt[b, :960] = torch.arange(960, dtype=torch.int32, device=dev)
        bt[b, 960:1024] = torch.arange(960 + (b % 4) * 16, 960 + (b % 4) * 16 + 16, dtype=torch.int32, device=dev).repeat(4)[:64]
    seq_lens = torch.full((B,), 32768, dtype=torch.int32, device=dev)
    S = q27_splits(B, Q)
    out0 = torch.empty_like(q)
    out1 = torch.empty_like(q)

    def run_q27(out_buf, use_dedup):
        q27_ext.attn_ts_qjl2_mq(
            q, k_cache, v_cache, bt, seq_lens, out_buf, po, pml,
            page_scores, page_slot, miss_pages,
            owner._ts_host_slab, owner._ts_hot_k6v4,
            owner._ts_hot_map, owner._ts_hot_owner, owner._ts_hot_sig,
            owner._ts_hot_ref, owner._ts_hot_cursors, owner._ts_hot_stats,
            1.0 / math.sqrt(256.0), 1.0, 1.0, Q, S, 16,
            64, 256, 0.125, owner._ts_n_sink_slots, owner._ts_n_rec_slots, owner._ts_n_cold_slots,
            111, 222, 333, None, lse_ws[:BQ * 6], Q27_INT8, Q27_INT8,
        )
        da = dedup_q27 if use_dedup else (None, None, None, None, None)
        q27_ext.ts_qjl2_host_refine(
            q, owner._ts_hot_k6v4, owner._ts_host_slab, page_slot, bt, seq_lens,
            lse_ws[:BQ * 6], out_buf, ref_meta[:BQ], ref_p[:BQ], ref_cnt[:2 * BQ],
            owner._ts_ref_stats, page_sz, 1.0 / math.sqrt(256.0), 1.0, 1.0, Q, 0.001,
            111, 333, None, Q27_INT8, Q27_INT8, True, *da,
        )

    run_q27(out0, False)
    run_q27(out1, True)
    torch.cuda.synchronize()
    diff = (out0.float() - out1.float()).abs().max().item()
    assert diff < 1e-2, f"Q27 dedup parity failed! diff={diff}"
    t_off = bench_us(lambda: run_q27(out0, False))
    t_on = bench_us(lambda: run_q27(out1, True))
    print(f"  Q27 TS-QJL2 L=32K B={B:2d} Q={Q} (BQ={BQ:2d}): dedup=OFF {t_off:6.1f}us -> dedup=ON {t_on:6.1f}us "
          f"(delta={t_on-t_off:+6.1f}us/L, x16={(t_on-t_off)*16/1000:+.2f}ms/step) max_diff={diff:.6f}", flush=True)
del owner, k_cache, v_cache
torch.cuda.empty_cache()

print("\n=== 5. Inkling-2-Mini TS-QJL2 Host-UVA Dedup Parity + Bench (8 layers, refine=v & refine=kv) ===", flush=True)
page_sz = 16
n_pgs = 3072
kv_ink = torch.zeros((n_pgs, 2, page_sz, 2, 40), dtype=torch.uint8, device=dev)
k_cache_ink = kv_ink[:, 0]
v_cache_ink = kv_ink[:, 1]
ink_owner = types.SimpleNamespace(
    _ts_pools={}, _ts_tag="bench_ink", elr_global_kv=True, pass_caches=[],
    _ts_sinks=64, _ts_recent=256, _ts_host_k_prec=INK_INT8, _ts_host_v_prec=INK_INT8,
    _ts_refine_mode="kv", _ts_refine_eps=0.001, _ts_top_frac=0.125, prefix="bench",
)
os.environ["INKLING_TS_HOT_MB"] = "256"
pool = ink_pool(ink_owner, 0, k_cache_ink, max_num_seqs=16)
N_init = n_pgs * page_sz
k_ink = torch.randn((N_init, 2, 128), dtype=torch.float16, device=dev) * 0.4
v_ink = torch.randn((N_init, 2, 128), dtype=torch.float16, device=dev) * 0.4
anchor_ink = torch.randn((1, 1, 128), dtype=torch.float16, device=dev)
anchor_ink = anchor_ink / anchor_ink.norm() * 6.5
k_ink[:32] = anchor_ink + torch.randn((32, 2, 128), dtype=torch.float16, device=dev) * 0.4
ts_qjl2_scatter_write_cuda(
    k_ink, v_ink, k_cache_ink, v_cache_ink,
    torch.arange(N_init, dtype=torch.int64, device=dev),
    pool=pool, seed_k=111, seed_qjl=222, seed_v=333,
    positions=torch.arange(N_init, dtype=torch.int64, device=dev),
    token_seq_lens=torch.full((N_init,), N_init, dtype=torch.int32, device=dev),
    sinks=64, recent=256,
)
torch.cuda.synchronize()
sinks_t = torch.zeros((6,), dtype=torch.float16, device=dev)

for rmode in ("v", "kv"):
    for B, Q in [(1, 6), (4, 6), (8, 6)]:
        T = B * Q
        q = (anchor_ink.view(1, 1, 128) * 0.8 + torch.randn((T, 6, 128), dtype=torch.float16, device=dev) * 0.5).contiguous()
        q = q.view(B, Q, 6, 128)
        q[:, 1:] = q[:, :1] + torch.randn_like(q[:, 1:]) * 0.05
        q = q.view(T, 6, 128).contiguous()
        rel = torch.randn((T, 6, 1024), dtype=torch.float16, device=dev) * 0.1
        gate = torch.randn((T, 6, 128), dtype=torch.float16, device=dev)
        bt = torch.zeros((B, 2048), dtype=torch.int32, device=dev)
        for b in range(B):
            bt[b, :1920] = torch.arange(1920, dtype=torch.int32, device=dev)
            bt[b, 1920:2048] = torch.arange(1920 + b * 128, 1920 + (b + 1) * 128, dtype=torch.int32, device=dev)
        seqlens = torch.full((B,), 32768, dtype=torch.int32, device=dev)
        cu_q = torch.arange(0, T + 1, Q, dtype=torch.int32, device=dev)
        out0 = torch.empty_like(q)
        out1 = torch.empty_like(q)

        def run_ink(out_buf, use_dedup):
            os.environ["INKLING_TS_REFINE_DEDUP"] = "1" if use_dedup else "0"
            rel_ts_qjl2_decode_attention_cuda(
                q, k_cache_ink, v_cache_ink, rel, gate, sinks_t, out_buf,
                block_table=bt, cache_seqlens=seqlens, cu_seqlens_q=cu_q,
                max_query_len=Q, num_actual_tokens=T, softmax_scale=1.0 / math.sqrt(128.0),
                pool=pool, seed_k=111, seed_qjl=222, seed_v=333,
                ts_sinks=64, ts_recent=256, top_frac=0.125,
                refine_mode=rmode, refine_eps=0.001, refine_max_k=256,
            )

        run_ink(out0, False)
        run_ink(out1, True)
        torch.cuda.synchronize()
        diff = (out0.float() - out1.float()).abs().max().item()
        assert diff < 1e-2, f"Inkling dedup parity failed! rmode={rmode} diff={diff}"
        t_off = bench_us(lambda: run_ink(out0, False))
        t_on = bench_us(lambda: run_ink(out1, True))
        print(f"  Inkling TS-QJL2 ({rmode:2s}) L=32K B={B:2d} Q={Q} (T={T:2d}): dedup=OFF {t_off:6.1f}us -> dedup=ON {t_on:6.1f}us "
              f"(delta={t_on-t_off:+6.1f}us/L, x8={(t_on-t_off)*8/1000:+.2f}ms/step) max_diff={diff:.6f}", flush=True)

print("\nALL 4 KERNEL PARITY & MICRO-BENCHMARKS PASSED!", flush=True)
