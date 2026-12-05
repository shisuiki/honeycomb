"""q27fuse.draftscreen - rotated 1-bit top-1 draft head screen for DFly2-KV Stage C.

Enabled by default whenever q27fuse runs DFly2-KV greedy drafting (Q27_DS=0 selects the exact target LM head).

Replaces a full-vocabulary head scan with a rotated 1-bit sign screen (40 MB per rank) followed by exact top-32 rerank
against the unified QPN8/FP8 target LM head copy (zero extra head weight allocation):
  codes     r_i = blockdiag_5(H_1024 D_b) w_i / 32 (w_i = effective FP16 head row, D_b fixed random signs), sign bits
            of r_i and per-row factor f_i = ||r_i||^2 / ||r_i||_1; built at load (~0.6 s per rank) and cached under
            $Q27_DS_CACHE (default ~/.cache/q27fuse/draftscreen) keyed by checkpoint file and shard.
  screen    s_i = f_i <sign(r_i), q'>, q' = same rotation of the input row (in-kernel); tensor cores on +-1 FP16
            operands (3+ rows per pass), or popcounts against 4-bit planes of q' (1-2 rows, Q27_DS_PCMAX); per-CTA
            top-NC (Q27_DS_NC, default 8) per row.
  merge     KEEP (default 32) best screen candidates per rank, reranked exactly (FP32 dot against the unified QPN8
            FP8 head rows, rounded to FP16, lowest id among ties) -> (score, start + id) -> cross-device top-1.
Only draft proposals use the screen; target model verification remains exact."""
import hashlib
import json
import logging
import os

import torch

log = logging.getLogger("q27fuse")

HD = 5120
NG = 10
SEED = 1234
VERSION = 2
CACHE = os.environ.get("Q27_DS_CACHE", "").strip() or os.path.join(
    os.path.expanduser("~"), ".cache", "q27fuse", "draftscreen"
)


def _env_int(name, default):
    v = os.environ.get(name, "").strip()
    return int(v) if v else default


NC = _env_int("Q27_DS_NC", 8)              # candidates per CTA and row
KEEP = _env_int("Q27_DS_KEEP", 32)         # candidates reranked per rank and row (1Cat: 32)
MAXR = min(64, _env_int("Q27_DS_MAXR", 40))  # rows per pass the screen serves
WARPS = _env_int("Q27_DS_WARPS", 12)
PCMAX = _env_int("Q27_DS_PCMAX", 2)        # rows per pass up to which the popcount kernel runs (0: never; max 2)
RERANK = os.environ.get("Q27_DS_RERANK", "fp8").strip() or "fp8"

_X = None


def ext():
    global _X
    if _X is None:
        from .ops import _load
        _X = _load("q27fuse_ds", "draft_screen.cu", "_ds")
    return _X


def num_ctas(dev=None) -> int:
    """screen CTAs per query tile: one per SM (rows per CTA must stay <= 1024)"""
    return torch.cuda.get_device_properties(dev or torch.cuda.current_device()).multi_processor_count


# ---------------------------------------------------------------------------------------------------------- codes
def rotation_signs() -> torch.Tensor:
    """D: 5 x 1024 random signs (the drafthead track's rbq rotation without its permutation, which does not change a
    full-width inner product)"""
    g = torch.Generator().manual_seed(SEED)
    return torch.cat([(torch.randint(0, 2, (1024,), generator=g) * 2 - 1).float() for _ in range(5)])


def sign_bits(D: torch.Tensor) -> torch.Tensor:
    """D [5120] +-1 -> int32 [160]: word w bit i = (D[32 w + i] < 0)"""
    b = (D.view(160, 32) < 0).to(torch.int64) << torch.arange(32, device=D.device).view(1, 32)
    w = b.sum(1)
    return torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)


def hadamard(n=1024) -> torch.Tensor:
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


def rotate(w: torch.Tensor, D: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """[n, 5120] -> [n, 5120] FP32 rotated rows"""
    n = w.shape[0]
    return ((w.float().view(n, 5, 1024) * D.view(5, 1024)) @ H.T / 32.0).reshape(n, HD)


def pack_codes(neg: torch.Tensor) -> torch.Tensor:
    """sign bits [V, 5120] bool (True = negative) -> int32 [V/8, 10, 32 lanes, 4 words] (draft_screen.cu layout)"""
    V = neg.shape[0]
    b = neg.view(V, NG, 4, 8, 4, 2, 2).to(torch.int64)               # [V, g, t, i', q, m0, hi]
    sh = (16 * torch.arange(2).view(1, 2) + 2 * torch.arange(8).view(8, 1, 1) + torch.arange(2).view(1, 2, 1))
    sh = sh.view(8, 1, 2, 2).to(neg.device)                           # [i', 1, m0, hi] -> 16 hi + 2 i' + m0
    words = (b << sh).sum(dim=(3, 5, 6))                              # [V, g, t, q]
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    u = V // 8
    words = words.view(u, 2, 4, NG, 4, 4)                             # [u, jh, jl, g, t, q]
    return words.permute(0, 3, 1, 5, 2, 4).reshape(u, NG, 32, 4)      # [u, g, jh, q, jl, t] = [u, g, lane, t]


def build_codes(rows_fn, V: int, dev):
    """rows_fn(begin, end) -> exact FP16 head rows [end - begin, 5120] on dev; returns codes int32, rowf f32 [V]
    (||r||^2 / ||r||_1), rowpb f32 [V] (number of negative signs)"""
    D, H = rotation_signs().to(dev), hadamard().to(dev)
    codes = torch.empty(V // 8, NG, 32, 4, dtype=torch.int32, device=dev)
    rowf = torch.empty(V, dtype=torch.float32, device=dev)
    rowpb = torch.empty(V, dtype=torch.float32, device=dev)
    step = 4096
    for b in range(0, V, step):
        e = min(V, b + step)
        r = rotate(rows_fn(b, e), D, H)
        rowf[b:e] = r.pow(2).sum(1) / r.abs().sum(1).clamp_min(1e-30)
        neg = r < 0
        rowpb[b:e] = neg.sum(1).float()
        codes[b // 8:e // 8] = pack_codes(neg)
    return codes, rowf, rowpb


def _ckpt_key(vllm_config, start: int, end: int) -> tuple[str, str, str]:
    """(cache dir, checkpoint file holding lm_head, key) for this shard"""
    model = vllm_config.model_config.model
    path = os.path.realpath(model)
    idx = os.path.join(path, "model.safetensors.index.json")
    fname = "model.safetensors"
    if os.path.exists(idx):
        with open(idx) as f:
            fname = json.load(f)["weight_map"].get("lm_head.weight", fname)
    fp = os.path.join(path, fname)
    st = os.stat(fp)
    key = hashlib.sha1(f"{fp}|{st.st_size}|{int(st.st_mtime)}|{start}|{end}|v{VERSION}|s{SEED}".encode()).hexdigest()[:16]
    return os.path.join(CACHE, key), fp, key


def _load_fp8_rows(fp: str, start: int, end: int, dev):
    from safetensors import safe_open
    with safe_open(fp, "pt", device="cpu") as f:
        w = f.get_slice("lm_head.weight")[start:end]
        s = f.get_slice("lm_head.weight_scale")[start:end]
    assert w.dtype == torch.float8_e4m3fn and tuple(w.shape) == (end - start, HD), (w.dtype, w.shape)
    return w.to(dev).view(torch.uint8).contiguous(), s.float().reshape(-1).to(dev).contiguous()


def load_or_build(cfile: str, dense_fn, w8: torch.Tensor, s8: torch.Tensor, dev) -> dict:
    """codes, rowf, rowpb and exact_fp8 of one shard: from cfile if it exists, else built from dense_fn() (-> the exact
    FP16 head rows [V, 5120] on dev, 1Cat's reconstruction) and saved to cfile (written to a temporary name, then
    renamed: concurrent ranks / servers never read a partial file; a failed save is logged and ignored).
    exact_fp8: fp16(checkpoint FP8 code x row scale) equals the dense rows in value (signed zeros may differ: -0 x scale
    vs the kernel's +0, irrelevant to a dot product)."""
    out = {}
    if os.path.exists(cfile):
        c = torch.load(cfile, map_location=dev, weights_only=True)
        out["codes"], out["rowf"], out["rowpb"] = c["codes"], c["rowf"], c["rowpb"]
        out["exact_fp8"] = bool(c["exact_fp8"])
        out["cache"] = "loaded"
        log.warning("q27fuse draftscreen: codes loaded from %s", cfile)
        return out
    import time
    t0 = time.time()
    dense = dense_fn()
    V = dense.shape[0]
    exact = all(torch.equal(dense[b:b + 8192].float(),
                            (w8[b:b + 8192].view(torch.float8_e4m3fn).float() * s8[b:b + 8192, None]).half().float())
                for b in range(0, V, 8192))
    codes, rowf, rowpb = build_codes(lambda b, e: dense[b:e], V, dev)
    out["dense"] = dense
    out["codes"], out["rowf"], out["rowpb"], out["exact_fp8"] = codes, rowf, rowpb, exact
    out["cache"] = "built"
    try:
        os.makedirs(os.path.dirname(cfile), exist_ok=True)
        tmp = cfile + f".tmp{os.getpid()}"
        torch.save({"codes": codes.cpu(), "rowf": rowf.cpu(), "rowpb": rowpb.cpu(), "exact_fp8": exact,
                    "version": VERSION, "seed": SEED}, tmp)
        os.replace(tmp, cfile)
        where = cfile
    except OSError as e:
        where = f"not cached ({e})"
    log.warning("q27fuse draftscreen: built codes in %.1f s (fp8 rows == 1Cat dense rows: %s) -> %s",
                time.time() - t0, exact, where)
    return out


def prepare(head, vllm_config, rerank: str):
    """codes, rowf (and the rerank rows) for this rank's shard; cached on disk"""
    from vllm.model_executor.models.qwen3_5_mtp_sm70_head import _hot_rows
    dev = head.weight.device
    start = head.shard_indices.org_vocab_start_index
    end = head.shard_indices.org_vocab_end_index
    V = end - start
    cdir, fp, key = _ckpt_key(vllm_config, start, end)
    cfile = os.path.join(cdir, f"shard_{start}_{end}.pt")
    hc = getattr(head, "q27_head", None)          # [head] the unified FP8 head copy (head.py): the rerank reads it
    if hc is not None and rerank == "fp8" and os.path.exists(cfile):
        out = load_or_build(cfile, None, None, None, dev)
        if out["exact_fp8"]:
            out.update(rerank="fp8q", hc=hc, start=start)
            return out
    w8, s8 = _load_fp8_rows(fp, start, end, dev)
    # the rows 1Cat reranks against (its _hot_rows: the head's own kernel on identity blocks); only built on a cache miss
    # ([head] with the unified head, _hot_rows runs our fp8_head.cu logits kernel, so the build-time check below also
    # proves that kernel's weights equal fp16(checkpoint code x scale))
    out = load_or_build(cfile, lambda: _hot_rows(head, torch.arange(V, device=dev, dtype=torch.int64)), w8, s8, dev)
    if hc is not None and rerank == "fp8" and out["exact_fp8"]:          # [head] no second FP8 copy
        del w8, s8
        out.update(rerank="fp8q", hc=hc, start=start)
        torch.cuda.empty_cache()
        return out
    if rerank == "fp8" and not out["exact_fp8"]:
        log.warning("q27fuse draftscreen: checkpoint FP8 rows differ from 1Cat's dense rows; rerank falls back to dense")
        rerank = "dense"
    if rerank == "fp8":
        out["w8"], out["s8"] = w8, s8
        out.pop("dense", None)
    else:
        del w8, s8
        if "dense" not in out:
            out["dense"] = _hot_rows(head, torch.arange(V, device=dev, dtype=torch.int64))
    out["rerank"] = rerank
    out["start"] = start
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------------------------------------------- op
def draft_head(x: torch.Tensor, codes: torch.Tensor, rowf: torch.Tensor, rowpb: torch.Tensor, dbits: torch.Tensor,
               rows: torch.Tensor, scales: torch.Tensor, ws: torch.Tensor, start: int, mode: int, G: int, nc: int,
               keep: int, warps: int, pcmax: int) -> torch.Tensor:
    """x [R, 5120] fp16 -> pairs [R, 2] f32 (best exact score of this rank's shard, start + id); mode 1 = FP16 rows +
    1Cat's Triton rerank, 2 = FP8 rows + fused rerank, 3 = FP16 rows + fused rerank"""
    x = x.contiguous()
    R = x.shape[0]
    X = ext()
    cand = torch.empty(R, G, nc, dtype=torch.int32, device=x.device)
    use16 = R > 8 and (R + 15) // 16 * 17 < (R + 7) // 8 * 10      # as draft_screen.cu
    qg = torch.empty(R * HD if use16 else 0, dtype=torch.float16, device=x.device)
    X.screen(x, dbits, codes, rowf, rowpb, cand, G, nc, warps, R <= pcmax, 0, qg)
    if mode == 1:
        from vllm.model_executor.models.qwen3_5_mtp_refined_head import _rerank_candidates
        ids = torch.empty(R, keep, dtype=torch.int32, device=x.device)
        X.merge(cand, G, nc, keep, x, 0, rows, scales, start, ids, ids, ws)
        return _rerank_candidates(x, rows, ids, start)
    pairs = torch.empty(R, 2, dtype=torch.float32, device=x.device)
    X.merge(cand, G, nc, keep, x, {2: 2, 4: 3}.get(mode, 1), rows, scales, start, pairs, pairs, ws)   # [head] 4: QPN8
    return pairs


def draft_head_fake(x, codes, rowf, rowpb, dbits, rows, scales, ws, start, mode, G, nc, keep, warps, pcmax):
    return x.new_empty((x.shape[0], 2), dtype=torch.float32)


_REGISTERED = False


def register_op():
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op
    direct_register_custom_op(op_name="q27_draft_head", op_func=draft_head, mutates_args=[], fake_impl=draft_head_fake)
    _REGISTERED = True


class ScreenHead(torch.nn.Module):
    """Rotated 1-bit draft head screen for DFly2-KV Stage C greedy proposals."""

    @torch.inference_mode()
    def __init__(self, head, fallback, data):
        super().__init__()
        self.head = head
        self.fallback = fallback
        self.shard_indices = head.shard_indices
        self.start = int(data["start"])
        self.register_buffer("codes", data["codes"], persistent=False)
        self.register_buffer("rowf", data["rowf"], persistent=False)
        self.register_buffer("rowpb", data["rowpb"], persistent=False)
        self.register_buffer("dbits", sign_bits(rotation_signs()).to(data["codes"].device), persistent=False)
        # merge workspace (per-row atomic max key + counter), zero at rest; rows <= 64
        self.register_buffer("ws", torch.zeros(128, dtype=torch.int64, device=data["codes"].device), persistent=False)
        ext()
        if data["rerank"] == "fp8q":                 # [head] the unified head copy: QPN8 codes + f32 row scales
            self.rows, self.scales = data["hc"].codes, data["hc"].s32     # (not buffers: the head owns them)
            self.mode = 4
        elif data["rerank"] == "fp8":
            self.register_buffer("rows", data["w8"], persistent=False)
            self.register_buffer("scales", data["s8"], persistent=False)
            self.mode = 2
        else:
            self.register_buffer("rows", data["dense"], persistent=False)
            self.register_buffer("scales", data["rowf"][:1], persistent=False)
            self.mode = 1 if os.environ.get("Q27_DS_TRITON_RERANK", "1") == "1" else 3
        self.G = num_ctas(data["codes"].device)
        self.maxr = MAXR

    @property
    def weight(self):
        return self.head.weight

    @property
    def quant_method(self):
        return self

    def apply(self, layer, x, bias=None):
        return self.head.quant_method.apply(self.head, x, bias)

    def maybe_get_sm70_lm_head_top1(self, hidden_states, bias=None):
        return None

    def maybe_get_sm70_lm_head_top1_pair(self, hidden_states, bias=None):
        if (bias is not None or hidden_states.ndim != 2 or hidden_states.dtype != torch.float16
                or not 1 <= hidden_states.shape[0] <= self.maxr):
            if self.fallback is not None:
                return self.fallback.maybe_get_sm70_lm_head_top1_pair(hidden_states, bias)
            return None
        return torch.ops.vllm.q27_draft_head(hidden_states, self.codes, self.rowf, self.rowpb, self.dbits, self.rows,
                                             self.scales, self.ws, self.start, self.mode, self.G, NC, KEEP, WARPS, PCMAX)


def enabled() -> bool:
    """Enabled unless Q27_DS=0."""
    return (os.environ.get("Q27_DS", "") or "1").strip() != "0"
