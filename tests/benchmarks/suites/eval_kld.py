#!/usr/bin/env python3
"""Measure neutral-text NLL, delta-NLL, Top-1 agreement, and top-20 renormalized KL divergence
against a reference server via OpenAI /v1/completions (echo=True, logprobs=20, fresh cache_salt).

Uses 12 real continuous documents (pydoc / Python stdlib / licenses, 2048 tokens each = ~24.5K tokens)
so both long-prefill MLP kernels (H_32 at M>=1024) and KV compression (GLA-g4) are fully exercised.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request

from bench_cards import build_prompt


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode())


def load_eval_prompts(n_docs: int, prompt_len: int) -> list[str | list[int]]:
    pfile = "/data/1cat/work/prefill3/results/prompts.json"
    if os.path.isfile(pfile):
        ps = json.load(open(pfile))
        docs = [p["ids"][:prompt_len] for p in ps if p.get("kind") == "doc" and len(p.get("ids", [])) >= prompt_len]
        if len(docs) >= n_docs:
            return docs[:n_docs]
    return [build_prompt(prompt_len, 7000 + i * 31) for i in range(n_docs)]


def collect(base_url: str, model: str, n_docs: int, prompt_len: int, top_k: int, out_path: str) -> None:
    prompts = load_eval_prompts(n_docs, prompt_len)
    salt = f"kld_{time.time_ns()}"
    records = []
    for i, prompt in enumerate(prompts):
        resp = post_json(
            f"{base_url}/v1/completions",
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": top_k,
                "cache_salt": f"{salt}_{i}",
            },
        )
        lp = resp["choices"][0]["logprobs"]
        tok_lps = lp["token_logprobs"]
        top_lps = lp["top_logprobs"]
        pos_data = []
        for idx in range(1, len(tok_lps)):
            tlp = tok_lps[idx]
            tl = top_lps[idx]
            if tlp is None or not tl:
                continue
            items = sorted(tl.items(), key=lambda kv: -kv[1])[:top_k]
            pos_data.append([round(float(tlp), 5), items[0][0], [[k, round(float(v), 5)] for k, v in items]])
        records.append({"doc": i, "n_tokens": len(pos_data), "pos": pos_data})
        print(f"  KLD doc {i+1:2d}/{len(prompts)}: {len(pos_data)} tokens", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"model": model, "n_docs": len(prompts), "prompt_len": prompt_len, "top_k": top_k, "records": records}, f)
    print(f"Saved raw logprobs -> {out_path}", flush=True)


def compare(ref_path: str, cand_path: str, out_path: str | None = None) -> dict:
    ref = json.load(open(ref_path))
    cand = json.load(open(cand_path))
    n_tok = 0
    ref_nll_sum = 0.0
    cand_nll_sum = 0.0
    top1_eq = 0
    kl_sum = 0.0
    kl_vals = []
    for rdoc, cdoc in zip(ref["records"], cand["records"]):
        for rp, cp in zip(rdoc["pos"], cdoc["pos"]):
            n_tok += 1
            ref_nll_sum += -rp[0]
            cand_nll_sum += -cp[0]
            if rp[1] == cp[1]:
                top1_eq += 1
            r_items = rp[2]
            c_map = {k: v for k, v in cp[2]}
            c_floor = min(c_map.values()) - 1.0 if c_map else -20.0
            r_max = max(v for _, v in r_items)
            r_ws = [math.exp(v - r_max) for _, v in r_items]
            r_z = sum(r_ws)
            r_logz = r_max + math.log(r_z)
            union_keys = set(c_map.keys()) | {k for k, _ in r_items}
            c_vals = [c_map.get(k, c_floor) for k in union_keys]
            c_max = max(c_vals)
            c_logz = c_max + math.log(sum(math.exp(v - c_max) for v in c_vals))
            kl = 0.0
            for (k, rlp), rw in zip(r_items, r_ws):
                p = rw / r_z
                log_p = rlp - r_logz
                log_q = c_map.get(k, c_floor) - c_logz
                kl += p * (log_p - log_q)
            kl = max(0.0, kl)
            kl_sum += kl
            kl_vals.append(kl)
    kl_vals.sort()
    res = {
        "ref": os.path.basename(ref_path),
        "cand": os.path.basename(cand_path),
        "n_tokens": n_tok,
        "ref_nll": round(ref_nll_sum / max(n_tok, 1), 5),
        "cand_nll": round(cand_nll_sum / max(n_tok, 1), 5),
        "delta_nll": round((cand_nll_sum - ref_nll_sum) / max(n_tok, 1), 5),
        "top1_agree_pct": round(100.0 * top1_eq / max(n_tok, 1), 2),
        "kld_mean": round(kl_sum / max(n_tok, 1), 5),
        "kld_p95": round(kl_vals[int(0.95 * (len(kl_vals) - 1))] if kl_vals else 0.0, 5),
    }
    print(json.dumps(res, indent=2), flush=True)
    if out_path:
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c1 = sub.add_parser("collect")
    c1.add_argument("--base-url", required=True)
    c1.add_argument("--model", default="")
    c1.add_argument("--n-docs", type=int, default=12)
    c1.add_argument("--prompt-len", type=int, default=2048)
    c1.add_argument("--top-k", type=int, default=20)
    c1.add_argument("--out", required=True)
    c2 = sub.add_parser("compare")
    c2.add_argument("--ref", required=True)
    c2.add_argument("--cand", required=True)
    c2.add_argument("--out", default="")
    args = ap.parse_args()
    if args.cmd == "collect":
        model = args.model
        if not model:
            with urllib.request.urlopen(f"{args.base_url}/v1/models", timeout=15) as resp:
                model = json.loads(resp.read().decode())["data"][0]["id"]
        collect(args.base_url, model, args.n_docs, args.prompt_len, args.top_k, args.out)
    else:
        compare(args.ref, args.cand, args.out or None)


if __name__ == "__main__":
    main()
