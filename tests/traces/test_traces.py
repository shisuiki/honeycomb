"""Regression, schema, and hygiene checks across all checked-in Honeycomb testbench traces."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

TRACES_DIR = Path(__file__).resolve().parent

# Patterns that must never appear in a public repository's trace archives.
FORBIDDEN_PATTERNS = [
    re.compile(r"\b10\.42\.\d+\.\d+\b"),
    re.compile(r"\b192\.168\.\d+\.\d+\b"),
    re.compile(r"trycloudflare\.com", re.I),
    re.compile(r"\b(ghp_|gho_|sk-[A-Za-z0-9]{20,})"),
]


def _prom_metric(prom_text: str, name: str, label_substr: str = "") -> float:
    for line in prom_text.splitlines():
        if not line.startswith(name + "{"):
            continue
        if label_substr and label_substr not in line:
            continue
        return float(line.rsplit(" ", 1)[-1])
    raise KeyError(f"Metric {name} ({label_substr!r}) not found")


def test_traces_hygiene_no_private_ips_or_secrets() -> None:
    files = list(TRACES_DIR.rglob("*.json")) + list(TRACES_DIR.rglob("*.jsonl")) + list(TRACES_DIR.rglob("*.prom"))
    assert len(files) >= 60, f"Expected full trace archive, found only {len(files)} files"
    for f in files:
        txt = f.read_text(errors="replace")
        for pat in FORBIDDEN_PATTERNS:
            assert not pat.search(txt), f"Forbidden pattern {pat.pattern!r} found in {f}"


def test_mccall_live_swarm_trace_invariants() -> None:
    d = TRACES_DIR / "mccall_live_20261207T072400Z"
    meta = json.loads((d / "meta.json").read_text())
    windows = [json.loads(line) for line in (d / "vllm_timeline.jsonl").read_text().splitlines() if line.strip()]
    prom = (d / "metrics.prom").read_text()

    assert meta["trace_id"] == "mccall_live_20261207T072400Z"
    assert len(windows) == 38
    assert meta["totals"]["preemptions"] == 0
    assert meta["totals"]["requests"] == 120
    assert meta["totals"]["modules_built"] == 12
    assert 75.0 <= meta["totals"]["prefix_hit_pct"] <= 85.0

    # Cross-check Prometheus totals against meta.json
    p_total = _prom_metric(prom, "vllm:prompt_tokens_total")
    p_hit = _prom_metric(prom, "vllm:prompt_tokens_by_source_total", 'source="local_cache_hit"')
    p_comp = _prom_metric(prom, "vllm:prompt_tokens_by_source_total", 'source="local_compute"')
    assert int(p_total) == meta["totals"]["prompt_tokens"]
    assert int(p_hit) == meta["totals"]["cached_tokens"]
    assert int(p_hit + p_comp) == int(p_total)

    # Confirm the B=7 -> B=9..12 CUDA-graph padding cliff documented in the trace
    cb = meta["concurrency_breakdown"]
    assert cb["7"]["med_step_ms"] < 60.0
    assert cb["9"]["med_step_ms"] > cb["7"]["med_step_ms"] * 1.4
    assert cb["12"]["med_step_ms"] > cb["7"]["med_step_ms"] * 1.5


def test_tokenspeed_nvfp4_trace_invariants() -> None:
    d = TRACES_DIR / "tokenspeed_nvfp4"
    summary = json.loads((d / "summary.json").read_text())
    prom = (d / "metrics.prom").read_text()

    assert summary["totals"]["preemptions"] == 0
    assert summary["config"]["gpu_kv_tokens"] > 1_500_000
    drafts = _prom_metric(prom, "vllm:spec_decode_num_drafts_total")
    accepted = _prom_metric(prom, "vllm:spec_decode_num_accepted_tokens_total")
    assert int(drafts) == summary["totals"]["spec_drafts"]
    assert int(accepted) == summary["totals"]["spec_accepted_tokens"]
    assert math.isclose(accepted / drafts + 1.0, summary["totals"]["mean_acceptance_length_tau"], abs_tol=1e-3)


def test_convex_hull_v161_baselines() -> None:
    d = TRACES_DIR / "convex_hull_v161"
    files = sorted(d.glob("*.json"))
    assert len(files) >= 13

    by_name: dict[str, dict[str, dict]] = {}
    for f in files:
        rows = json.loads(f.read_text())
        assert isinstance(rows, list) and len(rows) >= 4
        case_map = {}
        for row in rows:
            assert row["bad"] == 0, f"Coherence failure in {f.name}:{row['case']}"
            assert row["agg_wall_tps"] > 0 and row["agg_dec_tps"] > 0
            case_map[row["case"]] = row
        by_name[f.stem] = case_map

    # v1.6.1 adaptive spec_k improves B=12 swarm throughput over v1.6.0 baseline
    base_b12 = by_name["bench_base_160"]["swarm_T07_B12"]["agg_dec_tps"]
    v161_b12 = by_name["bench_v161_speck_7_5_4"]["swarm_T07_B12"]["agg_dec_tps"]
    assert v161_b12 > base_b12 * 1.25


def test_kv_offload_s_gg_c_baselines() -> None:
    d = TRACES_DIR / "kv_offload_s_gg_c"
    files = sorted(d.glob("kvbench_*.json"))
    assert len(files) == 6

    loaded = {f.stem: json.loads(f.read_text()) for f in files}
    for name, obj in loaded.items():
        for rname, rdata in obj["rounds"].items():
            assert rdata["preemptions"] == 0, f"Preemption in {name}:{rname}"
            if "tier" in name:
                assert rdata["bad"] == 0, f"Coherence failure in {name}:{rname}"
            nr = rdata.get("needle_recall")
            if nr and nr != "n/a":
                hit, tot = (int(x) for x in nr.split("/"))
                assert hit == tot, f"Needle recall drop in {name}:{rname}: {nr}"

    # Tier-1 DRAM & Tier-2 Flash Ring dramatically cut Round-2 returning-session TTFT vs baseline
    q4s_base_ttft = loaded["kvbench_q4s_baseline"]["rounds"]["round2"]["ttft_p50_ms"]
    q4s_t1_r2 = loaded["kvbench_q4s_tier1"]["rounds"]["round2"]
    q4s_t2_r2 = loaded["kvbench_q4s_tier2"]["rounds"]["round2"]
    q4s_t2w_r2 = loaded["kvbench_q4s_tier2_warm"]["rounds"]["round2"]
    assert q4s_t1_r2["ttft_p50_ms"] < q4s_base_ttft * 0.25
    assert q4s_t2_r2["ttft_p50_ms"] < q4s_base_ttft * 0.25
    assert q4s_t2w_r2["ttft_p50_ms"] < q4s_base_ttft * 0.25
    assert q4s_t1_r2["ext_prefix_hit_pct"] >= 90.0
    assert q4s_t2_r2["ext_prefix_hit_pct"] >= 90.0
    assert loaded["kvbench_q27_tier2"]["rounds"]["round2"]["ext_prefix_hit_pct"] >= 50.0


def test_v100_sm_split_and_q4sfuse_uva_baselines() -> None:
    d = TRACES_DIR / "v100_sm_split"
    sm229 = json.loads((d / "sm_split_229W_final.json").read_text())
    uva229 = json.loads((d / "q4sfuse_uva_229W.json").read_text())
    uva300 = json.loads((d / "q4sfuse_uva_300W.json").read_text())

    assert sm229["n_sms"] == 80
    # Verify Exp 3C (76/4 MMA + Host-UVA PCIe) achieves >40% wall-time reduction vs sequential
    exp3c = sm229["exp3_colocation"]["3C_HOST_UVA_PCIE"]
    seq_row = next(r for r in exp3c if r["mode"] == "sequential" and r["data"] == "rand")
    coloc_rows = [r for r in exp3c if r["mode"] == "colocated" and r["data"] == "rand"]
    assert all(r["disjoint_smids"] for r in coloc_rows)
    best_split_ms = min(r["time_ms"] for r in coloc_rows)
    assert best_split_ms < seq_row["time_ms"] * 0.60

    # Verify q4sfuse QSA prefill 8c + 52 KiB SMEM beats 8c + 0 B SMEM at M=4096 and M=8192 @ 229W
    by_m_229 = {row["M"]: row for row in uva229["bench_b_qsa_prefill"]}
    assert by_m_229[4096]["async_8c_52k_us"] < by_m_229[4096]["async_8c_us"] * 0.92
    assert by_m_229[8192]["async_8c_52k_us"] < by_m_229[8192]["async_8c_us"] * 0.95

    # Verify 300W speedup >20% at M=4096 and M=8192
    by_m_300 = {row["M"]: row for row in uva300["bench_b_qsa_prefill"]}
    assert by_m_300[4096]["async_8c_52k_us"] < by_m_300[4096]["total_sync_us"] * 0.80
    assert by_m_300[8192]["async_8c_52k_us"] < by_m_300[8192]["total_sync_us"] * 0.80


def test_v160_card_results_valid_schema() -> None:
    d = TRACES_DIR / "card_results_v160"
    cards = sorted(d.glob("*.json"))
    assert len(cards) >= 30
    for c in cards:
        obj = json.loads(c.read_text())
        assert isinstance(obj, dict)
        assert "label" in obj and "panels" in obj
        assert obj.get("kv_cache_tokens", 0) > 0


def test_v031_card_results_valid_schema_and_regressions() -> None:
    d = TRACES_DIR / "card_results_v031"
    cards = sorted(d.glob("*.json"))
    assert len(cards) == 28, f"Expected all 28 v0.3.1 sweep JSONs, found {len(cards)}"
    by_stem = {}
    for c in cards:
        obj = json.loads(c.read_text())
        assert isinstance(obj, dict)
        assert "label" in obj and "panels" in obj
        assert obj.get("kv_cache_tokens", 0) > 0
        by_stem[c.stem] = obj

    # Verify headline v0.3.1 / 1Cat-vLLM v1.6.1 S=16 & KV capacity invariants across all 3 models
    q4s_fp4 = by_stem["q4s_v161_s874_refine_off"]
    q4s_i8 = by_stem["q4s_v161_s874_refine_int8kv"]
    q4s_q6 = by_stem["q4s_v161_gguf_q6kxl_refine_off"]
    q4s_st = by_stem["q4s_v161_stock_mtp4"]
    q27_fp8 = by_stem["q27_v161_fp8_dfly2"]
    q27_st = by_stem["q27_v161_stock_mtp4_fp8"]
    ink_fp8 = by_stem["ink_v161_fp8_dfly2"]

    assert q4s_fp4["panels"]["agentic"]["16"]["agg_out_tok_s"] > 440.0
    assert q4s_i8["panels"]["agentic"]["16"]["agg_out_tok_s"] > 400.0
    assert q4s_q6["panels"]["agentic"]["16"]["agg_out_tok_s"] > 420.0
    assert q4s_fp4["kv_cache_tokens"] > q4s_st["kv_cache_tokens"] * 2.5
    assert q27_fp8["panels"]["agentic"]["16"]["agg_out_tok_s"] > q27_st["panels"]["agentic"]["16"]["agg_out_tok_s"] * 2.4
    assert ink_fp8["panels"]["agentic"]["16"]["agg_out_tok_s"] > 420.0
    assert ink_fp8["panels"]["decode"]["32"]["agg_decode_tok_s"] > 2200.0
