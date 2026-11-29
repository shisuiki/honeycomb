#!/usr/bin/env python3
"""Two-tier idle-gated health canary, KV prefix-cache DRAM demotion, and multi-day VRAM scrub.

Designed for long-running ECC-off / HBM2-overclocked vLLM servers on Tesla V100:

  1. `canary` (Tier 1, e.g. every 4 h via systemd timer):
     - Runs ONLY when vLLM `/metrics` reports 0 running & 0 waiting requests.
     - Checks `dmesg` for new NVRM Xids and verifies hardware-metered HBM2 clocks
       via `v100-unlock status` (if installed).
     - Enforces configurable GPU KV prefix-cache max lifetime (`--kv-max-age-hours`):
       calls `POST /reset_prefix_cache` (with `reset_external=false` by default) to
       evict aged GPU VRAM KV blocks while keeping the ECC-protected host system DRAM
       offload cache (`--kv-offloading-backend native`) warm and intact.
     - Runs 4 diverse greedy+logprobs canary prompts + 1 fresh-nonce prompt (bypasses
       prefix cache) against golden per-model references recorded on clean boot.
     - Distinguishes transient glitches (retry passes -> warn + count) from persistent
       weight/graph/KV corruption (retry fails -> trigger `scrub` if `--auto-heal`).

  2. `scrub` (Tier 2, e.g. every 4 days at 04:00 via systemd timer):
     - Strictly idle-gated: waits for continuous 0 running/waiting requests AND refuses
       to touch GPUs if an unmanaged (non-systemd-service) CUDA process is active.
     - Stops the active managed user vLLM systemd service, runs `v100_mem_scrub.py`
       across all GPUs (full-VRAM pattern verify + deterministic FP16 GEMM SHA-256),
       restarts the vLLM service (reloading pristine weights + CUDA graphs from disk),
       waits for `/health`, and runs a post-boot canary check.
     - On scrub error: logs a loud CRITICAL alert. Never auto-reverts HBM2 clocks
       unless `--fallback-to-stock` is explicitly requested.

  3. `kv-demote`:
     - Immediately (when idle) clears GPU VRAM prefix cache via `POST /reset_prefix_cache`
       while keeping ECC system DRAM offload cache intact (unless `--reset-external`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


CANARY_PROMPTS = [
    ("math", "Compute 37 * 43 + 19 step by step and end with the exact integer."),
    ("code", "Write a concise Python function fib(n) returning the nth Fibonacci number iteratively."),
    ("json", 'Return a valid JSON object with keys "a", "b", "c" mapped to 1, 2, 3 and nothing else.'),
    ("prose", "In two concise sentences, explain why HBM2 memory bandwidth bottlenecks LLM token generation."),
]


def utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def append_jsonl(log_path: Path, event: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, separators=(",", ":")) + "\n")


def append_event_line(events_log: Path | None, severity: str, msg: str) -> None:
    if not events_log:
        return
    try:
        events_log.parent.mkdir(parents=True, exist_ok=True)
        with events_log.open("a", encoding="utf-8") as f:
            f.write(f"{utc_iso()} [v100-health:{severity}] {msg}\n")
    except OSError:
        pass


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return dict(default)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return dict(default)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def http_json(url: str, payload: dict[str, Any] | None = None, method: str | None = None, timeout: float = 30.0) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if payload is not None else "GET"))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body) if body.strip() else {}
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace") if e.fp else ""
        return e.code, body


def get_vllm_metrics(base_url: str, timeout: float = 5.0) -> dict[str, float] | None:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/metrics", timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([+-]?[0-9.eE+-]+|NaN|Inf)$", line.strip())
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        try:
            val = float(v)
        except ValueError:
            continue
        if k in (
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
            "vllm:kv_cache_usage_perc",
            "vllm:gpu_cache_usage_perc",
            "vllm:spec_decode_draft_acceptance_rate",
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_queries_total",
        ):
            metrics[k] = metrics.get(k, 0.0) + val
    return metrics


def get_served_model(base_url: str, timeout: float = 5.0) -> str | None:
    try:
        code, data = http_json(f"{base_url.rstrip('/')}/v1/models", timeout=timeout)
        if code == 200 and isinstance(data, dict) and data.get("data"):
            return str(data["data"][0]["id"])
    except Exception:
        pass
    return None


def wait_for_idle(base_url: str, hold_sec: float, deadline_sec: float) -> tuple[bool, dict[str, float] | None]:
    """Wait until running==0 and waiting==0 continuously for hold_sec."""
    t_start = time.monotonic()
    idle_since: float | None = None
    last_m: dict[str, float] | None = None
    while True:
        m = get_vllm_metrics(base_url)
        last_m = m
        if m is None:
            return False, None
        busy = (m.get("vllm:num_requests_running", 0.0) > 0.0) or (
            m.get("vllm:num_requests_waiting", 0.0) > 0.0
        )
        now = time.monotonic()
        if not busy:
            if idle_since is None:
                idle_since = now
            if (now - idle_since) >= hold_sec:
                return True, m
        else:
            idle_since = None
        if (now - t_start) >= deadline_sec:
            return False, last_m
        time.sleep(min(2.0, max(0.25, hold_sec / 4.0)))


def check_dmesg_xids(state: dict[str, Any]) -> list[str]:
    """Return any new NVRM Xid/SXid/fallen-off lines since last cursor."""
    try:
        out = subprocess.check_output(
            ["journalctl", "-k", "--no-pager", "-o", "short-iso", "-n", "500"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    pat = re.compile(r"NVRM:\s*(?:Xid|SXid)|fallen off the bus", re.IGNORECASE)
    matches = [ln.strip() for ln in out.splitlines() if pat.search(ln)]
    last_seen = state.get("last_xid_line")
    if last_seen and last_seen in matches:
        idx = len(matches) - 1 - matches[::-1].index(last_seen)
        new_lines = matches[idx + 1 :]
    elif last_seen:
        new_lines = matches
    else:
        # First run: initialize cursor without retroactively alerting on historical boot noise
        new_lines = []
    if matches:
        state["last_xid_line"] = matches[-1]
    return new_lines


def check_hbm_clocks(unlock_bin: str) -> dict[str, Any]:
    if not unlock_bin or not Path(unlock_bin).exists():
        return {"checked": False}
    try:
        out = subprocess.check_output([unlock_bin, "status"], text=True, stderr=subprocess.STDOUT, timeout=15)
        metered = [float(x) for x in re.findall(r"metered\s+([0-9.]+)", out)]
        return {"checked": True, "ok": len(metered) > 0, "metered_mhz": metered, "raw": out.strip()}
    except Exception as e:
        return {"checked": True, "ok": False, "error": str(e)}


def reset_kv_prefix_cache(base_url: str, reset_external: bool = False) -> tuple[bool, str]:
    qs = "reset_external=true" if reset_external else "reset_external=false"
    url = f"{base_url.rstrip('/')}/reset_prefix_cache?{qs}"
    try:
        code, body = http_json(url, payload=None, method="POST", timeout=15.0)
        if code == 200:
            mode = "GPU+DRAM (reset_external=true)" if reset_external else "GPU VRAM only (ECC DRAM offload preserved)"
            return True, f"200 OK ({mode})"
        if code == 404:
            return False, "404 Not Found (enable VLLM_SERVER_DEV_MODE=1 on private LAN to expose /reset_prefix_cache)"
        return False, f"HTTP {code}: {str(body)[:200]}"
    except Exception as e:
        return False, f"error: {e}"


def run_prompt_canary(
    base_url: str,
    model: str,
    prompt_text: str,
    max_tokens: int = 48,
    timeout: float = 45.0,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "logprobs": True,
        "top_logprobs": 2,
    }
    t0 = time.monotonic()
    code, data = http_json(f"{base_url.rstrip('/')}/v1/chat/completions", payload=payload, timeout=timeout)
    wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
    if code != 200 or not isinstance(data, dict) or not data.get("choices"):
        return {"ok": False, "error": f"HTTP {code}: {str(data)[:200]}", "wall_ms": wall_ms}

    ch = data["choices"][0]
    lp_items = (ch.get("logprobs") or {}).get("content") or []
    tokens = [x.get("token", "") for x in lp_items]
    logprobs = [float(x.get("logprob", 0.0)) for x in lp_items]
    msg = ch.get("message") or {}
    text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")

    bad_lp = [lp for lp in logprobs if math.isnan(lp) or math.isinf(lp) or lp > 0.01]
    if bad_lp:
        return {"ok": False, "error": f"NaN/Inf/invalid logprobs detected: {bad_lp[:5]}", "wall_ms": wall_ms}
    if not tokens and not text.strip():
        return {"ok": False, "error": "empty completion", "wall_ms": wall_ms}

    return {
        "ok": True,
        "wall_ms": wall_ms,
        "n_tokens": len(tokens),
        "tokens": tokens,
        "logprobs": [round(lp, 5) for lp in logprobs],
        "text_preview": text[:160],
    }


def compare_against_golden(
    name: str,
    cur: dict[str, Any],
    ref: dict[str, Any],
    max_lp_drift: float,
    min_token_match_ratio: float,
) -> tuple[bool, str]:
    if not cur.get("ok"):
        return False, f"{name}: request failed ({cur.get('error')})"
    t_cur, t_ref = cur.get("tokens", []), ref.get("tokens", [])
    lp_cur, lp_ref = cur.get("logprobs", []), ref.get("logprobs", [])
    n = min(len(t_cur), len(t_ref))
    if n == 0:
        return False, f"{name}: zero tokens returned"
    matches = sum(1 for a, b in zip(t_cur[:n], t_ref[:n]) if a == b)
    ratio = matches / max(len(t_cur), len(t_ref))
    # Compare logprobs on matching prefix (divergent token naturally shifts downstream logprobs)
    prefix_lps = []
    for a, b, la, lb in zip(t_cur[:n], t_ref[:n], lp_cur[:n], lp_ref[:n]):
        if a != b:
            break
        prefix_lps.append(abs(la - lb))
    max_dlp = max(prefix_lps, default=0.0)
    if ratio < min_token_match_ratio:
        return False, f"{name}: token match {matches}/{max(len(t_cur), len(t_ref))} ({ratio:.2f} < {min_token_match_ratio:.2f})"
    if max_dlp > max_lp_drift:
        return False, f"{name}: max |d_logprob|={max_dlp:.4f} > {max_lp_drift:.4f}"
    return True, f"{name}: ok (match={ratio:.2f}, max_dlp={max_dlp:.4f}, {cur['wall_ms']}ms)"


def detect_active_user_vllm_service(user: str, candidates: list[str]) -> str | None:
    uid = subprocess.check_output(["id", "-u", user], text=True).strip()
    env = dict(os.environ)
    env["XDG_RUNTIME_DIR"] = f"/run/user/{uid}"
    for unit in candidates:
        cmd = ["systemctl", "--user", "is-active", unit]
        if os.geteuid() == 0 and os.environ.get("USER") != user:
            cmd = ["sudo", "-u", user, f"XDG_RUNTIME_DIR=/run/user/{uid}", *cmd]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if p.returncode == 0 and p.stdout.strip() == "active":
            return unit
    return None


def user_systemctl(user: str, action: str, unit: str) -> None:
    uid = subprocess.check_output(["id", "-u", user], text=True).strip()
    cmd = ["systemctl", "--user", action, unit]
    if os.geteuid() == 0 and os.environ.get("USER") != user:
        cmd = ["sudo", "-u", user, f"XDG_RUNTIME_DIR=/run/user/{uid}", *cmd]
    subprocess.check_call(cmd)


def get_unit_pids(user: str, unit: str) -> set[int]:
    uid = subprocess.check_output(["id", "-u", user], text=True).strip()
    cmd = ["systemctl", "--user", "status", "--no-pager", unit]
    if os.geteuid() == 0 and os.environ.get("USER") != user:
        cmd = ["sudo", "-u", user, f"XDG_RUNTIME_DIR=/run/user/{uid}", *cmd]
    p = subprocess.run(cmd, capture_output=True, text=True)
    return {int(m) for m in re.findall(r"[├└│]\s*─?\s*(\d+)\s", p.stdout)}


def get_gpu_compute_pids() -> set[int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    )
    pids = set()
    for ln in out.strip().splitlines():
        ln = ln.strip()
        if ln.isdigit():
            pids.add(int(ln))
    return pids


def cmd_kv_demote(args: argparse.Namespace) -> int:
    idle, _ = wait_for_idle(args.url, hold_sec=args.idle_hold_sec, deadline_sec=args.idle_deadline_sec)
    if not idle:
        print("SKIP: server unreachable or remained busy; skipping KV demotion.")
        return 0
    ok, msg = reset_kv_prefix_cache(args.url, reset_external=args.reset_external)
    state_path = args.state_dir / "state.json"
    state = load_json(state_path, {})
    if ok:
        state["last_kv_reset_ts"] = time.time()
        save_json(state_path, state)
    ev = {"ts": utc_iso(), "kind": "kv_demote", "ok": ok, "reset_external": args.reset_external, "detail": msg}
    append_jsonl(args.log_file, ev)
    print(json.dumps(ev))
    return 0 if ok else 1


def cmd_scrub(args: argparse.Namespace) -> int:
    unit = args.vllm_service
    if not unit:
        unit = detect_active_user_vllm_service(args.vllm_user, [u.strip() for u in args.service_candidates.split(",") if u.strip()])

    # Safety invariant: never kill unmanaged / manual GPU jobs (e.g. ad-hoc benchmarks on another port).
    gpu_pids = get_gpu_compute_pids()
    managed_pids = get_unit_pids(args.vllm_user, unit) if unit else set()
    foreign_pids = gpu_pids - managed_pids
    if foreign_pids:
        ev = {
            "ts": utc_iso(),
            "kind": "scrub",
            "status": "skipped_unmanaged_gpu_jobs",
            "foreign_pids": sorted(foreign_pids),
            "managed_unit": unit,
        }
        append_jsonl(args.log_file, ev)
        print(json.dumps(ev))
        return 0

    if unit:
        idle, _ = wait_for_idle(args.url, hold_sec=args.idle_hold_sec, deadline_sec=args.idle_deadline_sec)
        if not idle and get_served_model(args.url) is not None:
            ev = {"ts": utc_iso(), "kind": "scrub", "status": "deferred_busy", "managed_unit": unit}
            append_jsonl(args.log_file, ev)
            print(json.dumps(ev))
            return 0
        print(f"[scrub] Stopping {unit} (user={args.vllm_user})...", flush=True)
        user_systemctl(args.vllm_user, "stop", unit)
        time.sleep(3.0)

    golden_scrub = args.state_dir / "golden_mem_scrub.json"
    scrub_cmd = [
        args.python_bin,
        str(args.scrub_script),
        "--soak-sec",
        str(args.soak_sec),
    ]
    if golden_scrub.exists():
        scrub_cmd.extend(["--golden", str(golden_scrub)])
    else:
        scrub_cmd.extend(["--save-golden", str(golden_scrub)])

    scrub_ok = False
    scrub_report: dict[str, Any] = {}
    fallback_triggered = False
    try:
        proc = subprocess.run(scrub_cmd, capture_output=True, text=True, timeout=600)
        scrub_ok = proc.returncode == 0
        try:
            scrub_report = json.loads(proc.stdout)
        except Exception:
            scrub_report = {"raw_stdout": proc.stdout[-800:], "raw_stderr": proc.stderr[-800:]}
    except Exception as e:
        scrub_report = {"error": str(e)}

    if not scrub_ok:
        msg = f"VRAM scrub FAILED at current clocks: {scrub_report.get('failures', scrub_report)}"
        append_event_line(args.events_log, "CRITICAL", msg)
        if args.fallback_to_stock and args.unlock_bin and Path(args.unlock_bin).exists():
            subprocess.run([args.unlock_bin, "restore"], check=False)
            fallback_triggered = True
            append_event_line(args.events_log, "WARN", "Executed opt-in --fallback-to-stock (v100-unlock restore -> 877.5 MHz)")

    restarted_ok = True
    if unit:
        print(f"[scrub] Restarting {unit} (reloading fresh weights + CUDA graphs)...", flush=True)
        user_systemctl(args.vllm_user, "start", unit)
        restarted_ok = False
        for _ in range(60):
            try:
                code, _ = http_json(f"{args.url.rstrip('/')}/health", timeout=3.0)
                if code == 200:
                    restarted_ok = True
                    break
            except Exception:
                pass
            time.sleep(3.0)

    state_path = args.state_dir / "state.json"
    state = load_json(state_path, {})
    state["last_scrub_ts"] = time.time()
    state["last_kv_reset_ts"] = time.time()
    state["transients_24h"] = []
    save_json(state_path, state)

    ev = {
        "ts": utc_iso(),
        "kind": "scrub",
        "passed": scrub_ok and restarted_ok,
        "scrub_ok": scrub_ok,
        "restarted_ok": restarted_ok,
        "managed_unit": unit,
        "fallback_triggered": fallback_triggered,
        "failures": scrub_report.get("failures", []),
        "triad_gbps": [g.get("triad_gbps") for g in scrub_report.get("gpus", [])],
    }
    append_jsonl(args.log_file, ev)
    print(json.dumps(ev, indent=2))
    return 0 if (scrub_ok and restarted_ok) else 1


def cmd_canary(args: argparse.Namespace) -> int:
    model = get_served_model(args.url)
    if not model:
        ev = {"ts": utc_iso(), "kind": "canary", "status": "skipped_no_server", "url": args.url}
        append_jsonl(args.log_file, ev)
        print(json.dumps(ev))
        return 0

    idle, metrics = wait_for_idle(args.url, hold_sec=2.0, deadline_sec=args.idle_wait_sec)
    if not idle:
        ev = {"ts": utc_iso(), "kind": "canary", "status": "deferred_busy", "model": model}
        append_jsonl(args.log_file, ev)
        print(json.dumps(ev))
        return 0

    state_path = args.state_dir / "state.json"
    state = load_json(state_path, {})
    new_xids = check_dmesg_xids(state)
    hbm_info = check_hbm_clocks(args.unlock_bin)

    # Optional periodic GPU KV prefix-cache demotion to ECC-protected host DRAM
    kv_demote_info: dict[str, Any] = {"action": "none"}
    if args.kv_max_age_hours > 0:
        last_kv = float(state.get("last_kv_reset_ts", 0.0))
        age_h = (time.time() - last_kv) / 3600.0 if last_kv > 0 else args.kv_max_age_hours + 1.0
        if age_h >= args.kv_max_age_hours:
            ok_kv, msg_kv = reset_kv_prefix_cache(args.url, reset_external=args.kv_reset_external)
            kv_demote_info = {"action": "reset_prefix_cache", "ok": ok_kv, "age_hours": round(age_h, 2), "detail": msg_kv}
            if ok_kv:
                state["last_kv_reset_ts"] = time.time()

    safe_model = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model)
    golden_path = args.state_dir / f"golden_canary_{safe_model}.json"
    golden = load_json(golden_path, {})

    def run_suite(nonce: str = "") -> tuple[dict[str, Any], list[str]]:
        outputs: dict[str, Any] = {}
        details: list[str] = []
        for name, prompt in CANARY_PROMPTS:
            outputs[name] = run_prompt_canary(args.url, model, nonce + prompt, max_tokens=args.max_tokens)
        # Fresh-nonce probe always exercises uncached prefill + new KV allocation
        fresh_nonce = f"[probe-{int(time.time())}] "
        outputs["fresh_kv"] = run_prompt_canary(
            args.url,
            model,
            fresh_nonce + "Reply with the exact sum of 144 + 233 and nothing else.",
            max_tokens=24,
        )
        return outputs, details

    outputs, _ = run_suite()
    failures: list[str] = []
    notes: list[str] = []

    if not golden.get("prompts"):
        # Record initial golden baseline for this model (only if all prompts returned clean outputs)
        if all(v.get("ok") for v in outputs.values()):
            save_json(
                golden_path,
                {
                    "created_ts": utc_iso(),
                    "model": model,
                    "prompts": {k: outputs[k] for k, _ in CANARY_PROMPTS},
                },
            )
            notes.append(f"initialized golden canary baseline at {golden_path}")
        else:
            failures.append("failed to initialize golden baseline: one or more prompts errored")
    else:
        for name, _ in CANARY_PROMPTS:
            ok_p, msg_p = compare_against_golden(
                name,
                outputs[name],
                golden["prompts"][name],
                max_lp_drift=args.max_logprob_drift,
                min_token_match_ratio=args.min_token_match,
            )
            if ok_p:
                notes.append(msg_p)
            else:
                failures.append(msg_p)

    # Verify fresh_kv sanity (no NaN/Inf/empty; answer contains 377)
    fk = outputs["fresh_kv"]
    if not fk.get("ok") or "377" not in fk.get("text_preview", ""):
        failures.append(f"fresh_kv sanity failed: {fk.get('error') or fk.get('text_preview', '')[:80]}")

    if new_xids:
        failures.append(f"new NVRM Xid(s): {new_xids[-1]}")

    classification = "ok"
    escalated_scrub = False

    if failures:
        # Retry once (clearing GPU prefix cache first if available) to separate transient vs persistent corruption
        reset_kv_prefix_cache(args.url, reset_external=False)
        retry_out, _ = run_suite()
        retry_failures: list[str] = []
        if golden.get("prompts"):
            for name, _ in CANARY_PROMPTS:
                ok_p, msg_p = compare_against_golden(
                    name,
                    retry_out[name],
                    golden["prompts"][name],
                    max_lp_drift=args.max_logprob_drift,
                    min_token_match_ratio=args.min_token_match,
                )
                if not ok_p:
                    retry_failures.append(msg_p)
        if not retry_out["fresh_kv"].get("ok") or "377" not in retry_out["fresh_kv"].get("text_preview", ""):
            retry_failures.append("fresh_kv retry failed")

        now_ts = time.time()
        recent = [ts for ts in state.get("transients_24h", []) if (now_ts - ts) <= 86400.0]

        if not retry_failures and not new_xids:
            classification = "transient_anomaly"
            recent.append(now_ts)
            state["transients_24h"] = recent
            append_event_line(
                args.events_log,
                "WARN",
                f"Transient canary anomaly ({len(recent)}/{args.max_transients_24h} in 24h): {'; '.join(failures)}",
            )
            if args.auto_heal and len(recent) >= args.max_transients_24h:
                escalated_scrub = True
        else:
            classification = "persistent_corruption"
            append_event_line(
                args.events_log,
                "CRITICAL",
                f"Persistent canary failure on {model}: {'; '.join(retry_failures or failures)}",
            )
            if args.auto_heal:
                escalated_scrub = True

    state["last_canary_ts"] = time.time()
    save_json(state_path, state)

    ev = {
        "ts": utc_iso(),
        "kind": "canary",
        "model": model,
        "status": classification,
        "failures": failures,
        "notes": notes,
        "new_xids": new_xids,
        "hbm_clocks": hbm_info.get("metered_mhz"),
        "spec_accept_rate": (metrics or {}).get("vllm:spec_decode_draft_acceptance_rate"),
        "kv_demote": kv_demote_info,
        "escalated_scrub": escalated_scrub,
    }
    append_jsonl(args.log_file, ev)
    print(json.dumps(ev, indent=2))

    if escalated_scrub:
        scrub_args = argparse.Namespace(
            url=args.url,
            vllm_user=args.vllm_user,
            vllm_service=args.vllm_service,
            service_candidates=args.service_candidates,
            idle_hold_sec=10.0,
            idle_deadline_sec=300.0,
            python_bin=args.python_bin,
            scrub_script=args.scrub_script,
            soak_sec=args.scrub_soak_sec,
            fallback_to_stock=args.fallback_to_stock,
            unlock_bin=args.unlock_bin,
            state_dir=args.state_dir,
            log_file=args.log_file,
            events_log=args.events_log,
        )
        return cmd_scrub(scrub_args)

    return 0 if classification in ("ok", "transient_anomaly") else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("VLLM_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--vllm-user", default=os.environ.get("VLLM_USER", "endmin"))
    ap.add_argument("--vllm-service", default=os.environ.get("VLLM_SERVICE", ""))
    ap.add_argument(
        "--service-candidates",
        default=os.environ.get("VLLM_SERVICE_CANDIDATES", "inkling-vllm.service,qwen38-vllm.service"),
    )
    ap.add_argument("--state-dir", type=Path, default=Path(os.environ.get("V100_HEALTH_STATE_DIR", "/var/lib/v100-health")))
    ap.add_argument("--log-file", type=Path, default=Path(os.environ.get("V100_HEALTH_LOG", "/var/log/v100-smi/health.jsonl")))
    ap.add_argument("--events-log", type=Path, default=Path(os.environ.get("V100_EVENTS_LOG", "/var/log/v100-smi/events.log")))
    ap.add_argument("--unlock-bin", default=os.environ.get("V100_UNLOCK_BIN", "/usr/local/sbin/v100-unlock"))
    ap.add_argument("--python-bin", default=os.environ.get("V100_SCRUB_PYTHON", "/data/venvs/1cat_154/bin/python"))
    ap.add_argument("--scrub-script", type=Path, default=Path(os.environ.get("V100_SCRUB_SCRIPT", "/usr/local/sbin/v100_mem_scrub.py")))
    ap.add_argument("--fallback-to-stock", action="store_true", default=os.environ.get("FALLBACK_TO_STOCK", "0") == "1")

    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_c = sub.add_parser("canary", help="Run idle-gated Tier 1 sparse canary + optional KV DRAM demotion")
    sp_c.add_argument("--idle-wait-sec", type=float, default=float(os.environ.get("CANARY_IDLE_WAIT_SEC", "60")))
    sp_c.add_argument("--max-tokens", type=int, default=int(os.environ.get("CANARY_MAX_TOKENS", "48")))
    sp_c.add_argument("--max-logprob-drift", type=float, default=float(os.environ.get("CANARY_MAX_LOGPROB_DRIFT", "0.08")))
    sp_c.add_argument("--min-token-match", type=float, default=float(os.environ.get("CANARY_MIN_TOKEN_MATCH", "0.95")))
    sp_c.add_argument("--kv-max-age-hours", type=float, default=float(os.environ.get("KV_MAX_AGE_HOURS", "24")))
    sp_c.add_argument("--kv-reset-external", action="store_true", default=os.environ.get("KV_RESET_EXTERNAL", "0") == "1")
    sp_c.add_argument("--max-transients-24h", type=int, default=int(os.environ.get("MAX_TRANSIENTS_24H", "3")))
    sp_c.add_argument("--auto-heal", action="store_true", default=os.environ.get("AUTO_HEAL", "1") == "1")
    sp_c.add_argument("--no-auto-heal", dest="auto_heal", action="store_false")
    sp_c.add_argument("--scrub-soak-sec", type=float, default=float(os.environ.get("SCRUB_SOAK_SEC", "15")))

    sp_s = sub.add_parser("scrub", help="Run idle-gated Tier 2 full-VRAM scrub + cold managed vLLM reload")
    sp_s.add_argument("--idle-hold-sec", type=float, default=float(os.environ.get("SCRUB_IDLE_HOLD_SEC", "60")))
    sp_s.add_argument("--idle-deadline-sec", type=float, default=float(os.environ.get("SCRUB_IDLE_DEADLINE_SEC", "3600")))
    sp_s.add_argument("--soak-sec", type=float, default=float(os.environ.get("SCRUB_SOAK_SEC", "15")))

    sp_k = sub.add_parser("kv-demote", help="Clear GPU VRAM KV prefix cache while preserving ECC host DRAM offload")
    sp_k.add_argument("--idle-hold-sec", type=float, default=5.0)
    sp_k.add_argument("--idle-deadline-sec", type=float, default=120.0)
    sp_k.add_argument("--reset-external", action="store_true", default=False)

    args = ap.parse_args()
    if args.cmd == "canary":
        return cmd_canary(args)
    if args.cmd == "scrub":
        return cmd_scrub(args)
    if args.cmd == "kv-demote":
        return cmd_kv_demote(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
