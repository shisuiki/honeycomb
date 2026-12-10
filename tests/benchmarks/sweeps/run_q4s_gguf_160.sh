#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITES_DIR="$(cd "${SCRIPT_DIR}/../suites" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
WORK_DIR="${WORK_DIR:-${TMPDIR:-/tmp}/honeycomb_bench}"
mkdir -p "${WORK_DIR}"
LABEL="$1"
MODEL_PATH="$2"
PANELS="$3"
AGENT_LEVELS="$4"
DECODE_LEVELS="$5"
SPEC_JSON="$6"
shift 6
[ "${1:-}" = "--" ] && shift

RESDIR="${RESDIR:-${WORK_DIR}/card_results}"
mkdir -p "$RESDIR"
LOG="${RESDIR}/${LABEL}.server.log"
OUT="${RESDIR}/${LABEL}.json"
PORT="${PORT:-8012}"
VENV="${VENV:-/data/venvs/1cat_160}"

export PATH="/usr/local/cuda-12.9/bin:${VENV}/bin:${PATH}"
export CUDA_HOME="/usr/local/cuda-12.9"
export HF_HUB_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export CUDA_DISABLE_PERF_BOOST=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_SPINLOOP_EXT="${VLLM_USE_SPINLOOP_EXT:-1}"
export VLLM_V41_PIN_CORES="${VLLM_V41_PIN_CORES:-12,13,14,15}"
export VLLM_V41_PIN_ENGINE="${VLLM_V41_PIN_ENGINE:-16}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${WORK_DIR}/vllm_cache_${LABEL}}"
export Q27_FUSE="${Q27_FUSE:-0}"
export INKLING_V100="${INKLING_V100:-0}"
export Q4S_FUSE="${Q4S_FUSE:-0}"

cleanup() {
  if [ -n "${SRV_PID:-}" ]; then
    kill -TERM -- "-$SRV_PID" 2>/dev/null || kill -TERM "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 25); do
      kill -0 "$SRV_PID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$SRV_PID" 2>/dev/null || kill -KILL "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
  sleep 2
}
trap cleanup EXIT

SPEC_ARGS=()
if [ -n "$SPEC_JSON" ]; then
  SPEC_ARGS+=(--speculative-config "$SPEC_JSON")
fi

EXTRA_MODEL_ARGS=()
if [[ "$MODEL_PATH" != *.gguf ]]; then
  EXTRA_MODEL_ARGS+=(--language-model-only)
fi

T0=$(date +%s)
echo "=== [${LABEL}] Launching ${MODEL_PATH} on 1Cat-vLLM v1.6.0 (Q4S_FUSE=${Q4S_FUSE}, SPEC=${SPEC_JSON:-none}) ==="
setsid "${VENV}/bin/vllm" serve "$MODEL_PATH" \
  --served-model-name qwen4-35b-a3b \
  --tokenizer "${TOKENIZER_PATH:-/data/models/Qwen4-35B-A3B-NVFP4/tokenizer-compat}" \
  -tp 4 \
  --dtype half \
  --gpu-memory-utilization "${GPU_UTIL:-0.86}" \
  --max-model-len "${MAX_LEN:-32768}" \
  --max-num-seqs "${MAX_SEQS:-16}" \
  --max-num-batched-tokens "${MAX_BATCHED:-8192}" \
  --attention-backend FLASH_ATTN_V100 \
  --enable-prefix-caching \
  --partial-prefix-cache \
  --trust-remote-code \
  "${EXTRA_MODEL_ARGS[@]}" \
  --seed 0 \
  "${SPEC_ARGS[@]}" \
  "$@" \
  --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 < /dev/null &
SRV_PID=$!

READY=0
for _ in $(seq 1 900); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "[${LABEL}] SERVER CRASHED! Last 80 lines:"
    tail -n 80 "$LOG"
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done
[ "$READY" -eq 1 ] || { tail -n 80 "$LOG"; exit 1; }

T_BOOT=$(( $(date +%s) - T0 ))
echo "=== [${LABEL}] READY in ${T_BOOT}s ==="
grep -E "GPU KV cache size|Maximum concurrency|q4sfuse|SM70 auto-profile|HCX|HC4|HC shards|PLE|QSA|MTP|Model loading took|Graph capture headroom|GGUF" "$LOG" | grep -v "compilation_config\|vllm_config" | tail -n 40 || true

KV_CAP=$(${VENV}/bin/python - "$LOG" << "PY"
import re, sys
txt = open(sys.argv[1], errors="replace").read()
m = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
print(int(m.group(1).replace(",", "")) if m else 0)
PY
)

"${VENV}/bin/python" - "$PORT" << "PY"
import json, sys, urllib.request
port = sys.argv[1]
url = f"http://127.0.0.1:{port}/v1/completions"
for name, body in [
    ("T=0", {"model": "qwen4-35b-a3b", "prompt": "The capital of France is", "max_tokens": 24, "temperature": 0.0}),
    ("T=0.6", {"model": "qwen4-35b-a3b", "prompt": "def fib(n):\n", "max_tokens": 32, "temperature": 0.6}),
]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=180).read().decode())
    txt = d["choices"][0]["text"]
    print(f"  [SMOKE {name}] {txt!r}", flush=True)
    assert len(txt.strip()) > 0
PY

if [ -n "${COLLECT_KLD_OUT:-}" ]; then
  echo "=== [${LABEL}] Collecting KLD/NLL logprobs (${KLD_DOCS:-8} docs x ${KLD_LEN:-2048}) -> ${COLLECT_KLD_OUT} ==="
  "${VENV}/bin/python" "${SUITES_DIR}/eval_kld.py" collect \
    --base-url "http://127.0.0.1:${PORT}" \
    --model qwen4-35b-a3b \
    --n-docs "${KLD_DOCS:-8}" \
    --prompt-len "${KLD_LEN:-2048}" \
    --out "$COLLECT_KLD_OUT"
fi

if [ -n "$PANELS" ]; then
  "${VENV}/bin/python" "${SUITES_DIR}/bench_cards.py" \
    --base-url "http://127.0.0.1:${PORT}" \
    --model qwen4-35b-a3b \
    --label "$LABEL" \
    --out "$OUT" \
    --panels "$PANELS" \
    --context-mode long \
    --agent-levels "$AGENT_LEVELS" \
    --decode-levels "$DECODE_LEVELS" \
    --kv-capacity "$KV_CAP" \
    --merge
fi

METRICS=$(curl -fsS "http://127.0.0.1:${PORT}/metrics" || true)
"${VENV}/bin/python" - "$OUT" "$LOG" "$T_BOOT" << PY
import json, os, re, sys
out_p, log_p, t_boot = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = json.load(open(out_p)) if os.path.exists(out_p) else {"label": "$LABEL", "panels": {}}
txt = open(log_p, errors="replace").read()
d["boot_s"] = t_boot
m_kv = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt)
m_cc = re.search(r"Maximum concurrency.*?:\s*([\d.]+)x", txt)
if m_kv: d["kv_cache_tokens"] = int(m_kv.group(1).replace(",", ""))
if m_cc: d["max_conc_x"] = float(m_cc.group(1))
mtxt = """$METRICS"""
for k in ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_accepted_tokens_total", "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"):
    mm = re.search(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9eE.+-]+)", mtxt, re.M)
    if mm: d[k.split(":")[1]] = float(mm.group(1))
if d.get("spec_decode_num_drafts_total"):
    d["overall_tau"] = round(d["spec_decode_num_accepted_tokens_total"] / d["spec_decode_num_drafts_total"] + 1.0, 3)
json.dump(d, open(out_p, "w"), indent=2)
dec = d.get("panels", {}).get("decode", {})
ag = d.get("panels", {}).get("agentic", {})
pf = d.get("panels", {}).get("prefill", {})
print("[%s] DONE: kv=%s (%sx) tau=%s pf=%s C1=%s C4=%s C16=%s S1=%s S4=%s S16=%s" % (
    d.get("label"), d.get("kv_cache_tokens"), d.get("max_conc_x"), d.get("overall_tau"),
    pf.get("8192", {}).get("prompt_tok_s") or pf.get("4096", {}).get("prompt_tok_s"),
    dec.get("1",{}).get("agg_decode_tok_s"), dec.get("4",{}).get("agg_decode_tok_s"), dec.get("16",{}).get("agg_decode_tok_s"),
    ag.get("1",{}).get("agg_out_tok_s"), ag.get("4",{}).get("agg_out_tok_s"), ag.get("16",{}).get("agg_out_tok_s")
), flush=True)
PY
