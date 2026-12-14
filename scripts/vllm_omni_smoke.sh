#!/usr/bin/env bash
# vLLM-Omni smoke test of the merged Masry checkpoint on this 8 GB GPU (time-boxed).
# Tries, in order, until one serves 5 items:
#   A  bf16, configs/vllm_omni_voxcpm2_8gb.yaml (KV 512 MiB, 1 seq, eager)
#   B  bf16, even smaller (KV 256 MiB, max_model_len 1024, gpu_memory_utilization 0.95)
#   C  B + `quantization: fp8` (turned out to be a no-op for VoxCPM2: 0 layers quantized)
# Each attempt: start `vllm serve --omni` in a memory-capped scope, wait for /health,
# run scripts/vllm_omni_client.py, stop the server. Logs: results/logs/vllm_omni_<attempt>.log,
# summary: artifacts/smoke/vllm_omni_attempts.json. Requires the venv at ~/venvs/vllm-omni
# (Python 3.12, vllm==0.34.0, vllm-omni==0.34.0, voxcpm==2.0.3).
set -uo pipefail
cd "$(dirname "$0")/.."
VENV=$HOME/venvs/vllm-omni
MODEL=$PWD/artifacts/merged/masry-bf16
BUDGET_S=${BUDGET_S:-2700}
START=$(date +%s)
LOG_DIR=results/logs; mkdir -p "$LOG_DIR" artifacts/smoke
SUMMARY=artifacts/smoke/vllm_omni_attempts.json
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 VOXCPM2_CPU_STAGE=1  # needs the local talker patch (docs/limitations.md)
[ -f "$SUMMARY" ] || echo "[]" > "$SUMMARY"

record() {  # record <attempt> <status> <detail>
  python3 - "$SUMMARY" "$1" "$2" "$3" "$4" <<'EOF'
import json, sys
p, a, s, d, peak = sys.argv[1:]
r = json.load(open(p)); r.append({"attempt": a, "status": s, "detail": d[-3000:], "peak_device_used_mib": peak})
json.dump(r, open(p, "w"), indent=1)
EOF
}

make_cfg() {  # make_cfg <attempt> -> path
  local a=$1 f=artifacts/smoke/vllm_omni_$1.yaml
  cp configs/vllm_omni_voxcpm2_8gb.yaml "$f"
  if [ "$a" != A ]; then
    sed -i -e 's/kv_cache_memory_bytes: .*/kv_cache_memory_bytes: 268435456  # 256 MiB/' \
           -e 's/max_model_len: 2048/max_model_len: 1024/' -e 's/max_num_batched_tokens: 2048/max_num_batched_tokens: 1024/' \
           -e 's/max_tokens: 2048/max_tokens: 1024/' -e 's/gpu_memory_utilization: 0.85/gpu_memory_utilization: 0.95/' "$f"
  fi
  [ "$a" = C ] && sed -i 's/^    devices: "0"/    devices: "0"\n    quantization: fp8/' "$f"
  echo "$f"
}

attempt() {
  local a=$1 cfg log peakf spid srv rc=1 waited=0 peak
  cfg=$(make_cfg "$a"); log=$LOG_DIR/vllm_omni_$a.log; peakf=$(mktemp)
  base=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 >> "$peakf"; sleep 1; done ) &
  spid=$!
  systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 \
    "$VENV/bin/vllm" serve "$MODEL" --omni --deploy-config "$cfg" --host 0.0.0.0 --port 8000 \
    > "$log" 2>&1 &
  srv=$!
  echo "attempt $a: server pid $srv, baseline ${base} MiB"
  while kill -0 "$srv" 2>/dev/null; do
    { curl -sf -m 10 http://$(hostname -I | awk '{print $1}'):8000/health >/dev/null || grep -q "Application startup complete" "$log"; } && break
    sleep 5; waited=$((waited + 5))
    [ $(( $(date +%s) - START )) -ge "$BUDGET_S" ] && { echo "time budget exhausted"; break; }
  done
  if grep -q "Application startup complete" "$log"; then
    echo "attempt $a: server up after ${waited}s"
    "$VENV/bin/python" scripts/vllm_omni_client.py --base "http://$(hostname -I | awk '{print $1}'):8000" --n 5 >> "$log" 2>&1 \
      && grep -q '"ok": 5' artifacts/smoke/masry_vllm_omni/_run.json 2>/dev/null && rc=0
  fi
  pkill -INT -f "vllm serve $MODEL" 2>/dev/null; sleep 10; pkill -KILL -f "vllm serve $MODEL" 2>/dev/null
  pkill -KILL -f "vllm_omni.engine|StageEngineCoreProc" 2>/dev/null; wait "$srv" 2>/dev/null
  kill "$spid" 2>/dev/null
  peak=$(sort -n "$peakf" | tail -1); rm -f "$peakf"
  local detail; detail=$(grep -iE "error|out of memory|OOM|Traceback|raise|insufficient|not enough" "$log" | tail -15)
  if [ $rc -eq 0 ]; then record "$a" ok "baseline ${base} MiB" "$peak"; else record "$a" failed "$detail" "$peak"; fi
  echo "attempt $a: rc=$rc peak device ${peak} MiB (baseline ${base})"
  sleep 15
  return $rc
}

for a in ${ATTEMPTS:-A B C}; do
  [ $(( $(date +%s) - START )) -ge "$BUDGET_S" ] && { echo "time budget exhausted before $a"; break; }
  rm -rf artifacts/smoke/masry_vllm_omni
  attempt "$a" && { echo "vLLM-Omni smoke OK with attempt $a"; exit 0; }
done
echo "vLLM-Omni smoke FAILED"; exit 1
