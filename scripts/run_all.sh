#!/usr/bin/env bash
# Resumable end-to-end pipeline. Re-running it continues where it stopped: every stage
# skips items whose outputs already exist (see src/masry_eval/jobs.py).
#
#   bash scripts/run_all.sh [stage ...]     # default: testset generate
#
# Safety rails (host: 16 GB RAM; WSL VM: 12 GB; GPU: 8 GB shared with the display):
#   - each heavy stage runs in a systemd scope capped at MEM_MAX with swap disabled, so it
#     is OOM-killed instead of thrashing the host;
#   - a watchdog stops the stage if the *Windows* free commit drops below MIN_COMMIT_MB
#     (under WSL2, guest RAM + page cache + GPU allocations all count against host commit;
#     exhausting it makes Windows restart the WSL VM);
#   - below SOFT_COMMIT_MB the watchdog first evicts the page cache of our files (the usual
#     culprit), and only stops the stage if that does not help;
#   - before each GPU stage we wait (up to 30 min) while any other CUDA process is running.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-/mnt/d/huggingface_cache/token}"
MEM_MAX="${MEM_MAX:-6G}"
MIN_COMMIT_MB="${MIN_COMMIT_MB:-3000}"
PS=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
LOG_DIR=results/logs; mkdir -p "$LOG_DIR"
PROGRESS="$LOG_DIR/progress.log"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$PROGRESS"; }

win_free_commit_mb() {
  local v
  v=$("$PS" -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1024)" 2>/dev/null | tr -d '\r')
  [[ "$v" =~ ^[0-9]+$ ]] && echo "$v" || echo 999999
}

drop_cache() {  # evict page cache of files we own (no root); see scripts/drop_page_cache.py
  python3 scripts/drop_page_cache.py >>"$LOG_DIR/drop_cache.log" 2>&1 || true
}

wait_commit() {  # GPU stages need ~6-7 GB of Windows commit while loading
  local need="${NEED_COMMIT_MB:-8500}" waited=0 c
  while true; do
    drop_cache
    c=$(win_free_commit_mb)
    [ "$c" -ge "$need" ] && return 0
    [ "$waited" -ge 1800 ] && { say "Windows free commit ${c} MB < ${need} MB for 30 min; aborting"; return 1; }
    [ $((waited % 300)) -eq 0 ] && say "waiting for Windows free commit (${c} MB < ${need} MB)"
    sleep 30; waited=$((waited + 30))
  done
}

wait_gpu_free() {
  wait_commit || return 1
  local waited=0
  while true; do
    local others
    others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c . || true)
    [ "$others" -eq 0 ] && return 0
    [ "$waited" -ge 1800 ] && { say "GPU busy for 30 min ($others process(es)); aborting"; return 1; }
    say "GPU in use by $others other process(es); waiting"; sleep 60; waited=$((waited + 60))
  done
}

capped() {  # capped <stage-name> <cmd...>
  local name=$1; shift
  local unit="masry-eval-$name-$$"
  drop_cache
  say "START $name"
  systemd-run --user --scope -q --unit="$unit" -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 "$@" \
    >>"$LOG_DIR/$name.log" 2>&1 &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 20
    local c; c=$(win_free_commit_mb)
    if [ "$c" -lt "${SOFT_COMMIT_MB:-5000}" ]; then  # first try evicting the page cache
      drop_cache; sleep 3; c=$(win_free_commit_mb)
    fi
    if [ "$c" -lt "$MIN_COMMIT_MB" ]; then
      say "WATCHDOG: Windows free commit ${c} MB < ${MIN_COMMIT_MB} MB; stopping $name"
      systemctl --user stop "$unit.scope" 2>/dev/null || kill "$pid"
    fi
  done
  wait "$pid"; local rc=$?
  say "END $name rc=$rc"
  return $rc
}

stage_testset()  { HF_HUB_OFFLINE=1 capped testset uv run python scripts/build_testset.py --config configs/testset.yaml \
                   && capped gender uv run python scripts/label_ref_gender.py --refs data/testset/refs.jsonl; }
stage_generate() { wait_gpu_free && HF_HUB_OFFLINE=1 capped generate uv run python scripts/generate.py --config configs/eval.yaml; }

EVAL_PY=.venv-eval/bin/python
# Seed-TTS-eval WavLM-large speaker-verification checkpoint (see scripts/score.py for provenance)
export SIM_CKPT="${SIM_CKPT:-$HOME/.cache/huggingface/hub/models--Dongchao--UniAudio/snapshots/835f07dcf1bdf586b0f427be59e4d48d0320f00e/wavlm_large_finetune.pth}"
stage_gt()       { capped gt uv run python scripts/extract_gt.py; }
stage_evalenv()  { capped evalenv bash envs/setup_eval_env.sh; }
stage_habibi()   { wait_gpu_free && capped habibi "$EVAL_PY" scripts/generate_habibi.py --config configs/eval.yaml; }
stage_latency()  { wait_gpu_free && HF_HUB_OFFLINE=1 capped latency uv run python scripts/benchmark_latency.py --runs 10 \
                   && { HF_HUB_OFFLINE=1 capped latency_opt uv run python scripts/benchmark_latency.py --runs 5 --optimize || say "optimize=True benchmark failed (recorded)"; }; }
stage_score()    { local s; for s in asr_w2v_egy asr_whisper sim utmos22 utmosv2 dnsmos; do
                     wait_gpu_free && capped "score_$s" "$EVAL_PY" scripts/score.py "$s" || return 1; done; }
stage_aggregate(){ capped aggregate uv run python scripts/aggregate.py; }
# Listening test section d: the rater's own voice (scripts/own_voice.py, docs/listening_test.md)
OWN=(--jobs results/own_voice/jobs.jsonl --output-dir results/own_voice/gen)
# Test set v2 (clean everyday Egyptian + proofread fixes): separate gen/score dirs, same settings
V2=(--jobs data/testset/v2/jobs.jsonl --output-dir results/gen_v2)
stage_v2_vox()    { wait_gpu_free && HF_HUB_OFFLINE=1 capped v2_voxcpm uv run python scripts/generate.py "${V2[@]}"; }
stage_v2_habibi() { wait_gpu_free && HF_HUB_OFFLINE=1 capped v2_habibi "$EVAL_PY" scripts/generate_habibi.py "${V2[@]}"; }
stage_v2_score()  { local s; for s in asr_w2v_egy asr_whisper sim utmos22 dnsmos; do
                      wait_gpu_free && GEN_DIR=results/gen_v2 GT_DIR=/nonexistent SCORES_DIR=results/scores_v2 \
                      capped "v2_score_$s" "$EVAL_PY" scripts/score.py "$s" || return 1; done; }
stage_v2_aggregate(){ mkdir -p results/v2 && AGG_GEN=results/gen_v2 AGG_SCORES=results/scores_v2 AGG_OUT=results/v2 \
                      AGG_MANIFEST=data/testset/v2/manifest.jsonl capped v2_aggregate uv run python scripts/aggregate.py; }
stage_ownvoice_vox()    { wait_gpu_free && HF_HUB_OFFLINE=1 capped own_voxcpm uv run python scripts/generate.py "${OWN[@]}"; }
stage_ownvoice_habibi() { wait_gpu_free && HF_HUB_OFFLINE=1 capped own_habibi "$EVAL_PY" scripts/generate_habibi.py "${OWN[@]}"; }
stage_ownvoice_plan()   { capped own_plan uv run python scripts/own_voice.py plan; }
stage_ownvoice()        { stage_ownvoice_vox && stage_ownvoice_habibi && stage_ownvoice_plan; }

# Deployment experiments: merged checkpoint + weight-only quantization (docs/results_quant.md).
# The merge streams tensors on the CPU (no GPU, <1 GB RSS) and pauses on low Windows commit.
stage_merge()      { HF_HUB_OFFLINE=1 capped merge uv run python scripts/merge_lora.py; }
# Re-fetch only the SIM checkpoint file (sha256-checked in scripts/score.py) if it is missing
stage_simckpt()    { [ -f "$SIM_CKPT" ] || capped simckpt uv run python -c "from huggingface_hub import hf_hub_download as d; print(d('Dongchao/UniAudio', 'wavlm_large_finetune.pth', revision='835f07dcf1bdf586b0f427be59e4d48d0320f00e'))"; }
stage_quant_deps() { capped quant_deps uv add "torchao==0.18.0" "bitsandbytes==0.51.0"; }
stage_quant_set()  { capped quant_set uv run python scripts/build_quant_set.py; }
# Q=bf16|int8|int4  BACKEND=torchao|bnb  N=items (0=all)  SAVE=path for the state-dict size
stage_qsmoke()     { wait_gpu_free && HF_HUB_OFFLINE=1 capped "qsmoke_${Q}_${BACKEND:-torchao}" uv run python scripts/quant_smoke.py \
                       --quant "$Q" --backend "${BACKEND:-torchao}" --n "${N:-3}" ${SAVE:+--save "$SAVE"}; }
stage_qfull()      { wait_gpu_free && HF_HUB_OFFLINE=1 capped "qfull_${Q}_${BACKEND:-torchao}" uv run python scripts/quant_smoke.py \
                       --quant "$Q" --backend "${BACKEND:-torchao}" --n 0 --jobs data/testset/quant/jobs.jsonl \
                       --out-root results/gen_quant ${SAVE:+--save "$SAVE"}; }
# QS_GEN / QS_SCORES: generated-audio root and scores dir; QS_LIST: scorers to run
stage_qscore()     { local s; for s in ${QS_LIST:-asr_w2v_egy asr_whisper sim utmos22 dnsmos}; do
                       wait_gpu_free && GEN_DIR="$QS_GEN" GT_DIR=/nonexistent SCORES_DIR="$QS_SCORES" \
                       capped "qscore_$(basename "$QS_GEN")_$s" "$EVAL_PY" scripts/score.py "$s" || return 1; done; }
stage_qagg()       { mkdir -p "$QA_OUT" && AGG_GEN="$QS_GEN" AGG_SCORES="$QS_SCORES" AGG_OUT="$QA_OUT" \
                       AGG_MANIFEST="$QA_MANIFEST" capped "qagg_$(basename "$QA_OUT")" uv run python scripts/aggregate.py; }
stage_qreport()    { capped qreport uv run python scripts/quant_report.py; }

STAGES=("${@:-testset generate}")
for s in ${STAGES[@]}; do
  "stage_$s" || { say "FAILED at stage $s"; exit 1; }
done
say "DONE ${STAGES[*]}"
