#!/usr/bin/env bash
# Phase 2 (deployment experiments), resumable and unattended:
#   merge LoRA -> bf16 checkpoint, parity + int8/int4 smoke tests, full runs on the clean
#   quant set, scoring, aggregation, report. Each step runs through scripts/run_all.sh (memory
#   cap + Windows-commit watchdog + GPU wait). A finished step leaves a marker in
#   results/logs/phase2_done/; re-running skips it. A failed step is retried after PAUSE
#   seconds as long as it makes progress (more output files); it gives up after MAX_STALL
#   attempts in a row without progress. Also stops if the drive holding the WSL disk image
#   (D:) has less than MIN_DISK_GB free.
#
#   nohup bash scripts/run_phase2.sh >/dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
export NEED_COMMIT_MB="${NEED_COMMIT_MB:-12000}"
PAUSE="${PAUSE:-180}"
MAX_STALL="${MAX_STALL:-6}"
MIN_DISK_GB="${MIN_DISK_GB:-15}"
LOG=results/logs/phase2.log
STATUS=results/logs/phase2.status
DONE=results/logs/phase2_done
mkdir -p "$DONE"

say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; echo "$(date -u +%FT%TZ) $*" >"$STATUS"; }

disk_ok() {
  local free_gb
  free_gb=$(df -BG --output=avail /mnt/d 2>/dev/null | tail -1 | tr -dc '0-9')
  [ -z "$free_gb" ] && return 0
  [ "$free_gb" -ge "$MIN_DISK_GB" ] && return 0
  say "BLOCKED: D: has ${free_gb} GB free < ${MIN_DISK_GB} GB"; return 1
}

signature() {  # cheap progress measure: number of output files
  local n=0 d
  for d in artifacts/merged artifacts/smoke artifacts/smoke_scores results/gen_quant results/scores_quant; do
    [ -d "$d" ] && n=$((n + $(find "$d" -type f 2>/dev/null | wc -l)))
  done
  echo "$n"
}

# step <name> <max_stall> <env assignments...> -- <run_all stage>
step() {
  local name=$1 maxs=$2; shift 2
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  [ -f "$DONE/$name" ] && return 0
  local stall=0 before after
  while true; do
    disk_ok || exit 2
    say "RUN $name (attempt, stall=$stall)"
    before=$(signature)
    if env "${envs[@]}" bash scripts/run_all.sh "$@" >>"$LOG" 2>&1; then
      touch "$DONE/$name"; say "OK $name"; return 0
    fi
    after=$(signature)
    if [ "$after" -gt "$before" ]; then stall=0; else stall=$((stall + 1)); fi
    if [ "$stall" -ge "$maxs" ]; then say "GIVE UP $name after $stall attempts without progress"; return 1; fi
    say "RETRY $name in ${PAUSE}s (files $before -> $after)"; sleep "$PAUSE"
  done
}

# int8/int4: torchao first; fall back to bitsandbytes. Records the backend that worked.
qstep() {  # qstep <kind smoke|full> <quant>
  local kind=$1 q=$2 be
  if [ "$kind" = smoke ]; then
    if step "smoke_${q}_torchao" 2 Q="$q" BACKEND=torchao N=5 SAVE="artifacts/quant_sd/${q}_torchao.pt" -- qsmoke; then
      echo torchao >"$DONE/backend_$q"; return 0; fi
    say "torchao failed for $q; falling back to bitsandbytes"
    step "smoke_${q}_bnb" "$MAX_STALL" Q="$q" BACKEND=bnb N=5 SAVE="artifacts/quant_sd/${q}_bnb.pt" -- qsmoke \
      && echo bnb >"$DONE/backend_$q"
  else
    be=$(cat "$DONE/backend_$q" 2>/dev/null || echo torchao)
    step "full_${q}" "$MAX_STALL" Q="$q" BACKEND="$be" -- qfull
  fi
}

SM=(QS_GEN=artifacts/smoke QS_SCORES=artifacts/smoke_scores QA_OUT=artifacts/smoke_agg QA_MANIFEST=data/testset/v2/manifest.jsonl)
FU=(QS_GEN=results/gen_quant QS_SCORES=results/scores_quant QA_OUT=results/quant QA_MANIFEST=data/testset/quant/manifest.jsonl)

say "phase2 start"
step simckpt "$MAX_STALL" X=1 -- simckpt || exit 1
step merge "$MAX_STALL" X=1 -- merge || exit 1
step quant_deps 3 X=1 -- quant_deps || exit 1
step quant_set 3 X=1 -- quant_set || exit 1
step smoke_bf16 "$MAX_STALL" Q=bf16 BACKEND=torchao N=5 SAVE=artifacts/quant_sd/bf16.pt -- qsmoke || exit 1
qstep smoke int8 || say "int8 smoke failed on both backends (continuing)"
qstep smoke int4 || say "int4 smoke failed on both backends (continuing)"
step smoke_score "$MAX_STALL" "${SM[@]}" QS_LIST="asr_w2v_egy asr_whisper sim" -- qscore || exit 1
step smoke_agg 3 "${SM[@]}" -- qagg || exit 1
step smoke_report 3 X=1 -- qreport || exit 1
say "SMOKE DONE"
step full_bf16 "$MAX_STALL" Q=bf16 BACKEND=torchao -- qfull || exit 1
[ -f "$DONE/backend_int8" ] && { qstep full int8 || say "int8 full run failed (continuing)"; }
[ -f "$DONE/backend_int4" ] && { qstep full int4 || say "int4 full run failed (continuing)"; }
step full_score "$MAX_STALL" "${FU[@]}" -- qscore || exit 1
step full_agg 3 "${FU[@]}" -- qagg || exit 1
step full_report 3 X=1 -- qreport || exit 1
say "PHASE2 DONE"
