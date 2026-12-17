#!/usr/bin/env bash
# Response tuning vs instruction tuning of Base on 1,000 GSM8K solutions (Hewitt et al. Sec. 4 settings), epoch sweep
# 5/7/10/15/20, each scored greedily on dev in the rule-adapter harness (chat template, answer-format instruction, no rules); only the best
# checkpoint per mode is kept (limited disk) and then scored on heldout500. Waits for the bare-question test first.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/ia_envs/ia/bin/python; CK=$HOME/ia_ckpt/rt; R=results/response_tuning; L=logs/hewitt; mkdir -p $CK $R
log () { echo "[$(date '+%H:%M')] $*"; }
acc () { grep -oE '"acc_lenient": [0-9.]+' $1 2>/dev/null | grep -oE '[0-9.]+$'; }
for mode in response instruction; do
  best=""; ba=-1
  for E in 5 7 10 15 20; do
    d=$CK/${mode}_e$E; o=$R/$mode/e$E/dev
    if [ ! -f $o/none.metrics.json ]; then
      [ -f $d/tune_config.json ] || { log "train $mode $E epochs"; $PY -m train.response_tune --mode $mode --epochs $E --out $d > $L/rt_${mode}_e$E.log 2>&1; }
      [ -f $d/tune_config.json ] || { log "  FAILED train $mode e$E: $(tail -1 $L/rt_${mode}_e$E.log | cut -c1-150)"; continue; }
      $PY -m adapters.hewitt_rules --model $d --split dev --format chat --grid '[{}]' --out $o 2>&1 | grep -v -i "warn\|Loading"
    fi
    a=$(acc $o/none.metrics.json); log "$mode e$E dev ${a:-FAIL}"
    if [ -n "$a" ] && awk "BEGIN{exit !($a > $ba)}"; then
      [ -n "$best" ] && [ "$best" != "$d" ] && rm -rf "${best:?}"; best=$d; ba=$a
    elif [ "$d" != "$best" ]; then rm -rf "${d:?}"; fi
  done
  log "$mode BEST $best dev $ba"; echo "$mode $best $ba" >> $R/best.txt
  [ -n "$best" ] && $PY -m adapters.hewitt_rules --model $best --split heldout500 --format chat --grid '[{}]' --out $R/$mode/best_heldout500 2>&1 | grep -v -i "warn\|Loading"
done
log "=== done"; cat $R/best.txt
