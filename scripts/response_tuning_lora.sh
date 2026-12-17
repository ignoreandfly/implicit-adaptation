#!/usr/bin/env bash
# LoRA response tuning vs instruction tuning (rank 32, alpha 64, attention projections, lr 1e-4; Hewitt's schedule:
# cosine, 10% warmup, batch 64) on 1,000 GSM8K solutions, at 1B (epochs 5/7/10/15/20) and 7B (epochs 5/10).
# Scored greedily on dev (chat template + answer-format instruction, no rules); best per mode then on heldout500.
# Adapters only are saved. Waits for the full-finetuning sweep (scripts/response_tuning.sh) on the same GPU.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$HOME/ia_envs/ia/bin/python; CK=$HOME/ia_ckpt/rt_lora; R=results/response_tuning_lora; L=logs/hewitt; mkdir -p $CK $R
log () { echo "[$(date '+%H:%M')] $*"; }
acc () { grep -oE '"acc_lenient": [0-9.]+' $1 2>/dev/null | grep -oE '[0-9.]+$'; }
while pgrep -f "scripts/response_tuning.sh" > /dev/null; do sleep 60; done
for size in ${SIZES:-1b}; do
  if [ $size = 1b ]; then export HF_HOME=$HOME/ia_cache/hf; EP="5 7 10 15 20"; BS=25; else export HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7; EP="5 10"; BS=16; fi
  export HF_HUB_CACHE=$HF_HOME/hub; M=olmo2-$size-base
  for mode in response instruction; do
    best=""; ba=-1
    for E in $EP; do
      d=$CK/${size}_${mode}_e$E; o=$R/$size/$mode/e$E/dev
      if [ ! -f $o/none.metrics.json ]; then
        [ -f $d/tune_config.json ] || { log "train $size $mode $E epochs"; $PY -m train.response_tune --model $M --mode $mode --epochs $E --lora 32 --out $d > $L/rtl_${size}_${mode}_e$E.log 2>&1; }
        [ -f $d/tune_config.json ] || { log "  FAILED $size $mode e$E: $(tail -1 $L/rtl_${size}_${mode}_e$E.log | cut -c1-150)"; continue; }
        $PY -m adapters.hewitt_rules --model $M --adapter $d --split dev --format chat --grid '[{}]' --batch $BS --out $o 2>&1 | grep -v -i "warn\|Loading"
      fi
      a=$(acc $o/none.metrics.json); log "$size $mode e$E dev ${a:-FAIL}"
      [ -n "$a" ] && awk "BEGIN{exit !($a > $ba)}" && { ba=$a; best=$d; }
    done
    log "$size $mode BEST $best dev $ba"; echo "$size $mode $best $ba" >> $R/best.txt
    [ -n "$best" ] && $PY -m adapters.hewitt_rules --model $M --adapter $best --split heldout500 --format chat --grid '[{}]' --batch $BS --out $R/$size/$mode/best_heldout500 2>&1 | grep -v -i "warn\|Loading"
  done
done
log "=== done"; cat $R/best.txt
