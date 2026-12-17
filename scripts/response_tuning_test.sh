#!/usr/bin/env bash
# Best response-tuned / instruction-tuned checkpoints (picked on GSM8K dev) scored once on the GSM8K test, SVAMP test
# and ARC-Challenge test: 1B full finetuning, 1B LoRA, 7B LoRA. Chat template + answer-format instruction, no rules.
# Waits for the LoRA sweep (which itself waits for the full-finetuning sweep) on the same GPU.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4}
PY=$HOME/ia_envs/ia/bin/python; R=results/response_tuning_test
run () { $PY -m adapters.hewitt_rules "$@" --grid '[{}]' 2>&1 | grep -v -i "warn\|Loading"; }
while pgrep -f "scripts/response_tuning.sh|scripts/response_tuning_lora.sh" > /dev/null; do sleep 60; done
T=("gsm8k test" "gsm8k svamp" "arc test")
export HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
while read mode path acc; do [ -d "$path" ] || continue
  for t in "${T[@]}"; do set -- $t; run --model $path --task $1 --split $2 --out $R/1b_full/$mode/$1_$2; done
done < results/response_tuning/best.txt
while read size mode path acc; do [ -d "$path" ] || continue
  if [ $size = 1b ]; then export HF_HOME=$HOME/ia_cache/hf BS=25; else export HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 BS=16; fi
  export HF_HUB_CACHE=$HF_HOME/hub
  for t in "${T[@]}"; do set -- $t; run --model olmo2-$size-base --adapter $path --task $1 --split $2 --batch $BS --out $R/${size}_lora/$mode/$1_$2; done
done < results/response_tuning_lora/best.txt
echo "=== done $(date)"
