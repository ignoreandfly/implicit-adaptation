#!/usr/bin/env bash
# Frozen 1B Base rules, unchanged, on OLMo 2 7B (same tokenizer): 7B Base / Base + rules / 7B SFT reference on the full
# GSM8K test, SVAMP and ARC-Challenge test. Chat template + answer-format instruction. Waits for the 1B frozen runs.
# 7B SFT is deleted after its runs; 7B Base stays (shared with the LoRA response-tuning job) until both jobs finish.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5} HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/frozen_7b
B='{"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }

for t in "gsm8k test" "gsm8k svamp" "arc test"; do set -- $t
  run --model olmo2-7b-base --task $1 --split $2 --grid "[{}, $B]" --out $R/$1_$2/base --batch 16
done
for t in "gsm8k test" "gsm8k svamp" "arc test"; do set -- $t
  run --model olmo2-7b-sft --task $1 --split $2 --grid '[{}]' --out $R/$1_$2/sft --batch 16
done
rm -rf "${HF_HUB_CACHE:?}"/models--allenai--OLMo-2-1124-7B-SFT; echo "deleted 7B SFT"
echo "=== done $(date)"
