#!/usr/bin/env bash
# Frozen Base rules (chosen on dev / heldout500), one run per test set, OLMo 2 1B: Base / Base + rules / SFT reference
# on the full GSM8K test, SVAMP and ARC-Challenge test. Chat template with the answer-format instruction.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/frozen_1b
B='{"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
for t in "gsm8k test" "gsm8k svamp" "arc test"; do set -- $t
  run --model olmo2-1b-base --task $1 --split $2 --grid "[{}, $B]" --out $R/$1_$2/base
  run --model olmo2-1b-sft  --task $1 --split $2 --grid '[{}]'      --out $R/$1_$2/sft
done
echo "=== done $(date)"
