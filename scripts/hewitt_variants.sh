#!/usr/bin/env bash
# Frozen best Base rules (chosen on dev / heldout500) on the full GSM8K test and SVAMP: Base / Base + rules / SFT,
# leave-one-out variants, and the same rules applied unchanged to SFT and Instruct. Chat template, default instruction.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/variants
B='{"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
LOO='{"ans_pen":-2,"div":1.5,"tok_down":-4,"tok_up":1}, {"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100}, {"ans_pen":-2,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}, {"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
for sp in test svamp; do
  $PY -m adapters.hewitt_rules --model olmo2-1b-base --split $sp --grid "[{}, $B, $LOO]" --out $R/$sp/base 2>&1 | grep -v -i "warn\|Loading"
  for m in olmo2-1b-sft olmo2-1b-instruct; do
    $PY -m adapters.hewitt_rules --model $m --split $sp --grid "[{}, $B]" --out $R/$sp/$m 2>&1 | grep -v -i "warn\|Loading"
  done
done
echo "=== done $(date)"
