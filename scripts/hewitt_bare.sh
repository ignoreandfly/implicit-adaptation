#!/usr/bin/env bash
# Bare-question chat prompt (no "End your response with ..." instruction): Base, Base + best rules, SFT reference,
# on dev and heldout500. Waits for the running Hewitt jobs on the same GPU to finish first.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python
while pgrep -f "hewitt_heldout.sh|hewitt_sft_ref.sh" > /dev/null; do sleep 60; done
B='{"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
for sp in dev heldout500; do
  $PY -m adapters.hewitt_rules --split $sp --format chat --instruction bare --grid "[{}, $B]" --out results/hewitt/bare/base_$sp 2>&1 | grep -v -i "warn\|Loading"
  $PY -m adapters.hewitt_rules --model olmo2-1b-sft --split $sp --format chat --instruction bare --grid '[{}]' --out results/hewitt/bare/sft_$sp 2>&1 | grep -v -i "warn\|Loading"
done
echo "=== done $(date)"
