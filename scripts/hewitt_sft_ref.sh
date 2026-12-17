#!/usr/bin/env bash
# SFT reference in the same harness as the Base rule adapter (chat template, greedy, 400 new tokens, bf16).
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python
for sp in dev heldout500; do
  $PY -m adapters.hewitt_rules --model olmo2-1b-sft --split $sp --format chat --grid '[{}]' --out results/hewitt/sft_ref/$sp 2>&1 | grep -v -i "warn\|Loading"
done
echo "=== done $(date)"
