#!/usr/bin/env bash
# Dataset-specific rule tuning on 1B Base, dev splits only (ARC-Challenge validation, SVAMP dev from ChilleD train).
# Chat template + answer-format instruction, as in the GSM8K tuning. Shares GPU 5 with the 7B frozen-rules job (1B is small).
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/dataset_rules
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
echo "[$(date +%H:%M)] ARC"
run --model olmo2-1b-base --task arc --split dev --grid "$(cat scripts/grid_arc.json)" --out $R/arc_dev
echo "[$(date +%H:%M)] SVAMP"
run --model olmo2-1b-base --task gsm8k --split svamp_dev --grid "$(cat scripts/grid_svamp.json)" --out $R/svamp_dev
echo "=== done $(date)"
