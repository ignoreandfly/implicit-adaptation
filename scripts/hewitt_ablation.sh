#!/usr/bin/env bash
# Leave-one-out ablation of the frozen general rule set on GSM8K test (Hewitt et al. Table-style): remove the token
# shifts (incl. the " answer" shift), the diversity penalty, or the answer-tied stopping rule; 1B and 7B Base.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5}
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/ablation
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
GRID='[{"astop_post":5,"astop_pre":-10,"div":1.5},
 {"ans_pen":-2,"astop_post":5,"astop_pre":-10,"tok_down":-4,"tok_up":1},
 {"ans_pen":-2,"div":1.5,"tok_down":-4,"tok_up":1}]'
export HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
echo "[$(date +%H:%M)] 1b"; run --model olmo2-1b-base --task gsm8k --split test --grid "$GRID" --out $R/1b
export HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub
echo "[$(date +%H:%M)] 7b"; run --model olmo2-7b-base --batch 16 --task gsm8k --split test --grid "$GRID" --out $R/7b
echo "=== done $(date)"
