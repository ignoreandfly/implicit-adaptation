#!/usr/bin/env bash
# Instruct in the report setting (chat template + answer-format instruction): 1B Instruct without rules and with the
# frozen general rule set, 7B Instruct without rules; GSM8K test, SVAMP test, ARC test. Waits for the ablation (same GPU).
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5}
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/instruct_test
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
while pgrep -f "scripts/hewitt_ablation.sh" > /dev/null; do sleep 60; done
G='{"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1}'
T=("gsm8k test" "gsm8k svamp" "arc test")
export HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
for t in "${T[@]}"; do set -- $t; echo "[$(date +%H:%M)] 1b $1 $2"; run --model olmo2-1b-instruct --task $1 --split $2 --grid "[{}, $G]" --out $R/1b/$1_$2; done
export HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub
for t in "${T[@]}"; do set -- $t; echo "[$(date +%H:%M)] 7b $1 $2"; run --model olmo2-7b-instruct --batch 16 --task $1 --split $2 --grid '[{}]' --out $R/7b/$1_$2; done
rm -rf /mnt/swordfish-pool2/sb5435/ia_hf7/hub/models--allenai--OLMo-2-1124-7B-Instruct
echo "=== done $(date)"
