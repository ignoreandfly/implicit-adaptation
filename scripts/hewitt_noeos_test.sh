#!/usr/bin/env bash
# Rules B without the EOS rule (chosen after the 7B GSM8K-dev diagnosis, so reported as a post-hoc variant), frozen,
# tested once on 1B and 7B Base: GSM8K test, SVAMP test, ARC-Challenge test.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5}
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/noeos_test
G='[{"ans_pen":-2,"div":1.5,"tok_down":-4,"tok_up":1}]'
run () { $PY -m adapters.hewitt_rules "$@" --grid "$G" 2>&1 | grep -v -i "warn\|Loading"; }
T=("gsm8k test" "gsm8k svamp" "arc test")
export HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
for t in "${T[@]}"; do set -- $t; echo "[$(date +%H:%M)] 1b $1 $2"; run --model olmo2-1b-base --task $1 --split $2 --out $R/1b/$1_$2; done
export HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub
for t in "${T[@]}"; do set -- $t; echo "[$(date +%H:%M)] 7b $1 $2"; run --model olmo2-7b-base --batch 16 --task $1 --split $2 --out $R/7b/$1_$2; done
echo "=== done $(date)"
