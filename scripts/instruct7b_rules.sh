#!/usr/bin/env bash
# 7B Instruct + frozen general rule set G on GSM8K / SVAMP / ARC test (the no-rule runs exist in
# results/hewitt/instruct_test/7b). Model cached on the pool in ia_hf7, next to 7B Base
# (see scripts/instruct7b_after_compass.sh).
#   WAIT=<pid> GPU=3 bash scripts/instruct7b_rules.sh
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-3} HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/instruct_test/7b
[ -n "${WAIT:-}" ] && while kill -0 $WAIT 2>/dev/null; do sleep 60; done
G='{"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1}'
for t in "gsm8k test" "gsm8k svamp" "arc test"; do set -- $t
  echo "[$(date +%H:%M)] 7b instruct + rules $1 $2"
  $PY -m adapters.hewitt_rules --model olmo2-7b-instruct --batch 16 --task $1 --split $2 --grid "[$G]" --out $R/$1_$2 2>&1 | grep -v -i "warn\|Loading"
done
echo "=== done $(date)"
