#!/usr/bin/env bash
# 1B Base with the milestone prompt (plain "Question: ...\nAnswer: Let's think step by step."), with and
# without rule set G, on GSM8K test and SVAMP. (ARC always uses the chat template in hewitt_rules.)
#   GPU=2 bash scripts/cot_prefix_1b.sh
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-2} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/cot_prefix/1b
G='{"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1}'
for t in "gsm8k test" "gsm8k svamp"; do set -- $t
  echo "[$(date +%H:%M)] 1b base, Let's think step by step, $1 $2"
  $PY -m adapters.hewitt_rules --model olmo2-1b-base --format plain --prefix " Let's think step by step." \
      --task $1 --split $2 --grid "[{}, $G]" --out $R/$1_$2 2>&1 | grep -v -i "warn\|Loading"
done
echo "=== done $(date)"
