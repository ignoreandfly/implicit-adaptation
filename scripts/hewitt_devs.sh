#!/usr/bin/env bash
# Step 1 of per-dataset / general rule tuning: Base (no rules, current GSM8K rules) and SFT on the SVAMP dev split
# (300 of the 700 unused SVAMP problems) and the ARC-Challenge validation set. Waits for the 1B frozen runs (GPU 5).
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/devs
B='{"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
while pgrep -f "hewitt_frozen_1b.sh" > /dev/null; do sleep 30; done
for t in "gsm8k svamp_dev" "arc dev"; do set -- $t
  run --model olmo2-1b-base --task $1 --split $2 --grid "[{}, $B]" --out $R/$1_$2/base
  run --model olmo2-1b-sft  --task $1 --split $2 --grid '[{}]'      --out $R/$1_$2/sft
done
echo "=== done $(date)"
