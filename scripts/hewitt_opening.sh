#!/usr/bin/env bash
# Opening rule (COMPASS-inspired): calibrate first-token outcome statistics on heldout500 with the general rule set,
# then tune the opening-rule strength on GSM8K dev (1B Base), on top of the general rule set.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/opening
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
G='"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1'
echo "[$(date +%H:%M)] calibration on heldout500"
run --model olmo2-1b-base --task gsm8k --split heldout500 --grid "[{$G}]" --out $R/calib_heldout500
$PY -m analysis.opening_delta $R/calib_heldout500/ans_pen-2_astop_post5_astop_pre-10_div1.5_tok_down-4_tok_up1.generations.jsonl $R/delta_p.json
echo "[$(date +%H:%M)] dev"
run --model olmo2-1b-base --task gsm8k --split dev --out $R/1b_dev --grid "[{$G}, {$G,\"open\":10}, {$G,\"open\":20}, {$G,\"open\":40}, {$G,\"open_the\":-4}]"
echo "=== done $(date)"
