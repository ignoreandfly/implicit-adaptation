#!/usr/bin/env bash
# Base three-rule adapter on heldout500 (train 6500-6999): chat template (Hewitt's setup) vs plain format vs plain +
# "Let's think step by step." (the prompt baseline), each without and with the best dev rules. One GPU ($GPU).
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/heldout500; mkdir -p $R logs/hewitt
B='{"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
run () { $PY -m adapters.hewitt_rules --split heldout500 "$@" 2>&1 | grep -v -i "warn\|Loading"; }
run --format chat --out $R/chat --grid "[{}, $B, {\"ans_pen\":-2,\"ans_l0\":30,\"div\":1.5,\"eos_c\":15,\"eos_l0\":100,\"tok_down\":-4,\"tok_up\":1}, {\"ans_pen\":-2,\"div\":1.5,\"eos_c\":15,\"eos_l0\":100,\"tok_down\":-8,\"tok_up\":1}]"
run --format plain --out $R/plain --grid "[{}, $B]"
run --format plain --prefix " Let's think step by step." --out $R/plain_cot --grid "[{}, $B]"
echo "=== done $(date)"; for d in chat plain plain_cot; do echo "== $d"; cat $R/$d/summary.tsv; done
