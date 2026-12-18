#!/usr/bin/env bash
# Calculator rule on top of the frozen rules G: Base, G and G + calculator on GSM8K test, SVAMP and ARC-Challenge test,
# OLMo 2 1B then 7B (one L4). Same protocol as scripts/hewitt_general2.sh: chat template + answer-format instruction,
# greedy, 400 new tokens. G is rerun here so every comparison is paired on the same data and machine.
#   setsid nohup bash scripts/calc_runs.sh > logs/calc.log 2>&1 &
set -uo pipefail; cd "$(dirname "$0")/.."
PY=${PY:-python}; R=misc/results/calc
G='"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1'
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
[ -f data/arc/test.jsonl ] || $PY -m misc.tasks.extra_data
for s in 1b 7b; do
  M=olmo2-$s-base; BS=25; [ $s = 7b ] && BS=16
  GRID="[{$G}, {$G,\"calc\":1}]"; [ $s = 1b ] && GRID="[{}, {$G}, {$G,\"calc\":1}, {\"calc\":1}]"
  for t in "gsm8k test gsm8k_test" "gsm8k svamp gsm8k_svamp" "arc test arc_test"; do set -- $t
    echo "[$(date +%H:%M)] $s $3"; run --model $M --batch $BS --task $1 --split $2 --grid "$GRID" --out $R/$s/$3
  done
done
echo "=== done $(date)"
