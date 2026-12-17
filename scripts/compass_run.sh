#!/usr/bin/env bash
# COMPASS for any model / calibration set, one condition per call (one GPU each):
#   MODEL=olmo2-1b-base POOL=svamp_pool SCAN=svamp_dev PER_CLASS=0 NAME=svamp1b TESTS="gsm8k svamp" \
#     bash scripts/compass_run.sh none|rules
# Calibrate on POOL (greedy, report prompt), fit, scan band/alpha on SCAN, pick best (paper code rule), test once on TESTS.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; C=$1; R=results/compass/$NAME
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
G='{"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1}'
GT=ans_pen-2_astop_post5_astop_pre-10_div1.5_tok_down-4_tok_up1
if [ $C = none ]; then RC='{}'; TAG=none; else RC="$G"; TAG=$GT; fi
S=${NAME}_$C
echo "[$(date +%H:%M)] $S calibration generations ($MODEL on $POOL)"
run --model $MODEL --split $POOL --grid "[$RC]" --out $R/pool_$C
[ -f $R/pool_$C/$TAG.metrics.json ] || { echo "[$(date +%H:%M)] $S calibration incomplete; stopping"; exit 1; }
echo "[$(date +%H:%M)] $S fit"
if [ $C = none ]; then
  $PY -m adapters.compass fit --model $MODEL --gens $R/pool_$C/$TAG.generations.jsonl --per_class ${PER_CLASS:-800} --out results/compass/$S 2>&1 | grep -v -i "warn\|Loading"
else
  $PY -m adapters.compass fit --model $MODEL --gens $R/pool_$C/$TAG.generations.jsonl --per_class ${PER_CLASS:-800} --rules "$RC" --out results/compass/$S 2>&1 | grep -v -i "warn\|Loading"
fi
GRID=$($PY - "$S" "$RC" <<'PY'
import json, sys, torch
S = torch.load(f"results/compass/{sys.argv[1]}/compass.pt", weights_only=False)
base = json.loads(sys.argv[2])
print(json.dumps([base] + [dict(base, steer=sys.argv[1], band=b, alpha=a) for b, a in S["grid"]]))
PY
)
echo "[$(date +%H:%M)] $S scan on $SCAN"
run --model $MODEL --split $SCAN --grid "$GRID" --out $R/scan_$C
P=$($PY - $R/scan_$C "$GRID" <<'PY'
import json, glob, sys
S = [json.load(open(f)) for f in glob.glob(sys.argv[1] + "/*.metrics.json")]
grid = json.loads(sys.argv[2]); have = [s["cfg"] for s in S]
miss = [g for g in grid if g not in have]
if miss: sys.exit(f"scan incomplete: {len(miss)} of {len(grid)} settings missing")
S = [s for s in S if s["cfg"] in grid]
S = [s for s in S if s["cfg"].get("steer")]
b = min(S, key=lambda s: (-s["acc_lenient"], s["cfg"]["alpha"], s["cfg"]["band"]))
print(json.dumps(b["cfg"]))
PY
) || { echo "[$(date +%H:%M)] $S scan incomplete; stopping"; exit 1; }
echo "[$(date +%H:%M)] $S picked $P"; echo "$C $P" >> $R/picked.txt
set -- $TESTS
while [ $# -ge 2 ]; do task=$1; split=$2; shift 2
  echo "[$(date +%H:%M)] $S test $task $split"
  run --model $MODEL --task $task --split $split --grid "[$RC, $P]" --out $R/test_${task}_$split
  [ $(ls $R/test_${task}_$split/*.metrics.json 2>/dev/null | wc -l) -ge 2 ] || { echo "[$(date +%H:%M)] $S test $task $split incomplete; stopping"; exit 1; }; done
echo "=== done $S $(date)"
