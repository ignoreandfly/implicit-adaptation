#!/usr/bin/env bash
# COMPASS on 7B Base, one condition per call (one GPU each), same protocol as 1B (scripts/compass_run.sh):
# calibrate on GSM8K train pool (5k; 7B gets most right, so the larger pool keeps 800 incorrect), fit 800 + 800,
# scan band/alpha on compass_scan, pick by the paper-code rule, test once on GSM8K / SVAMP / ARC test.
#   WAIT=<pid> GPU=4 bash scripts/compass_7b.sh none|rules
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4} HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub
PY=$HOME/ia_envs/ia/bin/python; C=$1; MODEL=olmo2-7b-base; NAME=7b; R=results/compass/$NAME; POOL=compass_pool5k; SCAN=compass_scan
[ -n "${WAIT:-}" ] && while kill -0 $WAIT 2>/dev/null; do sleep 60; done
# one run per condition: skip if another live run holds the lock
L=logs/.compass7b_$C.lock
if [ -f $L ] && kill -0 $(cat $L) 2>/dev/null; then echo "[$(date +%H:%M)] 7b_$C already running (pid $(cat $L)); skipping"; exit 0; fi
echo $$ > $L
run () { $PY -m adapters.hewitt_rules --batch 16 "$@" 2>&1 | grep -v -i "warn\|Loading"; }
G='{"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1}'
GT=ans_pen-2_astop_post5_astop_pre-10_div1.5_tok_down-4_tok_up1
if [ $C = none ]; then RC='{}'; TAG=none; FIT=(); else RC="$G"; TAG=$GT; FIT=(--rules "$RC"); fi
S=${NAME}_$C
echo "[$(date +%H:%M)] $S calibration generations ($MODEL on $POOL)"
run --model $MODEL --split $POOL --grid "[$RC]" --out $R/pool_$C
[ -f $R/pool_$C/$TAG.metrics.json ] || { echo "[$(date +%H:%M)] $S calibration incomplete; stopping"; exit 1; }
echo "[$(date +%H:%M)] $S fit"
$PY -m adapters.compass fit --model $MODEL --gens $R/pool_$C/$TAG.generations.jsonl --per_class 800 "${FIT[@]}" --out results/compass/$S 2>&1 | grep -v -i "warn\|Loading"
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
for t in "gsm8k test" "gsm8k svamp" "arc test"; do set -- $t
  echo "[$(date +%H:%M)] $S test $1 $2"
  run --model $MODEL --task $1 --split $2 --grid "[$RC, $P]" --out $R/test_$1_$2
  $PY -c "import json,glob,sys; c=[json.load(open(f))['cfg'] for f in glob.glob(sys.argv[1]+'/*.metrics.json')]; sys.exit(0 if all(json.loads(x) in c for x in sys.argv[2:]) else 1)" $R/test_$1_$2 "$RC" "$P" || { echo "[$(date +%H:%M)] $S test $1 $2 incomplete; stopping"; exit 1; }; done
echo "=== done $S $(date)"
