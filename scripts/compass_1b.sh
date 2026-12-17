#!/usr/bin/env bash
# COMPASS on 1B Base, alone and combined with the general rule set. Calibration pools from GSM8K train (heldout500 and
# dev excluded): greedy, report prompt, 800 correct + 800 incorrect. Band/alpha scanned on 300 other train rows
# (compass_scan), best picked by scan accuracy, then one test run on GSM8K test, SVAMP test, ARC test.
# One condition per call (one GPU each): bash scripts/compass_1b.sh none | rules
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-4} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; R=results/compass/1b
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
G='{"ans_pen":-2,"astop_post":5,"astop_pre":-10,"div":1.5,"tok_down":-4,"tok_up":1}'
GT=ans_pen-2_astop_post5_astop_pre-10_div1.5_tok_down-4_tok_up1
C=$1   # none | rules
if [ $C = none ]; then RC='{}'; POOL=compass_pool5k; TAG=none; FIT=""; else RC="$G"; POOL=compass_pool3k; TAG=$GT; FIT="--rules $G"; fi
echo "[$(date +%H:%M)] $C calibration generations"
run --model olmo2-1b-base --split $POOL --grid "[$RC]" --out $R/pool_$C
echo "[$(date +%H:%M)] $C fit"
$PY -m adapters.compass fit --gens $R/pool_$C/$TAG.generations.jsonl ${FIT:+--rules "$RC"} --out results/compass/${C}1b 2>&1 | grep -v -i "warn\|Loading"
grids () { $PY - "$1" "$2" <<'PY'
import json, sys, torch
S = torch.load(f"results/compass/{sys.argv[1]}/compass.pt", weights_only=False)
base = json.loads(sys.argv[2])
print(json.dumps([base] + [dict(base, steer=sys.argv[1], band=b, alpha=a) for b, a in S["grid"]]))
PY
}
echo "[$(date +%H:%M)] $C scan"
run --model olmo2-1b-base --split compass_scan --grid "$(grids ${C}1b "$RC")" --out $R/scan_$C
P=$($PY - $R/scan_$C <<'PY'
import json, glob, sys
S = [json.load(open(f)) for f in glob.glob(sys.argv[1] + "/*.metrics.json")]
S = [s for s in S if s["cfg"].get("steer")]
b = min(S, key=lambda s: (-s["acc_lenient"], s["cfg"]["alpha"], s["cfg"]["band"]))   # paper code: best acc, then smaller alpha
print(json.dumps(b["cfg"]))
PY
)
echo "[$(date +%H:%M)] $C picked $P"; echo "$C $P" >> $R/picked.txt
for t in "gsm8k test" "gsm8k svamp" "arc test"; do set -- $t
  echo "[$(date +%H:%M)] $C test $1 $2"; run --model olmo2-1b-base --task $1 --split $2 --grid "[$P]" --out $R/test_$1_$2; done
echo "=== done $(date)"
