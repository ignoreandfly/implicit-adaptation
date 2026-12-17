#!/usr/bin/env bash
# General rule set across sizes and datasets: candidates B, B without the EOS rule (N), N + answer-tied stopping (+5, +10),
# scored on GSM8K dev, SVAMP dev, ARC dev at 1B and 7B; pick by mean dev accuracy over the 6 cells; freeze; test once
# (existing results reused). Answer-tied stopping was designed after the 7B GSM8K diagnosis: report as such.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5}
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/general2
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
use1b () { export HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub BS=25 M=olmo2-1b-base; }
use7b () { export HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub BS=16 M=olmo2-7b-base; }
B='{"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
N='"ans_pen":-2,"div":1.5,"tok_down":-4,"tok_up":1'
C="[$B, {$N}, {$N,\"astop_pre\":-10,\"astop_post\":5}, {$N,\"astop_pre\":-10,\"astop_post\":10}]"
# reuse: copy any existing run of the same config on the same model/split into the new folder (harness skips it)
reuse () { local dst=$1; shift; mkdir -p $dst; for src in "$@"; do for f in $src/*.metrics.json; do [ -f "$f" ] || continue
  t=$(basename $f .metrics.json); [ "$t" = none ] && continue; [ -f $dst/$t.metrics.json ] || cp $src/$t.{metrics.json,generations.jsonl} $dst/ 2>/dev/null; done; done; }
reuse $R/1b/gsm8k_dev results/hewitt/astop/1b/dev results/hewitt/dataset_rules/general/gsm8k_dev
reuse $R/1b/svamp_dev results/hewitt/dataset_rules/general/svamp_dev
reuse $R/1b/arc_dev results/hewitt/dataset_rules/general/arc_dev
reuse $R/7b/gsm8k_dev results/hewitt/astop/7b/dev results/hewitt/diag_7b/gsm8k_dev
for s in 1b 7b; do use$s
  for t in "gsm8k dev gsm8k_dev" "gsm8k svamp_dev svamp_dev" "arc dev arc_dev"; do set -- $t
    echo "[$(date +%H:%M)] $s $3"; run --model $M --batch $BS --task $1 --split $2 --grid "$C" --out $R/$s/$3; done
done
G=$($PY - <<'PY'
import json,glob,collections
s=collections.defaultdict(dict)
for f in glob.glob("results/hewitt/general2/*/*/*.metrics.json"):
    m=json.load(open(f)); s[json.dumps(m["cfg"],sort_keys=True)][f.split("/")[3]+"/"+f.split("/")[4]]=m["acc_lenient"]
rows=sorted(((sum(v.values())/len(v),k,v) for k,v in s.items() if len(v)==6), reverse=True)
with open("results/hewitt/general2/picked.txt","w") as o:
    for a,k,v in rows: o.write(f"{a:.4f} {k} {json.dumps(v,sort_keys=True)}\n")
    o.write(f"PICKED {rows[0][1]}\n")
print(rows[0][1])
PY
)
echo "[$(date +%H:%M)] general = $G"
TAG=$($PY -c "import json,sys; from adapters.hewitt_rules import tag; print(tag(json.loads(sys.argv[1])))" "$G")
for s in 1b 7b; do use$s
  for t in "gsm8k test gsm8k_test" "gsm8k svamp gsm8k_svamp" "arc test arc_test"; do set -- $t
    reuse $R/$s/test_$3 results/hewitt/frozen_$s/$3/base results/hewitt/noeos_test/$s/$3 results/hewitt/astop/$s/test_$3
    for f in $R/$s/test_$3/*.metrics.json; do [ "$(basename $f .metrics.json)" = "$TAG" ] || rm -f $f ${f%.metrics.json}.generations.jsonl; done
    echo "[$(date +%H:%M)] test $s $3"; run --model $M --batch $BS --task $1 --split $2 --grid "[$G]" --out $R/$s/test_$3; done
done
echo "=== done $(date)"
