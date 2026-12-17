#!/usr/bin/env bash
# Answer-tied stopping in place of the length-based EOS rule; rules tuned per model on GSM8K dev (1B and 7B separately),
# best rule config per model frozen and tested once on GSM8K test, SVAMP test, ARC-Challenge test. 7B SFT on dev for reference.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5}
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/astop
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
use1b () { export HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub BS=25 M=olmo2-1b-base; }
use7b () { export HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub BS=16 M=olmo2-7b-base; }
N='"ans_pen":-2,"div":1.5,"tok_down":-4,"tok_up":1'
GRID="[{}, {$N}, {$N,\"astop_pre\":-10,\"astop_post\":5}, {$N,\"astop_pre\":-10,\"astop_post\":10},
 {\"div\":1.5,\"tok_down\":-4,\"tok_up\":1,\"astop_pre\":-10,\"astop_post\":5}, {\"astop_pre\":-10,\"astop_post\":5}]"
s=$1  # 1b | 7b, one size per call (one GPU each)
use$s; echo "[$(date +%H:%M)] $s dev"; run --model $M --batch $BS --task gsm8k --split dev --grid "$GRID" --out $R/$s/dev
if [ $s = 7b ]; then echo "[$(date +%H:%M)] 7b sft dev"
  run --model olmo2-7b-sft --batch 16 --task gsm8k --split dev --grid '[{}]' --out $R/7b_sft/dev
  rm -rf /mnt/swordfish-pool2/sb5435/ia_hf7/hub/models--allenai--OLMo-2-1124-7B-SFT; fi
for _ in 1; do use$s
  G=$($PY - "$R/$s/dev" <<'PY'
import json,glob,sys
S=[json.load(open(f)) for f in glob.glob(sys.argv[1]+"/*.metrics.json")]
b=max((m for m in S if m["cfg"]), key=lambda m: m["acc_lenient"])
print(json.dumps(b["cfg"], sort_keys=True))
PY
)
  echo "[$(date +%H:%M)] $s picked $G"; echo "$s $G" >> $R/picked.txt
  for t in "gsm8k test" "gsm8k svamp" "arc test"; do set -- $t
    run --model $M --batch $BS --task $1 --split $2 --grid "[$G]" --out $R/$s/test_$1_$2; done
done
echo "=== done $(date)"
