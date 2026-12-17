#!/usr/bin/env bash
# Dataset-specific rules picked on dev (ARC: best tie with all three Hewitt rule types; SVAMP: best), a general set picked
# by mean dev accuracy over GSM8K dev, SVAMP dev and ARC dev among {B, ARC rules, SVAMP rules}; then frozen tests on 1B and 7B.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5}
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/dataset_rules
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
B='{"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
ARC='{"ans_pen":1,"arc_drift":-4,"div":1.5,"eos_c":15,"eos_l0":60,"no_n":1,"tok_down":-4}'
SV='{"ans_pen":-2,"div":1.0,"eos_c":15,"eos_l0":60,"tok_down":-4,"tok_up":1}'
C="[$B,$ARC,$SV]"
use1 () { export HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub; }
use7 () { export HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub; }
use1; echo "[$(date +%H:%M)] general: candidates on all dev sets"
run --model olmo2-1b-base --task gsm8k --split dev --grid "$C" --out $R/general/gsm8k_dev
run --model olmo2-1b-base --task gsm8k --split svamp_dev --grid "$C" --out $R/general/svamp_dev
run --model olmo2-1b-base --task arc --split dev --grid "$C" --out $R/general/arc_dev
G=$($PY - <<'PY'
import json,glob,collections
s=collections.defaultdict(list)
for f in glob.glob("results/hewitt/dataset_rules/general/*/*.metrics.json"):
    m=json.load(open(f)); s[json.dumps(m["cfg"],sort_keys=True)].append(m["acc_lenient"])
best=max((v for v in s.items() if len(v[1])==3), key=lambda kv: sum(kv[1]))
open("results/hewitt/dataset_rules/general/picked.txt","w").write("\n".join(f"{sum(v)/3:.4f} {k}" for k,v in s.items())+f"\nPICKED {best[0]}\n")
print(best[0])
PY
)
echo "[$(date +%H:%M)] general = $G"
echo "[$(date +%H:%M)] 1B frozen tests"
run --model olmo2-1b-base --task arc --split test --grid "[$ARC,$G]" --out $R/test_1b/arc_test
run --model olmo2-1b-base --task gsm8k --split svamp --grid "[$SV,$G]" --out $R/test_1b/gsm8k_svamp
run --model olmo2-1b-base --task gsm8k --split test --grid "[$G]" --out $R/test_1b/gsm8k_test
use7; echo "[$(date +%H:%M)] 7B frozen tests"
run --model olmo2-7b-base --batch 16 --task gsm8k --split svamp --grid "[$SV,$G]" --out $R/test_7b/gsm8k_svamp
run --model olmo2-7b-base --batch 16 --task arc --split test --grid "[$ARC,$G]" --out $R/test_7b/arc_test
run --model olmo2-7b-base --batch 16 --task gsm8k --split test --grid "[$G]" --out $R/test_7b/gsm8k_test
echo "=== done $(date)"
