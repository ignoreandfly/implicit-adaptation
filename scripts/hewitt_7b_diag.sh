#!/usr/bin/env bash
# Diagnosis (not tuning): why the frozen GSM8K rules B hurt 7B Base. GSM8K dev, 7B Base: none, B, B without the answer
# penalty, B without the EOS rule. Waits for the general-rules job on the same GPU.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5} HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub
while pgrep -f "scripts/hewitt_general.sh" > /dev/null; do sleep 60; done
echo "[$(date +%H:%M)] start"
$HOME/ia_envs/ia/bin/python -m adapters.hewitt_rules --model olmo2-7b-base --batch 16 --task gsm8k --split dev --out results/hewitt/diag_7b/gsm8k_dev --grid '[{},
 {"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1},
 {"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1},
 {"ans_pen":-2,"div":1.5,"tok_down":-4,"tok_up":1}]' 2>&1 | grep -v -i "warn\|Loading"
echo "=== done $(date)"
