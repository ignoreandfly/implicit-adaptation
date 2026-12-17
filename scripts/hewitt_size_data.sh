#!/usr/bin/env bash
# Frozen 1B rules across model size (OLMo 2 1B, 7B; same tokenizer) and dataset (GSM8K test, SVAMP, ARC-Challenge test).
# Base / Base + rules / SFT reference. 7B models use their own cache and are deleted right after use (limited disk).
# Waits for scripts/hewitt_variants.sh (same GPU) to finish first.
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-5}
PY=$HOME/ia_envs/ia/bin/python; R=results/hewitt/size_data
B='{"ans_pen":-2,"div":1.5,"eos_c":15,"eos_l0":100,"tok_down":-4,"tok_up":1}'
run () { $PY -m adapters.hewitt_rules "$@" 2>&1 | grep -v -i "warn\|Loading"; }
while pgrep -f "hewitt_variants.sh" > /dev/null; do sleep 60; done
# 1B on ARC (GSM8K test and SVAMP are in results/hewitt/variants)
export HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
run --model olmo2-1b-base --task arc --split test --grid "[{}, $B]" --out $R/1b/arc/base
run --model olmo2-1b-sft --task arc --split test --grid '[{}]' --out $R/1b/arc/sft
# 7B, own cache
export HF_HOME=$HOME/ia_cache/hf7 HF_HUB_CACHE=$HOME/ia_cache/hf7/hub
for m in base sft; do
  G="[{}, $B]"; [ $m = sft ] && G='[{}]'
  run --model olmo2-7b-$m --split test  --grid "$G" --out $R/7b/gsm8k/$m
  run --model olmo2-7b-$m --split svamp --grid "$G" --out $R/7b/svamp/$m
  run --model olmo2-7b-$m --task arc --split test --grid "$G" --out $R/7b/arc/$m
  rm -rf "${HF_HUB_CACHE:?}"/models--allenai--OLMo-2-1124-7B*; echo "deleted 7B $m $(date +%H:%M)"
done
echo "=== done $(date)"
