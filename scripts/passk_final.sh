#!/usr/bin/env bash
# 64 samples (T=0.7) per problem on the fixed 500-problem GSM8K test subset, final-report prompt
# (chat template + answer instruction, 400 new tokens), for 1B Base and 1B Instruct.
#   GPU=2 bash scripts/passk_final.sh
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-2} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python
for m in olmo2-1b-base olmo2-1b-instruct; do
  out=results/final/passk/$m
  [ -f $out/test.metrics.json ] && { echo "done already: $out"; continue; }
  echo "[$(date +%H:%M)] $m n=64"
  $PY -m evaluation.generate --backend vllm --model $m --format chat --subset 500 --n_samples 64 \
      --temperature 0.7 --max_new_tokens 400 --gpu_memory_utilization 0.85 --out $out \
    || { echo "[$(date +%H:%M)] $m failed"; exit 1; }
  [ -f $out/test.metrics.json ] || { echo "[$(date +%H:%M)] $m incomplete"; exit 1; }
done
echo "=== done $(date)"
