#!/usr/bin/env bash
# GPU 4 queue, strictly one job at a time: 1B LoRA sweep (running) -> 1B full-finetuning instruction sweep (rerun after OOM)
# -> 1B test runs -> 7B LoRA sweep -> 7B test runs.
set -uo pipefail; cd "$(dirname "$0")/.."
while pgrep -f "scripts/response_tuning_lora.sh" > /dev/null; do sleep 30; done
bash scripts/response_tuning.sh
sort -u results/response_tuning/best.txt | grep -v ' -1$' > results/response_tuning/best.tmp && mv results/response_tuning/best.tmp results/response_tuning/best.txt
bash scripts/response_tuning_test.sh
SIZES=7b bash scripts/response_tuning_lora.sh
bash scripts/response_tuning_test.sh
echo "=== done $(date)"
