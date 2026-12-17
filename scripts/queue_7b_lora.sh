#!/usr/bin/env bash
# After the 1B response-tuning jobs on this GPU: LoRA response / instruction tuning at 7B, then its test runs.
set -uo pipefail; cd "$(dirname "$0")/.."
while pgrep -f "scripts/response_tuning.sh|scripts/response_tuning_lora.sh|scripts/response_tuning_test.sh" > /dev/null; do sleep 60; done
SIZES=7b bash scripts/response_tuning_lora.sh
bash scripts/response_tuning_test.sh
echo "=== done $(date)"
