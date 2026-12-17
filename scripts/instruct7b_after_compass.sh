#!/usr/bin/env bash
# Download 7B Instruct to the pool (next to 7B Base, which 7B COMPASS still uses), then run
# 7B Instruct + rules on GPU 3 once the jobs ahead of it on that card are done.
#   WAITS="<pid> ..." GPU=3 bash scripts/instruct7b_after_compass.sh
set -uo pipefail; cd "$(dirname "$0")/.."
export HF_HOME=/mnt/swordfish-pool2/sb5435/ia_hf7 HF_HUB_CACHE=/mnt/swordfish-pool2/sb5435/ia_hf7/hub
echo "[$(date +%H:%M)] downloading 7B Instruct"
$HOME/ia_envs/ia/bin/python -c "from huggingface_hub import snapshot_download as d; print(d('allenai/OLMo-2-1124-7B-Instruct'))" \
  || { echo "[$(date +%H:%M)] download failed"; exit 1; }
echo "[$(date +%H:%M)] download done; waiting for GPU ${GPU:-3}"
for p in ${WAITS:-}; do while kill -0 $p 2>/dev/null; do sleep 120; done; done
GPU=${GPU:-3} bash scripts/instruct7b_rules.sh
