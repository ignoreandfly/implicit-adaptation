#!/usr/bin/env bash
# Tune the three-rule (Hewitt-style) adapter for Base on GSM8K dev: stage 1 = each rule alone, stage 2 = combinations
# around the best EOS setting. One GPU. Output: results/hewitt/dev/{summary.tsv,<cfg>.metrics.json}
set -uo pipefail; cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-3} HF_HOME=$HOME/ia_cache/hf HF_HUB_CACHE=$HOME/ia_cache/hf/hub
PY=$HOME/ia_envs/ia/bin/python; O=results/hewitt/dev; mkdir -p $O logs/hewitt
echo -e "config\tacc\tmean_tok\tshort\teos\tleak\tsec" > $O/header.tsv
$PY -m adapters.hewitt_rules --split dev --grid stage1 --out $O 2>&1 | grep -v -i "warn\|Loading"
$PY -m adapters.hewitt_rules --split dev --grid stage2 --out $O 2>&1 | grep -v -i "warn\|Loading"
echo "=== done $(date)"
