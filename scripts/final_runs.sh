#!/usr/bin/env bash
# Final-report runs, ONE GPU ($GPU, default 3), one env. Same protocol as scripts/t2_all.sh (Table 2):
# HF greedy, fp32, full test, 512 new tokens (Base: plain prompt + " Let's think step by step."),
# checkpoints / lambda chosen on heldout500 (train 6500-6999). Every finished step is skipped on re-run.
#   lane A: (1) soft fork weights (gamma 2) and fork-branch RFT on Base AND SFT, so Table 2 is symmetric;
#           (2) two more replicates (seeds 1, 2: new samples + new LoRA init) of the key SFT rows
#   lane B: (4) SVAMP test (300): greedy, self-consistency n=10, + self-certainty, for Base / SFT / Instruct;
#           (3) OLMo 2 7B SFT and Instruct, full test: vLLM greedy + 16 samples (T 0.7); one 7B model on disk at a time
#   GPU=3 setsid nohup bash scripts/final_runs.sh > logs/final/main.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=${GPU:-3}; PY=${PY:-$HOME/ia_envs/ia/bin/python}
# model cache in $HOME on purpose: the shared pool is full (the profile's HF_HOME / HF_HUB_CACHE point there)
export CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/ia_cache/hf
export HF_HUB_CACHE=$HF_HOME/hub
COT=" Let's think step by step."
CK=${CK:-$HOME/ia_ckpt/final}; R=results/final; L=logs/final; mkdir -p $CK $R $L
log () { echo "[$(date '+%m-%d %H:%M')] $*"; }
acc () { grep -oE '"acc_lenient": [0-9.]+' $1 2>/dev/null | tail -1 | grep -oE '[0-9.]+$'; }
reg () { [ $1 = base ] && echo olmo2-1b-base || echo olmo2-1b-sft; }
wait_mem () { while true; do f=$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ');
  [ "$f" -ge "$1" ] && return; sleep 60; done; }
retry () { # outfile tries memMB cmd...   (rerun after OOM / start-up failures)
  local f=$1 n=$2 mem=$3; shift 3
  for t in $(seq $n); do [ -f $f ] && return 0; wait_mem $mem; "$@"; [ -f $f ] && return 0; sleep 90; done; return 1; }

# ===================================================================== lane A (1B training)
# ev NAME MODEL SPLIT TERMS...  (TERMS = adapter_dir:coef ...; none = plain model). Merged model goes to $CK/tmp.
ev () {
  local n=$1 m=$2 sp=$3; shift 3; local o=$R/eval/$m/$n/$sp
  [ -f $o/$sp.metrics.json ] && { acc $o/$sp.metrics.json; return; }
  mkdir -p $o; local M
  if [ $# = 0 ]; then M=$(reg $m)
  else rm -rf $CK/tmp; IA_DTYPE=float32 $PY -m analysis.lora_combo --model $(reg $m) --terms "$@" --out $CK/tmp > $o.build.log 2>&1 || { echo FAIL; return; }; M=$CK/tmp; fi
  local F=(--format chat); [ $m = base ] && F=(--format plain --prefix "$COT")
  IA_DTYPE=float32 retry $o/$sp.metrics.json 3 12000 $PY -m methods.run --method greedy --model $M "${F[@]}" --split $sp \
    --max_new_tokens 512 --batch_problems 16 --out $o > $o.log 2>&1
  a=$(acc $o/$sp.metrics.json); echo ${a:-FAIL}; }

sample () { # out model n T limit seed
  [ -f $1/train.generations.jsonl ] && return; log "A sample $1"
  local P=(--format chat); [ $2 = base ] && P=(--prefix "$COT")
  local tok=512; [ $2 = base ] && tok=320
  retry $1/train.generations.jsonl 3 12000 $PY -m methods.run --method sample --model $(reg $2) "${P[@]}" --split train \
    --limit $5 --n $3 --temperature $4 --seed $6 --max_new_tokens $tok --batch_problems 8 --out $1 > $1.log 2>&1
  [ -f $1/train.generations.jsonl ] && log "A   done $(acc $1/train.metrics.json)" || log "A   FAILED sample $1"; }

BEST=$R/best.txt; touch $BEST
pick () { # model tag dir  -> evaluate every adapter_step* on heldout500, record the best
  local m=$1 tag=$2 d=$3 best="" ba=-1
  for ad in $(ls -d $d/adapter_step* $d 2>/dev/null | sort -V); do
    [ -f $ad/adapter_model.safetensors ] || continue
    s=$(basename $ad); a=$(ev ${tag}_$s $m heldout500 $ad:1); log "A   $m $tag $s heldout500 $a"
    [ "$a" != FAIL ] && awk "BEGIN{exit !($a > $ba)}" && { ba=$a; best=$ad; }
  done
  grep -v "^$m $tag " $BEST > $BEST.t; echo "$m $tag $best $ba" >> $BEST.t; mv $BEST.t $BEST; log "A   $m $tag BEST $best $ba"; }
bestof () { awk -v m=$1 -v t=$2 '$1==m && $2==t {print $3}' $BEST; }
FT=$R/fulltest.tsv; touch $FT
row () { local m=$1 n=$2; shift 2; a=$(ev $n $m test "$@"); log "A FULL TEST $m $n $a"
  grep -v -P "^$m\t$n\t" $FT > $FT.t; printf "%s\t%s\t%s\n" $m $n $a >> $FT.t; mv $FT.t $FT; }

soft () { # model: soft fork weights (1 - m_t)^2, ReasonMaxxer recipe on 50 problems, as the Base row of the milestone
  local m=$1 d=$CK/$1/softw_g2 G=$R/${1}_train300_n20
  sample $G $m 20 0.6 300 0
  if [ ! -f $d/decision_config.json ]; then rm -rf $d; log "A train $m softw_g2"
    local P=(--format chat); [ $m = base ] && P=(--prefix "$COT")
    wait_mem 20000
    $PY -m train.decision_lora --gens $G --model $(reg $m) "${P[@]}" --label gold --n_problems 50 --gate weight --gamma 2 \
      --save_every 50 --adapter_only --out $d > $L/train_${m}_softw_g2.log 2>&1
  fi
  [ -f $d/decision_config.json ] || { log "A   FAILED train $m softw_g2: $(tail -1 $L/train_${m}_softw_g2.log | cut -c1-150)"; return; }
  pick $m softw_g2 $d; b=$(bestof $m softw_g2); [ -n "$b" ] && row $m softw_g2 $b:1; }

fbr () { # model: fork-branch RFT = greedy + the 4 closest-call forks taken with the 2nd token, keep correct, RFT
  local m=$1 d=$CK/$1/fbr B=$R/${1}_fork_branch
  if [ ! -f $B/train.generations.jsonl ]; then log "A fork-branch data $m"
    if [ $m = base ]; then
      retry $B/train.generations.jsonl 4 16000 $PY -m train.fork_branch_data --model olmo2-1b-base --format plain --prefix "$COT" \
        --n 1000 --forks 4 --m 0 --n_label 8 --max_tokens 320 --gpu_memory_utilization 0.3 --out $B > $L/fbr_data_$m.log 2>&1
    else
      retry $B/train.generations.jsonl 4 16000 $PY -m train.fork_branch_data --model olmo2-1b-sft --format chat \
        --n 1500 --forks 4 --m 0 --n_label 8 --max_tokens 512 --gpu_memory_utilization 0.3 --out $B > $L/fbr_data_$m.log 2>&1
    fi
    [ -f $B/train.generations.jsonl ] || { log "A   FAILED fork-branch data $m: $(tail -1 $L/fbr_data_$m.log | cut -c1-150)"; return; }
  fi
  if [ ! -f $d/rft_config.json ]; then rm -rf $d; log "A train $m fbr"; wait_mem 20000
    local P=(); [ $m = base ] && P=(--prefix "$COT")
    $PY -m train.rft_lora --gens $B --split train --model $(reg $m) "${P[@]}" --label gold --lr 1e-4 --epochs 2 \
      --adapter_only --out $d > $L/train_${m}_fbr.log 2>&1
  fi
  [ -f $d/rft_config.json ] || { log "A   FAILED train $m fbr: $(tail -1 $L/train_${m}_fbr.log | cut -c1-150)"; return; }
  log "A   $(grep -m1 'training solutions' $L/train_${m}_fbr.log)"; row $m fbr $d:1; }

rft () { # dir gens seed
  [ -f $1/rft_config.json ] && return; rm -rf $1; log "A train rft $1"; wait_mem 20000
  $PY -m train.rft_lora --gens $2 --split train --model olmo2-1b-sft --label all --lr 1e-4 --epochs 2 --seed $3 \
    --adapter_only --out $1 > $1.log 2>&1
  [ -f $1/rft_config.json ] && log "A   $(grep -m1 'training solutions' $1.log)" || log "A   FAILED $1: $(tail -1 $1.log | cut -c1-150)"; }

replicate () { # seed: whole SFT pipeline again (new samples, new LoRA init) for RFT and the three contrastive rows
  local s=$1 A=$CK/sft_s$1 G=$R/sft_train1500_n8_s$1 D=$R/contrast_data/sft_s$1; mkdir -p $A
  sample $G sft 8 0.7 1500 $s
  [ -f $D/wrong/train.generations.jsonl ] || $PY -m train.contrast_data --gens $G --out $D > $L/contrast_data_s$s.log 2>&1
  for c in gold_all correct wrong rand_a rand_b; do rft $A/c_$c $D/$c $s; done
  local m=sft; row $m rft_s$s $A/c_gold_all:1
  for f in con rftcon rftrand; do
    local bl="" ba=-1
    for l in 0.25 0.5 1 2; do
      case $f in con) T="$A/c_correct:$l $A/c_wrong:-$l";; rftcon) T="$A/c_gold_all:1 $A/c_correct:$l $A/c_wrong:-$l";;
                 rftrand) T="$A/c_gold_all:1 $A/c_rand_a:$l $A/c_rand_b:-$l";; esac
      a=$(ev ${f}_s${s}_l$l $m heldout500 $T); log "A   sft s$s $f lambda $l heldout500 $a"
      [ "$a" != FAIL ] && awk "BEGIN{exit !($a > $ba)}" && { ba=$a; bl=$l; }
    done
    log "A sft s$s $f picked lambda $bl"; [ -z "$bl" ] && continue; l=$bl
    case $f in con) T="$A/c_correct:$l $A/c_wrong:-$l";; rftcon) T="$A/c_gold_all:1 $A/c_correct:$l $A/c_wrong:-$l";;
               rftrand) T="$A/c_gold_all:1 $A/c_rand_a:$l $A/c_rand_b:-$l";; esac
    row $m ${f}_s${s}_l$l $T
  done; }

laneA () {
  log "A check: sft heldout500 $(ev sft sft heldout500) (Table 2 run: 0.698)  base heldout500 $(ev base base heldout500) (0.41)"
  soft sft; fbr sft; soft base; fbr base
  replicate 1; replicate 2
  rm -rf $CK/tmp; log "A === lane A done"; cat $FT; }

# ===================================================================== lane B (inference)
job () { # model name split args...   (HF, bf16 = the Table 1 setting)
  local model=$1 name=$2 sp=$3; shift 3; local out=$R/$sp/$model/$name
  [ -f $out/$sp.metrics.json ] || { log "B $model/$sp/$name"
    local tok=512; [ $model = olmo2-1b-base ] && tok=256
    retry $out/$sp.metrics.json 3 12000 $PY -m methods.run --model $model --split $sp --max_new_tokens $tok --out $out "$@" \
      > $L/${model}_${sp}_$name.log 2>&1; }
  log "B   $model/$sp/$name $(acc $out/$sp.metrics.json)"; }
rescore () { local out=$R/$3/$1/$2
  [ -f $out/$3.metrics.json ] && [ ! -f $out/$3.selection.json ] && $PY -m methods.rescore $out --split $3 > $out.rescore.log 2>&1
  log "B   rescore $1/$3/$2: $(grep -E '^(majority|borda1.0:self_certainty) ' $out.rescore.log 2>/dev/null | tr '\n' ' ')"; }
gen7b () { # registry name
  local m=$1 o=$R/test/$1
  for cfg in "greedy 1 0.0" "n16_t0.7 16 0.7"; do set -- $cfg
    [ -f $o/$1/test.metrics.json ] && continue; log "B $m $1"; mkdir -p $o/$1
    retry $o/$1/test.metrics.json 3 26000 $PY -m evaluation.generate --backend vllm --model $m --split test --n_samples $2 \
      --temperature $3 --max_new_tokens 512 --gpu_memory_utilization 0.45 --out $o/$1 > $L/${m}_$1.log 2>&1
    log "B   $m $1 $(acc $o/$1/test.metrics.json)"
  done; }
del_model () { rm -rf "${HF_HOME:?}/hub/models--allenai--$1"; log "B deleted $1 from the cache"; }

laneB () {
  for m in olmo2-1b-base olmo2-1b-sft olmo2-1b-instruct; do
    P=(); [ $m = olmo2-1b-base ] && P=(--prefix "$COT")
    job $m greedy svamp --method greedy "${P[@]}" --batch_problems 8
    job $m sc_n10 svamp --method sample "${P[@]}" --n 10 --temperature 0.7 --batch_problems 8
    rescore $m sc_n10 svamp
  done
  gen7b olmo2-7b-sft;      [ -f $R/test/olmo2-7b-sft/n16_t0.7/test.metrics.json ] && del_model OLMo-2-1124-7B-SFT
  gen7b olmo2-7b-instruct; [ -f $R/test/olmo2-7b-instruct/n16_t0.7/test.metrics.json ] && del_model OLMo-2-1124-7B-Instruct
  log "B === lane B done"; }

log "start on GPU $GPU, env $PY, checkpoints $CK"
laneA > $L/laneA.log 2>&1 &
sleep 120; laneB > $L/laneB.log 2>&1 &
wait; log "=== ALL DONE"; du -sh $CK $HF_HOME
