#!/usr/bin/env bash
# Table 2 in one setup: every cell trained on this VM and scored with one decoder (HF greedy, fp32, full test).
# Base: plain prompt + " Let's think step by step.", 512 new tokens. SFT: chat format, 512 new tokens.
# Checkpoints / lambda chosen on heldout500 (train 6500-6999). Each finished step is skipped on re-run.
set -uo pipefail; cd ~/implicit-adaptation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True IA_DTYPE=float32
HPY=$HOME/miniconda3/envs/hf/bin/python; COT=" Let's think step by step."
CK=checkpoints/t2; R=results/t2; L=logs/t2; mkdir -p $CK $R $L
log () { echo "[$(date +%H:%M)] $*"; }
acc () { grep -oE '"acc_lenient": [0-9.]+' $1 2>/dev/null | tail -1 | grep -oE '[0-9.]+$'; }
fmt () { [ $1 = base ] && echo "--format plain --prefix" || echo "--format chat --prefix"; }
pre () { [ $1 = base ] && echo "$COT" || echo ""; }
reg () { [ $1 = base ] && echo olmo2-1b-base || echo olmo2-1b-sft; }

# ---- 1. data ----
sample () { # out model n T limit
  [ -f $1/train.generations.jsonl ] && return
  log "sample $1"; local m=$2
  if [ $m = base ]; then $HPY -m methods.run --method sample --model olmo2-1b-base --split train --limit $5 --n $3 --temperature $4 --prefix "$COT" --max_new_tokens 320 --batch_problems 4 --out $1 > $1.log 2>&1
  else $HPY -m methods.run --method sample --model olmo2-1b-sft --split train --limit $5 --n $3 --temperature $4 --max_new_tokens 512 --batch_problems 4 --out $1 > $1.log 2>&1; fi
  [ -f $1/train.generations.jsonl ] && log "  done $(acc $1/train.metrics.json)" || log "  FAILED sample $1"; }
sample $R/base_train1000_n8 base 8 0.7 1000
sample $R/sft_train300_n20  sft 20 0.6 300
sample $R/base_train300_n20 base 20 0.6 300
sample $R/sft_train1500_n8  sft 8 0.7 1500

# ---- 2. build + evaluate any weight combination ----
# ev NAME MODEL SPLIT TERMS...   (TERMS = adapter_dir:coef ...; none = the plain model)
ev () {
  local n=$1 m=$2 sp=$3; shift 3; local o=$R/eval/$m/$n/$sp
  [ -f $o/$sp.metrics.json ] && { acc $o/$sp.metrics.json; return; }
  mkdir -p $o; local M
  if [ "${1:-}" = INSTRUCT ]; then M=olmo2-1b-instruct
  elif [ $# = 0 ]; then M=$(reg $m)
  else rm -rf $CK/tmp; $HPY -m analysis.lora_combo --model $(reg $m) --terms "$@" --out $CK/tmp > $o.build.log 2>&1 || { echo FAIL; return; }; M=$CK/tmp; fi
  local F=(--format chat); [ $m = base ] && F=(--format plain --prefix "$COT"); [ "${1:-}" = INSTRUCT ] && F=()
  for t in 1 2; do
    $HPY -m methods.run --method greedy --model $M "${F[@]}" --split $sp --max_new_tokens 512 --batch_problems 16 --out $o > $o.log 2>&1
    [ -f $o/$sp.metrics.json ] && break; sleep 30
  done
  a=$(acc $o/$sp.metrics.json); echo ${a:-FAIL}; }

log "check: base heldout500 $(ev base base heldout500)  sft heldout500 $(ev sft sft heldout500)"

# ---- 3. ReasonMaxxer family (decision_lora), checkpoint picked on heldout500 ----
BEST=$R/best.txt; touch $BEST
rmx () { # model tag args...
  local m=$1 tag=$2; shift 2; local d=$CK/$m/$tag
  local G=$R/sft_train300_n20; [ $m = base ] && G=$R/base_train300_n20
  if [ ! -f $d/decision_config.json ]; then rm -rf $d; log "train $m $tag"
    if [ $m = base ]; then $HPY -m train.decision_lora --gens $G --model olmo2-1b-base --prefix "$COT" --label gold --n_problems 50 --adapter_only "$@" --out $d > $L/train_${m}_$tag.log 2>&1
    else $HPY -m train.decision_lora --gens $G --model olmo2-1b-sft --label gold --n_problems 50 --adapter_only "$@" --out $d > $L/train_${m}_$tag.log 2>&1; fi
  fi
  [ -f $d/decision_config.json ] || { log "  FAILED train $m $tag: $(tail -1 $L/train_${m}_$tag.log | cut -c1-150)"; return; }
  local best="" ba=-1
  for ad in $(ls -d $d/adapter_step* $d 2>/dev/null | sort -V); do
    [ -f $ad/adapter_model.safetensors ] || continue
    s=$(basename $ad); a=$(ev ${tag}_$s $m heldout500 $ad:1); log "  $m $tag $s heldout500 $a"
    [ "$a" != FAIL ] && awk "BEGIN{exit !($a > $ba)}" && { ba=$a; best=$ad; }
  done
  grep -v "^$m $tag " $BEST > $BEST.t; echo "$m $tag $best $ba" >> $BEST.t; mv $BEST.t $BEST; log "  $m $tag BEST $best $ba"; }
for m in sft base; do
  rmx $m rft50 --gate all --positive_only --save_every 50
  rmx $m rmx50 --gate entropy --share 0.05 --save_every 50
  rmx $m tamed --gate entropy --share 0.05 --beta_neg 0.3 --lr 5e-5 --save_every 25
done

# ---- 4. RFT, label-free RFT and contrastive LoRAs (rft_lora) ----
rft () { # model dir gens label
  [ -f $2/rft_config.json ] && return; rm -rf $2; log "train rft $2"
  if [ $1 = base ]; then $HPY -m train.rft_lora --gens $3 --split train --model olmo2-1b-base --prefix "$COT" --label $4 --lr 1e-4 --epochs 2 --adapter_only --out $2 > $2.log 2>&1
  else $HPY -m train.rft_lora --gens $3 --split train --model olmo2-1b-sft --label $4 --lr 1e-4 --epochs 2 --adapter_only --out $2 > $2.log 2>&1; fi
  [ -f $2/rft_config.json ] && log "  $(grep -m1 'training solutions' $2.log)" || log "  FAILED $2: $(tail -1 $2.log | cut -c1-150)"; }
for m in sft base; do
  G=$R/sft_train1500_n8; [ $m = base ] && G=$R/base_train1000_n8
  D=$R/contrast_data/$m; [ -f $D/wrong/train.generations.jsonl ] || $HPY -m train.contrast_data --gens $G --out $D > $L/contrast_data_$m.log 2>&1
  for s in gold_all correct wrong rand_a rand_b; do rft $m $CK/$m/c_$s $D/$s all; done
  rft $m $CK/$m/labelfree $G majority
done

# ---- 5. lambda for the contrastive families on heldout500 ----
pickl () { # model family -> best lambda
  local m=$1 f=$2 bl="" ba=-1 A=$CK/$1
  for l in 0.25 0.5 1 2; do
    case $f in con) T="$A/c_correct:$l $A/c_wrong:-$l";; rftcon) T="$A/c_gold_all:1 $A/c_correct:$l $A/c_wrong:-$l";; rftrand) T="$A/c_gold_all:1 $A/c_rand_a:$l $A/c_rand_b:-$l";; esac
    a=$(ev ${f}_l$l $m heldout500 $T); log "  $m $f lambda $l heldout500 $a" >&2
    [ "$a" != FAIL ] && awk "BEGIN{exit !($a > $ba)}" && { ba=$a; bl=$l; }
  done; echo $bl; }
declare -A LAM
for m in sft base; do for f in con rftcon rftrand; do LAM[$m.$f]=$(pickl $m $f); log "$m $f picked lambda ${LAM[$m.$f]}"; done; done

# ---- 6. full test, all cells ----
FT=$R/table2_fulltest.tsv; : > $FT
row () { local m=$1 n=$2; shift 2; a=$(ev $n $m test "$@"); log "FULL TEST $m $n $a"; printf "%s\t%s\t%s\n" $m $n $a >> $FT; }
for m in base sft; do A=$CK/$m
  row $m start
  row $m rft $A/c_gold_all:1
  row $m labelfree $A/labelfree:1
  for t in rft50 rmx50 tamed; do b=$(awk -v m=$m -v t=$t '$1==m && $2==t {print $3}' $BEST); [ -n "$b" ] && row $m $t $b:1; done
  l=${LAM[$m.con]:-1};     [ -n "$l" ] && row $m con_l$l $A/c_correct:$l $A/c_wrong:-$l
  l=${LAM[$m.rftrand]:-1}; [ -n "$l" ] && row $m rftrand_l$l $A/c_gold_all:1 $A/c_rand_a:$l $A/c_rand_b:-$l
  l=${LAM[$m.rftcon]:-1};  [ -n "$l" ] && row $m rftcon_l$l $A/c_gold_all:1 $A/c_correct:$l $A/c_wrong:-$l
done
row sft instruct INSTRUCT
rm -rf $CK/tmp
log "=== ALL DONE"; cat $FT
