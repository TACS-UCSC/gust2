#!/bin/bash
# One clean epoch for each size (2026-11-23): resume the original run (model + optimizer state, fp32 activations,
# preallocated pool, its own architecture/batch/LR from config.json), extend its cosine by one epoch with
# --substitution_rate 0. Two sizes at a time on GPUs 0-3 and 4-7. Then the four-start held-out check of every clean
# checkpoint (and of s31's base, not yet rolled out), token survival + decoded.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
clean_epoch() { # size gpus
  local SRC=$G/ar/v9nsp_cos_$1 R=$G/ar/v9nsp_cos_$1_ext_clean
  read L D H B LR E <<< $(python3 -c "import json; c=json.load(open('$SRC/config.json')); print(c['n_layer'], c['n_embd'], c['n_head'], c['batch_size'], c['lr'], c['epochs'])")
  mkdir -p $R; cp $SRC/model.eqx $SRC/exp_heads.eqx $SRC/opt_state.eqx $SRC/training_state.json $R/
  CUDA_VISIBLE_DEVICES=$2 XLA_PYTHON_CLIENT_PREALLOCATE=true python -m gust3ar.train \
    --tokens $G/tokens/v9_fsq4375_pass010 --n_layer $L --n_embd $D --n_head $H --batch_size $B --lr $LR \
    --schedule cosine --epochs $((E + 1)) --substitution_rate 0.0 --checkpoint_dir $R --resume --no_wandb > $R.log 2>&1
  echo "$(date -u +%T) $1 clean epoch: $(grep -E 'val CE \(final' $R.log | cut -c1-110)"
}
clean_epoch s31 0,1,2,3 & clean_epoch s48 4,5,6,7 & wait
clean_epoch s73 0,1,2,3 & clean_epoch s113 4,5,6,7 & wait
A=$G/ar
GPUS=0,1,2,3,4,5,6,7 bash $G/code/scripts/runs/val4_rollouts.sh s31_base=$A/v9nsp_cos_s31/final \
  s31_clean=$A/v9nsp_cos_s31_ext_clean/final s48_clean=$A/v9nsp_cos_s48_ext_clean/final \
  s73_clean=$A/v9nsp_cos_s73_ext_clean/final s113_clean=$A/v9nsp_cos_s113_ext_clean/final > $A/val4_clean.log 2>&1
D=""; for n in s31_base s31_clean s48_clean s73_clean s113_clean; do for S in 508440 510600 512784 514992; do D="$D $A/val4/$n/S$S/"; done; done
GPUS=0,1,2,3,4,5,6,7 DIRS="$D" bash $G/code/scripts/runs/val4_decode.sh > $A/val4_decode_clean.log 2>&1
echo "clean sizes done"
