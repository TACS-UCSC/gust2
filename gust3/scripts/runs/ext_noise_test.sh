#!/bin/bash
# Does removing the 10% input substitution drive the post-training gains? (2026-11-23)
# Both arms resume s139's original training (model + optimizer state, fp32 activations, batch 160 on 4 GPUs,
# preallocated pool) and extend its cosine schedule by one epoch (40 -> 41 epochs, 529 steps, LR ~2.9e-6 -> 2.5e-6):
#   ext_noise   --substitution_rate 0.1 (identical to the original training: "train more")
#   ext_clean   --substitution_rate 0   (only the corruption removed)
# Then the four-start held-out check (32 six-month rollouts at T 1.0 per start, token survival + decoded).
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
SRC=$G/ar/v9nsp_cos_s139
train_arm() { # name substitution gpus
  local R=$G/ar/v9nsp_cos_s139_$1
  mkdir -p $R; cp $SRC/model.eqx $SRC/exp_heads.eqx $SRC/opt_state.eqx $SRC/training_state.json $R/
  CUDA_VISIBLE_DEVICES=$3 XLA_PYTHON_CLIENT_PREALLOCATE=true python -m gust3ar.train \
    --tokens $G/tokens/v9_fsq4375_pass010 --n_layer 8 --n_embd 1024 --n_head 8 --batch_size 160 --lr 0.00025 \
    --schedule cosine --epochs 41 --substitution_rate $2 --checkpoint_dir $R --resume --no_wandb > $R.log 2>&1
  echo "$(date -u +%T) $1 trained: $(grep -E 'val CE \(final' $R.log | cut -c1-120)"
}
train_arm ext_noise 0.1 0,1,2,3 &
train_arm ext_clean 0.0 4,5,6,7 &
wait
A=$G/ar
GPUS=0,1,2,3,4,5,6,7 bash $G/code/scripts/runs/val4_rollouts.sh ext_noise=$A/v9nsp_cos_s139_ext_noise/final \
  ext_clean=$A/v9nsp_cos_s139_ext_clean/final > $A/val4_ext.log 2>&1
D=""; for n in ext_noise ext_clean; do for S in 508440 510600 512784 514992; do D="$D $A/val4/$n/S$S/"; done; done
GPUS=0,1,2,3,4,5,6,7 DIRS="$D" bash $G/code/scripts/runs/val4_decode.sh > $A/val4_decode_ext.log 2>&1
echo "ext test done"
