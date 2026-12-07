#!/bin/bash
# GUST-3 AR scaling sweep, one size per call (GUST's sc1941 shapes).
#   bash scripts/runs/ar_launch.sh <size> <batch> <epochs> [tag]
# GUST's optimizer and schedule (train_nsp.py): AdamW (weight decay 1e-4), clip 1.0,
# linear warmup over min(1000, total/10) steps, cosine to 1% of peak. Peak LR scales
# linearly with batch as in GUST's sweep_robust_scaling.sh (64 -> 1e-4, 128 -> 2e-4).
# Mixed precision (bf16 forward/backward, f32 master weights), as GUST.
# Resumes from the run directory if it exists.
set -euo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3}
# Training owns its GPUs: preallocate the pool. Growing it (node_env's default) let small
# arrays on device 0 fragment it, and at batch 128-160 device 0 failed a ~96 GiB request
# while the other ranks hung in the NCCL clique (2026-11-20).
export XLA_PYTHON_CLIENT_PREALLOCATE=true
case "$1" in
  s31)  L=4; D=576;  H=9  ;;
  s48)  L=6; D=640;  H=10 ;;
  s73)  L=7; D=768;  H=12 ;;
  s113) L=6; D=1024; H=16 ;;
  s139) L=8; D=1024; H=8  ;;
  *) echo "unknown size $1"; exit 1 ;;
esac
B=$2; E=$3; TAG=${4:-cos}
LR=$(python3 -c "print(1e-4 * $B / 64)")
RUN=v9nsp_${TAG}_$1
mkdir -p $G/ar
CMD="python -m gust3ar.train --tokens $G/tokens/v9_fsq4375_pass010"
if [ -n "${FG:-}" ]; then   # foreground (for the queue)
  echo "running $RUN (batch $B, lr $LR, $E epochs)"
  $CMD --n_layer $L --n_embd $D --n_head $H --batch_size $B --lr $LR \
    --schedule cosine --epochs $E --checkpoint_dir $G/ar/$RUN --resume \
    --wandb_project gust3-nsp --wandb_group v9nsp_$TAG --wandb_name $RUN \
    --wandb_tags "v9,gust_sc1941_shape,$1,$TAG" >> $G/ar/$RUN.log 2>&1 < /dev/null
  exit $?
fi
nohup python -m gust3ar.train --tokens $G/tokens/v9_fsq4375_pass010 \
  --n_layer $L --n_embd $D --n_head $H --batch_size $B --lr $LR \
  --schedule cosine --epochs $E --checkpoint_dir $G/ar/$RUN --resume \
  --wandb_project gust3-nsp --wandb_group v9nsp_$TAG --wandb_name $RUN \
  --wandb_tags "v9,gust_sc1941_shape,$1,$TAG" >> $G/ar/$RUN.log 2>&1 < /dev/null &
echo "started $RUN (batch $B, lr $LR, $E epochs) pid $!"
