#!/bin/bash
# Ranked-rollout fine-tune of v9nsp_cos_s73 (gust3ar.ranked_ft) on GPUs 0-5: per round 48 train-period
# starts x 8 samples x 730 steps (6 months) at T 1.0, token-space score, keep the best 2 per start,
# 150 steps of CE + 0.5 KL(p || p_base) at lr 1e-5; 10 rounds.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5} XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
python -m gust3ar.ranked_ft --init $G/ar/v9nsp_cos_s73/final --out $G/ar/v9nsp_cos_s73_rk \
  --tokens $G/tokens/v9_fsq4375_pass010 --rounds ${ROUNDS:-10} --starts 48 --samples 8 --keep 2 \
  --horizon 730 --T 1.0 --train_steps 150 --batch_size 168 --lr 1e-5 --beta 0.5
