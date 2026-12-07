#!/bin/bash
# Pushforward fine-tune of v9nsp_cos_s73 (gust3ar.finetune_pf) on GPUs 0-3: 2 sampled steps at T 1.0,
# 64 windows per step (128 pairs: pushforward + teacher-forced anchor), lr 2.5e-5 cosine, 3000 steps.
# XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async: the default pool fragments between the sampling and training
# programs (98 GiB requests, OOM); async allocation runs at about 10 GB per GPU.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3} XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
python -m gust3ar.finetune_pf --init $G/ar/v9nsp_cos_s73/final --out $G/ar/v9nsp_cos_s73_pf \
  --tokens $G/tokens/v9_fsq4375_pass010 --batch_size 64 --steps ${STEPS:-3000} --lr 2.5e-5 \
  --warmup_steps 100 --val_every 500 --unroll 2 --unroll_T 1.0
