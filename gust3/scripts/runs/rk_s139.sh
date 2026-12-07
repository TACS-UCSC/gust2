#!/bin/bash
# Ranked-rollout fine-tune of v9nsp_cos_s139 (gust3ar.ranked_ft) on GPUs 0-4: per round 40 train-period
# starts x 24 samples x 730 steps (6 months) at T 1.0; trajectories that blow up are cut (fine-scale
# 30-day entropy gap < -0.8); up to 6 survivors per start kept by token score; 150 steps of
# CE + beta KL(p || p_base), beta adaptive to KL target 0.01, lr 1e-5; 10 rounds.
# The decoded check of each round runs separately on GPU 5 (scripts/runs/rk_eval.sh).
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
# Default allocator + true bf16 (GUST_TRUE_BF16=1): 4.1x faster generation and 5.2x faster training
# steps than cuda_async with fp32 activations (2026-11-23 profile); bf16 halves memory, so no fragmentation OOM.
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4} GUST_TRUE_BF16=1
python -m gust3ar.ranked_ft --init $G/ar/v9nsp_cos_s139/final --out $G/ar/${RUN:-v9nsp_cos_s139_rk2} \
  --tokens $G/tokens/v9_fsq4375_pass010 --rounds ${ROUNDS:-10} --starts 40 --samples 24 --keep 6 \
  --horizon 730 --T 1.0 --train_steps 150 --batch_size 160 --lr 1e-5 --beta 0.5 --kl_target 0.01
