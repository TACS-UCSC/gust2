#!/bin/bash
# Ranked-rollout fine-tune of v9nsp_cos_s73 at T 1.0 with 3-month rollouts (365 steps): at T 1.0 base s73 has no
# 6-month survivors but ~16% 3-month survivors (token filter 5/32, decoded 2/16), so 24 samples per start leave
# ~3-4 to rank. Per round 40 starts x 24 samples on GPUs 2-5 (240 per GPU); blow-ups cut (30-day windowed
# fine-scale entropy gap < -0.8); best 2 survivors per start; batch 96 = 48 kept + 48 real train pairs;
# CE(kept) + beta KL(kept) + CE(real), KL target 0.01; lr 1e-5; 8 rounds.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
export CUDA_VISIBLE_DEVICES=${GPUS:-2,3,4,5} GUST_TRUE_BF16=1
python -m gust3ar.ranked_ft --init $G/ar/v9nsp_cos_s73/final --out $G/ar/${RUN:-v9nsp_cos_s73_rk3m} \
  --tokens $G/tokens/v9_fsq4375_pass010 --rounds ${ROUNDS:-8} --starts 40 --samples 24 --keep 2 \
  --horizon 365 --T 1.0 --train_steps 150 --batch_size 96 --lr 1e-5 --beta 0.5 --kl_target 0.01 \
  --real_frac 0.5 --real_weight 1.0
