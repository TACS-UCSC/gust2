#!/bin/bash
# Ranked-rollout fine-tune of v9nsp_cos_s73 with the anchors of rk_s139_anchor.sh, at T 1.2 (at T 1.0 none of
# s73's 6-month rollouts survive, so there is nothing to clone): per round 40 starts x 12 samples x 730 steps;
# blow-ups cut; best 2 survivors per start; batch 48 = 24 kept + 24 real pairs; 40 x 12 samples on GPUs 4-5
# (640 on one GPU ran out of memory); KL target 0.02 (0.005 pulled
# the s139 run back toward its base after round 3); lr 1e-5; 6 rounds.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
export CUDA_VISIBLE_DEVICES=${GPUS:-4,5} GUST_TRUE_BF16=1
python -m gust3ar.ranked_ft --init $G/ar/v9nsp_cos_s73/final --out $G/ar/${RUN:-v9nsp_cos_s73_rk} \
  --tokens $G/tokens/v9_fsq4375_pass010 --rounds ${ROUNDS:-6} --starts 40 --samples 12 --keep 2 \
  --horizon 730 --T 1.2 --train_steps 150 --batch_size 48 --lr 1e-5 --beta 0.5 --kl_target 0.02 \
  --real_frac 0.5 --real_weight 1.0
