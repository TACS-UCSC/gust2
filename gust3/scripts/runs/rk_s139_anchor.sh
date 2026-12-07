#!/bin/bash
# Ranked-rollout fine-tune of v9nsp_cos_s139, stronger selection + anchors (2026-11-23): per round 40 starts x
# 24 samples x 730 steps at T 1.0; blow-ups cut; the best 2 survivors per start kept (~10%);
# each batch of 160 = 80 pairs from kept trajectories + 80 real train pairs;
# loss CE(kept) + beta KL(kept) + 1.0 CE(real), beta adaptive to KL target 0.005; lr 1e-5; 10 rounds.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4} GUST_TRUE_BF16=1
python -m gust3ar.ranked_ft --init $G/ar/v9nsp_cos_s139/final --out $G/ar/${RUN:-v9nsp_cos_s139_rk3} \
  --tokens $G/tokens/v9_fsq4375_pass010 --rounds ${ROUNDS:-10} --starts 40 --samples 24 --keep 2 \
  --horizon 730 --T 1.0 --train_steps 150 --batch_size 160 --lr 1e-5 --beta 0.5 --kl_target 0.005 \
  --real_frac 0.5 --real_weight 1.0
