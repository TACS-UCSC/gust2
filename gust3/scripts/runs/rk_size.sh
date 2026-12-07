#!/bin/bash
# The s139 ranked-fine-tune recipe for another size (2026-11-23): per round 40 train-period starts x 24 samples x
# 730 steps at T 1.0 (true bf16); blow-ups cut (30-day fine-scale entropy gap < -0.8); best 2 survivors per start;
# batch 160 = 80 kept + 80 real train pairs; CE(kept) + beta KL(kept) + CE(real) with beta fixed at 1 (the
# adaptive KL target pulled s139 and s73 back toward their bases); lr 1e-5; 3 rounds. GPUs 0-4 by default (the
# s139 configuration: 192 rollouts per GPU).
#   GPUS=0,1,2,3,4 bash scripts/runs/rk_size.sh s48
#   continue with the stop rule: INIT=<run>/round_3 OUT=<dir> ROUNDS=4 EXTRA=--stop_rule bash ... s113
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
SZ=$1
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4} GUST_TRUE_BF16=1
python -m gust3ar.ranked_ft --init ${INIT:-$G/ar/v9nsp_cos_$SZ/final} --out ${OUT:-$G/ar/v9nsp_cos_${SZ}_rk} \
  --tokens $G/tokens/v9_fsq4375_pass010 --rounds ${ROUNDS:-3} --starts 40 --samples 24 --keep 2 \
  --horizon 730 --T 1.0 --train_steps 150 --batch_size 160 --lr 1e-5 --beta 1.0 --fixed_beta \
  --real_frac 0.5 --real_weight 1.0 --gen_chunks ${GEN_CHUNKS:-1} ${EXTRA:-}
