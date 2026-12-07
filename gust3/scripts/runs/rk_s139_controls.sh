#!/bin/bash
# Controls for the s139 ranked fine-tune (2026-11-23), each the rk_s139_anchor.sh recipe (40 starts x 24 samples x
# 730 steps at T 1.0, keep 2 per start, batch = half kept + half real pairs, KL target 0.005 from beta 0.5, lr 1e-5,
# 2 rounds; round 2 is the comparison point) with one change:
#   random     keep 2 random rollouts per start, blow-ups included (no filter, no ranking)
#   dataonly   no rollouts; every pair is a real train pair (same steps)
# On 5 GPUs (default 0-4), batch 160, 192 rollouts per GPU: the s139 run's configuration exactly (batch 162 on 3 GPUs,
# 54 pairs per GPU, ran out of memory in the train step).
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4} GUST_TRUE_BF16=1
COMMON="--init $G/ar/v9nsp_cos_s139/final --tokens $G/tokens/v9_fsq4375_pass010 --rounds 2 --starts 40 --samples 24
  --keep 2 --horizon 730 --T 1.0 --train_steps 150 --batch_size 160 --lr 1e-5 --beta 0.5 --kl_target 0.005
  --real_frac 0.5 --real_weight 1.0"
python -m gust3ar.ranked_ft $COMMON --out $G/ar/v9nsp_cos_s139_ctl_random --select random > $G/ar/v9nsp_cos_s139_ctl_random.log 2>&1
python -m gust3ar.ranked_ft $COMMON --out $G/ar/v9nsp_cos_s139_ctl_dataonly --data_only > $G/ar/v9nsp_cos_s139_ctl_dataonly.log 2>&1
echo "controls done"
