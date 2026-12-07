#!/bin/bash
# Horizon curriculum for s73 at T 1.0 (2026-11-23; HORIZONS="548" runs the single 4.5-month step): from the 3-month run's round 1 (held-out token survival
# 53% / 33% / 16% / 6% at 3 / 4 / 5 / 6 months), one ranked round each at 4, 5 and 6 months: 40 starts x 24
# samples on GPUs 0-4; blow-ups cut; best 2 survivors per start; batch 80 = 40 kept + 40 real pairs; beta fixed
# at 1 (adaptive KL pulled both earlier runs back toward their base). After each step its final checkpoint gets
# the 6-month held-out check on GPU 5 (64 rollouts from 2017-01-01 at T 1.0, 16 decoded) while the next trains.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
INIT=${INIT:-$G/ar/v9nsp_cos_s73_rk3m/round_1}
for H in ${HORIZONS:-487 608 730}; do
  OUT=$G/ar/v9nsp_cos_s73_cur$H
  CUDA_VISIBLE_DEVICES=0,1,2,3,4 GUST_TRUE_BF16=1 python -m gust3ar.ranked_ft --init $INIT --out $OUT \
    --tokens $G/tokens/v9_fsq4375_pass010 --rounds 1 --starts 40 --samples 24 --keep 2 --horizon $H --T 1.0 \
    --train_steps 150 --batch_size 80 --lr 1e-5 --beta 1.0 --fixed_beta --real_frac 0.5 --real_weight 1.0 \
    > $OUT.log 2>&1
  echo "$(date -u +%T) horizon $H: $(grep -E '^round 1' $OUT.log | cut -c1-200)"
  [ -f $OUT/final/training_state.json ] || { echo "no checkpoint at horizon $H"; break; }
  E=$OUT/eval6m; mkdir -p $E
  ( CUDA_VISIBLE_DEVICES=5 python -m gust3ar.rollout --ckpt $OUT/final --tokens $G/tokens/v9_fsq4375_pass010 \
      --start_frame 508440 --n_steps 730 --n_traj 64 --temperature 1.0 --out $E > $E.rollout.log 2>&1
    CUDA_VISIBLE_DEVICES=5 python -m gust3ar.energy_trace --rollout $E --n_traj 16 > $E.trace.log 2>&1
    echo "$(date -u +%T) check $H: $(CUDA_VISIBLE_DEVICES='' python -m gust3ar.rk_summary --base $G/ar/v9nsp_cos_s73/year_h1460_n32/T1.0 $E 2>/dev/null | tail -1)" ) &
  INIT=$OUT/final
done
wait
echo "curriculum done"
