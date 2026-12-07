#!/bin/bash
# Decoded check of each ranked-fine-tune round checkpoint as it appears, on one GPU ($GPU, default 5):
# NT (64) trajectories x 730 steps from 2017-01-01 (token filter on all; decoded trace on 16) at T 1.0 (rollout.py, seeds as the base runs), the
# per-step energy trace, and gust3ar.rk_summary against the base model's one-year T 1.0 run.
#   RUN=v9nsp_cos_s139_rk BASE=v9nsp_cos_s139 GPU=5 [TEMP=1.0] bash scripts/runs/rk_eval.sh
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
RUN=${RUN:-v9nsp_cos_s139_rk}; BASE=${BASE:-v9nsp_cos_s139}; ROUNDS=${ROUNDS:-10}
export CUDA_VISIBLE_DEVICES=${GPU:-5} XLA_PYTHON_CLIENT_PREALLOCATE=false
for r in $(seq 1 $ROUNDS); do
  C=$G/ar/$RUN/round_$r
  until [ -f $C/training_state.json ] || grep -q "^done" $G/ar/$RUN.log 2>/dev/null; do sleep 60; done
  [ -f $C/training_state.json ] || continue
  O=$G/ar/$RUN/eval/round_$r; mkdir -p $(dirname $O)
  [ -f $O/tokens.npy ] || python -m gust3ar.rollout --ckpt $C --tokens $G/tokens/v9_fsq4375_pass010 \
    --start_frame 508440 --n_steps 730 --n_traj ${NT:-64} --temperature ${TEMP:-1.0} --out $O > $O.rollout.log 2>&1
  [ -f $O/energy_trace.npz ] || python -m gust3ar.energy_trace --rollout $O --n_traj 16 > $O.trace.log 2>&1
  CUDA_VISIBLE_DEVICES="" python -m gust3ar.rk_summary --base $G/ar/$BASE/year_h1460_n32/T${TEMP:-1.0} $O 2>/dev/null | tail -1
done
echo "rk_eval done"
