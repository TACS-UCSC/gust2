#!/bin/bash
# One-year evaluation of one run at one T, split over 4 GPUs: rollout sharded over all four (32 trajectories,
# 8 per GPU), then the four decoding stages in parallel, one per GPU: energy trace (16 trajectories), score
# (32), windowed spectra Q1 and Q2 (16). Outputs as ar_year_full.sh: <run>/year_h1460_n32/T<T>/.
#   GPUS=0,1,2,3 bash scripts/runs/eval_split.sh v9nsp_cos_s139_rk3r2 1.0
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
RUN=$1; T=$2; GPUS=${GPUS:-0,1,2,3}; IFS=, read -ra GL <<< "$GPUS"
O=$G/ar/$RUN/year_h1460_n32/T$T; mkdir -p $(dirname $O)
[ -f $O/tokens.npy ] || CUDA_VISIBLE_DEVICES=$GPUS python -m gust3ar.rollout --ckpt $G/ar/$RUN/final \
  --tokens $G/tokens/v9_fsq4375_pass010 --start_frame 508440 --n_steps 1460 --n_traj 32 --temperature $T \
  --out $O > $O.rollout.log 2>&1
echo "$(date -u +%T) rollout done: $(tail -1 $O.rollout.log | cut -c1-80)"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
[ -f $O/energy_trace.npz ] || CUDA_VISIBLE_DEVICES=${GL[0]} python -m gust3ar.energy_trace --rollout $O --n_traj 16 > $O.energy_trace.log 2>&1 &
[ -f $O/metrics.json ] || CUDA_VISIBLE_DEVICES=${GL[1]} python -m gust3ar.score --rollout $O --snap_steps 1,90,360,730,1095,1460 > $O.score.log 2>&1 &
[ -f $O/spectra_0_365.npz ] || CUDA_VISIBLE_DEVICES=${GL[2]} python -m gust3ar.spectra --rollout $O --n_traj 16 --window 0:365 > $O.spectra_0_365.log 2>&1 &
[ -f $O/spectra_365_730.npz ] || CUDA_VISIBLE_DEVICES=${GL[3]} python -m gust3ar.spectra --rollout $O --n_traj 16 --window 365:730 > $O.spectra_365_730.log 2>&1 &
wait
echo "$(date -u +%T) eval $RUN T$T done: $(tail -1 $O.score.log | cut -c1-110)"
