#!/bin/bash
# One-year rollouts (32 trajectories from 2017-01-01, rollout.py fp32) + gust3ar.evaluate (score, energy trace,
# Q1/Q2 spectra in one decode pass), one job per GPU of $GPUS. Jobs "<run>:<T>"; outputs
# <run>/year_h1460_n32/T<T>/ as ar_year_full.sh. Used to put every size on the same searched-T grid.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
GPUS=${GPUS:-0,1,2,3,4,5,6,7}; IFS=, read -ra GL <<< "$GPUS"
declare -A BUSY
job() {
  local O=$G/ar/$1/year_h1460_n32/T$2; mkdir -p $(dirname $O)
  [ -f $O/tokens.npy ] || python -m gust3ar.rollout --ckpt $G/ar/$1/final --tokens $G/tokens/v9_fsq4375_pass010 \
    --start_frame 508440 --n_steps 1460 --n_traj 32 --temperature $2 --out $O > $O.rollout.log 2>&1
  [ -f $O/metrics.json ] || XLA_PYTHON_CLIENT_PREALLOCATE=false python -m gust3ar.evaluate --rollout $O \
    --n_trace 16 --n_spec 16 > $O.eval.log 2>&1
  echo "$(date -u +%T) $1 T$2: $(grep -E '^T=' $O.eval.log | cut -c1-100)"
}
for arg in "$@"; do
  while true; do
    for g in "${GL[@]}"; do p=${BUSY[$g]:-}; if [ -z "$p" ] || ! kill -0 $p 2>/dev/null; then FREE=$g; break 2; fi; done
    sleep 10
  done
  CUDA_VISIBLE_DEVICES=$FREE job ${arg%%:*} ${arg##*:} &
  BUSY[$FREE]=$!
done
wait
echo "year fill done"
