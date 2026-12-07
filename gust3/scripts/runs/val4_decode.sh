#!/bin/bash
# Decode the four-start held-out rollouts ($G/ar/val4/<name>/S<start>) with gust3ar.evaluate (one decode pass:
# score + energy trace of all 32 trajectories + Q1/Q2 spectra), one job per GPU of $GPUS. On $CHECK_GPU, the old
# scripts (energy_trace, score) on a copy of one rollout, to verify gust3ar.evaluate against them.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
GPUS=${GPUS:-0,1,2,3,4}; IFS=, read -ra GL <<< "$GPUS"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if [ "${CHECK:-0}" = 1 ]; then     # one-time verification of gust3ar.evaluate (done 2026-11-23: <=6e-7 relative)
  C=$G/ar/val4_check; mkdir -p $C
  ln -sfn $G/ar/val4/s139_base/S508440/tokens.npy $C/tokens.npy; cp $G/ar/val4/s139_base/S508440/meta.json $C/
  ( CUDA_VISIBLE_DEVICES=${CHECK_GPU:-5} python -m gust3ar.energy_trace --rollout $C --n_traj 32 > $C.trace.log 2>&1
    CUDA_VISIBLE_DEVICES=${CHECK_GPU:-5} python -m gust3ar.score --rollout $C --snap_steps 1,90,360,730 > $C.score.log 2>&1
    echo "$(date -u +%T) old-script check done" ) &
fi
declare -A BUSY
for d in ${DIRS:-$G/ar/val4/*/S*/}; do
  d=${d%/}; [ -f $d/energy_trace.npz ] && [ -f $d/metrics.json ] && continue
  while true; do
    for g in "${GL[@]}"; do p=${BUSY[$g]:-}; if [ -z "$p" ] || ! kill -0 $p 2>/dev/null; then FREE=$g; break 2; fi; done
    sleep 10
  done
  CUDA_VISIBLE_DEVICES=$FREE python -m gust3ar.evaluate --rollout $d --n_trace 32 --n_spec 16 \
    --snap_steps 1,90,360,730 > $d.eval.log 2>&1 &
  BUSY[$FREE]=$!
  echo "$(date -u +%T) $(basename $(dirname $d))/$(basename $d) on GPU $FREE"
done
wait
echo "val4 decode done"
