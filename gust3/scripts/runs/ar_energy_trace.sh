#!/bin/bash
# Per-step energy and tendency energy traces (gust3ar.energy_trace) of one-year rollouts, one job
# per GPU of $GPUS. Arguments are "<run>:<T>"; WAITFOR=<log>:<line> delays the start.
#   GPUS=0,1,2,3,4,5 NT=16 bash scripts/runs/ar_energy_trace.sh v9nsp_cos_s31:1.2 ...
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
GPUS=${GPUS:-0,1,2,3,4,5}; NT=${NT:-16}
if [ -n "${WAITFOR:-}" ]; then until grep -q "${WAITFOR#*:}" ${WAITFOR%%:*}; do sleep 60; done; fi
IFS=, read -ra GL <<< "$GPUS"
declare -A BUSY
for arg in "$@"; do
  d=$G/ar/${arg%%:*}/year_h1460_n32/T${arg##*:}
  [ -f $d/energy_trace.npz ] && continue
  while true; do
    for g in "${GL[@]}"; do
      p=${BUSY[$g]:-}
      if [ -z "$p" ] || ! kill -0 $p 2>/dev/null; then FREE=$g; break 2; fi
    done
    sleep 20
  done
  CUDA_VISIBLE_DEVICES=$FREE XLA_PYTHON_CLIENT_PREALLOCATE=false \
    python -m gust3ar.energy_trace --rollout $d --n_traj $NT > $d.energy_trace.log 2>&1 &
  BUSY[$FREE]=$!
  echo "$(date -u +%T) $arg on GPU $FREE"
done
wait
echo "$(date -u +%FT%TZ) energy_trace done"
