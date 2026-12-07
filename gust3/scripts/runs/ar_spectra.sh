#!/bin/bash
# Latitude-resolved power and tendency spectra (gust3ar.spectra) for every scored rollout of
# the given runs: the Jan sweep, the paper read's deploy and the ceiling read's rollout.
# One rollout per GPU at a time; skips rollouts that already have spectra.npz.
#   GPUS=4,5 NT=16 bash scripts/runs/ar_spectra.sh v9nsp_cos_s31 v9nsp_cos_s48 ...
# A run given as WAIT:<run> is processed after "eval <run> done" appears in the eval queue log.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
GPUS=${GPUS:-4,5}
NT=${NT:-16}
IFS=, read -ra GL <<< "$GPUS"
declare -A BUSY
for arg in "$@"; do
  RUN=${arg#WAIT:}
  if [ "$arg" != "$RUN" ]; then
    until grep -q "eval $RUN done" $G/ar/evalq_cos.log; do sleep 300; done
  fi
  echo "$(date -u +%FT%TZ) spectra $RUN"
  for d in $G/ar/$RUN/tsweep_h360_n128/T* $G/ar/$RUN/deploy_T* $G/ar/$RUN/ceiling_T*; do
    [ -d "$d" ] && [ -f "$d/metrics.json" ] || continue
    [ -f "$d/spectra.npz" ] && continue
    # Wait for a free GPU.
    while true; do
      for g in "${GL[@]}"; do
        p=${BUSY[$g]:-}
        if [ -z "$p" ] || ! kill -0 $p 2>/dev/null; then FREE=$g; break 2; fi
      done
      sleep 20
    done
    CUDA_VISIBLE_DEVICES=$FREE XLA_PYTHON_CLIENT_PREALLOCATE=false \
      python -m gust3ar.spectra --rollout $d --n_traj $NT > $d.spectra.log 2>&1 &
    BUSY[$FREE]=$!
    echo "  $(date -u +%T) $(basename $d) on GPU $FREE"
  done
done
wait
echo "$(date -u +%FT%TZ) spectra done"
