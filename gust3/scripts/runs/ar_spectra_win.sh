#!/bin/bash
# Windowed latitude/tendency spectra (gust3ar.spectra --window) of the one-year rollouts, one job
# per GPU of $GPUS. Windows default to the first two quarters.
#   GPUS=0,1,2,3,4,5 NT=16 WINDOWS="0:365 365:730" bash scripts/runs/ar_spectra_win.sh v9nsp_cos_s31 ...
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
GPUS=${GPUS:-0,1,2,3,4,5}; NT=${NT:-16}; WINDOWS=${WINDOWS:-"0:365 365:730"}
IFS=, read -ra GL <<< "$GPUS"
declare -A BUSY
for RUN in "$@"; do
  for d in $G/ar/$RUN/year_h1460_n32/T*/; do
    for W in $WINDOWS; do
      f=$d/spectra_${W/:/_}.npz
      [ -f $f ] && continue
      while true; do
        for g in "${GL[@]}"; do
          p=${BUSY[$g]:-}
          if [ -z "$p" ] || ! kill -0 $p 2>/dev/null; then FREE=$g; break 2; fi
        done
        sleep 20
      done
      CUDA_VISIBLE_DEVICES=$FREE XLA_PYTHON_CLIENT_PREALLOCATE=false \
        python -m gust3ar.spectra --rollout $d --n_traj $NT --window $W > ${d%/}.spectra_${W/:/_}.log 2>&1 &
      BUSY[$FREE]=$!
      echo "$(date -u +%T) $RUN $(basename $d) $W on GPU $FREE"
    done
  done
done
wait
echo "$(date -u +%FT%TZ) spectra_win done"
