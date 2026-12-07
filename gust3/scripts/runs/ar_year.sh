#!/bin/bash
# One-year (1460 x 6 h) rollouts from 2017-01-01 00 UTC (frame 508440) for trained AR runs,
# each job on one GPU of $GPUS: rollout (NT trajectories), score (gust3ar.score: KE, EMD vs
# floor and truth), latitude/tendency spectra (gust3ar.spectra, NS trajectories).
# Jobs are "<run>:<T>"; skips finished stages.
#   GPUS=0,1,2,3,4,5 NT=32 NS=8 bash scripts/runs/ar_year.sh v9nsp_cos_s31:1.0 v9nsp_cos_s31:0.968 ...
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
GPUS=${GPUS:-0,1,2,3,4,5}
NT=${NT:-32}; NS=${NS:-8}; STEPS=1460
IFS=, read -ra GL <<< "$GPUS"
declare -A BUSY

job() {
  local run=$1 T=$2 O=$G/ar/$1/year_h${STEPS}_n${NT}/T$2
  mkdir -p $(dirname $O)
  [ -f $O/tokens.npy ] || python -m gust3ar.rollout --ckpt $G/ar/$run/final --tokens $G/tokens/v9_fsq4375_pass010 \
    --start_frame 508440 --n_steps $STEPS --n_traj $NT --temperature $T --out $O > $O.rollout.log 2>&1
  [ -f $O/metrics.json ] || python -m gust3ar.score --rollout $O \
    --snap_steps 1,90,360,730,1095,1460 > $O.score.log 2>&1
  [ -f $O/spectra.npz ] || python -m gust3ar.spectra --rollout $O --n_traj $NS > $O.spectra.log 2>&1
  echo "$(date -u +%T) $run T$T: $(tail -1 $O.score.log | cut -c1-110)"
}

for arg in "$@"; do
  while true; do
    for g in "${GL[@]}"; do
      p=${BUSY[$g]:-}
      if [ -z "$p" ] || ! kill -0 $p 2>/dev/null; then FREE=$g; break 2; fi
    done
    sleep 20
  done
  echo "$(date -u +%T) start ${arg} on GPU $FREE"
  CUDA_VISIBLE_DEVICES=$FREE job ${arg%%:*} ${arg##*:} &
  BUSY[$FREE]=$!
done
wait
echo "$(date -u +%FT%TZ) year done"
