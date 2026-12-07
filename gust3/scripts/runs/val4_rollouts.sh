#!/bin/bash
# Held-out check from four seasonal starts (2017-01-01/04-01/07-01/10-01 00 UTC): 32 six-month rollouts at T 1.0
# (rollout.py, fp32, seeds 42..73) per checkpoint and start, one job per GPU of $GPUS.
# Jobs are "<name>=<checkpoint dir>"; outputs $G/ar/val4/<name>/S<start>/.
#   GPUS=0,1,2,3,4,5 bash scripts/runs/val4_rollouts.sh s139_base=$G/ar/v9nsp_cos_s139/final ...
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
cd $G/code
GPUS=${GPUS:-0,1,2,3,4,5}; IFS=, read -ra GL <<< "$GPUS"
declare -A BUSY
for job in "$@"; do
  NAME=${job%%=*}; CK=${job#*=}
  for S in 508440 510600 512784 514992; do
    O=$G/ar/val4/$NAME/S$S; [ -f $O/tokens.npy ] && continue; mkdir -p $(dirname $O)
    while true; do
      for g in "${GL[@]}"; do p=${BUSY[$g]:-}; if [ -z "$p" ] || ! kill -0 $p 2>/dev/null; then FREE=$g; break 2; fi; done
      sleep 10
    done
    CUDA_VISIBLE_DEVICES=$FREE python -m gust3ar.rollout --ckpt $CK --tokens $G/tokens/v9_fsq4375_pass010 \
      --start_frame $S --n_steps 730 --n_traj 32 --temperature 1.0 --out $O > $O.log 2>&1 &
    BUSY[$FREE]=$!
    echo "$(date -u +%T) $NAME S$S on GPU $FREE"
  done
done
wait
echo "val4 rollouts done"
