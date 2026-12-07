#!/bin/bash
# Temperature sweep of rollouts for one trained AR run, then scoring.
#   GPUS=4,5 bash scripts/runs/ar_tsweep.sh v9nsp_cos_s31 [steps] [n_traj] [temps...]
# Rollouts use up to 4 of $GPUS (n_traj must divide); scoring cycles one rollout per GPU.
# Start: 2017-01-01 00 UTC (frame 508440), the first validation frame.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
GPUS=${GPUS:-0,1,2,3}
IFS=, read -ra GL <<< "$GPUS"
ROLL=$(IFS=,; n=${#GL[@]}; [ $n -ge 4 ] && n=4; [ $n -eq 3 ] && n=2; echo "${GL[*]:0:$n}")
RUN=$1; STEPS=${2:-360}; NT=${3:-128}; shift 3 || true
TEMPS=${@:-"0.5 0.8 1.0 1.2 1.5 2.0 2.5 3.0"}
CK=$G/ar/$RUN/final
OUT=$G/ar/$RUN/tsweep_h${STEPS}_n${NT}
mkdir -p $OUT
for T in $TEMPS; do
  [ -f $OUT/T$T/tokens.npy ] && continue
  CUDA_VISIBLE_DEVICES=$ROLL python -m gust3ar.rollout --ckpt $CK --tokens $G/tokens/v9_fsq4375_pass010 \
    --start_frame 508440 --n_steps $STEPS --n_traj $NT --temperature $T --out $OUT/T$T > $OUT/T$T.rollout.log 2>&1
  tail -1 $OUT/T$T.rollout.log
done
i=0
for T in $TEMPS; do
  [ -f $OUT/T$T/metrics.json ] && continue
  CUDA_VISIBLE_DEVICES=${GL[$i]} python -m gust3ar.score --rollout $OUT/T$T > $OUT/T$T.score.log 2>&1 &
  i=$(( i + 1 ))
  if [ $i -ge ${#GL[@]} ]; then wait; i=0; fi
done
wait
for T in $TEMPS; do tail -1 $OUT/T$T.score.log; done
