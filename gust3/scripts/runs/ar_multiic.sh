#!/bin/bash
# Start-date error bars for one trained AR run: N trajectories from each of several
# 2017 start dates at each temperature, rolled out and scored on the GPUs in $GPUS.
#   GPUS=4,5 bash scripts/runs/ar_multiic.sh v9nsp_cos_s31 [n_traj] [temps...]
# Start frames (hours since 1959-01-01): 2017-01-01, 04-01, 07-01, 10-01, 00 UTC.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
GPUS=${GPUS:-4,5}
IFS=, read -ra GL <<< "$GPUS"
ROLL=$(IFS=,; n=${#GL[@]}; [ $n -ge 4 ] && n=4; [ $n -eq 3 ] && n=2; echo "${GL[*]:0:$n}")
RUN=$1; NT=${2:-32}; shift 2 || true
TEMPS=${@:-"0.5 0.8 1.0 1.2 1.5 2.0 2.5 3.0"}
STARTS="508440 510600 512784 514992"
OUT=$G/ar/$RUN/mic_h360_n$NT
mkdir -p $OUT
for S in $STARTS; do for T in $TEMPS; do
  O=$OUT/S$S/T$T
  [ -f $O/tokens.npy ] && continue
  mkdir -p $OUT/S$S
  CUDA_VISIBLE_DEVICES=$ROLL python -m gust3ar.rollout --ckpt $G/ar/$RUN/final --tokens $G/tokens/v9_fsq4375_pass010 \
    --start_frame $S --n_steps 360 --n_traj $NT --temperature $T --out $O > $O.rollout.log 2>&1
done; done
i=0
for S in $STARTS; do for T in $TEMPS; do
  O=$OUT/S$S/T$T
  [ -f $O/metrics.json ] && continue
  CUDA_VISIBLE_DEVICES=${GL[$i]} python -m gust3ar.score --rollout $O > $O.score.log 2>&1 &
  i=$(( i + 1 ))
  if [ $i -ge ${#GL[@]} ]; then wait; i=0; fi
done; done
wait
echo "multiic $RUN done: $(ls $OUT/S*/T*/metrics.json | wc -l) scored"
