#!/bin/bash
# Ceiling read for one AR run, then the calibrated rollout at the exact T*
# (128 trajectories x 360 steps from 2017-01-01), scored.
#   GPUS=4,5 bash scripts/runs/ar_ceiling.sh v9nsp_cos_s31
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
GPUS=${GPUS:-4,5}
IFS=, read -ra GL <<< "$GPUS"
ROLL=$(IFS=,; n=${#GL[@]}; [ $n -ge 4 ] && n=4; [ $n -eq 3 ] && n=2; echo "${GL[*]:0:$n}")
RUN=$1
C=$G/ar/$RUN/ceiling.json
[ -f $C ] || CUDA_VISIBLE_DEVICES=${GL[0]} python -m gust3ar.ceiling --ckpt $G/ar/$RUN/final --out $C > $G/ar/$RUN/ceiling.log 2>&1
TS=$(python3 -c "import json;t=json.load(open('$C'))['T_star'];print('' if t is None else round(t,3))")
[ -z "$TS" ] && { echo "$RUN: no sign change"; tail -5 $G/ar/$RUN/ceiling.log; exit 1; }
O=$G/ar/$RUN/ceiling_T$TS
[ -f $O/tokens.npy ] || CUDA_VISIBLE_DEVICES=$ROLL python -m gust3ar.rollout --ckpt $G/ar/$RUN/final \
  --tokens $G/tokens/v9_fsq4375_pass010 --start_frame 508440 --n_steps 360 --n_traj 128 \
  --temperature $TS --out $O > $O.rollout.log 2>&1
[ -f $O/metrics.json ] || CUDA_VISIBLE_DEVICES=${GL[0]} python -m gust3ar.score --rollout $O > $O.score.log 2>&1
grep -E "^T=" $G/ar/$RUN/ceiling.log; tail -1 $G/ar/$RUN/ceiling.log
echo "$RUN ceiling T* = $TS: $(tail -1 $O.score.log)"
