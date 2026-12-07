#!/bin/bash
# Evaluate one trained AR run on the GPUs in $GPUS (nothing else may be on them):
# temperature sweep (rollouts + scores), GUST's calibration read, the rollout at T*,
# figures, teacher-forced temperature, val CE on all pairs.
#   GPUS=4,5 bash scripts/runs/ar_eval.sh v9nsp_cos_s31
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
GPUS=${GPUS:-0,1,2,3}
IFS=, read -ra GL <<< "$GPUS"
ROLL=$(IFS=,; n=${#GL[@]}; [ $n -ge 4 ] && n=4; [ $n -eq 3 ] && n=2; echo "${GL[*]:0:$n}")
g() { echo ${GL[$(( $1 % ${#GL[@]} ))]}; }
RUN=$1
D=$G/ar/$RUN/tsweep_h360_n128
GPUS=$GPUS bash $G/code/scripts/runs/ar_tsweep.sh $RUN 360 128
CUDA_VISIBLE_DEVICES="" python -m gust3ar.calibrate --sweep $D
CUDA_VISIBLE_DEVICES="" python -m gust3ar.calibrate --sweep $D --steps 250 --traj 1 | tail -1
TS=$(python3 -c "import json;t=json.load(open('$D/calib_s360_n128.json'))['T_star_all'];print('' if t is None else round(t,2))")
if [ -n "$TS" ]; then
  O=$G/ar/$RUN/deploy_T$TS
  [ -f $O/tokens.npy ] || CUDA_VISIBLE_DEVICES=$ROLL python -m gust3ar.rollout --ckpt $G/ar/$RUN/final \
    --tokens $G/tokens/v9_fsq4375_pass010 --start_frame 508440 --n_steps 360 --n_traj 128 \
    --temperature $TS --out $O > $O.rollout.log 2>&1
  [ -f $O/metrics.json ] || CUDA_VISIBLE_DEVICES=$(g 0) python -m gust3ar.score --rollout $O > $O.score.log 2>&1 &
fi
[ -f $G/ar/$RUN/tf_calib.json ] || CUDA_VISIBLE_DEVICES=$(g 1) python -m gust3ar.tf_calib --ckpt $G/ar/$RUN/final \
  --out $G/ar/$RUN/tf_calib.json > $G/ar/$RUN/tf_calib.log 2>&1 &
[ -s $G/ar/$RUN/val_ce_all.json ] || CUDA_VISIBLE_DEVICES=$(g 2) python -m gust3ar.val_ce --ckpt $G/ar/$RUN/final \
  2>/dev/null | tail -1 > $G/ar/$RUN/val_ce_all.json &
wait
CUDA_VISIBLE_DEVICES="" python -m gust3ar.plot_sweep --sweep $D --title "$RUN"
echo "T* = $TS"; [ -n "$TS" ] && tail -1 $G/ar/$RUN/deploy_T$TS.score.log
tail -2 $G/ar/$RUN/tf_calib.log
GPUS=$GPUS bash $G/code/scripts/runs/ar_ceiling.sh $RUN
echo "eval $RUN done"
