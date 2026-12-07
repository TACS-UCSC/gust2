#!/bin/bash
# Wait for size $1 to finish training, sweep it, and start training size $2 once the
# sweep's rollouts are done (scoring then shares the GPUs with that training).
#   nohup bash scripts/runs/ar_chain.sh s48 s73 > $G/ar/chain_s48_s73.log 2>&1 &
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
CUR=$1; NEXT=${2:-}
L=$G/ar/v9nsp_$CUR.log
until grep -qE "Training complete|Traceback|non-finite" $L; do sleep 60; done
grep -q "Training complete" $L || { echo "v9nsp_$CUR failed"; exit 1; }
D=$G/ar/v9nsp_$CUR/tsweep_h360_n128
bash $G/code/scripts/runs/ar_tsweep.sh v9nsp_$CUR 360 128 > $G/ar/v9nsp_$CUR.tsweep.log 2>&1 &
SW=$!
until [ $(ls $D/T*/tokens.npy 2>/dev/null | wc -l) -ge 8 ] || ! kill -0 $SW 2>/dev/null; do sleep 20; done
[ -n "$NEXT" ] && bash $G/code/scripts/runs/ar_launch.sh $NEXT
wait $SW
CUDA_VISIBLE_DEVICES="" python -m gust3ar.calibrate --sweep $D
CUDA_VISIBLE_DEVICES="" python -m gust3ar.calibrate --sweep $D --steps 250 --traj 1 | tail -1
CUDA_VISIBLE_DEVICES="" python -m gust3ar.plot_sweep --sweep $D --title "v9nsp_$CUR"
CUDA_VISIBLE_DEVICES=3 python -m gust3ar.tf_calib --ckpt $G/ar/v9nsp_$CUR/final --out $G/ar/v9nsp_$CUR/tf_calib.json | tail -7
echo "chain $CUR done"
