#!/bin/bash
# Evaluation queue: items run one after another, each on GPUs 4,5 while the training
# queue holds 0-3, and on 0-5 once $G/ar/train_queue_cos.done exists.
#   item "eval:<size>"  ar_eval.sh (Jan sweep, calibration, T* rollout, teacher-forced T, val CE)
#   item "mic:<size>"   ar_multiic.sh (4 start dates x 32 trajectories x 8 temperatures)
# Waits for a size's training to finish before its items.
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
for IT in "$@"; do
  K=${IT%%:*}; SZ=${IT#*:}; RUN=v9nsp_cos_$SZ
  until grep -q "Training complete" $G/ar/$RUN.log 2>/dev/null && [ -f $G/ar/$RUN/final/model.eqx ]; do sleep 120; done
  if [ -f $G/ar/train_queue_cos.done ]; then GP=0,1,2,3,4,5; else GP=4,5; fi
  echo "$(date -u +%FT%TZ) $K $RUN on $GP"
  if [ $K = eval ]; then GPUS=$GP bash $G/code/scripts/runs/ar_eval.sh $RUN > $G/ar/$RUN.eval.log 2>&1; tail -14 $G/ar/$RUN.eval.log
  else GPUS=$GP bash $G/code/scripts/runs/ar_multiic.sh $RUN 32; fi
done
echo "$(date -u +%FT%TZ) eval queue done"
