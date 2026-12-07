#!/bin/bash
# Extra evaluation on GPUs 4-5 (free, 2026-11-20), alongside the main queue on 0-3:
# start-date error bars for each size once its training is complete.
#   nohup bash scripts/runs/ar_evalq_45.sh s31 s48 s73 s113 s139 > $G/ar/evalq_45.log 2>&1 &
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
for SZ in "$@"; do
  RUN=v9nsp_cos_$SZ
  until grep -q "Training complete" $G/ar/$RUN.log 2>/dev/null && [ -f $G/ar/$RUN/final/model.eqx ]; do sleep 120; done
  echo "$(date -u +%FT%TZ) multiic $RUN"
  GPUS=4,5 bash $G/code/scripts/runs/ar_multiic.sh $RUN 32
done
echo "$(date -u +%FT%TZ) evalq_45 done"
