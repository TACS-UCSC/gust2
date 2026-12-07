#!/bin/bash
# Train AR sizes one after another on GPUs 0-3 (no evaluation; see ar_evalq.sh).
# Writes $G/ar/train_queue_<tag>.done when finished.
#   nohup bash scripts/runs/ar_train_queue.sh 160 40 cos s113 s139 > $G/ar/train_queue_cos.log 2>&1 &
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
B=$1; E=$2; TAG=$3; shift 3
rm -f $G/ar/train_queue_$TAG.done
for SZ in "$@"; do
  RUN=v9nsp_${TAG}_$SZ
  echo "$(date -u +%FT%TZ) train $RUN"
  GPUS=0,1,2,3 FG=1 bash $G/code/scripts/runs/ar_launch.sh $SZ $B $E $TAG &
  LP=$!
  # Watchdog: a rank that fails an allocation leaves the others hanging in a collective.
  while kill -0 $LP 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y $G/ar/$RUN.log 2>/dev/null || date +%s) ))
    if [ $age -gt 1200 ]; then
      echo "$(date -u +%FT%TZ) $RUN log idle ${age}s: killing"
      kill $(ps -eo pid,args | grep "checkpoint_dir $G/ar/$RUN " | grep -v grep | awk '{print $1}') 2>/dev/null
    fi
  done
  grep -q "Training complete" $G/ar/$RUN.log || { echo "$RUN failed"; exit 1; }
  echo "$(date -u +%FT%TZ) trained $RUN: $(grep 'val CE (final' $G/ar/$RUN.log | grep -o 'per token [0-9.]*')"
done
touch $G/ar/train_queue_$TAG.done
echo "$(date -u +%FT%TZ) train queue done"
