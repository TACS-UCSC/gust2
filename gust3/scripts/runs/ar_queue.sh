#!/bin/bash
# Train and evaluate AR sizes one after another on GPUs 0-3.
#   nohup bash scripts/runs/ar_queue.sh 160 40 cos s31 s48 s73 s113 s139 > $G/ar/queue_cos.log 2>&1 &
set -uo pipefail
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
B=$1; E=$2; TAG=$3; shift 3
for SZ in "$@"; do
  RUN=v9nsp_${TAG}_$SZ
  echo "$(date -u +%FT%TZ) train $RUN"
  FG=1 bash $G/code/scripts/runs/ar_launch.sh $SZ $B $E $TAG &
  LP=$!
  # Watchdog: a rank that fails an allocation leaves the others hanging in a collective,
  # so kill the run if its log stops changing for 20 minutes.
  while kill -0 $LP 2>/dev/null; do
    sleep 60
    age=$(( $(date +%s) - $(stat -c %Y $G/ar/$RUN.log 2>/dev/null || date +%s) ))
    if [ $age -gt 1200 ]; then
      echo "$(date -u +%FT%TZ) $RUN log idle ${age}s: killing"
      pkill -P $LP; kill $(ps -eo pid,args | grep "checkpoint_dir $G/ar/$RUN " | grep -v grep | awk '{print $1}') 2>/dev/null
    fi
  done
  if ! grep -q "Training complete" $G/ar/$RUN.log; then echo "$RUN failed"; exit 1; fi
  echo "$(date -u +%FT%TZ) eval $RUN"
  bash $G/code/scripts/runs/ar_eval.sh $RUN > $G/ar/$RUN.eval.log 2>&1
  tail -14 $G/ar/$RUN.eval.log
done
echo "$(date -u +%FT%TZ) queue done"
