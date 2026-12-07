#!/bin/bash
# Wait for v7 Phaedra's pass_020 checkpoint, stop the main run, then run the cooldown
# branches from pass_010 and pass_020 (each followed by full validation) on GPUs 0-3.
# GPUs 4-7 are not used.
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
D=$G/runs/v7_B_phaedra
echo "waiting for pass_020 $(date +%T)"
while [ ! -e $D/pass_020/training_state.json ]; do sleep 20; done
echo "pass_020 saved $(date +%T)"
for p in $(ps -eo pid,args | grep "[p]ython -m gust3tok.train --run_dir $D --quantizer" | awk '{print $1}'); do
  kill $p
done
echo "main run stopped $(date +%T)"
while nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1<=3 && $2>1024' | grep -q .; do
  sleep 10
done
echo "GPUs 0-3 free $(date +%T)"
for P in pass_010 pass_020; do
  echo "cooldown $P start $(date +%T)"
  CUDA_VISIBLE_DEVICES=0,1,2,3 python -m gust3tok.train --run_dir $D --cooldown_from $D/$P \
    --batch_size 96 --wandb --wandb_group v7_ladder --wandb_name "v7 · B · phaedra" \
    > $G/runs/v7_B_phaedra.cooldown_$P.log 2>&1 < /dev/null
  echo "cooldown $P exited with $? at $(date +%T)"
done
echo "ALL DONE $(date +%T)"
