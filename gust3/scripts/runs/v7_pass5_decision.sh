#!/bin/bash
# At pass 5: if FSQ is behind Phaedra, stop FSQ and start Phaedra's cooldown branch
# (with its full validation evaluation) on GPUs 4-7. Phaedra's main run keeps going.
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
D=$G/runs
echo "waiting for both pass_005 checkpoints $(date +%T)"
while [ ! -e $D/v7_B_phaedra/pass_005/training_state.json ] || [ ! -e $D/v7_B_fsq/pass_005/training_state.json ]; do
  sleep 20
done
echo "both pass_005 saved $(date +%T)"
python $G/tmp/pass5_compare.py > $D/pass5_compare.txt
cat $D/pass5_compare.txt
if grep -q "^FSQ_BEHIND" $D/pass5_compare.txt; then
  for p in $(ps -eo pid,args | grep "[p]ython -m gust3tok.train --run_dir $D/v7_B_fsq " | awk '{print $1}'); do
    kill $p
  done
  echo "stopped FSQ $(date +%T)"
  # wait until GPUs 4-7 have released their memory
  while nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1>=4 && $2>1024' | grep -q .; do
    sleep 10
  done
  echo "GPUs 4-7 free $(date +%T); starting Phaedra cooldown from pass_005"
  CUDA_VISIBLE_DEVICES=4,5,6,7 python -m gust3tok.train --run_dir $D/v7_B_phaedra \
    --cooldown_from $D/v7_B_phaedra/pass_005 --batch_size 96 \
    --wandb --wandb_group v7_ladder --wandb_name "v7 · B · phaedra" \
    > $D/v7_B_phaedra.cooldown_pass_005.log 2>&1 < /dev/null
  echo "cooldown + evaluation exited with $? at $(date +%T)"
else
  echo "FSQ not behind: nothing changed $(date +%T)"
fi
