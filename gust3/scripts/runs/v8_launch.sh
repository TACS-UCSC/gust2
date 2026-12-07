#!/bin/bash
# v8: 16-channel latent, wider decoder head with high-res attention, blended ladder and
# mixing convs, random-truncation loss, cosine over 10 passes. GPUs 0-5, batch 96.
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
M='{"phaedra_splits":2,"dec_head":[256,128],"dec_depth3":2,"dec_heads3":8,"ladder_blend":0.5}'
cd $G/runs
setsid nohup python -m gust3tok.train --run_dir $G/runs/v8_B_phaedra16 --quantizer phaedra \
  --ladder B --model_json "$M" --batch_size 96 --lr 1e-4 --seed 0 \
  --schedule cosine --max_passes 10 --checkpoint_passes 5,10 \
  --trunc_mode random --ladder_weight 1.0 \
  --save_every 2000 --keep_ckpts 4 --wandb --wandb_group v8_wide \
  --wandb_name "v8 · B · phaedra 16ch" \
  --wandb_notes "16-channel latent (two Phaedra splits), decoder head 256/128 + 2 windowed blocks at 128x256, ladder and mixing convs blended 50/50, random-truncation loss, cosine over 10 passes, batch 96 on 6 GPUs." \
  > $G/runs/v8_B_phaedra16.log 2>&1 < /dev/null &
sleep 3
ps -eo pid,args | grep "[p]ython -m gust3tok.train" | cut -c1-100
date +%T
