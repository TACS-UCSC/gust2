#!/bin/bash
# Ablation: v8 from its kept step-48,000 checkpoint (~9.1 passes) to the end of the same
# cosine (step 52,962), with the random-truncation loss OFF and per-channel loss scaling ON.
# Then the same validation as v8.
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
R=$G/runs/v8_B_phaedra16
O=$G/runs/v8_ablate_chanweight
echo "start $(date +%T)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python -m gust3tok.train --run_dir $O \
  --init_from $R/step_0048000_kept --batch_size 96 --lr 1e-4 --warmup 1000 \
  --schedule cosine --max_passes 10 --checkpoint_passes 10 \
  --trunc_mode off --channel_weighting --ladder_weight 1.0 --save_every 2000 --keep_ckpts 2 --val_every 0 \
  --wandb --wandb_group v8_wide --wandb_name "v8 · ablation: truncation off + channel weighting from step 48k" \
  --wandb_notes "v8 continued from its step-48,000 checkpoint to the end of the same cosine with the random-truncation loss off and per-channel loss scaling on." \
  > $O.log 2>&1 < /dev/null
echo "training exited with $? at $(date +%T)"
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m gust3tok.evaluate --ckpt $O/pass_010 --out $O/eval_pass_010 \
  --split val --every 6 --batch 16 > $O.eval.log 2>&1 < /dev/null
echo "evaluation exited with $? at $(date +%T)"
echo "ALL DONE"
