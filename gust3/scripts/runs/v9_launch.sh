#!/bin/bash
# v9: single-id tokenizer for the GUST-style AR scaling test. Plain FSQ (7,5,5,5,5) = 4,375
# codes, one id per position (GUST uses one 4,096-entry VQ codebook). Otherwise the v8
# recipe as finally used: decoder head 256/128 + 2 windowed blocks at 128x256, ladder convs
# blended 50/50 with identity, cosine over 10 passes; batch 64 on GPUs 0-3 (16 per GPU as in v8: 24 per GPU ran GPU 0 out of memory);
# random-truncation loss until step 72,000 (90.6% of the cosine, as v8 48,000 of 52,962), then truncation off and per-channel loss scaling
# to the end of the same cosine (the v8_ablate_chanweight branch). Then validation.
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
M='{"fsq_levels":[7,5,5,5,5],"dec_head":[256,128],"dec_depth3":2,"dec_heads3":8,"ladder_blend":0.5}'
A=$G/runs/v9_B_fsq4375
B=$G/runs/v9_B_fsq4375_final
cd $G/runs
echo "stage 1 start $(date +%T)"
python -m gust3tok.train --run_dir $A --quantizer fsq --ladder B --model_json "$M" \
  --batch_size 64 --lr 1e-4 --seed 0 --schedule cosine --max_passes 10 --max_steps 72000 \
  --checkpoint_passes 5,10 --save_steps 72000 --trunc_mode random --ladder_weight 1.0 \
  --save_every 2000 --keep_ckpts 2 --wandb --wandb_group v9_single_id --wandb_id v9_s1_b64 \
  --wandb_name "v9 · B · fsq 4375 (single id) · stage 1" \
  --wandb_notes "Single-id tokenizer for the GUST-style AR scaling test: plain FSQ (7,5,5,5,5) = 4,375 codes per position. v8 recipe; random-truncation loss until step 72,000 (same 90.6% point as v8)." \
  > $A.log 2>&1 < /dev/null
echo "stage 1 exited with $? at $(date +%T)"
[ -e $A/step_0072000_kept/training_state.json ] || { echo "no step-72,000 checkpoint; stopping"; exit 1; }
python -m gust3tok.train --run_dir $B --init_from $A/step_0072000_kept \
  --batch_size 64 --lr 1e-4 --warmup 1000 --schedule cosine --max_passes 10 \
  --checkpoint_passes 10 --trunc_mode off --channel_weighting --ladder_weight 1.0 \
  --save_every 2000 --keep_ckpts 2 --val_every 0 --wandb --wandb_group v9_single_id --wandb_id v9_s2_b64 \
  --wandb_name "v9 · B · fsq 4375 (single id) · stage 2" \
  --wandb_notes "From stage 1 step 72,000 to the end of the same cosine: truncation loss off, per-channel loss scaling on." \
  > $B.log 2>&1 < /dev/null
echo "stage 2 exited with $? at $(date +%T)"
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m gust3tok.evaluate --ckpt $B/pass_010 --out $B/eval_pass_010 \
  --split val --every 6 --batch 16 > $B.eval.log 2>&1 < /dev/null
echo "evaluation exited with $? at $(date +%T)"
echo "ALL DONE"
