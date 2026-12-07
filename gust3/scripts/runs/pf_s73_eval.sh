#!/bin/bash
# Evaluate the pushforward fine-tune's checkpoints as they appear: each <step> becomes the run
# v9nsp_cos_s73_pf<step> (final -> ../v9nsp_cos_s73_pf/step_<step>), then ar_year_full.sh on GPUs 4,5
# at T 1.2 and 1.0 (one-year rollout, tendency trace, score, Q1/Q2 spectra).
set -uo pipefail
G=/opt/dlami/nvme/gust3
for S in ${CKPTS:-1000 2000 3000}; do
  until [ -f $G/ar/v9nsp_cos_s73_pf/step_$S/training_state.json ]; do sleep 60; done
  R=$G/ar/v9nsp_cos_s73_pf$S; mkdir -p $R
  ln -sfn ../v9nsp_cos_s73_pf/step_$S $R/final
  cp $G/ar/v9nsp_cos_s73/config.json $R/config.json
  echo "$(date -u +%T) eval step $S"
  GPUS=4,5 bash $G/code/scripts/runs/ar_year_full.sh v9nsp_cos_s73_pf$S:1.2 v9nsp_cos_s73_pf$S:1.0
done
echo "$(date -u +%FT%TZ) pf eval done"
