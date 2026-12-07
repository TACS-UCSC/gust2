#!/bin/bash
# 90-day (360-step) rollouts of the LUCIE supplement models through their own CLI
# (lucie_figures.py rollout --score; bf16 autocast, seed 0, as their published runs), at four
# 00Z start dates of the val year and a temperature set per model: a sweep, their paper read T*
# and the ceiling read T* (scripts/lucie/ceiling_lucie.py, seed 42 probe from start 0).
# STEPS=1460 for one year (start dates past 0 then run beyond the val year in model time only;
# score90.py wraps their floor around the val year).
#   [STEPS=360] [SWEEP="..."] bash scripts/lucie/run90.sh <scratch dir with lucvenv, tacs/> <out dir>
set -uo pipefail
S=$1; OUT=$2; STEPS=${STEPS:-360}
L=$S/tacs/lucie_share; I=$L/lucie_figs/inputs
declare -A PAPER=([r1_s6]=0.982 [r3_s0]=0.87 [r6_s0]=0.983)
declare -A CEIL=([r1_s6]=0.831 [r3_s0]=0.806 [r6_s0]=0.79)
SWEEP=${SWEEP:-"0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.4"}
cd $L
for m in r1_s6 r3_s0 r6_s0; do
  ck=$(ls $I/ckpts/sc_${m}_*.pt)
  for s in 0 360 720 1080; do
    d=$OUT/$m/S$s; mkdir -p $d
    for T in $SWEEP ${PAPER[$m]} ${CEIL[$m]}; do
      [ -f $d/T$T.score.json ] && continue
      $S/lucvenv/bin/python lucie_tokens/scripts/lucie_figures.py rollout --dynamics $ck \
        --tokenizer $I/tokenizer_y1_12x24_best.pt --token-file $I/val_source.h5 --refs $I/refs \
        --members 128 --steps $STEPS --start $s --temperature $T --score --out $d/T$T.npz \
        > $d/T$T.log 2>&1
      echo "$(date +%T) $m S$s T$T $(tail -1 $d/T$T.log | cut -c1-90)"
    done
  done
done
echo "run90 done"
