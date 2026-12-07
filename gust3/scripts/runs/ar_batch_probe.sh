#!/bin/bash
# XLA memory analysis of one compiled train step per batch (no step is run).
#   bash scripts/runs/ar_batch_probe.sh s139 128 192 256
source /opt/dlami/nvme/gust3/code/scripts/node_env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
case "$1" in
  s31)  L=4; D=576;  H=9  ;;
  s48)  L=6; D=640;  H=10 ;;
  s73)  L=7; D=768;  H=12 ;;
  s113) L=6; D=1024; H=16 ;;
  s139) L=8; D=1024; H=8  ;;
esac
SZ=$1; shift
for B in "$@"; do
  python -m gust3ar.train --tokens $G/tokens/v9_fsq4375_pass010 --n_layer $L --n_embd $D --n_head $H \
    --batch_size $B --epochs 40 --checkpoint_dir $G/ar/checks/probe_$SZ --no_wandb --mem_probe 2>&1 \
    | grep -E "MEMPROBE|RESOURCE|Error" | sed "s/^/$SZ /"
done
