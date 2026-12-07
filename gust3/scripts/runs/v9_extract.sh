#!/bin/bash
# v9 token extraction: smoke test (determinism + decode check), then full extraction at 6 h.
set -u
G=/opt/dlami/nvme/gust3
source $G/code/scripts/node_env.sh
cd $G/code
CK=$G/runs/v9_B_fsq4375_final/pass_010
C=$G/runs/checks
T=$G/tokens/v9_fsq4375_pass010
LO=508440; HI=$((LO + 256*6))
echo "smoke start $(date -u +%T)"
python -m gust3tok.extract --ckpt $CK --out $C/v9tok_g1_b8 --frames $LO,$HI --every 6 --batch 8 --gpus 0 || { echo "SMOKE FAIL g1"; exit 1; }
echo "g1 done $(date -u +%T)"
python -m gust3tok.extract --ckpt $CK --out $C/v9tok_g4_b32 --frames $LO,$HI --every 6 --batch 32 --gpus 0,1,2,3 || { echo "SMOKE FAIL g4"; exit 1; }
echo "g4 done $(date -u +%T)"
python -m gust3tok.extract --compare $C/v9tok_g1_b8 $C/v9tok_g4_b32 || { echo "SMOKE FAIL: ids differ"; exit 1; }
CUDA_VISIBLE_DEVICES=0 python scripts/token_decode_check.py --ckpt $CK --tokens $C/v9tok_g4_b32 --n 128 || { echo "SMOKE FAIL decode"; exit 1; }
echo "SMOKE OK $(date -u +%T)"
for s in val test train; do
  python -m gust3tok.extract --ckpt $CK --out $T/$s --split $s --every 6 --batch 32 --gpus 0,1,2,3 || { echo "EXTRACT FAIL $s"; exit 1; }
  echo "$s done $(date -u +%T)"
done
python - <<PY
import numpy as np, json
for s in ("train","val","test"):
    d="$T/"+s; f=np.load(d+"/frames.npy"); i=np.load(d+"/ids_fsq.npy", mmap_mode="r")
    print(s, len(f), f[0], f[-1], i.shape, i.dtype, int(i.max()), "frames%6", set((f%6).tolist()))
PY
echo "ALL DONE $(date -u +%T)"
