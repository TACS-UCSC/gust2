#!/bin/bash
set -e
G=/opt/dlami/nvme/gust3; S=$G/era5_1h_512x256.zarr; O=$G/frames_v1
cd $G
echo "start $(date -u +%FT%TZ)"
[ -f $O/stats.json ] || nice -n 5 venv/bin/python scripts/repack_frames.py stats --src $S --out $O --procs 96
nice -n 5 venv/bin/python scripts/repack_frames.py pack --src $S --out $O --procs 96
venv/bin/python scripts/repack_frames.py verify --out $O
echo "done $(date -u +%FT%TZ)"
