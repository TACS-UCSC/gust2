#!/usr/bin/env python3
"""Full-precision ground truth for evaluation.

Writes the validation and test years as float32 in physical units, in the same
layout and channel order as the training shards from repack_frames.py:

  blocks/%05d.npy   (48, 36, 256, 512) float32 = (time, channel, latitude, longitude)

Values are the source float32 values, copied without any arithmetic. The one
derived channel is precipitation: tp6h = 6-hour sum in metres (not log-transformed).

  pack  --src ZARR --out DIR [--procs N]
  check --src ZARR --out DIR --blocks a,b
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import repack_frames as R
from multiprocessing import Pool

FIRST_BLOCK = R.SPLIT["val"][0] // R.BLK            # 10592: holds the last 24 h of 2016 and the first 24 h of 2017
BYTES = R.BLK * R.NC * R.NLAT * R.NLON * 4 + 128
NAMES = [("tp6h" if n == "tp6h_log" else n) for _, _, n in R.CHANNELS]
UNITS = ["m s-1"] * 16 + ["K"] * 8 + ["m2 s-2"] * 8 + ["K", "Pa", "m (6-hour sum)", "kg m-2"]


def p6_metres(src, b):
    cur = np.maximum(R.field(src, "total_precipitation", None, b), 0).astype(np.float64)
    prev = np.maximum(R.field(src, "total_precipitation", None, b - 1)[-5:], 0).astype(np.float64)
    cs = np.cumsum(np.concatenate([prev, cur], axis=0), axis=0)
    s6 = cs[5:] - np.concatenate([np.zeros((1, R.NLAT, R.NLON)), cs[:-6]], axis=0)[: R.BLK]
    return np.maximum(s6, 0).astype(np.float32)


def _one(a):
    src, out, b = a
    dst = os.path.join(out, "blocks", "%05d.npy" % b)
    if os.path.exists(dst) and os.path.getsize(dst) == BYTES:
        return b, True
    x = np.empty((R.BLK, R.NC, R.NLAT, R.NLON), dtype=np.float32)
    for c, (var, li, name) in enumerate(R.CHANNELS):
        x[:, c] = p6_metres(src, b) if c == R.TP_C else R.field(src, var, li, b)
    assert np.isfinite(x).all(), b
    tmp = dst + ".tmp%d" % os.getpid()
    with open(tmp, "wb") as f:
        np.save(f, x)
    assert os.path.getsize(tmp) == BYTES
    os.replace(tmp, dst)
    return b, False


def pack(src, out, procs):
    os.makedirs(os.path.join(out, "blocks"), exist_ok=True)
    meta = {"purpose": "full-precision ground truth for evaluation (validation and test years)",
            "array": "(48, 36, 256, 512) float32 = (time, channel, latitude, longitude), physical units",
            "shard": "blocks/%05d.npy, block b holds frames b*48 .. b*48+47 (same numbering as the training shards)",
            "first_block": FIRST_BLOCK, "last_block": R.NBLK - 1,
            "frame_index": "hours since 1959-01-01T00 UTC", "split_frames": R.SPLIT,
            "channels": NAMES, "units": UNITS,
            "precipitation": "tp6h = sum of hourly total_precipitation (negatives clipped to 0) over the 6 hours "
                             "ending at the frame time, metres; not log-transformed",
            "note": "all other channels are the source float32 values, bit for bit"}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    blocks = list(range(FIRST_BLOCK, R.NBLK))
    t0 = time.time()
    with Pool(procs) as p:
        for i, _ in enumerate(p.imap_unordered(_one, [(src, out, b) for b in blocks], chunksize=2)):
            if (i + 1) % 200 == 0:
                print("raw %d/%d, %.0f s" % (i + 1, len(blocks), time.time() - t0), flush=True)
    files = glob.glob(os.path.join(out, "blocks", "*.npy"))
    ok = sum(os.path.getsize(f) == BYTES for f in files)
    print("raw shards %d of %d correct size, %.3f TB, %.0f s" % (ok, len(blocks), ok * BYTES / 1e12, time.time() - t0))


def check(src, out, blocks):
    for b in blocks:
        z = np.load(os.path.join(out, "blocks", "%05d.npy" % b), mmap_mode="r")
        assert z.shape == (R.BLK, R.NC, R.NLAT, R.NLON) and z.dtype == np.float32
        same = all(np.array_equal(np.asarray(z[:, c]), R.field(src, var, li, b))
                   for c, (var, li, name) in enumerate(R.CHANNELS) if c != R.TP_C)
        lg = np.log1p(np.asarray(z[:, R.TP_C], dtype=np.float64) / R.TP_EPS)
        d = float(np.abs(lg - R.precip6(src, b)).max())
        print("block %d: 35 source channels bit-identical: %s | precipitation agrees with the training transform to %.1e"
              % (b, same, d))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "check"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="")
    ap.add_argument("--procs", type=int, default=48)
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.src, a.out, a.procs)
    else:
        check(a.src, a.out, [int(s) for s in a.blocks.split(",") if s])
