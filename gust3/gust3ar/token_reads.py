"""Short-probe token statistics against training-token targets, on the existing one-year sweeps truncated to a short
horizon: can a turbulence-style read (training tokens + a short free-running probe, nothing decoded) recover the
decoded most-stable T (s31 1.3, s48 1.2, s73 1.4, s113 1.2, s139 1.4)?

Per scale k, pooled over the 32 trajectories and the first H steps:
  H_k     plug-in entropy of the emitted tokens (nats)
  r_k     change rate: fraction of positions whose token differs from the previous step's
Targets from the training tokens: the same two statistics over 120-frame windows (entropy) and consecutive pairs
(change rate), averaged.

    python -m gust3ar.token_reads [--horizons 250,730]   -> $G/ar/token_reads.json
"""
import argparse
import glob
import json

import numpy as np

G = "/opt/dlami/nvme/gust3"
TOK = f"{G}/tokens/v9_fsq4375_pass010"
SIZES = ["s31", "s48", "s73", "s113", "s139"]


def ent(x, V=4375):
    c = np.bincount(x.ravel(), minlength=V).astype(np.float64)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log(p)).sum())


def stats(seq, off, W=None):
    """seq (S, L) one trajectory or a block of frames -> per-scale entropy (pooled) and change rate."""
    H = [ent(seq[:, off[k]:off[k + 1]]) for k in range(len(off) - 1)]
    R = [float((seq[1:, off[k]:off[k + 1]] != seq[:-1, off[k]:off[k + 1]]).mean()) for k in range(len(off) - 1)]
    return np.array(H), np.array(R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="250,730")
    a = ap.parse_args()
    hz = [int(h) for h in a.horizons.split(",")]
    off = json.load(open(f"{TOK}/val/layout.json"))["offsets"]
    tids = np.load(f"{TOK}/train/ids_fsq.npy", mmap_mode="r")
    n = tids.shape[0]
    Ht, Rt = [], []
    for s in range(0, n - 121, 840):                         # 120-frame windows across the training record
        h, r = stats(np.asarray(tids[s:s + 121]).astype(np.int32), off)
        Ht.append(h); Rt.append(r)
    Ht, Rt = np.mean(Ht, 0), np.mean(Rt, 0)
    print("train H_k:", np.round(Ht, 3), "\ntrain r_k:", np.round(Rt, 4), flush=True)
    res = {"train_H": Ht.tolist(), "train_r": Rt.tolist()}
    for s in SIZES:
        for d in sorted(glob.glob(f"{G}/ar/v9nsp_cos_{s}/year_h1460_n32/T*/"), key=lambda p: float(p.rstrip("/").split("/T")[-1])):
            T = float(d.rstrip("/").split("/T")[-1])
            t = np.load(f"{d}/tokens.npy", mmap_mode="r")
            for h in hz:
                blk = np.asarray(t[:, :h + 1]).astype(np.int32)            # (N, h+1, L)
                H = np.array([ent(blk[:, :, off[k]:off[k + 1]]) for k in range(len(off) - 1)])
                R = np.array([float((blk[:, 1:, off[k]:off[k + 1]] != blk[:, :-1, off[k]:off[k + 1]]).mean())
                              for k in range(len(off) - 1)])
                res[f"{s}/T{T:g}/h{h}"] = {"dH": (H - Ht).tolist(), "rratio": (R / Rt).tolist()}
                print(f"{s} T{T:g} h{h}: dH " + " ".join(f"{v:+.2f}" for v in H - Ht) + " | r/r_data "
                      + " ".join(f"{v:.2f}" for v in R / Rt), flush=True)
    json.dump(res, open(f"{G}/ar/token_reads.json", "w"), indent=1)


if __name__ == "__main__":
    main()
