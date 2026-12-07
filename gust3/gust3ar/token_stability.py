"""Token-only stability read on the one-year sweeps: does the ranked fine-tune's blow-up filter, applied to the
emitted tokens alone, pick the same temperature as the decoded jumpy-regime count?

Filter: a trajectory is flagged when any trailing 30-day window (120 steps, every 10 steps) has its fine-scale
(scales 3-5) entropy, averaged over those scales, more than 0.8 nats below the target. Two targets:
  truth  the tokenized ERA5 of the same dates (as in gust3ar.val4_survival; needs the period's data tokens)
  train  the mean 120-frame windowed entropy of the training tokens (stationary, no data from the period)
Decoded reference: energy_trace.npz (16 trajectories, the first 16 of the rollout): ever a 30-day window with
column-KE tendency energy > 2x the floor's year mean.

    python -m gust3ar.token_stability   -> $G/ar/token_stability.json
"""
import glob
import json

import numpy as np

from .ranked_ft import FINE, win_ent

G = "/opt/dlami/nvme/gust3"
TOK = f"{G}/tokens/v9_fsq4375_pass010"
SIZES = ["s31", "s48", "s73", "s113", "s139"]
W, STRIDE, THR = 120, 10, -0.8
HORIZONS = {"3mo": 365, "6mo": 730, "12mo": 1459}


def main():
    off = json.load(open(f"{TOK}/val/layout.json"))["offsets"]
    vfr = np.load(f"{TOK}/val/frames.npy"); vids = np.load(f"{TOK}/val/ids_fsq.npy", mmap_mode="r")
    tids = np.load(f"{TOK}/train/ids_fsq.npy", mmap_mode="r")
    # train target: non-overlapping 120-frame windows over the training record
    n = (tids.shape[0] // W) * W
    tw = np.stack([win_ent(np.asarray(tids[s - 1:s + W]), off, 4375, W, W, W)[0] for s in range(1, n - W, W * 7)])
    target_train = tw.mean(0)
    print("train target (fine scales):", np.round(target_train, 3), "from", len(tw), "windows", flush=True)
    res = {}
    for s in SIZES:
        for d in sorted(glob.glob(f"{G}/ar/v9nsp_cos_{s}/year_h1460_n32/T*/"), key=lambda p: float(p.rstrip("/").split("/T")[-1])):
            T = float(d.rstrip("/").split("/T")[-1])
            meta = json.load(open(f"{d}/meta.json")); S = meta["start_frame"]
            t = np.load(f"{d}/tokens.npy", mmap_mode="r")
            r0 = np.searchsorted(vfr, S); true = np.asarray(vids[r0:r0 + t.shape[1]])
            H = min(t.shape[1] - 1, true.shape[0] - 1)
            et = win_ent(true[:H + 1], off, 4375, H, W, STRIDE).mean(0)
            gaps = {"truth": [], "train": []}
            for i in range(t.shape[0]):
                we = win_ent(np.asarray(t[i, :H + 1]), off, 4375, H, W, STRIDE)
                gaps["truth"].append((we - et).mean(1)); gaps["train"].append((we - target_train).mean(1))
            row = {}
            for tgt, g in gaps.items():
                g = np.stack(g)                                       # (traj, windows)
                for hname, h in HORIZONS.items():
                    nw = max(1, min(g.shape[1], h // STRIDE))
                    row[f"{tgt}_flag_{hname}"] = float((g[:, :nw].min(1) < THR).mean())
                row[f"{tgt}_flag16"] = (g[:16].min(1) < THR).tolist()
                row[f"{tgt}_meangap"] = float(np.median(g.mean(1)))
            et_ = np.load(f"{d}/energy_trace.npz")
            e = et_["roll_tend"][..., 0] / np.nanmean(et_["floor_tend"][:, 0])
            c = np.cumsum(np.nan_to_num(e), 1); dec = ((c[:, 120:] - c[:, :-120]) / 120 > 2.0).any(1)
            row["decoded16"] = dec.tolist(); row["decoded"] = float(dec.mean())
            row["agree_truth"] = float(np.mean(np.array(row["truth_flag16"]) == dec))
            row["agree_train"] = float(np.mean(np.array(row["train_flag16"]) == dec))
            res[f"{s}/T{T:g}"] = row
            print(f"{s} T{T:g}: decoded {row['decoded']:4.0%} | truth-target flagged 3/6/12mo "
                  f"{row['truth_flag_3mo']:4.0%} {row['truth_flag_6mo']:4.0%} {row['truth_flag_12mo']:4.0%} "
                  f"agree {row['agree_truth']:4.0%} | train-target {row['train_flag_3mo']:4.0%} "
                  f"{row['train_flag_6mo']:4.0%} {row['train_flag_12mo']:4.0%} agree {row['agree_train']:4.0%} "
                  f"gap {row['train_meangap']:+.3f}", flush=True)
    json.dump(res, open(f"{G}/ar/token_stability.json", "w"), indent=1)


if __name__ == "__main__":
    main()
