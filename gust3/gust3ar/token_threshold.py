"""Can the token stability read's threshold come from the training tokens alone?

1. Null: the fine-scale (scales 3-5) entropy gap of the training record's own 120-frame windows (every 120 frames,
   non-overlapping) against their mean, i.e. how far the data itself strays in 30 days.
2. Per trajectory of every one-year sweep run: the most negative windowed gap over the year (trailing 120-step
   windows every 10 steps, as gust3ar.token_stability).
3. For each threshold in a range, the picked T per size (coldest T with no flagged trajectory) and whether it
   matches the decoded most-stable T.

    python -m gust3ar.token_threshold   -> $G/ar/token_threshold.json
"""
import glob
import json

import numpy as np

from .ranked_ft import FINE, win_ent

G = "/opt/dlami/nvme/gust3"
TOK = f"{G}/tokens/v9_fsq4375_pass010"
SIZES = ["s31", "s48", "s73", "s113", "s139"]
DECODED = {"s31": 1.3, "s48": 1.2, "s73": 1.4, "s113": 1.2, "s139": 1.4}
GRID = [0.8, 1.0, 1.2, 1.3, 1.4, 1.5]
W = 120


def main():
    off = json.load(open(f"{TOK}/val/layout.json"))["offsets"]
    tids = np.load(f"{TOK}/train/ids_fsq.npy", mmap_mode="r")
    n = tids.shape[0]
    wins = np.stack([win_ent(np.asarray(tids[s - 1:s + W]), off, 4375, W, W, W)[0] for s in range(1, n - W, W)])
    target = wins.mean(0)
    null = (wins - target).mean(1)                                 # (n_windows,) mean fine-scale gap
    sd = float(null.std())
    print(f"training windows: {len(null)}; target {np.round(target, 3)}; null gap sd {sd:.4f}, "
          f"min {null.min():+.3f}, 0.1% {np.percentile(null, 0.1):+.3f}, 1% {np.percentile(null, 1):+.3f}", flush=True)
    mins = {}
    for s in SIZES:
        for T in GRID:
            d = f"{G}/ar/v9nsp_cos_{s}/year_h1460_n32/T{T:g}"
            if not glob.os.path.exists(f"{d}/tokens.npy"):
                d = f"{G}/ar/v9nsp_cos_{s}/year_h1460_n32/T{T}"
            t = np.load(f"{d}/tokens.npy", mmap_mode="r")
            H = t.shape[1] - 1
            # full 120-step windows only (window ends >= 120): shorter early windows bias plug-in entropy low
            mins[f"{s}/T{T:g}"] = [float((win_ent(np.asarray(t[i]), off, 4375, H, W, 10)[11:] - target).mean(1).min())
                                   for i in range(t.shape[0])]
        print(s, "  ".join(f"T{T:g}: worst-traj {min(mins[f'{s}/T{T:g}']):+.2f}, median-traj "
                           f"{np.median(mins[f'{s}/T{T:g}']):+.2f}" for T in GRID), flush=True)
    res = {"null": null.tolist(), "target": target.tolist(), "null_sd": sd, "mins": mins, "scan": {}}
    for thr in np.round(np.concatenate([np.arange(-0.05, -0.5, -0.025), np.arange(-0.5, -2.01, -0.1)]), 3):
        picks = {}
        for s in SIZES:
            ok = [T for T in GRID if min(mins[f"{s}/T{T:g}"]) >= thr]
            picks[s] = min(ok) if ok else None
        match = sum(picks[s] == DECODED[s] for s in SIZES)
        res["scan"][f"{thr:.2f}"] = {"picks": picks, "match": match}
        print(f"thr {thr:+.2f} ({thr / sd:+.0f} null sd): picks {picks}  match {match}/5", flush=True)
    json.dump(res, open(f"{G}/ar/token_threshold_full.json", "w"), indent=1)


if __name__ == "__main__":
    main()
