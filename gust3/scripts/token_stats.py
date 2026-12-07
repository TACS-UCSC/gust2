"""Token-only statistics on extracted single-id tokens (no GPU).

Answers two questions before any AR model is trained:
1. Is the per-scale token marginal stationary enough for GUST's calibration target?
   Per-scale marginal entropy H_k (nats), pooled over positions and frames, for train and val;
   Jensen-Shannon divergence (bits) between train and val per scale; and the same entropy
   split by season, by UTC hour and by decade.
2. Does a per-position support mask built from train cover val? Share of val tokens whose
   id never appears at that position in train, per scale; support size per position.

Usage: python scripts/token_stats.py --tokens $G/tokens/v9_fsq4375_pass010 --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np


def entropy(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def js_bits(c1, c2):
    p = c1 / c1.sum()
    q = c2 / c2.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > 0
        return (a[nz] * np.log2(a[nz] / b[nz])).sum()

    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def scale_counts(ids, offsets, V):
    """(n_scales, V) histogram of ids pooled over positions of each scale."""
    out = np.zeros((len(offsets) - 1, V), np.int64)
    for k in range(len(offsets) - 1):
        out[k] = np.bincount(ids[:, offsets[k]:offsets[k + 1]].ravel(), minlength=V)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.tokens)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lay = json.loads((root / "train" / "layout.json").read_text())
    off = lay["offsets"]
    V = lay["code_sizes"][0]
    ladder = lay["ladder"]
    names = [f"{h}x{w}" for h, w in ladder]

    tr = np.load(root / "train" / "ids_fsq.npy", mmap_mode="r")
    va = np.load(root / "val" / "ids_fsq.npy", mmap_mode="r")
    ftr = np.load(root / "train" / "frames.npy")
    fva = np.load(root / "val" / "frames.npy")
    tr = np.asarray(tr)
    va = np.asarray(va)

    res = {"scales": names, "V": V, "n_train": int(len(tr)), "n_val": int(len(va))}
    ctr = scale_counts(tr, off, V)
    cva = scale_counts(va, off, V)
    res["H_train"] = [entropy(c) for c in ctr]
    res["H_val"] = [entropy(c) for c in cva]
    res["JS_train_val_bits"] = [js_bits(a_, b_) for a_, b_ in zip(ctr, cva)]
    res["codes_used_train"] = [int((c > 0).sum()) for c in ctr]

    # Calendar splits. Frame index = hours since 1959-01-01 00 UTC.
    def cal(frames):
        t = np.datetime64("1959-01-01T00", "h") + frames.astype("timedelta64[h]")
        month = (t.astype("datetime64[M]").astype(int) % 12) + 1
        year = t.astype("datetime64[Y]").astype(int) + 1970
        hour = (frames % 24).astype(int)
        return month, year, hour

    mtr, ytr, htr = cal(ftr)
    mva, yva, hva = cal(fva)
    seasons = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}

    def split_H(ids, sel):
        return [entropy(c) for c in scale_counts(ids[sel], off, V)]

    res["H_train_by_season"] = {s: split_H(tr, np.isin(mtr, m)) for s, m in seasons.items()}
    res["H_val_by_season"] = {s: split_H(va, np.isin(mva, m)) for s, m in seasons.items()}
    res["H_train_by_hour"] = {int(h): split_H(tr, htr == h) for h in (0, 6, 12, 18)}
    dec = (ytr // 10) * 10
    res["H_train_by_decade"] = {int(d): split_H(tr, dec == d) for d in np.unique(dec)}
    # JS per season (train season vs val season) and between seasons within train.
    res["JS_train_DJF_vs_JJA_bits"] = [
        js_bits(a_, b_) for a_, b_ in zip(scale_counts(tr[np.isin(mtr, seasons["DJF"])], off, V),
                                           scale_counts(tr[np.isin(mtr, seasons["JJA"])], off, V))]

    # Entropy of a 250-step (62-day) window, every start in val, as the paper's diagnostic window.
    win = 250
    starts = np.arange(0, len(va) - win + 1, 30)
    fin = []
    for s0 in starts:
        c = scale_counts(va[s0:s0 + win], off, V)
        fin.append([entropy(x) for x in c])
    fin = np.array(fin)
    res["H_val_250step_windows"] = {
        "start_frames": fva[starts].tolist(),
        "H": fin.tolist(),
    }
    # The quantity GUST zeroes: mean over the finest two scales.
    res["finest2_mean_H"] = {
        "train": float(np.mean(res["H_train"][-2:])),
        "val": float(np.mean(res["H_val"][-2:])),
        "train_by_season": {s: float(np.mean(v[-2:])) for s, v in res["H_train_by_season"].items()},
        "val_250step_windows_min_max": [float(fin[:, -2:].mean(1).min()), float(fin[:, -2:].mean(1).max())],
    }

    # Per-position support from train; coverage of val.
    P = tr.shape[1]
    support = np.zeros((P, V), bool)
    for p in range(P):
        support[p, np.unique(tr[:, p])] = True
    miss = ~support[np.arange(P)[None, :], va]  # (n_val, P)
    res["support_size_per_scale"] = {
        n: {"min": int(support[off[k]:off[k + 1]].sum(1).min()),
            "median": float(np.median(support[off[k]:off[k + 1]].sum(1))),
            "max": int(support[off[k]:off[k + 1]].sum(1).max())}
        for k, n in enumerate(names)}
    res["val_outside_train_support_share"] = {
        n: float(miss[:, off[k]:off[k + 1]].mean()) for k, n in enumerate(names)}
    res["val_frames_with_any_outside"] = float(miss.any(1).mean())
    np.save(out / "support_train.npy", support)
    (out / "token_stats.json").write_text(json.dumps(res, indent=1))

    print("scale   H_train  H_val   JS(bits)  used   outside-support(val)  support med")
    for k, n in enumerate(names):
        print(f"{n:6s} {res['H_train'][k]:7.4f} {res['H_val'][k]:7.4f} {res['JS_train_val_bits'][k]:9.2e}"
              f" {res['codes_used_train'][k]:5d} {res['val_outside_train_support_share'][n]:12.2e}"
              f" {res['support_size_per_scale'][n]['median']:10.0f}")
    print("finest-2 mean H:", json.dumps(res["finest2_mean_H"], indent=1))
    for s, v in res["H_train_by_season"].items():
        print("train", s, " ".join(f"{x:.4f}" for x in v))
    for h, v in res["H_train_by_hour"].items():
        print("train hour", h, " ".join(f"{x:.4f}" for x in v))
    for d, v in res["H_train_by_decade"].items():
        print("train decade", d, " ".join(f"{x:.4f}" for x in v))
    print("JS DJF vs JJA (bits):", " ".join(f"{x:.2e}" for x in res["JS_train_DJF_vs_JJA_bits"]))


if __name__ == "__main__":
    main()
