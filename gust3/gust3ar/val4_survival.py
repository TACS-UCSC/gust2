"""Token-filter survival curves of the four-start held-out check (scripts/runs/val4_rollouts.sh).

For each checkpoint and start: the fraction of its rollouts with no trailing 30-day window (every 10 steps)
whose fine-scale (3-5) entropy falls more than 0.8 nats below the truth's mean windowed entropy over the same
horizon (the ranked fine-tune's blow-up filter), at 3, 4, 4.5, 5 and 6 months. Prints per start and the mean
over starts with the standard error across starts.

    python -m gust3ar.val4_survival s73_base s73_3mo ...
"""
import json
import sys

import numpy as np

from .ranked_ft import win_ent

G = "/opt/dlami/nvme/gust3"
STARTS = {508440: "Jan", 510600: "Apr", 512784: "Jul", 514992: "Oct"}
MONTHS = {3: 365, 4: 487, 4.5: 548, 5: 608, 6: 730}


def main():
    lay = json.load(open(f"{G}/tokens/v9_fsq4375_pass010/val/layout.json")); off = lay["offsets"]
    vfr = np.load(f"{G}/tokens/v9_fsq4375_pass010/val/frames.npy")
    vids = np.load(f"{G}/tokens/v9_fsq4375_pass010/val/ids_fsq.npy", mmap_mode="r")
    res = {}
    for name in sys.argv[1:]:
        res[name] = {}
        for S, lab in STARTS.items():
            t = np.load(f"{G}/ar/val4/{name}/S{S}/tokens.npy", mmap_mode="r")
            r0 = np.searchsorted(vfr, S); true = np.asarray(vids[r0:r0 + 731])
            row = {}
            for mo, h in MONTHS.items():
                et = win_ent(true[:h + 1], off, 4375, h, 120, 10).mean(0)
                row[mo] = float(np.mean([(win_ent(np.asarray(t[i, :h + 1]), off, 4375, h, 120, 10) - et).mean(1).min() >= -0.8
                                         for i in range(t.shape[0])]))
            res[name][lab] = row
            print(f"{name:12s} {lab}: " + "  ".join(f"{mo:g}mo {v:4.0%}" for mo, v in row.items()), flush=True)
    print("\nmean over the four starts (+- standard error across starts):")
    for name, r in res.items():
        print(f"{name:12s} " + "  ".join(
            f"{mo:g}mo {np.mean([r[s][mo] for s in r]):4.0%}+-{np.std([r[s][mo] for s in r], ddof=1) / 2:3.0%}"
            for mo in MONTHS))
    json.dump(res, open(f"{G}/ar/val4/survival.json", "w"), indent=1)


if __name__ == "__main__":
    main()
