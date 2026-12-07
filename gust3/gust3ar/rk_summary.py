"""Decoded check of ranked-fine-tune checkpoints (scripts/runs/rk_eval.sh) against the base model.

For each <dir> (a rollout with tokens.npy, meta.json and energy_trace.npz; 16 trajectories x 730
steps from 2017-01-01 at T 1.0), and for the base model's one-year run cut to the same trajectories and
steps:
  decoded   survivors: trajectories with no trailing 30-day window of KE-tendency energy above 2x the
            floor's 6-month mean; jumpy fraction of steps; median tendency / floor in Q1 and Q2
  token     the training filter's verdict on the same trajectories (fine-scale windowed entropy gap
            >= -0.8 against the truth's), to see whether the filter still agrees with the decoded check

    python -m gust3ar.rk_summary --base $G/ar/v9nsp_cos_s139/year_h1460_n32/T1.0 <dir> ...
"""
import argparse
import json

import numpy as np

from .ranked_ft import win_ent

G = "/opt/dlami/nvme/gust3"
H, W = 730, 120


def trailing(x, w):
    c = np.cumsum(np.concatenate([[0], x])); i = np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(i - w, 0)]) / np.minimum(i, w)


def summary(d, n_traj=16):
    z = np.load(f"{d}/energy_trace.npz")
    t = np.load(f"{d}/tokens.npy", mmap_mode="r")
    meta = json.load(open(f"{d}/meta.json"))
    lay = json.load(open(f"{G}/tokens/v9_fsq4375_pass010/val/layout.json")); off = lay["offsets"]
    vfr = np.load(f"{G}/tokens/v9_fsq4375_pass010/val/frames.npy")
    vids = np.load(f"{G}/tokens/v9_fsq4375_pass010/val/ids_fsq.npy", mmap_mode="r")
    r0 = np.searchsorted(vfr, meta["start_frame"]); true = np.asarray(vids[r0:r0 + H + 1])
    et = win_ent(true, off, 4375, H, W, 10).mean(0)
    ft = np.nanmean(z["floor_tend"][1:H, 0])
    n = min(n_traj, z["roll_tend"].shape[0])
    surv, jumpy, q1, q2 = [], [], [], []
    for i in range(n):
        tend = z["roll_tend"][i, :H, 0] / ft; tend[0] = 1.0
        bad = trailing(tend, W) > 2
        surv.append(not bad.any()); jumpy.append(bad.mean())
        q1.append(np.nanmean(tend[1:365])); q2.append(np.nanmean(tend[365:H]))
    # The token filter on every trajectory of the rollout (the decoded check covers the first n).
    N = t.shape[0]
    tok = np.array([float((win_ent(np.asarray(t[i, :H + 1]), off, 4375, H, W, 10) - et).mean(1).min()) >= -0.8
                    for i in range(N)])
    surv = np.array(surv)
    return {"dir": d, "n": n, "survivors": int(surv.sum()), "jumpy_frac": float(np.mean(jumpy)),
            "tend_q1": float(np.median(q1)), "tend_q2": float(np.median(q2)),
            "N": int(N), "token_survivors": int(tok.sum()), "token_agree": float((tok[:n] == surv).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("dirs", nargs="*")
    a = ap.parse_args()
    for d in [a.base] + a.dirs:
        s = summary(d)
        print(f"{d.split('/ar/')[-1]:60s} decoded survivors {s['survivors']:2d}/{s['n']}  jumpy {s['jumpy_frac']:.2f}  "
              f"tend/floor Q1 {s['tend_q1']:.2f} Q2 {s['tend_q2']:.2f} | token survivors {s['token_survivors']}/{s['N']}, "
              f"agrees {s['token_agree']:.0%}", flush=True)


if __name__ == "__main__":
    main()
