"""GUST's marginal-entropy calibration read (paper Sec. 'Calibration method', Eq. globalread).

g(T) = mean over the finest two scales of H_roll_k(T) - H_data_k, from the emitted tokens
of rollouts at several T (entropy.json of gust3ar.rollout). The measured curve is replaced
by its running maximum over T (non-decreasing); T* is the linear interpolation between the
two temperatures that bracket the sign change.

H_data: per-scale marginal entropy of the train tokens, pooled over all frames ("all"),
or over train frames whose day of year lies in the rollout's window ("season").

    python -m gust3ar.calibrate --sweep $G/ar/<run>/tsweep_h360_n128 [--steps 250] [--traj 1]
"""
import argparse
import glob
import json
import os

import numpy as np


def entropy(ids, off, V):
    out = []
    for k in range(len(off) - 1):
        c = np.bincount(ids[..., off[k]:off[k + 1]].ravel(), minlength=V).astype(np.float64)
        p = c[c > 0] / c.sum()
        out.append(float(-(p * np.log(p)).sum()))
    return out


def doy(frames):
    t = np.datetime64("1959-01-01T00", "h") + frames.astype("timedelta64[h]")
    return (t - t.astype("datetime64[Y]")).astype("timedelta64[D]").astype(int)


def data_target(tokens_root, mode, start_frame, n_steps):
    ids = np.load(os.path.join(tokens_root, "train", "ids_fsq.npy"), mmap_mode="r")
    fr = np.load(os.path.join(tokens_root, "train", "frames.npy"))
    lay = json.load(open(os.path.join(tokens_root, "train", "layout.json")))
    if mode == "season":
        d0 = doy(np.array([start_frame]))[0]
        d1 = d0 + int(np.ceil(n_steps * 6 / 24))
        d = doy(fr)
        sel = ((d >= d0) & (d <= d1)) if d1 < 366 else ((d >= d0) | (d <= d1 - 365))
        ids = np.asarray(ids[np.flatnonzero(sel)])
    else:
        ids = np.asarray(ids)
    return entropy(ids, lay["offsets"], lay["code_sizes"][0]), lay


def solve(Ts, g):
    Ts, g = np.asarray(Ts, float), np.asarray(g, float)
    o = np.argsort(Ts)
    Ts, g = Ts[o], np.maximum.accumulate(g[o])
    for i in range(len(Ts) - 1):
        if g[i] <= 0 < g[i + 1] or g[i] < 0 <= g[i + 1]:
            return float(Ts[i] + (0 - g[i]) * (Ts[i + 1] - Ts[i]) / (g[i + 1] - g[i]))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--tokens", default="/opt/dlami/nvme/gust3/tokens/v9_fsq4375_pass010")
    ap.add_argument("--steps", type=int, default=0, help="use steps 1..steps only (0: all)")
    ap.add_argument("--traj", type=int, default=0, help="use the first n trajectories (0: all)")
    a = ap.parse_args()
    runs = sorted(glob.glob(os.path.join(a.sweep, "T*/tokens.npy")))
    meta0 = json.load(open(os.path.join(os.path.dirname(runs[0]), "meta.json")))
    S = a.steps or meta0["n_steps"]
    res = {"sweep": a.sweep, "steps": S, "traj": a.traj or meta0["n_traj"]}
    for mode in ("all", "season"):
        Hd, lay = data_target(a.tokens, mode, meta0["start_frame"], S)
        res[f"H_data_{mode}"] = Hd
    rows = []
    for r in runs:
        d = os.path.dirname(r)
        m = json.load(open(os.path.join(d, "meta.json")))
        t = np.load(r, mmap_mode="r")
        n = a.traj or t.shape[0]
        H = entropy(np.asarray(t[:n, 1:S + 1]), lay["offsets"], lay["code_sizes"][0])
        rows.append({"T": m["temperature"], "H_roll": H,
                     **{f"g_{mode}": float(np.mean(H[-2:]) - np.mean(res[f"H_data_{mode}"][-2:]))
                        for mode in ("all", "season")}})
    rows.sort(key=lambda x: x["T"])
    res["rows"] = rows
    for mode in ("all", "season"):
        res[f"T_star_{mode}"] = solve([x["T"] for x in rows], [x[f"g_{mode}"] for x in rows])
    tag = f"calib_s{S}_n{res['traj']}"
    json.dump(res, open(os.path.join(a.sweep, tag + ".json"), "w"), indent=1)
    print(f"steps {S}, traj {res['traj']}")
    for x in rows:
        print(f"  T={x['T']:.2f}  g_all {x['g_all']:+.4f}  g_season {x['g_season']:+.4f}  "
              f"H fine2 {np.mean(x['H_roll'][-2:]):.4f}")
    print(f"T* (all-year target) = {res['T_star_all']}   T* (season target) = {res['T_star_season']}")


if __name__ == "__main__":
    main()
