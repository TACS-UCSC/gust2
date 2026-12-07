"""Latitude-band power and tendency spectra from <rollout>/spectra.npz (gust3ar.spectra).

Bands (area-weighted over their latitude rows): global, tropics 20S-20N, NH midlatitudes
30-60N, SH midlatitudes 30-60S. Fields: column KE (mass-weighted 200-1000 hPa, as
gust3ar.ke_spectra), t850, z500. For each band and field, against the tokenizer floor:
  rel_l2        ||E_roll - E_floor||_2 / ||E_floor||_2 over k >= 1 (power)
  tend_rel_l2   the same on the tendency (6 h difference) spectrum
  tend_ratio    roll / floor tendency power in the planetary (k 1-3), synoptic (4-15) and
                sub-synoptic (16-24) ranges: < 1 a too-slow field (banding), > 1 too-fast (fuzz)

    python -m gust3ar.spectra_report --runs v9nsp_cos_s31 ...
Writes $G/ar/spectra_report_<tag>.json and $G/ar/plots/{bands_<run>.png, bands_vs_T.png}.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .ke_spectra import DP, LEVELS  # noqa: E402

G = "/opt/dlami/nvme/gust3"
BANDS = {"global": (-90, 90), "tropics": (-20, 20), "NH mid": (30, 60), "SH mid": (-60, -30)}
RANGES = {"planetary": (1, 3), "synoptic": (4, 15), "sub-synoptic": (16, 24)}
FIELDS = ["KE col", "t850", "z500"]


def fields(arr, ch):
    """arr (C, H, K) -> dict field -> (H, K)."""
    ix = {c: i for i, c in enumerate(ch)}
    ke = sum(w * 0.5 * (arr[ix[f"u{p}"]] + arr[ix[f"v{p}"]]) for w, p in zip(DP, LEVELS)) / DP.sum()
    return {"KE col": ke, "t850": arr[ix["t850"]], "z500": arr[ix["z500"]]}


def band(x, lat, lo, hi):
    m = (lat >= lo) & (lat <= hi)
    w = np.cos(np.deg2rad(lat[m]))
    return (x[m] * w[:, None]).sum(0) / w.sum()


def rel(a, b):
    return float(np.linalg.norm(a[1:] - b[1:]) / np.linalg.norm(b[1:]))


def one(path):
    z = np.load(path)
    ch, lat = list(z["channels"]), z["lat"]
    out = {"T": float(z["temperature"]), "n_traj": int(z["n_traj"])}
    spec = {}
    for src in ("roll", "floor", "truth"):
        P, Td = fields(z[f"{src}_pow"], ch), fields(z[f"{src}_tend"], ch)
        spec[src] = {f: {b: (band(P[f], lat, *r), band(Td[f], lat, *r)) for b, r in BANDS.items()} for f in FIELDS}
    for f in FIELDS:
        for b in BANDS:
            rp, rt = spec["roll"][f][b]
            fp, ft = spec["floor"][f][b]
            tp, tt = spec["truth"][f][b]
            out[f"{f}|{b}"] = {
                "rel_l2": rel(rp, fp), "tend_rel_l2": rel(rt, ft),
                "tend_ratio": {n: float(rt[lo:hi + 1].sum() / ft[lo:hi + 1].sum()) for n, (lo, hi) in RANGES.items()},
                "floor_vs_truth_rel_l2": rel(fp, tp), "floor_vs_truth_tend_rel_l2": rel(ft, tt),
                "floor_tend_ratio_vs_truth": {n: float(ft[lo:hi + 1].sum() / tt[lo:hi + 1].sum())
                                              for n, (lo, hi) in RANGES.items()},
            }
    return out, spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", default="cos")
    a = ap.parse_args()
    os.makedirs(f"{G}/ar/plots", exist_ok=True)
    rep = {}
    for run in a.runs:
        R = f"{G}/ar/{run}"
        res = {"jan": [], "calibrated": {}}
        specs = {}
        for p in sorted(glob.glob(f"{R}/tsweep_h360_n128/T*/spectra.npz")):
            o, s = one(p); res["jan"].append(o); specs[o["T"]] = s
        for name, pat in (("paper", "deploy_T*"), ("ceiling", "ceiling_T*")):
            for p in glob.glob(f"{R}/{pat}/spectra.npz"):
                res["calibrated"][name], _ = one(p)
        res["jan"].sort(key=lambda o: o["T"])
        rep[run] = res
        if not specs:
            continue
        # Per-run figure: rows = bands, columns = KE power, KE tendency, t850 tendency.
        cols = [("KE col", 0, "column KE power"), ("KE col", 1, "column KE tendency (6 h)"),
                ("t850", 1, "t850 tendency (6 h)"), ("z500", 1, "z500 tendency (6 h)")]
        fig, ax = plt.subplots(len(BANDS), len(cols), figsize=(4.2 * len(cols), 3.0 * len(BANDS)))
        cmap = plt.get_cmap("coolwarm")
        Ts = sorted(specs)
        for i, b in enumerate(BANDS):
            for j, (f, which, title) in enumerate(cols):
                s0 = specs[Ts[0]]
                k = np.arange(len(s0["truth"][f][b][which]))
                ax[i, j].loglog(k[1:], s0["truth"][f][b][which][1:], "k", lw=1.8, label="ERA5")
                ax[i, j].loglog(k[1:], s0["floor"][f][b][which][1:], color="0.5", ls="--", lw=1.4, label="floor")
                for n, T in enumerate(Ts):
                    ax[i, j].loglog(k[1:], specs[T]["roll"][f][b][which][1:], color=cmap(n / max(len(Ts) - 1, 1)),
                                    lw=1, label=f"T={T:g}")
                ax[i, j].axvline(24, color="0.7", lw=0.8)
                ax[i, j].set_title(f"{b}: {title}", fontsize=9)
                if i == len(BANDS) - 1:
                    ax[i, j].set_xlabel("zonal wavenumber k")
        ax[0, -1].legend(fontsize=6, ncol=2)
        fig.suptitle(f"{run}: {res['jan'][0]['n_traj']} trajectories x 360 steps from 2017-01-01", y=1.0)
        fig.tight_layout()
        fig.savefig(f"{G}/ar/plots/bands_{run}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

    json.dump(rep, open(f"{G}/ar/spectra_report_{a.tag}.json", "w"), indent=1)

    # Against T: KE power rel L2, KE tendency rel L2, KE synoptic tendency ratio, per band.
    metrics = [("rel_l2", "KE power rel. L2 vs floor"), ("tend_rel_l2", "KE tendency rel. L2 vs floor"),
               ("planetary", "KE tendency ratio, k 1-3"), ("synoptic", "KE tendency ratio, k 4-15")]
    fig, ax = plt.subplots(len(BANDS), len(metrics), figsize=(4.2 * len(metrics), 2.9 * len(BANDS)))
    for run, res in rep.items():
        if not res["jan"]:
            continue
        Ts = [o["T"] for o in res["jan"]]
        for i, b in enumerate(BANDS):
            for j, (m, lab) in enumerate(metrics):
                get = (lambda o: o[f"KE col|{b}"][m]) if j < 2 else (lambda o: o[f"KE col|{b}"]["tend_ratio"][m])
                l, = ax[i, j].plot(Ts, [get(o) for o in res["jan"]], "o-", ms=3, label=run.split("_")[-1])
                for name, mk in (("paper", "s"), ("ceiling", "*")):
                    if name in res["calibrated"]:
                        c = res["calibrated"][name]
                        ax[i, j].plot(c["T"], get(c), mk, color=l.get_color(), ms=9, mfc="none")
                if j >= 2:
                    ax[i, j].axhline(1, color="0.5", ls=":")
                ax[i, j].set_title(f"{b}: {lab}", fontsize=9); ax[i, j].grid(alpha=0.3)
                if i == len(BANDS) - 1:
                    ax[i, j].set_xlabel("T")
    ax[0, 0].legend(fontsize=7, title="square: paper; star: ceiling", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{G}/ar/plots/bands_vs_T.png", dpi=110, bbox_inches="tight")

    for run, res in rep.items():
        print(run)
        for o in res["jan"] + [dict(c, T=f"{n} {c['T']:g}") for n, c in res["calibrated"].items()]:
            line = f"  T={str(o['T']):<12s}"
            for b in BANDS:
                d = o[f"KE col|{b}"]
                line += (f" | {b}: pow {d['rel_l2']:.3f} tend {d['tend_rel_l2']:.3f} "
                         f"ratio {d['tend_ratio']['planetary']:.2f}/{d['tend_ratio']['synoptic']:.2f}/"
                         f"{d['tend_ratio']['sub-synoptic']:.2f}")
            print(line)


if __name__ == "__main__":
    main()
