"""The LUCIE supplement's metrics (TACS-float-type/lucie_share/lucie_tokens), on our rollouts.

1. KE spectral error, as RolloutScore in scripts/lucie_figures.py and
   diagnostics.spectrum_metrics:
     KE(k) = 0.5 (P_u(k) + P_v(k)) of the NORMALIZED (standardized) u and v,
     P = one-sided |rfft|^2 / W^2 (interior k doubled), latitude-weighted mean over rows,
     k = 0 .. W/2-1 (the zonal mean k = 0 included, Nyquist dropped),
     rel_l2 = ||KE_roll - KE_ref|| / ||KE_ref||.
   LUCIE's winds are one sigma level (0.34, about 300 hPa); we report u300/v300 (the analogue)
   and the mean over all eight levels. Reference: ERA5 truth (LUCIE's "vs data") and the
   tokenizer floor (what the user scores against). From score.npz: 128 trajectories.
2. LUCIE Fig. 10: zonal power of the physical T0.95 and V0.34 fields and their 6 h tendencies,
   "Full Globe" (unweighted mean over all rows) and "Extra Tropic" (rows 7:15 and 32:40 of the
   48 Gaussian rows, |lat| about 35-61; here the rows with 35 <= |lat| <= 61), plain mean
   over rows. Analogues: t1000 and v300. From spectra.npz (16 trajectories); rel L2 vs floor over k >= 1.

    python -m gust3ar.lucie_metrics --runs v9nsp_cos_s31 ...
Writes $G/ar/lucie_metrics_<tag>.json and $G/ar/plots/lucie_fig10_<run>.png, lucie_scaling.png.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gust3tok import data as D  # noqa: E402

G = "/opt/dlami/nvme/gust3"
LEVELS = [10, 50, 200, 300, 500, 700, 850, 1000]
FIG10 = {"T0.95 (t1000)": "t1000", "V0.34 (v300)": "v300"}


def lucie_ke(spec, ch, std, levels):
    """spec (C, K) as score.npz (|f|^2/W, mean-1 lat weights / H) -> LUCIE KE (K-1,)."""
    W = 2 * (spec.shape[-1] - 1)
    one = np.full(spec.shape[-1], 2.0); one[0] = 1.0; one[-1] = 1.0
    ix = {c: i for i, c in enumerate(ch)}
    ke = 0
    for p in levels:
        u, v = ix[f"u{p}"], ix[f"v{p}"]
        ke = ke + 0.5 * (spec[u] / std[u] ** 2 + spec[v] / std[v] ** 2)
    return (ke / len(levels) * one / W)[:-1]


def rel(a, b, k0=0):
    return float(np.linalg.norm(a[k0:] - b[k0:]) / np.linalg.norm(b[k0:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", default="cos")
    a = ap.parse_args()
    mean, std, channels = D.load_stats()
    std = np.asarray(std, np.float64)
    lat = D.latitudes()
    extra = (np.abs(lat) >= 35) & (np.abs(lat) <= 61)
    out = {}
    for run in a.runs:
        R = f"{G}/ar/{run}"
        res = {"jan": [], "calibrated": {}, "mic": []}

        def ke_scores(d):
            m = json.load(open(f"{d}/metrics.json"))
            z = np.load(f"{d}/score.npz")
            ch = m["channels"]
            r = {"T": m["temperature"], "start": m["start_frame"]}
            for name, lv in (("300", [300]), ("all", LEVELS)):
                kr = lucie_ke(z["roll_spec_step"].mean(0), ch, std, lv)
                kf = lucie_ke(z["floor_spec_step"].mean(0), ch, std, lv)
                kt = lucie_ke(z["truth_spec_step"].mean(0), ch, std, lv)
                ktr = [lucie_ke(s, ch, std, lv) for s in z["roll_spec_traj"]]
                r[name] = {"vs_floor": rel(kr, kf), "vs_truth": rel(kr, kt), "floor_vs_truth": rel(kf, kt),
                           "vs_floor_no_k0": rel(kr, kf, 1),
                           "traj_vs_floor_p10_p90": np.percentile([rel(x, kf) for x in ktr], [10, 90]).tolist()}
            return r

        for d in sorted(glob.glob(f"{R}/tsweep_h360_n128/T*/")):
            if os.path.exists(f"{d}/score.npz"):
                res["jan"].append(ke_scores(d))
        for name, pat in (("paper", "deploy_T*"), ("ceiling", "ceiling_T*")):
            for d in glob.glob(f"{R}/{pat}/"):
                if os.path.exists(f"{d}/score.npz"):
                    res["calibrated"][name] = ke_scores(d)
        for d in sorted(glob.glob(f"{R}/mic_h360_n32/S*/T*/")):
            if os.path.exists(f"{d}/score.npz"):
                res["mic"].append(ke_scores(d))
        res["jan"].sort(key=lambda r: r["T"])

        # Fig. 10 analogue from spectra.npz.
        f10 = {}
        for p in sorted(glob.glob(f"{R}/tsweep_h360_n128/T*/spectra.npz")):
            z = np.load(p)
            ch = list(z["channels"])
            T = float(z["temperature"])
            f10[T] = {}
            for lab, c in FIG10.items():
                i = ch.index(c)
                for reg, rows in (("Full Globe", slice(None)), ("Extra Tropic", extra)):
                    for kind in ("pow", "tend"):
                        f10[T][(lab, reg, kind)] = {s: z[f"{s}_{kind}"][i][rows].mean(0) for s in ("roll", "floor", "truth")}
        for o in res["jan"]:
            if o["T"] in f10:
                o["fig10_vs_floor"] = {f"{lab}|{reg}|{kind}": rel(v["roll"], v["floor"], 1)
                                       for (lab, reg, kind), v in f10[o["T"]].items()}
                o["fig10_floor_vs_truth"] = {f"{lab}|{reg}|{kind}": rel(v["floor"], v["truth"], 1)
                                             for (lab, reg, kind), v in f10[o["T"]].items()}
        out[run] = res

        if f10:
            best = min(res["jan"], key=lambda o: o["300"]["vs_floor"])["T"]
            fig, ax = plt.subplots(2, 4, figsize=(17, 7))
            cmap = plt.get_cmap("coolwarm")
            Ts = sorted(f10)
            for col, (lab, reg) in enumerate([(l, r) for l in FIG10 for r in ("Full Globe", "Extra Tropic")]):
                for row, kind in enumerate(("pow", "tend")):
                    x = ax[row, col]
                    v0 = f10[Ts[0]][(lab, reg, kind)]
                    k = np.arange(len(v0["truth"]))
                    x.loglog(k[1:], v0["truth"][1:], "k", lw=1.8, label="ERA5")
                    x.loglog(k[1:], v0["floor"][1:], color="0.5", ls="--", lw=1.4, label="tokenizer floor")
                    for n, T in enumerate(Ts):
                        x.loglog(k[1:], f10[T][(lab, reg, kind)]["roll"][1:], color=cmap(n / max(len(Ts) - 1, 1)),
                                 lw=2.2 if T == best else 0.8, label=f"T={T:g}" + (" (KE best)" if T == best else ""))
                    x.set_title(f"{lab} {reg} {'Tendency ' if kind == 'tend' else ''}Power Spectra", fontsize=9)
                    if row == 1:
                        x.set_xlabel("zonal wavenumber k")
            ax[0, 0].set_ylabel("power"); ax[1, 0].set_ylabel("power (6 h tendency)")
            ax[0, -1].legend(fontsize=6, ncol=2)
            fig.suptitle(f"{run}: LUCIE Fig. 10 analogue, 16 trajectories x 360 steps from 2017-01-01", y=1.0)
            fig.tight_layout()
            fig.savefig(f"{G}/ar/plots/lucie_fig10_{run}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)

    json.dump(out, open(f"{G}/ar/lucie_metrics_{a.tag}.json", "w"), indent=1)

    # Scaling: LUCIE KE rel L2 (300 hPa) at each size's best T, vs floor and vs truth.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    sizes, best_f, best_t, sd = [], [], [], []
    for run, res in out.items():
        if not res["jan"]:
            continue
        b = min(res["jan"], key=lambda o: o["300"]["vs_floor"])
        sizes.append(run.split("_")[-1]); best_f.append(b["300"]["vs_floor"]); best_t.append(b["300"]["vs_truth"])
    x = np.arange(len(sizes))
    ax[0].plot(x, best_f, "o-"); ax[0].set_title("LUCIE KE rel. L2 (300 hPa) vs tokenizer floor, best T", fontsize=9)
    ax[1].plot(x, best_t, "o-")
    ax[1].axhline(out[next(iter(out))]["jan"][0]["300"]["floor_vs_truth"], color="0.5", ls=":", label="floor vs ERA5")
    ax[1].set_title("LUCIE KE rel. L2 (300 hPa) vs ERA5, best T", fontsize=9); ax[1].legend(fontsize=8)
    for y in ax:
        y.set_xticks(x); y.set_xticklabels(sizes); y.grid(alpha=0.3); y.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(f"{G}/ar/plots/lucie_scaling.png", dpi=120, bbox_inches="tight")

    for run, res in out.items():
        print(run)
        for o in res["jan"]:
            s = (f"  T={o['T']:<4g} KE300 vs floor {o['300']['vs_floor']:.3f} (no k0 {o['300']['vs_floor_no_k0']:.3f}) "
                 f"vs ERA5 {o['300']['vs_truth']:.3f} | all-levels vs floor {o['all']['vs_floor']:.3f}")
            if "fig10_vs_floor" in o:
                f = o["fig10_vs_floor"]
                s += " | fig10 vs floor: " + " ".join(f"{k.split('|')[0][:5]}/{k.split('|')[1][:5]}/{k.split('|')[2]} {v:.2f}"
                                                     for k, v in f.items())
            print(s)
        for n, c in res["calibrated"].items():
            print(f"  {n} T={c['T']:g}: KE300 vs floor {c['300']['vs_floor']:.3f} vs ERA5 {c['300']['vs_truth']:.3f}")
        print(f"  floor vs ERA5: KE300 {res['jan'][0]['300']['floor_vs_truth']:.3f} all {res['jan'][0]['all']['floor_vs_truth']:.3f}")
        if res["mic"]:
            by = {}
            for r in res["mic"]:
                by.setdefault(r["T"], []).append(r["300"]["vs_floor"])
            print("  4-date KE300 vs floor: " + "  ".join(
                f"{T:g}:{np.mean(v):.3f}±{np.std(v, ddof=1) if len(v) > 1 else 0:.3f}" for T, v in sorted(by.items())))


if __name__ == "__main__":
    main()
