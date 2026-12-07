"""Kinetic-energy spectra of scored rollouts, from the zonal power already in score.npz.

For each pressure level p, E_p(k) = 1/2 (P_u,p(k) + P_v,p(k)): area-weighted zonal power of
u and v in physical units (m^2 s^-2), averaged over every step (and, for the rollout, every
trajectory). Also the column KE, mass-weighted over the levels from 200 to 1000 hPa, and the
v300 spectrum (meridional wind has almost no zonal mean, so it isolates the eddies).

Errors against ERA5 truth (and the tokenizer floor scored the same way), over k = 1..K:
  rel_l2   ||E_roll - E_truth||_2 / ||E_truth||_2         (linear; set by the low k)
  log_err  mean over k = 1..kmax of |log10(E_roll / E_truth)|   (each resolved k counts equally)
  tail     E_roll / E_truth summed over k > kmax
Per-trajectory rel_l2 (roll_spec_traj) gives the spread across trajectories.

    python -m gust3ar.ke_spectra --runs v9nsp_cos_s31 v9nsp_cos_s48 v9nsp_cos_s73
Writes $G/ar/ke_spectra_<tag>.json and ke_vs_T.png, ke_spectra_<run>.png in $G/ar/plots.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

G = "/opt/dlami/nvme/gust3"
CH = (["u10", "u50", "u200", "u300", "u500", "u700", "u850", "u1000"]
      + ["v10", "v50", "v200", "v300", "v500", "v700", "v850", "v1000"])
LEVELS = [200, 300, 500, 700, 850, 1000]
REPORT = ["300", "500", "850", "col"]
# Layer thickness (hPa) for the column weight: midpoints between 200..1000, top at 150.
EDGES = [150, 250, 400, 600, 775, 925, 1000]
DP = np.diff(EDGES).astype(float)


def ke(spec, channels):
    """spec (..., C, K) -> dict level -> (..., K) KE spectrum; 'col' mass-weighted; 'v300'."""
    ix = {c: i for i, c in enumerate(channels)}
    out = {}
    for p in LEVELS:
        out[str(p)] = 0.5 * (spec[..., ix[f"u{p}"], :] + spec[..., ix[f"v{p}"], :])
    out["col"] = sum(w * out[str(p)] for w, p in zip(DP, LEVELS)) / DP.sum()
    out["v300"] = spec[..., ix["v300"], :]
    return out


def errs(E, Et, kmax):
    k = slice(1, None)
    rel = float(np.linalg.norm(E[..., k] - Et[k], axis=-1).mean() / np.linalg.norm(Et[k])) if E.ndim == 1 else \
        (np.linalg.norm(E[..., k] - Et[k], axis=-1) / np.linalg.norm(Et[k]))
    log = np.abs(np.log10(E[..., 1:kmax + 1] / Et[1:kmax + 1])).mean(-1)
    tail = E[..., kmax + 1:].sum(-1) / Et[kmax + 1:].sum()
    return rel, log, tail


def score_dir(d, kmax):
    m = json.load(open(f"{d}/metrics.json"))
    z = np.load(f"{d}/score.npz")
    ch = m["channels"]
    R = ke(z["roll_spec_step"].mean(0), ch)
    F = ke(z["floor_spec_step"].mean(0), ch)
    Tt = ke(z["truth_spec_step"].mean(0), ch)
    Rt = ke(z["roll_spec_traj"], ch)            # (N, K) per trajectory, time-mean
    r = {"T": m["temperature"], "start": m["start_frame"], "n_traj": m["n_traj"],
         "emd": m["median"]["emd_roll"]}
    for lv in REPORT + ["v300"]:
        rel, log, tail = errs(R[lv], Tt[lv], kmax)
        frel, flog, ftail = errs(F[lv], Tt[lv], kmax)
        trel = errs(Rt[lv], Tt[lv], kmax)[0]
        r[lv] = {"rel_l2": float(rel), "log_err": float(log), "tail": float(tail),
                 "floor_rel_l2": float(frel), "floor_log_err": float(flog), "floor_tail": float(ftail),
                 "traj_rel_l2_p10_p90": np.percentile(trel, [10, 90]).tolist()}
        # Against the tokenizer floor (decoded true tokens): what the dynamics model can reach.
        rf, lf, tf = errs(R[lv], F[lv], kmax)
        trf = errs(Rt[lv], F[lv], kmax)[0]
        r[lv].update({"rel_l2_fl": float(rf), "log_err_fl": float(lf), "tail_fl": float(tf),
                      "traj_rel_l2_fl_p10_p90": np.percentile(trf, [10, 90]).tolist()})
    spectra = {lv: {"roll": R[lv], "floor": F[lv], "truth": Tt[lv]} for lv in REPORT + ["v300"]}
    return r, spectra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--kmax", type=int, default=24)
    ap.add_argument("--tag", default="cos")
    a = ap.parse_args()
    os.makedirs(f"{G}/ar/plots", exist_ok=True)
    out = {}
    for run in a.runs:
        R = f"{G}/ar/{run}"
        res = {"jan": [], "calibrated": {}, "mic": []}
        spectra = {}
        for d in sorted(glob.glob(f"{R}/tsweep_h360_n128/T*/")):
            if os.path.exists(f"{d}/score.npz"):
                r, s = score_dir(d, a.kmax)
                res["jan"].append(r); spectra[r["T"]] = s
        for name, pat in (("paper", "deploy_T*"), ("ceiling", "ceiling_T*")):
            for d in glob.glob(f"{R}/{pat}/"):
                if os.path.exists(f"{d}/score.npz"):
                    res["calibrated"][name], s = score_dir(d, a.kmax)
                    spectra[f"{name} T={res['calibrated'][name]['T']:g}"] = s
        for d in sorted(glob.glob(f"{R}/mic_h360_n32/S*/T*/")):
            if os.path.exists(f"{d}/score.npz"):
                res["mic"].append(score_dir(d, a.kmax)[0])
        out[run] = res

        # Spectra figure: truth, floor, and the rollout at each T, for the reported levels.
        fig, ax = plt.subplots(1, len(REPORT) + 1, figsize=(4 * (len(REPORT) + 1), 3.6))
        keys = [k for k in spectra if not isinstance(k, str)]
        cmap = plt.get_cmap("coolwarm")
        for j, lv in enumerate(REPORT + ["v300"]):
            s0 = spectra[keys[0]][lv]
            k = np.arange(len(s0["truth"]))
            ax[j].loglog(k[1:], s0["truth"][1:], "k", lw=1.8, label="ERA5")
            ax[j].loglog(k[1:], s0["floor"][1:], color="0.5", ls="--", lw=1.4, label="tokenizer floor")
            for i, T in enumerate(sorted(keys)):
                ax[j].loglog(k[1:], spectra[T][lv]["roll"][1:], color=cmap(i / max(len(keys) - 1, 1)),
                             lw=1, label=f"T={T:g}")
            for name in ("paper", "ceiling"):
                ks = [x for x in spectra if isinstance(x, str) and x.startswith(name)]
                for x in ks:
                    ax[j].loglog(k[1:], spectra[x][lv]["roll"][1:], color="g" if name == "ceiling" else "m",
                                 lw=1.6, ls=":", label=x)
            ax[j].axvline(a.kmax, color="0.7", lw=0.8)
            ax[j].set_title({"col": "column KE (200-1000 hPa)", "v300": "v300 power"}.get(lv, f"KE {lv} hPa"))
            ax[j].set_xlabel("zonal wavenumber k")
        ax[0].set_ylabel("E(k), m$^2$ s$^{-2}$, time mean")
        ax[-1].legend(fontsize=6, ncol=2)
        fig.suptitle(f"{run}: 128 trajectories x 360 steps from 2017-01-01", y=1.02)
        fig.tight_layout()
        fig.savefig(f"{G}/ar/plots/ke_spectra_{run}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    json.dump(out, open(f"{G}/ar/ke_spectra_{a.tag}.json", "w"), indent=1)

    # Errors against T, one line per run, for the column KE and 300 hPa.
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for run, res in out.items():
        jan = sorted(res["jan"], key=lambda r: r["T"])
        Ts = [r["T"] for r in jan]
        for i, lv in enumerate(["col", "300"]):
            for j, (key, lab) in enumerate([("rel_l2", "KE rel. L2 vs ERA5"), ("log_err", "mean |log10 ratio|, k 1-24"),
                                            ("tail", "KE power k>24 / ERA5")]):
                l, = ax[i, j].plot(Ts, [r[lv][key] for r in jan], "o-", label=run.split("_")[-1])
                for name, mk in (("paper", "s"), ("ceiling", "*")):
                    c = res["calibrated"].get(name)
                    if c:
                        ax[i, j].plot(c["T"], c[lv][key], mk, color=l.get_color(), ms=10, mfc="none")
                ax[i, j].axhline(jan[0][lv][f"floor_{key}"], color="0.5", ls=":")
                ax[i, j].set_title(f"{lab} ({'column' if lv == 'col' else lv + ' hPa'})", fontsize=9)
                ax[i, j].set_xlabel("T"); ax[i, j].grid(alpha=0.3)
    ax[0, 0].legend(fontsize=8, title="square: paper read; star: ceiling read; dotted: floor", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{G}/ar/plots/ke_vs_T.png", dpi=120, bbox_inches="tight")

    for run, res in out.items():
        print(run)
        for r in sorted(res["jan"], key=lambda r: r["T"]):
            print(f"  T={r['T']:<4g} vs FLOOR: col relL2 {r['col']['rel_l2_fl']:.3f} log {r['col']['log_err_fl']:.3f} "
                  f"tail {r['col']['tail_fl']:.2f} | 300 relL2 {r['300']['rel_l2_fl']:.3f}")
            print(f"  T={r['T']:<4g} EMD {r['emd']:.4f} | col relL2 {r['col']['rel_l2']:.3f} log {r['col']['log_err']:.3f} "
                  f"tail {r['col']['tail']:.2f} | 300 relL2 {r['300']['rel_l2']:.3f} log {r['300']['log_err']:.3f} "
                  f"| v300 log {r['v300']['log_err']:.3f}  traj relL2 p10-90 {np.round(r['col']['traj_rel_l2_p10_p90'], 3).tolist()}")
        for name, c in res["calibrated"].items():
            print(f"  {name} T={c['T']:g} vs FLOOR: col relL2 {c['col']['rel_l2_fl']:.3f} | 300 relL2 {c['300']['rel_l2_fl']:.3f}")
            print(f"  {name} T={c['T']:g}: col relL2 {c['col']['rel_l2']:.3f} log {c['col']['log_err']:.3f} "
                  f"tail {c['col']['tail']:.2f} | 300 relL2 {c['300']['rel_l2']:.3f}")
        f = res["jan"][0]
        print(f"  floor: col relL2 {f['col']['floor_rel_l2']:.3f} log {f['col']['floor_log_err']:.3f} "
              f"tail {f['col']['floor_tail']:.2f} | 300 relL2 {f['300']['floor_rel_l2']:.3f}")
        if res["mic"]:
            by = {}
            for r in res["mic"]:
                by.setdefault(r["T"], []).append(r["col"]["rel_l2_fl"])
            print("  4-date col relL2 vs FLOOR mean±sd: " + "  ".join(
                f"{T:g}:{np.mean(v):.3f}±{np.std(v, ddof=1) if len(v) > 1 else 0:.3f}(n{len(v)})" for T, v in sorted(by.items())))


if __name__ == "__main__":
    main()
