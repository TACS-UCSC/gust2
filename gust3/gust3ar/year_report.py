"""One-year (1460-step) rollouts (scripts/runs/ar_year.sh): KE, bands and tendency vs the floor.

Per run x T, from <run>/year_h1460_n32/T*/{score.npz, metrics.json, spectra.npz}:
  col_fl        column KE rel L2 vs the same-window floor, whole year (gust3ar.ke_spectra)
  col_fl_q      the same per quarter (steps 1-365, 366-730, 731-1095, 1096-1460): drift
  ke300_lucie   LUCIE-convention KE (300 hPa) rel L2 vs floor (gust3ar.lucie_metrics)
  energy_q      roll / floor spatial variance, column-KE winds, per quarter
  bands         KE col power rel L2 and tendency ratio (k 1-3 / 4-15 / 16-24) per latitude
                band (gust3ar.spectra_report, NS trajectories)
  dH_fine       gust3ar.score's finest-two entropy gap (emitted vs train tokens)

    python -m gust3ar.year_report --runs v9nsp_cos_s31 ...
Writes $G/ar/year_report_cos.json and $G/ar/plots/year_{ke_vs_T,quarters}.png.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .ke_spectra import errs, ke, score_dir  # noqa: E402
from .lucie_metrics import lucie_ke, rel  # noqa: E402
from .spectra_report import BANDS, one  # noqa: E402
from gust3tok import data as D  # noqa: E402

G = "/opt/dlami/nvme/gust3"
Q = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sub", default="year_h1460_n32")
    ap.add_argument("--tag", default="cos")
    a = ap.parse_args()
    _, std, _ = D.load_stats()
    std = np.asarray(std, np.float64)
    out = {}
    for run in a.runs:
        rows = []
        for d in sorted(glob.glob(f"{G}/ar/{run}/{a.sub}/T*/")):
            if not os.path.exists(f"{d}/metrics.json"):
                continue
            r, _ = score_dir(d, 24)
            m = json.load(open(f"{d}/metrics.json"))
            z = np.load(f"{d}/score.npz")
            ch = m["channels"]
            S = z["roll_spec_step"].shape[0]
            edges = np.linspace(0, S, Q + 1).astype(int)
            ix = {c: i for i, c in enumerate(ch)}
            wind = [ix[f"{c}{p}"] for c in "uv" for p in (200, 300, 500, 700, 850, 1000)]
            o = {"T": r["T"], "col_fl": r["col"]["rel_l2_fl"], "col_fl_300": r["300"]["rel_l2_fl"],
                 "dH_fine": m.get("dH_fine"), "col_fl_q": [], "energy_q": [], "ke300_lucie_q": []}
            for q in range(Q):
                sl = slice(edges[q], edges[q + 1])
                R = ke(z["roll_spec_step"][sl].mean(0), ch)["col"]
                F = ke(z["floor_spec_step"][sl].mean(0), ch)["col"]
                o["col_fl_q"].append(float(errs(R, F, 24)[0]))
                o["energy_q"].append(float(z["roll_var"][:, sl][..., wind].mean() / z["floor_var"][sl][..., wind].mean()))
                o["ke300_lucie_q"].append(rel(lucie_ke(z["roll_spec_step"][sl].mean(0), ch, std, [300]),
                                              lucie_ke(z["floor_spec_step"][sl].mean(0), ch, std, [300])))
            o["ke300_lucie"] = rel(lucie_ke(z["roll_spec_step"].mean(0), ch, std, [300]),
                                   lucie_ke(z["floor_spec_step"].mean(0), ch, std, [300]))
            if os.path.exists(f"{d}/spectra.npz"):
                sp, _ = one(f"{d}/spectra.npz")
                o["bands"] = {b: {"rel_l2": sp[f"KE col|{b}"]["rel_l2"], "tend_ratio": sp[f"KE col|{b}"]["tend_ratio"]}
                              for b in BANDS}
            rows.append(o)
        out[run] = sorted(rows, key=lambda o: o["T"])
    json.dump(out, open(f"{G}/ar/year_report_{a.tag}.json", "w"), indent=1)

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for run, rows in out.items():
        Ts = [o["T"] for o in rows]
        lab = run.split("_")[-1]
        ax[0].plot(Ts, [o["col_fl"] for o in rows], "o-", label=lab)
        best = min(rows, key=lambda o: o["col_fl"])
        l, = ax[1].plot(np.arange(1, Q + 1), best["col_fl_q"], "o-", label=f"{lab} T={best['T']:g}")
        ax[2].plot(np.arange(1, Q + 1), best["energy_q"], "o-", color=l.get_color(), label=f"{lab} T={best['T']:g}")
    ax[0].set(xlabel="T", title="column KE rel. L2 vs floor, one year (32 traj)")
    ax[1].set(xlabel="quarter of the year", title="best T: column KE rel. L2 vs floor by quarter", xticks=range(1, Q + 1))
    ax[2].set(xlabel="quarter of the year", title="best T: wind variance roll / floor by quarter", xticks=range(1, Q + 1))
    ax[2].axhline(1, color="0.5", ls=":")
    for x in ax:
        x.grid(alpha=0.3); x.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{G}/ar/plots/year_ke.png", dpi=120, bbox_inches="tight")

    for run, rows in out.items():
        print(run)
        for o in rows:
            s = (f"  T={o['T']:<6g} colKE vs floor {o['col_fl']:.3f}  by quarter " + "/".join(f"{x:.3f}" for x in o["col_fl_q"])
                 + "  energy " + "/".join(f"{x:.2f}" for x in o["energy_q"])
                 + f"  KE300(LUCIE) {o['ke300_lucie']:.3f} q " + "/".join(f"{x:.3f}" for x in o["ke300_lucie_q"])
                 + f"  dH_fine {o['dH_fine']:+.2f}")
            if "bands" in o:
                s += "  tend " + " ".join(f"{b}:" + "/".join(f"{v:.2f}" for v in o["bands"][b]["tend_ratio"].values())
                                          for b in ("global", "tropics"))
            print(s)


if __name__ == "__main__":
    main()
