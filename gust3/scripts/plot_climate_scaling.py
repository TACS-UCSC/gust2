"""Climate figures for the paper: the single-step law against the rollout law, and the tendency
analogue of the estimator-concentration figure (gust2 paper, f71_stick_2x2_total).

Inputs
  ERA5 (v9 FSQ tokenizer, 5 NSP sizes): analysis/climate/climate_export_v9.npz
      (gust3ar.climate_export: one-year rollouts from 2017-01-01, 32 trajectories for the KE
      spectra, 16 for tendency spectra and per-step traces)
  LUCIE (their 12x24 VQ tokenizer, r1 / r3 / r6 checkpoints): scripts/lucie/quarters.py and
      trace.py outputs (128 members from val frame 0) and val_ce.py's train / val CE.

Figure 1 (climate_scaling): per dataset, (a) teacher-forced CE per token against NSP params
(held-out; LUCIE also its train split, as in their supplement), (b) KE spectrum rel. L2 against
the same-window tokenizer floor, Q1 and Q2 of the year, (c) the same for the 6 h KE tendency
spectrum. Each size and metric at its own swept best T for that quarter.
Rel. L2 over zonal k >= 1 (ERA5: column KE, mass-weighted 200-1000 hPa, physical units;
LUCIE: sigma 0.34 winds, normalized, their one-sided convention).

Jumpy regime: a trajectory whose Q4-mean KE tendency energy exceeds JUMPY x the floor's.

Figure 2 (climate_tendency_trace): total KE tendency energy per 6 h step over the one-year
rollout, relative to the tokenizer floor's mean over the year; median over trajectories, per-step
and WINDOW-step-averaged 5-95% bands; gray is the floor's own WINDOW-step-averaged curve. Each
size at its Q1 best-KE T among the temperatures with at most MAX_JUMPY of trajectories in the jumpy
regime by Q4.

    .venv/bin/python scripts/plot_climate_scaling.py --lucie <scratch>/lucie_runs [--out plots/climate]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/quacker/gust2")
import paper_style as ps  # noqa: E402

ps.apply()
import matplotlib.pyplot as plt  # noqa: E402

V9_SIZES = [31, 48, 73, 113, 139]
LUCIE = ["r1_s6", "r3_s0", "r6_s0"]
WINDOW = 120            # steps (30 days)
QLO, QHI = 5, 95
QCOL = {0: ps.BLUE, 1: ps.VERMILLION}
JUMPY = 2.0             # Q4-mean tendency energy / floor above which a trajectory is in the jumpy regime
MAX_JUMPY = 0.10


def rel(a, b):
    return float(np.linalg.norm(a[1:] - b[1:]) / np.linalg.norm(b[1:]))


def v9_rows(z):
    rows = []
    for s in V9_SIZES:
        r = {"name": f"s{s}", "params": float(z[f"s{s}/n_params"]), "val_ce": float(z[f"s{s}/val_ce"]), "q": {}}
        per_T = {}
        for T in z[f"s{s}/temps"]:
            k = f"s{s}/T{T:g}/q"
            if f"{k}0/ke_tend_roll" not in z:
                continue
            per_T[float(T)] = [(rel(z[f"{k}{q}/ke_roll"], z[f"{k}{q}/ke_floor"]),
                                rel(z[f"{k}{q}/ke_tend_roll"], z[f"{k}{q}/ke_tend_floor"])) for q in range(2)]
            tr = f"s{s}/T{T:g}/trace_"
            if tr + "roll_tend" in z:
                e = z[tr + "roll_tend"][..., 0] / np.nanmean(z[tr + "floor_tend"][:, 0])
                r.setdefault("jumpy", {})[float(T)] = float((np.nanmean(e[:, 1095:], 1) > JUMPY).mean())
        best(r, per_T)
        rows.append(r)
    return rows


def best(r, per_T):
    """Each metric at its own swept best T per quarter (the most favourable read for scaling)."""
    for q in range(2):
        Tk = min(per_T, key=lambda t: per_T[t][q][0])
        Tt = min(per_T, key=lambda t: per_T[t][q][1])
        r["q"][q] = {"T_ke": Tk, "ke": per_T[Tk][q][0], "T_tend": Tt, "tend": per_T[Tt][q][1]}
    # The trace figure: the Q1 best-KE T (what a 90-day read would deploy) among the temperatures
    # that stay out of the jumpy regime over the year (at most MAX_JUMPY of trajectories in it by Q4).
    stable = [t for t in per_T if r.get("jumpy", {}).get(t, 0.0) <= MAX_JUMPY]
    r["T_trace"] = min(stable or per_T, key=lambda t: per_T[t][0][0])


def lucie_rows(L):
    ce = json.load(open(f"{L}/val_ce.json"))
    rows = []
    for m in LUCIE:
        run = f"sc_{m}"
        r = {"name": m.split("_")[0], "params": float(ce[run]["n_params"]),
             "val_ce": ce[run]["val"]["ce_per_token"], "train_ce": ce[run]["train"]["ce_per_token"], "q": {}}
        per_T = {}
        for p in glob.glob(f"{L}/quarters/{run}_T*.npz"):
            T = float(p.split("_T")[-1][:-4])
            z = np.load(p)
            per_T[T] = [(rel(z["ke"][q], z["floor_ke"][q]), rel(z["ke_tend"][q], z["floor_ke_tend"][q]))
                        for q in range(2)]
        best(r, per_T)
        rows.append(r)
    return rows


def fig_scaling(data, out):
    fig, axes = plt.subplots(2, 3, figsize=ps.figsize(1.0, aspect=0.58))
    for i, (label, rows) in enumerate(data):
        x = np.array([r["params"] / 1e6 for r in rows])
        ax = axes[i, 0]
        ax.plot(x, [r["val_ce"] for r in rows], "o-", color="k", ms=4, label="held-out")
        if "train_ce" in rows[0]:
            ax.plot(x, [r["train_ce"] for r in rows], "o--", color="0.55", ms=4, label="train split")
            ax.legend(loc="lower left")
        ax.set_ylabel(f"$\\bf{{{label}}}$\nCE / token (nats)")
        for j, key in ((1, "ke"), (2, "tend")):
            ax = axes[i, j]
            for q in range(2):
                y = [r["q"][q][key] for r in rows]
                ax.plot(x, y, "o-", color=QCOL[q], ms=4, label=f"Q{q + 1} (days {91 * q + 1}–{91 * (q + 1)})")
            ax.set_ylim(bottom=0)
        for ax in axes[i]:
            ax.set_xscale("log")
            ax.set_xticks(x); ax.set_xticklabels([f"{v:.0f}" for v in x]); ax.minorticks_off()
    fig.legend(handles=[plt.Line2D([], [], color=QCOL[q], marker="o", ms=4, label=f"Rollout Q{q + 1} (days {91 * q + 1}–{91 * (q + 1)})")
                        for q in range(2)], loc="outside upper center", ncol=2)
    axes[0, 0].set_title("Single-step (teacher-forced)")
    axes[0, 1].set_title("Rollout: KE spectrum")
    axes[0, 2].set_title("Rollout: KE tendency (6 h)")
    for ax in axes[1]:
        ax.set_xlabel("NSP params (M)")
    for ax in axes[:, 1]:
        ax.set_ylabel("Rel. $L_2$ vs floor")
    ps.save(fig, out, mirror=False)


def trace_panel(ax, r, floor, color, title):
    """r (N, S) per-step totals; floor (S,). Ratio to the floor's year mean."""
    ref = np.nanmean(floor)
    r = r / ref
    steps = np.arange(1, r.shape[1] + 1)
    ok = ~np.isnan(r).any(0)
    r, steps, fl = r[:, ok], steps[ok], floor[ok] / ref
    lo, hi = np.percentile(r, [QLO, QHI], axis=0)
    ax.fill_between(steps, lo, hi, color=color, alpha=0.15, lw=0)
    kern = np.ones(WINDOW) / WINDOW
    rw = np.apply_along_axis(lambda x: np.convolve(x, kern, mode="valid"), 1, r)
    sw = steps[WINDOW - 1:]
    lo_w, med_w, hi_w = np.percentile(rw, [QLO, 50, QHI], axis=0)
    ax.fill_between(sw, lo_w, hi_w, color=color, alpha=0.45, lw=0)
    ax.plot(sw, med_w, color=color, lw=1.4)
    ax.plot(sw, np.convolve(fl, kern, mode="valid"), color="0.35", lw=1.0)
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.set_title(title, fontsize=7)
    ax.text(0.04, 0.96, f"{np.median(r.mean(1)):.2f}×", transform=ax.transAxes,
            fontsize=6.5, va="top", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.0)).set_in_layout(False)
    return float(np.median(r.mean(1))), float(lo_w.min()), float(hi_w.max())


def fig_trace(v9, z, lrows, L, out, band=0):
    """band 0 = total over k >= 1; 1/2/3 = planetary / synoptic / small scales."""
    fig = plt.figure(figsize=ps.figsize(1.0, aspect=0.62))
    gs = fig.add_gridspec(2, 15)
    axes_v = [fig.add_subplot(gs[0, 3 * i:3 * i + 3]) for i in range(5)]
    axes_l = [fig.add_subplot(gs[1, 5 * i:5 * i + 5]) for i in range(3)]
    for row in (axes_v, axes_l):
        for ax in row[1:]:
            ax.sharey(row[0]); ax.tick_params(labelleft=False)
    summary = {}
    for ax, r in zip(axes_v, v9):
        s, T = r["name"], r["T_trace"]
        key = f"{s}/T{T:g}/trace_"
        if key + "roll_tend" not in z:
            ax.set_title(f"{s}: pending"); continue
        summary[f"ERA5 {s}"] = trace_panel(ax, z[key + "roll_tend"][..., band], z[key + "floor_tend"][..., band],
                                           ps.GREEN, f"{r['params'] / 1e6:.0f}M, T={T:g}")
    for ax, r in zip(axes_l, lrows):
        p = glob.glob(f"{L}/trace/trace_sc_{r['name']}_s*_T{r['T_trace']:g}.npz")
        if not p:
            ax.set_title(f"LUCIE {r['name']}: pending"); continue
        t = np.load(p[0]); fl = np.load(glob.glob(f"{L}/trace/trace_floor_S*.npz")[0])
        summary[f"LUCIE {r['name']}"] = trace_panel(ax, t["tend"][..., band], fl["tend"][..., band], ps.BLUE,
                                                    f"{r['params'] / 1e6:.0f}M, T={r['T_trace']:g}")
    for ax in axes_v + axes_l:
        ax.set_xticks([0, 365, 730, 1095, 1460]); ax.set_xticklabels(["0", "", "6", "", "12"])
        ax.set_xlim(0, 1460)
    for ax in axes_v + axes_l:
        ax.set_xlabel("months", fontsize=6.5, labelpad=1)
    axes_v[0].set_ylabel("$\\bf{ERA5}$\nKE tendency / floor")
    axes_l[0].set_ylabel("$\\bf{LUCIE}$\nKE tendency / floor")
    axes_v[0].set_ylim(bottom=0); axes_l[0].set_ylim(bottom=0)
    handles = [plt.matplotlib.patches.Patch(color="0.5", alpha=0.2, label=f"Per-step {QLO}–{QHI}% band"),
               plt.matplotlib.patches.Patch(color="0.5", alpha=0.55, label=f"{WINDOW}-step (30-day) band"),
               plt.Line2D([], [], color="0.3", lw=1.4, label="Median (windowed)"),
               plt.Line2D([], [], color="0.35", lw=1.0, label="Tokenizer floor (windowed)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4)
    ps.save(fig, out, mirror=False)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lucie", required=True)
    ap.add_argument("--v9", default="analysis/climate/climate_export_v9.npz")
    ap.add_argument("--out", default="plots/climate")
    a = ap.parse_args()
    z = np.load(a.v9)
    v9 = v9_rows(z)
    lr = lucie_rows(a.lucie)
    fig_scaling([("ERA5", v9), ("LUCIE", lr)], f"{a.out}/climate_scaling")
    summ = {}
    for b, name in enumerate(["total", "planetary", "synoptic", "small"]):
        summ[name] = fig_trace(v9, z, lr, a.lucie, f"{a.out}/climate_tendency_trace" + ("" if b == 0 else f"_{name}"), b)
    res = {"v9": v9, "lucie": lr, "trace_year_median": {b: {k: v[0] for k, v in s.items()} for b, s in summ.items()}}
    os.makedirs("analysis/climate", exist_ok=True)
    json.dump(res, open("analysis/climate/climate_scaling.json", "w"), indent=1)
    for label, rows in (("ERA5", v9), ("LUCIE", lr)):
        for r in rows:
            print(f"{label} {r['name']:>5} {r['params'] / 1e6:6.1f}M CE {r['val_ce']:.3f} | "
                  + " | ".join(f"Q{q + 1} KE {r['q'][q]['ke']:.3f} (T{r['q'][q]['T_ke']:g}) tend {r['q'][q]['tend']:.3f} (T{r['q'][q]['T_tend']:g})"
                               for q in range(2)) + f" | trace T{r['T_trace']:g}")
    print(json.dumps(res["trace_year_median"], indent=0))


if __name__ == "__main__":
    main()
