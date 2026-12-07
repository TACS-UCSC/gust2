#!/usr/bin/env python3
"""ERA5 (v9 FSQ tokenizer, five NSP sizes, one seed each) counterparts of the LUCIE supplement figures, in the
same style (scripts/lucie/plot_gust_supplement.py), on winds and the column-KE 6 h tendency spectrum:
  era5_scaling_laws      held-out CE and one-year rollout EMD vs NSP size, tokenizer floor
  era5_temperature_axis  EMD, column-KE tendency error, static KE error (300 hPa), planetary tendency ratio vs size,
                         at the searched T and at T = 1 (and, with --contrast, at the T the other criterion picks)
  era5_entropy_profile   per-scale emitted-token entropy vs the training data and the ceiling ln V
  era5_best_cells        smallest / middle / largest size, two rows each: u300 and v300 maps (trajectory 0, step
                         1095), the column-KE tendency spectrum (ERA5 / tokenizer recon / rollout), u300 and v300 PDFs
Data: gust3ar.era5_supp_export. Searched T (--select), over T in {0.8, 1.0, 1.2, 1.3, 1.4, 1.5}:
'stable' (default, the paper's choice) = the most stable one-year rollouts: fewest trajectories ever in the jumpy
regime (trailing 30-day column-KE tendency energy > 2x the floor), ties broken by year-mean tendency energy closest
to the floor's; 'tend' = lowest column-KE tendency error vs ERA5; 'emd' = lowest pixel EMD.

    python scripts/plot_era5_supplement.py analysis/era5_supp/era5_supp.npz analysis/era5_supp/final [--select stable]
"""
import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "lucie"))
from plot_gust_supplement import BLUE, GREEN, GREY, ORANGE, save, style, top_legend  # noqa: E402

LADDER = ["1x2", "2x4", "4x8", "8x16", "16x32", "32x32"]
VOCAB = 4375
BEST = ["s31", "s73", "s139"]


def params_axis(ax, x):
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:.0f}" for v in x])
    ax.minorticks_off()
    ax.set_xlabel("NSP Params (M)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--select", default="stable", choices=["stable", "tend", "emd"])
    ap.add_argument("--contrast", action="store_true", help="also show the T the other criterion picks")
    a = ap.parse_args()
    z = np.load(a.data)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    style(plt)
    sizes = list(z["sizes"]); temps = [float(t) for t in z["temps"]]
    x = np.array([z[f"{s}/params"] / 1e6 for s in sizes])
    g = lambda s, T, k: float(z[f"{s}/T{T:g}/{k}"])  # noqa: E731
    key = {"stable": lambda s, T: (g(s, T, "jumpy"), abs(g(s, T, "tend_energy") - 1.0)),
           "tend": lambda s, T: g(s, T, "tend"), "emd": lambda s, T: g(s, T, "emd")}
    pick = lambda crit: {s: min(temps, key=lambda T: key[crit](s, T)) for s in sizes}  # noqa: E731
    Ts = pick(a.select)
    other = "emd" if a.select != "emd" else "stable"
    To = pick(other)
    label = {"stable": "Calibrated read $T^*$", "tend": "Searched $T$ (tendency)", "emd": "Searched $T$ (EMD)"}
    short = {"stable": "most stable $T$", "tend": "searched $T$", "emd": "searched $T$"}

    # Scaling laws.
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    (line,) = left.plot(x, [z[f"{s}/val_ce"] for s in sizes], "o-", color=BLUE)
    left.set_title("Single-Step Law")
    left.set_ylabel("Teacher-Forced CE per Token (nats, held-out)")
    right.plot(x, [g(s, Ts[s], "emd") for s in sizes], "o-", color=BLUE)
    floor = right.axhline(np.median([g(s, Ts[s], "emd_floor") for s in sizes]), color=BLUE, ls=":", lw=1.4)
    right.set_title("Rollout Law")
    right.set_ylabel(f"Rollout EMD ({short[a.select]}, $N=32$, 1 yr)")
    right.set_ylim(0, None)
    for ax in (left, right):
        params_axis(ax, x)
    top_legend(fig, [line, floor], ["ERA5 0.7°, FSQ tokenizer", "Tokenizer floor"], 2)
    save(fig, out, "era5_scaling_laws_emd")  # paper version: plot_era5_paper.py
    plt.close(fig)

    # Scaling laws with the full-field column-KE spectral error as the rollout metric.
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    (line,) = left.plot(x, [z[f"{s}/val_ce"] for s in sizes], "o-", color=BLUE)
    left.set_title("Single-Step Law")
    left.set_ylabel("Teacher-Forced CE per Token (nats, held-out)")
    right.plot(x, [g(s, Ts[s], "kecol") for s in sizes], "o-", color=BLUE)
    floor = right.axhline(np.median([g(s, Ts[s], "kecol_floor") for s in sizes]), color=BLUE, ls=":", lw=1.4)
    right.set_title("Rollout Law")
    right.set_ylabel(f"Column-KE Spectral Error\n(rel. $L_2$, {short[a.select]}, 1 yr)")
    right.set_ylim(0, None)
    for ax in (left, right):
        params_axis(ax, x)
    top_legend(fig, [line, floor], ["ERA5 0.7°, FSQ tokenizer", "Tokenizer floor"], 2)
    save(fig, out, "era5_scaling_laws_ke")
    plt.close(fig)

    # Temperature axis.
    panels = [("emd", "Pixel EMD vs. ERA5", "emd_floor"),
              ("kecol", "KE Spectral Error (rel. $L_2$)", "kecol_floor")]
    arms = [(lambda s: Ts[s], GREEN, "s", "-", label[a.select]), (lambda s: 1.0, BLUE, "v", "-", "$T=1$")]
    if a.contrast:
        arms.append((lambda s: To[s], ORANGE, "o", "--", label[other]))
    fig, axes = plt.subplots(len(panels), 1, figsize=(4.8, 2.1 * len(panels) + 0.6), sharex=True, layout="constrained")
    handles = []
    for ax, (key, ylab, fkey) in zip(axes, panels):
        for T_of, color, marker, ls, lab in arms:
            (h,) = ax.plot(x, [g(s, T_of(s), key) for s in sizes], marker=marker, color=color, ls=ls, label=lab)
            if ax is axes[0]:
                handles.append(h)
        if fkey:
            fl = ax.axhline(np.median([g(s, 1.0, fkey) for s in sizes]), color=GREY, ls=":", lw=1.4)
            if ax is axes[0]:
                handles.append(fl)
            ax.set_ylim(0, None)
        else:
            ax.axhline(1.0, color=GREY, ls=":", lw=1.4)
        ax.set_ylabel(ylab, fontsize=9)
    params_axis(axes[-1], x)
    top_legend(fig, handles, [h.get_label() for h in handles[:-1]] + ["Tokenizer floor"], 2)
    save(fig, out, "era5_temperature_axis")
    plt.close(fig)

    # Entropy profile.
    fig, ax = plt.subplots(figsize=(5.2, 3.8), layout="constrained")
    res = np.array([int(s.split("x")[0]) for s in LADDER])
    shades = plt.get_cmap("Greens")(np.linspace(0.35, 0.95, len(sizes)))
    handles, labels = [], []
    for s, xs, color in zip(sizes, x, shades):
        (l,) = ax.plot(res, z[f"{s}/T{Ts[s]:g}/H_roll"], "o-", color=color, lw=1.4, ms=4)
        handles.append(l); labels.append(f"Rollout, {xs:.0f}M NSP ($T$={Ts[s]:g})")
    (l,) = ax.plot(res, z[f"{sizes[0]}/H_data"], "o-", color="k", lw=2.2)
    handles.insert(0, l); labels.insert(0, "Training data $H_k^{\\mathrm{data}}$")
    cap = ax.axhline(math.log(VOCAB), color=GREY, ls="--", lw=1.2)
    handles.append(cap); labels.append(f"Ceiling $\\ln V$ ($V$={VOCAB})")
    ax.set_xscale("log", base=2)
    ax.set_xticks(res, LADDER)
    ax.minorticks_off()
    ax.set_xlabel("Scale (latitude x longitude tokens)")
    ax.set_ylabel("Token Entropy (nats)")
    ax.set_title(f"Per-Scale Token Entropy at {label[a.select]}")
    ax.legend(handles, labels, frameon=False, loc="lower right", fontsize=7.5)
    save(fig, out, "era5_entropy_profile")
    plt.close(fig)

    # Best cells: two rows per size.
    lat = z["lat"]; lsm = z["lsm"]
    flip = lat[0] > lat[-1]
    rows = (lambda arr: arr[::-1]) if flip else (lambda arr: arr)  # noqa: E731
    W = lsm.shape[1]; lon = np.linspace(-180, 180, W, endpoint=False); latc = np.sort(lat)
    bins = z["bins"]; bc = 0.5 * (bins[1:] + bins[:-1])
    names = {"u300": "$u$ 300 hPa", "v300": "$v$ 300 hPa"}
    lims = {"u300": (-60, 60), "v300": (-40, 40)}          # PDF x-ranges
    MAPLIM = 50                                             # one colour scale for u and v maps (one colorbar)
    fig = plt.figure(figsize=(11.5, 2.2 * 2 * len(BEST) + 1.0), layout="constrained")
    gs = fig.add_gridspec(2 * len(BEST), 3, width_ratios=[1.45, 1, 1])
    images = {}
    for b, s in enumerate(BEST):
        T = Ts[s]; xs = x[sizes.index(s)]
        ke_ax = fig.add_subplot(gs[2 * b:2 * b + 2, 1])
        kt, kf, kr = (z[f"{s}/T{T:g}/ke_spec_{src}"] for src in ("truth", "floor", "roll"))
        k = np.arange(1, len(kt))
        ke_ax.loglog(k, kt[1:], color="k", lw=2, label="ERA5")
        ke_ax.loglog(k, kf[1:], color=GREY, ls="--", lw=1.4, label="Tokenizer recon")
        ke_ax.loglog(k, kr[1:], color=GREEN, lw=1.8, label=f"Rollout ({short[a.select]})")
        ke_ax.set_ylabel("Column KE power")
        ke_ax.set_title(f"{xs:.0f}M NSP · $T$={T:g}", fontsize=10)
        ke_ax.text(0.04, 0.05, f"rel. $L_2$ {g(s, T, 'kecol'):.2f} (floor {g(s, T, 'kecol_floor'):.2f})",
                   transform=ke_ax.transAxes, fontsize=8.5)
        if b == len(BEST) - 1:
            ke_ax.set_xlabel("Zonal Wavenumber $k$")
        for r, c in enumerate(z["winds"]):
            field_ax = fig.add_subplot(gs[2 * b + r, 0]); pdf_ax = fig.add_subplot(gs[2 * b + r, 2])
            vmin, vmax = -MAPLIM, MAPLIM
            images[c] = field_ax.imshow(np.roll(rows(z[f"{s}/T{T:g}/map_{c}"]), W // 2, axis=-1), origin="lower",
                                        extent=[-180, 180, -90, 90], cmap="RdBu_r", vmin=vmin, vmax=vmax,
                                        aspect="auto", interpolation="nearest")
            field_ax.contour(lon, latc, np.roll(rows(lsm), W // 2, axis=-1), levels=[0.5], colors="k",
                             linewidths=0.4, alpha=0.6)
            field_ax.set_title(f"{xs:.0f}M NSP · {names[c]} · $t$={int(z['snap_step'])}", fontsize=9)
            field_ax.set_xticks([-180, -90, 0, 90, 180], ["180°", "90°W", "0°", "90°E", "180°"] if
                                (b == len(BEST) - 1 and r == 1) else [""] * 5)
            field_ax.set_yticks([-45, 0, 45], ["45°S", "0°", "45°N"])
            field_ax.grid(False)
            for src, color, ls, lw in (("truth", "k", "-", 2), ("floor", GREY, "--", 1.4)):
                h = z[f"{src}/hist_{c}"]; pdf_ax.plot(bc, h / h.sum() / np.diff(bins), color=color, ls=ls, lw=lw)
            h = z[f"{s}/T{T:g}/hist_{c}"]; pdf_ax.plot(bc, h / h.sum() / np.diff(bins), color=GREEN, lw=1.8)
            pdf_ax.set_xlim(*lims[c]); pdf_ax.set_ylabel("Density", fontsize=9)
            pdf_ax.text(0.04, 0.93, f"{names[c]}\nEMD {g(s, T, 'emd_' + c):.3f}\n(floor {float(z['floor/emd_' + c]):.3f})",
                        transform=pdf_ax.transAxes, va="top", fontsize=8)
            if b == len(BEST) - 1 and r == 1:
                pdf_ax.set_xlabel("Wind speed component (m/s)")
            if b == 0 and r == 0:
                pdf_ax.set_title("Wind PDF (1-year mean)")
        if b == 0:
            ke_ax.set_title(f"Column-KE Spectrum\n(1-year mean)\n{xs:.0f}M NSP · $T$={T:g}", fontsize=10)
    fig.colorbar(images["u300"], ax=fig.axes[1::3] if False else [ax for ax in fig.axes if ax.images],
                 orientation="horizontal", fraction=0.03, pad=0.01, label="Wind (m/s)", aspect=40)
    h, l = fig.axes[0].get_legend_handles_labels()
    top_legend(fig, h, l, 3)
    save(fig, out, "era5_best_cells_old")  # paper version: plot_era5_paper.py
    plt.close(fig)
    print(f"select = {a.select}")
    for s in sizes:
        print(f"{s}: {x[sizes.index(s)]:.0f}M CE {float(z[f'{s}/val_ce']):.3f}  T*={Ts[s]:g} (other {To[s]:g})  "
              f"EMD {g(s, Ts[s], 'emd'):.4f}  kecol {g(s, Ts[s], 'kecol'):.3f} (T=1 {g(s, 1.0, 'kecol'):.3f}) plan {g(s, Ts[s], 'kecol_plan'):.2f}  tend {g(s, Ts[s], 'tend'):.3f}  KE300 {g(s, Ts[s], 'ke300'):.3f}  "
              f"plan {g(s, Ts[s], 'tend_plan'):.2f} | T=1: EMD {g(s, 1.0, 'emd'):.4f} tend {g(s, 1.0, 'tend'):.3f}")


if __name__ == "__main__":
    main()
