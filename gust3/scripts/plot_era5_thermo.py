#!/usr/bin/env python3
"""ERA5 best-cells figure for temperature and moisture (companion of era5_best_cells, which shows the winds):
smallest / middle / largest NSP size at its most stable T, one row per variable: the field (trajectory 0, step 1095),
its one-year mean zonal power spectrum (ERA5 / tokenizer recon / rollout) and its one-year pixel PDF.
Same T selection as scripts/plot_era5_supplement.py --select stable.

    python scripts/plot_era5_thermo.py analysis/era5_supp/era5_supp.npz analysis/era5_supp/final [--vars t850,tcwv]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "lucie"))
from plot_gust_supplement import BLUE, GREEN, GREY, ORANGE, SKY, VERMILLION, save, style, top_legend  # noqa: E402

BEST = ["s31", "s73", "s139"]
# var: (label, unit, scale, offset, cmap, vmin, vmax, pdf xlim)
VARS = {"t850": ("$T$ 850 hPa", "°C", 1.0, -273.15, "RdYlBu_r", -35, 30, (-40, 30)),
        "t2m": ("2 m temperature", "°C", 1.0, -273.15, "RdYlBu_r", -45, 35, (-55, 45)),
        "tcwv": ("Total column water vapour", "kg m$^{-2}$", 1.0, 0.0, "YlGnBu", 0, 65, (0, 70)),
        "z500": ("$z$ 500 hPa", "dam", 1 / 98.0665, 0.0, "viridis", 490, 590, (470, 600))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--vars", default="t850,tcwv")
    a = ap.parse_args()
    z = np.load(a.data); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    style(plt)
    sizes = list(z["sizes"]); temps = [float(t) for t in z["temps"]]
    x = np.array([z[f"{s}/params"] / 1e6 for s in sizes])
    g = lambda s, T, k: float(z[f"{s}/T{T:g}/{k}"])  # noqa: E731
    Ts = {s: min(temps, key=lambda T: (g(s, T, "jumpy"), abs(g(s, T, "tend_energy") - 1.0))) for s in sizes}
    vars_ = a.vars.split(",")
    lat = z["lat"]; lsm = z["lsm"]; W = lsm.shape[1]
    flip = lat[0] > lat[-1]
    prep = lambda f: np.roll(f[::-1] if flip else f, W // 2, axis=-1)  # noqa: E731
    lon = np.linspace(-180, 180, W, endpoint=False); latc = np.sort(lat)

    nr = len(BEST) * len(vars_)
    fig = plt.figure(figsize=(12, 2.35 * nr + 1.2), layout="constrained")
    gs = fig.add_gridspec(nr, 3, width_ratios=[1.5, 1.0, 1.0])
    images = {}
    for b, s in enumerate(BEST):
        T = Ts[s]; xs = x[sizes.index(s)]
        for r, c in enumerate(vars_):
            lab, unit, sc, of, cmap, vmin, vmax, xlim = VARS[c]
            row = b * len(vars_) + r
            last = row == nr - 1
            fa = fig.add_subplot(gs[row, 0]); sa = fig.add_subplot(gs[row, 1]); pa = fig.add_subplot(gs[row, 2])
            images[c] = fa.imshow(prep(z[f"{s}/T{T:g}/map_{c}"] * sc + of), origin="lower", extent=[-180, 180, -90, 90],
                                  cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
            fa.contour(lon, latc, prep(lsm), levels=[0.5], colors="k", linewidths=0.4, alpha=0.6)
            fa.set_title(f"{xs:.0f}M NSP · $T$={T:g} · {lab} · $t$={int(z['snap_step'])}", fontsize=9)
            fa.set_xticks([-180, -90, 0, 90, 180], ["180°", "90°W", "0°", "90°E", "180°"] if last else [""] * 5)
            fa.set_yticks([-45, 0, 45], ["45°S", "0°", "45°N"]); fa.grid(False)
            cb = fig.colorbar(images[c], ax=fa, shrink=0.9, pad=0.01, aspect=15)
            cb.set_label(unit, fontsize=8); cb.ax.tick_params(labelsize=7.5)

            kt, kf, kr = (z[f"{s}/T{T:g}/spec_{c}_{src}"] for src in ("truth", "floor", "roll"))
            k = np.arange(1, len(kt))
            sa.loglog(k, kt[1:], color="k", lw=2, label="ERA5")
            sa.loglog(k, kf[1:], color=GREY, ls="--", lw=1.4, label="Tokenizer recon")
            sa.loglog(k, kr[1:], color=GREEN, lw=1.8, label="Rollout (most stable $T$)")
            sa.set_ylabel("Power", fontsize=9)
            sa.text(0.04, 0.05, f"{lab}\nrel. $L_2$ {g(s, T, 'spec_' + c):.2f} (floor {g(s, T, 'spec_' + c + '_floorerr'):.2f})",
                    transform=sa.transAxes, fontsize=8)
            if row == 0:
                sa.set_title("Zonal Spectrum (1-year mean)")
            if last:
                sa.set_xlabel("Zonal Wavenumber $k$")

            bins = z[f"bins_{c}"]; bc = 0.5 * (bins[1:] + bins[:-1]) * sc + of; dw = np.diff(bins) * sc
            for src, color, ls, lw in (("truth", "k", "-", 2), ("floor", GREY, "--", 1.4)):
                h = z[f"{src}/hist_{c}"]; pa.plot(bc, h / h.sum() / dw, color=color, ls=ls, lw=lw)
            h = z[f"{s}/T{T:g}/hist_{c}"]; pa.plot(bc, h / h.sum() / dw, color=GREEN, lw=1.8)
            pa.set_xlim(*xlim); pa.set_ylabel("Density", fontsize=9)
            pa.text(0.04, 0.93, f"{lab}\nEMD {g(s, T, 'emd_' + c):.3f}\n(floor {float(z['floor/emd_' + c]):.3f})",
                    transform=pa.transAxes, va="top", fontsize=8)
            if row == 0:
                pa.set_title("Pixel PDF (1-year mean)")
            if last:
                pa.set_xlabel("Value (units as in the colour bar)")
    h, l = fig.axes[1].get_legend_handles_labels()
    top_legend(fig, h, l, 3)
    name = "era5_best_cells_" + "_".join(vars_)
    save(fig, out, name)
    plt.close(fig)

    # Scaling laws for these variables: held-out CE against each variable's rollout spectral error and EMD.
    colors = {"t850": VERMILLION, "t2m": ORANGE, "tcwv": BLUE, "z500": SKY}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    axes[0].plot(x, [z[f"{s}/val_ce"] for s in sizes], "o-", color="k")
    axes[0].set_title("Single-Step Law"); axes[0].set_ylabel("Teacher-Forced CE per Token (nats, held-out)")
    handles, labels = [], []
    for c in vars_:
        lab, col = VARS[c][0], colors[c]
        (h,) = axes[1].plot(x, [g(s, Ts[s], "spec_" + c) for s in sizes], "o-", color=col)
        axes[1].axhline(np.median([g(s, Ts[s], "spec_" + c + "_floorerr") for s in sizes]), color=col, ls=":", lw=1.3)
        axes[2].plot(x, [g(s, Ts[s], "emd_" + c) for s in sizes], "o-", color=col)
        axes[2].axhline(float(z["floor/emd_" + c]), color=col, ls=":", lw=1.3)
        handles.append(h); labels.append(lab)
    handles.append(plt.Line2D([], [], color=GREY, ls=":", lw=1.3)); labels.append("Tokenizer floor")
    axes[1].set_title("Rollout Law: Spectrum"); axes[1].set_ylabel("Zonal Spectral Error\n(rel. $L_2$, most stable $T$, 1 yr)")
    axes[2].set_title("Rollout Law: Pixel PDF"); axes[2].set_ylabel("Pixel EMD vs. ERA5\n(most stable $T$, 1 yr)")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xticks(x, [f"{v:.0f}" for v in x]); ax.minorticks_off()
        ax.set_xlabel("NSP Params (M)")
    for ax in axes[1:]:
        ax.set_ylim(0, None)
    top_legend(fig, handles, labels, len(handles))
    save(fig, out, "era5_scaling_laws_" + "_".join(vars_))
    plt.close(fig)
    # All rollout scaling laws in one figure: CE, then every rollout spectrum, then every pixel EMD.
    spec = [("kecol", "kecol_floor", "Column KE (winds)", GREEN),
            ("spec_t850", "spec_t850_floorerr", "$T$ 850 hPa", VERMILLION),
            ("spec_tcwv", "spec_tcwv_floorerr", "Total column water vapour", BLUE)]
    emd = [("emd_u300", "u300", "$u$ 300 hPa", GREEN, "-"), ("emd_v300", "v300", "$v$ 300 hPa", GREEN, "--"),
           ("emd_t850", "t850", "$T$ 850 hPa", VERMILLION, "-"), ("emd_tcwv", "tcwv", "Total column water vapour", BLUE, "-"),
           ("emd", None, "Median over all 36 channels", "k", "-")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), layout="constrained")
    axes[0].plot(x, [z[f"{s}/val_ce"] for s in sizes], "o-", color="k")
    axes[0].set_title("Single-Step Law"); axes[0].set_ylabel("Teacher-Forced CE per Token (nats, held-out)")
    for key, fkey, lab, col in spec:
        axes[1].plot(x, [g(s, Ts[s], key) for s in sizes], "o-", color=col, label=lab)
        axes[1].axhline(np.median([g(s, Ts[s], fkey) for s in sizes]), color=col, ls=":", lw=1.2)
    for key, c, lab, col, ls in emd:
        axes[2].plot(x, [g(s, Ts[s], key) for s in sizes], marker="o", ls=ls, color=col, label=lab)
        fl = float(z[f"floor/emd_{c}"]) if c else np.median([g(s, Ts[s], "emd_floor") for s in sizes])
        axes[2].axhline(fl, color=col, ls=":", lw=1.2)
    axes[1].set_title("Rollout Law: Zonal Spectra"); axes[1].set_ylabel("Spectral Error (rel. $L_2$, $k \\geq 1$)")
    axes[2].set_title("Rollout Law: Pixel PDFs"); axes[2].set_ylabel("Pixel EMD vs. ERA5 (standardized)")
    for ax in axes:
        ax.set_xscale("log"); ax.set_xticks(x, [f"{v:.0f}" for v in x]); ax.minorticks_off()
        ax.set_xlabel("NSP Params (M)")
    for ax in axes[1:]:
        ax.set_ylim(0, None)
    L = lambda col, ls="-", m="o": plt.Line2D([], [], color=col, ls=ls, marker=m, lw=1.8)  # noqa: E731
    top_legend(fig, [L(GREEN), L(GREEN, "--"), L(VERMILLION), L(BLUE), L("k"), L(GREY, ":", None)],
               ["Winds (column KE spectrum; $u$ 300 hPa EMD)", "$v$ 300 hPa EMD", "$T$ 850 hPa",
                "Total column water vapour", "Median EMD over all 36 channels", "Tokenizer floor (per variable)"], 3)
    save(fig, out, "era5_scaling_laws_all")
    plt.close(fig)
    for s in sizes:
        print(s, f"T={Ts[s]:g}", "  ".join(f"{c}: spec {g(s, Ts[s], 'spec_' + c):.3f} EMD {g(s, Ts[s], 'emd_' + c):.3f}"
                                          for c in VARS))


if __name__ == "__main__":
    main()
