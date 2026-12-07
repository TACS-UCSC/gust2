#!/usr/bin/env python3
"""ERA5 paper figures, drawn one way and worded like the LUCIE supplement (scripts/lucie/plot_gust_supplement.py):
  era5_best_cells_winds    u / v 300 hPa: field, time-averaged KE spectrum (column, 200-1000 hPa), pixel distributions
  era5_best_cells_thermo   T 850 hPa / total column water vapour: field, time-averaged spectrum, pixel distribution
  era5_scaling_laws        the single-step law, every rollout spectrum (KE, T 850 hPa, TCWV) in one panel and every
                           rollout pixel EMD (u / v 300 hPa, T 850 hPa, TCWV) in another
Smallest / middle / largest size, each at its read T* (the token-only stability read, gust3ar.token_stability:
the coldest T with no trajectory's 30-day fine-scale entropy > 0.8 nats below the training target; identical to
the decoded most-stable T). Field: trajectory 0 at t = 1095 (6 h steps). Spectra and distributions: one-year mean.
Spectra are normalized by the ERA5 spectrum's total power; rel. L2 over k >= 1.

    python scripts/plot_era5_paper.py analysis/era5_supp/era5_supp.npz analysis/era5_supp/final
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "lucie"))
from plot_gust_supplement import BLUE, GREEN, GREY, SKY, VERMILLION, save, style, top_legend  # noqa: E402

BEST = ["s31", "s73", "s139"]
# var: (label, axis label, offset, cmap, vmin, vmax, pdf xlim, pdf bins key or None for the 1 m/s wind bins)
# Safe for red-green colour blindness (deutan / protan) with LUCIE's hues: red-blue maps (red vs blue survives both),
# a sequential map for water vapour; line colours checked with the dataviz CVD validator (Okabe-Ito set, worst
# all-pairs deutan Delta E 11) and every line also carries its own marker and an end label.
VARS = {"u300": ("$u$ 300 hPa", "Wind (m/s)", 0.0, "RdBu_r", -50, 50, (-60, 60)),
        "v300": ("$v$ 300 hPa", "Wind (m/s)", 0.0, "RdBu_r", -50, 50, (-40, 40)),
        "t850": ("$T$ 850 hPa", "Temperature (K)", 0.0, "RdBu_r", 240, 300, (230, 305)),
        "tcwv": ("Total column water vapour", "Water Vapour (kg m$^{-2}$)", 0.0, "YlGnBu", 0, 65, (0, 70))}
# reference / rollout curves: (colour, line style, width)
# LUCIE's curves (ERA5 black, tokenizer recon grey dashed, rollout green); the recon grey is lightened to #b4b4b4,
# which separates it from the rollout green under deutan / protan vision (Delta E 12; LUCIE's #7f7f7f gives 3.3).
REF = {"truth": ("k", "-", 2.0), "floor": ("#b4b4b4", "--", 1.5), "roll": (GREEN, "-", 1.8)}
SPEC = {"winds": ("kecol", "kecol_floor", "ke_spec_{src}", "KE"),
        "t850": ("spec_t850", "spec_t850_floorerr", "spec_t850_{src}", "$T$ 850 hPa"),
        "tcwv": ("spec_tcwv", "spec_tcwv_floorerr", "spec_tcwv_{src}", "Water vapour")}


def load(path):
    z = np.load(path)
    sizes = list(z["sizes"]); temps = [float(t) for t in z["temps"]]
    g = lambda s, T, k: float(z[f"{s}/T{T:g}/{k}"])  # noqa: E731
    Ts = {s: min(temps, key=lambda T: (g(s, T, "jumpy"), abs(g(s, T, "tend_energy") - 1.0))) for s in sizes}
    x = {s: z[f"{s}/params"] / 1e6 for s in sizes}
    return z, sizes, g, Ts, x


def best_cells(z, g, Ts, x, rows_vars, spectra, out, name):
    """Two rows per model; spectra = one shared spectrum spanning both rows ('winds') or one per row."""
    lat = z["lat"]; lsm = z["lsm"]; W = lsm.shape[1]
    flip = lat[0] > lat[-1]
    prep = lambda f: np.roll(f[::-1] if flip else f, W // 2, axis=-1)  # noqa: E731
    lon = np.linspace(-180, 180, W, endpoint=False); latc = np.sort(lat)
    nr = 2 * len(BEST)
    fig = plt.figure(figsize=(11.5, 2.45 * nr + 1.6), layout="constrained")
    gs = fig.add_gridspec(nr + 1, 3, width_ratios=[1.45, 1.0, 1.0], height_ratios=[1] * nr + [0.12])
    images = {}
    for b, s in enumerate(BEST):
        T = Ts[s]
        for r, c in enumerate(rows_vars):
            lab, unit, of, cmap, vmin, vmax, xlim = VARS[c]
            row = 2 * b + r; last = row == nr - 1
            fa = fig.add_subplot(gs[row, 0]); pa = fig.add_subplot(gs[row, 2])
            images[c] = fa.imshow(prep(z[f"{s}/T{T:g}/map_{c}"] + of), origin="lower", extent=[-180, 180, -90, 90],
                                  cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
            fa.contour(lon, latc, prep(lsm), levels=[0.5], colors="k", linewidths=0.5, alpha=0.8)
            fa.set_title(f"{x[s]:.0f}M NSP · $T$={T:g} · $t$={int(z['snap_step'])} · {lab}", fontsize=10)
            fa.set_xticks([-180, -90, 0, 90, 180], ["180°", "90°W", "0°", "90°E", "180°"] if last else [""] * 5)
            fa.set_yticks([-45, 0, 45], ["45°S", "0°", "45°N"]); fa.grid(False)
            # pixel distribution
            if c in ("u300", "v300"):
                bins = z["bins"]
            else:
                bins = z[f"bins_{c}"]
            bc = 0.5 * (bins[1:] + bins[:-1]) + of; dw = np.diff(bins)
            for src in ("truth", "floor"):
                color, ls, lw = REF[src]
                h = z[f"{src}/hist_{c}"]; pa.plot(bc, h / h.sum() / dw, color=color, ls=ls, lw=lw)
            color, ls, lw = REF["roll"]
            h = z[f"{s}/T{T:g}/hist_{c}"]; pa.plot(bc, h / h.sum() / dw, color=color, ls=ls, lw=lw)
            pa.set_xlim(*xlim); pa.set_ylabel("Density")
            pa.text(0.04, 0.93, f"{lab}\nEMD {g(s, T, 'emd_' + c):.3f}\n(floor {float(z['floor/emd_' + c]):.3f})",
                    transform=pa.transAxes, va="top", fontsize=8.5)
            pa.set_xlabel(unit if (last or rows_vars[0] != rows_vars[1] and c != "u300") and
                          (last or c not in ("u300", "v300")) else "", fontsize=9)
            if row == 0:
                pa.set_title("Pixel Distribution\n(1-year mean)")
            # spectrum
            if spectra == "winds" and r == 1:
                continue
            key, fkey, skey, slab = SPEC["winds" if spectra == "winds" else c]
            sa = fig.add_subplot(gs[row:row + 2, 1] if spectra == "winds" else gs[row, 1])
            kt, kf, kr = (z[f"{s}/T{T:g}/{skey.format(src=src)}"] for src in ("truth", "floor", "roll"))
            nrm = kt.sum(); k = np.arange(1, len(kt))
            for arr, src, lab in ((kt, "truth", "ERA5"), (kf, "floor", "Tokenizer recon"),
                                  (kr, "roll", "Rollout (read $T^*$)")):
                color, ls, lw = REF[src]
                sa.loglog(k, arr[1:] / nrm, color=color, ls=ls, lw=lw, label=lab)
            sa.set_ylabel("$E(k)$ (normalized)" if spectra == "winds" else "Power (normalized)")
            sa.text(0.04, 0.05, f"{slab} rel. $L_2$ {g(s, T, key):.2f} (floor {g(s, T, fkey):.2f})",
                    transform=sa.transAxes, fontsize=8.5)
            if row == 0:
                sa.set_title("Time-Averaged KE Spectrum\n(1-year mean)" if spectra == "winds"
                             else "Time-Averaged Spectrum\n(1-year mean)")
            if row + (2 if spectra == "winds" else 1) >= nr:
                sa.set_xlabel("Zonal Wavenumber $k$")
    for j, c in enumerate(dict.fromkeys(VARS[v][1] for v in rows_vars)):
        v = next(v for v in rows_vars if VARS[v][1] == c)
        cax = fig.add_subplot(gs[nr, 0]) if j == 0 else fig.add_subplot(gs[nr, 1 + (j - 1)])
        fig.colorbar(images[v], cax=cax, orientation="horizontal", label=c)
    h, l = fig.axes[2].get_legend_handles_labels() if spectra == "winds" else fig.axes[2].get_legend_handles_labels()
    sp = next(ax for ax in fig.axes if ax.get_legend_handles_labels()[0])
    top_legend(fig, *sp.get_legend_handles_labels(), 3)
    save(fig, out, name)
    plt.close(fig)


def scaling(z, sizes, g, Ts, x, out):
    """Single-step law, then every rollout spectrum in one panel and every rollout pixel EMD in another."""
    xs = np.array([x[s] for s in sizes])
    # variable: (legend label, colour, marker)
    # variable: (label, short label, colour, marker, line style); markers + line styles carry identity without hue
    sty = {"ke": ("KE (column, 200–1000 hPa)", "KE", GREEN, "o", "-"),
           "u300": ("$u$ 300 hPa", "$u$300", GREEN, "o", "-"),
           "v300": ("$v$ 300 hPa", "$v$300", SKY, "s", "-"),
           "t850": ("$T$ 850 hPa", "$T$850", VERMILLION, "^", "-"),
           "tcwv": ("Total column water vapour", "TCWV", BLUE, "D", "-")}
    xr = xs[-1] * 1.32                                           # floors: hollow marker at the right margin

    def draw(ax, v, ys, floor, dx):
        lab, short, col, mk, ls = sty[v]
        ax.plot(xs, ys, marker=mk, ls=ls, color=col, label=lab, ms=6)
        ax.plot([xs[0], xr * dx], [floor, floor], ls=":", color=col, lw=1.3)
        ax.plot([xr * dx], [floor], marker=mk, mfc="white", mec=col, mew=1.4, ms=6, ls="none")
        ax.annotate(short, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5)
    spec = [("ke", "kecol", "kecol_floor"), ("t850", "spec_t850", "spec_t850_floorerr"),
            ("tcwv", "spec_tcwv", "spec_tcwv_floorerr")]
    emd = ["u300", "v300", "t850", "tcwv"]
    fig, (ce, sa, ea) = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
    ce.plot(xs, [z[f"{s}/val_ce"] for s in sizes], "o-", color="k")
    ce.set_title("Single-Step Law"); ce.set_ylabel("Teacher-Forced CE per Token (nats, held-out)")
    for i, (v, key, fkey) in enumerate(spec):
        draw(sa, v, [g(s, Ts[s], key) for s in sizes], np.median([g(s, Ts[s], fkey) for s in sizes]), 1 + 0.06 * i)
    for i, v in enumerate(emd):
        draw(ea, v, [g(s, Ts[s], "emd_" + v) for s in sizes], float(z[f"floor/emd_{v}"]), 1 + 0.06 * i)
    sa.set_title("Rollout Law: Spectra"); sa.set_ylabel("Spectral Error (rel. $L_2$, read $T^*$, 1 yr)")
    ea.set_title("Rollout Law: Pixel Distributions"); ea.set_ylabel("Rollout EMD (read $T^*$, $N=32$, 1 yr)")
    for ax in (ce, sa, ea):
        ax.set_xscale("log"); ax.set_xticks(xs, [f"{v:.0f}" for v in xs]); ax.minorticks_off()
        ax.set_xlabel("NSP Params (M)")
    for ax in (sa, ea):
        ax.set_xlim(xs[0] * 0.9, xr * 1.3)
    for ax in (sa, ea):
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    top_legend(fig, [plt.Line2D([], [], color="k", marker="o"),
                     plt.Line2D([], [], color=GREY, ls=":", lw=1.3, marker="o", mfc="white", mec=GREY)],
               ["ERA5 0.7°, FSQ tokenizer", "Tokenizer floor (dotted, hollow marker of its variable)"], 2)
    save(fig, out, "era5_scaling_laws")
    plt.close(fig)


def main():
    z, sizes, g, Ts, x = load(sys.argv[1])
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    style(plt)
    best_cells(z, g, Ts, x, ["u300", "v300"], "winds", out, "era5_best_cells_winds")
    best_cells(z, g, Ts, x, ["t850", "tcwv"], "each", out, "era5_best_cells_thermo")
    scaling(z, sizes, g, Ts, x, out)
    print("read T*:", Ts)


if __name__ == "__main__":
    main()
