#!/usr/bin/env python3
"""The ERA5 tokenizer figure: one validation frame (2017-01-01 00 UTC) through the v9 FSQ tokenizer.
Top: the frame's token ids at the six scales (1x2 ... 32x32, 1,706 tokens, 4,375-code vocabulary).
Below: ERA5, the tokenizer reconstruction (decoded true tokens, the rollouts' floor) and the difference, for
z500, t2m, u300 and tcwv. Data: gust3ar.tokenizer_sample.

    python scripts/plot_tokenizer_sample.py analysis/era5_supp/tokenizer_sample.npz analysis/era5_supp/final
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "lucie"))
from plot_gust_supplement import save, style  # noqa: E402

# channel: (label, unit, scale, offset, cmap, diff limit)
CH = {"z500": ("$z$ 500 hPa", "dam", 1 / 98.0665, 0.0, "viridis", 6),
      "t2m": ("2 m temperature", "°C", 1.0, -273.15, "RdYlBu_r", 6),
      "u300": ("$u$ 300 hPa", "m s$^{-1}$", 1.0, 0.0, "RdBu_r", 15),
      "tcwv": ("Total column water vapour", "kg m$^{-2}$", 1.0, 0.0, "YlGnBu", 10)}


def main():
    z = np.load(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    style(plt)
    plt.rcParams["axes.grid"] = False
    lat = z["lat"]; lsm = z["lsm"]; W = lsm.shape[1]
    flip = lat[0] > lat[-1]
    prep = lambda a: np.roll(a[::-1] if flip else a, a.shape[-1] // 2, axis=-1)  # noqa: E731
    lon = np.linspace(-180, 180, W, endpoint=False); latc = np.sort(lat)
    wts = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, W))
    chans = list(z["channels"]); ladder = z["ladder"]

    fig = plt.figure(figsize=(12, 2.0 + 2.25 * len(chans)), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 2.25 * len(chans) / 2.0])
    taxes = top.subplots(1, len(ladder))
    rng = np.random.default_rng(0)
    lut = matplotlib.colors.ListedColormap(rng.uniform(0.15, 0.95, (4375, 3)))
    for k, ax in enumerate(taxes):
        ids = z[f"ids_{k}"]; h, w = ids.shape
        ax.imshow(prep(ids) if w > 1 else ids, cmap=lut, vmin=0, vmax=4374, interpolation="nearest",
                  extent=[-180, 180, -90, 90], aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{h}×{w}  ({h * w} tokens)", fontsize=9, fontweight="normal")
        ax.set_box_aspect(0.5)
    top.suptitle("Token ids per scale (one colour per code, 4,375 codes; 1,706 tokens per frame)",
                 fontsize=10, fontweight="bold")

    axes = bottom.subplots(len(chans), 3)
    for r, c in enumerate(chans):
        lab, unit, sc, of, cmap, dl = CH[c]
        t = z[f"truth/{c}"] * sc + of; rcn = z[f"recon/{c}"] * sc + of; d = rcn - t
        rmse = np.sqrt((wts * d ** 2).sum() / wts.sum())
        lo, hi = np.percentile(t, [0.5, 99.5])
        if cmap == "RdBu_r":
            hi = max(abs(lo), abs(hi)); lo = -hi
        for j, (f, cm, vmin, vmax, ttl) in enumerate(
                [(t, cmap, lo, hi, "ERA5"), (rcn, cmap, lo, hi, "Tokenizer reconstruction"),
                 (d, "RdBu_r", -dl, dl, f"Reconstruction − ERA5 (RMSE {rmse:.2f} {unit})")]):
            ax = axes[r, j]
            im = ax.imshow(prep(f), origin="lower", extent=[-180, 180, -90, 90], cmap=cm, vmin=vmin, vmax=vmax,
                           aspect="auto", interpolation="nearest")
            ax.contour(lon, latc, prep(lsm), levels=[0.5], colors="k", linewidths=0.3, alpha=0.5)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_box_aspect(0.5)
            ax.set_title(ttl if r == 0 or j == 2 else "", fontsize=9.5,
                         fontweight="bold" if j < 2 else "normal")
            if j == 0:
                ax.set_ylabel(lab, fontsize=9.5)
            if j in (1, 2):
                cb = bottom.colorbar(im, ax=ax if j == 2 else axes[r, :2].tolist(), shrink=0.85, pad=0.01,
                                     aspect=15)
                cb.set_label(unit, fontsize=8.5); cb.ax.tick_params(labelsize=7.5)
    save(fig, out, "era5_tokenizer_sample")
    plt.close(fig)


if __name__ == "__main__":
    main()
