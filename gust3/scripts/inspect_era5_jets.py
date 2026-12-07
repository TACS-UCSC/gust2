#!/usr/bin/env python3
"""Visual check of the jets in the ERA5 one-year rollouts: u300 and v300 of trajectory 0 at step 1095 (day ~274
from 2017-01-01) for every size at the EMD-searched T and at a stable T, beside ERA5 and the tokenizer floor on the
same date. A free rollout does not match the date's weather; the check is that the structure is realistic (jet
cores of order 30-60 m/s, wave trains), not banded or noisy.

    python scripts/inspect_era5_jets.py analysis/era5_supp/era5_supp.npz analysis/era5_supp/inspect_jets.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STABLE = {"s31": 1.3, "s48": 1.2, "s73": 1.4, "s113": 1.2, "s139": 1.2}   # the stability-aware picks (AR_SPEC)


def main():
    z = np.load(sys.argv[1])
    sizes = list(z["sizes"]); temps = [float(t) for t in z["temps"]]
    emd_T = {s: min(temps, key=lambda T: float(z[f"{s}/T{T:g}/emd"])) for s in sizes}
    lat = z["lat"]; lsm = z["lsm"]
    flip = lat[0] > lat[-1]
    rows = (lambda a: a[::-1]) if flip else (lambda a: a)  # noqa: E731
    W = lsm.shape[1]; lon = np.linspace(-180, 180, W, endpoint=False); latc = np.sort(lat)
    panels = [("ERA5", "truth/map_{c}"), ("Tokenizer floor", "floor/map_{c}")]
    for s in sizes:
        panels.append((f"{s} T={emd_T[s]:g} (EMD pick)", f"{s}/T{emd_T[s]:g}/map_{{c}}"))
        if STABLE[s] != emd_T[s]:
            panels.append((f"{s} T={STABLE[s]:g} (stable)", f"{s}/T{STABLE[s]:g}/map_{{c}}"))
    n = len(panels)
    fig, axes = plt.subplots(n, 2, figsize=(11, 2.0 * n), layout="constrained")
    for i, (title, key) in enumerate(panels):
        for j, (c, lim) in enumerate((("u300", 60), ("v300", 40))):
            ax = axes[i, j]
            f = z[key.format(c=c)]
            im = ax.imshow(np.roll(rows(f), W // 2, axis=-1), origin="lower", extent=[-180, 180, -90, 90],
                           cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
            ax.contour(lon, latc, np.roll(rows(lsm), W // 2, axis=-1), levels=[0.5], colors="k", linewidths=0.3,
                       alpha=0.5)
            ax.set_title(f"{title} · {c} · max |{c}| {np.abs(f).max():.0f} m/s", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            if i == n - 1:
                fig.colorbar(im, ax=axes[:, j].tolist(), orientation="horizontal", fraction=0.02, pad=0.01,
                             label=f"{c} (m/s)")
    fig.savefig(sys.argv[2], dpi=110)
    for s in sizes:
        print(f"{s}: EMD pick T={emd_T[s]:g}  max|u300| {np.abs(z[f'{s}/T{emd_T[s]:g}/map_u300']).max():.0f}  "
              f"stable T={STABLE[s]:g} max|u300| {np.abs(z[f'{s}/T{STABLE[s]:g}/map_u300']).max():.0f}")
    print(f"ERA5 max|u300| {np.abs(z['truth/map_u300']).max():.0f}  floor {np.abs(z['floor/map_u300']).max():.0f}")


if __name__ == "__main__":
    main()
