"""Figures for one temperature sweep (outputs of gust3ar.score in <sweep>/T*/).

    python -m gust3ar.plot_sweep --sweep $G/ar/<run>/tsweep_h360_n128

Writes <sweep>/sweep_metrics.png, sweep_spectra.png, sweep_energy.png, sweep_snapshots.png
and sweep_summary.json (one row per T).
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SPEC_CH = ("z500", "t850", "u850", "tcwv")


def load(sweep):
    rows = []
    for d in sorted(glob.glob(os.path.join(sweep, "T*"))):
        if not os.path.exists(os.path.join(d, "metrics.json")):
            continue
        m = json.load(open(os.path.join(d, "metrics.json")))
        z = np.load(os.path.join(d, "score.npz"))
        rows.append((m["temperature"], m, z))
    rows.sort(key=lambda r: r[0])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    rows = load(a.sweep)
    Ts = np.array([r[0] for r in rows])
    m0, z0 = rows[0][1], rows[0][2]
    ch = m0["channels"]
    title = a.title or os.path.basename(os.path.dirname(a.sweep.rstrip("/")))
    cmap = plt.get_cmap("coolwarm")
    col = {T: cmap(i / max(len(Ts) - 1, 1)) for i, T in enumerate(Ts)}

    # 1. Scalar metrics against T.
    med = lambda k: np.array([r[1]["median"][k] for r in rows])
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    ax[0].plot(Ts, med("emd_roll"), "o-", label="rollout vs ERA5")
    ax[0].axhline(m0["median"]["emd_floor"], color="k", ls=":", label="tokenizer floor")
    ax[0].set_ylabel("EMD (std. units, median channel)"); ax[0].legend(fontsize=8)
    ax[1].plot(Ts, med("spec_err"), "o-")
    ax[1].set_ylabel(f"|log10 power ratio| to floor, k 1-{m0['kmax']}")
    ax[2].plot(Ts, med("tail_ratio"), "o-", label=f"power k>{m0['kmax']}")
    ax[2].plot(Ts, med("energy_ratio"), "s-", label="spatial variance")
    ax[2].axhline(1, color="k", ls=":"); ax[2].set_ylabel("rollout / floor"); ax[2].legend(fontsize=8)
    ax[3].plot(Ts, [r[1]["dH_fine"] for r in rows], "o-")
    ax[3].axhline(0, color="k", ls=":")
    ax[3].set_ylabel("emitted - data entropy, finest 2 scales (nats)")
    for x in ax:
        x.set_xlabel("temperature T")
        x.grid(alpha=0.3)
    fig.suptitle(f"{title}: {m0['n_traj']} trajectories x {m0['n_steps']} steps from 2017-01-01", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(a.sweep, "sweep_metrics.png"), dpi=130, bbox_inches="tight")

    # 2. Time-mean zonal spectra, rollout / floor, per T.
    fig, ax = plt.subplots(1, len(SPEC_CH), figsize=(17, 3.6))
    for j, c in enumerate(SPEC_CH):
        i = ch.index(c)
        fl = z0["floor_spec_step"].mean(0)[i]
        tr = z0["truth_spec_step"].mean(0)[i]
        k = np.arange(len(fl))
        ax[j].semilogx(k[1:], (tr / fl)[1:], color="k", lw=1, ls="--", label="ERA5 / floor")
        for T, m, z in rows:
            ax[j].semilogx(k[1:], (z["roll_spec_step"].mean(0)[i] / fl)[1:], color=col[T], label=f"T={T:g}")
        ax[j].axhline(1, color="k", lw=0.5)
        ax[j].axvline(m0["kmax"], color="gray", ls=":", lw=0.8)
        ax[j].set_yscale("log"); ax[j].set_title(c); ax[j].set_xlabel("zonal wavenumber k")
    ax[0].set_ylabel("power / tokenizer floor"); ax[-1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(a.sweep, "sweep_spectra.png"), dpi=130, bbox_inches="tight")

    # 3. Spatial variance per step relative to the floor (median channel), per T.
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    fv = z0["floor_var"]                                         # (S, C)
    for T, m, z in rows:
        rv = z["roll_var"] / fv[None]                            # (N, S, C)
        r = np.median(rv, -1)                                    # (N, S)
        s = np.arange(1, r.shape[1] + 1)
        ax[0].plot(s, r.mean(0), color=col[T], label=f"T={T:g}")
        ax[0].fill_between(s, np.percentile(r, 5, 0), np.percentile(r, 95, 0), color=col[T], alpha=0.12)
        K = z["roll_spec_step"].shape[-1]
        kk = slice(m0["kmax"] + 1, K)
        tail = np.median(z["roll_spec_step"][:, :, kk].sum(-1) / z0["floor_spec_step"][:, :, kk].sum(-1), -1)
        ax[1].plot(s, tail, color=col[T])
    for x in ax:
        x.axhline(1, color="k", lw=0.5); x.set_xlabel("rollout step (6 h)"); x.set_yscale("log"); x.grid(alpha=0.3)
    ax[0].set_ylabel("spatial variance / floor (median channel)")
    ax[1].set_ylabel(f"power k>{m0['kmax']} / floor (median channel)")
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(a.sweep, "sweep_energy.png"), dpi=130, bbox_inches="tight")

    # 4. Snapshots at the last saved step: one row per T, plus floor and ERA5.
    sc = list(z0["snap_channels"])
    steps = list(z0["snap_steps"])
    si = len(steps) - 1
    show = [c for c in ("t850", "u850", "tcwv", "tp6h_log") if c in sc]
    nr = len(rows) + 2
    fig, ax = plt.subplots(nr, len(show), figsize=(3.3 * len(show), 1.75 * nr))
    for j, c in enumerate(show):
        ci = sc.index(c)
        ref = z0["snap_truth"][si, ci]
        lo, hi = np.percentile(ref, [1, 99])
        panels = [("ERA5", ref), ("floor", z0["snap_floor"][si, ci])] + \
                 [(f"T={T:g}", z["snap_roll"][si, ci]) for T, m, z in rows]
        for i, (lab, f) in enumerate(panels):
            ax[i, j].imshow(f[::-1], cmap="viridis", vmin=lo, vmax=hi, aspect="auto")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if j == 0:
                ax[i, j].set_ylabel(lab, fontsize=8)
            if i == 0:
                ax[i, j].set_title(f"{c}, step {steps[si]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.sweep, "sweep_snapshots.png"), dpi=110, bbox_inches="tight")

    summ = [{"T": T, **m["median"], "dH_fine": m["dH_fine"], "H_roll": m["H_roll"]} for T, m, z in rows]
    json.dump(summ, open(os.path.join(a.sweep, "sweep_summary.json"), "w"), indent=1)
    for s in summ:
        print(f"T={s['T']:<4g} EMD {s['emd_roll']:.4f}  spec {s['spec_err']:.3f}  tail {s['tail_ratio']:.2f}  "
              f"var {s['energy_ratio']:.3f}  dH {s['dH_fine']:+.3f}")


if __name__ == "__main__":
    main()
