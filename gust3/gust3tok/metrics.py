"""Reported metrics (TOKENIZER_SPEC.md sections 8, 9 and 12).

All accumulate on the device over batches, then ``finalize`` returns numpy results.

* RMSE per channel in physical units, area-weighted: sqrt of the area-weighted mean
  squared error over all grid points and frames.
* Zonal power spectrum: FFT along longitude per latitude row, power averaged over rows with
  the area weights and over frames, per channel, physical units. Logged as the ratio of
  reconstruction to truth by zonal wavenumber.
* Tail quantiles (0.1, 1, 99, 99.9 %): pooled over grid points and frames, area-weighted,
  per channel. Computed from area-weighted histograms in standardized space (65,536 bins
  over [-40, 40] standard deviations, 0.0012 sd per bin), then mapped to physical units.
  The map is monotone, so quantiles commute with it.
* Code usage per scale and code: counts of each id; share of ids used; entropy in bits.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .data import PRECIP, physical_to_standardized, standardized_to_physical

QUANTILES = (0.001, 0.01, 0.99, 0.999)
HIST_BINS = 65536
HIST_RANGE = 40.0


def _hist(xs, w_lat):
    """xs (B, C, H, W) standardized -> area-weighted counts (C, HIST_BINS)."""
    B, C, H, W = xs.shape
    idx = jnp.clip(((xs + HIST_RANGE) / (2 * HIST_RANGE) * HIST_BINS).astype(jnp.int32),
                   0, HIST_BINS - 1)
    w = jnp.broadcast_to(w_lat[None, None, :, None], xs.shape)
    idx = jnp.moveaxis(idx, 1, 0).reshape(C, -1)
    w = jnp.moveaxis(w, 1, 0).reshape(C, -1)
    return jax.vmap(lambda i, ww: jnp.zeros(HIST_BINS, jnp.float32).at[i].add(ww))(idx, w)


def _spectrum(p, w_lat):
    """p (B, C, H, W) physical -> area-weighted zonal power (C, W//2+1), summed over B."""
    f = jnp.fft.rfft(p, axis=-1)
    pw = (jnp.abs(f) ** 2) / p.shape[-1]
    return jnp.einsum("bchk,h->ck", pw, w_lat) / p.shape[-2]


@jax.jit
def _batch_stats(recon_std, truth_phys, mean, std, w_lat):
    """recon_std (B, 36, H, W) standardized float32; truth_phys (B, 36, H, W) float32."""
    rp = standardized_to_physical(recon_std, mean, std, xp=jnp)
    ts = physical_to_standardized(truth_phys, mean, std, xp=jnp)
    err = (rp - truth_phys) ** 2
    se_phys = jnp.einsum("bchw,h->c", err, w_lat) / (err.shape[-1] * err.shape[-2])
    errs = (recon_std - ts) ** 2
    se_std = jnp.einsum("bchw,h->c", errs, w_lat) / (errs.shape[-1] * errs.shape[-2])
    return dict(se_phys=se_phys, se_std=se_std,
                spec_truth=_spectrum(truth_phys, w_lat), spec_recon=_spectrum(rp, w_lat),
                hist_truth=_hist(ts, w_lat), hist_recon=_hist(recon_std, w_lat))


class FieldMetrics:
    def __init__(self, mean, std, w_lat, channels):
        self.mean = jnp.asarray(mean, jnp.float32)
        self.std = jnp.asarray(std, jnp.float32)
        self.mean_np, self.std_np = np.asarray(mean), np.asarray(std)
        self.w = jnp.asarray(w_lat, jnp.float32)
        self.channels = list(channels)
        self.acc = None
        self.n = 0

    def update(self, recon_std, truth_phys):
        s = _batch_stats(jnp.asarray(recon_std, jnp.float32), jnp.asarray(truth_phys, jnp.float32),
                         self.mean, self.std, self.w)
        self.acc = s if self.acc is None else jax.tree.map(jnp.add, self.acc, s)
        self.n += recon_std.shape[0]

    def _quantiles(self, hist):
        cdf = np.cumsum(hist, axis=1)
        cdf = cdf / cdf[:, -1:]
        edges = np.linspace(-HIST_RANGE, HIST_RANGE, HIST_BINS + 1)
        out = np.zeros((hist.shape[0], len(QUANTILES)))
        for c in range(hist.shape[0]):
            for j, q in enumerate(QUANTILES):
                out[c, j] = np.interp(q, np.concatenate([[0], cdf[c]]), edges)
        # standardized -> physical (per channel, monotone)
        z = out[:, :, None].transpose(1, 0, 2)[..., None]            # (Q, C, 1, 1)
        return standardized_to_physical(z, self.mean_np, self.std_np)[..., 0, 0].T  # (C, Q)

    def finalize(self):
        a = jax.tree.map(np.asarray, self.acc)
        n = self.n
        res = {
            "n_frames": n,
            "rmse_phys": np.sqrt(a["se_phys"] / n),
            "rmse_std": np.sqrt(a["se_std"] / n),
            "spec_truth": a["spec_truth"] / n,
            "spec_recon": a["spec_recon"] / n,
            "q_truth": self._quantiles(a["hist_truth"]),
            "q_recon": self._quantiles(a["hist_recon"]),
        }
        res["spec_ratio"] = res["spec_recon"] / np.maximum(res["spec_truth"], 1e-30)
        return res


class CodeUsage:
    """Counts of each id, per scale and per code."""

    def __init__(self, ladder, code_sizes, code_names):
        self.ladder, self.sizes, self.names = ladder, code_sizes, code_names
        self.counts = [[np.zeros(sz, np.int64) for sz in code_sizes] for _ in ladder]

    def update(self, ids):
        """ids: per scale, tuple per code of (B, h, w) int arrays."""
        for k, idk in enumerate(ids):
            for c, a in enumerate(idk):
                self.counts[k][c] += np.bincount(np.asarray(a).reshape(-1).astype(np.int64),
                                                 minlength=self.sizes[c])[: self.sizes[c]]

    def finalize(self):
        out = {}
        for k, (h, w) in enumerate(self.ladder):
            for c, name in enumerate(self.names):
                cnt = self.counts[k][c]
                p = cnt / max(cnt.sum(), 1)
                nz = p[p > 0]
                out[f"usage/s{k}_{h}x{w}/{name}/share_used"] = float((cnt > 0).mean())
                out[f"usage/s{k}_{h}x{w}/{name}/entropy_bits"] = float(-(nz * np.log2(nz)).sum())
                out[f"usage/s{k}_{h}x{w}/{name}/size_bits"] = float(np.log2(self.sizes[c]))
        for c, name in enumerate(self.names):
            tot = sum(self.counts[k][c] for k in range(len(self.ladder)))
            p = tot / max(tot.sum(), 1)
            nz = p[p > 0]
            out[f"usage/all/{name}/share_used"] = float((tot > 0).mean())
            out[f"usage/all/{name}/entropy_bits"] = float(-(nz * np.log2(nz)).sum())
        return out


def area_mse_per_channel(y, x, w_lat):
    """Area-weighted mean squared error per channel, over (..., C, H, W) -> (C,)."""
    d = (y.astype(jnp.float32) - x.astype(jnp.float32)) ** 2 * w_lat[:, None]
    axes = tuple(i for i in range(d.ndim) if i != d.ndim - 3)
    return jnp.mean(d, axis=axes)


def area_mse(y, x, w_lat):
    """Area-weighted mean squared error over (…, C, H, W), equal weight per channel."""
    d = (y.astype(jnp.float32) - x.astype(jnp.float32)) ** 2
    return jnp.mean(d * w_lat[:, None])


# ---------------------------------------------------------------- plots


MAP_CHANNELS = ("z500", "t850", "u850", "v850", "t2m", "msl", "tp6h_log", "tcwv", "u10", "t1000")


UNITS = {"z": "m2/s2", "t": "K", "u": "m/s", "v": "m/s", "msl": "Pa", "tp6h": "m",
         "tcwv": "kg/m2"}


def _unit(name):
    if name in UNITS:
        return UNITS[name]
    return UNITS.get(name.rstrip("0123456789").replace("2m", ""), "")


def plot_maps(truth_phys, recon_phys, channels, frame_ids, names=MAP_CHANNELS, outline=None,
              title=""):
    """One figure per frame: rows = channels, columns = truth, reconstruction, difference.

    ``outline``: (256, 512) land-sea mask; its 0.5 contour is drawn on every panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = []
    idx = [channels.index(n) for n in names if n in channels]
    for b, fr in enumerate(frame_ids):
        fig, ax = plt.subplots(len(idx), 3, figsize=(15, 2.6 * len(idx)), squeeze=False)
        for r, c in enumerate(idx):
            t, y = truth_phys[b, c], recon_phys[b, c]
            if channels[c].startswith("tp6h"):          # precipitation: mm, log-ish scale
                t, y = 1e3 * np.asarray(t), 1e3 * np.asarray(y)
            lo, hi = np.percentile(t, [0.5, 99.5])
            d = y - t
            dm = max(np.percentile(np.abs(d), 99.5), 1e-12)
            for j, (img, kw) in enumerate([(t, dict(vmin=lo, vmax=hi, cmap="viridis")),
                                           (y, dict(vmin=lo, vmax=hi, cmap="viridis")),
                                           (d, dict(vmin=-dm, vmax=dm, cmap="RdBu_r"))]):
                im = ax[r, j].imshow(img, origin="lower", aspect="auto", **kw)
                if outline is not None:
                    ax[r, j].contour(outline, levels=[0.5], colors="k", linewidths=0.5,
                                     origin="lower")
                ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
                fig.colorbar(im, ax=ax[r, j], fraction=0.02)
            name = channels[c].replace("_log", "")
            unit = "mm" if name.startswith("tp6h") else _unit(name)
            ax[r, 0].set_ylabel(f"{name} [{unit}]" if unit else name)
        ax[0, 0].set_title(f"truth (frame {fr}) {title}"); ax[0, 1].set_title("reconstruction")
        ax[0, 2].set_title("reconstruction - truth")
        fig.tight_layout()
        figs.append(fig)
    return figs


def plot_spectra(res, channels, names=MAP_CHANNELS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    idx = [channels.index(n) for n in names if n in channels]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    k = np.arange(res["spec_ratio"].shape[1])
    for c in idx:
        ax[0].loglog(k[1:], res["spec_truth"][c, 1:] / res["spec_truth"][c, 1], "-", lw=1, label=channels[c])
        ax[1].semilogx(k[1:], res["spec_ratio"][c, 1:], lw=1, label=channels[c])
    ax[0].set_title("truth zonal power (normalized at k=1)"); ax[0].set_xlabel("zonal wavenumber")
    ax[1].axhline(1, color="k", lw=0.5); ax[1].set_title("reconstruction / truth power")
    ax[1].set_xlabel("zonal wavenumber"); ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig
