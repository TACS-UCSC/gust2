"""Export the ERA5 (v9) counterparts of the LUCIE supplement figures to one npz (plotted by
scripts/plot_era5_supplement.py in the student's style). Winds throughout; the KE spectrum is replaced by the
column-KE 6 h tendency spectrum.

Rollouts: <run>/year_h1460_n32/T<T>/ (32 one-year trajectories from 2017-01-01; score.npz + metrics.json from
gust3ar.score / gust3ar.evaluate; spectra_0_1460.npz from gust3ar.spectra --window 0:1460, 16 trajectories).
Per size and T in TEMPS:
  emd            median over channels of the pooled pixel EMD vs ERA5 (standardized units); emd_floor the floor's
  tend           column-KE tendency spectrum rel L2 vs ERA5 (k >= 1; area-weighted global; 6 h difference of u, v
                 at 200-1000 hPa, mass-weighted, as gust3ar.spectra_report "KE col"); tend_floor the floor's
  tend_plan      rollout / floor column-KE tendency power at k 1-3
  ke300          static KE spectrum rel L2 vs ERA5, LUCIE's convention at 300 hPa (gust3ar.lucie_metrics)
  H_roll         per-scale emitted-token entropy; H_data the training data's
  tend_spec      column-KE tendency spectra (roll, floor, truth), global
  kecol          full-field column-KE spectrum (time mean, global) rel L2 vs ERA5 (k >= 1); kecol_floor the floor's;
                 kecol_plan rollout / floor power at k 1-3; ke_spec_{roll,floor,truth} the spectra
  hist_<c>       pixel histograms of WIND channels (roll; floor and truth shared) on 1 m/s bins; emd_<c>
  map_<c>        trajectory 0 at step 1095 (gust3ar.decode_snap)
  jumpy          share of trajectories (energy_trace.npz, 16) whose trailing 30-day mean column-KE tendency energy
                 ever exceeds 2x the floor's year mean (the jumpy regime); tend_energy the median over trajectories
                 of the year-mean tendency energy / floor (1 = the floor's activity)
Selection of T (by EMD or by tendency error) is left to the plotting script.

    python -m gust3ar.era5_supp_export   -> $G/ar/era5_supp.npz
"""
import json
import os

import numpy as np

from gust3tok import data as D
from gust3tok.metrics import HIST_BINS, HIST_RANGE
from .lucie_metrics import lucie_ke, rel
from .spectra_report import band, fields

G = "/opt/dlami/nvme/gust3"
SIZES = ["s31", "s48", "s73", "s113", "s139"]
TEMPS = [0.8, 1.0, 1.2, 1.3, 1.4, 1.5]
WINDS = ["u300", "v300"]
BINS = np.arange(-80, 101, 1.0)          # m/s
# temperature, moisture and height: physical-unit bins (K, K, kg m-2, m2 s-2) for the thermo best-cells figure
EXTRA = {"t850": np.arange(220, 320.5, 0.5), "t2m": np.arange(200, 330.5, 0.5), "tcwv": np.arange(0, 90.5, 0.5),
         "z500": np.arange(45000, 60100, 100.0)}


def rel1(a, b):
    return float(np.linalg.norm(a[1:] - b[1:]) / np.linalg.norm(b[1:]))


def main():
    mean, std, channels = D.load_stats()
    std = np.asarray(std, np.float64)
    snap = np.load(f"{G}/ar/snap_1095.npz")
    edges = np.linspace(-HIST_RANGE, HIST_RANGE, HIST_BINS + 1)
    centers = 0.5 * (edges[1:] + edges[:-1])
    out = {"sizes": np.array(SIZES), "temps": np.array(TEMPS), "winds": np.array(WINDS), "bins": BINS}

    def rebin(counts, c, bins=BINS):
        i = channels.index(c)
        h, _ = np.histogram(centers * std[i] + mean[i], bins=bins, weights=counts)
        return h

    for s in SIZES:
        run = f"v9nsp_cos_{s}"
        out[f"{s}/params"] = json.load(open(f"{G}/ar/{run}/config.json"))["n_params"]
        out[f"{s}/val_ce"] = json.load(open(f"{G}/ar/{run}/val_ce_all.json"))["ce_per_token"]
        for T in TEMPS:
            d = f"{G}/ar/{run}/year_h1460_n32/T{T:g}"
            if not os.path.exists(f"{d}/metrics.json"):
                d = f"{G}/ar/{run}/year_h1460_n32/T{T}"
            m = json.load(open(f"{d}/metrics.json")); z = np.load(f"{d}/score.npz"); ch = m["channels"]
            sp = np.load(f"{d}/spectra_0_1460.npz")
            et = np.load(f"{d}/energy_trace.npz")
            e = et["roll_tend"][..., 0] / np.nanmean(et["floor_tend"][:, 0])
            c = np.cumsum(np.nan_to_num(e), 1)
            win = (c[:, 120:] - c[:, :-120]) / 120
            lat = sp["lat"]; spch = list(sp["channels"])
            ts = {src: band(fields(sp[f"{src}_tend"], spch)["KE col"], lat, -90, 90) for src in ("roll", "floor", "truth")}
            ps = {src: band(fields(sp[f"{src}_pow"], spch)["KE col"], lat, -90, 90) for src in ("roll", "floor", "truth")}
            k = f"{s}/T{T:g}"
            out[f"{k}/emd"] = m["median"]["emd_roll"]; out[f"{k}/emd_floor"] = m["median"]["emd_floor"]
            out[f"{k}/tend"] = rel1(ts["roll"], ts["truth"]); out[f"{k}/tend_floor"] = rel1(ts["floor"], ts["truth"])
            out[f"{k}/tend_fl"] = rel1(ts["roll"], ts["floor"])
            out[f"{k}/jumpy"] = float((win > 2.0).any(1).mean())
            out[f"{k}/tend_energy"] = float(np.nanmedian(np.nanmean(e, 1)))
            out[f"{k}/kecol"] = rel1(ps["roll"], ps["truth"]); out[f"{k}/kecol_floor"] = rel1(ps["floor"], ps["truth"])
            out[f"{k}/kecol_plan"] = float(ps["roll"][1:4].sum() / ps["floor"][1:4].sum())
            for src in ("roll", "floor", "truth"):
                out[f"{k}/ke_spec_{src}"] = ps[src]
            out[f"{k}/tend_plan"] = float(ts["roll"][1:4].sum() / ts["floor"][1:4].sum())
            kr = lucie_ke(z["roll_spec_step"].mean(0), ch, std, [300])
            kf = lucie_ke(z["floor_spec_step"].mean(0), ch, std, [300])
            kt = lucie_ke(z["truth_spec_step"].mean(0), ch, std, [300])
            out[f"{k}/ke300"] = rel(kr, kt); out[f"{k}/ke300_floor"] = rel(kf, kt)
            out[f"{k}/H_roll"] = np.array(m["H_roll"]); out[f"{s}/H_data"] = np.array(m["H_data"])
            for src in ("roll", "floor", "truth"):
                out[f"{k}/tend_spec_{src}"] = ts[src]
            for c in WINDS:
                i = ch.index(c)
                out[f"{k}/hist_{c}"] = rebin(z["roll_hist"][i], c)
                out[f"floor/hist_{c}"] = rebin(z["floor_hist"][i], c)
                out[f"truth/hist_{c}"] = rebin(z["truth_hist"][i], c)
                out[f"{k}/emd_{c}"] = m["emd_roll"][i]; out[f"floor/emd_{c}"] = m["emd_floor"][i]
                out[f"{k}/map_{c}"] = snap[f"{run}/T{T:g}/{c}"]
            for c, bins in EXTRA.items():
                i = ch.index(c); j = spch.index(c)
                out[f"{k}/hist_{c}"] = rebin(z["roll_hist"][i], c, bins)
                out[f"floor/hist_{c}"] = rebin(z["floor_hist"][i], c, bins)
                out[f"truth/hist_{c}"] = rebin(z["truth_hist"][i], c, bins)
                out[f"{k}/emd_{c}"] = m["emd_roll"][i]; out[f"floor/emd_{c}"] = m["emd_floor"][i]
                out[f"{k}/map_{c}"] = snap[f"{run}/T{T:g}/{c}"]
                for src in ("roll", "floor", "truth"):
                    out[f"{k}/spec_{c}_{src}"] = band(sp[f"{src}_pow"][j], lat, -90, 90)
                out[f"{k}/spec_{c}"] = rel1(out[f"{k}/spec_{c}_roll"], out[f"{k}/spec_{c}_truth"])
                out[f"{k}/spec_{c}_floorerr"] = rel1(out[f"{k}/spec_{c}_floor"], out[f"{k}/spec_{c}_truth"])
        print(f"{s}: " + "  ".join(f"T{T:g} EMD {out[f'{s}/T{T:g}/emd']:.4f} tend {out[f'{s}/T{T:g}/tend']:.3f} "
                                   f"plan {out[f'{s}/T{T:g}/tend_plan']:.2f}" for T in TEMPS), flush=True)
    for c, bins in EXTRA.items():
        out[f"bins_{c}"] = bins
    for c in WINDS + list(EXTRA):
        out[f"floor/map_{c}"] = snap[f"floor/{c}"]; out[f"truth/map_{c}"] = snap[f"truth/{c}"]
    out["lsm"] = D.load_static()[0]; out["lat"] = D.latitudes(); out["snap_step"] = 1095
    np.savez_compressed(f"{G}/ar/era5_supp.npz", **out)
    print(f"wrote {G}/ar/era5_supp.npz")


if __name__ == "__main__":
    main()
