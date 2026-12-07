"""Export v9 numbers for the climate scaling figures (scripts/plot_climate_scaling.py) to one npz.

Per size x T of the one-year rollouts (<run>/year_h1460_n32/T*), quarters Q1 (steps 1-365) and
Q2 (366-730):
  ke[q]        column KE spectrum of rollout, floor, truth (score.npz, 32 trajectories)
  ke_tend[q]   column KE 6 h tendency spectrum of rollout, floor, truth, global
               (spectra_<lo>_<hi>.npz, 16 trajectories)
and, where present, the per-step energy traces (energy_trace.npz, 16 trajectories).
Plus val CE per token and parameter count per size.

    python -m gust3ar.climate_export   -> $G/ar/climate_export_v9.npz
"""
import glob
import json
import os

import numpy as np

from .ke_spectra import ke
from .spectra_report import BANDS, band, fields

G = "/opt/dlami/nvme/gust3"
SIZES = [31, 48, 73, 113, 139]
WIN = [(0, 365), (365, 730)]


def main():
    out = {}
    for s in SIZES:
        run = f"v9nsp_cos_s{s}"
        out[f"s{s}/n_params"] = json.load(open(f"{G}/ar/{run}/config.json"))["n_params"]
        out[f"s{s}/val_ce"] = json.load(open(f"{G}/ar/{run}/val_ce_all.json"))["ce_per_token"]
        Ts = []
        for d in sorted(glob.glob(f"{G}/ar/{run}/year_h1460_n32/T*/")):
            m = json.load(open(f"{d}/metrics.json"))
            T = m["temperature"]; Ts.append(T)
            z = np.load(f"{d}/score.npz"); ch = m["channels"]
            for q, (lo, hi) in enumerate(WIN):
                for src in ("roll", "floor", "truth"):
                    out[f"s{s}/T{T:g}/q{q}/ke_{src}"] = ke(z[f"{src}_spec_step"][lo:hi].mean(0), ch)["col"]
                p = f"{d}/spectra_{lo}_{hi}.npz"
                if os.path.exists(p):
                    sp = np.load(p)
                    for src in ("roll", "floor", "truth"):
                        Td = fields(sp[f"{src}_tend"], list(sp["channels"]))["KE col"]
                        out[f"s{s}/T{T:g}/q{q}/ke_tend_{src}"] = band(Td, sp["lat"], *BANDS["global"])
            p = f"{d}/energy_trace.npz"
            if os.path.exists(p):
                e = np.load(p)
                for k in ("roll_state", "roll_tend", "floor_state", "floor_tend", "truth_state", "truth_tend"):
                    out[f"s{s}/T{T:g}/trace_{k}"] = e[k]
        out[f"s{s}/temps"] = np.array(sorted(Ts))
    np.savez_compressed(f"{G}/ar/climate_export_v9.npz", **out)
    print(f"wrote {G}/ar/climate_export_v9.npz ({len(out)} arrays)")


if __name__ == "__main__":
    main()
