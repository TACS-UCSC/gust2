"""Scaling summary across sizes, with start-date error bars.

For each run v9nsp_<tag>_<size> found under $G/ar:
  - val CE per token (val_ce_all.json) and per scale;
  - Jan-1 sweep (128 trajectories): EMD per T, the calibration read T*, the EMD at T*;
  - start-date sweeps (mic_h360_n32/S<frame>/T<t>, 32 trajectories each): per T, mean and
    standard deviation over start dates of the median-channel EMD and spectral error;
    per start date, the calibration read (GUST's solver on that date's emitted tokens)
    and the T with the lowest EMD.

    python -m gust3ar.summarize [--tag cos] > summary.txt   (also writes $G/ar/summary_<tag>.json)
"""
import argparse
import glob
import json
import os

import numpy as np

from .calibrate import entropy, solve

G = "/opt/dlami/nvme/gust3"
SIZES = ["s31", "s48", "s73", "s113", "s139"]


def load_json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="cos")
    a = ap.parse_args()
    H_data = load_json(f"{G}/analysis/v9_token_stats/token_stats.json")["H_train"]
    lay = load_json(f"{G}/tokens/v9_fsq4375_pass010/train/layout.json")
    off, V = lay["offsets"], lay["code_sizes"][0]
    out = {}
    for sz in SIZES:
        run = f"{G}/ar/v9nsp_{a.tag}_{sz}"
        if not os.path.isdir(run):
            continue
        r = {}
        cfg = load_json(f"{run}/config.json") or {}
        r["n_params_M"] = round(cfg.get("n_params", 0) / 1e6, 1)
        v = load_json(f"{run}/val_ce_all.json")
        if v:
            r["val_ce_per_token"] = v.get("ce_per_token")
            r["val_ce_scale"] = v["ce_scale"]
        # Jan-1 sweep.
        jan = {}
        for m in glob.glob(f"{run}/tsweep_h360_n128/T*/metrics.json"):
            d = load_json(m)
            jan[d["temperature"]] = d["median"]["emd_roll"]
        if jan:
            r["jan_emd"] = dict(sorted(jan.items()))
            r["jan_best"] = min(jan.items(), key=lambda x: x[1])
        c = load_json(f"{run}/tsweep_h360_n128/calib_s360_n128.json")
        if c:
            r["jan_T_star"] = c["T_star_all"]
        dep = glob.glob(f"{run}/deploy_T*/metrics.json")
        if dep:
            d = load_json(dep[0])
            r["jan_deploy"] = [d["temperature"], d["median"]["emd_roll"]]
        ce = load_json(f"{run}/ceiling.json")
        if ce:
            r["ceiling_T_star"] = ce["T_star"]
            r["ceiling_probes"] = ce["n_probes"]
            cm = glob.glob(f"{run}/ceiling_T*/metrics.json")
            if cm:
                r["ceiling_emd"] = load_json(cm[0])["median"]["emd_roll"]
        tf = load_json(f"{run}/tf_calib.json")
        if tf:
            r["tf_T_fine"] = tf["T_fine"]
        # Start-date sweeps.
        mic = {}
        for m in glob.glob(f"{run}/mic_h360_n32/S*/T*/metrics.json"):
            d = load_json(m)
            mic.setdefault(d["start_frame"], {})[d["temperature"]] = d
        if mic:
            Ts = sorted({t for s in mic.values() for t in s})
            starts = sorted(mic)
            emd = np.full((len(starts), len(Ts)), np.nan)
            spe = np.full_like(emd, np.nan)
            for i, s in enumerate(starts):
                for j, t in enumerate(Ts):
                    if t in mic[s]:
                        emd[i, j] = mic[s][t]["median"]["emd_roll"]
                        spe[i, j] = mic[s][t]["median"]["spec_err"]
            per_start = {}
            for i, s in enumerate(starts):
                g = []
                for t in Ts:
                    tok = f"{run}/mic_h360_n32/S{s}/T{t}/tokens.npy"
                    if os.path.exists(tok):
                        H = entropy(np.load(tok)[:, 1:], off, V)
                        g.append((t, float(np.mean(H[-2:]) - np.mean(H_data[-2:]))))
                ok = ~np.isnan(emd[i])
                per_start[s] = {
                    "T_star": solve([x[0] for x in g], [x[1] for x in g]) if len(g) > 1 else None,
                    "T_best": float(np.asarray(Ts)[ok][np.argmin(emd[i][ok])]) if ok.any() else None,
                    "emd_best": float(np.nanmin(emd[i])) if ok.any() else None,
                }
            r["mic"] = {
                "temps": Ts, "starts": starts,
                "emd_mean": np.nanmean(emd, 0).tolist(), "emd_sd": np.nanstd(emd, 0, ddof=1).tolist(),
                "spec_mean": np.nanmean(spe, 0).tolist(),
                "n_scored": int((~np.isnan(emd)).sum()), "per_start": per_start,
            }
            jbest = int(np.nanargmin(np.nanmean(emd, 0)))
            r["mic_best"] = [Ts[jbest], float(np.nanmean(emd, 0)[jbest]), float(np.nanstd(emd, 0, ddof=1)[jbest])]
        out[sz] = r

    json.dump(out, open(f"{G}/ar/summary_{a.tag}.json", "w"), indent=1)
    print(f"{'size':5s} {'params':>7s} {'CE/tok':>7s} {'Jan best EMD (T)':>18s} {'T*':>5s} {'EMD@T*':>7s} "
          f"{'TF T':>5s} {'ceil T*':>7s} {'EMD@ceil':>8s} {'4-date best EMD mean±sd (T)':>30s}")
    for sz, r in out.items():
        jb = r.get("jan_best")
        mb = r.get("mic_best")
        print(f"{sz:5s} {r['n_params_M']:7.1f} {r.get('val_ce_per_token') or float('nan'):7.4f} "
              f"{(f'{jb[1]:.4f} ({jb[0]:g})' if jb else '-'):>18s} "
              f"{(f'{r['jan_T_star']:.2f}' if r.get('jan_T_star') else '-'):>5s} "
              f"{(f'{r['jan_deploy'][1]:.4f}' if r.get('jan_deploy') else '-'):>7s} "
              f"{(f'{r['tf_T_fine']:.2f}' if r.get('tf_T_fine') else '-'):>5s} "
              f"{(f'{r['ceiling_T_star']:.2f}' if r.get('ceiling_T_star') else '-'):>7s} "
              f"{(f'{r['ceiling_emd']:.4f}' if r.get('ceiling_emd') else '-'):>8s} "
              f"{(f'{mb[1]:.4f} ± {mb[2]:.4f} ({mb[0]:g})' if mb else '-'):>30s}")
        if "mic" in r:
            m = r["mic"]
            print("      4-date EMD by T: " + "  ".join(
                f"{t:g}:{e:.3f}±{s:.3f}" for t, e, s in zip(m["temps"], m["emd_mean"], m["emd_sd"])))
            print("      per start (T*, T_best): " + "  ".join(
                f"{s}:{(v['T_star'] or float('nan')):.2f}/{v['T_best']}" for s, v in m["per_start"].items()))


if __name__ == "__main__":
    main()
