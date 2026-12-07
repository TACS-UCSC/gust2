"""Decoded metrics of the four-start held-out check ($G/ar/val4/<name>/S<start>, decoded by gust3ar.evaluate).

Per checkpoint and start (32 six-month rollouts at T 1.0), from energy_trace.npz and score.npz:
  survivors   trajectories with no trailing 30-day window of total KE-tendency energy above 2x the floor's
              six-month mean (the decoded blow-up definition used throughout)
  jumpy       fraction of steps in such windows
  tend Q1/Q2  median over trajectories of the mean tendency / floor over steps 1-365 / 366-730
  planetary   median tendency / floor at k 1-3 over the six months
  KE Q1/Q2    column KE spectrum rel L2 against the same-window floor (trajectory-averaged per step)
Prints per start and the mean +- standard error across the four starts.

    python -m gust3ar.val4_decoded s139_base s139_r2 s73_base ...
"""
import json
import sys

import numpy as np

from .ke_spectra import errs, ke

G = "/opt/dlami/nvme/gust3"
STARTS = {508440: "Jan", 510600: "Apr", 512784: "Jul", 514992: "Oct"}
H, W = 730, 120


def trailing(x, w):
    c = np.cumsum(np.concatenate([[0], x])); i = np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(i - w, 0)]) / np.minimum(i, w)


def one(d):
    t = np.load(f"{d}/energy_trace.npz"); z = np.load(f"{d}/score.npz"); m = json.load(open(f"{d}/metrics.json"))
    ft = np.nanmean(t["floor_tend"][1:H, 0]); fp = np.nanmean(t["floor_tend"][1:H, 1])
    r = t["roll_tend"][:, :H, 0] / ft; p = t["roll_tend"][:, :H, 1] / fp
    r = np.where(np.isnan(r), 1.0, r)
    win = np.stack([trailing(x, W) > 2 for x in r])
    ch = m["channels"]
    kq = [errs(ke(z["roll_spec_step"][a:b].mean(0), ch)["col"], ke(z["floor_spec_step"][a:b].mean(0), ch)["col"], 24)[0]
          for a, b in ((0, 365), (365, H))]
    return {"survivors": float((~win.any(1)).mean()), "jumpy": float(win.mean()),
            "tend_q1": float(np.median(r[:, 1:365].mean(1))), "tend_q2": float(np.median(r[:, 365:H].mean(1))),
            "planetary": float(np.nanmedian(np.nanmean(p, 1))), "ke_q1": float(kq[0]), "ke_q2": float(kq[1]),
            "n": int(r.shape[0])}


def main():
    keys = ["survivors", "jumpy", "tend_q1", "tend_q2", "planetary", "ke_q1", "ke_q2"]
    fmt = {"survivors": "{:4.0%}", "jumpy": "{:4.0%}"}
    res = {}
    for name in sys.argv[1:]:
        res[name] = {}
        for S, lab in STARTS.items():
            try:
                res[name][lab] = o = one(f"{G}/ar/val4/{name}/S{S}")
            except FileNotFoundError:
                continue
            print(f"{name:10s} {lab}: " + "  ".join(f"{k} " + fmt.get(k, "{:.3f}").format(o[k]) for k in keys), flush=True)
    print("\nmean +- SE over starts:")
    for name, r in res.items():
        if not r:
            continue
        line = f"{name:10s} ({len(r)} starts) "
        for k in keys:
            v = np.array([r[s][k] for s in r]); se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0
            line += f" {k} " + fmt.get(k, "{:.3f}").format(v.mean()) + "+-" + fmt.get(k, "{:.3f}").format(se)
        print(line)
    json.dump(res, open(f"{G}/ar/val4/decoded.json", "w"), indent=1)


if __name__ == "__main__":
    main()
