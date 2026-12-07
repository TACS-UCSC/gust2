"""Compare gust3ar.evaluate's outputs with score.py / energy_trace.py / spectra.py's for one rollout.

    python scripts/compare_eval.py <old rollout dir> <new rollout dir>
Prints the max relative difference per array and the headline metrics side by side.
"""
import json
import sys

import numpy as np

old, new = sys.argv[1], sys.argv[2]


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.abs(a[ok] - b[ok]).max() / max(np.abs(b[ok]).max(), 1e-30)) if ok.any() else float("nan")


for f in ["score.npz", "energy_trace.npz", "spectra_0_365.npz", "spectra_365_730.npz"]:
    A, B = np.load(f"{new}/{f}"), np.load(f"{old}/{f}")
    worst = []
    for k in B.files:
        if k not in A.files:
            print(f"{f}: {k} missing in new"); continue
        if B[k].dtype.kind in "fi" and B[k].shape == A[k].shape:
            worst.append((rel(A[k], B[k]), k))
        elif B[k].shape != A[k].shape:
            print(f"{f}: {k} shape {A[k].shape} vs {B[k].shape}")
    worst.sort(reverse=True)
    print(f"{f}: max rel diff " + ", ".join(f"{k} {d:.1e}" for d, k in worst[:5]))
mo, mn = json.load(open(f"{old}/metrics.json")), json.load(open(f"{new}/metrics.json"))
for k in ["emd_roll", "emd_floor", "spec_err", "tail_ratio", "energy_ratio"]:
    print(f"median {k}: old {mo['median'][k]:.6f} new {mn['median'][k]:.6f}")
print(f"dH_fine: old {mo['dH_fine']:.6f} new {mn['dH_fine']:.6f}")
print(f"seconds: old {mo['seconds']['total']:.0f} (score only) new {mn['seconds']['total']:.0f} (all three)")
