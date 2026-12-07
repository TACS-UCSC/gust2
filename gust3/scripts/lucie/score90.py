"""Score the 90-day LUCIE rollouts (scripts/lucie/run90.sh) against the same-window tokenizer floor.

Floor: the true val tokens of frames start+1 .. start+360 decoded by their tokenizer and fed
through the same accumulators as the rollouts (lucie_figures.RolloutScore for the KE spectrum,
FigureStats for T0.95 / V0.34 state and 6 h tendency power per latitude row).
Metrics, per model x start x T:
  ke_vs_floor   diagnostics.spectrum_metrics(roll KE, floor KE)["relative_l2"]  (their convention)
  ke_vs_year    their ke_rel_l2_vs_data (against the 1-year ERA5 reference in refs/)
  emd_vs_year   their ensemble_mean_pixel_emd (against the 1-year truth histogram)
  tend_ratio    rollout / floor V0.34 tendency power, Full Globe and Extra Tropic, k 1-3 / 4-12 / 13-24

For one-year runs (steps >= the 1460-frame val year) the floor frames wrap around the val
year, so every start's floor is the whole val year.

    python score90.py <scratch dir> <run dir> [steps]   -> <run dir>/score90.json, printed tables
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

S, RUN = Path(sys.argv[1]), Path(sys.argv[2])
L = S / "tacs/lucie_share"
I = L / "lucie_figs/inputs"
sys.path.insert(0, str(L / "lucie_tokens/scripts"))
from lucie_figures import EXTRATROPICS, FIELDS, FigureStats, RolloutScore  # noqa: E402
from lucie_tokens import diagnostics as D  # noqa: E402
from lucie_tokens.era5_npz import legendre_gauss_area_weights  # noqa: E402
from lucie_tokens.tokens import load_tokenizer_checkpoint  # noqa: E402

STARTS = [0, 360, 720, 1080]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 360
RANGES = {"planetary": (1, 3), "synoptic": (4, 12), "small": (13, 24)}
PAPER = {"r1_s6": 0.982, "r3_s0": 0.87, "r6_s0": 0.983}
CEIL = {"r1_s6": 0.831, "r3_s0": 0.806, "r6_s0": 0.79}
SCALES = [(1, 2), (2, 4), (3, 6), (6, 12), (12, 24)]


def floor_stats(start, tok, tokens, dev):
    channels = "temperature,humidity,u_wind,v_wind,surface_pressure".split(",")
    wind = tuple(slice(channels.index(n), channels.index(n) + 1) for n in ("u_wind", "v_wind"))
    collect = [channels.index(n) for n in FIELDS]
    with np.load(I / "refs/normalize_mean.npz") as m, np.load(I / "refs/normalize_std.npz") as s:
        mean = torch.tensor([float(m[n]) for n in FIELDS], device=dev)[None, :, None, None]
        std = torch.tensor([float(s[n]) for n in FIELDS], device=dev)[None, :, None, None]
    score = stats = None
    idx = [(start + 1 + i) % len(tokens) for i in range(STEPS)]
    with torch.inference_mode():
        for a in range(0, len(idx), 60):
            grids = [D.initial_pyramid(tokens[i], SCALES, dev) for i in idx[a:a + 60]]
            batch = tuple(torch.cat([g[s] for g in grids]) for s in range(len(SCALES)))
            frames = tok.decode_indices(batch, final_only=True)[0].float()
            if score is None:
                score = RolloutScore(1, frames.shape[1], legendre_gauss_area_weights(48), wind, SCALES, 4096, dev)
                stats = FigureStats(1, *frames.shape[-2:], device=dev)
            for f in range(len(frames)):          # one frame at a time: a 1-member sequence
                score.update(frames[f:f + 1], tuple(b[f:f + 1] for b in batch))
                stats.update(frames[f:f + 1, collect] * std + mean)
    ke = (score.ke_sum / score.frames).cpu().numpy()[:-1]
    sp = (stats.state_power / stats.state_count).cpu().numpy()
    tp = (stats.tendency_power / stats.tendency_count).cpu().numpy()
    with np.load(I / "refs/truth_spectrum.npz") as b:
        year_ke = b["kinetic_energy"]
    return {"ke": ke, "state": sp, "tend": tp,
            "ke_vs_year": D.spectrum_metrics(ke, year_ke)["relative_l2"]}


def ratios(roll_tend, floor_tend, field="v_wind"):
    fi = list(FIELDS).index(field)
    out = {}
    for reg, rows in (("globe", slice(None)), ("extratropics", EXTRATROPICS)):
        r = roll_tend[fi][rows].mean(0); f = floor_tend[fi][rows].mean(0)
        out[reg] = {n: float(r[lo:hi + 1].sum() / f[lo:hi + 1].sum()) for n, (lo, hi) in RANGES.items()}
    return out


def main():
    dev = torch.device("cuda")
    tok, _ = load_tokenizer_checkpoint(str(I / "tokenizer_y1_12x24_best.pt"), dev)
    tokens, _, _ = D.load_token_file(str(I / "val_source.h5"))
    floors = {s: floor_stats(s, tok, tokens, dev) for s in STARTS}
    res = {"floor_ke_vs_year": {s: floors[s]["ke_vs_year"] for s in STARTS}, "models": {}}
    for m in sorted(p.name for p in RUN.iterdir() if p.is_dir() and p.name.startswith("r")):
        rows = {}
        for s in STARTS:
            for js in sorted((RUN / m / f"S{s}").glob("T*.score.json")):
                j = json.load(open(js))
                st = np.load(str(js).replace(".score.json", ".npz"))
                T = float(j["temperature"])
                rows.setdefault(T, []).append({
                    "start": s, "ke_vs_floor": D.spectrum_metrics(np.asarray(j["ke_spectrum"]), floors[s]["ke"])["relative_l2"],
                    "ke_vs_year": j["ke_rel_l2_vs_data"], "emd_vs_year": j["ensemble_mean_pixel_emd"],
                    "tend_ratio": ratios(st["tendency_power"], floors[s]["tend"]),
                    "H": j["token_entropy_nats"]})
        res["models"][m] = {str(T): v for T, v in sorted(rows.items())}
    json.dump(res, open(RUN / "score90.json", "w"), indent=1)

    print(f"floor ({STEPS}-step) KE vs 1-year ERA5 reference, by start: "
          + "  ".join(f"S{s}:{floors[s]['ke_vs_year']:.3f}" for s in STARTS))
    for m, rows in res["models"].items():
        print(f"\n{m}  paper T*={PAPER[m]}  ceiling T*={CEIL[m]}")
        print("   T      KE vs floor (mean±sd, 4 starts) | Jan-start | KE vs 1-yr ERA5 | EMD vs 1-yr | V0.34 tend ratio globe plan/syn/small")
        best = min(rows, key=lambda t: np.mean([r["ke_vs_floor"] for r in rows[t]]))
        for T, rs in rows.items():
            k = [r["ke_vs_floor"] for r in rs]
            tr = np.mean([[r["tend_ratio"]["globe"][n] for n in RANGES] for r in rs], 0)
            tag = " <- best" if T == best else (" <- paper" if float(T) == PAPER[m] else "") + \
                (" <- ceiling" if float(T) == CEIL[m] else "")
            print(f"  {float(T):<5g} {np.mean(k):.3f} ± {np.std(k, ddof=1) if len(k) > 1 else 0:.3f} (n{len(k)})   "
                  f"| {rs[0]['ke_vs_floor']:.3f} | {np.mean([r['ke_vs_year'] for r in rs]):.3f} "
                  f"| {np.mean([r['emd_vs_year'] for r in rs]):.4f} | {tr[0]:.2f}/{tr[1]:.2f}/{tr[2]:.2f}{tag}")


if __name__ == "__main__":
    main()
