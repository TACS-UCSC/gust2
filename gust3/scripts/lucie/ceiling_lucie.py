"""The ceiling read and a 90-day calibrated rollout on the LUCIE supplement's NSP models.

Uses the LUCIE package (TACS-float-type/lucie_share/lucie_tokens) as is: its checkpoint loader,
token files and iterate_rollout sampler. The read is gust3ar/ceiling.py (= GUST
calibrate_schedule --rule equal --criterion ceil3 --target window):
  target  per-scale plug-in entropy (nats) of the training tokens on consecutive 250-frame
          windows of the training record, averaged over windows
  probe   one free-running trajectory (seed 42) from the first validation frame, 250 steps,
          every scale at T
  read    criterion = max over the finest three scales of H_roll - H_data; start at T 1, step
          0.2 against the sign, linear interpolation at the sign change
Then rolls --members trajectories x --steps steps at T* (rounded to 0.001) and saves the
emitted tokens, for decoding and scoring when the tokenizer is available.

    python ceiling_lucie.py --dynamics <ckpt.pt> --figs <lucie_figs> --out <dir>
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lucie_tokens import diagnostics as D
from lucie_tokens.workflows import load_dynamics_checkpoint


def per_scale_H(tokens, scales, V):
    return D.entropy_bits(D.scale_token_counts(tokens, scales, V)) * np.log(2)


def run(dynamics, initial, members, steps, T, seed, device, precision="fp32"):
    """Free rollout; returns flat emitted tokens (members, steps, total)."""
    torch.manual_seed(seed)
    cur = tuple(g.expand(members, *g.shape[1:]).contiguous() for g in initial)
    out = []
    with torch.inference_mode():
        for _, cur in D.iterate_rollout(dynamics, cur, steps, temperature=T, device=device, precision=precision):
            out.append(torch.cat([g.reshape(members, -1) for g in cur], 1).cpu().numpy().astype(np.uint16))
    return np.stack(out, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dynamics", required=True)
    ap.add_argument("--figs", required=True, help="lucie_figs folder (inputs/train_source.h5, val_source.h5)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra_seeds", type=int, default=4, help="probe seeds reported, not solved on")
    ap.add_argument("--members", type=int, default=128)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--precision", default="fp32", help="fp32 (GUST ceiling read) or bf16 (LUCIE CLI default)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    dyn, _ = load_dynamics_checkpoint(a.dynamics, dev)
    dyn.eval()
    scales, V = dyn.scales, dyn.scale_masks.shape[1]
    tr, _, _ = D.load_token_file(Path(a.figs) / "inputs/train_source.h5")
    va, _, stamps = D.load_token_file(Path(a.figs) / "inputs/val_source.h5")
    n = len(tr) // a.window
    Hw = np.stack([per_scale_H(tr[i * a.window:(i + 1) * a.window], scales, V) for i in range(n)])
    H_data = Hw.mean(0)
    H_full = per_scale_H(tr, scales, V)
    fine = list(range(len(scales) - 3, len(scales)))
    initial = D.initial_pyramid(va[a.start], scales, dev)
    names = [f"{h}x{w}" for h, w in scales]
    print(f"scales {names}; target (windowed, {n} windows) {np.round(H_data, 3).tolist()}", flush=True)

    def probe(T, seed):
        em = run(dyn, initial, 1, a.window, T, seed, dev, a.precision)[0]
        H = per_scale_H(em, scales, V)
        g = H - H_data
        return {"T": round(float(T), 4), "seed": seed, "H_roll": H.tolist(), "gap": g.tolist(),
                "criterion": float(g[fine].max()), "argmax_scale": names[fine[int(np.argmax(g[fine]))]]}

    t0 = time.time()
    reads = []
    for seed in [a.seed] + [a.seed + i for i in range(1, 1 + a.extra_seeds)]:
        probes = [probe(1.0, seed)]
        d = 1.0 if probes[0]["criterion"] < 0 else -1.0
        T_star = None
        while True:
            T = round(probes[-1]["T"] + d * 0.2, 4)
            if T < 0.1 or T > 6.0:
                break
            probes.append(probe(T, seed))
            c0, c1 = probes[-2]["criterion"], probes[-1]["criterion"]
            if np.sign(c1) != np.sign(c0) or c1 == 0:
                T0, T1 = probes[-2]["T"], probes[-1]["T"]
                T_star = T0 + (0 - c0) * (T1 - T0) / (c1 - c0)
                break
        reads.append({"seed": seed, "T_star": T_star, "probes": probes})
        print(f"seed {seed}: T* = {T_star}  " + "  ".join(
            f"T={p['T']:.2f}:{p['criterion']:+.3f}({p['argmax_scale']})" for p in probes), flush=True)
    T_dep = round(reads[0]["T_star"], 3)
    res = {"dynamics": a.dynamics, "precision": a.precision, "scales": names, "H_data_window": H_data.tolist(),
           "H_data_window_sd": Hw.std(0).tolist(), "H_data_full": H_full.tolist(), "n_windows": n,
           "start": a.start, "start_timestamp": int(stamps[a.start]) if stamps is not None else None,
           "reads": reads, "T_star": T_dep, "seconds_read": time.time() - t0}
    json.dump(res, open(out / "ceiling.json", "w"), indent=1)

    if a.members == 0:
        return
    t1 = time.time()
    toks = run(dyn, initial, a.members, a.steps, T_dep, a.seed, dev)
    np.save(out / f"tokens_T{T_dep}.npy", toks)
    res.update(deploy={"T": T_dep, "members": a.members, "steps": a.steps,
                       "H_roll": per_scale_H(toks, scales, V).tolist(), "seconds": time.time() - t1})
    json.dump(res, open(out / "ceiling.json", "w"), indent=1)
    print(f"deployed T*={T_dep}: {a.members} x {a.steps} steps in {time.time() - t1:.0f} s; "
          f"emitted H {np.round(res['deploy']['H_roll'], 3).tolist()}", flush=True)


if __name__ == "__main__":
    main()
