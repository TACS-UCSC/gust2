"""Per-quarter KE and tendency spectra of one-year LUCIE rollouts against the same-window floor.

Rollout: their sampler and decoder (diagnostics.iterate_rollout, tokenizer.decode_indices, the
precision `auto` = bf16 autocast of lucie_figures.py rollout, seed 0), --members trajectories x
1460 steps from val frame --start (00Z). Floor: the true val tokens of the same frames decoded by
the same tokenizer (frames past the end of the val year wrap around it).

Per quarter q (steps 1-365, 366-730, 731-1095, 1096-1460), rollout and floor, normalized fields,
per latitude row, one-sided zonal power |rfft|^2 / W^2 (their _zonal_power):
  state  u_wind, v_wind, temperature
  tend   the 6 h difference of each (pairs inside the quarter)
KE(k) = 0.5 (P_u + P_v), latitude-weighted mean (their RolloutScore convention), Nyquist dropped.
Metrics per quarter: ke_fl = their spectrum_metrics relative L2 vs floor; ke_tend_fl the same on
the KE tendency spectrum; tend_ratio = roll / floor KE tendency power in k 1-3 / 4-12 / 13-24.

    python quarters.py <scratch dir> <out dir> <ckpt.pt> T [T ...]   -> <out>/<run>_T<T>.json, .npz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

S, OUT, CK, TEMPS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], [float(t) for t in sys.argv[4:]]
I = S / "tacs/lucie_share/lucie_figs/inputs"
from lucie_tokens import diagnostics as D  # noqa: E402
from lucie_tokens.era5_npz import legendre_gauss_area_weights  # noqa: E402
from lucie_tokens.runtime import autocast_context, resolve_precision  # noqa: E402
from lucie_tokens.tokens import load_tokenizer_checkpoint  # noqa: E402
from lucie_tokens.workflows import load_dynamics_checkpoint  # noqa: E402

CHANNELS = ("temperature", "humidity", "u_wind", "v_wind", "surface_pressure")
FIELDS = [CHANNELS.index(n) for n in ("u_wind", "v_wind", "temperature")]
STEPS, Q, MEMBERS, START = 1460, 4, 128, 0
RANGES = {"planetary": (1, 3), "synoptic": (4, 12), "small": (13, 24)}


def power(x):
    p = torch.fft.rfft(x.float(), dim=-1).abs().square() / x.shape[-1] ** 2
    p[..., 1:(x.shape[-1] + 1) // 2] *= 2
    return p


class Acc:
    """Per-quarter sums of row power (F, H, K) for state and tendency."""

    def __init__(self, H, K, dev):
        self.state = torch.zeros(Q, len(FIELDS), H, K, dtype=torch.float64, device=dev)
        self.tend = torch.zeros_like(self.state)
        self.ns = np.zeros(Q); self.nt = np.zeros(Q)
        self.prev = None

    def update(self, step, frames):          # step 1..STEPS, frames (B, C, H, W)
        q = min((step - 1) * Q // STEPS, Q - 1)
        f = frames[:, FIELDS]
        self.state[q] += power(f).sum(0).double(); self.ns[q] += len(f)
        if self.prev is not None and min((step - 2) * Q // STEPS, Q - 1) == q:
            self.tend[q] += power(f - self.prev).sum(0).double(); self.nt[q] += len(f)
        self.prev = f

    def mean(self):
        return ((self.state / torch.as_tensor(self.ns, device=self.state.device)[:, None, None, None]).cpu().numpy(),
                (self.tend / torch.as_tensor(self.nt, device=self.tend.device)[:, None, None, None]).cpu().numpy())


def ke(arr, w):
    """(Q, F, H, K) -> (Q, K-1) KE, latitude-weighted, Nyquist dropped."""
    e = 0.5 * (arr[:, 0] + arr[:, 1])
    return (np.einsum("qhk,h->qk", e, w / w.sum()))[:, :-1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    precision = resolve_precision("auto", dev)
    tok, _ = load_tokenizer_checkpoint(str(I / "tokenizer_y1_12x24_best.pt"), dev)
    tokens, _, stamps = D.load_token_file(str(I / "val_source.h5"))
    dyn, _ = load_dynamics_checkpoint(CK, dev); dyn.eval()
    run = Path(CK).name.removesuffix("_epoch50_model.pt")
    w = legendre_gauss_area_weights(48)

    floor_path = OUT / f"floor_S{START}.npz"
    if floor_path.exists():
        z = np.load(floor_path); f_state, f_tend = z["state"], z["tend"]
    else:
        acc = None
        idx = [(START + 1 + i) % len(tokens) for i in range(STEPS)]
        with torch.inference_mode():
            for a in range(0, STEPS, 73):
                grids = [D.initial_pyramid(tokens[i], dyn.scales, dev) for i in idx[a:a + 73]]
                batch = tuple(torch.cat([g[s] for g in grids]) for s in range(len(dyn.scales)))
                frames = tok.decode_indices(batch, final_only=True)[0].float()
                acc = acc or Acc(frames.shape[-2], frames.shape[-1] // 2 + 1, dev)
                for j in range(len(frames)):
                    acc.update(a + j + 1, frames[j:j + 1])
        f_state, f_tend = acc.mean()
        np.savez(floor_path, state=f_state, tend=f_tend)
    fk, fkt = ke(f_state, w), ke(f_tend, w)

    for T in TEMPS:
        path = OUT / f"{run}_T{T:g}.json"
        if path.exists():
            continue
        t0 = time.time()
        torch.manual_seed(0)
        start = D.initial_pyramid(tokens[START], dyn.scales, dev)
        cur = tuple(g.expand(MEMBERS, *g.shape[1:]).contiguous() for g in start)
        acc = None
        with torch.inference_mode():
            for call, cur in D.iterate_rollout(dyn, cur, STEPS, temperature=T, device=dev, precision=precision):
                with autocast_context(dev, precision):
                    frames = tok.decode_indices(cur, final_only=True)[0].float()
                acc = acc or Acc(frames.shape[-2], frames.shape[-1] // 2 + 1, dev)
                acc.update(call + 1, frames)
        r_state, r_tend = acc.mean()
        rk, rkt = ke(r_state, w), ke(r_tend, w)
        res = {"run": run, "T": T, "members": MEMBERS, "steps": STEPS, "start": START,
               "start_timestamp": int(stamps[START]), "seconds": round(time.time() - t0),
               "ke_fl": [D.spectrum_metrics(rk[q], fk[q])["relative_l2"] for q in range(Q)],
               "ke_tend_fl": [D.spectrum_metrics(rkt[q], fkt[q])["relative_l2"] for q in range(Q)],
               "ke_fl_vs_q1_floor": [D.spectrum_metrics(rk[q], fk[0])["relative_l2"] for q in range(Q)],
               "tend_ratio": [{n: float(rkt[q, lo:hi + 1].sum() / fkt[q, lo:hi + 1].sum())
                               for n, (lo, hi) in RANGES.items()} for q in range(Q)],
               "energy": [float(rk[q].sum() / fk[q].sum()) for q in range(Q)]}
        path.write_text(json.dumps(res, indent=1))
        np.savez(OUT / f"{run}_T{T:g}.npz", ke=rk, ke_tend=rkt, floor_ke=fk, floor_ke_tend=fkt)
        print(f"{run} T{T:g} ({res['seconds']} s): KE vs floor " + "/".join(f"{x:.3f}" for x in res["ke_fl"])
              + "  KE tend " + "/".join(f"{x:.3f}" for x in res["ke_tend_fl"])
              + "  tend ratio plan " + "/".join(f"{d['planetary']:.1f}" for d in res["tend_ratio"])
              + "  energy " + "/".join(f"{x:.2f}" for x in res["energy"]), flush=True)


if __name__ == "__main__":
    main()
