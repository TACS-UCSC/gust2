"""Per-step, per-member KE and KE-tendency energy of one-year LUCIE rollouts and their floor.

The LUCIE analogue of gust3ar/energy_trace.py: their sampler and decoder (as quarters.py, seed 0,
precision auto), --members x 1460 steps from val frame 0. For every step and member, the
normalized u_wind and v_wind (sigma 0.34): E = sum over zonal k of 0.5 (P_u + P_v), one-sided
|rfft|^2 / W^2 (their _zonal_power), latitude-weighted mean over rows; on the state and on the
6 h difference. Totals over k >= 1 (Nyquist dropped) and bands k 1-3 / 4-12 / 13-24.
Floor: the true val tokens of the same frames, decoded.

    python trace.py <scratch dir> <out dir> <ckpt.pt> T [T ...]   -> <out>/trace_<run>_T<T>.npz
"""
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
UV = [CHANNELS.index("u_wind"), CHANNELS.index("v_wind")]
STEPS, MEMBERS, START = 1460, 128, 0
BANDS = [(1, 3), (4, 12), (13, 24)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    precision = resolve_precision("auto", dev)
    tok, _ = load_tokenizer_checkpoint(str(I / "tokenizer_y1_12x24_best.pt"), dev)
    tokens, _, _ = D.load_token_file(str(I / "val_source.h5"))
    dyn, _ = load_dynamics_checkpoint(CK, dev); dyn.eval()
    run = Path(CK).name.removesuffix("_epoch50_model.pt")
    w = torch.as_tensor(legendre_gauss_area_weights(48), dtype=torch.float64, device=dev)
    w = w / w.sum()
    K = 96 // 2 + 1                                       # 48 x 96 grid
    mask = torch.zeros(4, K, dtype=torch.float64, device=dev)
    mask[0, 1:K - 1] = 1                                     # k >= 1, Nyquist (k = 48) dropped
    for b, (lo, hi) in enumerate(BANDS):
        mask[b + 1, lo:min(hi, K - 2) + 1] = 1

    def energy(x):
        """x (B, 2, H, W) -> (B, 4)."""
        p = torch.fft.rfft(x.float(), dim=-1).abs().square() / x.shape[-1] ** 2
        p[..., 1:(x.shape[-1] + 1) // 2] *= 2
        e = 0.5 * torch.einsum("bchk,h->bk", p.double(), w)
        return e @ mask.T

    def run_seq(frames_iter):
        st, te, prev = [], [], None
        for f in frames_iter:
            uv = f[:, UV]
            st.append(energy(uv))
            te.append(energy(uv - prev) if prev is not None else torch.full_like(st[-1], float("nan")))
            prev = uv
        return torch.stack(st, 1).cpu().numpy(), torch.stack(te, 1).cpu().numpy()   # (B, S, 4)

    floor_path = OUT / f"trace_floor_S{START}.npz"
    if not floor_path.exists():
        idx = [(START + 1 + i) % len(tokens) for i in range(STEPS)]

        def floor_frames():
            with torch.inference_mode():
                for a in range(0, STEPS, 73):
                    grids = [D.initial_pyramid(tokens[i], dyn.scales, dev) for i in idx[a:a + 73]]
                    batch = tuple(torch.cat([g[s] for g in grids]) for s in range(len(dyn.scales)))
                    fr = tok.decode_indices(batch, final_only=True)[0].float()
                    for j in range(len(fr)):
                        yield fr[j:j + 1]
        fs, ft = run_seq(floor_frames())
        np.savez(floor_path, state=fs[0], tend=ft[0], bands=np.array(BANDS))

    for T in TEMPS:
        path = OUT / f"trace_{run}_T{T:g}.npz"
        if path.exists():
            continue
        t0 = time.time()
        torch.manual_seed(0)
        start = D.initial_pyramid(tokens[START], dyn.scales, dev)
        cur = tuple(g.expand(MEMBERS, *g.shape[1:]).contiguous() for g in start)

        def roll_frames():
            with torch.inference_mode():
                for _, c in D.iterate_rollout(dyn, cur, STEPS, temperature=T, device=dev, precision=precision):
                    with autocast_context(dev, precision):
                        yield tok.decode_indices(c, final_only=True)[0].float()
        rs, rt = run_seq(roll_frames())
        np.savez(path, state=rs.astype(np.float32), tend=rt.astype(np.float32), bands=np.array(BANDS),
                 temperature=T, run=run, members=MEMBERS, start=START)
        fl = np.load(floor_path)
        print(f"{run} T{T:g} ({time.time() - t0:.0f} s): tend / floor (year mean) "
              + "/".join(f"{x:.2f}" for x in np.nanmean(rt, (0, 1)) / np.nanmean(fl["tend"], 0))
              + "  state / floor " + "/".join(f"{x:.2f}" for x in rs.mean((0, 1)) / fl["state"].mean(0)), flush=True)


if __name__ == "__main__":
    main()
