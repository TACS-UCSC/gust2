"""Latitude-resolved zonal power and tendency power of a rollout, its tokenizer floor and ERA5.

One decode pass over the first --n_traj trajectories of a rollout (and the floor and truth for
the same frames). For every channel, latitude row and zonal wavenumber it accumulates, in
physical units:
  power      |rfft_lon(x_s)|^2 / W                     over steps s = 1..S
  tendency   |rfft_lon(x_s - x_{s-1})|^2 / W           over steps s = 2..S (6 h differences)
Time means are kept per latitude row (C, H, K), pooled over the trajectories, so latitude bands
can be cut afterwards (gust3ar.spectra_report). Per-trajectory area-weighted global spectra
(N, C, K) give the spread.

Writes <rollout>/spectra.npz:
  roll_pow, roll_tend, floor_pow, floor_tend, truth_pow, truth_tend   (C, H, K) float32
  roll_pow_traj, roll_tend_traj                                        (N, C, K) float32
  lat (H,), channels, n_traj, n_steps

    python -m gust3ar.spectra --rollout $G/ar/<run>/tsweep_h360_n128/T1.2 [--n_traj 32]

--window lo:hi restricts everything to steps lo+1..hi (e.g. 0:365 is the first quarter of a
one-year rollout) and writes <rollout>/spectra_<lo>_<hi>.npz instead.
"""
import argparse
import json
import os
import sys
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gust3tok import data as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", required=True)
    ap.add_argument("--n_traj", type=int, default=32)
    ap.add_argument("--tokenizer", default="/opt/dlami/nvme/gust3/runs/v9_B_fsq4375_final/pass_010")
    ap.add_argument("--tokens", default="/opt/dlami/nvme/gust3/tokens/v9_fsq4375_pass010")
    ap.add_argument("--data_root", default="/opt/dlami/nvme/gust3")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--window", default=None, help="lo:hi, steps lo+1..hi")
    a = ap.parse_args()
    t_start = time.time()
    out_path = os.path.join(a.rollout, "spectra.npz" if a.window is None else
                            f"spectra_{a.window.replace(':', '_')}.npz")

    meta = json.load(open(os.path.join(a.rollout, "meta.json")))
    toks = np.load(os.path.join(a.rollout, "tokens.npy"), mmap_mode="r")    # (N, S+1, P)
    N = min(a.n_traj, toks.shape[0])
    S1, Pn = toks.shape[1], toks.shape[2]
    S = S1 - 1
    split = meta.get("split", "val")
    lay = json.load(open(os.path.join(a.tokens, split, "layout.json")))
    off, ladder = lay["offsets"], lay["ladder"]
    vids = np.load(os.path.join(a.tokens, split, "ids_fsq.npy"), mmap_mode="r")
    vfr = np.load(os.path.join(a.tokens, split, "frames.npy"))
    frames = meta["start_frame"] + 6 * np.arange(S1)
    rows = np.searchsorted(vfr, frames)
    assert np.array_equal(vfr[rows], frames), "rollout runs past the token split"
    true_ids = np.asarray(vids[rows]).astype(np.int32)
    lo, hi = (0, S) if a.window is None else (int(x) for x in a.window.split(":"))
    S = hi - lo                     # steps lo+1..hi; index j below means step lo+j

    jax.config.update("jax_default_matmul_precision", "highest")
    from gust3tok.train import load_checkpoint
    from gust3tok.extract import to_f32
    model, _, _ = load_checkpoint(a.tokenizer)
    model = eqx.nn.inference_mode(to_f32(model))
    mean, std, channels = D.load_stats()
    st = jnp.asarray(D.load_static())
    w = jnp.asarray(D.area_weights())
    meanj, stdj = jnp.asarray(mean, jnp.float32), jnp.asarray(std, jnp.float32)

    def decode_one(fl):
        per_scale = [(fl[off[k]:off[k + 1]].reshape(h, wd),) for k, (h, wd) in enumerate(ladder)]
        return model.decode_ids(per_scale, st)

    def power(p):
        """p (B, C, H, W) physical -> (C, H, K) summed over B."""
        f = jnp.fft.rfft(p, axis=-1)
        return ((jnp.abs(f) ** 2) / p.shape[-1]).sum(0)

    @jax.jit
    def acc_fields(prev, yp):
        """prev (C, H, W) physical (last frame of the previous chunk); yp (B, C, H, W) physical.
        Returns power of yp and power of the 6 h differences [yp0 - prev, yp1 - yp0, ...]."""
        stacked = jnp.concatenate([prev[None], yp], 0)
        return power(yp), power(stacked[1:] - stacked[:-1])

    @jax.jit
    def decode_phys(ids):
        y = jax.lax.map(decode_one, ids, batch_size=4)
        return D.standardized_to_physical(y, meanj, stdj, xp=jnp)

    def run_seq(get_chunk, first_phys):
        """Accumulate over one sequence of S frames. get_chunk(i0, i1) -> physical (B, C, H, W)
        for steps i0+1..i1. first_phys: physical frame at step 0 (unused for tendencies: the
        first difference is dropped). Returns (pow sum over S, tend sum over S-1)."""
        P = T = None
        prev = None
        for i0 in range(0, S, a.batch):
            i1 = min(S, i0 + a.batch)
            yp = get_chunk(i0, i1)
            if prev is None:            # first chunk: no difference for step 1
                p_, t_ = acc_fields(yp[0], yp)
            else:
                p_, t_ = acc_fields(prev, yp)
            prev = yp[-1]
            P = p_ if P is None else P + p_
            T = t_ if T is None else T + t_
        return np.asarray(P) / S, np.asarray(T) / (S - 1)

    def pad_decode(ids):
        B = len(ids)
        if B < a.batch:
            ids = np.concatenate([ids, np.repeat(ids[-1:], a.batch - B, 0)])
        return decode_phys(jnp.asarray(ids, jnp.int32))[:B]

    # Rollout trajectories.
    rp, rt, rpt, rtt = 0, 0, [], []
    wn = np.asarray(w) / np.asarray(w).sum()
    for n in range(N):
        seq = np.asarray(toks[n, 1 + lo:1 + hi]).astype(np.int32)
        P_, T_ = run_seq(lambda i0, i1: pad_decode(seq[i0:i1]), None)
        rp, rt = rp + P_, rt + T_
        rpt.append(np.einsum("chk,h->ck", P_, wn)); rtt.append(np.einsum("chk,h->ck", T_, wn))
        if n == 0:
            t_one = time.time() - t_start
            print(f"trajectory 1/{N}: {t_one:.0f} s", flush=True)
    rp, rt = rp / N, rt / N
    # Floor: decoded true tokens.
    fp, ft = run_seq(lambda i0, i1: pad_decode(true_ids[1 + lo + i0:1 + lo + i1]), None)
    # Truth: ERA5 float32.
    reader = D.ShardReader(os.path.join(a.data_root, "eval_raw_f32"), np.float32)
    tp, tt = run_seq(lambda i0, i1: jnp.asarray(D.read_frames(reader, frames[1 + lo + i0:1 + lo + i1]), jnp.float32), None)

    np.savez(out_path, roll_pow=rp.astype(np.float32), roll_tend=rt.astype(np.float32),
             floor_pow=fp.astype(np.float32), floor_tend=ft.astype(np.float32),
             truth_pow=tp.astype(np.float32), truth_tend=tt.astype(np.float32),
             roll_pow_traj=np.stack(rpt).astype(np.float32), roll_tend_traj=np.stack(rtt).astype(np.float32),
             lat=D.latitudes(), channels=np.array(channels), n_traj=N, n_steps=S, window=np.array([lo, hi]),
             temperature=meta["temperature"], start_frame=meta["start_frame"])
    print(f"wrote {out_path}  ({N} trajectories x {S} steps, {time.time() - t_start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
