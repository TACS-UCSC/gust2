"""Per-step, per-trajectory energy and tendency energy of a rollout, its tokenizer floor and ERA5.

The climate analogue of the paper's estimator-concentration figure (f71_stick_2x2_total), for
the 6 h tendency as well as the state. For every step s and trajectory n, from the decoded
fields in physical units:
  E_state[s]   column KE: sum over zonal k of the area-weighted zonal power of u and v,
               0.5 (P_u + P_v), mass-weighted over 200-1000 hPa (gust3ar.ke_spectra)
  E_tend[s]    the same on the 6 h difference x_s - x_{s-1} (s >= 2)
each in total and in the bands k 1-3 / 4-15 / 16-24 (k 0, the zonal mean, is left out).

Writes <rollout>/energy_trace.npz:
  roll_state, roll_tend   (N, S, 4)  [total, planetary, synoptic, sub-synoptic]
  floor_state, floor_tend, truth_state, truth_tend   (S, 4)
(the first tendency step is NaN.)

    python -m gust3ar.energy_trace --rollout $G/ar/<run>/year_h1460_n32/T1.2 [--n_traj 16]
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
from gust3ar.ke_spectra import DP, LEVELS  # noqa: E402

BANDS = [(1, 3), (4, 15), (16, 24)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", required=True)
    ap.add_argument("--n_traj", type=int, default=16)
    ap.add_argument("--tokenizer", default="/opt/dlami/nvme/gust3/runs/v9_B_fsq4375_final/pass_010")
    ap.add_argument("--tokens", default="/opt/dlami/nvme/gust3/tokens/v9_fsq4375_pass010")
    ap.add_argument("--data_root", default="/opt/dlami/nvme/gust3")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    t_start = time.time()
    meta = json.load(open(os.path.join(a.rollout, "meta.json")))
    toks = np.load(os.path.join(a.rollout, "tokens.npy"), mmap_mode="r")
    N = min(a.n_traj, toks.shape[0])
    S = toks.shape[1] - 1
    split = meta.get("split", "val")
    lay = json.load(open(os.path.join(a.tokens, split, "layout.json")))
    off, ladder = lay["offsets"], lay["ladder"]
    vids = np.load(os.path.join(a.tokens, split, "ids_fsq.npy"), mmap_mode="r")
    vfr = np.load(os.path.join(a.tokens, split, "frames.npy"))
    frames = meta["start_frame"] + 6 * np.arange(S + 1)
    rows = np.searchsorted(vfr, frames)
    assert np.array_equal(vfr[rows], frames), "rollout runs past the token split"
    true_ids = np.asarray(vids[rows]).astype(np.int32)

    jax.config.update("jax_default_matmul_precision", "highest")
    from gust3tok.train import load_checkpoint
    from gust3tok.extract import to_f32
    model, _, _ = load_checkpoint(a.tokenizer)
    model = eqx.nn.inference_mode(to_f32(model))
    mean, std, channels = D.load_stats()
    st = jnp.asarray(D.load_static())
    w = np.asarray(D.area_weights()); w = jnp.asarray(w / w.sum())
    meanj, stdj = jnp.asarray(mean, jnp.float32), jnp.asarray(std, jnp.float32)
    ix = {c: i for i, c in enumerate(channels)}
    ui = jnp.array([ix[f"u{p}"] for p in LEVELS]); vi = jnp.array([ix[f"v{p}"] for p in LEVELS])
    lw = jnp.asarray(DP / DP.sum(), jnp.float32)
    K = 257
    bmask = np.zeros((4, K), np.float32)
    bmask[0, 1:] = 1
    for b, (lo, hi) in enumerate(BANDS):
        bmask[b + 1, lo:hi + 1] = 1
    bmask = jnp.asarray(bmask)

    def decode_one(fl):
        per_scale = [(fl[off[k]:off[k + 1]].reshape(h, wd),) for k, (h, wd) in enumerate(ladder)]
        return model.decode_ids(per_scale, st)

    def ke_bands(x):
        """x (B, C, H, W) physical -> (B, 4) column-KE energy in [total, bands]."""
        f = jnp.fft.rfft(x, axis=-1)
        p = jnp.abs(f) ** 2 / x.shape[-1]                                   # (B, C, H, K)
        p = jnp.einsum("bchk,h->bck", p, w)                                 # area-weighted
        e = 0.5 * (jnp.einsum("blk,l->bk", p[:, ui], lw) + jnp.einsum("blk,l->bk", p[:, vi], lw))
        return e @ bmask.T

    @jax.jit
    def step_energy(prev, yp):
        stacked = jnp.concatenate([prev[None], yp], 0)
        return ke_bands(yp), ke_bands(stacked[1:] - stacked[:-1])

    @jax.jit
    def decode_phys(ids):
        y = jax.lax.map(decode_one, ids, batch_size=4)
        return D.standardized_to_physical(y, meanj, stdj, xp=jnp)

    def pad_decode(ids):
        B = len(ids)
        if B < a.batch:
            ids = np.concatenate([ids, np.repeat(ids[-1:], a.batch - B, 0)])
        return decode_phys(jnp.asarray(ids, jnp.int32))[:B]

    def run_seq(get_chunk):
        es, et, prev = [], [], None
        for i0 in range(0, S, a.batch):
            yp = get_chunk(i0, min(S, i0 + a.batch))
            s_, t_ = step_energy(yp[0] if prev is None else prev, yp)
            t_ = np.array(t_)
            if prev is None:
                t_[0] = np.nan
            prev = yp[-1]
            es.append(np.asarray(s_)); et.append(t_)
        return np.concatenate(es), np.concatenate(et)

    rs, rt = [], []
    for n in range(N):
        seq = np.asarray(toks[n, 1:]).astype(np.int32)
        s_, t_ = run_seq(lambda i0, i1: pad_decode(seq[i0:i1]))
        rs.append(s_); rt.append(t_)
        if n == 0:
            print(f"trajectory 1/{N}: {time.time() - t_start:.0f} s", flush=True)
    fs, ft = run_seq(lambda i0, i1: pad_decode(true_ids[1 + i0:1 + i1]))
    reader = D.ShardReader(os.path.join(a.data_root, "eval_raw_f32"), np.float32)
    ts, tt = run_seq(lambda i0, i1: jnp.asarray(D.read_frames(reader, frames[1 + i0:1 + i1]), jnp.float32))
    out = os.path.join(a.rollout, "energy_trace.npz")
    np.savez(out, roll_state=np.stack(rs), roll_tend=np.stack(rt), floor_state=fs, floor_tend=ft,
             truth_state=ts, truth_tend=tt, bands=np.array(BANDS), temperature=meta["temperature"],
             start_frame=meta["start_frame"], n_traj=N, n_steps=S)
    print(f"wrote {out} ({N} x {S}, {time.time() - t_start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
