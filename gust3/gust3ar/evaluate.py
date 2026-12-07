"""One decode pass over a rollout: score.py + energy_trace.py + spectra.py --window, together.

Each rollout frame (and each floor frame) is decoded exactly once, in chunks of B consecutive steps
of one trajectory (B = the largest divisor of S up to --batch: no padding), with the tokenizer's
decoder vmapped over --decode_batch frames at a time (score.py used 4) at the same float32 / highest
matmul precision. From each decoded chunk it accumulates
  score.py        per step: area-weighted zonal spectrum, area-weighted mean and variance
                  (standardized), pooled area-weighted histogram; snapshots; metrics.json, score.npz
  energy_trace.py per step: column-KE energy and 6 h tendency energy, total and k 1-3 / 4-15 / 16-24
                  (first --n_trace trajectories); energy_trace.npz
  spectra.py      per latitude row: power and 6 h tendency power over each --windows window
                  (first --n_spec trajectories); spectra_<lo>_<hi>.npz
with the same definitions and output keys as those scripts, so everything downstream is unchanged.
Truth (float32 ERA5) is read once per chunk and goes through the same accumulators.

    python -m gust3ar.evaluate --rollout $G/ar/<run>/year_h1460_n32/T1.2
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
from gust3tok.metrics import _hist  # noqa: E402
from gust3ar.ke_spectra import DP, LEVELS  # noqa: E402
from gust3ar.score import EXCLUDE_SPEC, SNAP_CHANNELS, entropy, wasserstein  # noqa: E402

BANDS = [(1, 3), (4, 15), (16, 24)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", required=True)
    ap.add_argument("--tokenizer", default="/opt/dlami/nvme/gust3/runs/v9_B_fsq4375_final/pass_010")
    ap.add_argument("--tokens", default="/opt/dlami/nvme/gust3/tokens/v9_fsq4375_pass010")
    ap.add_argument("--data_root", default="/opt/dlami/nvme/gust3")
    ap.add_argument("--token_stats", default="/opt/dlami/nvme/gust3/analysis/v9_token_stats/token_stats.json")
    ap.add_argument("--batch", type=int, default=146, help="max steps per chunk (a divisor of S is used)")
    ap.add_argument("--decode_batch", type=int, default=73, help="frames per vmapped decoder call")
    ap.add_argument("--kmax", type=int, default=24)
    ap.add_argument("--snap_steps", default="1,90,360,730,1095,1460")
    ap.add_argument("--n_trace", type=int, default=16)
    ap.add_argument("--n_spec", type=int, default=16)
    ap.add_argument("--windows", default="0:365,365:730")
    ap.add_argument("--only", default="score,trace,spectra", help="outputs to write")
    a = ap.parse_args()
    t_start = time.time()
    want = set(a.only.split(","))

    meta = json.load(open(os.path.join(a.rollout, "meta.json")))
    toks = np.load(os.path.join(a.rollout, "tokens.npy"), mmap_mode="r")   # (N, S+1, P)
    N, S1, Pn = toks.shape
    S = S1 - 1
    split = meta.get("split", "val")
    lay = json.load(open(os.path.join(a.tokens, split, "layout.json")))
    off, ladder, V = lay["offsets"], lay["ladder"], lay["code_sizes"][0]
    vids = np.load(os.path.join(a.tokens, split, "ids_fsq.npy"), mmap_mode="r")
    vfr = np.load(os.path.join(a.tokens, split, "frames.npy"))
    frames = meta["start_frame"] + 6 * np.arange(S1)
    rows = np.searchsorted(vfr, frames)
    assert np.array_equal(vfr[rows], frames), "rollout runs past the token split"
    true_ids = np.asarray(vids[rows]).astype(np.int32)
    assert np.array_equal(true_ids[0], toks[0, 0]), "rollout start is not the true frame"
    B = max(b for b in range(1, min(a.batch, S) + 1) if S % b == 0)
    DB = max(b for b in range(1, min(a.decode_batch, B) + 1) if B % b == 0)
    windows = [tuple(int(x) for x in w.split(":")) for w in a.windows.split(",")] if a.windows else []
    windows = [(lo, min(hi, S)) for lo, hi in windows if lo < S]
    n_trace, n_spec = min(a.n_trace, N), min(a.n_spec, N)
    print(f"{N} x {S} steps; chunks of {B} steps, decoder vmapped over {DB}; windows {windows}", flush=True)

    jax.config.update("jax_default_matmul_precision", "highest")
    from gust3tok.train import load_checkpoint
    from gust3tok.extract import to_f32
    model, _, _ = load_checkpoint(a.tokenizer)
    model = eqx.nn.inference_mode(to_f32(model))
    mean, std, channels = D.load_stats()
    C = len(channels)
    meanj, stdj = jnp.asarray(mean, jnp.float32), jnp.asarray(std, jnp.float32)
    w_lat = jnp.asarray(D.area_weights())
    wn = w_lat / w_lat.sum()
    st = jnp.asarray(D.load_static())
    ix = {c: i for i, c in enumerate(channels)}
    ui = jnp.array([ix[f"u{p}"] for p in LEVELS]); vi = jnp.array([ix[f"v{p}"] for p in LEVELS])
    lw = jnp.asarray(DP / DP.sum(), jnp.float32)
    K = 257
    bm = np.zeros((4, K), np.float32); bm[0, 1:] = 1
    for b, (lo, hi) in enumerate(BANDS):
        bm[b + 1, lo:hi + 1] = 1
    bm = jnp.asarray(bm)

    def decode_one(fl):
        per_scale = [(fl[off[k]:off[k + 1]].reshape(h, w),) for k, (h, w) in enumerate(ladder)]
        return model.decode_ids(per_scale, st)

    def ke_bands(pw):
        """pw (B, C, H, K) |rfft|^2 / W (physical) -> (B, 4) column KE, area-weighted (energy_trace.py)."""
        p = jnp.einsum("bchk,h->bck", pw, wn)
        e = 0.5 * (jnp.einsum("blk,l->bk", p[:, ui], lw) + jnp.einsum("blk,l->bk", p[:, vi], lw))
        return e @ bm.T

    def chunk_stats(y, prev, wst, wtd):
        """y (B, C, H, W) standardized; prev (C, H, W) standardized (the step before y[0]);
        wst / wtd (nW, B) 0/1 window weights for state / tendency terms."""
        yp = D.standardized_to_physical(y, meanj, stdj, xp=jnp)
        pw = (jnp.abs(jnp.fft.rfft(yp, axis=-1)) ** 2) / yp.shape[-1]              # (B, C, H, K)
        spec = jnp.einsum("bchk,h->bck", pw, w_lat) / yp.shape[-2]                   # score.py
        mu = jnp.einsum("bchw,h->bc", y, w_lat) / (y.shape[-1] * y.shape[-2])
        var = jnp.einsum("bchw,h->bc", (y - mu[..., None, None]) ** 2, w_lat) / (y.shape[-1] * y.shape[-2])
        hist = _hist(y, w_lat)
        prevp = D.standardized_to_physical(prev, meanj, stdj, xp=jnp)
        d = yp - jnp.concatenate([prevp[None], yp[:-1]], 0)                          # 6 h differences
        tw = (jnp.abs(jnp.fft.rfft(d, axis=-1)) ** 2) / d.shape[-1]
        e_state, e_tend = ke_bands(pw), ke_bands(tw)
        s_pow = jnp.einsum("wb,bchk->wchk", wst, pw)                                 # spectra.py rows
        s_tend = jnp.einsum("wb,bchk->wchk", wtd, tw)
        return spec, mu, var, hist, e_state, e_tend, s_pow, s_tend

    chunk_jit = jax.jit(chunk_stats)
    decode_jit = jax.jit(lambda ids: jax.lax.map(decode_one, ids, batch_size=DB))
    to_std = jax.jit(lambda x: D.physical_to_standardized(x, meanj, stdj, xp=jnp))

    def weights(i0):
        """Window weights for steps i0+1 .. i0+B: state if lo < s <= hi, tendency if lo+1 < s <= hi."""
        s = np.arange(i0 + 1, i0 + B + 1)
        if not windows:
            z = np.zeros((1, B), np.float32); return z, z
        wst = np.stack([((s > lo) & (s <= hi)) for lo, hi in windows]).astype(np.float32)
        wtd = np.stack([((s > lo + 1) & (s <= hi)) for lo, hi in windows]).astype(np.float32)
        return wst, wtd

    W_np = [weights(i0) for i0 in range(0, S, B)]
    nW = max(len(windows), 1)
    snap_steps = [s for s in (int(x) for x in a.snap_steps.split(",")) if 1 <= s <= S]
    cidx = [channels.index(c) for c in SNAP_CHANNELS]

    def run_seq(get_y, spec_on):
        """Accumulate one S-step sequence. get_y(i0) -> standardized (B, C, H, W) on device."""
        spec, mu, var, es, et = [], [], [], [], []
        hist = None
        sp = jnp.zeros((nW, C, 256, K)); stt = jnp.zeros((nW, C, 256, K))
        prev = None
        snaps = {}
        for c, i0 in enumerate(range(0, S, B)):
            y = get_y(i0)
            wst, wtd = W_np[c]
            if not spec_on:
                wst = wtd = np.zeros_like(wst)
            out = chunk_jit(y, y[0] if prev is None else prev, jnp.asarray(wst), jnp.asarray(wtd))
            s_, m_, v_, h_, e1, e2, p1, p2 = out
            spec.append(np.asarray(s_)); mu.append(np.asarray(m_)); var.append(np.asarray(v_))
            hist = h_ if hist is None else hist + h_
            e2 = np.array(e2)
            if prev is None:
                e2[0] = np.nan
            es.append(np.asarray(e1)); et.append(e2)
            sp = sp + p1; stt = stt + p2
            for s in snap_steps:
                if i0 < s <= i0 + B:
                    snaps[s] = np.asarray(y[s - 1 - i0])
            prev = y[-1]
        return (np.concatenate(spec), np.concatenate(mu), np.concatenate(var), np.asarray(hist),
                np.concatenate(es), np.concatenate(et), np.asarray(sp), np.asarray(stt), snaps)

    # Rollout trajectories.
    t0 = time.time()
    r_spec, r_mu, r_var, r_es, r_et = [], [], [], [], []
    r_hist = 0; r_sp = 0; r_st = 0; r_sp_traj, r_st_traj = [], []
    snap_roll = None
    for n in range(N):
        seq = np.asarray(toks[n, 1:]).astype(np.int32)
        o = run_seq(lambda i0: decode_jit(jnp.asarray(seq[i0:i0 + B])), n < n_spec)
        r_spec.append(o[0]); r_mu.append(o[1]); r_var.append(o[2]); r_hist = r_hist + o[3]
        if n < n_trace:
            r_es.append(o[4]); r_et.append(o[5])
        if n < n_spec:
            r_sp = r_sp + o[6]; r_st = r_st + o[7]
            r_sp_traj.append(o[6]); r_st_traj.append(o[7])
        if n == 0:
            snap_roll = np.stack([o[8][s] for s in snap_steps]) if snap_steps else None
            print(f"trajectory 1/{N}: {time.time() - t0:.0f} s", flush=True)
    t_roll = time.time() - t0
    r_spec = np.stack(r_spec); r_mu = np.stack(r_mu); r_var = np.stack(r_var)
    # Floor and truth.
    fo = run_seq(lambda i0: decode_jit(jnp.asarray(true_ids[1 + i0:1 + i0 + B])), True)
    reader = D.ShardReader(os.path.join(a.data_root, "eval_raw_f32"), np.float32)
    to = run_seq(lambda i0: to_std(jnp.asarray(D.read_frames(reader, frames[1 + i0:1 + i0 + B]), jnp.float32)), True)
    print(f"decoded {N * S + S} frames in {time.time() - t0:.0f} s", flush=True)

    if "score" in want:
        f_spec, f_mu, f_var, f_hist = fo[:4]
        t_spec, t_mu, t_var, t_hist = to[:4]
        ks = np.arange(1, a.kmax + 1)
        roll_spec, floor_spec, truth_spec = r_spec.mean((0, 1)), f_spec.mean(0), t_spec.mean(0)
        spec_err = np.abs(np.log10(roll_spec[:, ks] / floor_spec[:, ks])).mean(-1)
        spec_err_truth = np.abs(np.log10(roll_spec[:, ks] / truth_spec[:, ks])).mean(-1)
        tail_ratio = roll_spec[:, a.kmax + 1:].sum(-1) / floor_spec[:, a.kmax + 1:].sum(-1)
        energy_ratio = r_var.mean((0, 1)) / f_var.mean(0)
        emd_roll, emd_floor = wasserstein(r_hist, t_hist), wasserstein(f_hist, t_hist)
        emd_roll_floor = wasserstein(r_hist, f_hist)
        H_roll = entropy(np.asarray(toks[:, 1:]), off, V)
        H_data = json.load(open(a.token_stats))["H_train"] if os.path.exists(a.token_stats) else None
        keep = [i for i, c in enumerate(channels) if c not in EXCLUDE_SPEC]
        med = lambda x, sel=None: float(np.median(np.asarray(x) if sel is None else np.asarray(x)[sel]))
        res = {
            "rollout": a.rollout, "temperature": meta["temperature"], "n_traj": N, "n_steps": S,
            "start_frame": meta["start_frame"], "ckpt": meta["ckpt"], "kmax": a.kmax, "channels": channels,
            "emd_roll": emd_roll.tolist(), "emd_floor": emd_floor.tolist(), "emd_roll_floor": emd_roll_floor.tolist(),
            "spec_err": spec_err.tolist(), "spec_err_truth": spec_err_truth.tolist(),
            "tail_ratio": tail_ratio.tolist(), "energy_ratio": energy_ratio.tolist(),
            "H_roll": H_roll, "H_data": H_data,
            "dH_fine": (float(np.mean(H_roll[-2:]) - np.mean(H_data[-2:])) if H_data else None),
            "median": {"emd_roll": med(emd_roll), "emd_floor": med(emd_floor), "emd_roll_floor": med(emd_roll_floor),
                       "spec_err": med(spec_err, keep), "spec_err_truth": med(spec_err_truth, keep),
                       "tail_ratio": med(tail_ratio, keep), "energy_ratio": med(energy_ratio)},
            "seconds": {"rollout_decode": t_roll, "total": time.time() - t_start},
            "evaluator": "gust3ar.evaluate",
        }
        json.dump(res, open(os.path.join(a.rollout, "metrics.json"), "w"), indent=1)
        to_phys = lambda y: D.standardized_to_physical(np.asarray(y, np.float64), mean, std)[:, cidx]
        np.savez_compressed(
            os.path.join(a.rollout, "score.npz"),
            roll_spec_step=r_spec.mean(0).astype(np.float32), floor_spec_step=f_spec.astype(np.float32),
            truth_spec_step=t_spec.astype(np.float32), roll_spec_traj=r_spec.mean(1).astype(np.float32),
            roll_mu=r_mu.astype(np.float32), roll_var=r_var.astype(np.float32),
            floor_mu=f_mu, floor_var=f_var, truth_mu=t_mu, truth_var=t_var,
            roll_hist=r_hist, floor_hist=f_hist, truth_hist=t_hist,
            snap_steps=np.array(snap_steps), snap_channels=np.array(SNAP_CHANNELS),
            snap_roll=to_phys(snap_roll).astype(np.float32),
            snap_floor=to_phys(np.stack([fo[8][s] for s in snap_steps])).astype(np.float32),
            snap_truth=to_phys(np.stack([to[8][s] for s in snap_steps])).astype(np.float32))
        m = res["median"]
        print(f"T={meta['temperature']}  EMD roll {m['emd_roll']:.4f} (floor {m['emd_floor']:.4f})  "
              f"spec err {m['spec_err']:.3f}  tail {m['tail_ratio']:.2f}  energy {m['energy_ratio']:.3f}  "
              f"dH_fine {res['dH_fine']:+.3f}  ({res['seconds']['total']:.0f} s)", flush=True)

    if "trace" in want:
        np.savez(os.path.join(a.rollout, "energy_trace.npz"), roll_state=np.stack(r_es), roll_tend=np.stack(r_et),
                 floor_state=fo[4], floor_tend=fo[5], truth_state=to[4], truth_tend=to[5], bands=np.array(BANDS),
                 temperature=meta["temperature"], start_frame=meta["start_frame"], n_traj=n_trace, n_steps=S)

    if "spectra" in want:
        for w, (lo, hi) in enumerate(windows):
            ns, nt = hi - lo, hi - lo - 1
            np.savez(os.path.join(a.rollout, f"spectra_{lo}_{hi}.npz"),
                     roll_pow=(r_sp[w] / ns / n_spec).astype(np.float32),
                     roll_tend=(r_st[w] / nt / n_spec).astype(np.float32),
                     floor_pow=(fo[6][w] / ns).astype(np.float32), floor_tend=(fo[7][w] / nt).astype(np.float32),
                     truth_pow=(to[6][w] / ns).astype(np.float32), truth_tend=(to[7][w] / nt).astype(np.float32),
                     roll_pow_traj=np.stack([np.einsum("chk,h->ck", p[w] / ns, np.asarray(wn)) for p in r_sp_traj]).astype(np.float32),
                     roll_tend_traj=np.stack([np.einsum("chk,h->ck", p[w] / nt, np.asarray(wn)) for p in r_st_traj]).astype(np.float32),
                     lat=D.latitudes(), channels=np.array(channels), n_traj=n_spec, n_steps=ns,
                     window=np.array([lo, hi]), temperature=meta["temperature"], start_frame=meta["start_frame"])
    print(f"done ({time.time() - t_start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
