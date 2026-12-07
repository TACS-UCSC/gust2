"""Score a rollout: decode its tokens with the v9 tokenizer and compare with ERA5.

Three fields over the same frames (start frame + 6 h * step):
  roll   decoded rollout tokens, every trajectory, steps 1..S
  floor  decoded true tokens of those frames (the tokenizer floor)
  truth  float32 ERA5 (eval_raw_f32), standardized

Per frame (kept per step): zonal power spectrum per channel (physical units,
area-weighted over latitude rows, as gust3tok.metrics), area-weighted spatial
mean and variance per channel (standardized). Pooled: area-weighted histograms
per channel (standardized, gust3tok.metrics bins).

metrics.json:
  emd[c]            Wasserstein-1 (standardized units) of the pooled value distribution
                    against truth: roll, floor; and roll against floor
  spec_err[c]       mean |log10(roll / floor)| power over zonal k = 1..kmax (resolved range)
  tail_ratio[c]     roll / floor power summed over k > kmax
  energy_ratio[c]   roll / floor spatial variance, mean over steps
  H_roll, H_data    per-scale marginal entropy of emitted tokens and of the train tokens;
  dH_fine           mean over the finest two scales of H_roll - H_data (GUST's gap)
Medians over channels are given with and without tp6h_log and u10 (10 hPa), whose
tokenizer spectra are unreliable (see the ERA5 spectra slide).

    python -m gust3ar.score --rollout <dir> --tokenizer $G/runs/v9_B_fsq4375_final/pass_010 \
        --tokens $G/tokens/v9_fsq4375_pass010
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
from gust3tok import data as D                                     # noqa: E402
from gust3tok.metrics import HIST_BINS, HIST_RANGE, _hist, _spectrum  # noqa: E402

SNAP_CHANNELS = ("z500", "t850", "u850", "tcwv", "tp6h_log", "t2m")
EXCLUDE_SPEC = ("tp6h_log", "u10")


def make_stats_fn(mean, std, w_lat):
    mean = jnp.asarray(mean, jnp.float32)
    std = jnp.asarray(std, jnp.float32)
    w = jnp.asarray(w_lat)

    def stats(y):
        """y (B, 36, H, W) standardized float32 -> per-frame spec, mean, var; pooled hist."""
        yp = D.standardized_to_physical(y, mean, std, xp=jnp)
        f = jnp.fft.rfft(yp, axis=-1)
        pw = (jnp.abs(f) ** 2) / yp.shape[-1]
        spec = jnp.einsum("bchk,h->bck", pw, w) / yp.shape[-2]
        mu = jnp.einsum("bchw,h->bc", y, w) / (y.shape[-1] * y.shape[-2])
        var = jnp.einsum("bchw,h->bc", (y - mu[..., None, None]) ** 2, w) / (y.shape[-1] * y.shape[-2])
        return spec, mu, var, _hist(y, w)

    return stats


def wasserstein(h1, h2):
    """Rows of area-weighted histograms on the gust3tok grid -> W1 in standardized units."""
    c1 = np.cumsum(h1 / h1.sum(-1, keepdims=True), -1)
    c2 = np.cumsum(h2 / h2.sum(-1, keepdims=True), -1)
    return np.abs(c1 - c2).sum(-1) * (2 * HIST_RANGE / HIST_BINS)


def entropy(ids, off, V):
    out = []
    for k in range(len(off) - 1):
        c = np.bincount(ids[..., off[k]:off[k + 1]].ravel(), minlength=V).astype(np.float64)
        p = c[c > 0] / c.sum()
        out.append(float(-(p * np.log(p)).sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", required=True)
    ap.add_argument("--tokenizer", default="/opt/dlami/nvme/gust3/runs/v9_B_fsq4375_final/pass_010")
    ap.add_argument("--tokens", default="/opt/dlami/nvme/gust3/tokens/v9_fsq4375_pass010")
    ap.add_argument("--data_root", default="/opt/dlami/nvme/gust3")
    ap.add_argument("--token_stats", default="/opt/dlami/nvme/gust3/analysis/v9_token_stats/token_stats.json")
    ap.add_argument("--batch", type=int, default=32, help="frames per decode call")
    ap.add_argument("--kmax", type=int, default=24, help="resolved range: zonal k 1..kmax")
    ap.add_argument("--snap_steps", default="1,30,90,180,270,360")
    a = ap.parse_args()
    t_start = time.time()

    meta = json.load(open(os.path.join(a.rollout, "meta.json")))
    toks = np.load(os.path.join(a.rollout, "tokens.npy"))           # (N, S+1, P)
    N, S1, Pn = toks.shape
    S = S1 - 1
    lay = json.load(open(os.path.join(a.tokens, meta.get("split", "val"), "layout.json")))
    off, ladder, V = lay["offsets"], lay["ladder"], lay["code_sizes"][0]
    vids = np.load(os.path.join(a.tokens, meta.get("split", "val"), "ids_fsq.npy"))
    vfr = np.load(os.path.join(a.tokens, meta.get("split", "val"), "frames.npy"))
    frames = meta["start_frame"] + 6 * np.arange(S1)
    rows = np.searchsorted(vfr, frames)
    assert np.array_equal(vfr[rows], frames), "rollout runs past the token split"
    true_ids = vids[rows].astype(np.int32)                           # (S+1, P)
    assert np.array_equal(true_ids[0], toks[0, 0]), "rollout start is not the true frame"

    # Decode as the token extraction did: float32, highest matmul precision.
    jax.config.update("jax_default_matmul_precision", "highest")
    from gust3tok.train import load_checkpoint
    from gust3tok.extract import to_f32
    model, _, _ = load_checkpoint(a.tokenizer)
    model = eqx.nn.inference_mode(to_f32(model))
    mean, std, channels = D.load_stats()
    w_lat = D.area_weights()
    st = jnp.asarray(D.load_static())
    stats = make_stats_fn(mean, std, w_lat)

    # One device per process: a shard_map over 4 GPUs hit CUDA_ERROR_ILLEGAL_ADDRESS
    # (2026-11-19), so parallelism comes from scoring different rollouts on
    # different GPUs.
    def decode_one(fl):
        per_scale = [(fl[off[k]:off[k + 1]].reshape(h, w),) for k, (h, w) in enumerate(ladder)]
        return model.decode_ids(per_scale, st)

    dec_stats = jax.jit(lambda ids: stats(jax.lax.map(decode_one, ids, batch_size=4)))
    field_stats = jax.jit(stats)
    decode_batch = jax.jit(lambda ids: jax.lax.map(decode_one, ids, batch_size=4))

    def run_ids(ids):
        """ids (M, P) -> spec (M, C, K), mu (M, C), var (M, C), hist (C, HB)."""
        B = a.batch
        M = len(ids)
        pad = (-M) % B
        idp = np.concatenate([ids, np.repeat(ids[-1:], pad, 0)]) if pad else ids
        sp, mu, va = [], [], []
        hist = None
        for i in range(0, len(idp), B):
            chunk = idp[i:i + B]
            s_, m_, v_, h_ = (np.asarray(x) for x in dec_stats(jnp.asarray(chunk, jnp.int32)))
            n_real = min(B, M - i)
            if n_real < B:      # padding rows: remove them from the pooled histogram
                h_ = h_ - np.asarray(field_stats(decode_batch(jnp.asarray(chunk[n_real:], jnp.int32)))[3])
            sp.append(s_[:n_real]); mu.append(m_[:n_real]); va.append(v_[:n_real])
            hist = h_ if hist is None else hist + h_
        return np.concatenate(sp), np.concatenate(mu), np.concatenate(va), hist

    # Rollout: steps 1..S, all trajectories.
    t0 = time.time()
    r_spec, r_mu, r_var, r_hist = run_ids(toks[:, 1:].reshape(-1, Pn).astype(np.int32))
    K = r_spec.shape[-1]
    C = len(channels)
    r_spec = r_spec.reshape(N, S, C, K)
    r_mu = r_mu.reshape(N, S, C)
    r_var = r_var.reshape(N, S, C)
    t_roll = time.time() - t0
    # Floor: decoded true tokens, steps 1..S.
    f_spec, f_mu, f_var, f_hist = run_ids(true_ids[1:])
    # Truth: float32 ERA5, standardized.
    reader = D.ShardReader(os.path.join(a.data_root, "eval_raw_f32"), np.float32)
    t_spec, t_mu, t_var, t_hist = [], [], [], None
    for i in range(1, S1, 32):
        fr = frames[i:i + 32]
        x = D.read_frames(reader, fr)
        xs = D.physical_to_standardized(x, mean, std).astype(np.float32)
        s_, m_, v_, h_ = (np.asarray(o) for o in field_stats(jnp.asarray(xs)))
        t_spec.append(s_); t_mu.append(m_); t_var.append(v_)
        t_hist = h_ if t_hist is None else t_hist + h_
    t_spec, t_mu, t_var = np.concatenate(t_spec), np.concatenate(t_mu), np.concatenate(t_var)

    # Snapshots: trajectory 0 and truth (physical units), selected channels and steps.
    snap_steps = [s for s in (int(x) for x in a.snap_steps.split(",")) if 1 <= s <= S]
    cidx = [channels.index(c) for c in SNAP_CHANNELS]
    snap_roll = np.asarray(decode_batch(jnp.asarray(toks[0, snap_steps].astype(np.int32))))
    snap_floor = np.asarray(decode_batch(jnp.asarray(true_ids[snap_steps])))
    snap_truth = D.physical_to_standardized(D.read_frames(reader, frames[snap_steps]), mean, std)
    to_phys = lambda y: D.standardized_to_physical(y.astype(np.float64), mean, std)[:, cidx]

    # Metrics.
    ks = np.arange(1, a.kmax + 1)
    roll_spec = r_spec.mean((0, 1))                                    # (C, K)
    floor_spec = f_spec.mean(0)
    truth_spec = t_spec.mean(0)
    spec_err = np.abs(np.log10(roll_spec[:, ks] / floor_spec[:, ks])).mean(-1)
    spec_err_truth = np.abs(np.log10(roll_spec[:, ks] / truth_spec[:, ks])).mean(-1)
    tail_ratio = roll_spec[:, a.kmax + 1:].sum(-1) / floor_spec[:, a.kmax + 1:].sum(-1)
    energy_ratio = r_var.mean((0, 1)) / f_var.mean(0)
    emd_roll = wasserstein(r_hist, t_hist)
    emd_floor = wasserstein(f_hist, t_hist)
    emd_roll_floor = wasserstein(r_hist, f_hist)
    H_roll = entropy(toks[:, 1:], off, V)
    H_data = json.load(open(a.token_stats))["H_train"] if os.path.exists(a.token_stats) else None
    keep = [i for i, c in enumerate(channels) if c not in EXCLUDE_SPEC]

    def med(x, sel=None):
        x = np.asarray(x)
        return float(np.median(x if sel is None else x[sel]))

    res = {
        "rollout": a.rollout, "temperature": meta["temperature"], "n_traj": N, "n_steps": S,
        "start_frame": meta["start_frame"], "ckpt": meta["ckpt"], "kmax": a.kmax,
        "channels": channels,
        "emd_roll": emd_roll.tolist(), "emd_floor": emd_floor.tolist(),
        "emd_roll_floor": emd_roll_floor.tolist(),
        "spec_err": spec_err.tolist(), "spec_err_truth": spec_err_truth.tolist(),
        "tail_ratio": tail_ratio.tolist(), "energy_ratio": energy_ratio.tolist(),
        "H_roll": H_roll, "H_data": H_data,
        "dH_fine": (float(np.mean(H_roll[-2:]) - np.mean(H_data[-2:])) if H_data else None),
        "median": {
            "emd_roll": med(emd_roll), "emd_floor": med(emd_floor),
            "emd_roll_floor": med(emd_roll_floor),
            "spec_err": med(spec_err, keep), "spec_err_truth": med(spec_err_truth, keep),
            "tail_ratio": med(tail_ratio, keep), "energy_ratio": med(energy_ratio),
        },
        "seconds": {"rollout_decode": t_roll, "total": time.time() - t_start},
    }
    json.dump(res, open(os.path.join(a.rollout, "metrics.json"), "w"), indent=1)
    np.savez_compressed(
        os.path.join(a.rollout, "score.npz"),
        roll_spec_step=r_spec.mean(0).astype(np.float32), floor_spec_step=f_spec.astype(np.float32),
        truth_spec_step=t_spec.astype(np.float32),
        roll_spec_traj=r_spec.mean(1).astype(np.float32),
        roll_mu=r_mu.astype(np.float32), roll_var=r_var.astype(np.float32),
        floor_mu=f_mu, floor_var=f_var, truth_mu=t_mu, truth_var=t_var,
        roll_hist=r_hist, floor_hist=f_hist, truth_hist=t_hist,
        snap_steps=np.array(snap_steps), snap_channels=np.array(SNAP_CHANNELS),
        snap_roll=to_phys(snap_roll).astype(np.float32),
        snap_floor=to_phys(snap_floor).astype(np.float32),
        snap_truth=to_phys(snap_truth).astype(np.float32),
    )
    m = res["median"]
    print(f"T={meta['temperature']}  EMD roll {m['emd_roll']:.4f} (floor {m['emd_floor']:.4f})  "
          f"spec err {m['spec_err']:.3f}  tail {m['tail_ratio']:.2f}  energy {m['energy_ratio']:.3f}  "
          f"dH_fine {res['dH_fine']:+.3f}  ({res['seconds']['total']:.0f} s)")


if __name__ == "__main__":
    main()
