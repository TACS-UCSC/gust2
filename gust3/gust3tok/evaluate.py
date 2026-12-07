"""Evaluation of a tokenizer against the float32 truth (TOKENIZER_SPEC.md sections 8, 9).

Input is always the float16 standardized frame; truth is ``eval_raw_f32`` (physical units).
The whole model runs in float32 here, as in token extraction.

    python -m gust3tok.evaluate --ckpt <dir> --out <dir> [--split val|test] [--every 6]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from . import data as D
from .metrics import CodeUsage, FieldMetrics, area_mse, plot_maps, plot_spectra

MAP_FRAMES_DEFAULT = 4          # first frames of each month Jan/Apr/Jul/Oct of the first year


def map_frames(split=D.VAL):
    """Fixed frames for maps: 00 UTC on 15 Jan, 15 Apr, 15 Jul, 15 Oct of the split's first
    year."""
    import datetime as dt
    t0 = dt.datetime(1959, 1, 1)
    y = (t0 + dt.timedelta(hours=int(split[0]))).year
    return [int((dt.datetime(y, m, 15) - t0).total_seconds() // 3600) for m in (1, 4, 7, 10)]


def _pad(a, n):
    if a.shape[0] == n:
        return a
    return np.concatenate([a, np.repeat(a[-1:], n - a.shape[0], 0)], 0)


def make_eval_fns(static):
    st = jnp.asarray(static)

    @eqx.filter_jit
    def fwd(model, x):
        x = x.astype(jnp.float32)
        y, out = jax.vmap(lambda xx: model(xx, st))(x)
        return y, out.ids

    @eqx.filter_jit
    def detail(model, x):
        """Per-scale decodes of the partial sums, and the quantizer-bypass decode."""
        x = x.astype(jnp.float32)

        def one(xx):
            z = model.encoder(xx, st)
            out = model.rq(z)
            ys = [model.decoder(model.rq.partial_latent(f), st) for f in out.partial_sums]
            yb = model.decoder(model.rq(z, bypass=True).zq, st)
            return jnp.stack(ys), yb
        return jax.vmap(one)(x)

    return fwd, detail


def evaluate(model, *, input_root, truth_root, frames, batch=8, out_dir=None,
             n_detail=32, maps=None, mesh=None, log=print):
    """Returns a flat dict of scalar results; arrays and figures are saved under out_dir."""
    mean, std, channels = D.load_stats()
    w = D.area_weights()
    static = D.load_static()
    fin = D.ShardReader(input_root, np.float16)
    ftr = D.ShardReader(truth_root, np.float32)
    fwd, detail = make_eval_fns(static)
    model = jax.tree.map(lambda a: a.astype(jnp.float32)
                         if eqx.is_array(a) and jnp.issubdtype(a.dtype, jnp.floating) else a, model)
    nd = mesh.size if mesh is not None else 1
    batch = max(nd, batch // nd * nd)
    shard = (lambda a: jax.device_put(a, NamedSharding(mesh, P("batch")))) if mesh is not None \
        else jnp.asarray

    fm = FieldMetrics(mean, std, w, channels)
    q = model.rq.quantizer
    cu = CodeUsage(model.rq.ladder, q.code_sizes, q.code_names)
    frames = np.asarray(frames)
    t0 = time.time()
    for i in range(0, len(frames), batch):
        fr = frames[i:i + batch]
        n = len(fr)
        x = D.read_frames(fin, fr)
        t = D.read_frames(ftr, fr)
        y, ids = fwd(model, shard(_pad(x, batch)))
        fm.update(np.asarray(y)[:n], t)
        cu.update([tuple(np.asarray(a)[:n] for a in idk) for idk in ids])
        if i // batch % 50 == 0:
            log(f"eval {i + n}/{len(frames)} frames, {time.time() - t0:.0f} s")
    res = fm.finalize()

    # per-scale error and quantizer bypass, on the first n_detail frames
    wj = jnp.asarray(w)
    errs, err_b, err_zero = [], [], []
    det = frames[:: max(1, len(frames) // n_detail)][:n_detail]
    for i in range(0, len(det), batch):
        fr = det[i:i + batch]
        n = len(fr)
        x = D.read_frames(fin, fr)
        ts = D.physical_to_standardized(D.read_frames(ftr, fr).astype(np.float64), mean, std)
        ts = jnp.asarray(ts, jnp.float32)
        ys, yb = detail(model, shard(_pad(x, batch)))
        ys, yb = np.asarray(ys)[:n], np.asarray(yb)[:n]
        errs.append([float(area_mse(jnp.asarray(ys[:, k]), ts, wj)) * n for k in range(ys.shape[1])])
        err_b.append(float(area_mse(jnp.asarray(yb), ts, wj)) * n)
        err_zero.append(float(area_mse(jnp.zeros_like(ts), ts, wj)) * n)
    nd_ = len(det)
    err_scale = np.sum(errs, 0) / nd_
    err_bypass = float(np.sum(err_b) / nd_)
    err_none = float(np.sum(err_zero) / nd_)
    removed = -np.diff(np.concatenate([[err_none], err_scale]))

    out = {"eval/n_frames": int(res["n_frames"]),
           "eval/mse_std_mean": float(np.mean(res["rmse_std"] ** 2)),
           "eval/err_quantizer_bypassed": err_bypass,
           "eval/err_all_scales": float(err_scale[-1])}
    for c, name in enumerate(channels):
        out[f"rmse/{name}"] = float(res["rmse_phys"][c])
        out[f"rmse_std/{name}"] = float(res["rmse_std"][c])
        for j, qq in enumerate((0.1, 1, 99, 99.9)):
            out[f"quantile/{name}/q{qq}/truth"] = float(res["q_truth"][c, j])
            out[f"quantile/{name}/q{qq}/recon"] = float(res["q_recon"][c, j])
    for k, (h, ww) in enumerate(model.rq.ladder):
        out[f"scale/s{k}_{h}x{ww}/err_after"] = float(err_scale[k])
        out[f"scale/s{k}_{h}x{ww}/err_removed"] = float(removed[k])
    out.update(cu.finalize())

    figs = {}
    if maps:
        x = D.read_frames(fin, maps)
        t = D.read_frames(ftr, maps)
        y, _ = fwd(model, shard(_pad(x, max(batch, len(maps)))))
        yp = D.standardized_to_physical(np.asarray(y)[:len(maps)].astype(np.float64), mean, std)
        for fr, fig in zip(maps, plot_maps(t, yp, channels, maps,
                                           outline=np.load(os.path.join(D.DATA_META, "static.npy"))[0])):
            figs[f"maps/frame_{fr}"] = fig
    figs["spectra"] = plot_spectra(res, channels)

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(out, f, indent=1)
        np.savez(os.path.join(out_dir, "arrays.npz"), channels=np.array(channels),
                 err_scale=err_scale, **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
        for name, fig in figs.items():
            fig.savefig(os.path.join(out_dir, name.replace("/", "_") + ".png"), dpi=80)
    return out, res, figs


def main():
    from .train import load_checkpoint, make_mesh
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_root", default="/opt/dlami/nvme/gust3")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--every", type=int, default=6, help="hours between evaluation frames")
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    mesh = make_mesh()
    model, _, state = load_checkpoint(a.ckpt)
    split = D.VAL if a.split == "val" else D.TEST
    frames = D.eval_frames(split, a.every)
    if a.max_frames:
        frames = frames[: a.max_frames]
    out, _, _ = evaluate(model, input_root=os.path.join(a.data_root, "frames_v1"),
                         truth_root=os.path.join(a.data_root, "eval_raw_f32"), frames=frames,
                         batch=a.batch, out_dir=a.out, maps=map_frames(split), mesh=mesh)
    print(json.dumps({k: v for k, v in out.items() if k.startswith("eval/")}, indent=1))


if __name__ == "__main__":
    main()
