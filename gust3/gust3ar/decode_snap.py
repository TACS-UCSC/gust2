"""Decode one frame per rollout for map panels: trajectory --traj at step --step, the requested channels in physical
units, for every <run>/year_h1460_n32/T*/ of the given runs (one tokenizer load; runs on CPU if no GPU is visible).
The same frame of the tokenizer floor (decoded true tokens) and ERA5 truth is stored once per start frame.

    python -m gust3ar.decode_snap --runs v9nsp_cos_s31 ... --channels u300,v300 --step 1095
        -> $G/ar/snap_<step>.npz: '<run>/T<T>/<channel>', 'floor/<channel>', 'truth/<channel>'
"""
import argparse
import glob
import json
import os
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gust3tok import data as D  # noqa: E402

G = "/opt/dlami/nvme/gust3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--channels", default="u300,v300")
    ap.add_argument("--step", type=int, default=1095)
    ap.add_argument("--traj", type=int, default=0)
    ap.add_argument("--tokenizer", default=f"{G}/runs/v9_B_fsq4375_final/pass_010")
    ap.add_argument("--tokens", default=f"{G}/tokens/v9_fsq4375_pass010")
    a = ap.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    from gust3tok.train import load_checkpoint
    from gust3tok.extract import to_f32
    model, _, _ = load_checkpoint(a.tokenizer)
    model = eqx.nn.inference_mode(to_f32(model))
    mean, std, channels = D.load_stats()
    st = jnp.asarray(D.load_static())
    ci = [channels.index(c) for c in a.channels.split(",")]
    lay = json.load(open(os.path.join(a.tokens, "val", "layout.json")))
    off, ladder = lay["offsets"], lay["ladder"]
    vids = np.load(os.path.join(a.tokens, "val", "ids_fsq.npy"), mmap_mode="r")
    vfr = np.load(os.path.join(a.tokens, "val", "frames.npy"))

    @jax.jit
    def decode(fl):
        per_scale = [(fl[off[k]:off[k + 1]].reshape(h, w),) for k, (h, w) in enumerate(ladder)]
        return model.decode_ids(per_scale, st)

    phys = lambda y: D.standardized_to_physical(np.asarray(y, np.float64)[None], mean, std)[0]  # noqa: E731
    out, done_start = {}, set()
    for run in a.runs:
        for d in sorted(glob.glob(f"{G}/ar/{run}/year_h1460_n32/T*/")):
            if not os.path.exists(f"{d}/tokens.npy"):
                continue
            meta = json.load(open(f"{d}/meta.json"))
            T = meta["temperature"]
            t = np.load(f"{d}/tokens.npy", mmap_mode="r")
            y = phys(decode(jnp.asarray(np.asarray(t[a.traj, a.step]).astype(np.int32))))
            for c, i in zip(a.channels.split(","), ci):
                out[f"{run}/T{T:g}/{c}"] = y[i].astype(np.float32)
            sf = meta["start_frame"]
            if sf not in done_start:
                frame = sf + 6 * a.step
                row = int(np.searchsorted(vfr, frame))
                yf = phys(decode(jnp.asarray(np.asarray(vids[row]).astype(np.int32))))
                reader = D.ShardReader(os.path.join(G, "eval_raw_f32"), np.float32)
                yt = D.read_frames(reader, np.array([frame]))[0]
                for c, i in zip(a.channels.split(","), ci):
                    out[f"floor/{c}"] = yf[i].astype(np.float32)
                    out[f"truth/{c}"] = np.asarray(yt[i], np.float32)
                done_start.add(sf)
            print(f"{run} T{T:g}", flush=True)
    np.savez_compressed(f"{G}/ar/snap_{a.step}.npz", **out)
    print(f"wrote {G}/ar/snap_{a.step}.npz ({len(out)} fields)")


if __name__ == "__main__":
    main()
