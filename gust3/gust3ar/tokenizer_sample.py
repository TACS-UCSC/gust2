"""One ERA5 frame through the v9 tokenizer, for the paper's tokenizer figure: the per-scale token ids, the decoded
reconstruction and the truth, for a few channels in physical units.

    python -m gust3ar.tokenizer_sample --frame 508440 --channels z500,t2m,u300,tcwv  -> $G/ar/tokenizer_sample.npz
"""
import argparse
import json
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from gust3tok import data as D

G = "/opt/dlami/nvme/gust3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", type=int, default=508440)          # 2017-01-01 00 UTC, first validation frame
    ap.add_argument("--channels", default="z500,t2m,u300,tcwv")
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
    lay = json.load(open(os.path.join(a.tokens, "val", "layout.json")))
    off, ladder = lay["offsets"], lay["ladder"]
    vfr = np.load(os.path.join(a.tokens, "val", "frames.npy"))
    row = int(np.searchsorted(vfr, a.frame)); assert vfr[row] == a.frame
    ids = np.asarray(np.load(os.path.join(a.tokens, "val", "ids_fsq.npy"), mmap_mode="r")[row]).astype(np.int32)
    per_scale = [(jnp.asarray(ids[off[k]:off[k + 1]].reshape(h, w)),) for k, (h, w) in enumerate(ladder)]
    y = np.asarray(model.decode_ids(per_scale, st), np.float64)
    rec = D.standardized_to_physical(y[None], mean, std)[0]
    truth = np.asarray(D.read_frames(D.ShardReader(os.path.join(G, "eval_raw_f32"), np.float32), np.array([a.frame]))[0])
    out = {"frame": a.frame, "ladder": np.array(ladder), "lat": D.latitudes(), "lsm": D.load_static()[0],
           "channels": np.array(a.channels.split(","))}
    for k, (h, w) in enumerate(ladder):
        out[f"ids_{k}"] = ids[off[k]:off[k + 1]].reshape(h, w)
    for c in a.channels.split(","):
        i = channels.index(c)
        out[f"truth/{c}"] = truth[i].astype(np.float32); out[f"recon/{c}"] = rec[i].astype(np.float32)
        out[f"std/{c}"] = std[i]
    np.savez_compressed(f"{G}/ar/tokenizer_sample.npz", **out)
    print("wrote", f"{G}/ar/tokenizer_sample.npz")


if __name__ == "__main__":
    main()
