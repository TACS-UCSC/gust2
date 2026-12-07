"""Decode extracted token ids and check them against the model's own float32 forward pass.

    python scripts/token_decode_check.py --ckpt RUN/pass_010 --tokens TOKDIR [--n 64]

For the first --n frames in TOKDIR: (1) decode the stored ids with model.decode_ids,
(2) run the full model (encoder, quantizer, decoder) on the same float16 input, and report
the largest difference between the two reconstructions, the share of ids the forward pass
reproduces, and the area-weighted MSE (standardized units, equal weight per channel) of the
decoded ids against the float32 truth (comparable to evaluate's eval/mse_std_mean).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from gust3tok import data as D
from gust3tok.extract import to_f32
from gust3tok.metrics import area_mse_per_channel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--data_root", default="/opt/dlami/nvme/gust3")
    a = ap.parse_args()
    from gust3tok.train import load_checkpoint
    jax.config.update("jax_default_matmul_precision", "highest")
    model, _, _ = load_checkpoint(a.ckpt)
    model = to_f32(model)
    lay = json.load(open(os.path.join(a.tokens, "layout.json")))
    frames = np.load(os.path.join(a.tokens, "frames.npy"))[:a.n]
    ids = [np.load(os.path.join(a.tokens, f"ids_{c}.npy"), mmap_mode="r")[:a.n] for c in lay["codes"]]
    ladder, off = lay["ladder"], lay["offsets"]
    mean, std, channels = D.load_stats()
    w = jnp.asarray(D.area_weights())
    st = jnp.asarray(D.load_static())
    fin = D.ShardReader(os.path.join(a.data_root, "frames_v1"), np.float16)
    ftr = D.ShardReader(os.path.join(a.data_root, "eval_raw_f32"), np.float32)

    @eqx.filter_jit
    def dec(m, flat):          # flat: tuple over codes of (B, positions)
        def one(fl):
            per_scale = [tuple(c[off[k]:off[k + 1]].reshape(h, ww).astype(jnp.int32) for c in fl)
                         for k, (h, ww) in enumerate(ladder)]
            return m.decode_ids(per_scale, st)
        return jax.lax.map(one, flat)

    @eqx.filter_jit
    def fwd(m, x):
        def one(xx):
            y, out = m(xx.astype(jnp.float32), st)
            return y, tuple(jnp.concatenate([idk[c].reshape(-1) for idk in out.ids])
                            for c in range(len(out.ids[0])))
        return jax.lax.map(one, x)

    se_dec, se_fwd, maxdiff, same, total = 0.0, 0.0, 0.0, 0, 0
    for i in range(0, len(frames), a.batch):
        fr = frames[i:i + a.batch]
        n = len(fr)
        flat = tuple(jnp.asarray(np.asarray(c[i:i + n]).astype(np.int32)) for c in ids)
        yd = dec(model, flat)
        yf, idf = fwd(model, jnp.asarray(D.read_frames(fin, fr)))
        t = D.physical_to_standardized(D.read_frames(ftr, fr).astype(np.float64), mean, std)
        t = jnp.asarray(t, jnp.float32)
        se_dec += np.asarray(area_mse_per_channel(yd, t, w)) * n
        se_fwd += np.asarray(area_mse_per_channel(yf, t, w)) * n
        maxdiff = max(maxdiff, float(jnp.max(jnp.abs(yd - yf))))
        for c, f_ in zip(flat, idf):
            same += int(jnp.sum(c == f_))
            total += c.size
    n = len(frames)
    print(f"{n} frames from {a.tokens} ({lay['positions']} positions, codes {lay['codes']})")
    print(f"ids reproduced by the forward pass: {same}/{total} ({100 * same / total:.4f}%)")
    print(f"max |decode(ids) - forward| (std units): {maxdiff:.3e}")
    print(f"MSE vs float32 truth, std units: decoded ids {np.mean(se_dec / n):.5f}, "
          f"forward {np.mean(se_fwd / n):.5f}")


if __name__ == "__main__":
    main()
