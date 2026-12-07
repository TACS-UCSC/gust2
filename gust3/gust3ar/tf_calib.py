"""Teacher-forced temperature (GUST's measure_calibration_temp.py, the paper's 'gate').

One teacher-forced pass over val pairs with GUST's make_predict_and_loss and a
temperature grid. Per scale: CE_k (OOD-excluded val NLL) and the mean predictive
entropy H_k(T) of the same logits. T_k solves H_k(T_k) = CE_k (H is monotone in T,
linear interpolation on the grid); T_fine solves the same on the mean of the finest
two scales, the single-step counterpart of the rollout read.

    python -m gust3ar.tf_calib --ckpt $G/ar/<run>/final --out <json> [--pairs 256]
"""
import argparse
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .nsp_model import build_teacher_forced_mask
from .rollout import load_model
from .tf_eval import make_predict_and_loss
from .train import consecutive_pairs, load_split, position_support


def invert(grid, H, target):
    """T with H(T) = target on a monotone curve; None when outside the grid."""
    H = np.maximum.accumulate(np.asarray(H))
    if target < H[0] or target > H[-1]:
        return None
    return float(np.interp(target, H, grid))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", default="/opt/dlami/nvme/gust3/tokens/v9_fsq4375_pass010")
    ap.add_argument("--pairs", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids, frames, layout = load_split(a.tokens, "val")
    pairs = consecutive_pairs(frames, 6)
    pairs = pairs[np.unique(np.linspace(0, len(pairs) - 1, a.pairs).round().astype(int))]
    train_ids, _, _ = load_split(a.tokens, "train", 12, 508440)
    M = position_support(train_ids, int(layout["code_sizes"][0]))
    del train_ids
    config, model, eh, _ = load_model(a.ckpt, layout)
    off = config.scale_boundaries
    scale_masks = jnp.array(np.stack([M[off[k]:off[k + 1]].any(0) for k in range(config.n_scales)]))
    s0, s1 = config.scales, config.scales[:-1]
    p0 = ((sum(h * w for h, w in s0) + 127) // 128) * 128
    p1 = ((sum(h * w for h, w in s1) + 127) // 128) * 128
    grid = np.round(np.arange(0.3, 6.01, 0.1), 3)
    fn = make_predict_and_loss(config, s0, p0, s1, p1, build_teacher_forced_mask(s0, p0, s1, p1),
                               scale_masks, config.trainable_scale_indices, temp_grid=grid)
    batched = eqx.filter_jit(lambda m, e, x0, x1: jax.vmap(
        lambda u, v: fn(m, e, u, v, jax.random.PRNGKey(0)))(x0, x1))
    ce, Hg = [], []
    for i in range(0, len(pairs), 1):
        idx = pairs[i:i + 1]
        out = batched(model, eh, jnp.asarray(ids[idx]), jnp.asarray(ids[idx + 1]))
        ce.append(np.asarray(out[2])); Hg.append(np.asarray(out[5]))
    ce = np.concatenate(ce).mean(0)                   # (n_scales,)
    Hg = np.concatenate(Hg).mean(0)                   # (n_scales, G)
    names = [f"{h}x{w}" for h, w in config.scales]
    Tk = [invert(grid, Hg[k], ce[k]) for k in range(len(names))]
    T_fine = invert(grid, Hg[-2:].mean(0), ce[-2:].mean())
    i1 = int(np.argmin(np.abs(grid - 1.0)))
    res = {"ckpt": a.ckpt, "n_pairs": int(len(pairs)), "scales": names, "ce": ce.tolist(),
           "H_T1": Hg[:, i1].tolist(), "T_k": Tk, "T_fine": T_fine,
           "grid": grid.tolist(), "H_grid": Hg.tolist()}
    json.dump(res, open(a.out, "w"), indent=1)
    for k, n in enumerate(names):
        print(f"{n:6s} CE {ce[k]:.3f}  H(T=1) {Hg[k, i1]:.3f}  T_k {Tk[k]}")
    print(f"T_fine (finest two) = {T_fine}")


if __name__ == "__main__":
    main()
