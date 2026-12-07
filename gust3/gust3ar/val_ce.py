"""Teacher-forced validation CE of a checkpoint on all val pairs (as train.py's final eval).

    python -m gust3ar.val_ce --ckpt $G/ar/<run>/final
"""
import argparse
import json

import jax
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from .nsp_model import build_teacher_forced_mask
from .rollout import load_model
from .train import consecutive_pairs, load_split, make_val_ce, position_support


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", default="/opt/dlami/nvme/gust3/tokens/v9_fsq4375_pass010")
    a = ap.parse_args()
    ids, frames, layout = load_split(a.tokens, "val")
    pairs = consecutive_pairs(frames, 6)
    tr, _, _ = load_split(a.tokens, "train", 12, 508440)
    M = position_support(tr, int(layout["code_sizes"][0]))
    del tr
    config, model, eh, _ = load_model(a.ckpt, layout)
    off = config.scale_boundaries
    import jax.numpy as jnp
    sm = jnp.array(np.stack([M[off[k]:off[k + 1]].any(0) for k in range(config.n_scales)]))
    s0, s1 = config.scales, config.scales[:-1]
    p0 = ((sum(h * w for h, w in s0) + 127) // 128) * 128
    p1 = ((sum(h * w for h, w in s1) + 127) // 128) * 128
    mesh = jax.make_mesh((jax.device_count(),), ("batch",))
    run = make_val_ce(config, s0, p0, s1, p1, build_teacher_forced_mask(s0, p0, s1, p1), sm,
                      config.trainable_scale_indices, NamedSharding(mesh, P()))
    r = run(model, eh, ids, pairs, 16)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
