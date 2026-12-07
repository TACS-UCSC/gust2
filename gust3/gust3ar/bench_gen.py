"""Time one-step frame generation (generate_t1_frame_cached, as ranked_ft.py's sampling) on one GPU.

    GUST_TRUE_BF16=0|1 XLA_PYTHON_CLIENT_ALLOCATOR=... CUDA_VISIBLE_DEVICES=k \
        python -m gust3ar.bench_gen --ckpt $G/ar/v9nsp_cos_s139/final --n 192 --params half
--params f32 keeps float32 weights; half casts them to bf16 (train._cast_to_half). Prints seconds per
step and frames per second after --warmup steps.
"""
import argparse
import json
import os
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from . import nsp_model
from .nsp_model import build_teacher_forced_mask, generate_t1_frame_cached
from .rollout import load_model
from .samplers import SamplerConfig
from .train import _cast_to_half, load_split, position_support


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", default="/opt/dlami/nvme/gust3/tokens/v9_fsq4375_pass010")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--params", default="half", choices=["f32", "half"])
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=15)
    a = ap.parse_args()
    ids, frames, layout = load_split(a.tokens, "val")
    tr, _, _ = load_split(a.tokens, "train", 12, 508440)
    V = int(layout["code_sizes"][0]); off = layout["offsets"]
    M = position_support(tr, V); del tr
    config, model, exp_heads, _ = load_model(a.ckpt, layout)
    if a.params == "half":
        model, exp_heads = _cast_to_half(model), _cast_to_half(exp_heads)
    scale_masks = jnp.array(np.stack([M[off[k]:off[k + 1]].any(0) for k in range(config.n_scales)]))
    pm = jnp.array(M)
    s0, s1 = config.scales, config.scales[:-1]
    p0 = ((sum(h * w for h, w in s0) + 127) // 128) * 128
    p1 = ((sum(h * w for h, w in s1) + 127) // 128) * 128
    ab = build_teacher_forced_mask(s0, p0, s1, p1)
    cfg = SamplerConfig(method="ancestral", temperature=a.T)
    params, static = eqx.partition((model, exp_heads), eqx.is_array)

    def gen(params, x, keys):
        m, eh = eqx.combine(params, static)
        one = lambda t0, k: generate_t1_frame_cached(m, eh, config, t0, s0, p0, s1, p1, ab, scale_masks,
                                                     config.trainable_scale_indices, k, position_mask=pm,
                                                     sampler_cfg=cfg)
        return jax.vmap(one)(x, keys)

    f = jax.jit(gen)
    x = jnp.asarray(np.repeat(ids[:1], a.n, 0))
    rng = np.random.default_rng(0)
    times = []
    for s in range(a.warmup + a.steps):
        keys = jnp.asarray(rng.integers(0, 2**32 - 1, size=(a.n, 2), dtype=np.uint32))
        t = time.time()
        x = f(params, x, keys)
        x.block_until_ready()
        if s >= a.warmup:
            times.append(time.time() - t)
    sps = float(np.median(times))
    print(json.dumps({"n": a.n, "params": a.params, "true_bf16": nsp_model.TRUE_BF16,
                      "allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "default"),
                      "s_per_step": round(sps, 4), "frames_per_s": round(a.n / sps, 1)}), flush=True)


if __name__ == "__main__":
    main()
