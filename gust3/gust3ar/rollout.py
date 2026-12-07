"""Free-running NSP rollout on gust3 tokens (GUST's rollout_nsp.py, ancestral sampler).

Semantics follow GUST: N trajectories share one start frame and differ only in
sampling seed (seed, seed+1, ..., seed+N-1); each step samples every scale at one
temperature T from the support-masked logits (per-position mask built from the
train ids, as GUST's --train_tokens_path); generation uses GUST's KV-cached
generate_t1_frame_cached. Trajectories are split across the visible GPUs.

Output (in --out):
    tokens.npy   (N, n_steps+1, P) uint16; step 0 is the start frame
    meta.json    arguments, start frame index, seconds per step
    entropy.json per-scale marginal entropy of the emitted tokens (steps 1..n),
                 pooled over all trajectories, and per trajectory

    python -m gust3ar.rollout --ckpt $G/ar/<run> --tokens $G/tokens/v9_fsq4375_pass010 \
        --start_frame 508440 --n_steps 250 --n_traj 8 --temperature 1.0 --out <dir>
"""
import argparse
import json
import os
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from .nsp_model import (NSPConfig, build_teacher_forced_mask, create_nsp_model,
                        generate_t1_frame_cached)
from .samplers import SamplerConfig
from .train import load_split, position_support


def marginal_entropy(ids, offsets, V):
    """Per-scale entropy (nats) of ids (..., P) pooled over all leading axes and positions."""
    out = []
    for k in range(len(offsets) - 1):
        c = np.bincount(ids[..., offsets[k]:offsets[k + 1]].ravel(), minlength=V).astype(np.float64)
        p = c[c > 0] / c.sum()
        out.append(float(-(p * np.log(p)).sum()))
    return out


def load_model(ckpt, layout):
    state = json.load(open(os.path.join(ckpt, "training_state.json")))
    arch = state["arch_config"]
    config = NSPConfig(n_layer=arch["n_layer"], n_head=arch["n_head"], n_embd=arch["n_embd"],
                       dropout=0.0, rope_theta=arch["rope_theta"],
                       n_refine_layers=arch["n_refine_layers"])
    model, exp_heads = create_nsp_model(layout, config, jax.random.PRNGKey(0),
                                        fsq_levels=tuple(arch["fsq_levels"]))
    model = eqx.tree_deserialise_leaves(os.path.join(ckpt, "model.eqx"), model)
    exp_heads = eqx.tree_deserialise_leaves(os.path.join(ckpt, "exp_heads.eqx"), exp_heads)
    return config, eqx.nn.inference_mode(model), eqx.nn.inference_mode(exp_heads), state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--start_frame", type=int, required=True, help="frame index (hours since 1959)")
    ap.add_argument("--n_steps", type=int, default=250)
    ap.add_argument("--n_traj", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_lo", type=int, default=12)
    ap.add_argument("--train_hi", type=int, default=508440)
    ap.add_argument("--emission_mask", default="per_token", choices=["per_token", "per_scale"])
    ap.add_argument("--dtype", default="float32", choices=["bfloat16", "float32"],
                    help="float32 as GUST's rollout_nsp.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ids, frames, layout = load_split(a.tokens, a.split)
    where = np.flatnonzero(frames == a.start_frame)
    if len(where) != 1:
        raise SystemExit(f"start frame {a.start_frame} not in {a.split}")
    start = int(where[0])
    V = int(layout["code_sizes"][0])
    off = layout["offsets"]

    train_ids, _, _ = load_split(a.tokens, "train", a.train_lo, a.train_hi)
    M = position_support(train_ids, V)
    del train_ids
    config, model, exp_heads, state = load_model(a.ckpt, layout)
    scale_masks = jnp.array(np.stack([M[off[k]:off[k + 1]].any(0) for k in range(config.n_scales)]))
    position_mask = jnp.array(M) if a.emission_mask == "per_token" else None

    if a.dtype == "bfloat16":
        from .train import _cast_to_half
        model, exp_heads = _cast_to_half(model), _cast_to_half(exp_heads)

    scales_t0 = config.scales
    scales_t1 = config.scales[:-1]
    padded_t0 = ((sum(h * w for h, w in scales_t0) + 127) // 128) * 128
    padded_t1 = ((sum(h * w for h, w in scales_t1) + 127) // 128) * 128
    attn_bias = build_teacher_forced_mask(scales_t0, padded_t0, scales_t1, padded_t1)
    trainable = config.trainable_scale_indices
    cfg = SamplerConfig(method="ancestral", temperature=a.temperature)

    def one(t0, key):
        return generate_t1_frame_cached(model, exp_heads, config, t0, scales_t0, padded_t0,
                                        scales_t1, padded_t1, attn_bias, scale_masks, trainable,
                                        key, position_mask=position_mask, sampler_cfg=cfg)

    nd = jax.device_count()
    if a.n_traj % nd:
        raise SystemExit(f"--n_traj {a.n_traj} must be a multiple of {nd} devices")
    mesh = Mesh(np.array(jax.devices()), ("traj",))
    sh = NamedSharding(mesh, P("traj"))
    step_fn = jax.jit(jax.vmap(one), in_shardings=(sh, sh), out_shardings=sh)

    N = a.n_traj
    seeds = [a.seed + i for i in range(N)]
    root = jnp.stack([jax.random.PRNGKey(s) for s in seeds])
    keys = np.asarray(jax.vmap(lambda k: jax.random.split(k, a.n_steps))(root))  # (N, n_steps, 2)

    out = np.zeros((N, a.n_steps + 1, ids.shape[1]), np.uint16)
    out[:, 0] = ids[start]
    x = jax.device_put(jnp.asarray(np.repeat(ids[start][None], N, 0)), sh)
    t0 = time.time()
    t_first = None
    for s in range(a.n_steps):
        x = step_fn(x, jax.device_put(jnp.asarray(keys[:, s]), sh))
        out[:, s + 1] = np.asarray(x)
        if s == 0:
            t_first = time.time() - t0
        if (s + 1) % 50 == 0 or s + 1 == a.n_steps:
            el = time.time() - t0
            H = marginal_entropy(out[:, max(1, s - 48):s + 2], off, V)
            print(f"step {s + 1}/{a.n_steps}  {el:.0f} s  last-50 H "
                  + " ".join(f"{h:.3f}" for h in H), flush=True)
    el = time.time() - t0
    np.save(os.path.join(a.out, "tokens.npy"), out)
    ent = {"pooled": marginal_entropy(out[:, 1:], off, V),
           "per_traj": [marginal_entropy(out[i, 1:], off, V) for i in range(N)],
           "scales": [f"{h}x{w}" for h, w in layout["ladder"]]}
    json.dump(ent, open(os.path.join(a.out, "entropy.json"), "w"), indent=1)
    meta = {**vars(a), "start_index": start, "seeds": seeds, "seconds": el,
            "seconds_first_step": t_first,
            "seconds_per_step": (el - (t_first or 0)) / max(a.n_steps - 1, 1),
            "ckpt_step": state.get("global_step"), "n_devices": nd}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps({"pooled_H": ent["pooled"], "s_per_step": meta["seconds_per_step"]}))


if __name__ == "__main__":
    main()
