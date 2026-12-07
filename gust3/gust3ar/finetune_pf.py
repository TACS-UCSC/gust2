"""Pushforward fine-tuning of a trained NSP model on its own sampled rollouts.

The discrete analogue of the pushforward trick (the continuous baseline's), and the practical form
of "professor forcing" for a token model. From a trained checkpoint, each step takes B windows of
four consecutive 6-hourly train frames (x0, x1, x2, x3) and
  1. samples x1^ ~ p(. | x0) and x2^ ~ p(. | x1^) with the model itself (ancestral, temperature
     --unroll_T, per-position support mask, bf16; no gradient: sampling is not differentiable),
  2. trains on the pairs (x2^ -> x3) [pushforward: the model's own two-step state, true target]
     and (x0 -> x1) [teacher-forced anchor], with train.py's loss unchanged (per-scale CE weighted
     1/log(n_k+1), per-position mask, 10% same-position substitution), equal weight per pair.
--unroll sets the number of sampled steps (2: a 3-step window). Generation is rollout.py's: a jitted
vmap over an Auto mesh ("traj"), parameters passed in as bf16 arguments; the loss is the trainer's
explicit-mesh SPMD path with the mesh set globally as in train.py (sampling switches to its own mesh
inside `with jax.set_mesh(gmesh)`; the train step entered only through a `with` block ran unsharded).

LR: linear warmup over --warmup_steps to --lr, cosine to 1% over --steps. Val CE (1,024 evenly
spaced val pairs, train.py's) every --val_every steps; a checkpoint at each val, in
<out>/step_<n>, and the last in <out>/final (rollout/score read <run>/final).

    python -m gust3ar.finetune_pf --init $G/ar/v9nsp_cos_s73/final --out $G/ar/v9nsp_cos_s73_pf \
        --tokens $G/tokens/v9_fsq4375_pass010 --steps 4000 --lr 2.5e-5 --batch_size 80
"""
import argparse
import json
import math
import os
import time

import jax
jax.config.update("jax_threefry_partitionable", False)
import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from .nsp_model import NSPConfig, build_teacher_forced_mask, create_nsp_model, generate_t1_frame_cached  # noqa: E402
from .samplers import SamplerConfig  # noqa: E402
from .train import (_cast_to_half, consecutive_pairs, load_split, make_compute_loss, make_train_step,  # noqa: E402
                    make_val_ce, position_support, save_checkpoint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="trained checkpoint dir (model.eqx, exp_heads.eqx, training_state.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--train_lo", type=int, default=12)
    ap.add_argument("--train_hi", type=int, default=508440)
    ap.add_argument("--step_hours", type=int, default=6)
    ap.add_argument("--unroll", type=int, default=2, help="sampled steps before the pushforward pair")
    ap.add_argument("--unroll_T", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=80, help="windows per step (2x pairs in the loss)")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--substitution_rate", type=float, default=0.1)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--val_pairs", type=int, default=1024)
    ap.add_argument("--val_batch", type=int, default=32)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "finetune_config.json"), "w"), indent=1)

    nd = jax.device_count()
    mesh = jax.make_mesh((nd,), ("batch",))                    # trainer's (explicit) mesh, global as in train.py
    jax.sharding.set_mesh(mesh)
    gmesh = Mesh(np.array(jax.devices()), ("traj",))           # rollout.py's mesh, entered only for sampling
    if a.batch_size % nd:
        raise SystemExit(f"--batch_size must be a multiple of {nd} devices")

    ids, frames, layout = load_split(a.tokens, "train", a.train_lo, a.train_hi)
    val_ids, val_frames, _ = load_split(a.tokens, "val")
    V = int(layout["code_sizes"][0])
    P_t = int(layout["positions"])
    # Windows of unroll + 2 consecutive frames.
    ok = np.diff(frames) == a.step_hours
    W = a.unroll + 2
    starts = np.flatnonzero(np.convolve(ok.astype(int), np.ones(W - 1, int), "valid") == W - 1)
    val_pairs = consecutive_pairs(val_frames, a.step_hours)
    sel = np.unique(np.linspace(0, len(val_pairs) - 1, a.val_pairs).round().astype(int))
    val_sub = val_pairs[sel]
    print(f"{nd} devices; {len(starts)} train windows of {W} frames; val {len(val_sub)} pairs", flush=True)

    M = position_support(ids, V)
    per_pos_count = M.sum(1).astype(np.int32)
    legal = np.zeros((P_t, int(per_pos_count.max())), np.int32)
    for p in range(P_t):
        t = np.flatnonzero(M[p]); legal[p, :t.size] = t

    state = json.load(open(os.path.join(a.init, "training_state.json")))
    arch = state["arch_config"]
    config = NSPConfig(n_layer=arch["n_layer"], n_head=arch["n_head"], n_embd=arch["n_embd"], dropout=0.0,
                       rope_theta=arch["rope_theta"], n_refine_layers=arch["n_refine_layers"])
    model, exp_heads = create_nsp_model(layout, config, jax.random.PRNGKey(0), fsq_levels=tuple(arch["fsq_levels"]))
    model = eqx.tree_deserialise_leaves(os.path.join(a.init, "model.eqx"), model)
    exp_heads = eqx.tree_deserialise_leaves(os.path.join(a.init, "exp_heads.eqx"), exp_heads)
    replicated = NamedSharding(mesh, P())
    model, exp_heads = jax.device_put(model, replicated), jax.device_put(exp_heads, replicated)

    off = config.scale_boundaries
    scale_masks = jnp.array(np.stack([M[off[k]:off[k + 1]].any(0) for k in range(config.n_scales)]))
    position_mask = jnp.array(M)
    trainable = config.trainable_scale_indices
    scales_t0, scales_t1 = config.scales, config.scales[:-1]
    pad0 = ((sum(h * w for h, w in scales_t0) + 127) // 128) * 128
    pad1 = ((sum(h * w for h, w in scales_t1) + 127) // 128) * 128
    attn_bias = build_teacher_forced_mask(scales_t0, pad0, scales_t1, pad1)
    counts = [config.scales[i][0] * config.scales[i][1] for i in trainable]
    raw = [1.0 / math.log(c + 1.0) for c in counts]
    scale_weights = {i: w / (sum(raw) / len(raw)) for i, w in zip(trainable, raw)}

    loss_fn = make_compute_loss(config, scales_t0, pad0, scales_t1, pad1, attn_bias, scale_weights, trainable,
                                scale_masks, position_mask=position_mask, legal_indices=jnp.array(legal),
                                per_pos_count=jnp.array(per_pos_count), substitution_rate=a.substitution_rate,
                                loss_mask_mode=arch.get("loss_mask", "per_token"))
    train_step = make_train_step(loss_fn)
    val_ce = make_val_ce(config, scales_t0, pad0, scales_t1, pad1, attn_bias, scale_masks, trainable, replicated)

    cfg = SamplerConfig(method="ancestral", temperature=a.unroll_T)

    g_rep, g_sh = NamedSharding(gmesh, P()), NamedSharding(gmesh, P("traj"))
    _, g_static = eqx.partition(_cast_to_half((eqx.nn.inference_mode(model), eqx.nn.inference_mode(exp_heads))),
                                eqx.is_array)
    consts_np = jax.tree.map(np.asarray, (attn_bias, scale_masks, position_mask))
    with jax.set_mesh(gmesh):
        consts = jax.device_put(consts_np, g_rep)

    def gen_batch(params, consts, x, keys):
        mm, ehh = eqx.combine(params, g_static)
        ab, sm, pm = consts
        one = lambda t0, k: generate_t1_frame_cached(mm, ehh, config, t0, scales_t0, pad0, scales_t1, pad1,
                                                     ab, sm, trainable, k, position_mask=pm, sampler_cfg=cfg)
        return jax.vmap(one)(x, keys)

    gen_jit = jax.jit(gen_batch, in_shardings=(g_rep, g_rep, g_sh, g_sh), out_shardings=g_sh)

    def gen_params(model, exp_heads):
        """bf16 copy of the parameters, cast on the trainer's mesh, then moved to the sampling mesh
        (via the host: arrays carry their mesh, and the two meshes' axis types differ)."""
        p, _ = eqx.partition(_cast_to_half((eqx.nn.inference_mode(model), eqx.nn.inference_mode(exp_heads))),
                             eqx.is_array)
        p = jax.tree.map(np.asarray, p)
        with jax.set_mesh(gmesh):
            return jax.device_put(p, g_rep)

    optimizer = optax.chain(optax.clip_by_global_norm(a.grad_clip),
                            optax.inject_hyperparams(optax.adamw)(learning_rate=a.lr, weight_decay=a.weight_decay))
    opt_state = jax.device_put(optimizer.init(eqx.filter((model, exp_heads), eqx.is_inexact_array)), replicated)

    def lr_at(s):
        if s < a.warmup_steps:
            return a.lr * s / a.warmup_steps
        t = min((s - a.warmup_steps) / max(a.steps - a.warmup_steps, 1), 1.0)
        return a.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t)))

    bsh = NamedSharding(mesh, P("batch", None))
    log_path = os.path.join(a.out, "log_finetune.jsonl")

    def run_val(step):
        t = time.time()
        r = val_ce(model, exp_heads, val_ids, val_sub, a.val_batch)
        r.update(step=step, seconds=time.time() - t)
        with open(os.path.join(a.out, "val_ce.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"  val CE step {step}: per token {r['ce_per_token']:.4f}  per scale "
              + " ".join(f"{x:.3f}" for x in r["ce_scale"]) + f"  ({r['seconds']:.0f} s)", flush=True)

    def save(sub):
        save_checkpoint(model, exp_heads, opt_state, 0, step, os.path.join(a.out, sub), arch)

    rng = np.random.default_rng(a.seed)
    key = jax.random.PRNGKey(a.seed)
    step = 0
    run_val(0)
    t_last = time.time()
    order = rng.permutation(starts)
    pos = 0
    while step < a.steps:
        if pos + a.batch_size > len(order):
            order = rng.permutation(starts); pos = 0
        idx = order[pos:pos + a.batch_size]; pos += a.batch_size
        key, *ks = jax.random.split(key, a.unroll + 2)
        t_gen = time.time()
        gp = gen_params(model, exp_heads)
        # Keys are made on the trainer's mesh and handed over as host arrays.
        gkeys = [np.asarray(jax.random.split(ks[u], a.batch_size)) for u in range(a.unroll)]
        with jax.set_mesh(gmesh):
            x = jax.device_put(np.asarray(ids[idx]), g_sh)
            for u in range(a.unroll):
                x = gen_jit(gp, consts, x, jax.device_put(gkeys[u], g_sh))
            x = np.asarray(x)
        t_gen = time.time() - t_gen
        if step < 2:
            print(f"  [step {step}] generation ok ({t_gen:.1f} s), x {x.shape} {x.dtype}", flush=True)
        batch = np.concatenate([np.concatenate([x.astype(np.int32), ids[idx + a.unroll + 1]], 1),
                                np.concatenate([ids[idx], ids[idx + 1]], 1)], 0)
        lr = lr_at(step)
        batch = jax.device_put(batch, bsh)
        opt_state[1].hyperparams["learning_rate"] = jax.device_put(jnp.asarray(lr, jnp.float32), replicated)
        model, exp_heads, opt_state, loss, metrics = train_step(model, exp_heads, opt_state, batch, optimizer, ks[-1])
        if step < 2:
            print(f"  [step {step}] train step ok, loss {float(loss):.4f}", flush=True)
        step += 1
        if step % a.log_every == 0 or step == 1:
            lv = float(loss)
            if not np.isfinite(lv):
                raise SystemExit(f"non-finite loss at step {step}")
            now = time.time(); sps = (a.log_every / (now - t_last)) if step > 1 else float("nan"); t_last = now
            m = np.asarray(metrics)
            rec = {"step": step, "loss": lv, "lr": lr, "steps_per_s": sps, "gen_s": t_gen,
                   "ce_scale": m[:len(trainable)].tolist()}
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step}: loss {lv:.4f} lr {lr:.2e} {sps:.2f} steps/s (gen {t_gen:.2f} s) ce "
                  + " ".join(f"{c:.3f}" for c in rec["ce_scale"]), flush=True)
        if step % a.val_every == 0 or step == a.steps:
            run_val(step)
            save(f"step_{step}")
    save("final")
    print("done", flush=True)


if __name__ == "__main__":
    main()
