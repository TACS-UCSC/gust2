"""Ranked-rollout fine-tuning (filtered behaviour cloning with a KL anchor) of a trained NSP model.

Each round:
  1. rollouts: --starts random train-period start frames (any season; the next --horizon frames must be
     consecutive 6-hourly train frames) x --samples trajectories each, --horizon steps, ancestral
     sampling at --T (per-position support mask; bf16; GUST's KV-cached generator, as rollout.py);
  2. token-space score per trajectory against its start's true --horizon-step sequence, no decoding:
        score = sum_k |log(c_roll,k / c_true,k)| + sum_k |H_roll,k - H_true,k|
     c_k: fraction of scale-k positions whose token changes per step; H_k: marginal token entropy
     (nats) of scale k over the trajectory. (On 416 existing 6-month v9 trajectories: Spearman 0.81
     with the decoded KE-tendency error |log(tend / floor tend)|; within a start, 0.80 where the
     samples differ, and top-4-of-16 recovers about 2/3 of the oracle's tendency improvement.)
  3. selection: trajectories that blow up are cut first: a trajectory is flagged if its fine-scale
     (scales 3-5) entropy over any trailing 30-day window (120 steps, windows every 10 steps) falls
     more than --blowup_gap nats below the truth's mean windowed entropy (on 416 existing 6-month v9
     trajectories, gap 0.8 flags all 176 that blew up in decoded tendency, any 30-day window > 2x the
     floor's, and 38 of 240 clean ones). Survivors are ranked by score within their start and the best
     --keep kept; starts with no survivor contribute nothing;
  4. update: --train_steps steps on random consecutive pairs (x_t -> x_t+1, t = 0..horizon-1; x_0
     the true start) of the kept trajectories, loss per trainable scale k, weighted 1/log(n_k+1) as
     train.py:   CE_k(targets) + --beta * KL(p_theta || p_base)_k,  p_base the frozen initial model
     on the same inputs; per-position support mask on the logits; no substitution noise.
Real-data anchor (--real_frac > 0): each batch is (1 - real_frac) pairs from the kept trajectories and
real_frac random consecutive train pairs; the loss per scale is CE(kept) + beta KL(kept) + --real_weight
CE(real), each a mean over its own pairs.
Adaptive KL weight (as PPO's): after each round, beta doubles if the mean KL exceeds 2x --kl_target and
halves if below --kl_target / 2.
Logged per round: survivor rate, score statistics (all / kept), change-rate and entropy gaps per scale,
val CE on 1,024 evenly spaced val pairs (train.py's), beta and KL; <out>/audit_round_<r>.npz (starts,
scores, minimum entropy gaps, survivor mask, kept indices); a checkpoint in <out>/round_<r> (and final).

    python -m gust3ar.ranked_ft --init $G/ar/v9nsp_cos_s73/final --out $G/ar/v9nsp_cos_s73_rk \
        --tokens $G/tokens/v9_fsq4375_pass010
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

from .nsp_model import (NSPConfig, _local_cell_coords, build_teacher_forced_mask, create_nsp_model,  # noqa: E402
                        forward_teacher_forced, generate_t1_frame_cached, head_in, logits_f32)
from .samplers import SamplerConfig  # noqa: E402
from .train import _cast_to_half, consecutive_pairs, load_split, make_val_ce, position_support, save_checkpoint  # noqa: E402


def change_rates(seq, off):
    """seq (..., S+1, P) -> (..., K) fraction of scale-k positions whose token changes per step."""
    ch = seq[..., 1:, :] != seq[..., :-1, :]
    return np.stack([ch[..., off[k]:off[k + 1]].mean((-1, -2)) for k in range(len(off) - 1)], -1)


def entropies(seq, off, V):
    """seq (S, P) -> (K,) marginal entropy (nats) per scale."""
    out = []
    for k in range(len(off) - 1):
        c = np.bincount(seq[:, off[k]:off[k + 1]].ravel(), minlength=V).astype(np.float64)
        p = c[c > 0] / c.sum()
        out.append(-(p * np.log(p)).sum())
    return np.array(out)


FINE = (3, 4, 5)
HORIZONS = (365, 487, 548, 608, 730)      # 3, 4, 4.5, 5, 6 months of 6 h steps


def win_ent(seq, off, V, H, W, stride):
    """Entropy (nats) per fine scale of trailing W-step windows of seq rows 1..H, windows ending every
    stride steps: rows max(1, e-W+1)..e -> (n_windows, len(FINE)). The validation's definition (a loop of
    small bincounts: about 0.03 s per 730-step trajectory, faster than cumulative histograms)."""
    ends = np.arange(stride, H + 1, stride)
    out = np.empty((len(ends), len(FINE)))
    for j, e in enumerate(ends):
        x = seq[max(1, e - W + 1):e + 1]
        for i, k in enumerate(FINE):
            c = np.bincount(x[:, off[k]:off[k + 1]].ravel(), minlength=V).astype(np.float64)
            p = c[c > 0] / c.sum()
            out[j, i] = -(p * np.log(p)).sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--train_lo", type=int, default=12)
    ap.add_argument("--train_hi", type=int, default=508440)
    ap.add_argument("--step_hours", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--starts", type=int, default=48)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--keep", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=730)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--train_steps", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=168)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup_steps", type=int, default=20)
    ap.add_argument("--beta", type=float, default=0.5, help="initial KL weight")
    ap.add_argument("--kl_target", type=float, default=0.01, help="mean per-token KL(p || p_base) to hold")
    ap.add_argument("--fixed_beta", action="store_true", help="keep beta at --beta (no KL-target adaptation)")
    ap.add_argument("--gen_chunks", type=int, default=1, help="generate the round's rollouts in this many sequential parts")
    ap.add_argument("--select", default="ranked", choices=["ranked", "random"],
                    help="random: the control; keep --keep random trajectories per start, blow-ups included")
    ap.add_argument("--data_only", action="store_true",
                    help="control: no rollouts; every pair of each batch is a real train pair")
    ap.add_argument("--stop_rule", action="store_true",
                    help="stop when this round's rollouts survive less than last round's at every horizon (3/4/4.5/5/6 "
                         "months, up to --horizon), and keep the model from two checkpoints back")
    ap.add_argument("--blowup_gap", type=float, default=0.8)
    ap.add_argument("--real_frac", type=float, default=0.0, help="share of each batch from real train pairs")
    ap.add_argument("--real_weight", type=float, default=1.0)
    ap.add_argument("--win", type=int, default=120)
    ap.add_argument("--win_stride", type=int, default=10)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--val_pairs", type=int, default=1024)
    ap.add_argument("--val_batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "ranked_config.json"), "w"), indent=1)
    t_run = time.time()

    nd = jax.device_count()
    mesh = jax.make_mesh((nd,), ("batch",))          # trainer's explicit mesh, global as in train.py
    jax.sharding.set_mesh(mesh)
    gmesh = Mesh(np.array(jax.devices()), ("traj",))  # rollout.py's mesh, entered only for sampling
    N = a.starts * a.samples
    if N % (nd * a.gen_chunks) or a.batch_size % nd:
        raise SystemExit(f"starts*samples ({N}) and batch_size must be multiples of {nd} devices")

    ids, frames, layout = load_split(a.tokens, "train", a.train_lo, a.train_hi)
    val_ids, val_frames, _ = load_split(a.tokens, "val")
    V = int(layout["code_sizes"][0]); P_t = int(layout["positions"]); off = layout["offsets"]
    ok = (np.diff(frames) == a.step_hours).astype(int)
    valid = np.flatnonzero(np.convolve(ok, np.ones(a.horizon, int), "valid") == a.horizon)   # rows r..r+H consecutive
    train_pairs = consecutive_pairs(frames, a.step_hours)
    val_pairs = consecutive_pairs(val_frames, a.step_hours)
    val_sub = val_pairs[np.unique(np.linspace(0, len(val_pairs) - 1, a.val_pairs).round().astype(int))]
    print(f"{nd} devices; {len(valid)} valid starts; {N} trajectories x {a.horizon} steps per round", flush=True)

    M = position_support(ids, V)
    state = json.load(open(os.path.join(a.init, "training_state.json")))
    arch = state["arch_config"]
    config = NSPConfig(n_layer=arch["n_layer"], n_head=arch["n_head"], n_embd=arch["n_embd"], dropout=0.0,
                       rope_theta=arch["rope_theta"], n_refine_layers=arch["n_refine_layers"])

    def load():
        m, eh = create_nsp_model(layout, config, jax.random.PRNGKey(0), fsq_levels=tuple(arch["fsq_levels"]))
        m = eqx.tree_deserialise_leaves(os.path.join(a.init, "model.eqx"), m)
        eh = eqx.tree_deserialise_leaves(os.path.join(a.init, "exp_heads.eqx"), eh)
        rep = NamedSharding(mesh, P())
        return jax.device_put(m, rep), jax.device_put(eh, rep)

    model, exp_heads = load()
    base_m, base_eh = load()
    base_m, base_eh = _cast_to_half(eqx.nn.inference_mode(base_m)), _cast_to_half(eqx.nn.inference_mode(base_eh))
    replicated = NamedSharding(mesh, P())

    bnd = config.scale_boundaries
    scale_masks = jnp.array(np.stack([M[bnd[k]:bnd[k + 1]].any(0) for k in range(config.n_scales)]))
    position_mask = jnp.array(M)
    trainable = config.trainable_scale_indices
    scales_t0, scales_t1 = config.scales, config.scales[:-1]
    pad0 = ((sum(h * w for h, w in scales_t0) + 127) // 128) * 128
    pad1 = ((sum(h * w for h, w in scales_t1) + 127) // 128) * 128
    n_t1 = sum(h * w for h, w in scales_t1)
    attn_bias = build_teacher_forced_mask(scales_t0, pad0, scales_t1, pad1)
    raw = [1.0 / math.log(config.scales[i][0] * config.scales[i][1] + 1.0) for i in trainable]
    sw = [w / (sum(raw) / len(raw)) for w in raw]
    b_t0 = [0]
    for h, w in scales_t0:
        b_t0.append(b_t0[-1] + h * w)
    b_t1 = [0]
    for h, w in scales_t1:
        b_t1.append(b_t1[-1] + h * w)

    def scale_logits(m, eh, t0, t1):
        """train.py's compute_loss forward, returning masked logits per trainable scale (no substitution)."""
        B = t0.shape[0]
        tokens_in = jnp.concatenate([jnp.pad(t0, ((0, 0), (0, pad0 - P_t))),
                                     jnp.pad(t1[:, :n_t1], ((0, 0), (0, pad1 - n_t1)))], 1)
        hidden = jax.vmap(lambda t: forward_teacher_forced(m, t, config, scales_t0, pad0, scales_t1, pad1, attn_bias),
                          axis_name="batch")(tokens_in)
        h0, h1 = hidden[:, :pad0], hidden[:, pad0:]
        out = []
        for i, si in enumerate(trainable):
            hk, wk = config.scales[si]
            if si == 0:
                src, (hs, ws) = h0[:, b_t0[0]:b_t0[1]], config.scales[0]
            else:
                src, (hs, ws) = h1[:, b_t1[si - 1]:b_t1[si]], scales_t1[si - 1]
            up = jax.vmap(lambda x: jax.image.resize(x, (hk, wk, config.n_embd), method="bilinear"))(
                src.reshape(B, hs, ws, config.n_embd))
            r = jnp.arange(hk, dtype=jnp.float32) / max(hk - 1, 1)
            c = jnp.arange(wk, dtype=jnp.float32) / max(wk - 1, 1)
            gr, gc = jnp.meshgrid(r, c, indexing="ij")
            pe = jax.vmap(jax.vmap(eh.pos_proj))(jnp.stack([gr, gc], -1))
            hf = head_in((up + pe[None]).reshape(B, hk * wk, config.n_embd), src)
            lc = _local_cell_coords(hk, wk)
            lg = logits_f32(jax.vmap(lambda hh, idx=i, l=lc: eh.expand(hh, idx, l))(hf))
            lg = jnp.where(position_mask[bnd[si]:bnd[si + 1]][None], lg.astype(jnp.float32), -1e9)
            out.append(lg)
        return out

    def loss_fn(params, t0, t1, beta, w_sel):
        """w_sel (B,) 1 for pairs from kept trajectories, 0 for real train pairs."""
        m, eh = params
        lg = scale_logits(_cast_to_half(m), _cast_to_half(eh), t0, t1)
        lb = scale_logits(base_m, base_eh, t0, t1)
        w_real = 1.0 - w_sel
        n_sel = jnp.maximum(w_sel.sum(), 1.0); n_real = jnp.maximum(w_real.sum(), 1.0)
        total, ces, kls, ces_r = 0.0, [], [], []
        for i, si in enumerate(trainable):
            lp = jax.nn.log_softmax(lg[i], -1)
            lq = jax.lax.stop_gradient(jax.nn.log_softmax(lb[i], -1))
            tgt = t1[:, bnd[si]:bnd[si + 1]]
            ce_b = -jnp.mean(jnp.take_along_axis(lp, tgt[..., None], -1)[..., 0], -1)       # (B,)
            kl_b = jnp.mean(jnp.sum(jnp.exp(lp) * (lp - lq), -1), -1)                       # (B,)
            ce = (w_sel * ce_b).sum() / n_sel
            kl = (w_sel * kl_b).sum() / n_sel
            ce_r = (w_real * ce_b).sum() / n_real
            total = total + sw[i] * (ce + beta * kl + a.real_weight * ce_r)
            ces.append(ce); kls.append(kl); ces_r.append(ce_r)
        return total, (jnp.stack(ces), jnp.stack(kls), jnp.stack(ces_r))

    optimizer = optax.chain(optax.clip_by_global_norm(a.grad_clip),
                            optax.inject_hyperparams(optax.adamw)(learning_rate=a.lr, weight_decay=a.weight_decay))
    opt_state = jax.device_put(optimizer.init(eqx.filter((model, exp_heads), eqx.is_inexact_array)), replicated)

    @eqx.filter_jit
    def train_step(model, exp_heads, opt_state, t0, t1, beta, w_sel):
        (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)((model, exp_heads), t0, t1, beta, w_sel)
        params = eqx.filter((model, exp_heads), eqx.is_inexact_array)
        # As train.py: None grads (leaves the loss does not reach) -> zeros for the optimizer, None again after.
        safe = jax.tree.map(lambda g, p: jnp.zeros_like(p) if (g is None and p is not None) else g,
                            grads, params, is_leaf=lambda x: x is None)
        updates, opt_state = optimizer.update(safe, opt_state, params)
        updates = jax.tree.map(lambda g, u: None if g is None else u, grads, updates, is_leaf=lambda x: x is None)
        model, exp_heads = eqx.apply_updates((model, exp_heads), updates)
        return model, exp_heads, opt_state, loss, aux

    val_ce = make_val_ce(config, scales_t0, pad0, scales_t1, pad1, attn_bias, scale_masks, trainable, replicated)

    # Sampling (rollout.py's path on its own mesh; parameters handed over as host arrays).
    cfg = SamplerConfig(method="ancestral", temperature=a.T)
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

    def rollouts(x0, rng):
        p, _ = eqx.partition(_cast_to_half((eqx.nn.inference_mode(model), eqx.nn.inference_mode(exp_heads))),
                             eqx.is_array)
        p = jax.tree.map(np.asarray, p)
        out = np.zeros((N, a.horizon + 1, P_t), np.uint16)
        out[:, 0] = x0
        tk = tc = th = 0.0
        nc = N // a.gen_chunks                   # --gen_chunks sequential sub-batches (memory; same rollouts per round)
        with jax.set_mesh(gmesh):
            gp = jax.device_put(p, g_rep)
            for c in range(a.gen_chunks):
                sl = slice(c * nc, (c + 1) * nc)
                x = jax.device_put(x0[sl].astype(np.int32), g_sh)
                for s in range(a.horizon):
                    t_ = time.time()
                    keys = jax.device_put(rng.integers(0, 2**32 - 1, size=(nc, 2), dtype=np.uint32), g_sh)
                    t1_ = time.time()
                    x = gen_jit(gp, consts, x, keys)
                    x.block_until_ready()
                    t2_ = time.time()
                    out[sl, s + 1] = np.asarray(x)
                    t3_ = time.time()
                    if s >= 2:                   # skip compilation
                        tk += t1_ - t_; tc += t2_ - t1_; th += t3_ - t2_
        n = max(a.horizon - 2, 1) * a.gen_chunks
        print(f"  generation per step: keys {tk / n * 1e3:.1f} ms, compute {tc / n * 1e3:.1f} ms, "
              f"host copy {th / n * 1e3:.1f} ms ({N} trajectories)", flush=True)
        return out

    beta = a.beta
    rng = np.random.default_rng(a.seed)
    log_path = os.path.join(a.out, "log_ranked.jsonl")

    def run_val():
        t = time.time()
        r = val_ce(model, exp_heads, val_ids, val_sub, a.val_batch)
        return r, time.time() - t

    def lr_at(s):
        return a.lr * min(1.0, (s + 1) / a.warmup_steps)

    r0, _ = run_val()
    print(f"round 0: val CE per token {r0['ce_per_token']:.4f}", flush=True)
    step = 0
    prev_surv, stopped = None, False
    for rnd in range(1, a.rounds + 1):
        t0 = time.time()
        if a.data_only:                          # control: real pairs only, no rollouts
            losses = []
            t1_ = time.time()
            w_dev = jax.device_put(np.zeros(a.batch_size, np.float32), NamedSharding(mesh, P("batch")))
            for _ in range(a.train_steps):
                rp = rng.choice(train_pairs, a.batch_size)
                bt0 = jax.device_put(ids[rp], NamedSharding(mesh, P("batch", None)))
                bt1 = jax.device_put(ids[rp + 1], NamedSharding(mesh, P("batch", None)))
                opt_state[1].hyperparams["learning_rate"] = jax.device_put(jnp.asarray(lr_at(step), jnp.float32), replicated)
                model, exp_heads, opt_state, loss, _ = train_step(
                    model, exp_heads, opt_state, bt0, bt1, jax.device_put(jnp.asarray(beta, jnp.float32), replicated), w_dev)
                step += 1; losses.append(float(loss))
            r, _ = run_val()
            print(f"round {rnd} (data only): loss {np.mean(losses):.3f}; val CE {r['ce_per_token']:.4f}; "
                  f"train {time.time() - t1_:.0f}s", flush=True)
            save_checkpoint(model, exp_heads, opt_state, rnd, step, os.path.join(a.out, f"round_{rnd}"), arch)
            continue
        rows = rng.choice(valid, a.starts, replace=False)
        x0 = np.repeat(ids[rows], a.samples, 0)
        traj = rollouts(x0, rng)
        t_gen = time.time() - t0
        # Token-space scores against each start's true sequence.
        true = np.stack([ids[r:r + a.horizon + 1] for r in rows])                  # (G, H+1, P)
        c_true = change_rates(true, off)                                            # (G, K)
        H_true = np.stack([entropies(t[1:], off, V) for t in true])
        c_roll = change_rates(traj, off)                                            # (N, K)
        H_roll = np.stack([entropies(t[1:], off, V) for t in traj])
        g = np.repeat(np.arange(a.starts), a.samples)
        lr_ratio = np.log(np.maximum(c_roll, 1e-6) / np.maximum(c_true[g], 1e-6))
        dH = H_roll - H_true[g]
        score = np.abs(lr_ratio).sum(1) + np.abs(dH).sum(1)
        # Windowed fine-scale entropies once; survival at horizon h uses the windows ending at or before h against
        # the truth's mean over those windows (the full horizon gives the filter exactly as before).
        ends = np.arange(a.win_stride, a.horizon + 1, a.win_stride)
        Wt = np.stack([win_ent(t, off, V, a.horizon, a.win, a.win_stride) for t in true])        # (G, n_win, 3)
        Wr = np.stack([win_ent(traj[n], off, V, a.horizon, a.win, a.win_stride) for n in range(N)])
        hz = [h for h in HORIZONS if h <= a.horizon] or [a.horizon]
        surv_h = []
        for h in hz:
            msk = ends <= h
            gap_h = (Wr[:, msk] - Wt[g][:, msk].mean(1, keepdims=True)).mean(2).min(1)
            surv_h.append(float((gap_h >= -a.blowup_gap).mean()))
        gmin = (Wr - Wt[g].mean(1, keepdims=True)).mean(2).min(1)
        alive = gmin >= -a.blowup_gap
        print(f"round {rnd} rollouts (model after {rnd - 1} updates): survival by horizon "
              + " ".join(f"{h}:{v:.0%}" for h, v in zip(hz, surv_h)), flush=True)
        if a.stop_rule and prev_surv is not None and all(x < y for x, y in zip(surv_h, prev_surv)):
            keep_round = rnd - 2
            src = a.init if keep_round == 0 else os.path.join(a.out, f"round_{keep_round}")
            dst = os.path.join(a.out, "final")
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src if keep_round == 0 else f"round_{keep_round}", dst)
            json.dump({"stopped_at_round": rnd, "kept_round": keep_round, "survival": surv_h,
                       "previous_survival": prev_surv, "horizons": hz},
                      open(os.path.join(a.out, "stop_rule.json"), "w"), indent=1)
            print(f"STOP: survival fell at every horizon ({' '.join(f'{y:.0%}->{x:.0%}' for x, y in zip(surv_h, prev_surv))}); "
                  f"keeping round {keep_round} as final", flush=True)
            stopped = True
            break
        prev_surv = surv_h
        keep = []
        for i in range(a.starts):
            if a.select == "random":             # control: no filter, no ranking
                keep.extend(rng.choice(np.flatnonzero(g == i), a.keep, replace=False).tolist())
                continue
            m = np.flatnonzero((g == i) & alive)
            keep.extend(m[np.argsort(score[m])[:a.keep]].tolist())
        keep = np.array(keep, int)
        t_score = time.time() - t0 - t_gen
        np.savez(os.path.join(a.out, f"audit_round_{rnd}.npz"), rows=rows, score=score, gmin=gmin, alive=alive,
                 keep=keep, lr_ratio=lr_ratio, dH=dH)
        if len(keep) == 0:
            print(f"round {rnd}: no survivors ({alive.mean():.0%}); skipping the update", flush=True)
            continue
        # Update on random consecutive pairs of the kept trajectories.
        kept = traj[keep].astype(np.int32)                                           # (Gk, H+1, P)
        ces, kls, ces_r, losses = [], [], [], []
        n_real = int(round(a.batch_size * a.real_frac)); n_sel = a.batch_size - n_real
        w_np = np.concatenate([np.ones(n_sel, np.float32), np.zeros(n_real, np.float32)])
        w_dev = jax.device_put(w_np, NamedSharding(mesh, P("batch")))
        t1_ = time.time()
        t_steps = []
        for _ in range(a.train_steps):
            ts_ = time.time()
            ti = rng.integers(0, len(kept), n_sel); si = rng.integers(0, a.horizon, n_sel)
            rp = rng.choice(train_pairs, n_real)
            bt0 = jax.device_put(np.concatenate([kept[ti, si], ids[rp]]), NamedSharding(mesh, P("batch", None)))
            bt1 = jax.device_put(np.concatenate([kept[ti, si + 1], ids[rp + 1]]), NamedSharding(mesh, P("batch", None)))
            opt_state[1].hyperparams["learning_rate"] = jax.device_put(jnp.asarray(lr_at(step), jnp.float32), replicated)
            model, exp_heads, opt_state, loss, (ce, kl, ce_r) = train_step(
                model, exp_heads, opt_state, bt0, bt1, jax.device_put(jnp.asarray(beta, jnp.float32), replicated), w_dev)
            ces_r.append(np.asarray(ce_r))
            step += 1
            losses.append(float(loss)); ces.append(np.asarray(ce)); kls.append(np.asarray(kl))
            t_steps.append(time.time() - ts_)
        print(f"  train step median {np.median(t_steps[2:] or t_steps):.2f} s", flush=True)
        t_train = time.time() - t1_
        r, t_val = run_val()
        kl_mean = float(np.mean(kls))
        beta_used = beta
        if a.fixed_beta:
            pass
        elif kl_mean > 2 * a.kl_target:
            beta = min(beta * 2, 64.0)
        elif kl_mean < a.kl_target / 2:
            beta = max(beta / 2, 1e-3)
        rec = {"round": rnd, "step": step, "rows": rows.tolist(), "survival_by_horizon": dict(zip(map(str, hz), surv_h)),
               "survivor_rate": float(alive.mean()), "starts_with_survivor": int(len(np.unique(g[alive]))),
               "n_kept": int(len(keep)), "gmin_q": np.percentile(gmin, [10, 50, 90]).tolist(),
               "beta": beta_used, "beta_next": beta, "kl_mean": kl_mean,
               "score_all": float(score.mean()), "score_kept": float(score[keep].mean()),
               "score_q": np.percentile(score, [10, 50, 90]).tolist(),
               "log_rate_ratio_all": lr_ratio.mean(0).tolist(), "log_rate_ratio_kept": lr_ratio[keep].mean(0).tolist(),
               "dH_all": dH.mean(0).tolist(), "dH_kept": dH[keep].mean(0).tolist(),
               "frac_coarse_fast": float((lr_ratio[:, 0] > np.log(2)).mean()),
               "loss": float(np.mean(losses)), "ce_scale": np.mean(ces, 0).tolist(), "kl_scale": np.mean(kls, 0).tolist(),
               "ce_real_scale": np.mean(ces_r, 0).tolist(),
               "val_ce_per_token": r["ce_per_token"], "val_ce_scale": r["ce_scale"],
               "seconds": {"gen": t_gen, "score": t_score, "train": t_train, "val": t_val}}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"round {rnd}: SURVIVORS {rec['survivor_rate']:.0%} ({rec['starts_with_survivor']}/{a.starts} starts, "
              f"{len(keep)} kept); beta {beta_used:g} -> {beta:g}; "
              f"score all {rec['score_all']:.3f} kept {rec['score_kept']:.3f} "
              f"(p10/50/90 {' '.join(f'{x:.2f}' for x in rec['score_q'])}); coarse rate x{np.exp(rec['log_rate_ratio_all'][0]):.2f}, "
              f"fast-coarse {rec['frac_coarse_fast']:.0%}; dH fine {np.mean(rec['dH_all'][-2:]):+.3f}; "
              f"loss {rec['loss']:.3f} KL {np.mean(rec['kl_scale']):.4f} CE kept {np.mean(rec['ce_scale']):.3f} "
              f"real {np.mean(rec['ce_real_scale']):.3f}; val CE {r['ce_per_token']:.4f}; "
              f"gen {t_gen:.0f}s train {t_train:.0f}s", flush=True)
        save_checkpoint(model, exp_heads, opt_state, rnd, step, os.path.join(a.out, f"round_{rnd}"), arch)
    if not stopped:
        save_checkpoint(model, exp_heads, opt_state, a.rounds, step, os.path.join(a.out, "final"), arch)
    print(f"done ({time.time() - t_run:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
