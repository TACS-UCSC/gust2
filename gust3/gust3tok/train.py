"""Train the GUST-3 tokenizer (TOKENIZER_SPEC.md sections 5, 6, 12).

Main run (warm-up, then constant learning rate; full checkpoints at fixed passes):

    python -m gust3tok.train --run_dir RUN --quantizer phaedra --ladder B --batch_size 128

Resume the main run from RUN/latest:            add --resume
Cooldown branch from a pass checkpoint, then evaluate it:

    python -m gust3tok.train --run_dir RUN --cooldown_from RUN/pass_005

The learning rate is passed into the step as a number, so the optimizer state does not
depend on the schedule and a cooldown branch loads the main-run state unchanged. The data
position is the number of frames seen (see data.FrameOrder).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import NamedSharding, PartitionSpec as P

from . import data as D
from .metrics import area_mse, area_mse_per_channel
from .model import ModelConfig, Tokenizer, cast_half, count_params
from .msrq import init_scales
from .quantizers import DEFAULT_LOSS_WEIGHTS
from .layers import wrap_resize

PASS_FRAMES = D.TRAIN[1] - D.TRAIN[0]          # 508,428 frames = one pass


# ---------------------------------------------------------------- setup


def check_gpus_free(max_used_mib=1024):
    """Stop if a visible GPU already holds memory (another job). JAX's memory limit does
    not account for other processes, so a shared GPU fails at the first step (seen: another
    project started on GPU 3 shortly before run 1)."""
    import subprocess
    if os.environ.get("JAX_PLATFORMS", "").startswith("cpu"):
        return
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=30).stdout
    except Exception:
        return
    used = {int(a): int(b) for a, b in (l.split(",") for l in out.strip().splitlines())}
    ids = [int(v) for v in vis.split(",") if v.strip()] if vis else sorted(used)
    busy = {i: used[i] for i in ids if used.get(i, 0) > max_used_mib}
    if busy:
        raise SystemExit(f"GPUs already in use by other processes (MiB): {busy}. "
                         "Pick free GPUs with CUDA_VISIBLE_DEVICES.")


class Watchdog:
    """Exit the process if training makes no progress for ``timeout`` seconds. When one
    GPU fails (for example out of memory), the others wait forever in the all-reduce;
    this turns that hang into an error exit."""

    def __init__(self, timeout):
        import threading
        self.timeout, self.last = timeout, time.time()
        if timeout > 0:
            threading.Thread(target=self._run, daemon=True).start()

    def beat(self):
        self.last = time.time()

    def pause(self):
        """For long phases with no steps (the final evaluation of a cooldown branch)."""
        self.timeout = float("inf")

    def _run(self):
        while True:
            time.sleep(30)
            if time.time() - self.last > self.timeout:
                print(f"WATCHDOG: no progress for {self.timeout:.0f} s; exiting", flush=True)
                os._exit(3)


def make_mesh(n=None):
    devs = jax.devices()[: n or None]
    return jax.make_mesh((len(devs),), ("batch",), devices=devs,
                         axis_types=(jax.sharding.AxisType.Auto,))


def make_optimizer(weight_decay=1e-4, clip=0.5):
    """adamw without the learning-rate step: updates = -lr * (adam + wd * p), with lr
    applied in the train step. Weight decay skips the per-scale log factors."""
    def mask(params):
        m = eqx.tree_at(lambda m: m.rq.log_scale, jax.tree.map(lambda _: True, params), False)
        if getattr(params.encoder, "out_mean", None) is not None:
            m = eqx.tree_at(lambda m_: m_.encoder.out_mean, m, False)
        if getattr(params.encoder, "out_std", None) is not None:
            m = eqx.tree_at(lambda m_: m_.encoder.out_std, m, False)
        if getattr(params.rq, "res_mean", None) is not None:
            m = eqx.tree_at(lambda m_: m_.rq.res_mean, m, False)
        return m
    return optax.chain(optax.clip_by_global_norm(clip), optax.scale_by_adam(),
                       optax.add_decayed_weights(weight_decay, mask=mask))


def lr_main(step, lr, warmup):
    return lr * min(1.0, (step + 1) / warmup)


def lr_cosine(step, lr, warmup, total):
    """Linear warm-up, then cosine decay to zero at ``total`` steps."""
    if step < warmup:
        return lr * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr * 0.5 * (1.0 + math.cos(math.pi * t))


def lr_cooldown(i, n, lr):
    """1 - sqrt(progress); i in [0, n)."""
    return lr * (1.0 - math.sqrt(i / n))


# ---------------------------------------------------------------- loss and step


class Step:
    """The train step, compiled with plain ``jax.jit``.

    ``eqx.filter_jit`` (equinox 0.13) waits for every call to finish, which serialises the
    host and the GPU: the next batch's host-to-device copy could not overlap the step. Here
    the model is split into arrays and static structure once, and the arrays go through
    ``jax.jit``, so a call returns as soon as the step is queued. Only the model and the
    optimizer state are donated.
    """

    def __init__(self, model, static, w_lat, loss_weights, optimizer, freeze_scales=False,
                 track_scales=None, track_decay=0.99, ladder_weight=0.0,
                 trunc_mode="off", trunc_weight=1.0, channel_weighting=False,
                 channel_decay=0.99):
        """channel_weighting: divide each channel's reconstruction error by a running average
        of that channel's own error (no gradient through the average), rescaled so the loss
        keeps the size of the unweighted mean. Each channel's relative improvement then counts
        the same; smooth fields (z500, msl) stop being drowned out by hard ones (precip,
        winds). The running average is passed in and out of the step as ``chan_ema``."""
        """track_scales: None (factors learned by gradient, as before) or the target RMS of
        res/s per code (msrq.target_spread). When set, the factors are not trained; after each
        step each log factor moves toward log(RMS of that scale's residual / target) by an
        exponential moving average (decay ``track_decay``), as GUST-2's EMA codebook followed
        its residuals. Frozen outside training, so tokens stay deterministic."""
        _, self.static_def = eqx.partition(model, eqx.is_array)
        st = jnp.asarray(static, jnp.bfloat16)
        wl = jnp.asarray(w_lat, jnp.float32)
        static_def = self.static_def
        target = None if track_scales is None else jnp.asarray(track_scales, jnp.float32)[None]

        def loss_fn(model, x, key, chan_ema):
            enc, dec = cast_half(model.encoder), cast_half(model.decoder)
            target = x.astype(jnp.float32)          # float16 frame, exact in float32
            x = x.astype(jnp.bfloat16)
            keys = jax.random.split(key, x.shape[0])
            centre = model.encoder.out_mean is not None
            z_all = jax.vmap(lambda xx: enc(xx, st, raw=centre))(x).astype(jnp.float32)
            z_raw = z_all
            if centre:
                # batch mean per channel, WITH gradient: a constant offset cancels exactly
                # and gets zero gradient (the drift seen in runs 1c-2c cannot happen)
                batch_mu = jnp.mean(z_all, axis=(0, 2, 3))
                z_all = z_all - batch_mu[None, :, None, None]
            scale_ = model.encoder.out_std is not None
            if scale_:
                # batch RMS per channel, WITH gradient: the latent's overall size cannot drift
                batch_sd = jnp.sqrt(jnp.mean(z_all ** 2, axis=(0, 2, 3)) + 1e-12)
                z_all = z_all / batch_sd[None, :, None, None]

            K = len(model.rq.ladder)

            def one(z_e, kk, tgt):
                out = model.rq(z_e, key=kk, train=True)
                y = dec(out.zq, st)                 # float32 latent; decoder casts after proj
                # Truncation loss (v8): decode the ladder's sum up to a coarser scale and
                # score it against the full frame, so coarse prefixes must carry as much of
                # the frame as they can (and decode on their own). Gradient reaches the
                # encoder through the coarse codes, as for the full reconstruction.
                if trunc_mode == "random":
                    kt = jax.random.randint(jax.random.fold_in(kk, 7), (), 0, K - 1)
                    pls = jnp.stack([model.rq.partial_latent(f) for f in out.partial_sums[:-1]])
                    yt = dec(pls[kt], st)
                    tl = area_mse(yt, tgt, wl)
                    tvec = jax.nn.one_hot(kt, K - 1) * tl          # loss in its scale's slot
                    tcnt = jax.nn.one_hot(kt, K - 1)
                elif trunc_mode == "all":
                    tvec = jnp.stack([area_mse(dec(model.rq.partial_latent(f), st), tgt, wl)
                                      for f in out.partial_sums[:-1]])
                    tcnt = jnp.ones((K - 1,))
                else:
                    tvec = tcnt = jnp.zeros((K - 1,))
                if ladder_weight > 0:
                    # VAR-style ladder term (VAR's codebook term, models/quant.py): after each
                    # scale, the running sum at latent resolution should approximate the
                    # latent. Computed on a gradient-blocked latent, so only the ladder's
                    # convolutions learn from it, never the encoder (unlike commitment).
                    zs = jax.lax.stop_gradient(z_e)
                    lad = model.rq(zs, key=kk, train=True)
                    lterm = jnp.mean(jnp.stack([
                        jnp.mean((wrap_resize(f, *zs.shape[1:]) - zs) ** 2)
                        for f in lad.partial_sums])) / jnp.mean(zs ** 2)
                else:
                    lterm = jnp.zeros(())
                # latent error left after each scale, relative to |z_e|^2 (cheap diagnostic)
                zz = jax.lax.stop_gradient(z_e)
                rel = jnp.stack([jnp.mean((zz - wrap_resize(jax.lax.stop_gradient(f), *zz.shape[1:])) ** 2)
                                 for f in out.partial_sums]) / jnp.mean(zz ** 2)
                st_ = dict(out.stats)
                st_["z_e_rms"] = jnp.sqrt(jnp.mean(zz ** 2))
                return y, out.losses, out.ids, rel, st_, lterm, tvec, tcnt

            y, losses, ids, rel, stats, lterms, tvecs, tcnts = jax.vmap(one)(z_all, keys, target)
            recon = area_mse(y, target, wl)
            aux = {"recon": recon}
            if channel_weighting:
                e_c = area_mse_per_channel(y, target, wl)              # (C,)
                e_sg = jax.lax.stop_gradient(e_c)
                m = jnp.where(chan_ema > 0, chan_ema, e_sg)             # first step: own value
                total = jnp.mean(e_c / m) * jnp.mean(m)
                aux["recon_weighted"] = total
                aux["chan_err"] = e_sg
            else:
                total = recon
            if ladder_weight > 0:
                aux["ladder"] = jnp.mean(lterms)
                total = total + ladder_weight * aux["ladder"]
            if trunc_mode != "off":
                # mean over the truncated decodes in this batch; per-scale means for logging
                aux["trunc"] = jnp.sum(tvecs) / jnp.maximum(jnp.sum(tcnts), 1.0)
                total = total + trunc_weight * aux["trunc"]
                aux["trunc_by_scale"] = jnp.sum(tvecs, 0) / jnp.maximum(jnp.sum(tcnts, 0), 1.0)
            for name, v in losses.items():
                m = jnp.mean(v)
                aux[name] = m
                total = total + loss_weights.get(name, 0.0) * m
            aux["total"] = total
            aux["latent_rel_err"] = jnp.mean(rel, axis=0)
            aux["z_e_raw_rms"] = jnp.sqrt(jnp.mean(jax.lax.stop_gradient(z_raw) ** 2))
            if centre:
                aux["enc_out_mean"] = jax.lax.stop_gradient(batch_mu)
            if scale_:
                aux["enc_out_std"] = jax.lax.stop_gradient(batch_sd)
            for k_, v_ in stats.items():
                aux[k_] = jnp.mean(v_, axis=0)      # over the batch (keeps per-channel means)
            return total, (aux, ids)

        def step(lr, params, opt_state, x, key, chan_ema):
            model = eqx.combine(params, static_def)
            (_, (aux, ids)), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
                model, x, key, chan_ema)
            if channel_weighting:
                e = aux.pop("chan_err")
                new_ema = jnp.where(chan_ema > 0, channel_decay * chan_ema + (1 - channel_decay) * e, e)
            else:
                new_ema = chan_ema
            if freeze_scales or track_scales is not None:
                grads = eqx.tree_at(lambda g: g.rq.log_scale, grads,
                                    jnp.zeros_like(model.rq.log_scale))
            p = eqx.filter(model, eqx.is_inexact_array)
            updates, opt_state = optimizer.update(eqx.filter(grads, eqx.is_inexact_array),
                                                  opt_state, p)
            updates = jax.tree.map(lambda u: -lr * u, updates)
            if freeze_scales or track_scales is not None:   # also stops carried momentum
                updates = eqx.tree_at(lambda u: u.rq.log_scale, updates,
                                      jnp.zeros_like(model.rq.log_scale))
            model = eqx.apply_updates(model, updates)
            if track_scales is not None:
                K, C = model.rq.log_scale.shape
                ms = jnp.stack([jnp.stack([aux[f"res_ms/s{k}/{c}"] for c in range(C)])
                                for k in range(K)])                         # batch mean square
                want = 0.5 * jnp.log(jnp.maximum(ms, 1e-16)) - jnp.log(target)
                ls = track_decay * model.rq.log_scale + (1 - track_decay) * want
                model = eqx.tree_at(lambda m: m.rq.log_scale, model, ls)
                if model.encoder.out_mean is not None:  # encoder output running mean
                    om = track_decay * model.encoder.out_mean + (1 - track_decay) * aux["enc_out_mean"]
                    model = eqx.tree_at(lambda m: m.encoder.out_mean, model, om)
                if model.encoder.out_std is not None:   # running RMS (geometric average)
                    os_ = jnp.exp(track_decay * jnp.log(model.encoder.out_std)
                                  + (1 - track_decay) * jnp.log(aux["enc_out_std"]))
                    model = eqx.tree_at(lambda m: m.encoder.out_std, model, os_)
                if model.rq.res_mean is not None:       # running mean, same decay
                    mb = jnp.stack([aux[f"res_mean/s{k}"] for k in range(K)])   # (K, D)
                    rm = track_decay * model.rq.res_mean + (1 - track_decay) * mb
                    model = eqx.tree_at(lambda m: m.rq.res_mean, model, rm)
            aux["grad_norm"] = optax.global_norm(grads)
            return eqx.partition(model, eqx.is_array)[0], opt_state, aux, ids, new_ema

        self._jit = jax.jit(step, donate_argnums=(1, 2))
        self.chan_ema = jnp.zeros((36,), jnp.float32)
        self._compiled = None

    def compile_and_check(self, lr, model, opt_state, x_spec, key, margin=0.97, log=print):
        """Compile ahead of time and stop if the step cannot fit in device memory.

        Without this, a device that runs out of memory fails alone and the others wait
        forever in the gradient all-reduce (seen at batch 128 on 4 GPUs)."""
        params = eqx.partition(model, eqx.is_array)[0]
        c = self._jit.lower(lr, params, opt_state, x_spec, key, self.chan_ema).compile()
        ma = c.memory_analysis()
        need = (ma.temp_size_in_bytes + ma.argument_size_in_bytes + ma.output_size_in_bytes
                - ma.alias_size_in_bytes)
        stats = jax.local_devices()[0].memory_stats() or {}
        limit = stats.get("bytes_limit", 0)
        log(f"step memory per device: {need / 2**30:.1f} GiB "
            f"(scratch {ma.temp_size_in_bytes / 2**30:.1f}); limit {limit / 2**30:.1f} GiB")
        if limit and need > margin * limit:
            raise SystemExit(f"step needs {need / 2**30:.1f} GiB per device, over "
                             f"{margin:.0%} of the {limit / 2**30:.1f} GiB limit: lower the batch size")
        self._compiled = c
        return ma

    def __call__(self, lr, model, opt_state, x, key):
        params = eqx.partition(model, eqx.is_array)[0]
        fn = self._compiled if self._compiled is not None else self._jit
        try:
            p, opt_state, aux, ids, self.chan_ema = fn(lr, params, opt_state, x, key, self.chan_ema)
        except (TypeError, ValueError):            # input layout differs from the AOT compile
            if fn is self._jit:
                raise
            self._compiled = None
            p, opt_state, aux, ids, self.chan_ema = self._jit(lr, params, opt_state, x, key,
                                                              self.chan_ema)
        return eqx.combine(p, self.static_def), opt_state, aux, ids


def make_step(static, w_lat, loss_weights, optimizer, model=None):
    """Kept for callers that build the step before the model exists (needs ``model``)."""
    return Step(model, static, w_lat, loss_weights, optimizer)


# ---------------------------------------------------------------- checkpoints


def save_checkpoint(path, model, opt_state, state: dict):
    tmp = path + ".tmp"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    eqx.tree_serialise_leaves(os.path.join(tmp, "encoder.eqx"), model.encoder)
    eqx.tree_serialise_leaves(os.path.join(tmp, "decoder.eqx"), model.decoder)
    eqx.tree_serialise_leaves(os.path.join(tmp, "rq.eqx"), model.rq)
    eqx.tree_serialise_leaves(os.path.join(tmp, "opt_state.eqx"), opt_state)
    with open(os.path.join(tmp, "training_state.json"), "w") as f:
        json.dump(state, f, indent=1)
    if os.path.islink(path):
        os.unlink(path)
    elif os.path.exists(path):
        shutil.rmtree(path)
    os.rename(tmp, path)


def save_rolling(run_dir, model, opt_state, state, keep):
    """Save to run_dir/step_NNNNNNN, point run_dir/latest at it, keep the newest ``keep``."""
    import glob
    path = os.path.join(run_dir, "step_%07d" % state["step"])
    save_checkpoint(path, model, opt_state, state)
    link = os.path.join(run_dir, "latest")
    if os.path.islink(link) or not os.path.exists(link):
        if os.path.islink(link):
            os.unlink(link)
        os.symlink(os.path.basename(path), link)
    else:                                   # an old-style directory: replace it
        shutil.rmtree(link)
        os.symlink(os.path.basename(path), link)
    import re
    olds = sorted(o for o in glob.glob(os.path.join(run_dir, "step_*"))
                  if re.fullmatch(r"step_\d{7}", os.path.basename(o)))   # not the _kept ones
    for o in olds[:-keep]:
        shutil.rmtree(o)


def load_checkpoint(path, with_opt=False):
    with open(os.path.join(path, "training_state.json")) as f:
        state = json.load(f)
    cfg = ModelConfig.from_dict(state["model_config"])
    model = Tokenizer(cfg, key=jax.random.PRNGKey(0))
    model = eqx.tree_at(lambda m: m.encoder, model,
                        eqx.tree_deserialise_leaves(os.path.join(path, "encoder.eqx"), model.encoder))
    model = eqx.tree_at(lambda m: m.decoder, model,
                        eqx.tree_deserialise_leaves(os.path.join(path, "decoder.eqx"), model.decoder))
    model = eqx.tree_at(lambda m: m.rq, model,
                        eqx.tree_deserialise_leaves(os.path.join(path, "rq.eqx"), model.rq))
    opt_state = None
    if with_opt:
        opt = make_optimizer(state["args"]["weight_decay"], state["args"]["clip"])
        like = opt.init(eqx.filter(model, eqx.is_inexact_array))
        opt_state = eqx.tree_deserialise_leaves(os.path.join(path, "opt_state.eqx"), like)
    return model, opt_state, state


# ---------------------------------------------------------------- logging


def run_tags(config):
    """Tags that say what a run is: arm, quantizer, and which stabilizers are on."""
    m = config.get("model", {})
    t = [f"arm-{m.get('ladder', '?')}", m.get("quantizer", "?")]
    t.append("commit-on" if config.get("commit") else "commit-off")
    if config.get("ladder_weight"):
        t.append("ladder-term")
    if config.get("trunc_mode") and config.get("trunc_mode") != "off":
        t.append("trunc-" + config["trunc_mode"])
    if config.get("schedule") == "cosine":
        t.append("cosine")
    if config.get("channel_weighting"):
        t.append("channel-weighted")
    if m.get("phaedra_splits", 1) > 1:
        t.append(f"splits-{m['phaedra_splits']}")
    if m.get("dec_depth3"):
        t.append("dec-hires-attn")
    if m.get("ladder_blend"):
        t.append(f"ladder-blend-{m['ladder_blend']}")
    if config.get("scale_mode") == "track":
        t.append("scales-tracked")
    for key, tag in (("enc_out_norm", "out-weightnorm"), ("center_residuals", "resid-centred"),
                     ("enc_out_center", "bn-centre"), ("enc_out_scale", "bn-scale")):
        if m.get(key):
            t.append(tag)
    return t


class Logger:
    def __init__(self, args, run_dir, config, job_type, name_suffix=""):
        self.wb = None
        self.path = os.path.join(run_dir, f"log_{job_type}{name_suffix}.jsonl")
        if args.wandb:
            try:
                import wandb
                rid = (args.wandb_id or os.path.basename(os.path.normpath(run_dir))) + \
                    ("" if job_type == "main" else f"-{job_type}{name_suffix}")
                tags = run_tags(config) + [t for t in (args.wandb_tags or "").split(",") if t]
                name = (args.wandb_name or rid) + ("" if job_type == "main" else
                                                    f" · cooldown {name_suffix.strip('_')}")
                self.wb = wandb.init(project=args.wandb_project, group=args.wandb_group or
                                     os.path.basename(os.path.normpath(run_dir)),
                                     name=name, id=rid, resume="allow", job_type=job_type,
                                     tags=tags, notes=args.wandb_notes,
                                     config=config, dir=args.wandb_dir or run_dir)
            except Exception as e:      # no login on the node yet: keep going, log to file
                print(f"wandb unavailable ({e}); logging to {self.path} only")

    def log(self, d, step, figs=None):
        rec = {"step": step, **{k: (float(v) if np.ndim(v) == 0 else np.asarray(v).tolist())
                                for k, v in d.items()}}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.wb is not None:
            import wandb
            payload = dict(d)
            for k, fig in (figs or {}).items():
                payload[k] = wandb.Image(fig)
            self.wb.log(payload, step=step)
        if figs:
            import matplotlib.pyplot as plt
            for fig in figs.values():
                plt.close(fig)

    def finish(self):
        if self.wb is not None:
            self.wb.finish()


def batch_usage(ids, rq):
    """Share of codes used and entropy in this batch, per scale and code (cheap)."""
    out = {}
    q = rq.quantizer
    for k, (h, w) in enumerate(rq.ladder):
        for c, name in enumerate(q.code_names):
            a = np.asarray(ids[k][c]).reshape(-1)
            cnt = np.bincount(a, minlength=q.code_sizes[c])
            p = cnt[cnt > 0] / a.size
            out[f"batch_usage/s{k}_{h}x{w}/{name}/share_used"] = (cnt > 0).mean()
            out[f"batch_usage/s{k}_{h}x{w}/{name}/entropy_bits"] = -(p * np.log2(p)).sum()
    return out


# ---------------------------------------------------------------- main


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--data_root", default="/opt/dlami/nvme/gust3")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cooldown_from", default=None, help="pass checkpoint to cool down from")
    # model
    ap.add_argument("--quantizer", default="phaedra", choices=["phaedra", "fsq", "bsq"])
    ap.add_argument("--ladder", default="B")
    ap.add_argument("--model_json", default=None, help="JSON of ModelConfig overrides")
    ap.add_argument("--commit", action="store_true",
                    help="switch the commitment terms on (default off since 2026-11-17: with them "
                         "on, every run broke within about one pass; they are still logged)")
    ap.add_argument("--max_core_rms", type=float, default=4.0,
                    help="abort when an FSQ-core input RMS stays above this (saturation)")
    ap.add_argument("--core_std", default=None,
                    help="comma list: FSQ-core input spread per code at init (msrq.DEFAULT_CORE_STD)")
    # optimisation
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint_passes", default="5,10,20,40,60")
    ap.add_argument("--max_passes", type=float, default=60)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (tests)")
    ap.add_argument("--save_every", type=int, default=2000, help="steps between rolling saves")
    ap.add_argument("--keep_ckpts", type=int, default=4, help="rolling checkpoints kept")
    ap.add_argument("--save_steps", default="", help="comma list of extra steps to save (kept)")
    ap.add_argument("--init_from", default=None,
                    help="branch: start from this checkpoint with this run's own settings")
    ap.add_argument("--freeze_scales", action="store_true",
                    help="do not train the per-scale factors")
    ap.add_argument("--scale_mode", default="track", choices=["track", "learn"],
                    help="per-scale factors: follow a running RMS of the residual (track, "
                         "default since 2026-11-17) or learn by gradient")
    ap.add_argument("--schedule", default="constant", choices=["constant", "cosine"],
                    help="constant (then cooldown branches) or cosine to zero over max_passes")
    ap.add_argument("--trunc_mode", default="off", choices=["off", "random", "all"],
                    help="extra decode of a truncated ladder per frame: one random scale, or all")
    ap.add_argument("--trunc_weight", type=float, default=1.0)
    ap.add_argument("--channel_weighting", action="store_true",
                    help="scale each channel's error by a running average of its own error")
    ap.add_argument("--channel_decay", type=float, default=0.99)
    ap.add_argument("--ladder_weight", type=float, default=1.0,
                    help="weight of the VAR-style ladder term (0: off); relative mean squared "
                         "error of each scale's running sum against the latent, averaged")
    ap.add_argument("--track_decay", type=float, default=0.95,
                    help="EMA decay of the tracked statistics (0.95: follows in ~20 steps)")
    ap.add_argument("--abort_factor", type=float, default=20.0,
                    help="abort when the loss stays this many times above its running median")
    # cooldown
    ap.add_argument("--cooldown_frac", type=float, default=0.15)
    ap.add_argument("--cooldown_min", type=int, default=1000)
    # data
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--prefetch", type=int, default=3)
    ap.add_argument("--device_prefetch", type=int, default=2,
                    help="batches copied to the GPUs ahead of time (0: copy in the loop)")
    ap.add_argument("--n_devices", type=int, default=0)
    ap.add_argument("--hang_timeout", type=float, default=1200,
                    help="exit if no step finishes for this many seconds (0: off)")
    ap.add_argument("--overfit_one_batch", action="store_true")
    ap.add_argument("--train_frames", default=None, help="lo,hi frame range (default: train years)")
    # logging and evaluation
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--usage_every", type=int, default=500)
    ap.add_argument("--val_every", type=int, default=5000)
    ap.add_argument("--val_frames", type=int, default=32, help="frames for in-run validation")
    ap.add_argument("--eval_every_hours", type=int, default=6, help="cooldown evaluation frames")
    ap.add_argument("--eval_max_frames", type=int, default=0)
    ap.add_argument("--eval_frames", default=None, help="lo,hi frame range override (tests)")
    ap.add_argument("--eval_batch", type=int, default=16)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb_project", default="gust3-tokenizer")
    ap.add_argument("--wandb_group", default=None)
    ap.add_argument("--wandb_id", default=None)
    ap.add_argument("--wandb_name", default=None, help="display name (default: run folder)")
    ap.add_argument("--wandb_tags", default=None, help="extra comma-separated tags")
    ap.add_argument("--wandb_notes", default=None, help="one-line description")
    ap.add_argument("--wandb_dir", default=None)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    check_gpus_free()
    watchdog = Watchdog(args.hang_timeout)
    os.makedirs(args.run_dir, exist_ok=True)
    mesh = make_mesh(args.n_devices or None)
    nd = mesh.size
    assert args.batch_size % nd == 0, "batch size must divide over the devices"
    rep = NamedSharding(mesh, P())
    bsh = NamedSharding(mesh, P("batch"))
    print(f"devices: {nd} x {jax.devices()[0].device_kind}")

    static = D.load_static()
    w_lat = D.area_weights()
    in_root = os.path.join(args.data_root, "frames_v1")
    reader = D.ShardReader(in_root, np.float16)
    lo, hi = (tuple(map(int, args.train_frames.split(","))) if args.train_frames else D.TRAIN)
    pass_frames = hi - lo                   # 508,428 for the training years

    cooldown = args.cooldown_from is not None
    if cooldown or args.resume or args.init_from:
        src = args.cooldown_from or args.init_from or os.path.join(args.run_dir, "latest")
        model, opt_state, state = load_checkpoint(src, with_opt=True)
        cfg = ModelConfig.from_dict(state["model_config"])
        saved = state["args"]
        # a branch (--init_from) keeps its own optimisation settings; resume and cooldown
        # take the main run's
        keys_ = ("quantizer", "ladder", "seed") if args.init_from else \
            ("quantizer", "ladder", "lr", "weight_decay", "clip", "seed", "commit",
             "scale_mode", "track_decay", "core_std", "ladder_weight", "schedule",
             "trunc_mode", "trunc_weight", "max_passes", "channel_weighting", "channel_decay")
        for k in keys_:
            if k in saved:
                setattr(args, k, saved[k])
        step, seen = state["step"], state["frames_seen"]
        key = jnp.asarray(state["key"], jnp.uint32)
        print(f"loaded {src}: step {step}, {seen / pass_frames:.3f} passes")
    else:
        over = json.loads(args.model_json) if args.model_json else {}
        cfg = ModelConfig(quantizer=args.quantizer, ladder=args.ladder, **over)
        key = jax.random.PRNGKey(args.seed)
        key, kinit = jax.random.split(key)
        model = Tokenizer(cfg, key=kinit)
        step, seen = 0, 0
        opt_state = None

    loss_weights = DEFAULT_LOSS_WEIGHTS[cfg.quantizer] if args.commit else {}
    optimizer = make_optimizer(args.weight_decay, args.clip)
    config = {**vars(args), "model": dataclasses.asdict(cfg), "loss_weights": loss_weights,
              "n_devices": nd, "params_encoder": count_params(model.encoder),
              "params_decoder": count_params(model.decoder),
              "positions_per_frame": int(sum(h * w for h, w in model.rq.ladder))}
    print(json.dumps({k: config[k] for k in ("params_encoder", "params_decoder",
                                             "positions_per_frame", "loss_weights")}))

    order = D.FrameOrder(args.seed, lo, hi)
    if args.overfit_one_batch:
        fixed = D.read_frames(reader, order.frames(0, args.batch_size))

    def batches(start):
        if args.overfit_one_batch:
            while True:
                yield None, fixed
        loader = D.BatchLoader(reader, order, args.batch_size, start=start,
                               workers=args.workers, prefetch=args.prefetch)
        try:
            yield from loader
        finally:
            loader.close()

    it = batches(seen)

    if opt_state is None:
        # factors per scale and code, set on the first batch (section 12), then optimizer
        _, x0 = next(it)
        st_j = jnp.asarray(static)
        ze = eqx.filter_jit(lambda m, x: jax.vmap(lambda xx: m.encoder(xx, st_j, raw=True))(x))(
            model, jnp.asarray(x0[: min(64, len(x0))], jnp.float32))
        if model.encoder.out_mean is not None:            # start the running mean here
            mu0 = jnp.mean(ze, axis=(0, 2, 3))
            model = eqx.tree_at(lambda m: m.encoder.out_mean, model, mu0)
            ze = ze - mu0[None, :, None, None]
        if model.encoder.out_std is not None:             # and the running RMS
            sd0 = jnp.sqrt(jnp.mean(ze ** 2, axis=(0, 2, 3)) + 1e-12)
            model = eqx.tree_at(lambda m: m.encoder.out_std, model, sd0)
            ze = ze / sd0[None, :, None, None]
        core_std = tuple(float(v) for v in args.core_std.split(",")) if args.core_std else None
        model = eqx.tree_at(lambda m: m.rq, model, init_scales(model.rq, ze, core_std))
        print("initial log scale factors:", np.round(np.asarray(model.rq.log_scale), 3).tolist())
        opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
        it = batches(seen)          # restart so the first batch is also trained on

    model = jax.device_put(model, rep)
    opt_state = jax.device_put(opt_state, rep)
    from .msrq import target_spread
    core_std = tuple(float(v) for v in args.core_std.split(",")) if args.core_std else None
    track = (np.asarray(target_spread(model.rq.quantizer, core_std))
             if args.scale_mode == "track" and not args.freeze_scales else None)
    train_step = Step(model, static, w_lat, loss_weights, optimizer, args.freeze_scales,
                      track_scales=track, track_decay=args.track_decay,
                      ladder_weight=args.ladder_weight,
                      trunc_mode=args.trunc_mode, trunc_weight=args.trunc_weight,
                      channel_weighting=args.channel_weighting, channel_decay=args.channel_decay)
    train_step.compile_and_check(
        jnp.float32(args.lr), model, opt_state,
        jax.ShapeDtypeStruct((args.batch_size,) + D.FRAME_SHAPE, jnp.float16, sharding=bsh), key)

    if cooldown:
        n_cool = max(args.cooldown_min, int(round(args.cooldown_frac * step)))
        tag = os.path.basename(os.path.normpath(args.cooldown_from))
        out_dir = os.path.join(args.run_dir, "cooldown_" + tag)
        logger = Logger(args, args.run_dir, config, "cooldown", "_" + tag)
        lr_of = lambda s, i: lr_cooldown(i, n_cool, args.lr)
        last_step = step + n_cool
        print(f"cooldown from step {step}: {n_cool} steps to {last_step}")
    else:
        logger = Logger(args, args.run_dir, config, "main")
        last_step = int(math.ceil(args.max_passes * pass_frames / args.batch_size))
        if args.schedule == "cosine":
            total_steps = last_step
            lr_of = lambda s, i: lr_cosine(s, args.lr, args.warmup, total_steps)
        else:
            lr_of = lambda s, i: lr_main(s, args.lr, args.warmup)
        if args.overfit_one_batch:          # passes are meaningless on one batch
            last_step = step + (args.max_steps or 1000)
        elif args.max_steps:
            last_step = min(last_step, step + args.max_steps)
        ck_passes = sorted(float(p) for p in args.checkpoint_passes.split(","))
        with open(os.path.join(args.run_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=1, default=str)

    quick_val = None
    if not cooldown and not args.overfit_one_batch and args.val_every:
        val_frames = D.eval_frames(D.VAL, 6)
        val_frames = val_frames[:: len(val_frames) // args.val_frames][: args.val_frames]
        quick_val = make_quick_val(val_frames, args, mesh)
    pass_maps = None
    if not cooldown and not args.overfit_one_batch:
        try:
            pass_maps = make_pass_maps(args, mesh)
        except Exception as e:                 # e.g. no validation years in a test data root
            print(f"pass maps off: {e}")

    def state_dict():
        return {"step": step, "frames_seen": seen, "passes": seen / pass_frames,
                "batch_size": args.batch_size, "key": np.asarray(key).tolist(),
                "model_config": dataclasses.asdict(cfg), "args": vars(args),
                "lr_last": float(lr), "time": time.time()}

    dev_it = D.DevicePrefetcher(it, bsh, args.device_prefetch) if args.device_prefetch else None
    t_last, n_last, wait, h2d = time.time(), 0, 0.0, 0.0
    hist, core_hist = [], []
    save_steps = {int(v) for v in args.save_steps.split(",") if v.strip()}
    start_step = step
    lr = 0.0
    while step < last_step:
        t_w = time.time()
        if dev_it is not None:
            _, xd = next(dev_it)                # already on the devices
            wait += time.time() - t_w
        else:
            _, x = next(it)
            wait += time.time() - t_w
            t_h = time.time()
            xd = jax.device_put(x, bsh)
            h2d += time.time() - t_h
        key, sk = jax.random.split(key)
        lr = lr_of(step, step - start_step)
        model, opt_state, aux, ids = train_step(jnp.float32(lr), model, opt_state, xd, sk)
        watchdog.beat()
        step += 1
        seen += args.batch_size
        n_last += 1
        if step % args.log_every == 0 or step == last_step:
            aux = jax.device_get(aux)
            if not np.isfinite(aux["total"]):
                raise FloatingPointError(f"non-finite loss at step {step}: {aux}")
            dt = time.time() - t_last
            rec = {}
            for k, v in aux.items():
                if k == "latent_rel_err":
                    continue
                if np.ndim(v) == 0:
                    rec[f"train/{k}"] = v
                else:                                # per-channel values (res_mean)
                    for i, vi in enumerate(np.ravel(v)):
                        rec[f"train/{k}/c{i}"] = vi
            for k, (h, w) in enumerate(model.rq.ladder):
                rec[f"train/latent_rel_err/s{k}_{h}x{w}"] = aux["latent_rel_err"][k]
            ls = np.asarray(model.rq.log_scale)
            for k, (h, w) in enumerate(model.rq.ladder):
                for c, name in enumerate(model.rq.quantizer.code_names):
                    rec[f"scale_factor/s{k}_{h}x{w}/{name}"] = float(np.exp(ls[k, c]))
            rec.update({"lr": lr, "passes": seen / pass_frames,
                        "frames_per_s": n_last * args.batch_size / dt,
                        "data_wait_frac": wait / dt, "host_to_device_frac": h2d / dt})
            if step % args.usage_every == 0:
                rec.update(batch_usage(jax.device_get(ids), model.rq))
            logger.log(rec, step)
            hist.append(float(aux["total"]))
            core = max((float(v) for k_, v in aux.items() if k_.startswith("core_rms")), default=0.0)
            core_hist.append(core)
            if len(core_hist) >= 5 and min(core_hist[-5:]) > args.max_core_rms:
                save_checkpoint(os.path.join(args.run_dir, "abort_step_%07d" % step),
                                model, opt_state, state_dict())
                raise SystemExit(f"ABORT at step {step}: an FSQ input RMS has stayed above "
                                 f"{args.max_core_rms:g} (now {core:.2f}): the bound is saturating")
            med = float(np.median(hist[-60:-5])) if len(hist) > 30 else None
            if med is not None and all(h > args.abort_factor * med for h in hist[-5:]):
                save_checkpoint(os.path.join(args.run_dir, "abort_step_%07d" % step),
                                model, opt_state, state_dict())
                raise SystemExit(f"ABORT at step {step}: loss {hist[-1]:.3g} has stayed above "
                                 f"{args.abort_factor:g}x its running median {med:.3g}")
            print(f"step {step} pass {seen / pass_frames:.3f} loss {aux['total']:.5f} "
                  f"recon {aux['recon']:.5f} lr {lr:.2e} {rec['frames_per_s']:.1f} frames/s "
                  f"wait {100 * wait / dt:.0f}%", flush=True)
            t_last, n_last, wait, h2d = time.time(), 0, 0.0, 0.0

        if not cooldown and not args.overfit_one_batch:
            if quick_val is not None and step % args.val_every == 0:
                quick_val(model, logger, step)
            if pass_maps is not None and seen // pass_frames > (seen - args.batch_size) // pass_frames:
                try:                            # a plotting failure must not stop training
                    logger.log({"passes": seen / pass_frames},
                               step, pass_maps(model, step, seen / pass_frames))
                except Exception as e:
                    print(f"pass maps failed at step {step}: {e}", flush=True)
            crossed = [p for p in ck_passes
                       if (seen - args.batch_size) < p * pass_frames <= seen]
            for p in crossed:
                tag = "pass_%03d" % int(p) if float(p).is_integer() else "pass_%g" % p
                path = os.path.join(args.run_dir, tag)
                save_checkpoint(path, model, opt_state, state_dict())
                print("saved", path, flush=True)
            if step in save_steps:
                save_checkpoint(os.path.join(args.run_dir, "step_%07d_kept" % step), model,
                                opt_state, state_dict())
            if step % args.save_every == 0 or step == last_step:
                save_rolling(args.run_dir, model, opt_state, state_dict(), args.keep_ckpts)

    if args.overfit_one_batch:
        save_checkpoint(os.path.join(args.run_dir, "latest"), model, opt_state, state_dict())
    watchdog.pause()
    if cooldown:
        final = os.path.join(out_dir, "final")
        save_checkpoint(final, model, opt_state, state_dict())
        from .evaluate import evaluate, map_frames
        split = tuple(map(int, args.eval_frames.split(","))) if args.eval_frames else D.VAL
        frames = D.eval_frames(split, args.eval_every_hours)
        if args.eval_max_frames:
            frames = frames[: args.eval_max_frames]
        out, _, figs = evaluate(model, input_root=in_root,
                                truth_root=os.path.join(args.data_root, "eval_raw_f32"),
                                frames=frames, batch=args.eval_batch,
                                out_dir=os.path.join(out_dir, "eval"),
                                maps=[int(f) for f in frames[:2]] if args.eval_frames
                                else map_frames(D.VAL), mesh=mesh)
        out["passes"] = seen / pass_frames
        logger.log(out, step, figs)
        print(json.dumps({k: v for k, v in out.items() if k.startswith("eval/")}, indent=1))
    logger.finish()


def make_pass_maps(args, mesh):
    """Truth, reconstruction and difference for one fixed validation frame (00 UTC 15 Jan of
    the first validation year), in physical units with coastlines; logged at the end of
    every pass under one key, so W&B shows the latest. Training path (bf16)."""
    from .evaluate import map_frames
    from .metrics import plot_maps
    frame = map_frames(D.VAL)[0]
    st_raw = np.load(os.path.join(D.DATA_META, "static.npy"))
    st = jnp.asarray(D.load_static(), jnp.bfloat16)
    mean, std, channels = D.load_stats()
    x = D.read_frames(D.ShardReader(os.path.join(args.data_root, "frames_v1"), np.float16), [frame])
    truth = D.read_frames(D.ShardReader(os.path.join(args.data_root, "eval_raw_f32"), np.float32),
                          [frame])
    xr = jax.device_put(x, NamedSharding(mesh, P()))   # one frame, replicated

    @eqx.filter_jit
    def f(m, x):
        enc, dec = cast_half(m.encoder), cast_half(m.decoder)
        z = enc(x[0].astype(jnp.bfloat16), st).astype(jnp.float32)
        return dec(m.rq(z).zq, st).astype(jnp.float32)

    def run(model, step, passes):
        y = np.asarray(f(model, xr))[None].astype(np.float64)
        yp = D.standardized_to_physical(y, mean, std)
        fig = plot_maps(truth.astype(np.float64), yp, channels, [frame], outline=st_raw[0],
                        title=f"- step {step}, {passes:.2f} passes")[0]
        fig.savefig(os.path.join(args.run_dir, "maps_latest.png"), dpi=70)
        return {"maps/recon_vs_truth": fig}
    return run


def make_quick_val(frames, args, mesh):
    """Cheap in-run validation on a few fixed frames: area-weighted MSE (standardized) on the
    bf16 training path, with and without the quantizer. Frames are read once, compiled once."""
    st = jnp.asarray(D.load_static(), jnp.bfloat16)
    wl = jnp.asarray(D.area_weights())
    reader = D.ShardReader(os.path.join(args.data_root, "frames_v1"), np.float16)
    n = len(frames) // mesh.size * mesh.size
    x = jax.device_put(D.read_frames(reader, frames[:n]), NamedSharding(mesh, P("batch")))

    @eqx.filter_jit
    def f(m, x):
        enc, dec = cast_half(m.encoder), cast_half(m.decoder)

        def one(xx):
            z = enc(xx.astype(jnp.bfloat16), st).astype(jnp.float32)
            y = dec(m.rq(z).zq, st)
            yb = dec(m.rq(z, bypass=True).zq, st)
            return y, yb
        y, yb = jax.vmap(one)(x)
        t = x.astype(jnp.float32)
        return area_mse(y, t, wl), area_mse(yb, t, wl)

    def run(model, logger, step):
        e, eb = f(model, x)
        logger.log({"val/recon": float(e), "val/recon_quantizer_bypassed": float(eb)}, step)
        print(f"val step {step}: recon {float(e):.5f} bypassed {float(eb):.5f}", flush=True)
    return run


if __name__ == "__main__":
    main()
