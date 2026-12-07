"""Multi-scale residual quantization over a rectangular scale ladder.

The loop is GUST-2's ``MultiScaleVQ.__call__``: at each scale, resize the running sum and
the encoder output to the scale, quantize the difference, apply that scale's 3x3
convolution, add. After the last scale, resize to the latent grid and apply the shared
convolution. New here: rectangular scales, longitude wrap in the resizing, and a learned
factor per scale and per code: the residual is divided by it before quantization and
multiplied back after.

Everything in this module runs in float32.
"""
from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .layers import SphereConv, identity_init, wrap_resize
from .quantizers import LOSS_CODE

LADDERS = {
    "A": ((1, 2), (2, 4), (3, 6), (4, 8), (5, 10), (6, 12), (8, 16), (10, 20), (13, 26),
          (16, 32), (32, 32)),
    "B": ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 32)),
    "C": ((1, 2), (2, 4), (3, 6), (4, 8), (5, 10), (6, 12), (8, 16), (12, 24), (16, 32),
          (32, 32)),
}


def parse_ladder(spec) -> tuple:
    """'B' or '1x2,2x4,...' -> ((1, 2), (2, 4), ...)."""
    if isinstance(spec, (tuple, list)):
        return tuple(tuple(int(v) for v in s) for s in spec)
    if spec in LADDERS:
        return LADDERS[spec]
    return tuple(tuple(int(v) for v in s.split("x")) for s in spec.split(","))


def ladder_positions(ladder) -> int:
    return int(sum(h * w for h, w in ladder))


class RQOut(NamedTuple):
    zq: jax.Array        # (D, 32, 32) decoder input
    ids: tuple           # per scale: tuple of (h, w) int32 maps, one per code
    losses: dict         # name -> scalar, summed over scales (unweighted)
    partial_sums: tuple  # per scale: running sum f_k at that scale's size (D, h, w)
    stats: dict = {}     # diagnostics: RMS of each code's FSQ-core input, per scale


class ResidualQuantizer(eqx.Module):
    quantizer: eqx.Module
    phi: list
    post: SphereConv
    log_scale: jax.Array                    # (n_scales, n_codes)
    res_mean: jax.Array | None              # (n_scales, D) running mean per channel, or None
    ladder: tuple = eqx.field(static=True)
    latent: tuple = eqx.field(static=True)
    blend: float = eqx.field(static=True)

    def __init__(self, quantizer, ladder, latent=(32, 32), center=True, blend=0.0, *, key):
        D = quantizer.dim
        ladder = parse_ladder(ladder)           # before counting: "B" is one string
        ks = jax.random.split(key, len(ladder) + 1)
        self.quantizer = quantizer
        self.ladder = ladder
        self.latent = tuple(latent)
        # blend a (v8): per-scale conv output is (1-a)*x + a*conv(x), as VAR's quant_resi
        # (a=0.5); bounds how far the ladder's convolutions can amplify each scale's step.
        self.blend = float(blend)
        assert self.ladder[-1] == self.latent, "last scale must be the latent grid"
        # Started at identity (plus small noise) so the running sum tracks the encoder output
        # from the first step; a random 3x3 start scrambles each scale's contribution.
        self.phi = [identity_init(SphereConv(D, D, 3, key=k), key=k) for k in ks[:-1]]
        self.post = identity_init(SphereConv(D, D, 3, key=ks[-1]), key=ks[-1])
        self.log_scale = jnp.zeros((len(self.ladder), len(quantizer.code_sizes)))
        # Running mean of each scale's residual per latent channel (decided 2026-11-17). Subtracted
        # before scaling and rounding, added back after: the encoder learned a large constant
        # per latent channel (>99% of the latent's power) that the coarse codes were spent on.
        # None reproduces the earlier, uncentred quantizer (and loads its checkpoints).
        self.res_mean = (jnp.zeros((len(self.ladder), quantizer.dim)) if center else None)

    @property
    def dim(self):
        return self.quantizer.dim

    def _phi(self, k, q):
        if self.blend > 0:
            return (1.0 - self.blend) * q + self.blend * self.phi[k](q)
        return self.phi[k](q)

    def _post_q(self, q):
        """The quantizer's own post-step (Phaedra's mixing conv), blended like the per-scale
        convs when blend > 0, so neither learned conv can amplify freely."""
        mix = getattr(self.quantizer, "mix", None)
        if mix is None:
            return q
        if self.blend > 0:
            return (1.0 - self.blend) * q + self.blend * mix(q)
        return mix(q)

    def channel_mean(self, k):
        """(D, 1, 1) running mean for scale k (zeros when not centring), no gradient."""
        if self.res_mean is None:
            return jnp.zeros((self.dim, 1, 1), jnp.float32)
        return jax.lax.stop_gradient(self.res_mean[k])[:, None, None]

    def channel_scale(self, k):
        """(D, 1, 1) factor for scale k: each code's factor on its channels."""
        parts = []
        for c, sl in enumerate(self.quantizer.code_slices):
            n = sl.stop - sl.start
            parts.append(jnp.broadcast_to(jnp.exp(self.log_scale[k, c]), (n,)))
        return jnp.concatenate(parts)[:, None, None]

    def __call__(self, z_e, *, key=None, train=False, bypass=False, stop_at=None):
        """z_e (D, 32, 32) float32.

        bypass: skip the quantizer (the residual itself is passed on). Diagnostic only.
        stop_at: return the unscaled residual at scale ``stop_at`` (used to initialise the
        factors); nothing is quantized at that scale.
        """
        z_e = z_e.astype(jnp.float32)
        D = z_e.shape[0]
        qz = self.quantizer
        f = jnp.zeros((D,) + tuple(self.ladder[0]), jnp.float32)
        ids, partial_sums = [], []
        losses, stats = {}, {}
        keys = (jax.random.split(key, len(self.ladder)) if key is not None
                else [None] * len(self.ladder))
        for k, (h, w) in enumerate(self.ladder):
            f = wrap_resize(f, h, w)
            res = wrap_resize(z_e, h, w) - f
            if stop_at is not None and k == stop_at:
                return res
            s = self.channel_scale(k)
            if bypass:
                q = res
                ids.append(())
            else:
                mu = self.channel_mean(k)
                rc = res - mu                       # centred residual
                rn = rc / s
                for c, (sl, name) in enumerate(zip(qz.code_slices, qz.code_names)):
                    # size of the FSQ core's input (after Phaedra's own scale): far above
                    # ~2 means the tanh bound saturates and the code loses information
                    core = getattr(qz, {"shape": "shape_scale", "amp": "amp_scale"}.get(
                        name.rstrip("0123456789"), ""), 1.0)
                    stats[f"core_rms/s{k}/{name}"] = jnp.sqrt(jnp.mean(
                        jax.lax.stop_gradient(rn[sl]) ** 2)) * core
                    # mean square of the unscaled residual: the statistic the tracked
                    # factors follow (train.Step updates log_scale from it)
                    stats[f"res_ms/s{k}/{c}"] = jnp.mean(jax.lax.stop_gradient(rc[sl]) ** 2)
                # per-channel mean of the uncentred residual: the statistic res_mean follows
                stats[f"res_mean/s{k}"] = jnp.mean(jax.lax.stop_gradient(res), axis=(1, 2))
                qn, idk, lk = qz.quantize_codes(rn, key=keys[k], train=train)
                q = qn * s + mu
                ids.append(tuple(idk))
                for name, v in lk.items():
                    c = LOSS_CODE.get(name)
                    if c is not None:         # into encoder units: mse(q*s, res) = s^2 mse(q, res/s)
                        v = v * jnp.exp(2.0 * self.log_scale[k, c])
                    losses[name] = losses.get(name, 0.0) + v
            f = f + self._phi(k, self._post_q(q))
            partial_sums.append(f)
        zq = self.post(wrap_resize(f, *self.latent))
        return RQOut(zq, tuple(ids), losses, tuple(partial_sums), stats)

    def decode_ids(self, ids):
        """ids: per scale, a tuple of (h, w) int32 maps (one per code) -> (D, 32, 32).

        Same operations on the same values as the training pass, so it reproduces ``zq``."""
        qz = self.quantizer
        f = jnp.zeros((self.dim,) + tuple(self.ladder[0]), jnp.float32)
        for k, (h, w) in enumerate(self.ladder):
            f = wrap_resize(f, h, w)
            q = qz.decode_codes(ids[k]) * self.channel_scale(k) + self.channel_mean(k)
            f = f + self._phi(k, self._post_q(q))
        return self.post(wrap_resize(f, *self.latent))

    def partial_latent(self, partial_sum):
        """Decoder input from a partial sum (coarse scales only)."""
        return self.post(wrap_resize(partial_sum, *self.latent))


# Spread of the FSQ core's input at the start of training, per quantizer and code. Default
# (section 12 leaves it open): 1.0, except Phaedra's amplitude code at 0.3, where the tanh
# bound is close to linear. At 1.0 the amplitude code starts deep in tanh's curved range,
# and its commitment term (no stop-gradient, weight 1) starts about 100x the
# reconstruction loss.
DEFAULT_CORE_STD = {"phaedra": (1.0, 0.3), "fsq": (1.0,), "bsq": (None,)}


def target_spread(quantizer, core_std=None) -> np.ndarray:
    """Spread wanted for res/s in each code.

    Phaedra split: the FSQ core sees (res/s) * phaedra_scale, so res/s should have spread
    core_std / phaedra_scale (0.1 for shape and 3 for amplitude with the defaults).
    Plain FSQ: core_std. Bitwise: 1/sqrt(d), the size of a code value per channel, so the
    rescaled code has the residual's spread (the sign step ignores the input size).
    """
    from .quantizers import BSQ, PhaedraSplit, PlainFSQ
    if isinstance(quantizer, PhaedraSplit):
        cs = core_std or DEFAULT_CORE_STD["phaedra"]
        return np.array([cs[0] / quantizer.shape_scale, cs[1] / quantizer.amp_scale]
                        * quantizer.n_splits)
    if isinstance(quantizer, PlainFSQ):
        cs = core_std or DEFAULT_CORE_STD["fsq"]
        return np.array([cs[0]])
    if isinstance(quantizer, BSQ):
        return np.array([1.0 / np.sqrt(quantizer.d)])
    raise TypeError(type(quantizer))


def init_scales(rq: ResidualQuantizer, z_e_batch, core_std=None):
    """Set log_scale scale by scale on one batch of encoder outputs (B, D, 32, 32).

    Each scale's residual depends on the factors of the scales before it, so the factors
    are set in order: with scales < k already set, measure the RMS of res_k per code and
    choose s_k so that res_k / s_k has the target RMS.
    """
    target = target_spread(rq.quantizer, core_std)
    z = jnp.asarray(z_e_batch, jnp.float32)
    for k in range(len(rq.ladder)):
        r = np.asarray(_residual_at(rq, z, k))            # (B, D, h, w), unscaled
        sls = rq.quantizer.code_slices
        if rq.res_mean is not None:                       # centre first, then measure
            mu = r.mean(axis=(0, 2, 3))                   # per channel
            rq = eqx.tree_at(lambda m: m.res_mean, rq,
                             rq.res_mean.at[k].set(jnp.asarray(mu, jnp.float32)))
            r = r - mu[None, :, None, None]
        # RMS of what the quantizer sees (centred when centring). Not the standard deviation:
        # without centring, the residual at coarse scales is mostly a mean, which the
        # standard deviation would ignore while the quantizer still sees it.
        new = [np.log(max(float(np.sqrt(np.mean(np.square(r[:, sl])))), 1e-8) / target[c])
               for c, sl in enumerate(sls)]
        rq = eqx.tree_at(lambda m: m.log_scale, rq,
                         rq.log_scale.at[k].set(jnp.asarray(new, jnp.float32)))
    return rq


@eqx.filter_jit
def _residual_at(rq, z, k):
    return jax.vmap(lambda zz: rq(zz, stop_at=k))(z)
