"""Single-position quantizers behind one interface.

Every quantizer takes a latent map ``z`` of shape (D, h, w) in float32 and returns a
``QOut``: the quantized map (straight-through gradient), the token ids (one int32 map per
code), and the auxiliary losses. ``decode(ids)`` gives back the quantized map from ids.

The residual loop (``msrq.py``) divides the residual by a learned factor per scale and per
code before calling the quantizer and multiplies it back after. The quantizers here know
nothing about scales.

Ported from:
  * FSQ core: the reference code in Mentzer et al., "Finite Scalar Quantization",
    arXiv 2309.15505 (JAX), which is also the core of ``phaedra/fsq_quant.py``.
  * Phaedra split: ``phaedra/phaedra_model.py`` (``PhaedraModel.encode``/``decode``),
    ``phaedra/phaedra_layer.py`` and ``phaedra/fsq_quant.py`` in camlab-ethz/Phaedra.
  * Bitwise: class ``BSQ`` in ``infinity/models/bsq_vae/multiscale_bsq.py`` of
    FoundationVision/Infinity, ``new_quant=True`` path (the only path whose forward runs).
"""
from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .layers import SphereConv, identity_init


class QOut(NamedTuple):
    zq: jax.Array          # (D, h, w) quantized, straight-through gradient
    ids: tuple             # one (h, w) int32 map per code
    losses: dict           # name -> scalar (unweighted)


def round_ste(z: jax.Array) -> jax.Array:
    """Round with a straight-through gradient. Written so that the forward value is exactly
    round(z) (the usual z + sg(round(z) - z) can be off by one float32 ulp), so decoding
    the ids reproduces the training-pass output bit for bit."""
    return jax.lax.stop_gradient(jnp.round(z)) + (z - jax.lax.stop_gradient(z))


# ---------------------------------------------------------------- FSQ core


class FSQCore:
    """FSQ on the last axis, as in the reference code of the FSQ paper.

    ``scale`` is Phaedra's addition: the input is multiplied by it before quantization and
    the output divided by it after (``fsq_quant.FSQ.__call__``). The paper's FSQ has
    scale 1.
    """

    def __init__(self, levels, scale: float = 1.0):
        self.levels = tuple(int(l) for l in levels)
        self.scale = float(scale)
        lv = np.asarray(self.levels, np.int64)
        self._levels_np = lv
        self._basis_np = np.concatenate(([1], np.cumprod(lv[:-1]))).astype(np.int64)
        self.size = int(np.prod(lv))
        self.dim = len(self.levels)
        assert self.size < 2 ** 31

    # -- the paper's functions
    def bound(self, z, eps: float = 1e-3):
        lv = jnp.asarray(self._levels_np, jnp.float32)
        half_l = (lv - 1) * (1 - eps) / 2
        offset = jnp.where(lv % 2 == 1, 0.0, 0.5)
        shift = jnp.tan(offset / half_l)
        return jnp.tanh(z + shift) * half_l - offset

    def quantize(self, z):
        quantized = round_ste(self.bound(z))
        half_width = jnp.asarray(self._levels_np // 2, jnp.float32)
        return quantized / half_width

    def codes_to_indices(self, zhat):
        half_width = jnp.asarray(self._levels_np // 2, jnp.float32)
        zhat = zhat * half_width + half_width
        basis = jnp.asarray(self._basis_np, jnp.int32)
        # zhat holds exact small integers here; round guards against float error.
        return jnp.sum(jnp.round(zhat).astype(jnp.int32) * basis, axis=-1)

    def indices_to_codes(self, idx):
        basis = jnp.asarray(self._basis_np, jnp.int32)
        lv = jnp.asarray(self._levels_np, jnp.int32)
        half_width = jnp.asarray(self._levels_np // 2, jnp.float32)
        nc = (idx[..., None] // basis) % lv
        return (nc.astype(jnp.float32) - half_width) / half_width

    # -- with Phaedra's scale
    def __call__(self, z):
        """z (..., dim) -> (quantized (..., dim), ids (...))."""
        codes = self.quantize(z * self.scale)
        ids = self.codes_to_indices(codes)
        return codes / self.scale, ids

    def decode(self, ids):
        return self.indices_to_codes(ids) / self.scale

    def reachable(self) -> np.ndarray:
        """Number of reachable integers per channel after the bound (eps=1e-3)."""
        lv = self._levels_np.astype(np.float64)
        half_l = (lv - 1) * (1 - 1e-3) / 2
        off = np.where(lv % 2 == 1, 0.0, 0.5)
        lo, hi = -half_l - off, half_l - off      # open interval reached by tanh
        return (np.round(hi) - np.round(lo) + 1).astype(int)


def _to_last(z):   # (D, h, w) -> (h, w, D)
    return jnp.moveaxis(z, 0, -1)


def _to_first(z):  # (h, w, D) -> (D, h, w)
    return jnp.moveaxis(z, -1, 0)


def _mse(a, b):
    return jnp.mean((a - b) ** 2)


# ---------------------------------------------------------------- quantizers


class PlainFSQ(eqx.Module):
    """Control: FSQ with levels (8, 8, 8, 5, 5, 5), no auxiliary loss."""
    levels: tuple = eqx.field(static=True)

    def __init__(self, levels=(8, 8, 8, 5, 5, 5), *, key=None):
        self.levels = tuple(levels)

    @property
    def core(self):
        return FSQCore(self.levels, 1.0)

    @property
    def dim(self):
        return len(self.levels)

    @property
    def code_slices(self):
        return (slice(0, self.dim),)

    @property
    def code_sizes(self):
        return (self.core.size,)

    @property
    def code_names(self):
        return ("fsq",)

    def quantize_codes(self, z, *, key=None, train: bool = False):
        q, ids = self.core(_to_last(z))
        return _to_first(q), (ids,), {}

    def decode_codes(self, ids):
        return _to_first(self.core.decode(ids[0]))

    def post(self, q):
        return q

    def __call__(self, z, *, key=None, train: bool = False) -> QOut:
        return QOut(*self.quantize_codes(z, key=key, train=train))

    def decode(self, ids):
        return self.decode_codes(ids)


# Which code each auxiliary loss belongs to. The residual loop multiplies these losses by
# that code's factor squared, so they are measured in the encoder's units (as Phaedra
# computes its terms after dividing back by its own scale). Losses not listed are unitless.
LOSS_CODE = {"shape_commit": 0, "amp_commit": 1, "bsq_commit": 0}


class PhaedraSplit(eqx.Module):
    """Phaedra's two codes at one position, then a channel-mixing convolution.

    Channels 0..7 are the shape code (FSQ levels (5,4,4,3,3,3,2,2), Phaedra scale 10),
    channel 8 is the amplitude code (FSQ levels (1024,), Phaedra scale 0.1). The quantized
    parts are concatenated and passed through ``mix``, a 3x3 convolution (Phaedra's
    ``post_quant_conv``; ours pads circularly in longitude).

    Losses, as in ``PhaedraModel.encode`` and ``ContinuousTokenizerLayer.forward``:
      shape_commit = mse(z_shape, stop_gradient(q_shape))       (weight 0.25 in the total)
      amp_commit   = mse(q_amp, z_amp), NO stop_gradient        (weight 1 in the total)
    The weights are applied by the caller.

    Note: with levels (1024,) and the FSQ bound's eps=1e-3, only 1,022 of the 1,024 ids
    are reachable (ids 1..1022). This follows the reference code.
    """
    mix: SphereConv | None
    n_splits: int = eqx.field(static=True)
    shape_levels: tuple = eqx.field(static=True)
    amp_levels: tuple = eqx.field(static=True)
    shape_scale: float = eqx.field(static=True)
    amp_scale: float = eqx.field(static=True)

    def __init__(self, shape_levels=(5, 4, 4, 3, 3, 3, 2, 2), amp_levels=(1024,),
                 shape_scale=10.0, amp_scale=0.1, mix_kernel=3, use_mix=True,
                 mix_padding="sphere", n_splits=1, *, key):
        self.shape_levels = tuple(shape_levels)
        self.amp_levels = tuple(amp_levels)
        self.shape_scale = float(shape_scale)
        self.amp_scale = float(amp_scale)
        # n_splits > 1 (v8, 2026-11-18): several independent shape+amplitude pairs per
        # position, laid out [shape_0, amp_0, shape_1, amp_1, ...]; one mixing conv over all.
        self.n_splits = int(n_splits)
        d = self.n_splits * (len(self.shape_levels) + len(self.amp_levels))
        # Started at identity plus small noise (Phaedra uses PyTorch's default init); the
        # reference test copies weights in, so the start value does not affect it.
        self.mix = (identity_init(SphereConv(d, d, mix_kernel, padding=mix_padding, key=key), key=key)
                    if use_mix else None)

    @property
    def shape_core(self):
        return FSQCore(self.shape_levels, self.shape_scale)

    @property
    def amp_core(self):
        return FSQCore(self.amp_levels, self.amp_scale)

    @property
    def split_dim(self):
        return len(self.shape_levels) + len(self.amp_levels)

    @property
    def dim(self):
        return self.n_splits * self.split_dim

    @property
    def code_slices(self):
        ns, sd = len(self.shape_levels), self.split_dim
        out = []
        for j in range(self.n_splits):
            out += [slice(j * sd, j * sd + ns), slice(j * sd + ns, (j + 1) * sd)]
        return tuple(out)

    @property
    def code_sizes(self):
        return (self.shape_core.size, self.amp_core.size) * self.n_splits

    @property
    def code_names(self):
        names = []
        for j in range(self.n_splits):
            sfx = "" if j == 0 else str(j + 1)
            names += ["shape" + sfx, "amp" + sfx]
        return tuple(names)

    def quantize_codes(self, z, *, key=None, train: bool = False):
        """z (D, h, w) -> (q (D, h, w) before mixing, ids (one map per code), losses)."""
        ns, sd = len(self.shape_levels), self.split_dim
        qparts, ids = [], []
        losses = {"shape_commit": 0.0, "amp_commit": 0.0}
        for j in range(self.n_splits):
            zs = _to_last(z[j * sd:j * sd + ns])
            za = _to_last(z[j * sd + ns:(j + 1) * sd])
            qs, ids_s = self.shape_core(zs)
            qa, ids_a = self.amp_core(za)
            losses["shape_commit"] = losses["shape_commit"] + _mse(zs, jax.lax.stop_gradient(qs))
            losses["amp_commit"] = losses["amp_commit"] + _mse(qa, za)
            qparts += [_to_first(qs), _to_first(qa)]
            ids += [ids_s, ids_a]
        return jnp.concatenate(qparts, axis=0), tuple(ids), losses

    def post(self, q):
        """Channel-mixing convolution (Phaedra's post_quant_conv)."""
        return q if self.mix is None else self.mix(q)

    def decode_codes(self, ids):
        parts = []
        for j in range(self.n_splits):
            parts += [_to_first(self.shape_core.decode(ids[2 * j])),
                      _to_first(self.amp_core.decode(ids[2 * j + 1]))]
        return jnp.concatenate(parts, axis=0)

    def __call__(self, z, *, key=None, train: bool = False) -> QOut:
        q, ids, losses = self.quantize_codes(z)
        return QOut(self.post(q), ids, losses)

    def decode(self, ids):
        return self.post(self.decode_codes(ids))


class BSQ(eqx.Module):
    """Binary spherical quantization, as Infinity's ``BSQ`` with ``new_quant=True``.

    Normalize the latent to unit length over its channels, take the sign of each channel
    (z > 0 -> +1, else -1), scale by 1/sqrt(d); straight-through gradient. Ids pack the bits
    most significant first (channel 0 is the top bit), as Infinity's ``self.mask``.

    Infinity's forward sets the entropy and commitment terms to zero. Both are available
    here as functions (``soft_entropy``, ``commitment``) behind ``entropy_weight`` and
    ``commit_weight``, which default to 0 as in the reference forward. Random bit flips
    (Infinity's ``flip_quant``) are behind ``flip_prob`` (default 0, training only).
    """
    d: int = eqx.field(static=True)
    flip_prob: float = eqx.field(static=True)
    inv_temperature: float = eqx.field(static=True)
    entropy_weight: float = eqx.field(static=True)
    commit_weight: float = eqx.field(static=True)

    def __init__(self, d=16, flip_prob=0.0, inv_temperature=100.0,
                 entropy_weight=0.0, commit_weight=0.0, *, key=None):
        assert d <= 30
        self.d = d
        self.flip_prob = flip_prob
        self.inv_temperature = inv_temperature
        self.entropy_weight = entropy_weight
        self.commit_weight = commit_weight

    @property
    def dim(self):
        return self.d

    @property
    def code_slices(self):
        return (slice(0, self.d),)

    @property
    def code_sizes(self):
        return (2 ** self.d,)

    @property
    def code_names(self):
        return ("bits",)

    # -- components (each tested on its own against Infinity)
    @staticmethod
    def l2norm(z, eps=1e-12):
        # torch.nn.functional.normalize: x / max(||x||, eps)
        # The norm's gradient at 0 is taken as 0, as torch does, so a zero vector gives a
        # finite gradient instead of NaN.
        ss = jnp.sum(z * z, axis=-1, keepdims=True)
        n = jnp.where(ss > 0, jnp.sqrt(jnp.where(ss > 0, ss, 1.0)), 0.0)
        return z / jnp.maximum(n, eps)

    def sign_scale(self, z):
        zhat = jnp.where(z > 0, 1.0, -1.0).astype(z.dtype) / np.sqrt(self.d)
        return zhat

    def quantize_ste(self, z):
        # forward value exactly sign_scale(z); gradient 1 (see round_ste)
        return jax.lax.stop_gradient(self.sign_scale(z)) + (z - jax.lax.stop_gradient(z))

    def bits_to_ids(self, bits):
        mask = jnp.asarray(2 ** np.arange(self.d - 1, -1, -1), jnp.int32)
        return jnp.sum(bits.astype(jnp.int32) * mask, axis=-1)

    def ids_to_bits(self, ids):
        mask = jnp.asarray(2 ** np.arange(self.d - 1, -1, -1), jnp.int32)
        return ((ids[..., None] & mask) != 0).astype(jnp.int32)

    def bits_to_codes(self, bits):
        # Infinity: bits * 2 - 1, then l2norm (= 1/sqrt(d) per channel)
        return self.l2norm(bits.astype(jnp.float32) * 2.0 - 1.0)

    def soft_entropy(self, z):
        """Infinity's ``soft_entropy_loss`` (analytical per-sample entropy) on (N, d).

        Returns (per_sample_entropy, codebook_entropy, avg_prob)."""
        p = jax.nn.sigmoid(-4 * z / (self.d ** 0.5) * self.inv_temperature)
        prob = jnp.stack([p, 1 - p], axis=-1)
        ent = lambda pr: -(pr * jnp.log(pr + 1e-8)).sum(axis=-1)
        per_sample = ent(prob).sum(axis=-1).mean()
        avg_prob = prob.reshape(-1, self.d, 2).mean(axis=0)
        return per_sample, ent(avg_prob).sum(), avg_prob

    @staticmethod
    def commitment(z, zq):
        """Commitment as in vector-quantize-pytorch's LFQ/BSQ: mse(z, stop_grad(zq))."""
        return _mse(z, jax.lax.stop_gradient(zq))

    def flip(self, q, key):
        mask = jax.random.uniform(key, q.shape) < self.flip_prob
        return jnp.where(mask, -q, q)

    def post(self, q):
        return q

    def quantize_codes(self, z, *, key=None, train: bool = False):
        o = self(z, key=key, train=train)
        return o.zq, o.ids, o.losses

    def decode_codes(self, ids):
        return self.decode(ids)

    def __call__(self, z, *, key=None, train: bool = False) -> QOut:
        x = self.l2norm(_to_last(z))
        q = self.quantize_ste(x)
        ids = self.bits_to_ids(q > 0)
        losses = {}
        if self.commit_weight > 0:
            losses["bsq_commit"] = self.commitment(x, q)
        if self.entropy_weight > 0:
            ps, cb, _ = self.soft_entropy(x.reshape(-1, self.d))
            # Infinity: (zeta * (per_sample - gamma * cb) / inv_temperature) * entropy_weight
            losses["bsq_entropy"] = (ps - cb) / self.inv_temperature
        if train and self.flip_prob > 0 and key is not None:
            q = self.flip(q, key)
        return QOut(_to_first(q), (ids,), losses)

    def decode(self, ids):
        return _to_first(self.bits_to_codes(self.ids_to_bits(ids[0])))


def make_quantizer(name: str, *, key, **kw):
    if name == "phaedra":
        return PhaedraSplit(key=key, **kw)
    if name == "fsq":
        return PlainFSQ(key=key, **kw)
    if name == "bsq":
        return BSQ(key=key, **kw)
    raise ValueError(name)


# Weights of each quantizer's auxiliary losses in the total loss (section 12).
DEFAULT_LOSS_WEIGHTS = {
    "phaedra": {"shape_commit": 0.25, "amp_commit": 1.0},
    "fsq": {},
    "bsq": {"bsq_commit": 0.25, "bsq_entropy": 0.1},
}
