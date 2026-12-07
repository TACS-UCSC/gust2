"""Encoder, decoder and the full tokenizer (TOKENIZER_SPEC.md sections 4 and 12)."""
from __future__ import annotations

import dataclasses
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .layers import GlobalStage, SphereConv, WindowStage, channel_rms, dense, rms, wrap_resize
from .msrq import ResidualQuantizer, parse_ladder
from .quantizers import make_quantizer

N_FIELDS = 36
N_STATIC = 2


@dataclasses.dataclass
class ModelConfig:
    quantizer: str = "phaedra"          # phaedra | fsq | bsq
    ladder: str = "B"                   # A | B | C | "1x2,2x4,..."
    latent: tuple = (32, 32)
    # encoder
    enc_stem: tuple = (96, 192)         # widths after the two stride-2 convolutions
    enc_w1: int = 192                   # windowed stage at 64x128
    enc_heads1: int = 6
    enc_depth1: int = 2
    enc_w2: int = 512                   # global stage at 32x32
    enc_heads2: int = 8
    enc_depth2: int = 9
    # decoder
    dec_w1: int = 768                   # global stage at 32x32
    dec_heads1: int = 12
    dec_depth1: int = 15
    dec_w2: int = 384                   # windowed stage at 64x128
    dec_heads2: int = 6
    dec_depth2: int = 4
    dec_head: tuple = (128, 64)         # widths at 128x256 and 256x512
    window: int = 8
    mlp_ratio: float = 8 / 3
    rope_theta: float = 32.0
    bsq_dim: int = 16
    # Phaedra shape levels. Default (decided 2026-11-17) merges Phaedra's two 2-level channels
    # into one 4-level channel: same 8,640 codes, but the reference FSQ bound cannot centre a
    # 2-level channel (it carries ~0.3 of its 1 bit). Phaedra's own: (5, 4, 4, 3, 3, 3, 2, 2).
    shape_levels: tuple = (5, 4, 4, 4, 3, 3, 3)
    # Encoder output normalization (decided 2026-11-17): last RMSNorm without a learned gain,
    # projection rows of unit length, so the encoder chooses what each latent channel holds
    # but cannot grow its overall size. False reproduces the earlier free projection.
    enc_out_norm: bool = True
    # Running-mean centring of each scale's residual before quantization (2026-11-17).
    center_residuals: bool = True
    # BatchNorm-style centring of the encoder output (2026-11-17): in training the batch
    # mean per latent channel is subtracted with gradient, so a constant offset gets zero
    # gradient and cannot drift; at inference a stored running mean is subtracted.
    enc_out_center: bool = True
    # ...and divided by the batch RMS per channel (2026-11-17, the scale half of BatchNorm,
    # no learnable gain): with tracked per-scale factors the latent's overall size gets no
    # gradient and drifted (up 5x in run 1e, down 25x in run 2d).
    enc_out_scale: bool = True
    # v8 options (2026-11-18). Defaults reproduce v7.
    phaedra_splits: int = 1             # shape+amplitude pairs per position (2: 16-ch latent)
    dec_depth3: int = 0                 # windowed blocks at 128x256 in the decoder head
    dec_heads3: int = 4
    ladder_blend: float = 0.0           # per-scale convs: (1-a)*x + a*conv(x); 0: plain conv
    # Plain-FSQ levels (2026-11-19). Default reproduces the v2-v7 FSQ control (64,000 codes).
    # (7, 5, 5, 5, 5) = 4,375 codes, one id per position, close to GUST's 4,096-entry VQ.
    fsq_levels: tuple = (8, 8, 8, 5, 5, 5)

    def to_json(self):
        return json.dumps(dataclasses.asdict(self))

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d.setdefault("enc_out_norm", False)        # checkpoints from before the option
        d.setdefault("center_residuals", False)
        d.setdefault("enc_out_center", False)
        d.setdefault("enc_out_scale", False)
        for k in ("latent", "enc_stem", "dec_head", "shape_levels", "fsq_levels"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


def quantizer_dim(cfg: ModelConfig) -> int:
    return {"phaedra": cfg.phaedra_splits * (len(cfg.shape_levels) + 1), "fsq": len(cfg.fsq_levels),
            "bsq": cfg.bsq_dim}[cfg.quantizer]


class Encoder(eqx.Module):
    stem1: SphereConv
    norm1: eqx.nn.RMSNorm
    stem2: SphereConv
    norm2: eqx.nn.RMSNorm
    stage1: WindowStage
    step: SphereConv
    norm_step: eqx.nn.RMSNorm
    stage2: GlobalStage
    norm_out: eqx.nn.RMSNorm
    proj: eqx.nn.Linear
    out_mean: jax.Array | None              # (D,) running mean of the raw output, or None
    out_std: jax.Array | None               # (D,) running RMS of the centred output, or None
    out_norm: bool = eqx.field(static=True)

    def __init__(self, cfg: ModelConfig, out_dim: int, *, key):
        ks = jax.random.split(key, 6)
        c1, c2 = cfg.enc_stem
        cin = N_FIELDS + N_STATIC
        self.stem1 = SphereConv(cin, c1, 3, stride=2, key=ks[0])
        self.norm1 = eqx.nn.RMSNorm(c1)
        self.stem2 = SphereConv(c1, cfg.enc_w1, 3, stride=2, key=ks[1])
        self.norm2 = eqx.nn.RMSNorm(cfg.enc_w1)
        self.stage1 = WindowStage(cfg.enc_w1, cfg.enc_heads1, cfg.enc_depth1, (64, 128),
                                  cfg.window, cfg.mlp_ratio, cfg.rope_theta, key=ks[2])
        self.step = SphereConv(cfg.enc_w1, cfg.enc_w2, (2, 4), stride=(2, 4), key=ks[3])
        self.norm_step = eqx.nn.RMSNorm(cfg.enc_w2)
        self.stage2 = GlobalStage(cfg.enc_w2, cfg.enc_heads2, cfg.enc_depth2, tuple(cfg.latent),
                                  cfg.mlp_ratio, cfg.rope_theta, key=ks[4])
        self.out_norm = bool(cfg.enc_out_norm)
        self.out_mean = jnp.zeros((out_dim,)) if cfg.enc_out_center else None
        self.out_std = jnp.ones((out_dim,)) if cfg.enc_out_scale else None
        self.norm_out = eqx.nn.RMSNorm(cfg.enc_w2, use_weight=not self.out_norm, use_bias=False)
        self.proj = eqx.nn.Linear(cfg.enc_w2, out_dim, use_bias=False, key=ks[5])

    def __call__(self, x, static, raw=False):
        """x (36, 256, 512), static (2, 256, 512) -> (D, 32, 32).

        With output centring, the stored running mean is subtracted (inference). ``raw``
        skips that; training subtracts the batch mean instead (train.Step)."""
        z = self._raw(x, static)
        if self.out_mean is not None and not raw:
            z = z - jax.lax.stop_gradient(self.out_mean.astype(z.dtype))[:, None, None]
        if self.out_std is not None and not raw:
            z = z / jax.lax.stop_gradient(self.out_std.astype(z.dtype))[:, None, None]
        return z

    def _raw(self, x, static):
        x = jnp.concatenate([x, static.astype(x.dtype)], axis=0)
        x = channel_rms(self.norm1, jax.nn.silu(self.stem1(x)))          # (c1, 128, 256)
        x = channel_rms(self.norm2, jax.nn.silu(self.stem2(x)))          # (w1, 64, 128)
        x = self.stage1(x)
        x = channel_rms(self.norm_step, self.step(x))                    # (w2, 32, 32)
        x = self.stage2(x)
        # Output norm and projection in float32 (cast_half leaves these two in float32):
        # the 1,022-level amplitude code resolves differences far below bf16 precision.
        x = rms(self.norm_out, jnp.moveaxis(x, 0, -1).astype(jnp.float32))
        w = self.proj.weight.astype(jnp.float32)
        if self.out_norm:                   # unit-length rows: |z_c| <= |x| = sqrt(width)
            w = w / jnp.sqrt(jnp.sum(w * w, axis=1, keepdims=True) + 1e-12)
        return jnp.moveaxis(x @ w.T, -1, 0)


class Decoder(eqx.Module):
    proj: eqx.nn.Linear
    stage1: GlobalStage
    norm_up: eqx.nn.RMSNorm
    up1: SphereConv
    stage2: WindowStage
    norm2: eqx.nn.RMSNorm
    up2: SphereConv
    norm3: eqx.nn.RMSNorm
    stage3: WindowStage | None
    up3: SphereConv
    norm4: eqx.nn.RMSNorm
    out1: SphereConv
    out2: SphereConv

    def __init__(self, cfg: ModelConfig, in_dim: int, *, key):
        ks = jax.random.split(key, 8)
        h1, h2 = cfg.dec_head
        self.proj = eqx.nn.Linear(in_dim, cfg.dec_w1, use_bias=False, key=ks[0])
        self.stage1 = GlobalStage(cfg.dec_w1, cfg.dec_heads1, cfg.dec_depth1, tuple(cfg.latent),
                                  cfg.mlp_ratio, cfg.rope_theta, key=ks[1])
        self.norm_up = eqx.nn.RMSNorm(cfg.dec_w1)
        self.up1 = SphereConv(cfg.dec_w1, cfg.dec_w2, 3, key=ks[2])
        self.stage2 = WindowStage(cfg.dec_w2, cfg.dec_heads2, cfg.dec_depth2, (64, 128),
                                  cfg.window, cfg.mlp_ratio, cfg.rope_theta, key=ks[3])
        self.norm2 = eqx.nn.RMSNorm(cfg.dec_w2)
        self.up2 = SphereConv(cfg.dec_w2, h1, 3, key=ks[4])
        self.norm3 = eqx.nn.RMSNorm(h1)
        # v8: windowed attention at 128x256 before the last upsampling (more capacity at
        # high resolution, for sharper small scales and extremes); no learned position table
        self.stage3 = (WindowStage(h1, cfg.dec_heads3, cfg.dec_depth3, (128, 256), cfg.window,
                                   cfg.mlp_ratio, cfg.rope_theta, use_pos=False,
                                   key=jax.random.fold_in(key, 3))
                       if cfg.dec_depth3 > 0 else None)
        self.up3 = SphereConv(h1, h2, 3, key=ks[5])
        self.norm4 = eqx.nn.RMSNorm(h2)
        self.out1 = SphereConv(h2 + N_STATIC, h2, 3, key=ks[6])
        self.out2 = SphereConv(h2, N_FIELDS, 3, key=ks[7])

    def __call__(self, z, static):
        """z (D, 32, 32), static (2, 256, 512) -> (36, 256, 512)."""
        # Input projection in float32 (cast_half leaves it in float32), then the dtype of the
        # rest of the decoder: a bf16 latent would merge neighbouring amplitude levels.
        zf = jnp.moveaxis(z, 0, -1).astype(self.proj.weight.dtype)
        x = jnp.moveaxis(dense(self.proj, zf), -1, 0).astype(self.stage1.pos.dtype)
        x = self.stage1(x)                                                 # (w1, 32, 32)
        x = channel_rms(self.norm_up, x)
        x = self.up1(wrap_resize(x, 64, 128, "linear"))                    # (w2, 64, 128)
        x = self.stage2(x)
        x = channel_rms(self.norm2, x)
        x = channel_rms(self.norm3, jax.nn.silu(self.up2(wrap_resize(x, 128, 256, "linear"))))
        if self.stage3 is not None:
            x = self.stage3(x)
        x = channel_rms(self.norm4, jax.nn.silu(self.up3(wrap_resize(x, 256, 512, "linear"))))
        x = jnp.concatenate([x, static.astype(x.dtype)], axis=0)
        x = jax.nn.silu(self.out1(x))
        return self.out2(x)


class Tokenizer(eqx.Module):
    encoder: Encoder
    decoder: Decoder
    rq: ResidualQuantizer

    def __init__(self, cfg: ModelConfig, *, key):
        ke, kd, kq, kr = jax.random.split(key, 4)
        D = quantizer_dim(cfg)
        kw = {}
        if cfg.quantizer == "phaedra":
            kw = {"shape_levels": tuple(cfg.shape_levels), "n_splits": cfg.phaedra_splits}
        if cfg.quantizer == "fsq":
            kw = {"levels": tuple(cfg.fsq_levels)}
        if cfg.quantizer == "bsq":
            # the bitwise terms are computed only when their weight is above 0; take the
            # weights from the same table the training loss uses, so they are not dead
            from .quantizers import DEFAULT_LOSS_WEIGHTS
            w = DEFAULT_LOSS_WEIGHTS["bsq"]
            kw = {"d": cfg.bsq_dim, "commit_weight": w["bsq_commit"],
                  "entropy_weight": w["bsq_entropy"]}
        q = make_quantizer(cfg.quantizer, key=kq, **kw)
        assert q.dim == D
        self.encoder = Encoder(cfg, D, key=ke)
        self.decoder = Decoder(cfg, D, key=kd)
        self.rq = ResidualQuantizer(q, parse_ladder(cfg.ladder), cfg.latent,
                                    center=cfg.center_residuals, blend=cfg.ladder_blend, key=kr)

    def __call__(self, x, static, *, key=None, train=False, bypass=False):
        """One frame. Returns (reconstruction (36, 256, 512), RQOut)."""
        z_e = self.encoder(x, static)
        out = self.rq(z_e.astype(jnp.float32), key=key, train=train, bypass=bypass)
        y = self.decoder(out.zq.astype(x.dtype), static)
        return y, out

    def encode_ids(self, x, static):
        return self.rq(self.encoder(x, static).astype(jnp.float32)).ids

    def decode_ids(self, ids, static, dtype=jnp.float32):
        return self.decoder(self.rq.decode_ids(ids).astype(dtype), static)


def count_params(m) -> int:
    return int(sum(x.size for x in jax.tree.leaves(eqx.filter(m, eqx.is_inexact_array))))


def cast_half(m):
    """bfloat16 copy of the float arrays (master weights stay float32 outside). An encoder
    keeps its output norm and projection in float32, a decoder its input projection."""
    h = jax.tree.map(lambda x: x.astype(jnp.bfloat16)
                     if eqx.is_array(x) and jnp.issubdtype(x.dtype, jnp.floating) else x, m)
    if isinstance(m, Encoder):
        h = eqx.tree_at(lambda e: (e.norm_out, e.proj), h, (m.norm_out, m.proj))
        if m.out_mean is not None:
            h = eqx.tree_at(lambda e: e.out_mean, h, m.out_mean)
        if m.out_std is not None:
            h = eqx.tree_at(lambda e: e.out_std, h, m.out_std)
    if isinstance(m, Decoder):
        h = eqx.tree_at(lambda d: d.proj, h, m.proj)
    return h
