"""Building blocks: sphere-aware convolution and resizing, rotary encoding, attention blocks.

Grid convention everywhere: (channel, latitude south->north, longitude eastward from 0).
Longitude is periodic; latitude is not.
"""
from __future__ import annotations

import math
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------- padding, conv, resize


def pad_sphere(x: jax.Array, ph: int, pw: int) -> jax.Array:
    """Pad (C, H, W): repeat the edge row in latitude, wrap in longitude."""
    if ph:
        x = jnp.pad(x, ((0, 0), (ph, ph), (0, 0)), mode="edge")
    if pw:
        x = jnp.pad(x, ((0, 0), (0, 0), (pw, pw)), mode="wrap")
    return x


class SphereConv(eqx.Module):
    """Conv2d on (C, H, W) with latitude edge padding and longitude wrap padding.

    ``padding="zero"`` pads with zeros instead (used only to compare against PyTorch
    references). Odd kernels get (k-1)/2 padding per side; kernels equal to the stride get
    none.
    """
    conv: eqx.nn.Conv2d
    pad: tuple = eqx.field(static=True)
    padding: str = eqx.field(static=True)

    def __init__(self, cin, cout, kernel=3, stride=1, padding="sphere", use_bias=True, *, key):
        kh, kw = (kernel, kernel) if isinstance(kernel, int) else kernel
        sh, sw = (stride, stride) if isinstance(stride, int) else stride
        ph = (kh - 1) // 2 if kh % 2 == 1 else 0
        pw = (kw - 1) // 2 if kw % 2 == 1 else 0
        if kh % 2 == 0:
            assert kh == sh, "even kernels must equal the stride"
        if kw % 2 == 0:
            assert kw == sw, "even kernels must equal the stride"
        self.pad = (ph, pw)
        self.padding = padding
        self.conv = eqx.nn.Conv2d(cin, cout, (kh, kw), stride=(sh, sw), padding=0,
                                  use_bias=use_bias, key=key)

    def __call__(self, x):
        ph, pw = self.pad
        if self.padding == "sphere":
            x = pad_sphere(x, ph, pw)
        elif self.padding == "zero":
            x = jnp.pad(x, ((0, 0), (ph, ph), (pw, pw)))
        else:
            raise ValueError(self.padding)
        return self.conv(x)


def identity_init(conv: SphereConv, noise: float = 0.01, *, key) -> SphereConv:
    """Same-width conv started at identity (centre tap = I) plus small noise, zero bias."""
    w = conv.conv.weight
    cout, cin, kh, kw = w.shape
    assert cout == cin and kh % 2 == 1 and kw % 2 == 1
    eye = jnp.zeros_like(w).at[jnp.arange(cout), jnp.arange(cin), kh // 2, kw // 2].set(1.0)
    w = eye + noise * w
    b = None if conv.conv.bias is None else jnp.zeros_like(conv.conv.bias)
    return eqx.tree_at(lambda c: (c.conv.weight, c.conv.bias), conv, (w, b),
                       is_leaf=lambda x: x is None)


def wrap_resize(x: jax.Array, h: int, w: int, method: str = "bicubic") -> jax.Array:
    """Resize (C, H, W) -> (C, h, w), periodic in longitude.

    Tile three copies in longitude, resize once, keep the middle third. Exact for any size
    ratio, since each copy maps onto exactly w output columns. Latitude is not wrapped.
    """
    C, H, W = x.shape
    if (H, W) == (h, w):
        return x
    if w == W:
        return jax.image.resize(x, (C, h, w), method=method)
    xt = jnp.concatenate([x, x, x], axis=-1)
    y = jax.image.resize(xt, (C, h, 3 * w), method=method)
    return y[:, :, w:2 * w]


def rms(norm: eqx.nn.RMSNorm, x: jax.Array) -> jax.Array:
    """RMSNorm over the last axis, computed in float32, returned in x's dtype."""
    dtype = x.dtype
    xf = x.astype(jnp.float32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + norm.eps)
    if norm.weight is not None:
        y = y * norm.weight.astype(jnp.float32)
    return y.astype(dtype)


def channel_rms(norm: eqx.nn.RMSNorm, x: jax.Array) -> jax.Array:
    """RMSNorm over the channel axis of (C, H, W)."""
    return jnp.moveaxis(rms(norm, jnp.moveaxis(x, 0, -1)), -1, 0)


def dense(lin: eqx.nn.Linear, x: jax.Array) -> jax.Array:
    """Apply an eqx Linear to the last axis of an array of any rank."""
    y = x @ lin.weight.T.astype(x.dtype)
    if lin.bias is not None:
        y = y + lin.bias.astype(x.dtype)
    return y


# ---------------------------------------------------------------- rotary encoding


def lon_wavenumbers(n: int, W: int) -> np.ndarray:
    """n whole wavenumbers spaced geometrically from 1 to W/2 (rounded; repeats allowed)."""
    if n == 1:
        return np.array([1.0])
    return np.round(np.geomspace(1, max(W // 2, 1), n))


def rope_angles(rows: np.ndarray, cols: np.ndarray, W: int, d_head: int,
                theta: float) -> np.ndarray:
    """Angles (N, d_head/2) for tokens at global (row, col) on a grid of width W.

    First half of the head (d_head/4 pairs): latitude, GUST-2 frequencies
    1/theta^(2i/d_half) on the row index. Second half: longitude, angle 2*pi*m*col/W with
    whole wavenumbers m, so the encoding is exactly periodic in longitude.
    """
    d_half = d_head // 2
    n_pairs = d_half // 2
    lat_f = 1.0 / (theta ** (np.arange(0, d_half, 2) / d_half))
    m = lon_wavenumbers(n_pairs, W)
    lat_a = rows[:, None].astype(np.float64) * lat_f[None]
    lon_a = 2 * np.pi * m[None] * cols[:, None].astype(np.float64) / W
    return np.concatenate([lat_a, lon_a], axis=1).astype(np.float32)


def apply_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """x (..., T, nh, dh); cos/sin (..., T, dh/2). Interleaved pairs, as GUST-2."""
    dtype = x.dtype
    x = x.astype(jnp.float32)
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[..., None, :], sin[..., None, :]
    y = jnp.stack([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1).reshape(x.shape)
    return y.astype(dtype)


# ---------------------------------------------------------------- attention block


def _attn_impl(q, mask):
    """cuDNN (flash) attention for unmasked bf16 attention on GPU: it does not keep the
    float32 score matrices for the backward pass (3.4 -> 2.0 GiB per frame in training).
    Everything else (float32 evaluation and extraction, masked shifted windows, CPU) uses
    XLA's attention. GUST3_ATTN=xla turns cuDNN off."""
    if (mask is None and q.dtype == jnp.bfloat16 and jax.default_backend() == "gpu"
            and os.environ.get("GUST3_ATTN", "cudnn") == "cudnn"):
        return "cudnn"
    return None


class Block(eqx.Module):
    """Pre-norm transformer block: RMSNorm, attention with query-key norm and 2D rotary
    encoding, gated SiLU MLP. Same internals as GUST-2's ``ViTBlock``.

    Works on (B, T, d): attention over T, independently for each of the B groups (B=1 for
    global attention, B = number of windows for windowed attention).
    """
    attn_norm: eqx.nn.RMSNorm
    qkv: eqx.nn.Linear
    qk_norm: eqx.nn.RMSNorm
    out: eqx.nn.Linear
    ffn_norm: eqx.nn.RMSNorm
    gate: eqx.nn.Linear
    up: eqx.nn.Linear
    down: eqx.nn.Linear
    n_heads: int = eqx.field(static=True)

    def __init__(self, d, n_heads, mlp_dim, *, key):
        ks = jax.random.split(key, 5)
        assert d % n_heads == 0 and (d // n_heads) % 4 == 0
        self.n_heads = n_heads
        self.attn_norm = eqx.nn.RMSNorm(d)
        self.qkv = eqx.nn.Linear(d, 3 * d, use_bias=False, key=ks[0])
        self.qk_norm = eqx.nn.RMSNorm(d // n_heads)
        self.out = eqx.nn.Linear(d, d, use_bias=False, key=ks[1])
        self.ffn_norm = eqx.nn.RMSNorm(d)
        self.gate = eqx.nn.Linear(d, mlp_dim, use_bias=False, key=ks[2])
        self.up = eqx.nn.Linear(d, mlp_dim, use_bias=False, key=ks[3])
        self.down = eqx.nn.Linear(mlp_dim, d, use_bias=False, key=ks[4])

    def __call__(self, x, cos, sin, mask=None):
        B, T, d = x.shape
        nh = self.n_heads
        dh = d // nh
        r = x
        h = rms(self.attn_norm, x)
        qkv = dense(self.qkv, h).reshape(B, T, 3, nh, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = rms(self.qk_norm, q)
        k = rms(self.qk_norm, k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        a = jax.nn.dot_product_attention(q, k, v, mask=mask,
                                         implementation=_attn_impl(q, mask))  # (B, T, nh, dh)
        x = r + dense(self.out, a.reshape(B, T, d))
        h = rms(self.ffn_norm, x)
        x = x + dense(self.down, jax.nn.silu(dense(self.gate, h)) * dense(self.up, h))
        return x


def _mlp_dim(d, ratio):
    return int(round(d * ratio / 64)) * 64


class GlobalStage(eqx.Module):
    """Learned absolute position embedding, then global attention blocks on (d, H, W)."""
    pos: jax.Array
    blocks: list
    grid: tuple = eqx.field(static=True)
    rope_theta: float = eqx.field(static=True)

    def __init__(self, d, n_heads, depth, grid, mlp_ratio=8 / 3, rope_theta=32.0, *, key):
        kp, kb = jax.random.split(key)
        H, W = grid
        self.grid = (H, W)
        self.rope_theta = rope_theta
        self.pos = 0.02 * jax.random.normal(kp, (d, H, W))
        self.blocks = [Block(d, n_heads, _mlp_dim(d, mlp_ratio), key=k)
                       for k in jax.random.split(kb, depth)]

    def __call__(self, x):
        d, H, W = x.shape
        x = x + self.pos.astype(x.dtype)
        rows, cols = np.divmod(np.arange(H * W), W)
        dh = d // self.blocks[0].n_heads
        ang = rope_angles(rows, cols, W, dh, self.rope_theta)[None]
        cos, sin = jnp.cos(ang), jnp.sin(ang)
        t = x.reshape(d, H * W).T[None]                           # (1, N, d)
        for b in self.blocks:
            t = b(t, cos, sin)
        return t[0].T.reshape(d, H, W)


def _lat_region(H, ws, shift):
    """Swin region label of each (rolled) latitude row: rows rolled in from the other pole
    get their own label and are masked from the rest of their window."""
    lab = np.zeros(H, np.int32)
    lab[H - ws:H - shift] = 1
    lab[H - shift:] = 2
    return lab


class WindowStage(eqx.Module):
    """Learned absolute position embedding, then windowed attention blocks (Swin).

    Windows ws x ws; every other block is shifted by half a window in both directions by
    rolling. Longitude: no mask (the seam is physical). Latitude: rows rolled in from the
    other pole are masked from the rest of their window. Rotary encoding uses each token's
    global (unrolled) position, so the longitude encoding is periodic across the seam.
    """
    pos: jax.Array | None
    blocks: list
    grid: tuple = eqx.field(static=True)
    window: int = eqx.field(static=True)
    rope_theta: float = eqx.field(static=True)

    def __init__(self, d, n_heads, depth, grid, window=8, mlp_ratio=8 / 3, rope_theta=32.0,
                 use_pos=True, *, key):
        """use_pos=False drops the learned absolute position table (for large grids, where
        it would cost d*H*W parameters; rotary encoding and the convs still give position)."""
        kp, kb = jax.random.split(key)
        H, W = grid
        assert H % window == 0 and W % window == 0
        self.grid = (H, W)
        self.window = window
        self.rope_theta = rope_theta
        self.pos = 0.02 * jax.random.normal(kp, (d, H, W)) if use_pos else None
        self.blocks = [Block(d, n_heads, _mlp_dim(d, mlp_ratio), key=k)
                       for k in jax.random.split(kb, depth)]

    def _partition(self, x):           # (H, W, d) -> (nW, ws*ws, d)
        H, W, d = x.shape
        ws = self.window
        x = x.reshape(H // ws, ws, W // ws, ws, d).transpose(0, 2, 1, 3, 4)
        return x.reshape(-1, ws * ws, d)

    def _merge(self, x, H, W):         # (nW, ws*ws, d) -> (H, W, d)
        ws = self.window
        d = x.shape[-1]
        x = x.reshape(H // ws, W // ws, ws, ws, d).transpose(0, 2, 1, 3, 4)
        return x.reshape(H, W, d)

    def _geometry(self, shift, dh):
        """cos, sin (nW, T, dh/2) and mask (nW, 1, T, T) or None, as numpy constants."""
        H, W = self.grid
        ws = self.window
        r, c = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        # rolled position (r, c) holds the token from original ((r+shift)%H, (c+shift)%W)
        orow, ocol = (r + shift) % H, (c + shift) % W
        part = lambda a: a.reshape(H // ws, ws, W // ws, ws).transpose(0, 2, 1, 3).reshape(-1, ws * ws)
        pr, pc = part(orow), part(ocol)
        ang = rope_angles(pr.reshape(-1), pc.reshape(-1), W, dh, self.rope_theta)
        ang = ang.reshape(pr.shape[0], ws * ws, -1)
        mask = None
        if shift:
            lab = part(np.broadcast_to(_lat_region(H, ws, shift)[:, None], (H, W)))
            mask = (lab[:, :, None] == lab[:, None, :])[:, None]
        return np.cos(ang), np.sin(ang), mask

    def __call__(self, x):
        d, H, W = x.shape
        if self.pos is not None:
            x = x + self.pos.astype(x.dtype)
        dh = d // self.blocks[0].n_heads
        s = self.window // 2
        geo = {0: self._geometry(0, dh), s: self._geometry(s, dh)}
        t = jnp.moveaxis(x, 0, -1)                                # (H, W, d)
        for i, b in enumerate(self.blocks):
            shift = s if i % 2 == 1 else 0
            cos, sin, mask = geo[shift]
            if shift:
                t = jnp.roll(t, (-shift, -shift), axis=(0, 1))
            w = b(self._partition(t), jnp.asarray(cos), jnp.asarray(sin),
                  None if mask is None else jnp.asarray(mask))
            t = self._merge(w, H, W)
            if shift:
                t = jnp.roll(t, (shift, shift), axis=(0, 1))
        return jnp.moveaxis(t, -1, 0)
