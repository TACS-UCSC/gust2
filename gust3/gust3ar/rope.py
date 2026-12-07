"""RoPE helpers, copied verbatim from GUST's vit_ae.py (~/gust2, HEAD 4550f57)."""
import jax
import jax.numpy as jnp


def _rope_freqs(dim: int, theta: float = 10000.0) -> jax.Array:
    return 1.0 / (theta ** (jnp.arange(0, dim, 2) / dim))


def _apply_rope(x: jax.Array, freqs: jax.Array, pos: jax.Array) -> jax.Array:
    angles = pos[:, None] * freqs[None, :]          # (N, dim//2)
    cos, sin = jnp.cos(angles), jnp.sin(angles)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return jnp.stack([x1 * cos - x2 * sin,
                      x1 * sin + x2 * cos], axis=-1).reshape(x.shape)
