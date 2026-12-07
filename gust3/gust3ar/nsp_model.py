"""
Next-Scale Prediction (NSP) model for turbulence generation.

Teacher-forced VAR-style approach: predicts tokens at t1 conditioned on
all scales at t0 (full context) + coarser scales at t1 (block-causal).
Expansion heads upsample hidden states from scale k-1 to predict scale k.

All prediction heads output logits over the full effective vocabulary,
with per-scale masks zeroing out invalid tokens. This is simpler than
the gust approach of per-scale vocabulary ranges with offsets.
"""

import os
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np

from .rope import _rope_freqs, _apply_rope
from .samplers import sample_scale, SamplerConfig

# GUST_TRUE_BF16=1: run activations in the parameters' dtype. Without it, half-precision parameters
# still compute in float32, because the one-hot embedding (float32) and the expansion heads' float32
# position coordinates promote every matmul (bf16 weight x f32 activation -> f32). With it, three
# casts: the embedding output to the weights' dtype, the expansion heads' input to the backbone's
# dtype, and logits back to float32 before masks and sampling (bf16 Gumbel noise is too coarse).
# float32 parameters make every cast a no-op, so fp32 runs are unchanged either way.
TRUE_BF16 = os.environ.get("GUST_TRUE_BF16", "0") == "1"


def act_dtype(module, x):
    """x cast to `module`'s weight dtype when TRUE_BF16, else x."""
    return x.astype(module.codebook_proj.weight.dtype) if TRUE_BF16 else x


def head_in(h, like):
    """Expansion-head input cast to the backbone activation dtype when TRUE_BF16."""
    return h.astype(like.dtype) if TRUE_BF16 else h


def logits_f32(lg):
    return lg.astype(jnp.float32) if TRUE_BF16 else lg


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class NSPConfig:
    """NSP model configuration.

    Data-derived fields (scales, effective_vocab_size, codebook_dim,
    first_trainable_scale, tokens_per_frame) are populated from the
    tokenized .npz via create_nsp_model().
    """
    # Data-derived (set from tokenized data)
    scales: tuple = ()                 # ((1,1), (2,2), (4,4), ...)
    effective_vocab_size: int = 0
    codebook_dim: int = 0
    first_trainable_scale: int = 0
    tokens_per_frame: int = 0

    # Model hyperparams
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.0
    rope_theta: float | None = None          # auto: max grid side across scales
    n_refine_layers: int = 2                 # within-scale refinement blocks

    @property
    def n_scales(self) -> int:
        return len(self.scales)

    @property
    def scale_boundaries(self) -> list:
        """Cumulative token positions per scale."""
        boundaries = [0]
        for h, w in self.scales:
            boundaries.append(boundaries[-1] + h * w)
        return boundaries

    @property
    def padded_seq_len(self) -> int:
        """Round tokens_per_frame up to next multiple of 128 for flash attention."""
        return ((self.tokens_per_frame + 127) // 128) * 128

    @property
    def trainable_scale_indices(self) -> list:
        return list(range(self.first_trainable_scale, self.n_scales))


# =============================================================================
# Positional helpers
# =============================================================================


def build_rope_coords(scales: tuple, padded_len: int) -> jnp.ndarray:
    """Map each token to cell-center coordinates on the finest grid.

    For scale (h, w), token at raster position (i, j) maps to:
        row = i * (max_h / h) + (max_h / h / 2)
        col = j * (max_w / w) + (max_w / w / 2)

    Returns: (padded_len, 2) float32. Padding positions get (0, 0).
    """
    if len(scales) == 0:
        # Single-scale (flat) configs: the truncated t1 is empty.
        return jnp.zeros((padded_len, 2), dtype=jnp.float32)
    max_h = max(h for h, w in scales)
    max_w = max(w for h, w in scales)

    coords = []
    for h, w in scales:
        step_h = max_h / h
        step_w = max_w / w
        for i in range(h):
            for j in range(w):
                coords.append((i * step_h + step_h / 2,
                                j * step_w + step_w / 2))

    while len(coords) < padded_len:
        coords.append((0.0, 0.0))

    return jnp.array(coords, dtype=jnp.float32)


def get_scale_ids(scales: tuple, padded_len: int) -> jnp.ndarray:
    """Assign a scale index to each token position. Padding gets n_scales."""
    n_scales = len(scales)
    scale_ids = []
    for k, (h, w) in enumerate(scales):
        scale_ids.extend([k] * (h * w))
    scale_ids = jnp.array(scale_ids, dtype=jnp.int32)
    return jnp.pad(scale_ids, (0, padded_len - len(scale_ids)),
                   constant_values=n_scales)


# =============================================================================
# Attention mask
# =============================================================================


def build_teacher_forced_mask(scales_t0: tuple, padded_len_t0: int,
                              scales_t1: tuple, padded_len_t1: int
                              ) -> jnp.ndarray:
    """Build asymmetric attention mask for [full t0, truncated t1].

    Shape: (padded_len_t0 + padded_len_t1, padded_len_t0 + padded_len_t1)

    Quadrants:
    - t0→t0: full attention (0.0)
    - t0→t1: blocked (-1e9)
    - t1→t0: full attention (0.0)
    - t1→t1: source_scale <= target_scale (within-scale self-attn allowed)
    """
    L0 = padded_len_t0
    L1 = padded_len_t1
    total_len = L0 + L1

    full_mask = jnp.full((total_len, total_len), -1e9, dtype=jnp.float32)

    # t0→t0: full attention
    full_mask = full_mask.at[:L0, :L0].set(0.0)

    # t1→t0: full attention
    full_mask = full_mask.at[L0:, :L0].set(0.0)

    # t1→t1: source_scale <= target_scale
    t1_mask = _build_tf_t1_mask(scales_t1, padded_len_t1)
    full_mask = full_mask.at[L0:, L0:].set(t1_mask)

    # Fix padding
    total_tokens_t0 = sum(h * w for h, w in scales_t0)
    total_tokens_t1 = sum(h * w for h, w in scales_t1)

    is_padding = jnp.concatenate([
        jnp.arange(L0) >= total_tokens_t0,
        jnp.arange(L1) >= total_tokens_t1,
    ])

    diag_mask = jnp.eye(total_len, dtype=bool)

    # Padding rows: identity only
    full_mask = jnp.where(is_padding[:, None] & diag_mask, 0.0, full_mask)
    # Block attention to padding columns
    full_mask = jnp.where(is_padding[None, :], -1e9, full_mask)
    # Re-open diagonal for padding
    full_mask = jnp.where(is_padding[:, None] & diag_mask, 0.0, full_mask)

    return full_mask


def _build_tf_t1_mask(scales: tuple, padded_len: int) -> jnp.ndarray:
    """t1→t1 mask: source_scale <= target_scale."""
    total = sum(h * w for h, w in scales)
    n_scales = len(scales)

    scale_ids = []
    for k, (h, w) in enumerate(scales):
        scale_ids.extend([k] * (h * w))
    scale_ids = jnp.array(scale_ids, dtype=jnp.int32)
    scale_ids = jnp.pad(scale_ids, (0, padded_len - total),
                        constant_values=n_scales)

    target_scale = scale_ids[:, None]
    source_scale = scale_ids[None, :]

    return jnp.where(source_scale <= target_scale, 0.0, -1e9)


# =============================================================================
# 2D Axial RoPE (coord-based, for multi-scale sequences)
# =============================================================================


def _apply_2d_rope_coords(q: jax.Array, k: jax.Array,
                          coords: jax.Array, theta: float
                          ) -> tuple[jax.Array, jax.Array]:
    """Apply 2D axial RoPE using (row, col) coordinates.

    First half of head dim uses row coords, second half uses col coords.
    Reuses _rope_freqs and _apply_rope from vit_ae.py.

    Args:
        q, k: (N, n_heads, d_head)
        coords: (N, 2) — row, col positions
        theta: base frequency
    """
    d_half = q.shape[-1] // 2
    freqs = _rope_freqs(d_half, theta)
    rows = coords[:, 0]
    cols = coords[:, 1]

    def rope_head(qh, kh):
        qh = jnp.concatenate([_apply_rope(qh[:, :d_half], freqs, rows),
                              _apply_rope(qh[:, d_half:], freqs, cols)], axis=-1)
        kh = jnp.concatenate([_apply_rope(kh[:, :d_half], freqs, rows),
                              _apply_rope(kh[:, d_half:], freqs, cols)], axis=-1)
        return qh, kh

    return jax.vmap(rope_head, in_axes=(1, 1), out_axes=(1, 1))(q, k)


# =============================================================================
# Embedding
# =============================================================================


class NSPEmbedding(eqx.Module):
    """Embedding for NSP model.

    Combines codebook projection, scale embedding, and frame embedding.
    Position information is provided by 2D axial RoPE in each block.
    """
    codebook: jax.Array                # (effective_vocab, codebook_dim) — frozen
    codebook_proj: eqx.nn.Linear       # codebook_dim → n_embd
    scale_embed: eqx.nn.Embedding      # (n_scales, n_embd)
    frame_embed: eqx.nn.Embedding      # (2, n_embd)

    def __init__(self, config: NSPConfig, codebook: jax.Array, *, key: jax.Array):
        k1, k2, k3 = jax.random.split(key, 3)
        self.codebook = codebook
        self.codebook_proj = eqx.nn.Linear(
            config.codebook_dim, config.n_embd, use_bias=False, key=k1)
        self.scale_embed = eqx.nn.Embedding(config.n_scales, config.n_embd, key=k2)
        self.frame_embed = eqx.nn.Embedding(2, config.n_embd, key=k3)

    def __call__(self, tokens: jax.Array, scale_ids: jax.Array,
                 frame_ids: jax.Array,
                 token_vectors: jax.Array | None = None) -> jax.Array:
        """
        Args:
            tokens: (L,) token indices
            scale_ids: (L,) scale index per position
            frame_ids: (L,) frame index per position (0=t0, 1=t1)
            token_vectors: optional (L, codebook_dim) pre-looked-up vectors
        """
        # Token embedding (one-hot matmul for sharding safety)
        if token_vectors is not None:
            vectors = jax.lax.stop_gradient(token_vectors)
        else:
            K = self.codebook.shape[0]
            vectors = jax.lax.stop_gradient(
                jax.nn.one_hot(tokens, K) @ self.codebook)
        tok_emb = jax.vmap(self.codebook_proj)(vectors)

        # Scale + frame embeddings
        scale_ids_clamped = jnp.minimum(scale_ids, self.scale_embed.num_embeddings - 1)
        scale_emb = jax.vmap(self.scale_embed)(scale_ids_clamped)
        frame_emb = jax.vmap(self.frame_embed)(frame_ids)

        return tok_emb + scale_emb + frame_emb


# =============================================================================
# Transformer block
# =============================================================================


class NSPBlock(eqx.Module):
    """Pre-norm transformer block with block-causal attention bias.

    Uses RMSNorm, QK-norm, bias-free projections, SwiGLU FFN.
    """
    attn_norm: eqx.nn.RMSNorm
    qkv_proj: eqx.nn.Linear
    qk_norm: eqx.nn.RMSNorm
    out_proj: eqx.nn.Linear
    ffn_norm: eqx.nn.RMSNorm
    gate_proj: eqx.nn.Linear
    up_proj: eqx.nn.Linear
    down_proj: eqx.nn.Linear
    n_heads: int = eqx.field(static=True)
    d_head: int = eqx.field(static=True)
    rope_theta: float = eqx.field(static=True)

    def __init__(self, config: NSPConfig, *, key: jax.Array):
        k_qkv, k_out, k_gate, k_up, k_down = jax.random.split(key, 5)
        d = config.n_embd
        self.n_heads = config.n_head
        self.d_head = d // config.n_head
        self.rope_theta = config.rope_theta

        self.attn_norm = eqx.nn.RMSNorm(d)
        self.qkv_proj = eqx.nn.Linear(d, 3 * d, use_bias=False, key=k_qkv)
        self.qk_norm = eqx.nn.RMSNorm(self.d_head)
        self.out_proj = eqx.nn.Linear(d, d, use_bias=False, key=k_out)

        # SwiGLU FFN: hidden_dim = 4*d*2/3, rounded to multiple of 64
        hidden_dim = (4 * d * 2) // 3
        hidden_dim = ((hidden_dim + 63) // 64) * 64
        self.ffn_norm = eqx.nn.RMSNorm(d)
        self.gate_proj = eqx.nn.Linear(d, hidden_dim, use_bias=False, key=k_gate)
        self.up_proj = eqx.nn.Linear(d, hidden_dim, use_bias=False, key=k_up)
        self.down_proj = eqx.nn.Linear(hidden_dim, d, use_bias=False, key=k_down)

    def __call__(self, x: jax.Array, attn_bias: jax.Array,
                 rope_coords: jax.Array) -> jax.Array:
        """
        Args:
            x: (L, d)
            attn_bias: (L, L) additive mask
            rope_coords: (L, 2) row/col coordinates for RoPE
        """
        dtype = x.dtype
        d = self.n_heads * self.d_head

        # Attention
        r = x
        x = jax.vmap(self.attn_norm)(x.astype(jnp.float32)).astype(dtype)
        qkv = jax.vmap(self.qkv_proj)(x)
        qkv = qkv.reshape(-1, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        # QK-norm (upcast to f32 for stability)
        q = jax.vmap(jax.vmap(self.qk_norm))(q.astype(jnp.float32)).astype(dtype)
        k = jax.vmap(jax.vmap(self.qk_norm))(k.astype(jnp.float32)).astype(dtype)

        # 2D axial RoPE (promotes to f32 internally)
        q, k = _apply_2d_rope_coords(q, k, rope_coords, self.rope_theta)
        q, k, v = q.astype(dtype), k.astype(dtype), v.astype(dtype)

        # Attention with bias
        bias = attn_bias[None, None, :, :].astype(dtype)
        x = jax.nn.dot_product_attention(q, k, v, bias=bias)
        x = x.reshape(-1, d)
        x = jax.vmap(self.out_proj)(x)
        x = r + x

        # FFN (SwiGLU)
        r = x
        x = jax.vmap(self.ffn_norm)(x.astype(jnp.float32)).astype(dtype)
        x = jax.vmap(self.down_proj)(
            jax.nn.silu(jax.vmap(self.gate_proj)(x))
            * jax.vmap(self.up_proj)(x)
        )
        x = r + x

        return x


# =============================================================================
# Full model
# =============================================================================


class NSPModel(eqx.Module):
    """NSP transformer backbone.

    Returns hidden states; prediction heads are in ExpansionHeads.
    """
    _config: NSPConfig = eqx.field(static=True)
    embedding: NSPEmbedding
    blocks: list
    ln_f: eqx.nn.RMSNorm

    def __init__(self, config: NSPConfig, codebook: jax.Array, *, key: jax.Array):
        self._config = config
        k1, k2 = jax.random.split(key)

        self.embedding = NSPEmbedding(config, codebook, key=k1)
        block_keys = jax.random.split(k2, config.n_layer)
        self.blocks = [NSPBlock(config, key=bk) for bk in block_keys]
        self.ln_f = eqx.nn.RMSNorm(config.n_embd)

    def __call__(self, tokens: jax.Array, scale_ids: jax.Array,
                 frame_ids: jax.Array, attn_bias: jax.Array,
                 rope_coords: jax.Array,
                 token_vectors: jax.Array | None = None,
                 remat: bool = True) -> jax.Array:
        """
        Args:
            tokens: (L,) token indices
            scale_ids: (L,) scale index per position
            frame_ids: (L,) frame id per position (0=t0, 1=t1)
            attn_bias: (L, L) additive attention mask
            rope_coords: (L, 2) row/col coordinates
            token_vectors: optional (L, codebook_dim) pre-looked-up vectors
            remat: wrap each block in eqx.filter_checkpoint (gradient
                rematerialization). Saves activation memory during backprop
                and is the right default for training. Inference (rollout,
                eval) has no backward pass, so pass remat=False to skip the
                useless remat — faster lowering and no dead rematerialization.

        Returns:
            (L, n_embd) hidden states
        """
        x = self.embedding(tokens, scale_ids, frame_ids,
                           token_vectors=token_vectors)
        x = act_dtype(self.embedding, x)

        for block in self.blocks:
            if remat:
                x = eqx.filter_checkpoint(block)(x, attn_bias, rope_coords)
            else:
                x = block(x, attn_bias, rope_coords)

        x = jax.vmap(self.ln_f)(x.astype(jnp.float32)).astype(x.dtype)
        return x

    def get_num_params(self) -> int:
        return sum(
            x.size for x in jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_array))
        )


# =============================================================================
# Expansion heads
# =============================================================================


class ExpansionHeads(eqx.Module):
    """Per-scale prediction heads with shared refinement + position encoding.

    Each head maps n_embd → effective_vocab. Scale masks are applied
    externally in the loss function to zero out invalid token logits.

    pos_proj maps 2D normalized coordinates → n_embd, added to upsampled
    hidden states to distinguish target positions sharing the same source.

    refinement is a shared stack of NSPBlocks run over the K×K target-scale
    hidden states with local (cell-center) RoPE coords. It lets fine-scale
    token choices coordinate across neighbors before the per-scale logit head.
    """
    heads: list
    pos_proj: eqx.nn.Linear
    refinement: list

    def __init__(self, config: NSPConfig, *, key: jax.Array):
        k1, k2, k3 = jax.random.split(key, 3)
        head_keys = jax.random.split(k1, len(config.trainable_scale_indices))

        self.heads = [
            eqx.nn.Linear(config.n_embd, config.effective_vocab_size,
                          use_bias=False, key=head_keys[i])
            for i in range(len(config.trainable_scale_indices))
        ]
        self.pos_proj = eqx.nn.Linear(2, config.n_embd, use_bias=True, key=k2)

        n_refine = max(int(config.n_refine_layers), 0)
        if n_refine > 0:
            ref_keys = jax.random.split(k3, n_refine)
            self.refinement = [NSPBlock(config, key=k) for k in ref_keys]
        else:
            self.refinement = []

    def expand(self, h: jax.Array, head_idx: int,
               local_coords: jax.Array) -> jax.Array:
        """Refinement → per-scale logit head.

        Args:
            h: (K*K, n_embd) positioned hidden states for one sample
            head_idx: index into self.heads (position in trainable_indices)
            local_coords: (K*K, 2) cell-center coords on the K×K target grid

        Returns:
            (K*K, effective_vocab) logits
        """
        if len(self.refinement) > 0:
            n = h.shape[0]
            attn_bias = jnp.zeros((n, n), dtype=jnp.float32)
            for blk in self.refinement:
                h = blk(h, attn_bias, local_coords)
        return jax.vmap(self.heads[head_idx])(h)

    def get_num_params(self) -> int:
        return sum(
            x.size for x in jax.tree_util.tree_leaves(eqx.filter(self, eqx.is_array))
        )


def _local_cell_coords(h_k: int, w_k: int) -> jnp.ndarray:
    """Cell-center coords for a K×K grid: 0.5, 1.5, ..., K-0.5.

    Returns: (h_k * w_k, 2) float32, row-major.
    """
    rows = jnp.arange(h_k, dtype=jnp.float32) + 0.5
    cols = jnp.arange(w_k, dtype=jnp.float32) + 0.5
    grid_r, grid_c = jnp.meshgrid(rows, cols, indexing='ij')
    return jnp.stack([grid_r, grid_c], axis=-1).reshape(h_k * w_k, 2)


# =============================================================================
# Forward pass (teacher-forced)
# =============================================================================


def forward_teacher_forced(model: NSPModel, tokens_full: jax.Array,
                           config: NSPConfig,
                           scales_t0: tuple, padded_len_t0: int,
                           scales_t1: tuple, padded_len_t1: int,
                           attn_bias: jax.Array,
                           token_vectors: jax.Array | None = None,
                           remat: bool = True,
                           ) -> jax.Array:
    """Forward pass with asymmetric t0 (full) / t1 (truncated) lengths.

    Args:
        model: NSPModel instance
        tokens_full: (L0 + L1,) padded token indices
        config: NSPConfig
        scales_t0: full-frame scale tuples
        scales_t1: truncated scale tuples (last scale excluded)
        padded_len_t0, padded_len_t1: padded lengths
        attn_bias: (L0+L1, L0+L1) attention mask
        token_vectors: optional (L0+L1, codebook_dim) pre-looked-up vectors
        remat: forwarded to model() — True (default) wraps blocks in
            gradient rematerialization (training); False skips it (inference).

    Returns:
        (L0+L1, n_embd) hidden states
    """
    # Scale IDs — asymmetric
    scale_ids_t0 = get_scale_ids(scales_t0, padded_len_t0)
    scale_ids_t1 = get_scale_ids(scales_t1, padded_len_t1)
    scale_ids = jnp.concatenate([scale_ids_t0, scale_ids_t1])

    # Frame IDs
    frame_ids = jnp.concatenate([
        jnp.zeros(padded_len_t0, dtype=jnp.int32),
        jnp.ones(padded_len_t1, dtype=jnp.int32),
    ])

    # RoPE coords — asymmetric
    coords_t0 = build_rope_coords(scales_t0, padded_len_t0)
    coords_t1 = build_rope_coords(scales_t1, padded_len_t1)
    rope_coords = jnp.concatenate([coords_t0, coords_t1], axis=0)

    return model(tokens_full, scale_ids, frame_ids, attn_bias, rope_coords,
                 token_vectors=token_vectors, remat=remat)


# =============================================================================
# Generation (greedy)
# =============================================================================


def generate_t1_frame(model: NSPModel, exp_heads: ExpansionHeads,
                      config: NSPConfig, t0_tokens: jax.Array,
                      scales_t0: tuple, padded_len_t0: int,
                      scales_t1: tuple, padded_len_t1: int,
                      attn_bias: jax.Array, scale_masks: jax.Array,
                      trainable_indices: list,
                      key: jax.Array,
                      temperature: float = 0.0,
                      top_k: int = 0,
                      top_p: float = 1.0,
                      log_topk: int = 0,
                      position_mask: jax.Array = None,
                      sampler_cfg: SamplerConfig = None,
                      anchor_array: jax.Array = None,
                      data_prior_table: jax.Array = None,
                      percell_anchor: jax.Array = None):
    """Generate a full t1 frame from t0, scale by scale.

    Runs one forward pass per trainable scale. Each scale k is predicted
    from scale k-1's hidden states, bilinear-upsampled through the
    expansion head, with invalid tokens masked out via scale_masks.

    Decoding:
        temperature == 0.0 -> greedy argmax (deterministic, key unused)
        temperature > 0.0  -> ancestral sampling from softmax(logits / T),
            optionally with top-k and/or top-p (nucleus) truncation applied
            to the per-token logits before the categorical draw.

    top_k, top_p and log_topk are captured as Python values at trace time
    so the truncation/logging branches resolve statically.

    Args:
        model, exp_heads: in inference mode
        config: NSPConfig
        t0_tokens: (tokens_per_frame,) compact indices
        scales_t0: all scale tuples, scales_t1: scales[:-1]
        padded_len_t0, padded_len_t1: padded lengths
        attn_bias: (L0+L1, L0+L1) precomputed mask
        scale_masks: (n_scales, effective_vocab) bool
        trainable_indices: list of trainable scale indices
        key: PRNGKey used for sampling (ignored when temperature == 0)
        temperature: sampling temperature; 0 disables sampling
        top_k: keep only the top-k logits per token (0 disables)
        top_p: nucleus threshold in (0, 1]; 1.0 disables
        log_topk: if > 0, also return the top-K post-mask, pre-truncation
            logits + their token indices for every emitted token. The
            captured logits are the raw model output (after scale_mask
            and position_mask if given, but before temperature scaling
            and top_k/top_p truncation), so they reflect what the model
            believed before any sampling intervention.
        position_mask: optional (tokens_per_frame, effective_vocab) bool.
            If given, ANDs with scale_masks per emitted token, restricting
            each position to tokens ever seen at that exact (scale, row,
            col) during training. None disables (default; only scale_mask
            applies, matching original behavior).
        sampler_cfg: optional SamplerConfig selecting the per-emission
            sampler (samplers.sample_scale). None (default) synthesizes an
            "ancestral" config from temperature/top_k/top_p above, so the
            legacy decoding path is reproduced bit-for-bit.
        anchor_array: optional (n_trainable,) per-scale target entropy (nats),
            aligned to enumerate(trainable_indices). Required for
            sampler_cfg.method in {"entropy_target", "top_h"+absolute}; None
            otherwise. Threaded as a traced array (broadcast under the outer
            trajectory vmap, not mapped).

    Returns:
        If log_topk == 0: (tokens_per_frame,) predicted t1 compact indices.
        If log_topk  > 0: (predicted, top_logits, top_indices) where
            top_logits / top_indices are (tokens_per_frame, log_topk)
            float32/int32 arrays; deterministic-scale slots (below
            trainable_indices[0]) are filled with zeros.
    """
    # Back-compat: with no explicit sampler_cfg, reproduce the legacy decoding
    # path (greedy / temperature+top_k+top_p) exactly from the positional args.
    if sampler_cfg is None:
        sampler_cfg = SamplerConfig(
            method="ancestral", temperature=temperature,
            top_k=top_k, top_p=top_p)

    boundaries = config.scale_boundaries
    tokens_per_frame = config.tokens_per_frame
    tokens_t1_trunc = sum(h * w for h, w in scales_t1)

    boundaries_t0 = [0]
    for h, w in scales_t0:
        boundaries_t0.append(boundaries_t0[-1] + h * w)

    boundaries_t1 = [0]
    for h, w in scales_t1:
        boundaries_t1.append(boundaries_t1[-1] + h * w)

    # Initialize t1_tokens. Trainable-scale slots are zero and get
    # overwritten by the loop; deterministic-scale slots (scales below
    # trainable_indices[0]) need the actual codebook value, which is
    # identical to t0's value at the same position (by definition of
    # "deterministic": single valid code across the dataset).
    first_trainable_pos = boundaries[trainable_indices[0]]
    t1_tokens = jnp.zeros(tokens_per_frame, dtype=jnp.int32)
    t1_tokens = t1_tokens.at[:first_trainable_pos].set(
        t0_tokens[:first_trainable_pos])

    # Only greedy ancestral decoding needs no RNG; every stochastic sampler
    # consumes one split key per scale (preserves the legacy seed contract so
    # ancestral runs reproduce bit-for-bit and seeds stay comparable across
    # samplers).
    needs_key = not (sampler_cfg.method == "ancestral"
                     and sampler_cfg.temperature == 0.0)
    if needs_key:
        scale_keys = list(jax.random.split(key, len(trainable_indices)))
    else:
        scale_keys = [None] * len(trainable_indices)

    if log_topk > 0:
        top_logits_full = jnp.zeros(
            (tokens_per_frame, log_topk), dtype=jnp.float32)
        top_indices_full = jnp.zeros(
            (tokens_per_frame, log_topk), dtype=jnp.int32)

    for i, scale_idx in enumerate(trainable_indices):
        h_k, w_k = config.scales[scale_idx]
        n_tokens_k = h_k * w_k

        # Build input: [t0_padded, t1_truncated_padded]
        t1_trunc = t1_tokens[:tokens_t1_trunc]
        t0_pad = jnp.pad(t0_tokens, (0, padded_len_t0 - tokens_per_frame))
        t1_pad = jnp.pad(t1_trunc, (0, padded_len_t1 - tokens_t1_trunc))
        tokens_in = jnp.concatenate([t0_pad, t1_pad])

        hidden = forward_teacher_forced(
            model, tokens_in, config,
            scales_t0, padded_len_t0,
            scales_t1, padded_len_t1,
            attn_bias,
            remat=False,   # inference: no backward pass, skip rematerialization
        )

        h_t0 = hidden[:padded_len_t0, :]
        h_t1 = hidden[padded_len_t0:, :]

        # Source hidden states from scale k-1
        if scale_idx == 0:
            src_start = boundaries_t0[0]
            src_end = boundaries_t0[1]
            h_src, w_src = config.scales[0]
            h_source = h_t0[src_start:src_end, :]
        else:
            src_in_t1 = scale_idx - 1
            src_start = boundaries_t1[src_in_t1]
            src_end = boundaries_t1[src_in_t1 + 1]
            h_src, w_src = scales_t1[src_in_t1]
            h_source = h_t1[src_start:src_end, :]

        # Bilinear upsample + position encoding
        h_source_2d = h_source.reshape(h_src, w_src, config.n_embd)
        h_up = jax.image.resize(
            h_source_2d, (h_k, w_k, config.n_embd), method='bilinear')

        rows = jnp.arange(h_k, dtype=jnp.float32) / max(h_k - 1, 1)
        cols = jnp.arange(w_k, dtype=jnp.float32) / max(w_k - 1, 1)
        grid_r, grid_c = jnp.meshgrid(rows, cols, indexing='ij')
        coords = jnp.stack([grid_r, grid_c], axis=-1)
        pos_emb = jax.vmap(jax.vmap(exp_heads.pos_proj))(coords)

        # Expansion (refinement + head) → masked logits → argmax or sample
        h_flat = head_in((h_up + pos_emb).reshape(n_tokens_k, config.n_embd), h_source)
        local_coords = _local_cell_coords(h_k, w_k)
        logits = logits_f32(exp_heads.expand(h_flat, i, local_coords))
        logits = jnp.where(scale_masks[scale_idx][None, :], logits, -1e9)

        if position_mask is not None:
            tgt_start_pm = boundaries[scale_idx]
            tgt_end_pm = boundaries[scale_idx + 1]
            pm_slice = position_mask[tgt_start_pm:tgt_end_pm, :]
            logits = jnp.where(pm_slice, logits, -1e9)

        # Capture pre-temperature, pre-truncation top-K logits & indices.
        # Done *before* top_k/top_p modify logits so the snapshot reflects
        # the model's raw next-token belief, not the sampler's truncated view.
        if log_topk > 0:
            tgt_start = boundaries[scale_idx]
            top_vals_k, top_idx_k = jax.lax.top_k(logits, log_topk)
            top_logits_full = jax.lax.dynamic_update_slice(
                top_logits_full, top_vals_k.astype(jnp.float32),
                (tgt_start, 0))
            top_indices_full = jax.lax.dynamic_update_slice(
                top_indices_full, top_idx_k.astype(jnp.int32),
                (tgt_start, 0))

        # Per-emission sampler dispatch (samplers.sample_scale). logits are
        # already support-masked (scale_masks + optional position_mask). i is a
        # Python int (unrolled loop) so anchor_array[i] is a static slice.
        anchor_i = None if anchor_array is None else anchor_array[i]
        # per_scale_temp per-cell arm: override the per-scale scalar with this
        # scale's (n_tokens_k,) slice of the full-frame temperature schedule,
        # sliced by the SAME boundaries as position_mask above.
        if percell_anchor is not None:
            anchor_i = percell_anchor[boundaries[scale_idx]:boundaries[scale_idx + 1]]
        d_block = (None if data_prior_table is None
                   else data_prior_table[boundaries[scale_idx]:
                                         boundaries[scale_idx + 1], :])
        predicted = sample_scale(logits, scale_keys[i], anchor_i, sampler_cfg,
                                 d_block=d_block)

        tgt_start = boundaries[scale_idx]
        tgt_end = boundaries[scale_idx + 1]
        t1_tokens = t1_tokens.at[tgt_start:tgt_end].set(predicted)

    if log_topk > 0:
        return t1_tokens, top_logits_full, top_indices_full
    return t1_tokens


# =============================================================================
# Generation with a per-step key/value cache (exact, inference only)
# =============================================================================
#
# generate_t1_frame re-runs the whole [t0, t1] sequence once per trainable scale.
# The teacher-forced mask makes that redundant: t0 rows attend to t0 only, and a
# t1 row at scale j attends to t0 and to t1 scales <= j, never to padding. So the
# hidden states of a token block (t0, or one t1 scale) do not change once the
# block's tokens are fixed. The cached path runs each block through the
# transformer once and keeps its per-layer keys (after QK-norm and RoPE) and
# values for the later blocks to attend to. Same weights, same masks, same
# sampler and keys; the outputs differ from generate_t1_frame only by float
# summation order.


def _block_attn_pre(block: NSPBlock, x: jax.Array, coords: jax.Array):
    """The part of NSPBlock.__call__ before attention, for a subset of rows.
    Returns q, k (QK-normed, RoPE applied) and v, each (n, n_heads, d_head)."""
    dtype = x.dtype
    xn = jax.vmap(block.attn_norm)(x.astype(jnp.float32)).astype(dtype)
    qkv = jax.vmap(block.qkv_proj)(xn)
    qkv = qkv.reshape(-1, 3, block.n_heads, block.d_head)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    q = jax.vmap(jax.vmap(block.qk_norm))(q.astype(jnp.float32)).astype(dtype)
    k = jax.vmap(jax.vmap(block.qk_norm))(k.astype(jnp.float32)).astype(dtype)
    q, k = _apply_2d_rope_coords(q, k, coords, block.rope_theta)
    return q.astype(dtype), k.astype(dtype), v.astype(dtype)


def _block_attn_post(block: NSPBlock, r: jax.Array, attn_out: jax.Array):
    """The part of NSPBlock.__call__ after attention (out_proj, residual, FFN)."""
    dtype = r.dtype
    d = block.n_heads * block.d_head
    x = attn_out.reshape(-1, d)
    x = jax.vmap(block.out_proj)(x)
    x = r + x
    r2 = x
    xn = jax.vmap(block.ffn_norm)(x.astype(jnp.float32)).astype(dtype)
    x = jax.vmap(block.down_proj)(
        jax.nn.silu(jax.vmap(block.gate_proj)(xn)) * jax.vmap(block.up_proj)(xn))
    return r2 + x


def _run_token_block(model: NSPModel, tokens: jax.Array, scale_ids: jax.Array,
                     frame_ids: jax.Array, coords: jax.Array, cache: list):
    """Run one token block through every layer, attending to `cache` + itself.

    cache: per layer, a list of (k, v) pairs of the blocks this one may attend to.
    Returns (final hidden states after ln_f, this block's per-layer (k, v))."""
    x = act_dtype(model.embedding, model.embedding(tokens, scale_ids, frame_ids))
    new_kv = []
    for layer, block in enumerate(model.blocks):
        q, k, v = _block_attn_pre(block, x, coords)
        prev = cache[layer]
        k_all = jnp.concatenate([pk for pk, _ in prev] + [k], axis=0)
        v_all = jnp.concatenate([pv for _, pv in prev] + [v], axis=0)
        a = jax.nn.dot_product_attention(q, k_all, v_all, implementation='xla')
        x = _block_attn_post(block, x, a)
        new_kv.append((k, v))
    x = jax.vmap(model.ln_f)(x.astype(jnp.float32)).astype(x.dtype)
    return x, new_kv


def generate_t1_frame_cached(model: NSPModel, exp_heads: ExpansionHeads,
                             config: NSPConfig, t0_tokens: jax.Array,
                             scales_t0: tuple, padded_len_t0: int,
                             scales_t1: tuple, padded_len_t1: int,
                             attn_bias: jax.Array, scale_masks: jax.Array,
                             trainable_indices: list,
                             key: jax.Array,
                             temperature: float = 0.0,
                             top_k: int = 0,
                             top_p: float = 1.0,
                             log_topk: int = 0,
                             position_mask: jax.Array = None,
                             sampler_cfg: SamplerConfig = None,
                             anchor_array: jax.Array = None,
                             data_prior_table: jax.Array = None,
                             percell_anchor: jax.Array = None,
                             return_hidden: bool = False):
    """generate_t1_frame with each token block run through the transformer once.

    Same arguments and returns as generate_t1_frame (attn_bias is accepted for
    signature parity and unused: the cache holds exactly the positions the mask
    allows). return_hidden=True also returns the final hidden states of the real
    t0 tokens and of each t1 scale that was run, for equivalence tests.
    """
    if sampler_cfg is None:
        sampler_cfg = SamplerConfig(
            method="ancestral", temperature=temperature,
            top_k=top_k, top_p=top_p)

    boundaries = config.scale_boundaries
    tokens_per_frame = config.tokens_per_frame

    boundaries_t0 = [0]
    for h, w in scales_t0:
        boundaries_t0.append(boundaries_t0[-1] + h * w)
    boundaries_t1 = [0]
    for h, w in scales_t1:
        boundaries_t1.append(boundaries_t1[-1] + h * w)

    # Per-position inputs, built exactly as forward_teacher_forced builds them,
    # then sliced per block (t1 coordinates live on the truncated-t1 grid).
    scale_ids_t0 = get_scale_ids(scales_t0, padded_len_t0)
    scale_ids_t1 = get_scale_ids(scales_t1, padded_len_t1)
    coords_t0 = build_rope_coords(scales_t0, padded_len_t0)
    coords_t1 = build_rope_coords(scales_t1, padded_len_t1)

    first_trainable_pos = boundaries[trainable_indices[0]]
    t1_tokens = jnp.zeros(tokens_per_frame, dtype=jnp.int32)
    t1_tokens = t1_tokens.at[:first_trainable_pos].set(
        t0_tokens[:first_trainable_pos])

    needs_key = not (sampler_cfg.method == "ancestral"
                     and sampler_cfg.temperature == 0.0)
    if needs_key:
        scale_keys = list(jax.random.split(key, len(trainable_indices)))
    else:
        scale_keys = [None] * len(trainable_indices)

    if log_topk > 0:
        top_logits_full = jnp.zeros(
            (tokens_per_frame, log_topk), dtype=jnp.float32)
        top_indices_full = jnp.zeros(
            (tokens_per_frame, log_topk), dtype=jnp.int32)

    # ---- t0: one pass over its real tokens (padding is never attended to) ----
    n_layer = len(model.blocks)
    n_t0 = tokens_per_frame
    h_t0, kv_t0 = _run_token_block(
        model, t0_tokens[:n_t0], scale_ids_t0[:n_t0],
        jnp.zeros(n_t0, dtype=jnp.int32), coords_t0[:n_t0],
        [[] for _ in range(n_layer)])
    cache = [[kv_t0[layer]] for layer in range(n_layer)]

    h_t1_blocks = {}      # t1 scale index -> final hidden states of that scale
    done_t1 = -1

    def run_t1_through(j_target, t1_tokens, cache, done_t1):
        while done_t1 < j_target:
            j = done_t1 + 1
            a, b = boundaries_t1[j], boundaries_t1[j + 1]
            h_j, kv_j = _run_token_block(
                model, t1_tokens[a:b], scale_ids_t1[a:b],
                jnp.ones(b - a, dtype=jnp.int32), coords_t1[a:b], cache)
            cache = [cache[layer] + [kv_j[layer]] for layer in range(n_layer)]
            h_t1_blocks[j] = h_j
            done_t1 = j
        return cache, done_t1

    for i, scale_idx in enumerate(trainable_indices):
        h_k, w_k = config.scales[scale_idx]
        n_tokens_k = h_k * w_k

        # Source hidden states from scale k-1
        if scale_idx == 0:
            h_src, w_src = config.scales[0]
            h_source = h_t0[boundaries_t0[0]:boundaries_t0[1], :]
        else:
            src_in_t1 = scale_idx - 1
            cache, done_t1 = run_t1_through(src_in_t1, t1_tokens, cache, done_t1)
            h_src, w_src = scales_t1[src_in_t1]
            h_source = h_t1_blocks[src_in_t1]

        # ---- identical to generate_t1_frame from here ----
        h_source_2d = h_source.reshape(h_src, w_src, config.n_embd)
        h_up = jax.image.resize(
            h_source_2d, (h_k, w_k, config.n_embd), method='bilinear')

        rows = jnp.arange(h_k, dtype=jnp.float32) / max(h_k - 1, 1)
        cols = jnp.arange(w_k, dtype=jnp.float32) / max(w_k - 1, 1)
        grid_r, grid_c = jnp.meshgrid(rows, cols, indexing='ij')
        coords = jnp.stack([grid_r, grid_c], axis=-1)
        pos_emb = jax.vmap(jax.vmap(exp_heads.pos_proj))(coords)

        h_flat = head_in((h_up + pos_emb).reshape(n_tokens_k, config.n_embd), h_source)
        local_coords = _local_cell_coords(h_k, w_k)
        logits = logits_f32(exp_heads.expand(h_flat, i, local_coords))
        logits = jnp.where(scale_masks[scale_idx][None, :], logits, -1e9)

        if position_mask is not None:
            tgt_start_pm = boundaries[scale_idx]
            tgt_end_pm = boundaries[scale_idx + 1]
            pm_slice = position_mask[tgt_start_pm:tgt_end_pm, :]
            logits = jnp.where(pm_slice, logits, -1e9)

        if log_topk > 0:
            tgt_start = boundaries[scale_idx]
            top_vals_k, top_idx_k = jax.lax.top_k(logits, log_topk)
            top_logits_full = jax.lax.dynamic_update_slice(
                top_logits_full, top_vals_k.astype(jnp.float32),
                (tgt_start, 0))
            top_indices_full = jax.lax.dynamic_update_slice(
                top_indices_full, top_idx_k.astype(jnp.int32),
                (tgt_start, 0))

        anchor_i = None if anchor_array is None else anchor_array[i]
        if percell_anchor is not None:
            anchor_i = percell_anchor[boundaries[scale_idx]:boundaries[scale_idx + 1]]
        d_block = (None if data_prior_table is None
                   else data_prior_table[boundaries[scale_idx]:
                                         boundaries[scale_idx + 1], :])
        predicted = sample_scale(logits, scale_keys[i], anchor_i, sampler_cfg,
                                 d_block=d_block)

        tgt_start = boundaries[scale_idx]
        tgt_end = boundaries[scale_idx + 1]
        t1_tokens = t1_tokens.at[tgt_start:tgt_end].set(predicted)

    if return_hidden:
        return t1_tokens, h_t0, h_t1_blocks
    if log_topk > 0:
        return t1_tokens, top_logits_full, top_indices_full
    return t1_tokens


# =============================================================================
# Factory
# =============================================================================


def fsq_codebook(levels) -> np.ndarray:
    """(prod(levels), len(levels)) FSQ code vectors in [-1, 1], index order of
    gust3tok.quantizers.FSQCore.indices_to_codes. Stands in for GUST's frozen VQ
    codebook: the same vector for an id at every scale."""
    lv = np.asarray(levels, np.int64)
    basis = np.concatenate(([1], np.cumprod(lv[:-1])))
    idx = np.arange(int(np.prod(lv)))
    nc = (idx[:, None] // basis[None, :]) % lv[None, :]
    half = (lv // 2).astype(np.float32)
    return ((nc.astype(np.float32) - half) / half).astype(np.float32)


def create_nsp_model(layout: dict, config: NSPConfig, key: jax.Array,
                     fsq_levels=(7, 5, 5, 5, 5)
                     ) -> tuple[NSPModel, ExpansionHeads]:
    """Create NSP model + expansion heads from a gust3 token layout.json.

    GUST-3 port: GUST read square scales, the VQ codebook and the compact
    vocabulary from its tokenized .npz. Here the scales are the rectangular
    ladder in layout.json, the vocabulary is every FSQ id (no compact
    remapping), and the frozen codebook is the FSQ code vectors.
    Everything downstream is unchanged.
    """
    codebook = jnp.array(fsq_codebook(fsq_levels))
    assert codebook.shape[0] == int(layout["code_sizes"][0]), "FSQ levels do not match layout"

    config.scales = tuple((int(h), int(w)) for h, w in layout["ladder"])
    config.effective_vocab_size = int(codebook.shape[0])
    config.codebook_dim = int(codebook.shape[1])
    config.tokens_per_frame = int(layout["positions"])
    assert config.tokens_per_frame == sum(h * w for h, w in config.scales)
    config.first_trainable_scale = 0

    if config.rope_theta is None:
        config.rope_theta = float(max(max(h, w) for h, w in config.scales))

    k1, k2 = jax.random.split(key)
    model = NSPModel(config, codebook, key=k1)
    exp_heads = ExpansionHeads(config, key=k2)

    print(f"NSPModel: {model.get_num_params()/1e6:.2f}M parameters")
    print(f"ExpansionHeads: {exp_heads.get_num_params()/1e6:.2f}M parameters")
    print(f"Scales: {config.scales}")
    print(f"Tokens/frame: {config.tokens_per_frame}, "
          f"padded: {config.padded_seq_len}")
    print(f"Vocab: {config.effective_vocab_size}")
    print(f"RoPE theta: {config.rope_theta}, "
          f"refine layers: {config.n_refine_layers}")

    return model, exp_heads
