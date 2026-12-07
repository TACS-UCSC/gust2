"""Teacher-forced next-scale prediction (NSP) training on gust3 single-id tokens.

Port of GUST's train_nsp.py (~/gust2, HEAD 4550f57). The dataloader, mixed
precision, loss (per-position support mask, 10% same-position substitution
noise, per-scale CE weighted 1/log(n_k+1)), train step and checkpoint format are
copied verbatim. What changed, all in main():
  * data: ids_fsq.npy + frames.npy + layout.json from gust3tok.extract; pairs
    are consecutive 6-hourly frames, train split only (explicit frame bounds);
  * the per-position mask and substitution pool are built from those train ids
    (GUST: --train_tokens_path, the same thing), and scale_masks are the union
    of the per-position mask over each scale (GUST: from the tokenizer npz);
  * validation teacher-forced CE (GUST's eval_single_step, OOD targets
    excluded) every epoch on 1,024 evenly spaced val pairs, and on all val
    pairs at the end, logged to W&B;
  * schedule (user's call, 2026-11-19: "scale until CE stops dropping"):
    constant LR after warmup until val CE improves by less than 0.1% per
    epoch over 3 epochs, then a cosine cooldown to 1% over 20% of the steps
    done (at least 2 epochs) and stop. --schedule cosine is GUST's;
  * step-based log line in log_main.jsonl, and the config written as JSON.

Usage:
    python -m gust3ar.train --tokens $G/tokens/v9_fsq4375_pass010 \
        --n_layer 7 --n_head 12 --n_embd 768 --batch_size 64 \
        --checkpoint_dir $G/ar/<run>
"""

import argparse
import json
import math
import os
import time

import jax
# Required for vmap+random under explicit-axis meshes in JAX >= 0.5.
jax.config.update("jax_threefry_partitionable", False)
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import optax
import equinox as eqx
import numpy as np

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not installed.")

from .nsp_model import (
    NSPConfig, NSPModel, ExpansionHeads,
    create_nsp_model, forward_teacher_forced,
    build_teacher_forced_mask, build_rope_coords,
    _local_cell_coords, head_in, logits_f32,
)
from .tf_eval import make_predict_and_loss


# =============================================================================
# CLI
# =============================================================================


def parse_args():
    parser = argparse.ArgumentParser(description="Train NSP (teacher-forced) on gust3 tokens")
    # Data
    parser.add_argument("--tokens", type=str, required=True,
                        help="Token root with train/ and val/ (ids_fsq.npy, frames.npy, layout.json)")
    parser.add_argument("--fsq_levels", type=str, default="7,5,5,5,5")
    parser.add_argument("--step_hours", type=int, default=6)
    parser.add_argument("--train_lo", type=int, default=12, help="first train frame (hours since 1959)")
    parser.add_argument("--train_hi", type=int, default=508440, help="end of train frames (exclusive)")
    parser.add_argument("--val_pairs", type=int, default=1024,
                        help="val pairs for the per-epoch CE, evenly spaced over the val split (0: all)")
    # Model
    parser.add_argument("--n_layer", type=int, default=6)
    parser.add_argument("--n_head", type=int, default=8)
    parser.add_argument("--n_embd", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--rope_theta", type=float, default=None,
                        help="RoPE base (default: auto = finest grid side)")
    parser.add_argument("--n_refine_layers", type=int, default=2,
                        help="Within-scale refinement blocks in ExpansionHeads")
    # Training
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200,
                        help="cosine: schedule length. plateau: safety cap on epochs")
    parser.add_argument("--max_steps", type=int, default=0,
                        help="stop after this many steps (timing runs); schedule still uses --epochs")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--schedule", type=str, default="cosine", choices=["plateau", "cosine"],
                        help="plateau: constant LR after warmup until val CE stops dropping, "
                             "then a cosine cooldown to 1%% and stop. cosine: GUST's fixed "
                             "warmup-cosine over --epochs.")
    parser.add_argument("--plateau_window", type=int, default=3,
                        help="epochs over which val CE improvement is measured")
    parser.add_argument("--plateau_tol", type=float, default=0.001,
                        help="plateau when val CE improves by less than this fraction per epoch, "
                             "averaged over --plateau_window epochs")
    parser.add_argument("--cooldown_frac", type=float, default=0.2,
                        help="cooldown length as a fraction of the steps done at plateau")
    parser.add_argument("--min_cooldown_epochs", type=float, default=2.0)
    parser.add_argument("--warmup_steps", type=int, default=None,
                        help="Warmup steps (default: min(1000, total//10))")
    parser.add_argument("--substitution_rate", type=float, default=0.1)
    parser.add_argument("--loss_mask", type=str, default="per_token",
                        choices=["none", "per_scale", "per_token"])
    # Checkpointing
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    # Wandb
    parser.add_argument("--wandb_project", type=str, default="gust3-nsp")
    parser.add_argument("--wandb_name", type=str, default=None)
    parser.add_argument("--wandb_id", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--wandb_tags", type=str, default="")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--val_batch", type=int, default=32,
                        help="val pairs per call (replicated on every GPU, float32)")
    parser.add_argument("--mem_probe", action="store_true",
                        help="compile one train step at --batch_size, print XLA's memory analysis, exit")
    return parser.parse_args()


# =============================================================================
# Paired dataloader
# =============================================================================


def create_paired_dataloader(data, batch_size, sharding=None,
                             shuffle=True, seed=0):
    """Yield batches of (B, 2 * tokens_per_frame) by pairing consecutive frames.

    Args:
        data: (N, tokens_per_frame) array of token indices
        batch_size: batch size
        sharding: optional NamedSharding for SPMD
        shuffle: whether to shuffle frame pairs
        seed: random seed for shuffling
    """
    # GUST-3: pairs are given explicitly (row i -> row i+1 only where the
    # frames are 6 h apart), so `pairs` replaces np.arange(len(data) - 1).
    data, pairs = data
    indices = np.array(pairs)
    n_pairs = len(indices)

    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    for i in range(0, n_pairs - batch_size + 1, batch_size):
        batch_idx = indices[i:i + batch_size]
        t0 = data[batch_idx]
        t1 = data[batch_idx + 1]
        batch = jnp.array(np.concatenate([t0, t1], axis=1))
        if sharding is not None:
            batch = jax.device_put(batch, sharding)
        yield batch


# =============================================================================
# Mixed precision
# =============================================================================


def _cast_to_half(x):
    """Cast float arrays to bfloat16. Master weights stay f32 outside."""
    def cast(a):
        if eqx.is_array(a) and jnp.issubdtype(a.dtype, jnp.floating):
            return a.astype(jnp.bfloat16)
        return a
    return jax.tree.map(cast, x)


# =============================================================================
# Loss function
# =============================================================================


def make_compute_loss(config, scales_t0, padded_len_t0,
                      scales_t1, padded_len_t1,
                      attn_bias, scale_weights, trainable_indices,
                      scale_masks,
                      position_mask=None,
                      legal_indices=None,
                      per_pos_count=None,
                      substitution_rate=0.0,
                      loss_mask_mode="per_scale"):
    """Build the loss function capturing static config.

    loss_mask_mode selects the support mask applied to the logits:
    'per_token' slices a (tokens_per_frame, effective_vocab) per-position
    mask per scale inside the loop — this calibrates training under the
    same constraint enforced at rollout (rollout_nsp.py + per-position
    masking). 'per_scale' uses the tokenizer scale_masks. 'none' leaves
    the logits unmasked (mask-ablation arm).

    When substitution_rate > 0 and legal_indices/per_pos_count are
    provided, each input token is independently replaced (with that
    Bernoulli rate) by a uniformly-drawn legal token at the same
    position. Applied to t0 (all 5 scales) and t1-truncated (4 scales)
    independently; supervision target is unchanged. Replaces the prior
    zero-token context dropout.

    Returns: (model, exp_heads, batch_tokens, key) -> (loss, metrics)
    """
    tokens_per_frame = config.tokens_per_frame

    # Boundaries for t0 (full frame)
    boundaries_t0 = [0]
    for h, w in scales_t0:
        boundaries_t0.append(boundaries_t0[-1] + h * w)

    # Boundaries for t1 (truncated — last scale excluded from input)
    boundaries_t1 = [0]
    for h, w in scales_t1:
        boundaries_t1.append(boundaries_t1[-1] + h * w)

    # Boundaries for full frame (for target extraction)
    boundaries_full = config.scale_boundaries

    # Total tokens in truncated t1
    tokens_t1_trunc = sum(h * w for h, w in scales_t1)

    if loss_mask_mode not in ("none", "per_scale", "per_token"):
        raise ValueError(f"Unresolved loss_mask_mode: {loss_mask_mode!r}")
    if loss_mask_mode == "per_token" and position_mask is None:
        raise ValueError(
            "loss_mask_mode='per_token' requires a position_mask.")
    use_substitution = (substitution_rate > 0.0
                        and legal_indices is not None
                        and per_pos_count is not None)

    if use_substitution:
        # Precompute float32 view + t1-truncated slices once per
        # closure build so the inner vmap below uses replicated
        # closure constants without re-casting on every call.
        legal_indices_f = legal_indices.astype(jnp.float32)
        legal_indices_t1_f = legal_indices_f[:tokens_t1_trunc]
        per_pos_count_t0 = per_pos_count
        per_pos_count_t1 = per_pos_count[:tokens_t1_trunc]
        max_per_pos = legal_indices.shape[1]

    def compute_loss(model, exp_heads, batch_tokens, key):
        B = batch_tokens.shape[0]

        # Split into t0 and t1 (full, for targets)
        t0_full = batch_tokens[:, :tokens_per_frame]
        t1_full = batch_tokens[:, tokens_per_frame:]

        # Build truncated t1 input (exclude last scale)
        t1_trunc = t1_full[:, :tokens_t1_trunc]

        # Pad to 128-multiples
        t0_pad = jnp.pad(t0_full,
                         ((0, 0), (0, padded_len_t0 - tokens_per_frame)))
        t1_pad = jnp.pad(t1_trunc,
                         ((0, 0), (0, padded_len_t1 - tokens_t1_trunc)))
        tokens_in = jnp.concatenate([t0_pad, t1_pad], axis=1)

        # Apply same-position substitution at batch level (outside the
        # main per-sample vmap). The replacement is computed via a
        # one-hot * legal_indices einsum rather than fancy indexing,
        # because under vmap+SPMD a batched gather can't have its
        # output sharding inferred (JAX raises ShardingTypeError).
        # The codebase already uses this idiom for codebook lookups
        # (see CLAUDE.md: "One-hot matmul for codebook lookups —
        # avoids fancy indexing for sharding safety").
        if use_substitution:
            k_b0, k_r0, k_b1, k_r1 = jax.random.split(key, 4)
            # Random ops in Explicit-mesh mode produce replicated outputs
            # by default. We need to constrain the random results to be
            # batch-sharded so they can be combined with tokens_in
            # (which is batch-sharded) via where/select.
            batch_spec = P('batch', None)
            # t0 portion (all 5 scales of the t0 input).
            sub0_b = jax.random.bernoulli(
                k_b0, substitution_rate,
                shape=(B, tokens_per_frame))
            sub0_b = jax.sharding.reshard(sub0_b, batch_spec)
            idx0_b = jax.random.randint(
                k_r0, (B, tokens_per_frame), 0, per_pos_count_t0)
            idx0_b = jax.sharding.reshard(idx0_b, batch_spec)
            one_hot0 = jax.nn.one_hot(
                idx0_b, max_per_pos, dtype=jnp.float32)
            # rep0_b[b, p] = legal_indices_f[p, idx0_b[b, p]] via batched
            # einsum (one-hot * legal_indices), contraction over k.
            # Output inherits batch sharding from one_hot0.
            rep0_b = jnp.einsum(
                'pk,bpk->bp', legal_indices_f, one_hot0
            ).astype(jnp.int32)
            # t1-truncated portion (4 scales: 1, 2, 4, 8).
            sub1_b = jax.random.bernoulli(
                k_b1, substitution_rate,
                shape=(B, tokens_t1_trunc))
            sub1_b = jax.sharding.reshard(sub1_b, batch_spec)
            idx1_b = jax.random.randint(
                k_r1, (B, tokens_t1_trunc), 0, per_pos_count_t1)
            idx1_b = jax.sharding.reshard(idx1_b, batch_spec)
            one_hot1 = jax.nn.one_hot(
                idx1_b, max_per_pos, dtype=jnp.float32)
            rep1_b = jnp.einsum(
                'pk,bpk->bp', legal_indices_t1_f, one_hot1
            ).astype(jnp.int32)
            # Apply substitutions to tokens_in.
            t0_in = tokens_in[:, :tokens_per_frame]
            t0_new = jnp.where(sub0_b, rep0_b, t0_in)
            tokens_in = tokens_in.at[:, :tokens_per_frame].set(t0_new)
            t1_in = jax.lax.dynamic_slice(
                tokens_in, (0, padded_len_t0), (B, tokens_t1_trunc))
            t1_new = jnp.where(sub1_b, rep1_b, t1_in)
            tokens_in = jax.lax.dynamic_update_slice(
                tokens_in, t1_new, (0, padded_len_t0))

        # Forward pass via vmap.
        def per_sample_forward(t):
            return forward_teacher_forced(
                model, t, config,
                scales_t0, padded_len_t0,
                scales_t1, padded_len_t1,
                attn_bias,
            )

        hidden = jax.vmap(per_sample_forward, axis_name='batch')(tokens_in)
        # hidden: (B, L0+L1, n_embd)

        h_t0 = hidden[:, :padded_len_t0, :]
        h_t1 = hidden[:, padded_len_t0:, :]

        total_loss = jnp.float32(0.0)
        per_scale_losses = []
        per_scale_accs = []

        for i, scale_idx in enumerate(trainable_indices):
            h_k, w_k = config.scales[scale_idx]
            n_tokens_k = h_k * w_k

            # Source hidden states: scale k-1
            if scale_idx == 0:
                # Scale 0: source from t0's scale 0
                src_start = boundaries_t0[0]
                src_end = boundaries_t0[1]
                h_src, w_src = config.scales[0]
                h_source = h_t0[:, src_start:src_end, :]
            else:
                # Source: scale k-1 from t1 portion
                src_scale_in_t1 = scale_idx - 1
                src_start = boundaries_t1[src_scale_in_t1]
                src_end = boundaries_t1[src_scale_in_t1 + 1]
                h_src, w_src = scales_t1[src_scale_in_t1]
                h_source = h_t1[:, src_start:src_end, :]

            h_source_2d = h_source.reshape(B, h_src, w_src, config.n_embd)

            # Bilinear upsample to target resolution
            h_upsampled = jax.vmap(
                lambda x: jax.image.resize(
                    x, (h_k, w_k, config.n_embd), method='bilinear')
            )(h_source_2d)  # (B, h_k, w_k, n_embd)

            # Target position encoding
            rows = jnp.arange(h_k, dtype=jnp.float32) / max(h_k - 1, 1)
            cols = jnp.arange(w_k, dtype=jnp.float32) / max(w_k - 1, 1)
            grid_r, grid_c = jnp.meshgrid(rows, cols, indexing='ij')
            coords = jnp.stack([grid_r, grid_c], axis=-1)  # (h_k, w_k, 2)

            pos_emb = jax.vmap(jax.vmap(exp_heads.pos_proj))(coords)
            h_positioned = h_upsampled + pos_emb[None]  # (B, h_k, w_k, n_embd)

            # Apply expansion (refinement + head) → logits
            h_flat = head_in(h_positioned.reshape(B, n_tokens_k, config.n_embd), h_source)
            local_coords = _local_cell_coords(h_k, w_k)
            logits = jax.vmap(
                lambda hh, idx=i, lc=local_coords: exp_heads.expand(hh, idx, lc)
            )(h_flat)
            logits = logits_f32(logits)
            # (B, n_tokens_k, effective_vocab)

            # Mask invalid tokens to -1e9 per loss_mask_mode. The
            # per-token mask is a strict subset of scale_masks so
            # AND-ing is unnecessary; 'none' leaves logits unmasked.
            tgt_start = boundaries_full[scale_idx]
            tgt_end = boundaries_full[scale_idx + 1]
            if loss_mask_mode == "per_token":
                pm_slice = position_mask[tgt_start:tgt_end, :]
                logits = jnp.where(pm_slice[None, :, :], logits, -1e9)
            elif loss_mask_mode == "per_scale":
                mask_k = scale_masks[scale_idx]  # (effective_vocab,) bool
                logits = jnp.where(mask_k[None, None, :], logits, -1e9)

            # Targets from full t1 (compact indices, no offset needed)
            # tgt_start / tgt_end already computed above for masking.
            targets = t1_full[:, tgt_start:tgt_end]

            # Cross-entropy
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            target_log_probs = jnp.take_along_axis(
                log_probs, targets[:, :, None], axis=-1
            ).squeeze(-1)
            raw_loss = -jnp.mean(target_log_probs)
            weighted_loss = raw_loss * scale_weights[scale_idx]

            total_loss = total_loss + weighted_loss

            preds = jnp.argmax(logits, axis=-1)
            accuracy = jnp.mean(preds == targets)

            per_scale_losses.append(raw_loss)
            per_scale_accs.append(accuracy)

        metrics = jnp.stack(per_scale_losses + per_scale_accs)
        return total_loss, metrics

    return compute_loss


# =============================================================================
# Train step
# =============================================================================


def make_train_step(compute_loss_fn):
    """Build compiled train step.

    Returns: step(model, exp_heads, opt_state, batch, optimizer, key)
             -> (model, exp_heads, opt_state, loss, metrics)
    """

    @eqx.filter_jit
    def step(model, exp_heads, opt_state, batch_tokens, optimizer, key):
        # Mixed precision: cast to bf16 inside grad boundary
        @eqx.filter_value_and_grad(has_aux=True)
        def loss_and_grad(model_eh):
            m, eh = model_eh
            m_bf16 = _cast_to_half(m)
            eh_bf16 = _cast_to_half(eh)
            return compute_loss_fn(m_bf16, eh_bf16, batch_tokens, key)

        (loss, metrics), grads = loss_and_grad((model, exp_heads))

        params = eqx.filter((model, exp_heads), eqx.is_inexact_array)

        # Replace None grads with zeros
        safe_grads = jax.tree.map(
            lambda g, p: jnp.zeros_like(p) if (g is None and p is not None) else g,
            grads, params, is_leaf=lambda x: x is None,
        )

        updates, opt_state = optimizer.update(safe_grads, opt_state, params)

        # Preserve None structure
        updates = jax.tree.map(
            lambda g, u: None if g is None else u,
            grads, updates, is_leaf=lambda x: x is None,
        )

        model_updates, exp_updates = updates
        model = eqx.apply_updates(model, model_updates)
        exp_heads = eqx.apply_updates(exp_heads, exp_updates)
        return model, exp_heads, opt_state, loss, metrics

    return step


# =============================================================================
# Checkpointing
# =============================================================================


def save_checkpoint(model, exp_heads, opt_state, epoch, global_step,
                    checkpoint_dir, arch_config=None):
    os.makedirs(checkpoint_dir, exist_ok=True)

    eqx.tree_serialise_leaves(
        os.path.join(checkpoint_dir, "model.eqx"), model)
    eqx.tree_serialise_leaves(
        os.path.join(checkpoint_dir, "exp_heads.eqx"), exp_heads)
    eqx.tree_serialise_leaves(
        os.path.join(checkpoint_dir, "opt_state.eqx"), opt_state)

    state = {"epoch": epoch, "global_step": global_step}
    if arch_config is not None:
        state["arch_config"] = arch_config
    with open(os.path.join(checkpoint_dir, "training_state.json"), "w") as f:
        json.dump(state, f)

    print(f"Saved checkpoint (epoch {epoch}) to {checkpoint_dir}")


# =============================================================================
# Data (GUST-3)
# =============================================================================


def load_split(root, split, lo=None, hi=None):
    d = os.path.join(root, split)
    ids = np.load(os.path.join(d, "ids_fsq.npy"))
    frames = np.load(os.path.join(d, "frames.npy"))
    layout = json.load(open(os.path.join(d, "layout.json")))
    keep = np.ones(len(frames), bool)
    if lo is not None:
        keep &= frames >= lo
    if hi is not None:
        keep &= frames < hi
    return ids[keep].astype(np.int32), frames[keep], layout


def consecutive_pairs(frames, step_hours):
    """Rows i with frames[i+1] - frames[i] == step_hours."""
    return np.flatnonzero(np.diff(frames) == step_hours)


def position_support(ids, V):
    """(P, V) bool: ids seen at each position. Same matrix as GUST's M."""
    F_t, P_t = ids.shape
    M = np.zeros((P_t, V), dtype=bool)
    flat_p = np.broadcast_to(np.arange(P_t), (F_t, P_t)).ravel()
    M[flat_p, ids.ravel().astype(np.int64)] = True
    return M


def make_val_ce(config, scales_t0, padded_len_t0, scales_t1, padded_len_t1,
                attn_bias, scale_masks, trainable_indices, batch_sharding):
    """Batched GUST single-step CE (greedy predictions, OOD-excluded CE)."""
    one = make_predict_and_loss(config, scales_t0, padded_len_t0,
                                scales_t1, padded_len_t1, attn_bias,
                                scale_masks, trainable_indices)

    @eqx.filter_jit
    def batch_fn(model, exp_heads, t0, t1):
        key = jax.random.PRNGKey(0)
        out = jax.vmap(lambda a, b: one(model, exp_heads, a, b, key))(t0, t1)
        pred, ce, sce, ood, ent = out
        acc = jnp.mean(pred == t1, axis=0)
        return ce, sce, ood, ent, acc

    def run(model, exp_heads, data, pairs, bs):
        # float32, as GUST's eval_single_step (training is mixed precision).
        m = eqx.nn.inference_mode(model)
        eh = eqx.nn.inference_mode(exp_heads)
        rows = []
        n = (len(pairs) // bs) * bs
        for i in range(0, n, bs):
            idx = pairs[i:i + bs]
            t0 = jax.device_put(jnp.asarray(data[idx]), batch_sharding)
            t1 = jax.device_put(jnp.asarray(data[idx + 1]), batch_sharding)
            ce, sce, ood, ent, acc = batch_fn(m, eh, t0, t1)
            rows.append((np.asarray(ce), np.asarray(sce), np.asarray(ood), np.asarray(ent)))
        ce = np.concatenate([r[0] for r in rows])
        sce = np.concatenate([r[1] for r in rows])
        ood = np.concatenate([r[2] for r in rows])
        ent = np.concatenate([r[3] for r in rows])
        n_k = np.array([h * w for h, w in config.scales], np.float64)
        ce_scale = sce.mean(0)
        return {"ce": float(ce.mean()), "ce_scale": ce_scale.tolist(),
                "ce_per_token": float((ce_scale * n_k).sum() / n_k.sum()),
                "ood_scale": ood.mean(0).tolist(), "entropy_scale": ent.mean(0).tolist(),
                "n_pairs": int(len(ce))}

    return run


# =============================================================================
# Main
# =============================================================================


def main():
    args = parse_args()
    key = jax.random.PRNGKey(args.seed)

    num_devices = jax.device_count()
    mesh = jax.make_mesh((num_devices,), ("batch",))
    jax.sharding.set_mesh(mesh)
    print(f"Using {num_devices} device(s)")

    if args.batch_size % num_devices != 0:
        raise ValueError(
            f"Batch size ({args.batch_size}) must be divisible by "
            f"number of devices ({num_devices})")

    print(f"Loading tokens from {args.tokens}...")
    indices, frames, layout = load_split(args.tokens, "train", args.train_lo, args.train_hi)
    val_ids, val_frames, val_layout = load_split(args.tokens, "val")
    assert val_layout["ladder"] == layout["ladder"]
    pairs = consecutive_pairs(frames, args.step_hours)
    val_pairs = consecutive_pairs(val_frames, args.step_hours)
    fsq_levels = tuple(int(x) for x in args.fsq_levels.split(","))
    V = int(layout["code_sizes"][0])
    tokens_per_frame = int(layout["positions"])
    print(f"Train: {len(indices)} frames ({frames[0]}..{frames[-1]}), {len(pairs)} pairs; "
          f"val: {len(val_ids)} frames, {len(val_pairs)} pairs; {tokens_per_frame} tokens/frame")

    # Per-position mask and substitution pool from train ids (GUST: --train_tokens_path).
    M = position_support(indices, V)
    per_pos_count = M.sum(axis=1).astype(np.int32)
    if per_pos_count.min() < 1:
        raise SystemExit("Position mask has positions with zero allowed tokens.")
    max_per_pos = int(per_pos_count.max())
    legal_indices = np.zeros((tokens_per_frame, max_per_pos), dtype=np.int32)
    for p in range(tokens_per_frame):
        tokens_p = np.flatnonzero(M[p])
        legal_indices[p, :tokens_p.size] = tokens_p
    print(f"  Built position mask: per-pos vocab min/med/max = "
          f"{per_pos_count.min()}/{int(np.median(per_pos_count))}/{per_pos_count.max()}")
    position_mask_jnp = jnp.array(M)
    legal_indices_jnp = jnp.array(legal_indices)
    per_pos_count_jnp = jnp.array(per_pos_count)

    config = NSPConfig(
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        rope_theta=args.rope_theta,
        n_refine_layers=args.n_refine_layers,
    )

    key, model_key = jax.random.split(key)
    model, exp_heads = create_nsp_model(layout, config, model_key, fsq_levels=fsq_levels)

    off = config.scale_boundaries
    scale_masks = jnp.array(np.stack([M[off[k]:off[k + 1]].any(0) for k in range(config.n_scales)]))
    print(f"  scale_masks: codes allowed per scale {np.asarray(scale_masks.sum(1)).tolist()}")

    trainable_indices = config.trainable_scale_indices
    print(f"Trainable scales: {[config.scales[i] for i in trainable_indices]}")

    loss_mask_mode = args.loss_mask
    arch_config = {
        "n_layer": config.n_layer,
        "n_head": config.n_head,
        "n_embd": config.n_embd,
        "scales": [list(s) for s in config.scales],
        "tokens_per_frame": config.tokens_per_frame,
        "effective_vocab_size": config.effective_vocab_size,
        "codebook_dim": config.codebook_dim,
        "first_trainable_scale": config.first_trainable_scale,
        "rope_theta": config.rope_theta,
        "n_refine_layers": config.n_refine_layers,
        "loss_mask": loss_mask_mode,
        "fsq_levels": list(fsq_levels),
        "tokenizer_checkpoint": layout.get("checkpoint"),
    }
    n_params = model.get_num_params() + exp_heads.get_num_params()
    arch_config["n_params"] = int(n_params)

    scales_t0 = config.scales              # all scales
    scales_t1 = config.scales[:-1]         # last scale excluded from input

    tokens_t0 = sum(h * w for h, w in scales_t0)
    tokens_t1 = sum(h * w for h, w in scales_t1)

    padded_len_t0 = ((tokens_t0 + 127) // 128) * 128
    padded_len_t1 = ((tokens_t1 + 127) // 128) * 128

    print(f"\nSequence layout:")
    print(f"  t0: {tokens_t0} tokens -> padded {padded_len_t0}")
    print(f"  t1 (truncated): {tokens_t1} tokens -> padded {padded_len_t1}")
    print(f"  Total: {padded_len_t0 + padded_len_t1}")

    attn_bias = build_teacher_forced_mask(
        scales_t0, padded_len_t0, scales_t1, padded_len_t1)

    token_counts = [config.scales[i][0] * config.scales[i][1]
                    for i in trainable_indices]
    raw_weights = [1.0 / math.log(c + 1.0) for c in token_counts]
    mean_w = sum(raw_weights) / len(raw_weights)
    scale_weights = {idx: w / mean_w
                     for idx, w in zip(trainable_indices, raw_weights)}
    for idx, w in scale_weights.items():
        h, w_s = config.scales[idx]
        print(f"  Scale {h}x{w_s} ({h*w_s} tokens): loss weight = {w:.3f}")

    compute_loss_fn = make_compute_loss(
        config, scales_t0, padded_len_t0,
        scales_t1, padded_len_t1,
        attn_bias, scale_weights, trainable_indices,
        scale_masks,
        position_mask=position_mask_jnp,
        legal_indices=legal_indices_jnp,
        per_pos_count=per_pos_count_jnp,
        substitution_rate=args.substitution_rate,
        loss_mask_mode=loss_mask_mode,
    )
    train_step = make_train_step(compute_loss_fn)

    n_pairs = len(pairs)
    steps_per_epoch = n_pairs // args.batch_size
    total_steps = steps_per_epoch * args.epochs

    warmup_steps = args.warmup_steps
    if warmup_steps is None:
        warmup_steps = min(1000, total_steps // 10)

    # LR is set from the host every step (inject_hyperparams), so the plateau
    # schedule can decide its cooldown at run time. With --schedule cosine the
    # host value is GUST's warmup_cosine_decay_schedule, unchanged.
    cosine = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=args.lr, warmup_steps=warmup_steps,
        decay_steps=total_steps, end_value=args.lr * 0.01)
    sched = {"phase": "warmup", "cooldown_start": None, "cooldown_steps": None,
             "val_history": []}

    def lr_at(step):
        if args.schedule == "cosine":
            return float(cosine(step))
        if step < warmup_steps:
            return args.lr * step / warmup_steps
        if sched["cooldown_start"] is None:
            return args.lr
        t = min((step - sched["cooldown_start"]) / sched["cooldown_steps"], 1.0)
        lo = args.lr * 0.01
        return lo + 0.5 * (args.lr - lo) * (1 + math.cos(math.pi * t))

    print(f"\nLR schedule: {args.schedule}, {warmup_steps} warmup steps, peak {args.lr}")

    optimizer = optax.chain(
        optax.clip_by_global_norm(args.grad_clip),
        optax.inject_hyperparams(optax.adamw)(learning_rate=args.lr,
                                              weight_decay=args.weight_decay),
    )

    params = eqx.filter((model, exp_heads), eqx.is_inexact_array)
    opt_state = optimizer.init(params)
    replicated = NamedSharding(mesh, P())

    def set_lr(opt_state, lr):
        opt_state[1].hyperparams["learning_rate"] = jax.device_put(
            jnp.asarray(lr, jnp.float32), replicated)
        return opt_state

    # Resume
    start_epoch = 0
    global_step = 0
    state_file = os.path.join(args.checkpoint_dir, "training_state.json")
    if args.resume and os.path.exists(state_file):
        with open(state_file) as f:
            training_state = json.load(f)
        saved_arch = training_state.get("arch_config")
        if saved_arch is not None:
            mismatches = [f"  {k}: checkpoint={saved_arch.get(k)}, current={v}"
                          for k, v in arch_config.items()
                          if saved_arch.get(k) is not None and saved_arch.get(k) != v]
            if mismatches:
                raise ValueError("Cannot resume: architecture mismatch:\n" + "\n".join(mismatches))
        start_epoch = training_state["epoch"]
        global_step = training_state["global_step"]
        sched.update(training_state.get("sched", {}))
        model = eqx.tree_deserialise_leaves(
            os.path.join(args.checkpoint_dir, "model.eqx"), model)
        exp_heads = eqx.tree_deserialise_leaves(
            os.path.join(args.checkpoint_dir, "exp_heads.eqx"), exp_heads)
        opt_state = eqx.tree_deserialise_leaves(
            os.path.join(args.checkpoint_dir, "opt_state.eqx"), opt_state)
        model = jax.device_put(model, replicated)
        exp_heads = jax.device_put(exp_heads, replicated)
        opt_state = jax.device_put(opt_state, replicated)
        print(f"Resumed from epoch {start_epoch}, global step {global_step}, phase {sched['phase']}")

    all_config = {**vars(args), **arch_config, "steps_per_epoch": steps_per_epoch,
                  "warmup_steps": warmup_steps,
                  "n_train_pairs": int(n_pairs), "n_val_pairs": int(len(val_pairs))}
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    with open(os.path.join(args.checkpoint_dir, "config.json"), "w") as f:
        json.dump(all_config, f, indent=1)

    use_wandb = WANDB_AVAILABLE and not args.no_wandb
    if use_wandb:
        id_file = os.path.join(args.checkpoint_dir, "wandb_id.txt")
        wid = args.wandb_id
        if wid is None and os.path.exists(id_file):
            wid = open(id_file).read().strip()
        if wid is None:
            import secrets
            wid = secrets.token_hex(4)
        open(id_file, "w").write(wid)
        wandb.init(project=args.wandb_project, name=args.wandb_name, id=wid, resume="allow",
                   group=args.wandb_group, config=all_config,
                   tags=[t for t in args.wandb_tags.split(",") if t])

    batch_sharding = NamedSharding(mesh, P("batch", None))
    # Validation batches are replicated, not batch-sharded: GUST's single-step
    # function gathers scale_masks[targets], which explicit-mesh sharding rejects
    # for batch-sharded indices. Validation is small, so the redundancy is cheap.
    val_ce = make_val_ce(config, scales_t0, padded_len_t0, scales_t1, padded_len_t1,
                         attn_bias, scale_masks, trainable_indices, replicated)
    log_path = os.path.join(args.checkpoint_dir, "log_main.jsonl")

    def run_val(epoch, pairs_used, tag="epoch"):
        t = time.time()
        r = val_ce(model, exp_heads, val_ids, pairs_used, args.val_batch)
        r.update(epoch=epoch, step=global_step, seconds=time.time() - t, tag=tag,
                 lr=lr_at(global_step), phase=sched["phase"])
        with open(os.path.join(args.checkpoint_dir, "val_ce.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"  val CE ({tag}, {r['n_pairs']} pairs) {r['ce']:.4f}  per token {r['ce_per_token']:.4f}  per scale "
              + " ".join(f"{x:.3f}" for x in r["ce_scale"])
              + f"  OOD {max(r['ood_scale']):.1e}  ({r['seconds']:.0f} s)", flush=True)
        if use_wandb:
            pre = "val" if tag == "epoch" else f"val_{tag}"
            d = {f"{pre}/ce": r["ce"], f"{pre}/ce_per_token": r["ce_per_token"],
                 "epoch": epoch, "step": global_step}
            for i, idx in enumerate(trainable_indices):
                h, w = config.scales[idx]
                d[f"{pre}/ce_{h}x{w}"] = r["ce_scale"][i]
                d[f"{pre}/entropy_{h}x{w}"] = r["entropy_scale"][i]
                d[f"{pre}/ood_{h}x{w}"] = r["ood_scale"][i]
            wandb.log(d)
        return r

    def save(epoch, sub=None):
        d = args.checkpoint_dir if sub is None else os.path.join(args.checkpoint_dir, sub)
        save_checkpoint(model, exp_heads, opt_state, epoch, global_step, d, arch_config)
        st_path = os.path.join(d, "training_state.json")
        st = json.load(open(st_path))
        st["sched"] = sched
        json.dump(st, open(st_path, "w"))

    # Evenly spaced val subset for the per-epoch CE (the first pairs are all winter).
    if args.val_pairs and args.val_pairs < len(val_pairs):
        sel = np.unique(np.linspace(0, len(val_pairs) - 1, args.val_pairs).round().astype(int))
        val_sub = val_pairs[sel]
    else:
        val_sub = val_pairs

    if args.mem_probe:
        b0 = jax.device_put(jnp.zeros((args.batch_size, 2 * tokens_per_frame), jnp.int32), batch_sharding)
        ma = train_step.lower(model, exp_heads, opt_state, b0, optimizer,
                              jax.random.PRNGKey(0)).compile().compiled.memory_analysis()
        gb = lambda x: x / 2**30
        print(f"MEMPROBE batch {args.batch_size} per-device GiB: temp {gb(ma.temp_size_in_bytes):.1f} "
              f"args {gb(ma.argument_size_in_bytes):.1f} out {gb(ma.output_size_in_bytes):.1f} "
              f"total {gb(ma.temp_size_in_bytes + ma.argument_size_in_bytes + ma.output_size_in_bytes):.1f}",
              flush=True)
        return

    # --- Training Loop ---
    n_trainable = len(trainable_indices)
    max_epochs = args.epochs
    print(f"\nStarting training: up to {max_epochs} epochs, "
          f"{steps_per_epoch} steps/epoch, {n_trainable} trainable scales, "
          f"{n_params/1e6:.1f}M parameters")

    drop_key = jax.random.PRNGKey(args.seed + 1)
    t_last = time.time()
    stop = False
    done = False
    epoch = start_epoch

    for epoch in range(start_epoch, max_epochs):
        print(f"\nEpoch {epoch + 1}/{max_epochs}  phase {sched['phase']}")
        key, loader_key = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(args.seed), epoch))
        epoch_drop_key = jax.random.fold_in(drop_key, epoch)

        epoch_losses = []
        epoch_scale_losses = {idx: [] for idx in trainable_indices}
        epoch_scale_accs = {idx: [] for idx in trainable_indices}

        dataloader = create_paired_dataloader(
            (indices, pairs), args.batch_size,
            sharding=batch_sharding,
            shuffle=True, seed=int(loader_key[0]),
        )

        for batch_idx, batch in enumerate(dataloader):
            lr = lr_at(global_step)
            opt_state = set_lr(opt_state, lr)
            step_key = jax.random.fold_in(epoch_drop_key, batch_idx)
            model, exp_heads, opt_state, loss, metrics = train_step(
                model, exp_heads, opt_state, batch, optimizer, step_key)

            if batch_idx % args.log_every == 0:
                loss_val = float(loss)
                metrics = np.asarray(metrics)
                if not np.isfinite(loss_val):
                    raise SystemExit(f"non-finite loss at step {global_step}")
                scale_losses = metrics[:n_trainable]
                scale_accs = metrics[n_trainable:]
                epoch_losses.append(loss_val)
                for i, idx in enumerate(trainable_indices):
                    epoch_scale_losses[idx].append(float(scale_losses[i]))
                    epoch_scale_accs[idx].append(float(scale_accs[i]))
                now = time.time()
                sps = (args.log_every / (now - t_last)) if batch_idx else float("nan")
                t_last = now
                parts = [f"{config.scales[idx][0]}x{config.scales[idx][1]}={scale_losses[i]:.3f}"
                         for i, idx in enumerate(trainable_indices)]
                print(f"  step {global_step}: loss={loss_val:.4f} ce=[{' '.join(parts)}] "
                      f"lr={lr:.2e} {sps:.2f} steps/s", flush=True)
                rec = {"step": global_step, "epoch": epoch, "loss": loss_val,
                       "lr": lr, "steps_per_s": sps, "phase": sched["phase"],
                       "ce_scale": scale_losses.tolist(), "acc_scale": scale_accs.tolist()}
                with open(log_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if use_wandb:
                    log_dict = {"loss": loss_val, "step": global_step, "lr": lr,
                                "steps_per_s": sps}
                    for i, idx in enumerate(trainable_indices):
                        h, w = config.scales[idx]
                        log_dict[f"loss/scale_{h}x{w}"] = float(scale_losses[i])
                        log_dict[f"acc/scale_{h}x{w}"] = float(scale_accs[i])
                    wandb.log(log_dict)

            global_step += 1
            if sched["phase"] == "warmup" and global_step >= warmup_steps:
                sched["phase"] = "stable" if args.schedule == "plateau" else "cosine"
            if (sched["phase"] == "cooldown"
                    and global_step >= sched["cooldown_start"] + sched["cooldown_steps"]):
                done = True
                break
            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break

        avg_loss = np.mean(epoch_losses) if epoch_losses else float('nan')
        print(f"--- Epoch {epoch + 1} (sampled avg loss: {avg_loss:.4f}) ---")
        if use_wandb:
            epoch_log = {"epoch": epoch + 1, "epoch/loss": avg_loss}
            for idx in trainable_indices:
                h, w = config.scales[idx]
                if epoch_scale_losses[idx]:
                    epoch_log[f"epoch/loss_{h}x{w}"] = np.mean(epoch_scale_losses[idx])
                    epoch_log[f"epoch/acc_{h}x{w}"] = np.mean(epoch_scale_accs[idx])
            wandb.log(epoch_log)

        if stop or done:
            break
        r = run_val(epoch + 1, val_sub)
        sched["val_history"].append([epoch + 1, global_step, r["ce_per_token"]])

        # Plateau test (stable phase only): mean per-epoch relative improvement of
        # val CE over the last plateau_window epochs, against the best before them.
        if args.schedule == "plateau" and sched["phase"] == "stable":
            hist = [h[2] for h in sched["val_history"]]
            W = args.plateau_window
            if len(hist) > W:
                before = min(hist[:-W])
                after = min(hist[-W:])
                rate = (before - after) / before / W
                print(f"  val CE improvement over last {W} epochs: {rate * 100:.3f}%/epoch "
                      f"(plateau below {args.plateau_tol * 100:.3f}%)")
                if rate < args.plateau_tol:
                    sched["phase"] = "cooldown"
                    sched["cooldown_start"] = global_step
                    sched["cooldown_steps"] = int(max(args.cooldown_frac * global_step,
                                                      args.min_cooldown_epochs * steps_per_epoch))
                    print(f"  plateau: cooldown over {sched['cooldown_steps']} steps from "
                          f"step {global_step}", flush=True)
                    save(epoch + 1, sub="plateau")
        save(epoch + 1)

    final_epoch = epoch + 1
    if args.schedule == "plateau" and not done and not stop:
        print("WARNING: reached --epochs before the plateau cooldown finished")
    save(final_epoch)
    if done or not stop:
        save(final_epoch, sub="final")
        run_val(final_epoch, val_pairs, tag="final")

    if use_wandb and wandb.run is not None:
        wandb.finish()
    print("\nTraining complete!")


if __name__ == "__main__":
    main()
