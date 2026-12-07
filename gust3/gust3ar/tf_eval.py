"""Teacher-forced single-step prediction and cross-entropy.

make_predict_and_loss is copied verbatim from GUST's eval_single_step.py
(~/gust2, HEAD 4550f57): per-scale CE weighted 1/log(n_k+1) as in training,
targets outside the scale's training support excluded and counted as OOD.
"""
import math

import equinox as eqx
import jax
import jax.numpy as jnp

from .nsp_model import forward_teacher_forced, _local_cell_coords


def make_predict_and_loss(config, scales_t0, padded_len_t0,
                          scales_t1, padded_len_t1,
                          attn_bias, scale_masks, trainable_indices,
                          temperature=0.0, temp_grid=None):
    """Build JIT-compiled function that predicts t1 and computes cross-entropy.

    Returns: fn(model, exp_heads, t0_tokens, t1_tokens)
             -> (predicted_tokens, cross_entropy, per_scale_ce)

    If `temp_grid` is given (a 1-D array of temperatures), the returned function
    additionally yields, per trainable scale, the mean-over-positions predictive
    entropy H(softmax(logits / T)) evaluated at EACH grid temperature
    (shape (n_trainable, G)). This curve is monotone increasing in T and lets a
    caller invert H(softmax(z / T_k)) = CE_k for a per-scale calibration
    temperature T_k on the REAL teacher-forced logits (no Gaussian proxy) — see
    measure_calibration_temp.py. When `temp_grid is None` the return tuple is
    unchanged (5 elements), so existing callers are unaffected.
    """
    grid = None if temp_grid is None else jnp.asarray(temp_grid, dtype=jnp.float32)
    tokens_per_frame = config.tokens_per_frame
    tokens_t1_trunc = sum(h * w for h, w in scales_t1)

    boundaries_t0 = [0]
    for h, w in scales_t0:
        boundaries_t0.append(boundaries_t0[-1] + h * w)

    boundaries_t1 = [0]
    for h, w in scales_t1:
        boundaries_t1.append(boundaries_t1[-1] + h * w)

    boundaries_full = config.scale_boundaries

    # Per-scale loss weights: 1/log(token_count + 1), normalized, to match
    # the training weighting in train_nsp.py (commit 9b31bcd, "log-weighted
    # loss"). With this, the reported `cross_entropy` field is directly
    # comparable to the training-loss curve logged in gust2-nsp-derecho.
    # (Earlier versions of this file used 1/sqrt(c) which did not match.)
    token_counts = [config.scales[i][0] * config.scales[i][1]
                    for i in trainable_indices]
    raw_weights = [1.0 / math.log(c + 1.0) for c in token_counts]
    mean_w = sum(raw_weights) / len(raw_weights)
    scale_weights = {idx: w / mean_w
                     for idx, w in zip(trainable_indices, raw_weights)}

    @eqx.filter_jit
    def predict_and_loss(model, exp_heads, t0_tokens, t1_tokens, key):
        """Single-sample prediction + cross-entropy.

        Args:
            model, exp_heads: NSP model (inference mode)
            t0_tokens: (tokens_per_frame,) compact indices
            t1_tokens: (tokens_per_frame,) GT compact indices
            key: PRNG key (used only when temperature > 0)

        Returns:
            predicted: (tokens_per_frame,) greedy or sampled predictions
            weighted_ce: scalar weighted cross-entropy (OOD-masked)
            per_scale_ce: (n_trainable,) raw CE per scale (OOD-masked)
            per_scale_ood: (n_trainable,) fraction of val tokens whose GT
                compact index falls outside this scale's training vocabulary
            per_scale_entropy: (n_trainable,) mean teacher-forced predictive
                entropy (nats) of the model's per-position code distribution
        """
        # Build input: [t0_padded, t1_truncated_padded]
        # For eval we teacher-force t1 context so the CE is comparable to
        # training loss: each scale sees GT for all coarser scales.
        t1_trunc = t1_tokens[:tokens_t1_trunc]
        t0_pad = jnp.pad(t0_tokens, (0, padded_len_t0 - tokens_per_frame))
        t1_pad = jnp.pad(t1_trunc, (0, padded_len_t1 - tokens_t1_trunc))
        tokens_in = jnp.concatenate([t0_pad, t1_pad])

        hidden = forward_teacher_forced(
            model, tokens_in, config,
            scales_t0, padded_len_t0,
            scales_t1, padded_len_t1,
            attn_bias,
        )

        h_t0 = hidden[:padded_len_t0, :]
        h_t1 = hidden[padded_len_t0:, :]

        predicted = jnp.zeros(tokens_per_frame, dtype=jnp.int32)
        total_ce = jnp.float32(0.0)
        per_scale_ce_list = []
        per_scale_ood_list = []
        per_scale_entropy_list = []
        per_scale_grid_entropy_list = []

        for i, scale_idx in enumerate(trainable_indices):
            h_k, w_k = config.scales[scale_idx]
            n_tokens_k = h_k * w_k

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

            h_source_2d = h_source.reshape(h_src, w_src, config.n_embd)

            h_up = jax.image.resize(
                h_source_2d, (h_k, w_k, config.n_embd), method='bilinear')

            rows = jnp.arange(h_k, dtype=jnp.float32) / max(h_k - 1, 1)
            cols = jnp.arange(w_k, dtype=jnp.float32) / max(w_k - 1, 1)
            grid_r, grid_c = jnp.meshgrid(rows, cols, indexing='ij')
            coords = jnp.stack([grid_r, grid_c], axis=-1)
            pos_emb = jax.vmap(jax.vmap(exp_heads.pos_proj))(coords)

            h_flat = (h_up + pos_emb).reshape(n_tokens_k, config.n_embd)
            local_coords = _local_cell_coords(h_k, w_k)
            logits = exp_heads.expand(h_flat, i, local_coords)
            logits = jnp.where(scale_masks[scale_idx][None, :], logits, -1e9)

            # Predict: greedy if temperature == 0, else categorical sampling
            if temperature == 0.0:
                preds = jnp.argmax(logits, axis=-1)
            else:
                scale_key = jax.random.fold_in(key, scale_idx)
                preds = jax.random.categorical(
                    scale_key, logits / temperature, axis=-1)
            tgt_start = boundaries_full[scale_idx]
            tgt_end = boundaries_full[scale_idx + 1]
            predicted = predicted.at[tgt_start:tgt_end].set(preds)

            # Cross-entropy against GT. Skip targets whose compact index is
            # outside this scale's training-time vocabulary (scale_masks is
            # fit on train; val occasionally produces unseen-at-scale tokens).
            # The mask above sets those positions' logits to -1e9, so
            # including them here would pollute the mean CE with ~1e9 per
            # OOD token. Track the OOD fraction separately.
            targets = t1_tokens[tgt_start:tgt_end]
            in_mask = scale_masks[scale_idx][targets]            # (n_tokens_k,) bool
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            target_log_probs = jnp.take_along_axis(
                log_probs, targets[:, None], axis=-1
            ).squeeze(-1)
            safe_lp = jnp.where(in_mask, target_log_probs, 0.0)
            n_valid = jnp.maximum(jnp.sum(in_mask), 1)
            raw_ce = -jnp.sum(safe_lp) / n_valid
            ood_rate = 1.0 - jnp.sum(in_mask) / targets.shape[0]
            total_ce = total_ce + raw_ce * scale_weights[scale_idx]
            per_scale_ce_list.append(raw_ce)
            per_scale_ood_list.append(ood_rate)

            # Model predictive entropy at this scale (teacher-forced): mean over
            # positions of H(softmax(logits)). Support-masked entries have prob
            # ~exp(-1e9)=0, so they contribute 0 (no NaN) — this is the model's
            # CONDITIONAL code entropy, the principled sampler anchor (much
            # sharper than the tokenizer's marginal code entropy).
            probs = jnp.exp(log_probs)
            ent_pos = -jnp.sum(probs * log_probs, axis=-1)   # (n_tokens_k,)
            per_scale_entropy_list.append(jnp.mean(ent_pos))

            # Optional: mean predictive entropy at a grid of temperatures, from
            # the SAME (support-masked) logits. H(softmax(z / T)) is monotone in
            # T; inverting it against CE_k gives the per-scale calibration
            # temperature. Support-masked entries (z == -1e9) stay ~0 prob at
            # every positive T, contributing 0 (no NaN).
            if grid is not None:
                scaled = logits[None] / grid[:, None, None]     # (G, n_tokens_k, V)
                lp_g = jax.nn.log_softmax(scaled, axis=-1)
                H_g = -jnp.sum(jnp.exp(lp_g) * lp_g, axis=-1)   # (G, n_tokens_k)
                per_scale_grid_entropy_list.append(jnp.mean(H_g, axis=-1))  # (G,)

        per_scale_ce = jnp.stack(per_scale_ce_list)
        per_scale_ood = jnp.stack(per_scale_ood_list)
        per_scale_entropy = jnp.stack(per_scale_entropy_list)
        if grid is not None:
            per_scale_grid_entropy = jnp.stack(per_scale_grid_entropy_list)  # (n_trainable, G)
            return (predicted, total_ce, per_scale_ce, per_scale_ood,
                    per_scale_entropy, per_scale_grid_entropy)
        return predicted, total_ce, per_scale_ce, per_scale_ood, per_scale_entropy

    return predict_and_loss
