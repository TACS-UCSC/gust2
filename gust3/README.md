# GUST-3: ERA5 0.7° tokenizer and next-scale-prediction model

Code behind the 0.7° ERA5 results in the GUST paper (Section 6): a multi-scale FSQ tokenizer for 36-channel
ERA5 on a 256 × 512 grid, and GUST's NSP dynamics model ported to its tokens. Copied from the standalone
`gust3` repository (74 commits, no remote); `EXPERIMENTS.md`, `TOKENIZER_SPEC.md` and `AR_SPEC.md` are its
run logs and specs.

| Piece | Code | How the paper's runs were made |
|---|---|---|
| Tokenizer (plain FSQ 7,5,5,5,5 = 4,375 codes, ladder 1×2 … 32×32, 1,706 tokens/frame) | `gust3tok/` | `scripts/runs/v9_launch.sh` (stage 1 to step 72,000, then stage 2 to pass 10; checkpoint `v9_B_fsq4375_final/pass_010`) |
| Token extraction (train / val / test, every 6 h) | `gust3tok/extract.py` | `scripts/runs/v9_extract.sh` |
| NSP dynamics model, five sizes (39M–153M) | `gust3ar/train.py`, `gust3ar/nsp_model.py` | `scripts/runs/ar_launch.sh <s31|s48|s73|s113|s139> <batch> <epochs>` |
| One-year rollouts and scoring | `gust3ar/rollout.py`, `gust3ar/evaluate.py` | `scripts/runs/year_fill.sh` |
| Token-only temperature read (per-trajectory entropy drain) | `gust3ar/token_stability.py`, `gust3ar/token_threshold.py` | run on the one-year rollouts |
| Paper figures | `gust3ar/era5_supp_export.py`, `scripts/plot_era5_paper.py`, `scripts/plot_era5_supplement.py`, `scripts/plot_tokenizer_sample.py` | export on the node, plot locally |

Scripts under `scripts/runs/` assume the H200 node layout (`/opt/dlami/nvme/gust3`, `scripts/node_env.sh`); change
`G` and the GPU lists to run elsewhere. The training data are the WeatherBench 2 ERA5 copy
(`1959-2023_01_10-full_37-1h-512x256_equiangular_conservative.zarr`), repacked with `scripts/mirror_wb2.py`,
`scripts/repack_frames.py` and `scripts/repack_eval_raw.py`. The tokenizer checkpoints (v9 and the v7/v8 Phaedra
runs), their logs and the v9 tokens are backed up on GLADE in `/glade/work/anishs/gust3_backup_20261119/`; the NSP
checkpoints were not backed up.

## Tokenizer

Implementation of `TOKENIZER_SPEC.md` (JAX and Equinox). Package: `gust3tok/`.

| File | What it holds |
|---|---|
| `gust3tok/quantizers.py` | FSQ core, Phaedra split (shape 8,640 + amplitude 1,024), plain FSQ control, bitwise (BSQ). One interface. |
| `gust3tok/msrq.py` | Residual loop over the scale ladder (arms A, B, C or any `1x2,2x4,...`), per-scale factors and their start values |
| `gust3tok/layers.py` | Sphere-aware convolutions and resizing, rotary encoding with whole longitude wavenumbers, global and windowed (Swin) attention |
| `gust3tok/model.py` | Encoder (32.0M), decoder (120.5M), tokenizer |
| `gust3tok/data.py` | Shard reader (pread + `posix_fadvise(DONTNEED)`), frame order, prefetching loader, unit conversion |
| `gust3tok/train.py` | Main run, resume, pass checkpoints, cooldown branches, then evaluation |
| `gust3tok/evaluate.py` | RMSE, spectra, tail quantiles, maps, code usage, error per scale, quantizer bypass |
| `gust3tok/extract.py` | Deterministic token extraction (float32), and `--compare` for check 3 |
| `gust3tok/bench.py` | Timing run (check 6) |
| `tests/` | Reference fixtures (`make_fixtures.py`, needs PyTorch) and tests (`pytest`, no PyTorch) |

## Commands

On the node, first `source scripts/node_env.sh` (clears the system CUDA library path, which
breaks cuDNN, and sets GPUs 3-6). Always pin the GPUs (0-2 belong to another project, and JAX reserves memory on
every visible GPU): prefix each command with `CUDA_VISIBLE_DEVICES=3,4,5,6`.

```bash
# tests (local or node)
python -m pytest -q tests/
# timing run, 4 GPUs
python -m gust3tok.bench --batches 16,32,64,128,160 --n_devices 4 --out bench.json
# main run, arm B, Phaedra split
python -m gust3tok.train --run_dir RUN --quantizer phaedra --ladder B --batch_size 128 --wandb
# resume
python -m gust3tok.train --run_dir RUN --resume --wandb
# cooldown branch from the 5-pass checkpoint, then evaluation on the validation years
python -m gust3tok.train --run_dir RUN --cooldown_from RUN/pass_005 --wandb
# tokens, one process per GPU (do not set CUDA_VISIBLE_DEVICES here; --gpus does it)
python -m gust3tok.extract --ckpt RUN/cooldown_pass_005/final --out TOK --split train --gpus 3,4,5,6
```

Run directory: `config.json`, `latest/` (every `--save_every` steps), `pass_005/` ... `pass_060/`,
`cooldown_pass_005/{final,eval}`, `log_*.jsonl` (everything that goes to Weights & Biases also
goes to these files, so runs work without a login).

## Run versions (W&B project `gust3-tokenizer`, grouped and tagged by version)

Full log with run directories, checkpoints and validation numbers: [`EXPERIMENTS.md`](EXPERIMENTS.md). Launch scripts: `scripts/runs/`.

| Version | Change | Outcome |
|---|---|---|
| v1 | spec as written (commitment on) | diverged at ~1 pass |
| v1-debug | branches from step 4,500 | only commitment-off stayed stable |
| v2 | commitment off, shape levels (5,4,4,4,3,3,3) | coarse inputs drifted into saturation |
| v3 | + tracked per-scale factors, encoder output weightnorm | stable 2+ passes; latent became a constant |
| v4 | + per-scale residual centring | coarse codes alive; offset drifted faster |
| v5 | + BatchNorm-style centring of encoder output | offset fixed; latent size drifted |
| v6 | + BatchNorm-style scaling of encoder output | latent pinned; but the ladder's partial sums overshot the latent by 10-1,000x (free ladder convs, size-blind scales); Phaedra degraded at ~1.7 passes |
| v7 | + VAR-style ladder term (each scale's running sum should approximate the latent; gradient only into the ladder) | stable to 20 passes; cooled branches: pass 10 best overall (val MSE 0.0244); ladder drift returned slowly (final-scale latent error 1e-4 at pass 5, 0.037 at pass 20) |
| v8 | 16-channel latent (two Phaedra splits, ~46 bits/position), decoder head 256/128 + 2 windowed blocks at 128x256, ladder and mixing convs blended 50/50 with identity, random-truncation loss, cosine over 10 passes, 6 GPUs | val MSE 0.0226; coarse-only decodes 3x better than v7; z500/msl 7% worse than v7. Ablations from step 48k: truncation off 0.0223; + per-channel loss scaling 0.0228 with best z500/msl |

## Choices made while building (not in the spec, or changed from it)

1. **Per-scale factor start value.** The FSQ core's input starts with spread 1.0, except the
   Phaedra amplitude code at 0.3 (`msrq.DEFAULT_CORE_STD`, `--core_std`). At 1.0 the amplitude
   code starts deep in tanh's curved range. Set scale by scale on the first 64 frames.
0. **Decisions of 2026-11-17, after run 1 broke** (details in the spec, section 11):
   - Commitment terms **off by default** (`--commit` turns them on). With them on, every run
     broke within about one pass: the encoder output grew ~10x, the FSQ inputs saturated
     and the commitment terms took over the clipped gradient. They are still logged.
   - Phaedra shape levels **(5, 4, 4, 4, 3, 3, 3)** instead of Phaedra's
     (5, 4, 4, 3, 3, 3, 2, 2): same 8,640 codes. The reference FSQ bound cannot centre a
     2-level channel (it switches only at input -1.56 and carries ~0.3 of its 1 bit); the
     merged set uses ~12.7 of 13.1 bits against ~11.5. Latent width 8 instead of 9.
   - Per-scale factors **track** a running RMS of each scale's residual (EMA, decay 0.99,
     no gradient; `--scale_mode learn` for the old behaviour). Without commitment the
     learned factors received almost no gradient and the coarse residuals drifted into tanh
     saturation (run 1b stopped at step 7,250). Same idea as GUST-2's EMA codebook,
     applied to the scale instead of the codebook.
   - Residuals are **centred** per scale and per latent channel by a running mean (same
     EMA), subtracted before scaling and rounding and added back after
     (`center_residuals`). Runs 1c/2b learned a constant per latent channel (>99% of the
     latent's power) that the coarse codes were spent on (0 bits at 1x2 and 2x4).
     Classical relative: mean-removed VQ.
   - **Ladder term** (`--ladder_weight`, default 1): VAR's codebook term. After each scale,
     the relative mean squared error between the running sum (at latent resolution) and
     the latent, averaged over scales. Computed on a gradient-blocked latent, so only the
     ladder's 3x3 convolutions and Phaedra's mixing convolution learn from it.
   - Encoder output also **scaled BatchNorm-style** (`enc_out_scale`): divided by the batch
     RMS per channel with gradient, running RMS at inference, no learnable gain. With
     tracked per-scale factors the latent's overall size got no gradient and drifted (up 5x
     in v5 Phaedra, down 25x in v5 FSQ).
   - Encoder output **centred BatchNorm-style** (`enc_out_center`): in training the batch
     mean per latent channel is subtracted with gradient, so a constant offset gets zero
     gradient; at inference a stored running mean is subtracted. With residual centring
     alone the offset still drifted (gradient through a stop-gradient mean), up to 7.6 RMS
     by step 2,800 in run 1d, and the running averages lagged it (FSQ spiked in run 2c).
     Running-statistics decay 0.95.
   - Encoder output normalization (`enc_out_norm`): last RMSNorm without gain, unit-length
     projection rows, so the latent's overall size is bounded.
   - Training aborts on a loss runaway, on FSQ-input saturation (`--max_core_rms`), and
     on a hang (watchdog); it refuses GPUs already in use.
2. **Commitment terms in the encoder's units** (only when `--commit` is on). Phaedra computes its terms after dividing back
   by its own scale; ours are likewise `mse(q·s, res)`. Computed on `res/s` they grew as 1/s²
   and dominated the loss in the first hundred steps.
3. **Ladder convolutions start at identity** (per-scale, shared output, and Phaedra's mixing
   convolution), plus small noise. A random 3×3 start left 70–100% of the latent unexplained
   after the last scale; identity start leaves a few percent.
4. **Amplitude ids.** With Phaedra's FSQ bound (eps 1e-3), only 1,022 of the 1,024 amplitude
   ids can occur. Ported as in the reference code; code-usage share for amplitude tops out at
   99.8%.
5. **Phaedra amplitude commitment has no stop-gradient** (`mse(q, x)`), as in Phaedra's code;
   the shape term has one. Loss weights 0.25 and 1, as in `phaedra/task_phaedra.py`.
6. **Bitwise:** Infinity's forward returns zero entropy and commitment terms and no integer ids
   (only bits). Ours matches; ids pack bits most significant first, as Infinity's `mask`.
7. **Straight-through rounding** is written `sg(round(z)) + (z − sg(z))`, so the forward value
   is exactly the code and decoding ids reproduces the training pass.
8. **Token extraction** uses deterministic XLA kernels, no autotuning, one frame per step of
   a compiled loop (at least 2 frames per batch), and one single-GPU process per GPU. Without
   these, identical runs and different batch sizes flip a few amplitude ids (one level of
   1,022; physically negligible). Locally this gives identical ids across runs and batch
   sizes. Not pursued further: if the per-frame loop is too slow, drop it and accept rare
   one-level amplitude flips.
   The bf16 training path and the float32 extraction path differ more: most fine-scale
   amplitude ids differ by a few levels (shape ids agree). Reconstruction error is the same on
   both paths, so this is accepted.
9. **Check 5 (longitude wrap)** cannot hold for a 16-column roll: that is half an 8-wide
   window at 64×128 and half a cell on the 16-wide ladder scale. Tested instead: encoder and
   decoder with a 32-column roll (exact to 6e-7), full tokenizer with a 180° roll.
10. **Evaluation frames.** Validation years at 00, 06, 12, 18 UTC are 2,920 frames, not 5,840
    as the spec says.
11. **Weight decay** skips the per-scale log factors (it would pull them toward 1).
12. **Eval RMSE** is the square root of the area-weighted mean squared error over all points
    and frames (not a mean of per-frame RMSEs).
13. **Loader** uses threads, not processes (`pread` releases the GIL).
14. **Encoder output norm and projection run in float32** also in training.
15. **Compile warning "146 GiB"** comes from the float32 3x3 convolution 768->384 at 64x128
    (decoder `up1`) in float32 evaluation: an autotuning candidate, never allocated (the
    compiled decoder needs 0.75 GiB at batch 2). The bf16 training path does not show it.
16. **Precipitation in the float16 shards:** zero precipitation decodes to about 1e-9 m
    (float16 rounding of the transformed value), so "raining" fractions need a threshold.
