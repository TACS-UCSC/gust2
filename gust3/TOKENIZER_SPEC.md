# GUST-3 tokenizer: spec sheet

Version 1, 2026-11-16. Covers the tokenizer only. The transformer has its own sheet (not written yet).

Items marked **(assumed)** were proposed and not objected to, but not explicitly confirmed. Items marked **(measure)** are set from the first runs. Items marked **default** in section 12 are build choices made to unblock the code; change them freely if the first runs say so.

**This sheet overrides `PLAN.md`** on the data, the grid, the forcings and the tokenizer. `PLAN.md` still describes the original low-resolution LUCIE-3D setting and has not been updated. The three hypotheses in `PLAN.md` are unchanged.

## 1. Data

| Item | Value |
|---|---|
| Source | WeatherBench2 ERA5, `1959-2023_01_10-full_37-1h-512x256_equiangular_conservative.zarr` |
| Local copy | `h200:/opt/dlami/nvme/gust3/era5_1h_512x256.zarr` (9.8 TB, instance storage; re-pull with `scripts/mirror_wb2.py`, about 32 minutes) |
| Grid | 512 longitude × 256 latitude, 0.703°, poles excluded (±89.65°) |
| Time step of the frames | Hourly. The tokenizer trains on every hour. The transformer predicts 6 hours ahead. |
| Train | 1959–2016 (508,428 usable frames; the first 12 hours of 1959 are excluded, see below) |
| Validation | 2017–2018 (17,520 frames) |
| Test | 2019–2022 (35,064 frames) |
| Unused | 1–10 January 2023 |

Splits are by whole years. No frame from a validation or test year is used for training or for normalization statistics.

### Files on the node (repacked 2026-11-17)

| Set | Path under `/opt/dlami/nvme/gust3` | Content | Size |
|---|---|---|---|
| Training shards | `frames_v1/blocks/NNNNN.npy` | All years, 36 channels, standardized, float16, one file per 48 hours, array (48, 36, 256, 512) = (time, channel, latitude south to north, longitude) | 5.3 TB |
| Evaluation truth | `eval_raw_f32/blocks/NNNNN.npy` | 2017 onward, same layout and channel order, float32 in physical units, bit-identical to the source; precipitation is the 6-hour sum in metres | 1.0 TB |
| Mirror | `era5_1h_512x256.zarr` | Byte-for-byte copy of the source chunks (47 channels, all years) | 9.8 TB |

- Frame index = hours since 1959-01-01 00 UTC. Block `b` holds frames `48*b` to `48*b + 47` in both shard sets.
- `frames_v1/stats.json` holds the mean and standard deviation per channel; `meta.json` holds channel names, splits and conventions. Copies are in `data_meta/` in this folder. The scripts are in `scripts/`.
- Hourly precipitation is missing in ERA5 for 1959-01-01 00–06 UTC (the only gap in the record), so the first frame with a full 6-hour window is frame 12.
- Evaluation always compares against the float32 set. The float16 shards are model input only.
- All of this is on instance storage. To rebuild: `mirror_wb2.py` (32 minutes), then `run_repack.sh` (24 minutes), then `repack_eval_raw.py` (12 minutes).

## 2. Channels (36)

| Group | Fields | Levels | Count |
|---|---|---|---|
| Pressure levels | u wind, v wind, temperature, geopotential | 10, 50, 200, 300, 500, 700, 850, 1000 hPa | 32 |
| Surface | 2 m temperature, mean sea-level pressure, precipitation, total column water vapour | — | 4 |

- **Precipitation.** Clip negative values to zero. Sum over the 6 hours that end at the frame time. Apply `log(1 + TP / 1e-5)` with TP in metres (FourCastNet, arXiv 2202.11214).
- **Normalization.** Each channel is standardized to zero mean and unit variance, with one mean and one standard deviation per channel, computed on the training years after the precipitation transform. The statistics are the plain mean and standard deviation over all grid points and frames (no area weighting).
- **Below-ground levels.** Used as supplied by ERA5 (filled in below the surface). No masking and no clipping, in training or in evaluation. This is the field standard (FourCastNet and cBottle both train and score on the filled values) and keeps our metrics comparable. About 34% of the 1000 hPa level, 4.6% of 850 hPa and 1.7% of 700 hPa are below the surface.
- **Not tokenized.** Humidity on levels, 10 m winds, surface pressure, sea surface temperature and sea ice. All are on disk.
- **No sea surface temperature.** Decided 2026-11-17: the model has no SST input or output, in line with the base LUCIE-3D (CO2 only) and FourCastNet.

Static inputs given to the encoder and the decoder as extra input channels: the land–sea mask and surface geopotential (decided 2026-11-17). The tokenizer does not see CO2 (decided 2026-11-17), insolation or sea surface temperature.

## 3. Tokens

| Item | Value |
|---|---|
| Form | Multi-scale residual quantization, coarse to fine |
| Latent grid | 32 × 32 (latitude × longitude): 8× down in latitude, 16× down in longitude |
| Scale ladder (lat × lon) | Baseline (arm B): 1×2, 2×4, 4×8, 8×16, 16×32, 32×32. Arms A and C are gentler ladders (section 7). |
| Token positions per frame | 1,706 in arm B, 2,134 in arm C, 2,384 in arm A (the last scale holds 1,024 in all three) |
| Quantizer (decided 2026-11-17) | The Phaedra split (arXiv 2602.03915): two FSQ codes at every position. **Shape**: 8 channels, levels (5, 4, 4, 3, 3, 3, 2, 2), 8,640 codes, about 13 bits. **Amplitude**: 1 channel, 1,024 levels, 10 bits. About 23 bits per position. |
| Control | Plain FSQ, levels (8, 8, 8, 5, 5, 5), 64,000 codes, about 16 bits per position, run once on arm B |
| Also built | A bitwise quantizer (binary spherical quantization, as in Infinity), 16 bits per position. Implemented and tested; no run is scheduled yet. |
| Sharing | One quantizer (one shape code and one amplitude code) for all scales |
| Per-scale rescaling | The residual is divided by a scale factor before quantization and multiplied back after. One learned factor per scale and per code, stored in the weights (section 12). |
| Bits per frame | Phaedra split: about 39 kbit in arm B, 49 kbit in arm C, 55 kbit in arm A. Plain FSQ control on arm B: about 27 kbit. |

The encoder and the quantizer are deterministic: one frame always gives the same tokens. This is required for exact token likelihoods.

Why the split: Phaedra reports that one coarse code cannot carry both the pattern and the magnitude of a heavy-tailed physical field, and that a single finely quantized channel fixes most of it. On ERA5 winds (out of distribution, 240×121, one channel at a time, 4× downsampling) its relative error was 9.1% against 14.0% for plain FSQ and 5.3% for a continuous autoencoder. Spending the same 10 bits on a 5-channel code did worse than one fine channel. Limits of that evidence: single-channel fields, about 22× compression against thousands here, no scale ladder, and a two-stage residual variant that did worse than the parallel split.

The two codes of a position are emitted together, so the sequence length for the transformer is the number of positions. The transformer needs a two-part output (shape, then amplitude given shape); likelihoods stay exact.

FSQ has fixed bounds, and residuals get smaller at finer scales. Without rescaling, the fine scales would use only a few codes. Residual-FSQ code in common use rescales each stage by a fixed factor (`levels ** -index` in `vector-quantize-pytorch`). Our stages differ in grid size as well as precision, so the factors are set from the measured spread of each scale's residual.

## 4. Model

| Part | Design | Size |
|---|---|---|
| Encoder | Swin, windows cyclic in longitude, absolute latitude and longitude encoding | About 30M parameters |
| Decoder | Swin stages, then bilinear upsampling and convolutions for the output (no strided deconvolution) | About 120M parameters |

- Sizes follow image-tokenizer scaling studies (ViTok, arXiv 2501.09755; GigaTok, 2504.08736) and the sizes of published weather autoencoders (256–340M). No scaling study exists for weather autoencoders.
- Widths and depths are set at implementation time to meet these parameter targets.
- Code: JAX and Equinox.

## 5. Loss

Area-weighted squared error on the normalized channels, with equal weight per channel.

- This is the reconstruction term of the VQ-VAE objective. With a deterministic encoder and a uniform prior over codes, the KL term is a constant and drops out.
- FSQ has no learned codebook, so there is no codebook loss. Phaedra adds a commitment term for each code (weight 0.25 for shape, 1 for amplitude; its Eq. 4), which pulls the encoder output toward its quantized value. **Default: on, with Phaedra's weights, behind a switch.** The plain-FSQ control runs without it, as in the FSQ paper.
- Phaedra trains with absolute error. We keep squared error (decided).
- Not used in version 1: spectral loss, adversarial loss, perceptual loss.

## 6. Training

| Item | Value |
|---|---|
| Hardware | 4 × H200 (4 × 141 GB) |
| Frames | All hourly frames of the training years, sampled at random |
| Batch size | Chosen from a timing run to give the shortest wall-clock time (highest frames per second on 4 × H200) |
| Data per run | The full training set, always. The amount of data is not a sweep variable. |
| Schedule | Warm-up, then a constant learning rate for the whole main run |
| Checkpoints | Full state (weights, optimizer, data position) at fixed points, the same for every arm. Nothing is evaluated below 5 passes (decided 2026-11-17). Points: 5, 10, 20, 40 and 60 passes over the data (decided 2026-11-17) |
| Cooldown branches | From each checkpoint, a short run that takes the learning rate to zero. Each branch is a finished model at that amount of data. |
| Cooldown shape and length | `1 − sqrt(progress)`; length 10–20% of the steps taken so far, and never under 1,000 steps **(assumed)** |
| Stopping | The main run stops when a cooled branch no longer improves on the one before it |
| Decoder variants | Any later decoder (for example diffusion) is trained on the frozen tokens |

The schedule follows Hägele et al., "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations" (arXiv 2405.18392). They report that a constant learning rate with a cooldown of under 20% of the steps matches a cosine schedule, that the `1 − sqrt` shape is better than linear, and that the best constant rate is about half the best cosine peak. Weight averaging without a cooldown did not reach the same loss.

All reported metrics come from cooled branches, not from the main run. One main run per arm gives the metrics at every checkpoint, so the error against data seen is read from a single run.

## 7. Arms

Three ladders are trained with the Phaedra split. They differ only in the scale ladder. The latent grid (32 × 32), the model, the quantizer, the data, the schedule and the checkpoints are the same. The ladder is a setting, so other ladders can be added without code changes.

| Arm | Ladder (lat × lon) | Scales | Positions per frame | Last step | Bits per frame |
|---|---|---|---|---|---|
| A (gentle) | 1×2, 2×4, 3×6, 4×8, 5×10, 6×12, 8×16, 10×20, 13×26, 16×32, 32×32 | 11 | 2,384 | 43% of tokens | about 55 kbit |
| B (baseline) | 1×2, 2×4, 4×8, 8×16, 16×32, 32×32 | 6 | 1,706 | 60% of tokens | about 39 kbit |
| C (lean gentle) | 1×2, 2×4, 3×6, 4×8, 5×10, 6×12, 8×16, 12×24, 16×32, 32×32 | 10 | 2,134 | 48% of tokens | about 49 kbit |

- **Arm A** uses the side lengths of VAR's 256-pixel ladder (1, 2, 3, 4, 5, 6, 8, 10, 13, 16; arXiv 2404.02905) for latitude, with longitude twice as long, then the same final 32 × 32 scale as arm B. After the first three scales, no step adds more than twice the tokens of the one before. In arm B four of the five steps add four times.
- **Arm C** is arm A with its two most expensive scales, 10×20 and 13×26 (538 tokens), replaced by one 12×24 scale (288 tokens). Its largest late step is 2.25 times (8×16 to 12×24).
- **Cost against arm B.** Arm A has 678 more tokens (40%). Arm C has 428 more (25%).
- **Confound.** Arms A and C also carry more bits than arm B, so a better reconstruction does not by itself show that gentler steps help. The cleaner test of the ladder is in the transformer: how well each arm samples.
- **Dropped for now (2026-11-17):** the arms that changed the latent grid (16 × 32 with 682 tokens, 32 × 64 with 2,730 tokens).

Runs, in order of priority:

| Run | Ladder | Quantizer |
|---|---|---|
| 1 | B | Phaedra split |
| 2 | B | Plain FSQ (control) |
| 3 | A | Phaedra split |
| 4 | C | Phaedra split |
| Not scheduled | B | Bitwise |

After these are trained, one tokenizer is chosen and frozen.

## 8. Reported metrics

Computed on validation and test years against the float32 truth, per channel, area-weighted. Everything is logged to Weights & Biases for each run and reviewed as a whole. There are no preset thresholds.

1. Root-mean-square error in physical units.
2. Power spectrum of the reconstruction against the truth, by wavenumber.
3. Tail quantiles (0.1, 1, 99 and 99.9 percent) of the reconstruction against the truth.
4. Reconstruction against ground truth: maps of truth, reconstruction and difference for a fixed set of frames and channels.
5. The quantizer diagnostics of section 9.

All metrics are computed over the full field, with no mask (decided 2026-11-17). This is the standard: FourCastNet scores the whole globe with latitude weighting only. The below-ground mask file in `data_meta/` exists but is not used.

## 9. Quantizer diagnostics

Logged for every run. They show whether the quantizer should change.

| Diagnostic | What it shows | Change if |
|---|---|---|
| Share of codes used, per scale and per code (shape, amplitude) | Wasted capacity | Many codes unused: lower the bits per token |
| Entropy of code use against the code's size (13 and 10 bits), per scale | How much of each token is used | Far below the size: lower the bits. Near the size at every scale: try more |
| Error removed by each scale | Whether each scale earns its tokens | A scale removes almost nothing: drop it |
| Error with the quantizer bypassed at evaluation time (the unquantized latent goes to the decoder). This is a rough indicator, because the decoder never trained on unquantized input. A clean answer needs a separate run with no quantizer; do that only if the indicator is unclear. | How much error comes from quantization and how much from the model | Small gap: the model or the latent size is the limit, not the quantizer |
| Error across arms B, C and A (39, 49 and 55 kbit per frame), and of the split against plain FSQ on arm B | Whether more bits still help, and whether the split earns its bits | No difference: stop adding bits |

## 10. Known data quirks

- **Unphysical winds at a few below-ground points.** At 1000 hPa, and at one 850 hPa point, a few filled-in values are unphysical (for example −234 m/s at 74°S 164°E, 138 m/s at 38°N 78°E), up to 39 standard deviations. They are rare: 27 of 11,693 blocks have a 1000 hPa wind above 8 standard deviations. They are kept, as above. If training shows loss spikes traced to them, clipping the standardized 1000 hPa winds is the fallback.
- **Large winds at 850 and 700 hPa are real.** Values up to 13 standard deviations at these levels are storms, not artefacts.

## 11. Open items

- **Where the code lives.** `~/gust3` is not a git repository yet.
- **Weights & Biases login on the node.** Not present yet (checked 2026-11-17). The user adds it when the first run is ready.
- Constant learning rate, checkpoint spacing and cooldown length, confirmed on the first run.
- Batch size, from the timing run.

- **Changed 2026-11-17, after run 1 diverged** (run 1 broke at about one pass, step ~5,250; debug runs and a review in the session log):
  - Commitment terms are **off** for the Phaedra split (behind `--commit`). Three of three runs with them on broke or went unstable within about one pass; the branch without them was stable and reconstructed best. FSQ itself needs no auxiliary loss. Long-run stability without them is checked by a gate at 3 passes.
  - Shape levels are **(5, 4, 4, 4, 3, 3, 3)** (8,640 codes, 7 channels; latent width 8) instead of (5, 4, 4, 3, 3, 3, 2, 2). The FSQ reference bound cannot centre a 2-level channel; the quantizer code is unchanged and still tested against the references at Phaedra's own levels.
  - Per-scale factor start values use the RMS of the residual, not its standard deviation.
  - Per-scale factors are **tracked**, not learned: an exponential moving average (decay 0.99) of each scale's residual RMS per code, so each FSQ input keeps its target spread (section 3 already says the factors are set from the measured spread). With commitment off, learned factors got almost no gradient and the coarse residuals drifted into saturation.
  - Encoder output normalized: final RMSNorm without gain and unit-length projection rows, bounding the latent's size.
  - A VAR-style ladder term is added to the loss (weight 1): after each scale, the relative mean squared error between the running sum and the latent, averaged over scales, with the latent gradient-blocked so only the ladder convolutions learn from it. Without it the partial sums drifted far from the latent and Phaedra degraded (v6).
  - Encoder output also scaled BatchNorm-style (divided by the batch RMS per channel with gradient; running RMS at inference; no learnable gain): with tracked factors the latent's size had no gradient and drifted.
  - Encoder output centred BatchNorm-style (batch mean per latent channel subtracted with gradient in training, stored running mean at inference): the latent cannot carry a constant common to all frames; the decoder still can through its own biases. Running statistics decay 0.95.
  - Residuals centred per scale and per latent channel by a running mean (subtracted before quantization, added back after; frozen at inference). The encoder had learned a constant per latent channel holding over 99% of the latent's power, and the 1x2 and 2x4 codes carried 0 bits.

## 12. Build defaults

Each row says how the part relates to the GUST-2 code in `~/gust2` (`vit_ae.py`, `vq.py`, `train.py`), so the build can start from that code. All rows are **default** unless marked decided.

### Model

| Part | Default | Relation to GUST-2 |
|---|---|---|
| Input | 36 field channels plus 2 static channels (land–sea mask, standardized surface geopotential) = 38 | New. GUST-2 had 1 channel. |
| Encoder stem | Two 3×3 convolutions with stride 2: 256×512 → 128×256 → 64×128 | Same pattern as `EncoderStem`, which has three. The third stride moves into the stage step below. |
| Encoder stage 1 | Windowed attention blocks at 64×128, window 8×8, shifted every other block, width about 192, depth 2 | New (this is the Swin part). Block internals as `ViTBlock`. |
| Stage step | One convolution with stride (2, 4) in (latitude, longitude): 64×128 → 32×32. This is where the 8×/16× difference is taken. | New |
| Encoder stage 2 | Global attention blocks at 32×32, width about 512, depth about 10 | Same as the GUST-2 `Transformer` at 32×32 |
| To latent | RMSNorm, then linear to the quantizer's width: 9 channels for the Phaedra split (8 shape, 1 amplitude), 6 for plain FSQ, 16 for bitwise | Same as `Encoder.proj`, with a narrower output than 64 |
| Decoder stage 1 | Linear from the quantizer's width, then global attention blocks at 32×32, width about 768, depth set to reach the parameter target (about 18) | Same as `Decoder.proj` and `Transformer`, larger |
| Decoder stage 2 | Bilinear upsampling by (2, 4) and a 3×3 convolution to 64×128, then windowed blocks, width about 384, depth 4 | New |
| Output head | Bilinear ×2 and 3×3 convolution to 128×256, again to 256×512, concatenate the 2 static channels, two 3×3 convolutions, 36 output channels, no output activation | **Differs** from `DecoderStem`, which uses three strided transposed convolutions. ArchesWeather (arXiv 2405.14527) reported checkerboard artefacts from those, worst near the poles. |
| Block internals | RMSNorm before attention and MLP, query–key normalization, gated SiLU MLP | Same as `ViTBlock` |
| Longitude | Every convolution pads circularly in longitude. Windows shift by rolling, with no attention mask across the longitude seam. | New |
| Latitude | Convolutions pad by repeating the edge row. Shifted windows are masked at the two polar edges. | New |
| Relative position | 2D rotary encoding as in `vit_ae.py`, with longitude frequencies set to whole wavenumbers so the encoding is exactly periodic | Same code, different longitude frequencies |
| Absolute position | A learned embedding added once at the input of each stage, one vector per grid position | New. GUST-2 had none; turbulence is translation-invariant and the globe is not. |
| Parameter targets | Encoder about 30M, decoder about 120M | GUST-2 was symmetric |

Global attention at 32×32 is 1,024 tokens, which is cheap, so only the 64×128 stages are windowed.

### Quantizer

The three quantizers sit behind one interface (latent in; codes, token ids and losses out), so the residual loop, the ladder and the training code do not change between them.

| Part | Default | Relation to GUST-2 |
|---|---|---|
| Phaedra split (default) | The latent is split by channel into 8 shape channels and 1 amplitude channel. Shape: FSQ with levels (5, 4, 4, 3, 3, 3, 2, 2). Amplitude: FSQ with levels (1024,). Each has its own scale factor before quantization. The two quantized parts are concatenated and passed through a learned channel-mixing convolution. Port from `phaedra/fsq_quant.py` and the model code in `github.com/camlab-ethz/Phaedra` (PyTorch, MIT). | **Differs**: GUST-2 uses a learned 512-entry codebook of width 64 with EMA updates |
| Check when porting | The paper says the amplitude is a 1,024-level FSQ; the repository README calls the amplitude path a "continuous layer". Read the code and follow the code. Also take from the code what the scale factors (10 for shape, 0.1 for amplitude in the paper) multiply or divide. | — |
| Plain FSQ (control) | Levels (8, 8, 8, 5, 5, 5), as in the FSQ paper (arXiv 2309.15505, Table 1 and its reference `bound` and `round_ste` code). Codes renormalized to [−1, 1]. No auxiliary loss. | **Differs**, as above |
| Bitwise | Binary spherical quantization: normalize the latent to unit length, take the sign of each of 16 channels, scale by `1/sqrt(16)`. Port class `BSQ` from `infinity/models/bsq_vae/multiscale_bsq.py` in `github.com/FoundationVision/Infinity`. | **Differs**, as above |
| Residual loop | As `MultiScaleVQ.__call__` in `vq.py`: resize the running sum and the encoder output to the scale, quantize the difference, apply that scale's 3×3 convolution, add; after the last scale, resize to the latent grid and apply the shared convolution | Same, with rectangular scale sizes. Infinity's own loop differs (it accumulates at full resolution, has no per-scale convolution, and resizes with area and trilinear modes); we keep the GUST-2 loop for all three quantizers. |
| Resizing | Bicubic in both directions (`jax.image.resize`), with longitude wrap | Same method; the longitude wrap is new |
| Per-scale factor | One learned scalar per scale and per code (shape, amplitude), stored as its logarithm in the quantizer module. The residual is divided by it before quantization and multiplied back after. Start value: set on the first batch so that each code's input has the spread that Phaedra's own scale factors give in its code. | New |
| Gradient | Straight-through | Same estimator |
| Commitment terms | Phaedra split: on, weights 0.25 (shape) and 1 (amplitude). Plain FSQ: off. Bitwise: as in the Infinity code, where the entropy and commitment terms appear to be set to zero in the forward pass; confirm when porting. | GUST-2 has one commitment term at 0.25 |

### Tests against the reference implementations

Each quantizer is checked against the code it was ported from, before any training. The check is on behaviour: the same inputs must give acceptably similar outputs in both a training pass and an inference pass. No released weights are used.

| Pass | What is compared, for the same input latents |
|---|---|
| Training | The quantized output, each loss term the quantizer returns, and the gradient of a fixed scalar of the output with respect to the input (this tests the straight-through step) |
| Inference | The token ids from encoding, and the values from decoding those ids. Decoding the ids must also reproduce the training-pass output. |

| Our quantizer | Reference |
|---|---|
| FSQ core, for levels (8, 8, 8, 5, 5, 5), (5, 4, 4, 3, 3, 3, 2, 2) and (1024,) | The reference code in the FSQ paper (JAX) |
| Phaedra split (shape code, amplitude code, scale factors, channel-mixing step with the same weights copied in) | The quantizer code in `camlab-ethz/Phaedra` |
| Bitwise | Class `BSQ` in the Infinity file above, one component at a time (below) |

- **Tolerance.** Token ids and bits: identical, except where an input lies within 1e-6 of a rounding or sign boundary; those inputs are counted and reported, not failed. Values, losses and gradients: within 1e-5 relative.
- **Inputs.** Fixed random latents in several shapes, plus values at and beyond the quantizer bounds, plus exact zeros.
- **Method.** Run the reference code once in PyTorch, with randomly initialized weights where the reference has any, and save inputs, weights and outputs as fixture files. Our JAX test loads the fixtures, so the test suite does not need PyTorch.
- **Scope.** Only the single-position quantizers are matched. Our multi-scale loop is the GUST-2 loop and is not expected to match Infinity's `MultiScaleBSQ`.

**Bitwise, component by component.** The Infinity file has several code paths, so the whole class may not run as one unit. Each piece is tested on its own:

1. Normalizing the latent to unit length.
2. Taking the sign of each channel, and the `1/sqrt(d)` scaling.
3. The straight-through gradient.
4. Packing bits into a token id, and unpacking an id into bits and code values.
5. The entropy and commitment terms, as functions, whether or not the reference forward pass uses them.
6. Random bit flips: only the flip rate and that the rest of the code is unchanged, because random numbers do not match across the two libraries.

For each piece the fixture records which reference function and which code path produced it.

### Training

| Part | Default | Relation to GUST-2 |
|---|---|---|
| Optimizer | `optax.chain(clip_by_global_norm(0.5), adamw(weight_decay=1e-4))` | Same as `train.py` |
| Learning rate | 1,000 warm-up steps, then constant. First value to try: 1e-4. Then cooldown branches as in section 6. | **Differs**: GUST-2 uses warm-up and cosine decay |
| Gradient clipping | Kept at 0.5. It also limits the effect of the unphysical below-ground winds. | Same |
| Precision | Model cast to bfloat16 for the forward and backward pass, master weights in float32, norms computed in float32 (`_cast_to_half`). The FSQ bound, rounding and the residual loop run in float32. | Same pattern; the float32 quantizer is new |
| Token extraction | Whole encoder and quantizer in float32, fixed batch layout, input always the float16 standardized frame | New rule |
| Multi-GPU | `jax.make_mesh` over the batch axis, as in `train.py` | Same |
| Checkpoints | `eqx.tree_serialise_leaves` per module plus optimizer state and `training_state.json`, with the step, the data position and the random key added | Same format, more state. No EMA state. |
| Logging | Weights & Biases, project `gust3-tokenizer`, with group and resume id as in `train.py` | GUST-2 used `gust2-vqvae` |
| Loader | Uniform random frames from the float16 shards (frames 12 to 508,439) through `np.load(..., mmap_mode="r")`; several worker processes; each read followed by `posix_fadvise(DONTNEED)` or done with direct I/O | New. Without the cache handling, many workers stall the node (seen during the repack). |
| Augmentation | None | Same |
| Weight averaging | None. The cooldown branches replace it. | — |
| Precipitation on output | When converting back to metres: clip the transformed value at zero, then `1e-5 * (exp(v) − 1)` | New |

### Details pinned so the builder does not have to guess

| Detail | Default |
|---|---|
| Resizing with longitude wrap | Tile three copies of the array in longitude, resize once, keep the middle third. This is exact for any size ratio, including the odd sizes in arms A and C (13×26 and so on). Latitude is not wrapped. |
| Window shift | Half a window in both directions, by rolling. Longitude: no mask. Latitude: rows rolled in from the other pole are masked from the rest of their window (the standard Swin mask, on latitude only). |
| Rotary frequencies in longitude | Angle `2π·m·j/W` for column `j` on a grid of width `W`, with whole wavenumbers `m` spaced geometrically from 1 to `W/2` (rounded; repeats allowed). Latitude keeps the GUST-2 frequencies. |
| Stage-step convolution | Kernel equal to its stride, (2, 4) |
| Static channels | Land–sea mask as supplied (0 to 1). Surface geopotential standardized by its own mean and standard deviation over the grid. |
| Area weights | cos(latitude), scaled to mean 1; used in the loss and in every metric |
| Spectrum metric | Power spectrum from a Fourier transform along longitude for each latitude row, averaged over rows with the area weights, per channel. Logged as the ratio of reconstruction to truth by zonal wavenumber. (Spherical harmonics can replace it later; this needs no extra library.) |
| Tail quantiles | Pooled over all grid points and evaluation frames, area-weighted, per channel, in physical units |
| Evaluation frames | Validation years at 00, 06, 12 and 18 UTC (5,840 frames) for routine logging. Test years only for the tokenizer that is finally chosen. |
| One pass | 508,428 frames seen, whatever the batch size |

### Choices that are still the builder's

These change the model, not only the code. Each has a default above, but none has been tested.

1. **How the split quantizer meets the scale ladder.** Phaedra uses its two codes at one resolution with no ladder, and its own two-stage residual variant did worse than the parallel split. VAR's ladder uses a learned codebook and Infinity's a bitwise quantizer. Two codes per position at every scale of a residual ladder, with a learned factor per scale and per code, is our own design. The code-usage and per-scale diagnostics of section 9 are the test, and they should be looked at in the first hour of the first run. The plain-FSQ control and the bitwise quantizer are the fallbacks.
2. **Exact widths and depths.** Only the parameter targets are fixed.
3. **The loader.** A batch of several hundred frames is several gigabytes of random reads per step. Its design decides whether the GPUs wait for data.

### Checks before the first real run

1. Parameter counts are near 30M and 120M.
2. The model overfits one batch.
3. The same frame gives the same tokens across two runs, two batch sizes and one versus four GPUs, in the float32 extraction path.
4. A decoded frame, converted to physical units, is compared with `eval_raw_f32` for the right channel order and orientation.
5. Longitude wrap: rolling the input in longitude by one latent cell (16 grid columns) and rolling the static fields with it changes the output only through the absolute position embedding. With that embedding set to zero the output rolls exactly.
6. The timing run: frames per second against batch size on one and on four GPUs. This sets the batch size.

### Not part of the tokenizer build

- **Decoding from coarse scales only** (wanted for H2). The decoder here is trained on all scales. A decoder for partial sums can be trained later on the frozen tokens.
- **Diffusion decoder.** Later, on the frozen tokens, only if the metrics call for it.
- **A plain-ViT control tokenizer** for H3. Not decided.
- **The transformer's output for two codes per position** (shape, then amplitude given shape), and a bitwise output if the bitwise quantizer is used. This belongs to the transformer sheet.

## 13. Environment and working practices

| Topic | Rule |
|---|---|
| Packages | Use `uv` (`uv venv`, `uv pip install`), not plain `pip` |
| PyTorch | Installing PyTorch is fine. It is needed to run the reference quantizers and make the test fixtures; a CPU build is enough for that. The model itself is JAX and Equinox. |
| Environment on the node | `/opt/dlami/nvme/gust3/venv` (Python 3.12, made with `~/.local/bin/uv`). Set `UV_CACHE_DIR` and `UV_PYTHON_INSTALL_DIR` to folders under `/opt/dlami/nvme/gust3` so nothing is written to the root disk. |
| Where to write on the node | Only under `/opt/dlami/nvme/gust3`. Never the root disk or `/home/ubuntu`. Do not touch other projects' files or processes. |
| Weights & Biases | The login is on the local workstation. The node has none. The user puts the credentials on the node when needed; do not copy them there without being asked. The `ubuntu` account on the node is shared with other people, so do not rely on a login found there. |
| Git | Identity `bigpseud <195216984+bigpseud@users.noreply.github.com>`. Clone with `git@github.com:...` addresses, not https. |
| Bulk data | Globus, not rsync. Small files (scripts, statistics) can go by `scp`. |
| Node commands | Reading state is fine. Starting jobs, stopping jobs and editing files on the node need the user's agreement for that task. |
| Large reads on the node | Drop file-cache pages after reading or use direct I/O (section 12, loader). |

