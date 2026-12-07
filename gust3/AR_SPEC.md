# GUST-3 AR model: reproducing GUST on ERA5 v9 tokens

Draft of 2026-11-19. Goal: rerun GUST's dynamics-model results on the single-id ERA5 tokenizer
(`v9_B_fsq4375_final/pass_010`, tokens in `$G/tokens/v9_fsq4375_pass010`).

## What is reproduced

| GUST result | ERA5 version |
|---|---|
| Cold sampling bands, hot sampling fuzzes, emitted-token entropy drains when cold | temperature sweep of rollouts from 2017-01-01 00 UTC; decoded spectra and maps |
| Marginal-entropy calibration: solve one T from the finest two scales' emitted-token entropy, 250-step diagnostics | same solver, target `H_data` from train tokens (season-matched if needed, below) |
| A teacher-forced step cannot set T | GUST's single-step calibration on val pairs against the rollout solve |
| Two scaling laws: teacher-forced CE keeps falling with size, rollout statistics saturate | five model sizes, val CE against rollout EMD / spectral error at each size's best T |
| Calibrated rollout sits on the tokenizer floor | rollout spectra and per-channel distributions against decoded truth tokens |

Later phase, not started: continuous and pushforward baselines; ensemble-mean comparison; concentration.

## Model: GUST's, ported unchanged

Code: `gust3ar/`, copied from `~/gust2` HEAD `4550f57` plus its uncommitted KV-cached generator
(diff kept in `gust3ar/_gust_uncommitted.diff`).

- **Copied verbatim:** `nsp_model.py` (transformer, expansion heads, masks, cached generation), `samplers.py`, the loss / train step / checkpointing of `train_nsp.py`, and `make_predict_and_loss` of `eval_single_step.py`.
- **Recipe:**
  - per-position support mask, 10% same-position substitution noise, 2 refinement layers;
  - per-scale CE weighted 1/log(n_k+1);
  - AdamW, warmup to peak then cosine to 1%, clip 1.0, weight decay 1e-4;
  - batch 64 and LR 1e-4 (GUST's sc1941 setting, the closest sequence length).

Differences from GUST, all forced by the tokens:

1. **Rectangular ladder** 1×2 … 16×32, 32×32 (1,706 tokens; sequence 1,792 + 768 = 2,560 with padding; GUST sc1941: 3,072). GUST's code already handles (h, w) scales. RoPE coordinates and bilinear upsampling are per axis. RoPE is not periodic in longitude (as in GUST).
2. **Frozen codebook = FSQ code vectors** (5-dim, levels 7,5,5,5,5, values in [-1, 1]); GUST used its 512-dim VQ codebook. Same vector for an id at every scale, as in GUST.
3. **Vocabulary is all 4,375 ids** (no compact remap). Per-position support from train is nearly full (median 4,210–4,362 codes per position), unlike GUST's VQ, so the per-position mask constrains little.
4. **Data:** pairs are consecutive 6-hourly frames, train split only (frames 12–508,440, 84,737 pairs). Validation CE on the val split (2,919 pairs) at each checkpoint.

## Token statistics (done, `scripts/token_stats.py`)

Output on the node: `$G/analysis/v9_token_stats/`.

- **Train against val:** marginal entropy of the finest two scales is 8.108 (train) against 8.104 (val) nats. JS divergence at the finest scales is ≤ 6e-4 bits, against GUST's 1.5e-2 bound.
- **Seasonality:** the finest-two mean is 8.115 in DJF and 8.095 in JJA. Over 250-step windows in val it ranges from 8.069 to 8.109. With GUST's response slope of 0.45–0.62 nats per unit T, that is a T error of at most ~0.08. A season-matched target removes it.
- **Coarse scales are not stationary:** 1×2 entropy varies by decade, a climate trend. The calibration uses only the finest two scales.
- **Support:** 0.05–1.4% of val tokens fall outside the train per-position support (1.4% at 1×2). GUST's evaluation excludes them from the CE and counts them as OOD.

## Cost (measured on GPUs 0–3, batch 64)

| Model | Params | Steps/s | Per pass over the data (1,324 steps) |
|---|---|---|---|
| GUST s73 shape (7 layers, 768 wide) | 84M | 2.80 | 7.9 min |
| D/P ≈ 0.54 anchor (10 layers, 1,280 wide) | 272M | 1.19 | 18.5 min |

- GUST trained 400 epochs on 20k frames, about 8.0M samples (125k steps at batch 64). The same number of samples here is 94 epochs: 12 h at 84M and 29 h at 272M.
- GUST's sc1941 architectures come out at 39, 57, 84, 128 and 153M here, because the 4,375-way heads are larger. Sample-matched, the five need about 65 h on GPUs 0–3.

## Decisions (user, 2026-11-19)

1. **Unforced, exactly GUST.** No time input. The model sees only the previous frame's tokens.
2. **Rollouts of 360 steps** (90 days at 6 h). They start from 2017-01-01 00 UTC, the first validation frame. GUST's 250-step diagnostics fit inside.
3. **Train each size until validation cross-entropy stops dropping.**
   - GUST's fixed cosine can't do this, because cross-entropy keeps falling while the learning rate decays.
   - Instead, the learning rate is held constant at 1e-4 after 1,000 warmup steps. Validation cross-entropy is measured every epoch on 1,024 evenly spaced val pairs.
   - Plateau: improvement below 0.1% per epoch, averaged over 3 epochs.
   - The run then does a cosine cooldown to 1% over 20% of the steps done (at least 2 epochs) and stops.
   - `--schedule cosine` keeps GUST's schedule.
4. **Sizes: GUST's sc1941 shapes, smallest first** (s31, s48, s73, s113, s139). After each size, run a temperature sweep of rollouts. Stop the sweep when the rollout metric at the best T worsens with size (the smile), while cross-entropy keeps falling.

## Pipeline

- **Train:** `bash scripts/runs/ar_launch.sh <size>`. Output in `$G/ar/v9nsp_<size>/`; the console log is `$G/ar/v9nsp_<size>.log`. Checkpoints:
  - the rolling checkpoint is in the run directory itself;
  - `plateau/` is saved at the start of the cooldown;
  - `final/` is saved at the end;
  - `val_ce.jsonl` has one line per epoch.
- **Sweep:** `bash scripts/runs/ar_tsweep.sh v9nsp_<size> 360 128`.
  - Rollouts at T 0.5–3.0 run on GPUs 0–3, about 1 minute each.
  - `gust3ar.score` then runs one rollout per GPU.
  - Scoring decodes about 30 frames/s per GPU, about 25 minutes for 128 × 360 frames.
  - A `shard_map` decode over 4 GPUs crashed with `CUDA_ERROR_ILLEGAL_ADDRESS`, so the scorer uses one GPU per process.
- **Calibration:** `python -m gust3ar.calibrate --sweep <dir> [--steps 250 --traj 1]`, GUST's solve on the finest two scales. It uses both an all-year target and a season-matched target.

## Results

### s31 (39M), `$G/ar/v9nsp_s31`

**Training:**
- The plateau rule fired at epoch 16 (21,184 steps), with validation cross-entropy at about 21.0.
- The cooldown ran to step 25,420.
- Final validation cross-entropy is **20.32** on all val pairs (`val_ce_all.json`). The 19.75 in the training log used only 1,024 pairs from 2017, because of a selection bug, since fixed.
- Training took 80 minutes on GPUs 0–3.

**Temperature sweep** (128 × 360 steps from 2017-01-01, `tsweep_h360_n128/`). Every metric is the median over channels.

| T | 0.5 | 0.8 | 1.0 | 1.2 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|---|---|
| EMD against ERA5 (floor 0.018) | 0.065 | **0.056** | 0.058 | 0.065 | 0.076 | 0.118 | 0.123 | 0.114 |
| spectral error, k 1–24 | 0.214 | 0.140 | 0.160 | 0.160 | 0.146 | 0.148 | 0.141 | 0.131 |
| power at k > 24 / floor | 0.77 | 0.78 | 0.76 | 0.78 | 0.81 | 0.85 | 0.93 | 0.98 |
| finest-two entropy gap (nats) | −1.03 | +0.10 | +0.09 | +0.06 | +0.06 | +0.11 | +0.16 | +0.19 |

**Findings:**
- **EMD against T has GUST's U shape.** Cold sampling makes zonal bands: at T 0.5, u850 becomes smooth zonal jets and precipitation smears out. Hot sampling scatters precipitation into speckle. Spectral error keeps improving as T rises while EMD doubles, which is GUST's warning about metrics.
- **The calibration read is T\* = 0.77.** It is the same with the all-year and season-matched targets, and from a single 250-step trajectory (0.78). That is at the EMD minimum (0.8).
- **Unlike GUST, the entropy response is flat between T 0.8 and 3.0** (about 0.05 nats per unit T), then falls by 1 nat below 0.8. FSQ's near-uniform marginal (8.11 of a possible 8.38 nats) leaves the statistic little headroom.
- **Teacher-forced temperature** (`tf_calib.json`, 256 pairs): the model is over-dispersed at the fine scales, with H(T=1) above the cross-entropy. T_fine = 0.88 and T_k = 0.84–0.93 from 4×8 up. Close to the rollout read here, so this model does not reproduce GUST's "a single step can't set T".
- **z500 power at k 3–20 sits 0.4–0.8 of the floor at every T.** No temperature fixes that synoptic-scale deficit.

### s48 (57M), `$G/ar/v9nsp_s48`

**Training:** the plateau rule fired at epoch 16, the same epoch as s31, and the run also ended at step 25,420. Final validation cross-entropy on all pairs is **19.72**, 3.0% below s31.

**Temperature sweep:**

| T | 0.5 | 0.8 | 1.0 | 1.2 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|---|---|
| EMD against ERA5 | 0.142 | 0.088 | 0.088 | **0.082** | 0.091 | 0.115 | 0.122 | 0.113 |
| spectral error, k 1–24 | 0.297 | 0.158 | 0.129 | 0.139 | 0.146 | 0.138 | 0.133 | 0.124 |
| finest-two entropy gap (nats) | −3.24 | −0.77 | −0.06 | −0.05 | +0.04 | +0.13 | +0.19 | +0.21 |

**Findings:**
- **The calibration read is T\* = 1.37** with the all-year target, 1.40 season-matched, and 1.41 from one 250-step trajectory. The EMD minimum is at 1.2, and the read lies between 1.2 and 1.5 (EMD 0.082–0.091).
- **The larger model collapses harder when cold.** The gap at T 0.5 is −3.2 nats (s31: −1.0), so it needs a warmer T, as GUST found when moving to more confident models.
- **Teacher-forced temperature is T_fine = 0.92**, colder than the rollout read (1.37) and the EMD optimum (1.2). This is GUST's "a single step can't set T", now visible at s48.
- **The best rollout is worse than s31's** (EMD 0.082 against 0.056), while cross-entropy fell 3%. That is GUST's two scaling laws already, though with one start date and 90 days the EMD difference has no error bar yet.
- **Caveat:** the plateau rule may be firing on noise. Per-epoch validation cross-entropy at constant LR moves by ±2% (s31 went from 20.99 to 21.18), and both sizes stopped at the same epoch.

## Retrain with GUST's optimizer and schedule (user, 2026-11-20)

**What was wrong with the first runs (s31/s48/s73 above):**
- **Stopping rule:** the plateau rule watched the 1/log(n_k+1)-weighted loss. In that loss the 2-token 1×2 scale has weight 2.5, and it overfits from about epoch 5. Its rising validation cross-entropy masked fine scales that were still improving about 2% per epoch.
- **Inference precision:** rollouts, validation cross-entropy and the teacher-forced temperature ran in bfloat16. GUST ran inference in float32. At T 1.0, s48's finest-two emitted entropy was 0.016 nats lower in float32.

The first runs are kept as `v9nsp_s*`.

**The new protocol** (runs `v9nsp_cos_<size>`, queue `scripts/runs/ar_queue.sh 160 40 cos s31 s48 s73 s113 s139`):

- **Optimizer and schedule from GUST's `train_nsp.py`:**
  - AdamW, weight decay 1e-4, clip 1.0;
  - linear warmup over min(1000, total/10) steps, then cosine to 1% of peak;
  - mixed precision: bfloat16 forward and backward, float32 master weights.
- **Batch 160 for every size** (40 per GPU on GPUs 0–3), the largest that runs for s113 and s139. Peak learning rate is 2.5e-4, from GUST's linear rule (64 → 1e-4, 128 → 2e-4). 40 epochs (21,160 steps).
- **Memory:**
  - XLA's memory analysis of one compiled step: s139 needs 120.6 GiB per GPU at batch 160 and 126.6 at 192; s113 needs 123.3 at 160.
  - The pool has to be preallocated (`XLA_PYTHON_CLIENT_PREALLOCATE=true`). Without it, device 0's growing pool fragments, it fails a ~96 GiB request, and the other ranks hang in the NCCL clique.
  - The queue kills a run whose log is idle for 20 minutes.
- **Inference is float32 throughout:**
  - rollouts and teacher-forced temperature at JAX's default precision, as GUST;
  - validation cross-entropy in float32, reporting GUST's per-token cross-entropy (the quantity in its scaling figure) next to the weighted one;
  - decoding at highest precision, as the token extraction.
- **After each size, `ar_eval.sh` runs on the free GPUs:**
  1. the temperature sweep;
  2. the calibration read;
  3. the rollout at T\* (rounded to 0.01), scored, for GUST's regret;
  4. the teacher-forced temperature;
  5. validation cross-entropy on all pairs.

**Measured speed:** s31 2.6 steps/s, s113 1.0 steps/s.

### cos s31 (39M), `$G/ar/v9nsp_cos_s31`

**Training:** 40 epochs in 2h20m. Validation cross-entropy is 5.383 per token (25.53 weighted). Per scale:

| Scale | 1×2 | 2×4 | 4×8 | 8×16 | 16×32 | 32×32 |
|---|---|---|---|---|---|---|
| validation | 5.12 | 3.46 | 2.15 | 3.34 | 5.04 | 5.93 |
| training, last step (with substitution) | 0.09 | 0.87 | 2.81 | 4.31 | 5.71 | 6.28 |

The coarse scales are memorized; the fine scales are not.

**Temperature sweep:**

| T | 0.5 | 0.8 | 1.0 | 1.2 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|---|---|
| EMD (floor 0.018) | 0.093 | 0.098 | 0.107 | **0.059** | 0.077 | 0.126 | 0.122 | 0.120 |
| spectral error, k 1–24 | 0.324 | 0.317 | 0.263 | 0.128 | 0.125 | 0.140 | 0.128 | 0.126 |
| power at k > 24 / floor | 0.54 | 0.55 | 0.62 | 0.79 | 0.82 | 0.93 | 0.99 | 1.07 |
| finest-two entropy gap (nats) | −2.23 | −1.28 | −0.52 | −0.01 | +0.06 | +0.15 | +0.20 | +0.22 |

**Calibration:**
- The read is T\* = 1.25 with the all-year target and 1.28 season-matched. One 250-step trajectory gives 1.29.
- The rollout at T\* = 1.25 scores EMD 0.0591, against the sweep minimum of 0.0588: **regret 0.0003**.

**Teacher-forced temperature:** T_fine = 0.93. Between T 0.8 and 1.0 the sweep EMD is about 0.10, so setting T from a single step would cost about 0.04 EMD. This is GUST's "a single step can't set T".

**Recipe check:** substitution noise and masks are mechanically GUST's, but this tokenizer's per-position support is nearly full: a median of 4,210–4,362 of 4,375 codes at every scale. GUST small-sc1941 had medians of 1, 5, 42, 256, 816, 1,634 and 2,077 of 2,273 from 1×1 to 32×32. So the mask restricts little here, and a substitution draws an almost arbitrary code, most consequentially at the coarse scales.

### cos s48 (57M), `$G/ar/v9nsp_cos_s48`

**Training:** validation cross-entropy is **5.109 per token**, 5.1% below s31's 5.383. Per scale:

| Scale | 1×2 | 2×4 | 4×8 | 8×16 | 16×32 | 32×32 |
|---|---|---|---|---|---|---|
| validation | 5.64 | 4.45 | 1.91 | 2.96 | 4.67 | 5.70 |

The coarse scales (1×2, 2×4) are worse than s31's: more memorization.

**Temperature sweep:**

| T | 0.5 | 0.8 | 1.0 | 1.2 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|---|---|
| EMD | 0.095 | **0.064** | 0.088 | 0.077 | 0.081 | 0.122 | 0.124 | 0.113 |
| gap, 128 trajectories × 360 steps | −1.37 | +0.039 | +0.008 | −0.015 | +0.054 | +0.157 | +0.204 | +0.227 |
| gap, 1 trajectory × 250 steps | −1.68 | −0.077 | −0.069 | −0.045 | +0.039 | +0.143 | +0.191 | +0.213 |

**Calibration:**
- **Full solve: T\* = 0.79.** The running maximum crosses zero between 0.5 and 0.8.
- **The rollout at 0.79 scores EMD 0.0585**, below every sweep point. The sweep at T 0.8 gave 0.0637 for nearly the same T, so EMD noise at a single start date is about 0.005.
- **The 250-step diagnostic solves to 1.36**, which disagrees with the full solve. From T 0.8 to 1.5 the gap stays within ±0.08 nats and is not monotone, so the read is ill-conditioned anywhere in that range.
- **This is not GUST's behaviour.** There, a single 250-step trajectory landed within 0.05 of the full solve on every sc917 and sc1941 cell.

**Teacher-forced temperature:** T_fine = 0.96.

**Scaling so far:** cross-entropy fell 5.1% from s31 to s48. Best rollout EMD stayed at 0.059 (s31) against 0.059–0.064 (s48), flat within the noise. The two-scaling-laws pattern is emerging, but it needs error bars from several start dates.

## Calibrated rollouts use the ceiling read (user, 2026-11-20)

`gust3ar/ceiling.py`; `scripts/runs/ar_ceiling.sh` runs the read and the calibrated rollout.

**The rule:**
1. **Target:** per scale, the entropy of the training tokens pooled over positions, on consecutive non-overlapping 250-frame windows of the training record, averaged over the windows (338 windows). It is cached in `$G/analysis/v9_token_stats/ceiling_target_w250.json`.
2. **Probe:** one free-running trajectory (seed 42) from 2017-01-01 00 UTC for 250 steps, every scale at temperature T.
3. **Criterion:** the largest gap over the finest three scales (8×16, 16×32, 32×32).
4. **Search:** probe at T = 1, then step by 0.2 up if the criterion is negative, down if positive. At the sign change, interpolate linearly between the two bracketing probes to get T\*.
5. **Deploy:** 128 trajectories × 360 steps at the exact T\* (rounded to 0.001), scored against ERA5.

The paper's read (`gust3ar.calibrate`) and its rollout at T\* are kept for comparison.

**s31:**
- The ceiling read is T\* = 0.968, from 2 probes and 500 frames.
- At T 1.0 the finest scale is above its windowed target (+0.13 nats) while 16×32 and 8×16 are below (−0.17, −0.43), so the criterion is already positive at T 1.
- The paper's read is 1.25, and the Jan sweep optimum is 1.2.
- The calibrated rollout at 0.968 scores EMD 0.0986 (the paper's read at 1.25: 0.0591; the Jan optimum: 0.0588 at T 1.2). Over 360 steps its finest two scales drain to 0.74 nats below the data, and spatial variance falls to 0.86 of the floor.

**s48:** T\* = 0.754 from 3 probes (criterion +0.015 at T 1.0, +0.237 at 0.8, −0.80 at 0.6). The calibrated rollout scores EMD 0.0612 (the paper's read at 0.79: 0.0585; the Jan sweep at T 0.8: 0.0637).

**Seed repeats** (the same read with probe seeds 43–46; `$G/ar/<run>/ceiling_seed*.json`):

| seed | 42 | 43 | 44 | 45 | 46 |
|---|---|---|---|---|---|
| s31 T\* | 0.97 | 1.18 | 1.20 | 1.00 | 1.20 |
| s48 T\* | 0.75 | 1.21 | 1.03 | 0.72 | 1.03 |

- At T 1.2, every s31 probe sits within ±0.02 nats of the target on all three fine scales. At T 1.0 the gap ranges from +0.01 to −1.25 depending on the seed: some trajectories drain and some do not.
- On s48 the criterion stays within ±0.07 of zero from T 1.0 to 1.4. The pooled marginal entropy saturates near the data's, because the FSQ support is nearly full at every position. So the sign at T 1 is set by the seed.
- When the T 1 probe lands slightly positive (seeds 42 and 45), the search steps colder. It then interpolates toward the drain cliff, giving 0.72–1.0 instead of 1.03–1.2.
- With one probe trajectory, the read's T\* spreads over 0.97–1.20 on s31 and 0.72–1.21 on s48.

**Checked against GUST's `calibrate_schedule.py --rule equal --criterion ceil3 --target window`** (`~/gust2/calibrate_schedule.py`). The solve is the same:
- same target: 250-frame non-overlapping windows over the whole training record (338 windows);
- same probe: validation frame 0 (= 508440), seed 42, 250 steps, the same key split;
- same criterion (the largest gap over the finest three trainable scales; every v9 scale is trainable);
- same search: T 1 start, 0.2 steps, sign-change interpolation, T\* rounded to 0.001.

Its `per_scale_temp` with every T_k = T computes `categorical(key, logits / T)`, the same as our ancestral sampler. Differences that do not touch T\* when a bracket is found:
- its extra seeds are scored but never enter the solve;
- it runs a 2,000-step stationarity probe at T\*, report only, which we do not run;
- with no bracket it returns the last probe, with T bounds 0.4–4.4; we return none, with bounds 0.1–6.0.

## Spectral metrics (user, 2026-11-21): KE spectrum and tendency spectra against the tokenizer floor

The user's primary metric is the time-averaged KE spectrum, as in the paper's LUCIE figures, scored against the tokenizer floor, not ERA5.
- `gust3ar/ke_spectra.py` computes E(k) = ½(P_u + P_v) from the stored zonal power, from all 128 trajectories, for each level and as a mass-weighted column over 200–1000 hPa. It reports rel L2 = ‖E_roll − E_floor‖/‖E_floor‖ over k ≥ 1.
- `gust3ar/spectra.py` (one decode pass, 16 trajectories) stores latitude-resolved power and 6 h tendency power for the rollout, floor and truth.
- `gust3ar/spectra_report.py` cuts bands (global, tropics 20S–20N, NH and SH midlatitudes 30–60). It reports rel L2 and the ratio of rollout to floor tendency power at three ranges: planetary k 1–3, synoptic 4–15, sub-synoptic 16–24.

**Column KE rel L2 against the floor, Jan sweep (best T); and 4-date mean ± sd at the best T:**

| size | CE/token | best T | Jan | 4-date |
|---|---|---|---|---|
| s31 | 5.383 | 1.2 | 0.160 | 0.193 ± 0.044 |
| s48 | 5.109 | 1.2 | 0.164 | 0.182 ± 0.041 |
| s73 | 4.948 | 1.2 | 0.132 | 0.164 ± 0.043 |
| s113 | 4.822 | 1.2 | 0.091 | 0.113 ± 0.026 (T 0.8–1.0) |
| s139 | 4.739 | 1.0 | 0.082 | pending |

**Global column-KE tendency ratio (rollout ÷ floor) at T 1.2, planetary / synoptic / sub-synoptic:**
s31 1.95/1.09/0.87; s48 2.03/1.07/0.86; s73 3.02/1.29/0.86; s113 2.54/1.11/0.90; s139 2.51/1.10/0.90.
- Sub-synoptic reproduces GUST: cold rollouts are too slow (0.3–0.5), hot ones too fast (2–2.5), and the crossing is near T 1.2–1.5 at every size.
- Planetary is too fast at every T and every size. The minimum over T is about 1.7–2.4, and it does not improve with size.
- Tropics: the tendency ratio is about 3 at every range at T 1.2. SH midlatitude power error (0.27–0.31) is about 1.5× the NH's and does not improve with size.

**Calibration reads at s113 and s139.** The paper read has no bracket on s113: g is already positive at T 0.5. On s139 it gives 0.87. The ceiling read gives 0.29 (s113) and 0.60 (s139); its criterion rises as T falls and only turns negative far below the KE optimum (T 1.0–1.2). For these models the finest scale's pooled marginal is above the data's even at T 0.5 (s113: 8.11 vs 7.93). The teacher-forced read (1.01) lands next to the KE optimum.

**s139 start-date error bars (complete 13:22 UTC Nov 21).** Column KE rel L2 against the floor, 4-date mean ± sd at each size's best T: s31 0.193 ± 0.044, s48 0.182 ± 0.041, s73 0.164 ± 0.043, s113 0.113 ± 0.026, s139 0.106 ± 0.031. The curve flattens between s113 and s139 while CE still falls (4.822 → 4.739).

**The LUCIE supplement's own convention** (`TACS-float-type/lucie_share/lucie_tokens`, `scripts/lucie_figures.py` RolloutScore and `diagnostics.spectrum_metrics`; implemented in `gust3ar/lucie_metrics.py`):
- KE = ½(P_u + P_v) of the standardized u, v at one level (σ 0.34; our analogue is 300 hPa);
- one-sided power |rfft|²/W², with k = 0 (the zonal mean) included and Nyquist dropped;
- cos-lat weighted; rel L2 against the reference.

The floor scores 0.014 against ERA5. Best-T Jan values against the floor: s31 0.075 (paper read), s48 0.073, s73 0.066, s113 0.063, s139 0.045. k = 0 is matched well and dominates the norm, so this version is about half our k ≥ 1 column number. The Fig. 10 analogue (t1000, v300; state and 6 h tendency; full globe and |lat| 35–61) is in `$G/ar/plots/lucie_fig10_<run>.png`.

## The LUCIE supplement models at 90 days, with the ceiling read (2026-11-21)

Source: `github.com/ZachariahSWS/lucie_share` release tar (tokenizer, r1_s6, r3_s0, r6_s0). Everything ran locally on an RTX 5090 with their package and CLI (`lucie_figures.py rollout --score`; bf16, seed 0).
- **Control.** r3_s0 at T 0.87, 128 × 1,460 steps: KE rel L2 vs data 0.231, EMD 0.046 (published 0.246, 0.048).
- **Ceiling read** (`scripts/lucie/ceiling_lucie.py`, fp32, seed 42, from val frame 0). Paper read in brackets.

  | model | ceiling T\* | seeds 43–46 | paper read |
  |---|---|---|---|
  | r1_s6 | 0.831 | 0.76–0.83 | 0.982 |
  | r3_s0 | 0.806 | 0.77–0.81 | 0.87 |
  | r6_s0 | 0.790 | 0.79–0.89 | 0.983 |

  bf16 probes agree within 0.015. The read is set by 3×6, the coarsest of the three read scales.
- **90-day runs** (`scripts/lucie/run90.sh`, `score90.py`): 128 × 360 steps, starts 0/360/720/1080 of the val year, against the same-window floor in their KE convention. The 90-day floor itself is 0.12–0.17 from their 1-year ERA5 reference, so 1-year references can't score 90-day runs.

  | model | best T | KE vs floor, mean ± sd over 4 starts | ceiling read | paper read |
  |---|---|---|---|---|
  | r1_s6 | 0.7 | 0.252 ± 0.068 | 0.265 ± 0.030 | 0.303 ± 0.023 |
  | r3_s0 | 0.9 | 0.254 ± 0.026 | 0.301 ± 0.054 | 0.262 ± 0.037 |
  | r6_s0 | 0.9 | 0.273 ± 0.061 | 0.299 ± 0.116 | 0.287 ± 0.037 |

  The KE curve is flat across these three sizes. It is also shallow in T: from T 0.7 to 1.4 every value is within about 2 start-date sd of the best.
- **V0.34 tendency** (rollout ÷ floor, globe; k 1–3 / 4–12 / 13–24): about 8–15 / 4–5.5 / 2–3 at every T. This matches their published 10-year stats (planetary V tendency 32.8 against state power 41). Their models resample the planetary pattern almost every step.
- **Against v9 in the same convention:** best-T KE300 vs floor is 0.045–0.08 (Jan) and about 0.085–0.12 (4 starts). Tendency ratios are about 2–3 / 1.1 / 0.9.
- Caveat: these checkpoints are the best of 9 seeds per size, and the models have no seasonal clock.

## One-year rollouts (2026-11-22)

1460 x 6 h steps. Code: `scripts/runs/ar_year.sh`, `gust3ar/year_report.py`; `scripts/lucie/run90.sh` and
`score90.py` with `STEPS=1460`. Results: `analysis/year/`, `analysis/lucie/y1/`.

- v9: all five sizes, 32 trajectories from 2017-01-01, T 0.8 / 1.0 / 1.2 and each size's ceiling T*, scored
  against the same-window floor (the val split covers 2017-2018). Spectra from 8 trajectories.
- LUCIE: r1_s6, r3_s0, r6_s0, 128 members, starts 0 / 360 / 720 / 1080, T 0.7 / 0.8 / 0.9 / 1.0 / 1.2 plus
  their read and the ceiling read. Their val set is one year, so every start's floor is the whole val year
  (wrapped). Floor vs their 1-year ERA5 reference: 0.040, so the "vs 1-yr ERA5" column is usable here.
  The control cell r3_s0 T 0.87 gives 0.232 vs ERA5 (published 0.246).

**Neither model has a seasonal clock, and neither follows the seasons.** Global-mean t2m, t850 and z500 of
the v9 rollouts at T 1.2 stay at their January values all year (correlation with the floor's annual cycle
about 0); colder runs drift once to a warmer state and stay. A one-year error against a same-window floor
therefore includes the missing seasonal cycle. Quarter 1 (steps 1-365) is the clean dynamics number.

v9, column KE rel L2 vs floor (best of the four T; T 1.2 is the top of the grid and wins for 4 of 5 sizes):

| size | year | Q1 | Q2 | Q3 | Q4 | KE300 (LUCIE conv.) year | ceiling T* | at ceiling T* |
|---|---|---|---|---|---|---|---|---|
| s31 | 0.170 (T 1.2) | 0.161 | 0.191 | 0.171 | 0.250 | 0.176 | 0.968 | 0.552 |
| s48 | 0.207 (1.2) | 0.164 | 0.250 | 0.236 | 0.258 | 0.176 | 0.754 | 0.371 |
| s73 | 0.269 (1.2) | 0.135 | 0.238 | 0.307 | 0.455 | 0.170 | 1.167 | 0.364 |
| s113 | 0.156 (0.287) / 0.159 (1.2) | 0.183 / 0.084 | | | | 0.143 (T 1.0) | 0.287 | 0.156 |
| s139 | 0.167 (1.2) | 0.088 | 0.223 | 0.240 | 0.204 | 0.161 | 0.601 | 0.416 |

- In Q1 the 90-day scaling is still there (0.16 -> 0.09). Over the year it is gone: every size sits at
  0.16-0.27, set by the perpetual January.
- Below T about 1.2, v9 runs lose energy and entropy after the first season: wind variance falls to
  0.5-0.7 of the floor and dH_fine to -1 to -2 by Q2-Q3. The 250-step probe of the ceiling read cannot see
  this, so its T* (0.6-1.0 for 4 of 5 sizes) is 2-3x worse than T 1.2 at one year. s113's T* 0.287 is the
  exception: it holds energy (0.9-1.0) and gets the planetary tendency right (ratio 1.04), and ties T 1.2.
- Tendency (KE col, global, planetary / synoptic / sub-synoptic vs floor) at T 1.2: 2.3-3.2 / 1.1-1.5 /
  0.85-0.92, as at 90 days; s73 is the outlier (9.6 / 2.8 / 0.7). Colder runs reach 6-11 at k 1-3.

LUCIE, KE (V0.34, their convention) rel L2 vs floor, mean of 4 starts (sd <= 0.009 for every cell: the
runs forget their start and the floor is the same year):

| model | best T | best | ceiling read | paper read |
|---|---|---|---|---|
| r1_s6 | 0.7-0.8 | 0.209 | 0.215 (T 0.831) | 0.280 (T 0.982) |
| r3_s0 | 0.9 | 0.212 | 0.272 (T 0.806) | 0.222 (T 0.87) |
| r6_s0 | 0.9 | 0.235 | 0.265 (T 0.79) | 0.253 (T 0.983) |

- Flat with size (0.21 / 0.21 / 0.235), as their published 1-year curve.
- Neither read dominates: the ceiling read wins r1_s6 by 0.065, the paper read wins r3_s0 by 0.05 and
  r6_s0 by 0.012. At one year the start-date sd is small enough that these gaps are real for these
  checkpoints; seed-to-seed spread of the read itself (+-0.03-0.05) is about the same size.
- V0.34 tendency ratio 7-14 / 4-5.5 / 2-3 at every T, as at 90 days.
- Same convention, one year: v9 KE300 vs floor 0.14-0.18 at its best T vs LUCIE 0.21-0.235. v9's numbers are
  32 trajectories from one start; LUCIE's are 4 x 128.

## Climate figures: single-step law vs rollout law, and tendency energy (2026-11-22)

`scripts/plot_climate_scaling.py --lucie analysis/climate/lucie` -> `analysis/climate/plots/`
(`climate_scaling`, `climate_tendency_trace[_planetary|_synoptic|_small]`), numbers in
`analysis/climate/climate_scaling.json`. Inputs: `gust3ar/climate_export.py` (v9, from the one-year
rollouts, `gust3ar/spectra.py --window`, `gust3ar/energy_trace.py`), `scripts/lucie/{val_ce,quarters,trace}.py`
(LUCIE r1/r3/r6, 128 members x 1460 steps from val frame 0, their sampler/decoder; the per-step traces
are 23 MB and gitignored). Rel. L2 over zonal k >= 1 for both datasets (LUCIE's own convention includes
k = 0 and gives 0.18-0.23 where k >= 1 gives 0.32-0.37).

**LUCIE's published single-step law is train-split CE.** `token_ce.json` (reproduced exactly) is the train
split. Held-out (val year) CE per token: r1 6.61, r3 6.51, r6 7.07 (train 6.52 / 6.15 / 4.60). r6 has
train CE about 0 at 1x2, 3x6, 6x12 (memorized coarse scales of the 10-year record); the finest scale
(288 of 388 tokens) still improves on val, 6.71 / 6.65 / 6.52. v9 val CE is held-out and falls 5.38 -> 4.74,
though its coarsest two scales also rise with size (5.12 -> 7.07, 3.46 -> 7.04).

Scaling, each size and metric at its own swept best T per quarter:

| | params | val CE | KE Q1 | KE Q2 | KE tendency Q1 | KE tendency Q2 |
|---|---|---|---|---|---|---|
| v9 s31 | 39M | 5.383 | 0.161 | 0.191 | 0.377 | 0.750 |
| v9 s48 | 57M | 5.109 | 0.164 | 0.250 | 0.281 | 0.396 |
| v9 s73 | 84M | 4.948 | 0.135 | 0.238 | 0.955 | 2.484 |
| v9 s113 | 128M | 4.822 | 0.084 | 0.175 | 0.504 | 0.527 |
| v9 s139 | 153M | 4.739 | 0.088 | 0.190 | 0.445 | 0.566 |
| LUCIE r1 | 4M | 6.613 | 0.333 | 0.317 | 5.28 | 5.43 |
| LUCIE r3 | 14M | 6.510 | 0.360 | 0.351 | 5.57 | 5.72 |
| LUCIE r6 | 129M | 7.068 | 0.326 | 0.368 | 4.20 | 4.30 |

(LUCIE's tendency error falls monotonically with T to the grid edge, 1.2, because hotter runs lose
energy: 0.62-0.75 of the floor.)

Tendency energy over the year (KE tendency energy per 6 h step / the floor's year mean; each size at its
Q1 best-KE T, the T a 90-day read would deploy):

| | T | total | planetary k 1-3 | synoptic | small |
|---|---|---|---|---|---|
| v9 s31 / s48 / s73 / s113 / s139 | 1.2 | 1.14 / 1.14 / 3.00 / 1.24 / 1.25 | 2.0 / 2.1 / 9.1 / 2.6 / 2.7 | 1.1 / 1.1 / 2.7 / 1.1 / 1.1 | 0.88 / 0.87 / 0.74 / 1.12 / 0.74 |
| LUCIE r1 / r3 / r6 | 0.6 / 0.9 / 0.6 | 6.67 / 6.52 / 7.28 | 19.4 / 18.1 / 19.7 | 6.0 / 6.0 / 6.6 | 2.6 / 2.5 / 3.4 |

- LUCIE is 6.5-7.3x the floor's tendency energy from the first month, flat over the year and flat with
  size. v9 at T 1.2 is 1.14-1.26x, flat over the year, and slightly worse with size.
- **The jumpy regime.** v9 trajectories switch, one at a time and abruptly, into a state with about 4x
  the floor's tendency energy (13x at k 1-3). Share of trajectories in it by Q4: T 1.0: s31 100%, s48 25%,
  s73 100%, s113 69%, s139 56%; T 1.2: 19% / 0% / 94% / 0% / 6%. It is the cold collapse (low entropy),
  invisible to a 250-step probe. s73 enters it even at T 1.2: a bad checkpoint.
- Share of v9 trajectories in the jumpy regime by Q4 (Q4-mean tendency energy > 2x the floor), every T:
  s31 T0.8 75%, T0.968 100%, T1.0 100%, T1.2 19%; s48 T0.754 69%, T0.8 75%, T1.0 25%, T1.2 0%;
  s73 T0.8 94%, T1.0 100%, T1.167 100%, T1.2 94%; s113 T0.287 0%, T0.8 100%, T1.0 69%, T1.2 0%;
  s139 T0.601 81%, T0.8 75%, T1.0 56%, T1.2 6%. At the ceiling read's T* it is 69-100% for every size
  except s113, whose T* 0.287 is cold enough to be nearly deterministic and stays out of it.

### Stabilizing s31 and s73 (2026-11-22)

One-year runs at T 1.3 / 1.4 / 1.5 for s31 and s73 (`scripts/runs/ar_year_full.sh`). Share in the jumpy
regime by Q4 and year-mean KE tendency energy / floor: s31 T1.2 19% 1.15x, T1.3 0% 1.27x, T1.4 0% 1.44x,
T1.5 0% 1.64x; s73 T1.2 94%, T1.3 12% 1.29x, T1.4 0% 1.45x, T1.5 0% 1.64x. Hotter removes the collapse
and costs about +0.15-0.2x tendency energy per 0.1 of T; the stable window is narrow.

The trace figure now uses, for every size, the Q1 best-KE T among temperatures with at most 10% of
trajectories jumpy by Q4 (`MAX_JUMPY` in `scripts/plot_climate_scaling.py`): s31 1.3, s48 1.2, s73 1.4,
s113 1.2, s139 1.2 (6%). Year-mean tendency energy / floor: 1.28 / 1.14 / 1.45 / 1.24 / 1.25 (planetary
2.4 / 2.1 / 3.0 / 2.7 / 2.7). In the scaling figure, s73's tendency error at its best T is now
0.49 (Q1) / 0.53 (Q2); ERA5 tendency error across sizes: Q1 0.38 / 0.28 / 0.49 / 0.50 / 0.45,
Q2 0.50 / 0.40 / 0.53 / 0.53 / 0.57. s73's Q1 KE improves to 0.121 at T 1.3.

## Rollout fine-tuning and generation speed (2026-11-22/23)

**Pushforward fine-tune (s73, `gust3ar/finetune_pf.py`)**: 2 sampled steps at T 1.0, loss on (x2^ -> x3) plus
a teacher-forced anchor. At step 1000 the model went jumpy from the first month (tendency 5.5x floor at
T 1.2 vs 1.2x for the base; 100% of trajectories jumpy). With a sampled unroll the true x3 is a
correction target, so the model learns 6 h jumps back toward the data trajectory. Stopped; not pursued.

**Ranked-rollout fine-tune (filtered BC + KL anchor, `gust3ar/ranked_ft.py`)**, s139 at T 1.0, 6-month
rollouts from train-period starts, scored in token space:
- token score (sum |log change-rate ratio| + sum |dH| per scale vs the start's truth) vs decoded
  KE-tendency error on 416 existing 6-month trajectories: Spearman 0.81; within a start 0.80 where samples
  differ.
- whole-trajectory blow-up filter: fine-scale (3-5) 30-day windowed entropy gap < -0.8 vs truth flags 176/176
  decoded blow-ups (any 30-day window > 2x floor tendency) and 38/240 clean trajectories. A change-rate
  onset gate does not work (coarse change rates are high in healthy runs too).
- survivors at T 1.0 over 6 months (decoded, 16 trajectories from 2017-01-01): s48 15, s139 9, s113 6,
  s73 0, s31 0. s73 at T 1.0 has nothing to clone, hence s139.
- first run (fp32 activations, cuda_async): round 1 kept 240 of 960 (84% survived), KL 0.006, val CE 4.7404 ->
  4.7436; decoded check after round 1: survivors 9 -> 8 of 16, jumpy 0.17 -> 0.26, Q2 tendency 1.25 -> 1.92x
  floor (16 trajectories: noisy). Token filter still agrees with decoded 94%.

**Generation speed.** The KV-cached generator runs each token through the backbone once per step;
re-encoding t0 each step is ~59% of the FLOPs and cannot be reused exactly (frame embedding, attention
context and RoPE grid differ for t1). Two real costs:
- "bf16" was fp32: the float32 one-hot embedding and the heads' float32 position coordinates promote every
  matmul (bf16 weight x f32 activation). `GUST_TRUE_BF16=1` (nsp_model.py) casts the embedding output and head
  input to the weight dtype and logits back to f32; no-op for f32 weights. s139 single GPU: 200 -> 312
  frames/s. Numerics: 64 x 360-step T 1.0 rollouts, per-scale emitted entropy fp32 vs true bf16 within 0.01
  nats at scales 2-5 (0.08 at the 2-token scale 0).
- `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` (adopted to avoid a fragmentation OOM) costs 28% on one GPU and
  4x on 5 sharded GPUs. Full-size ranked round (960 trajectories, GPUs 0-4): generation 2520 -> 622 ms/step,
  train step 3.27 -> 0.63 s with default allocator + true bf16 (no OOM: bf16 halves activations).
  A ranked round is ~10 min instead of ~40.

### Anchored ranked fine-tune of s139: the result (2026-11-23)

`scripts/runs/rk_s139_anchor.sh`: per round 40 train-period starts x 24 samples x 730 steps at T 1.0 (true bf16,
default allocator, ~10 min/round); blow-ups cut; best 2 survivors per start; batch = 80 kept + 80 real train
pairs; CE(kept) + beta KL(kept) + CE(real); KL target 0.005.

| round | survivors (960 train rollouts) | fine dH | KL | beta | val CE | held-out check (64 x 6 months, 2017-01-01, T 1.0): token survivors; decoded 16 |
|---|---|---|---|---|---|---|
| base | | | | | 4.7404 | 20/32; 9/16, jumpy 0.17, tendency Q2 1.25x |
| 1 | 84% | -0.102 | 0.013 | 0.5->1 | 4.7230 | 49/64; 12/16, jumpy 0.05, Q2 1.10x |
| 2 | 95% | +0.005 | 0.018 | 1->2 | 4.7173 | 63/64; 16/16, jumpy 0.00, Q2 0.95x |
| 3 | 97% | +0.001 | 0.017 | 2->4 | 4.7184 | 60/64; 15/16, jumpy 0.00, Q2 1.07x |
| 4 | 94% | -0.028 | 0.013 | 4->8 | 4.7219 | 48/64; 14/16, jumpy 0.04 |
| 5 | 88% | -0.091 | 0.010 | 8 | 4.7258 | |

After round 3 the KL target pulled the model back toward its base (beta doubling while KL fell). Round 2 is the
result (`v9nsp_cos_s139_rk3r2`, final -> v9nsp_cos_s139_rk3/round_2). Val CE on all 2,912 val pairs: 4.739 -> 4.716,
lower at every scale. One year at T 1.0 (32 trajectories, `scripts/runs/eval_split.sh`):

| | base s139 | round 2 |
|---|---|---|
| KE tendency / floor, Q1/Q2/Q3/Q4 | 1.07/1.28/2.20/2.76 | 1.00/0.99/0.97/1.00 |
| planetary tendency / floor | 5.08 | 2.02 |
| jumpy by Q4 | 56% | 6% |
| column KE rel L2 vs same-window floor, Q1-Q4 | 0.091/0.190/0.220/0.319 | 0.081/0.154/0.138/0.208 |
| KE energy / floor; fine dH | 0.83; -0.187 | 0.94; +0.026 |
| spec err; EMD | 0.135; 0.102 | 0.101; 0.113 |

Trained on 6-month rollouts, stable for a year, and better than the base at its best stable T (1.2: tendency
1.25x, planetary 2.7x, Q2 KE 0.22).

**s73** (`rk_s73_anchor.sh`, T 1.2 because no base s73 rollout survives 6 months at T 1.0; 40 x 12 samples on
GPUs 4-5; KL target 0.02): survivors 60% -> 96% -> 100% in rounds 1-3, but fine dH -0.27 -> +0.07, coarse change
rate x2.3 -> x2.6, KL 0.019 -> 0.064: cloning T 1.2 samples heats the model and the heating compounds over
rounds; the blow-up filter only guards the cold side.

### Four-start held-out check (2026-11-23)

All earlier held-out checks used one start, 2017-01-01 00 UTC. `scripts/runs/val4_rollouts.sh` +
`gust3ar/val4_survival.py`: 32 six-month rollouts at T 1.0 (fp32) from each of 2017-01-01/04-01/07-01/10-01,
token-filter survival (no 30-day fine-scale entropy-gap window below -0.8). `analysis/val4/survival.json`.

| checkpoint | 6 mo: Jan / Apr / Jul / Oct | mean +- SE | 3 / 4 / 4.5 / 5 / 6 mo (mean) |
|---|---|---|---|
| s139 base | 78 / 69 / 88 / 100% | 84 +- 7% | 96 / 92 / 90 / 88 / 84% |
| s139 round 2 | 97 / 100 / 100 / 100% | 99 +- 1% | 100 / 100 / 99 / 99 / 99% |
| s73 base | 0 / 9 / 12 / 19% | 10 +- 4% | 48 / 34 / 27 / 22 / 10% |
| s73 3-month round 1 | 3 / 34 / 53 / 69% | 40 +- 14% | 84 / 68 / 62 / 49 / 40% |
| s73 4.5-month step | 6 / 31 / 44 / 56% | 34 +- 11% | 79 / 55 / 51 / 43 / 34% |
| s73 6-month step | 22 / 47 / 78 / 69% | 54 +- 13% | 87 / 72 / 67 / 62 / 54% |

January is by far the hardest start (base s73 3-month survival 6% vs 34-84% for the other starts), so the
January-only reads were pessimistic and the apparent 6-month-step regression (16% -> 8% from January) was not
real: over four starts the 6-month step is the best s73 checkpoint. The s73 curriculum takes 6-month survival
from 10% to 54%; s139 round 2 holds in every season. Rollouts are not bitwise reproducible across batch sizes
(XLA numerics differ by batch; the dynamics amplify the difference).

Decoded (gust3ar.evaluate, verified against energy_trace.py/score.py to <=6e-7 relative on spectra and traces;
`gust3ar/val4_decoded.py`, `analysis/val4/decoded.json`), mean +- SE over the four starts, 32 rollouts each:

| checkpoint | survivors | jumpy | tendency/floor Q1, Q2 | planetary | col KE vs floor Q1, Q2 |
|---|---|---|---|---|---|
| s139 base | 85 +- 6% | 5% | 1.06, 1.05 | 2.00 | 0.107, 0.174 |
| s139 round 2 | 99 +- 1% | 0% | 1.00, 0.98 | 1.76 | 0.101, 0.170 |
| s73 base | 20 +- 9% | 41% | 1.54, 2.94 | 6.37 | 0.172, 0.406 |
| s73 3-month | 51 +- 17% | 19% | 1.06, 1.98 | 3.64 | 0.139, 0.263 |
| s73 4.5-month | 54 +- 19% | 18% | 1.07, 2.21 | 3.99 | 0.129, 0.289 |
| s73 6-month | 66 +- 13% | 12% | 0.97, 1.62 | 2.81 | 0.128, 0.254 |

Decoded agrees with the token filter (s139 85 -> 99% vs 84 -> 99%; s73 20 -> 66% vs 10 -> 54%). s139's gain over
six months is in stability (jumpy 5% -> 0%), not KE error; its base failure is in Q3-Q4 (one-year January run).

### Fixed stopping rule, s48 and s113, controls (2026-11-23)

**Stop rule** (`ranked_ft.py --stop_rule`, from training rollouts only): round k's rollouts come from the model
after k-1 updates; per-horizon survival (3/4/4.5/5/6 months, the blow-up filter on the windows ending by each
horizon) is logged every round; if it is lower than last round's at every horizon, stop and keep the model two
checkpoints back. On the 6-month training survival already logged it picks s139 round 2 (84 -> 95 -> 97 -> 94%) and
s48 round 1 (54 -> 68 -> 44%), the held-out best in both.

**s48** (`rk_size.sh`, the s139 recipe with beta fixed at 1, 3 rounds). Four-start decoded, mean +- SE:
base survivors 84 +- 3%, jumpy 6%, tendency Q2 1.11x, col KE Q2 0.309; round 1: 94 +- 3%, 1%, 1.06x, 0.255;
round 2: 70 +- 10%, 6%, 1.32x, 0.310. Token survival (6 mo): 54 / 72 / 50 / 63% for base / r1 / r2 / r3.

**s113**: generation at 192 rollouts per GPU ran out of memory (16 heads vs s139's 8: attention probabilities are
materialized per head); `--gen_chunks 2` generates the round in two halves. Training survival 66 -> 71 -> 78% over
3 rounds, val CE 4.823 -> 4.799; continued from round 3 with the stop rule.

**Controls** (`rk_s139_controls.sh`): the s139 recipe with random selection (2 random rollouts per start, blow-ups
included) and with real pairs only (`--data_only`).

**s113** (stop rule continuation: rollouts of round 3's model survive 98/96/94/93/91% at 3/4/4.5/5/6 months, one more
round 98/93/91/89/85%: stop, keep round 3). Four-start, mean +- SE: token survival (6 mo) 66 +- 8% -> 95 +- 3%;
decoded survivors 64 +- 6% -> 93 +- 4%, jumpy 15% -> 2%, tendency Q2 1.17x -> 1.02x, col KE Q1 0.118 -> 0.100, Q2
0.213 -> 0.155.

Across sizes (decoded, six months, T 1.0, four starts; s48 r1 and s113 r3 by the stop rule, s139 r2, s73 the
curriculum): survivors 84 -> 94, 20 -> 66, 64 -> 93, 85 -> 99%; col KE Q2 vs floor 0.309 -> 0.255, 0.406 -> 0.254,
0.213 -> 0.155, 0.174 -> 0.170. After fine-tuning the Q2 KE error orders roughly by size again (base: 0.31, 0.41,
0.21, 0.17; tuned: 0.255, 0.254, 0.155, 0.170). s31 not yet run.

Controls first attempt: on 3 GPUs batch 162 (54 pairs per GPU) ran out of memory in the train step (random) and
hung (data only); rerun on GPUs 0-4 with the s139 run's exact configuration.

### The 10% input substitution is the driver (2026-11-23)

Controls on s139 (four-start decoded, 32 six-month rollouts per start at T 1.0):

| | val CE (all val pairs) | survivors | jumpy | tendency Q1/Q2 | planetary | col KE Q1/Q2 |
|---|---|---|---|---|---|---|
| base | 4.739 | 85 +- 6% | 5% | 1.06/1.05 | 2.00 | 0.107/0.174 |
| +1 epoch, substitution 0.1 (original conditions) | 4.739 | 87 +- 6% | 5% | 1.09/1.11 | 1.99 | 0.106/0.164 |
| +1 epoch, substitution 0 (only change) | 4.676 | 100% | 0% | 0.93/0.91 | 1.47 | 0.111/0.171 |
| data only (no substitution, true bf16, lr 1e-5, 300 steps) | 4.673 (1024 pairs) | 100% | 0% | 0.93/0.92 | 1.50 | 0.111/0.179 |
| ranked fine-tune round 2 (no substitution) | 4.716 | 99 +- 1% | 0% | 1.00/0.98 | 1.76 | 0.101/0.170 |
| random selection (no substitution) | | 91 +- 4% | 3% | 1.03/1.04 | 1.95 | 0.106/0.155 |

`scripts/runs/ext_noise_test.sh`: both +1-epoch arms resume the original run (model and optimizer state, fp32
activations, batch 160 on 4 GPUs, cosine extended 40 -> 41 epochs, LR ~2.9e-6). Training more changes nothing;
removing train.py's 10% same-position substitution (uniform over the legal codes, applied to t0 and the
teacher-forced t1 prefix, all scales) lowers val CE by 0.063 nats at every scale and takes s139 to 100% six-month
survival. At step 0 the same model's train loss is 7.43 with substitution and 5.80 without (4x8 CE 1.27 vs 0.47).
The substitution came from GUST, where it was tuned for VQ codebooks with dead codes; on the FSQ codebooks it
degrades the model. The ranked fine-tune's s139 gain is this effect (it trained on clean inputs too).
Open: whether the slow collapse and the jumpy regime survive clean training on the weaker sizes.

### One clean epoch at every size (2026-11-23): the instability was the input substitution

`scripts/runs/ext_clean_sizes.sh`: each size's original run resumed (its own config, fp32, 4 GPUs, batch 160),
cosine extended by one epoch with --substitution_rate 0. Val CE per token (all 2,912 pairs): s31 5.383 -> 5.306,
s48 5.109 -> 5.040, s73 4.948 -> 4.881, s113 4.822 -> 4.761, s139 4.739 -> 4.676 (-0.06 to -0.08 at every size;
ordering unchanged). Four-start decoded (32 six-month rollouts per start, T 1.0), base -> clean (ranked):

| | survivors | jumpy | tendency Q1/Q2 | planetary | col KE Q1/Q2 |
|---|---|---|---|---|---|
| s31 | 1 -> 49% | 56 -> 23% | 1.57/2.58 -> 1.09/1.95 | 7.5 -> 3.7 | 0.326/0.603 -> 0.200/0.382 |
| s48 | 84 -> 100% (r1 94%) | 6 -> 0% | 0.95/1.11 -> 0.86/0.87 | 2.0 -> 1.2 | 0.186/0.309 -> 0.109/0.189 |
| s73 | 20 -> 97% (6-mo 66%) | 41 -> 1% | 1.54/2.94 -> 0.88/0.88 | 6.4 -> 1.3 | 0.172/0.406 -> 0.120/0.178 |
| s113 | 64 -> 100% (r3 93%) | 15 -> 0% | 1.04/1.17 -> 0.94/0.94 | 2.1 -> 1.6 | 0.118/0.213 -> 0.088/0.150 |
| s139 | 85 -> 100% (r2 99%) | 5 -> 0% | 1.06/1.05 -> 0.93/0.91 | 2.0 -> 1.5 | 0.107/0.174 -> 0.111/0.171 |

The slow collapse / jumpy regime was mostly an artifact of the 10% input substitution (inherited from GUST, where it
suited VQ codebooks with dead codes). One clean epoch beats the ranked fine-tune at every size (s73: 97% vs 66%);
ranked selection adds nothing on top. s31 is the only size still unstable (49%). Clean models run slightly slow
(tendency 0.86-0.94x floor). The ranked-fine-tune results and the slow-collapse section rest on corrupted-input
models; the climate scaling figures (CE vs Q1/Q2 rollout) should be redone with clean models. Split into a
separate paper (user, 2026-11-23).

### Paper scope (user, 2026-11-23)

The current paper's climate material stops at the scaling laws after temperature search for stabilization:
`climate_tendency_trace` (each size at its stable searched T) and `climate_scaling` (CE vs Q1/Q2 rollout KE and
tendency; LUCIE held-out CE vs flat rollouts), with the seasonal-clock caveat. The slow collapse, the fine-tuning
experiments (pushforward, ranked, curriculum, stop rule, controls) and the input-substitution finding go to a
separate next paper.

### ERA5 counterparts of the LUCIE supplement figures (2026-11-23)

`analysis/era5_supp/final/` (appendix): era5_scaling_laws, era5_temperature_axis, era5_entropy_profile,
era5_best_cells; `gust3ar/era5_supp_export.py` (node; data npz gitignored, rebuilt from the one-year runs) and
`scripts/plot_era5_supplement.py` (default `--select stable`; the student's style, `scripts/lucie/plot_gust_supplement.py`).
**Paper T = the most stable one-year rollouts (user, 2026-11-23)** over {0.8, 1.0, 1.2, 1.3, 1.4, 1.5}: fewest of 16
trajectories ever in the jumpy regime (trailing 30-day column-KE tendency energy > 2x the floor's year mean), ties to
the year-mean tendency energy closest to the floor's: s31 1.3, s48 1.2, s73 1.4, s113 1.2, s139 1.4, all 0% jumpy,
tendency energy 1.28 / 1.14 / 1.45 / 1.24 / 1.61x the floor, EMD 0.119 / 0.124 / 0.112 / 0.108 / 0.110, tendency
error 0.38 / 0.34 / 0.51 / 0.42 / 0.70 (floor 0.23). Jets at these T look physical (best-cells maps). Jumpy share by T
(s31..s139): T0.8 88/75/94/100/75%, T1.0 100/62/100/81/56%, T1.2 19/0/94/0/6%, T1.3 0/0/12/0/6%, T1.4 0/0/0/0/0%,
T1.5 0/0/0/12/12%. The fluids figures stay as in the paper (swept best T by EMD); a ceiling-read redraw of them
(gust2 `plot_ceiling_compare.py`, `plots/ceiling_compare/`) was looked at and not adopted.
Earlier EMD-searched variant (not used): s31 1.2, s48 0.8, s73 1.2, s113 1.0, s139 0.8. Winds throughout: u300/v300 maps (trajectory 0, step 1095,
`gust3ar/decode_snap.py`) and PDFs; the KE spectrum replaced by the column-KE 6 h tendency spectrum (vs ERA5, floor
0.23). At the EMD picks the static metrics look fine (EMD 0.09-0.11, KE300 0.15-0.24) while the tendency error is
0.65-2.25 and planetary tendency 3-9x the floor; the tendency-searched T (1.2-1.3) gives 0.34-0.47 and 2.2-2.9x.
Jet inspection (`scripts/inspect_era5_jets.py`, analysis/era5_supp/inspect_jets.png): no unphysical jets; the
coldest EMD picks (s48 0.8, s113 1.0) are too zonal with weak v (|v300| max 29 vs 70 m/s in ERA5); s139 at 0.8
looks realistic in a snapshot although 75% of its trajectories are jumpy by year end (a temporal failure).

LUCIE supplement regenerated with the student's script and data (`analysis/lucie_supp/`), one change: the CE axis
says "train split". The other figures are pixel-identical to the released ones.

### Token-only stability read for ERA5 (2026-11-24)

`gust3ar/token_stability.py` -> `analysis/era5_supp/token_stability.json`. The ranked fine-tune's blow-up filter as a
temperature read, on the one-year sweeps (32 trajectories, from 2017-01-01): a trajectory is flagged when any trailing
30-day window (every 10 steps) has its fine-scale (3-5) mean entropy > 0.8 nats below the target. Target = the
training tokens' mean 120-frame windowed entropy (101 windows; no data from the evaluation period); the truth-tokens
target gives the same flags. **Rule: the coldest T with no flagged trajectory over the year.** Picks: s31 1.3,
s48 1.2, s73 1.4, s113 1.2, s139 1.4, identical to the decoded most-stable picks. Per-trajectory agreement with the
decoded jumpy test (first 16): 100% on 26 of 35 (size, T) arms, >= 75% on all but s113 T 0.287 (near-deterministic,
fine entropy 1 nat low, decoded tendency 0.43x: a cold collapse the decoded >2x test cannot see). Blind side: hot
(s113 / s139 at T 1.5, 12% decoded jumpy, 0 flagged), which the coldest-T rule avoids. Needs the full year: at 6
months s73 would pick 1.3 (12% jumpy by year end); at 3 months s31 1.2, s73 1.3, s139 1.3.

### No short-probe training-token read recovers the stable T (2026-11-24)

`gust3ar/token_reads.py` -> `analysis/era5_supp/token_reads.json`: per-scale pooled entropy and token change rate (fraction
of positions changing step to step) of the one-year sweeps truncated to 250 and 730 steps, against training-token
targets (120-frame windows). At 250 steps the arms that collapse later look like the stable ones: e.g. 4x8 change rate /
data at 1.04 for s31 T1.2 (19% jumpy) and s48 T1.2 (0%); s73 needs > 1.04 to reach 1.4 while s113 needs <= 1.02 to
keep 1.2, so no single threshold fits; fine-scale entropy gaps are within +-0.1 nats and non-monotone. Pooled statistics
at 730 steps show the collapse only once most trajectories have gone (s73 T1.2), and cannot see 1-in-16 events
(s139 T1.2). The decoded picks rest on rare per-trajectory events months in, so the token read has to be per
trajectory over the long horizon (gust3ar.token_stability). A fixed T = 1.4 is stable (0% jumpy) at every size.

### The stability read's threshold without ground truth (2026-11-24)

`gust3ar/token_threshold.py` -> `analysis/era5_supp/token_threshold_full.json`. Null from the training tokens alone: the
fine-scale mean entropy gap of the record's own 706 non-overlapping 120-frame windows against their mean has sd 0.016
nats and minimum -0.045. Rollout trajectories, full 120-step windows only (the shorter windows of the first 120 steps
bias plug-in entropy low and put every trajectory near -0.6): healthy trajectories bottom out at -0.04 to +0.04, i.e.
inside the data's own range; collapsing ones fall to -0.7 to -5.3 (one s48 T1.2 trajectory at -0.74, decoded stable).
Threshold scan (coldest T with no flagged trajectory): any threshold from -0.80 to -1.80 gives the decoded picks 5/5;
any from -0.05 to -0.70 (3-45 null sd, e.g. a data-derived 3x the data's worst window, -0.14) gives 4/5, the
difference being s48 1.3 instead of 1.2 (also 0% jumpy). With full windows the per-trajectory minima are bimodal
(near 0, or below -0.7), so a threshold anywhere in the empty gap works and can be placed without ground truth.
