# GUST-3 tokenizer: experiment log

Every training run, where it lives and what came of it. Newest results at the top of each table.
Add a row when a run starts and fill in the outcome when it ends.

## Where things are

- **Node:** `ssh h200`. Everything is under `/opt/dlami/nvme/gust3` (`$G` in `scripts/node_env.sh`).
  - **This disk is erased if the instance is stopped.** Backup (2026-11-19, Globus, checksums verified): `/glade/work/anishs/gust3_backup_20261119/` on GLADE, same layout as `$G`. It holds seven checkpoints (v9 `final/pass_010`, `step_0072000_kept` and `pass_005`; both v8 ablation `pass_010`s; v8 `step_0048000_kept`; v7 `cooldown_pass_010`), every run's `config.json`/`log_main.jsonl`/console log, the eval outputs, the node's `code/`, and the v9 tokens. The other rolling checkpoints exist only on the node.
- **Globus endpoint on the node:** private Globus Connect Personal endpoint `h200-gust3` (`8c0e43bf-e449-11f1-95f1-0affc602d875`), read-only and limited to `$G`. It is installed in `$G/globus/`; run it with `HOME=$G/globus/home`. It does not survive a reboot: restart it with `./globusconnectpersonal -start -restrict-paths r/opt/dlami/nvme/gust3`.
- **Runs:** `$G/runs/<run>/`. Each run directory holds the following:
  - `config.json`: every CLI argument plus the model config.
  - `log_main.jsonl`: one line every 50 steps.
  - `pass_NNN/`: checkpoint at the end of pass NNN (about 1.8 GB). Files: `encoder.eqx`, `decoder.eqx`, `rq.eqx`, `opt_state.eqx`, `training_state.json`.
  - `step_NNNNNNN[_kept]/`: rolling checkpoints. The rolling clean-up never deletes `_kept` ones.
  - `cooldown_pass_NNN/final/`: cooldown branch checkpoint. Its validation output is in `cooldown_pass_NNN/eval/`.
  - `eval_pass_NNN/`: validation output (`metrics.json`, `arrays.npz`, maps, spectra).
  - `maps_latest.png`: truth against reconstruction at the end of the latest pass.
- **Console logs:** `$G/runs/<run>.log`, `<run>.eval.log`, `<run>.cooldown_pass_NNN.log`.
- **W&B:** project `gust3-tokenizer` in team `bigpseud-ucsc`. Runs are grouped by version (`v6_bn_scale`, `v7_ladder`, `v8_wide`). v1–v5 were relabelled after the fact with `scripts/runs/wandb_relabel_v1_v5.py`.
- **Launch scripts:** `scripts/runs/`, one per run from v7 on. Earlier runs were started by hand. Their exact arguments are in each run's `config.json`.

## Training defaults

Unless a row says otherwise:

- arm B ladder (1×2, 2×4, 4×8, 8×16, 16×32, 32×32 = 1,706 positions per frame);
- batch 96, learning rate 1e-4 with 1,000 warmup steps, clip 0.5, weight decay 1e-4, seed 0;
- training frames 12–508,440 (hourly).

One pass is 5,296 steps.

## Runs

| Version | Run dir | Quantizer | Steps (passes) | What changed | Outcome | Kept on disk |
|---|---|---|---|---|---|---|
| v9 | `v9_B_fsq4375` (stage 1), `v9_B_fsq4375_final` (stage 2) | plain FSQ (7,5,5,5,5) = 4,375 codes, one id per position | 79,442 (10.0), batch 64 on 4 GPUs | single-id tokenizer for the GUST-style AR scaling test (GUST uses one 4,096-entry VQ). v8 recipe: random truncation to step 72,000 (90.6%, as v8), then truncation off + per-channel loss scaling to the end of the same cosine. Batch 64 because 24 frames per GPU ran GPU 0 out of memory. Launched on GPUs 0-3 2026-11-19 ~10:00 UTC (a 6-GPU start was stopped at step 250 to free GPUs 4-5) with `scripts/runs/v9_launch.sh` | stable throughout (ladder error rose to pass ~1.5, then fell below v8's profile shape by pass 6). Val MSE 0.0333 (v8 chan-wt 0.0228); RMSE ×1.22 v8 (median channel); coarse decodes 0.41/0.34/0.21 | `v9_B_fsq4375/pass_005`, `step_0072000_kept`; `v9_B_fsq4375_final/pass_010` (**single-id candidate**), eval |
| v8 ablation | `v8_ablate_chanweight` | Phaedra ×2 | 48,000 → 52,962 (10.0) | from v8 `step_0048000_kept`: truncation loss off, per-channel loss scaling on | val MSE 0.02277; best z500/msl of all runs; precipitation +2.5% RMSE | `pass_010` (**freeze candidate**), eval |
| v8 ablation | `v8_ablate_notrunc` | Phaedra ×2 | 48,000 → 52,962 (10.0) | from v8 `step_0048000_kept`: truncation loss off | val MSE 0.02229 (lowest overall) | `pass_010` (**freeze candidate**), eval |
| v8 | `v8_B_phaedra16` | Phaedra ×2 (16-ch latent, ~46 bits/position) | 52,962 (10.0), 6 GPUs | two Phaedra splits per position; decoder head 256/128 plus 2 windowed blocks at 128×256; ladder and mixing convs blended 50/50 with identity; random-truncation loss; cosine over 10 passes | val MSE 0.02262. Coarse-only decodes 3× better than v7. z500/msl 7% worse than v7 | `pass_005`, `pass_010`, `step_0042000_kept`, `step_0048000_kept`, eval |
| v7 | `v7_B_phaedra` | Phaedra | 106,650 (20.1) | VAR-style ladder term (each partial sum should approximate the latent; gradient only into the ladder) | stable to 20 passes. Cooldowns at 5/10/20: pass 10 best (val MSE 0.02437). Slow ladder drift by pass 20 | `pass_005/010/020`, `cooldown_pass_005/010/020` with evals |
| v7 | `v7_B_fsq` | plain FSQ | 26,500 (5.0) | same as v7 Phaedra | behind Phaedra at pass 5 (train 0.0315 vs 0.0251, 32-frame val 0.0402 vs 0.0262), so it was stopped (`scripts/runs/v7_pass5_decision.sh`) | `pass_005` |
| v6 | `v6_B_phaedra`, `v6_B_fsq` | both | 20,900 (3.9) | BatchNorm-style scaling of encoder output | latent size pinned, but ladder partial sums overshot the latent by 10–1,000×; Phaedra degraded at ~1.7 passes | rolling only |
| v5 | `run1e_B_phaedra`, `run2d_B_fsq` | both | 6,400 / 6,250 | BatchNorm-style centring of encoder output | offset fixed; latent size drifted (×5 Phaedra, ÷25 FSQ) | rolling only |
| v4 | `run1d_B_phaedra`, `run2c_B_fsq` | both | 3,850 / 3,800 | per-scale per-channel residual centring | coarse codes alive; offset drifted faster | rolling only |
| v3 | `run1c_B_phaedra`, `run2b_B_fsq` | both | 12,250 / 12,300 | tracked per-scale factors, weight-normalized encoder output | stable >2 passes, but the latent became a constant per channel; coarse codes carried 0 bits | rolling only |
| v2 | `run1b_B_phaedra`, `run2_B_fsq` | both | 7,250 / 7,500 | commitment off; shape levels (5,4,4,4,3,3,3) | coarse FSQ inputs drifted into saturation (abort) | rolling only |
| v1-debug | `debug/*` | Phaedra | branches from step 4,500 | control, commitment off, frozen scales, half LR; cuDNN vs XLA attention | only commitment-off stayed stable; attention path ruled out | all |
| v1 | `run1_B_phaedra` | Phaedra | 100,350 (18.9) | spec as written (commitment on) | diverged at ~1 pass, never recovered. It ran on to pass 19 before the abort checks existed, so its `pass_005`/`pass_010` are useless | `pass_005`, `pass_010` (useless) |
| checks | `checks/*` | Phaedra | short | overfit one batch (`overfit8*`); token determinism across GPU counts and batch sizes (`tok_g*_b*`); timing (`tok_speed`) | passed | all |

Code each version ran, matched by launch time against the local git history:

| Version | Commit |
|---|---|
| v1 | `982919c` |
| v2 | `5d7a9ea` |
| v3 | `dfca32f` |
| v4 | `928b406` |
| v5 | `1b2674e` |
| v6 | `b2ac627` |
| v7 | `ac70381` |
| v8 and the truncation-off ablation | `e6fd556` |
| channel-weighting ablation | `2cb873f` |
| v9 | `f0edddc` |

The node runs a copy of the local tree in `$G/code`, not a checkout.

## Validation results

The table covers 2,920 frames: the validation years, every 6 h.

- RMSE is area-weighted, in physical units, measured against float32 truth.
- "MSE" is the mean over channels in standardized units.
- Units: z in m²/s², msl in Pa, t in K, u in m/s, and tp6h (6-hour precipitation) in m.
- `u10` is u at 10 hPa, not 10-m wind.

| Metric | v7 cd5 | v7 cd10 | v7 cd20 | v8 | v8 no-trunc | v8 no-trunc + chan-wt |
|---|---|---|---|---|---|---|
| training passes (incl. cooldown) | 5.75 | 11.5 | 23 | 10 | 10 | 10 |
| MSE (std. units) | 0.02497 | 0.02437 | 0.02476 | 0.02262 | **0.02229** | 0.02277 |
| z500 | 62.4 | 63.5 | 65.8 | 67.9 | 65.6 | **59.8** |
| msl | 69.9 | 67.9 | 67.2 | 72.3 | 70.1 | **66.3** |
| t2m | 1.221 | 1.198 | **1.175** | 1.225 | 1.215 | 1.191 |
| t850 | 1.092 | 1.077 | 1.084 | 1.084 | 1.074 | **1.064** |
| u850 | 1.632 | 1.602 | 1.610 | 1.574 | **1.568** | 1.584 |
| tcwv | 2.52 | 2.54 | 2.61 | 2.44 | 2.43 | **2.39** |
| u10 (10 hPa) | 2.81 | 2.90 | 2.99 | 2.57 | 2.52 | **2.40** |
| tp6h | 1.548e-3 | 1.526e-3 | 1.520e-3 | 1.501e-3 | **1.497e-3** | 1.535e-3 |
| tp6h q99 (truth 9.9 mm) | 7.2 mm | 7.3 mm | 7.5 mm | 7.3 mm | 7.3 mm | 7.1 mm |
| tp6h q99.9 (truth 27.2 mm) | 15.5 mm | 16.0 mm | 16.7 mm | 15.4 mm | 15.4 mm | 15.6 mm |
| error after decoding scales up to 1×2 / 2×4 / 4×8 | 0.95 / 0.99 / 0.59 | 0.94 / 0.90 / 0.53 | 0.94 / 0.82 / 0.34 | 0.348 / 0.256 / 0.139 | 0.355 / 0.258 / 0.142 | 0.362 / 0.263 / 0.145 |

Channel weighting against no-trunc: 25 of 36 channels better, median −1.4%.

v9 (single id, `v9_B_fsq4375_final/pass_010`), same 2,920 frames:

- MSE 0.0333 (v8 chan-wt 0.0228). Quantizer bypassed: 0.0457.
- RMSE in physical units: z500 80.4, msl 84.4, t2m 1.34, t850 1.25, u850 1.82, tcwv 2.86, u10 (10 hPa) 3.51.
- Per channel, RMSE is ×1.22 v8 chan-wt (median); the best is t500 ×1.11 and the worst are the 10 hPa channels ×1.4–1.5.
- Error after decoding up to each scale: 0.41 / 0.34 / 0.21 / 0.092 / 0.048 / 0.033.
- Code use (bits out of 12.1, share of codes used): 1×2 9.7 / 27%, 2×4 11.4 / 83%, 4×8 and finer 11.4–11.9 / ~100%.
- Spectrum: the median channel ratio drops below 0.9 at k=9 (v8: 11) and below 0.5 at k=25 (v8: 29).
- Precipitation q99.9: 14.0 mm (truth 27.2).

- Worse: precipitation +4.8% (standardized), low-level winds (u850, v700–v1000) +1–2%.
- Coarse-scale decodes are essentially the same.

## Tokenizer status

- **Tokens extracted (v9, single id), 2026-11-19:** `$G/tokens/v9_fsq4375_pass010/{train,val,test}` from `v9_B_fsq4375_final/pass_010`, made with `scripts/runs/v9_extract.sh` (commit `e1675ac`).
  - Frames at 00/06/12/18 UTC (`--every 6`): train 84,738, val 2,920, test 5,844.
  - Format: `ids_fsq.npy` (n, 1,706) uint16, ids 0–4,374; positions run coarse to fine, row-major within a scale (`layout.json`).
  - About 540 frames/s on GPUs 0–3, so the full extraction took about 4 minutes.
  - Smoke test passed:
    - ids identical on 1 GPU at batch 8 and on 4 GPUs at batch 32 (256 validation frames, 0 of 436,736 differ);
    - decoding the ids reproduces the model's forward pass (100% of ids match, max difference 1.3e-5 standardized units);
    - MSE 0.0345 on the first 128 validation frames, which are winter (0.0333 over the whole year).
  - Copied to GLADE.
- **Phaedra freeze candidates (4 ids per position):**
  - `v8_ablate_chanweight/pass_010`: better on the headline fields;
  - `v8_ablate_notrunc/pass_010`: lowest overall MSE.

  No tokens have been extracted from either. Both are backed up on GLADE.
- **Known weakness:** precipitation tails. q99.9 is ~57% of truth in every run, and the loss changes tried so far did not move it. A balanced-MSE branch has been proposed but not run.
- **Test split** (frames 525,960–561,024) has not been touched.
