# GUST-3: rough plan

Draft of 2026-11-09. Core idea only; specifics to be filled in.

## The question

GUST asked what happens when a hard fluid problem is tokenized and modelled as discrete next-token prediction. Findings: rollouts do not blow up, but they collapse to a mean field without careful sampling; scales do not improve reconstruction (token count does), but they make the optimal temperature much faster to estimate.

GUST-3 asks the next question: **once the emulator is a language model, which tools from the LLM toolkit carry over to physics, and what do they tell us?**

This is a science paper. The aim is a set of hypotheses with clear true/false answers, not the best emulator. The model needs to be good enough that the answers mean something.

## Setting

- **Data:** the LUCIE-3D training set (ERA5 on the T30 48×96 Gaussian grid, 8 σ-levels, 1981–2013, CO2 and SST forcing). Schema notes: `~/gust2/LUCIE_DATA.md`.
- **Reference model:** LUCIE-3D (arXiv:2509.02061), an SFNO climate emulator.
- **Target:** climatology, not forecast skill. We compare against LUCIE-3D's results: climatological means and variability, forced response to CO2, equatorial waves, MJO and annular modes, extremes, long-run stability.
- **Turbulence:** not in the paper. Kept only as a smoke test for new code, since the GUST checkpoints and tools exist.
- **Compute:** 8×H200 for a few weeks. The data is small (about 100M tokens hourly), so compute goes to tokenizer sweeps, ablations, long rollouts and RL, not to a very large model.

## Step 0: base model

A GUST-style emulator on the LUCIE-3D data: multi-scale residual VQ tokenizer plus next-scale-prediction transformer.

New relative to GUST:
- Multi-channel tokenizer (33 prognostic channels, plus precipitation).
- Rectangular scale ladder on the 48×96 grid, periodic in longitude.
- Forcings (CO2, SST, insolation, orography, land mask) as conditioning, not tokens.
- Area-weighted and spherical-harmonic metrics in place of flat FFT spectra.

Gate before anything else: **tokenizer reconstruction must preserve the climate statistics we evaluate.** If the reconstructed ERA5 already fails the LUCIE-3D comparison, no emulator on top can pass it. A stochastic decoder is the fallback if the deterministic decoder removes too much small-scale variance.

Exit criterion: free-running rollouts that are stable for decades and roughly match LUCIE-3D climatology, with whatever sampling fixes that takes. Those fixes are the baseline for H1.

## H1: RL post-training

**Hypothesis.** Post-training against long-run statistics removes the mean-field collapse, so the model samples correctly at T=1 with no sampling fixes.

**Why tokens help.** Exact log-probabilities, and no backpropagation through the rollout: the policy is Markov in frames, so each sampled frame is scored with one teacher-forced pass. The reward can be any non-differentiable statistic.

**Sketch.**
- Sample a group of rollouts per start state, score each on climate statistics of the decoded fields, update with group-relative advantages and a KL penalty to the base model.
- Reward on some statistics (for example means and spectra); hold out others (variability modes, extremes, CO2 response).
- Reward conditional on forcing, so the CO2 trend is not trained out.

**False looks like.** Rewarded statistics improve and held-out statistics degrade (reward hacking), or the optimal temperature does not move toward 1.

## H2: coarse-only advancement

**Hypothesis.** The coarse scales can be stepped forward alone, with fine scales filled in afterwards, and the climate is unchanged.

**Why tokens help.** Coarse residual-VQ tokens are a well-defined state on their own. A continuous autoregressor has no clean way to advance part of its state.

**Sketch.**
- Train with scale dropout on the context frame and a level token, so one model can run at any level.
- Roll out at each level; fill fine scales at sampled times only.
- Main figure: climate bias against number of levels advanced, and against inference cost.

**False looks like.** The climate breaks below some level. That is still a result: it locates the scales the dynamics need (eddy feedback on the mean flow is the expected culprit).

**Later, if H1 and H2 both hold.** Thinking traces: coarse rollout as the scratchpad, RL reward on the final output only, and let the model choose how much to think.

## H3: exact likelihoods as a measurement

**Hypothesis.** Per-scale predictive entropy measures predictability, and surprisal flags extremes and forcing shifts.

**Why tokens help.** A token model gives calibrated probabilities for free. GUST already used per-scale entropy to set temperature; here the same quantity is read as physics.

**Sketch.**
- Entropy per scale as an entropy rate; compare with known error-growth times by scale.
- Surprisal of held-out ERA5 states; check against known extreme events.
- Perplexity of test years under correct and wrong CO2, as a forcing-detection test.

**False looks like.** Entropy tracks tokenizer artefacts (codebook usage, scale size) and not physical predictability.

**Cost.** No training beyond the base model.

## Order of work

1. Data: repack the LUCIE-3D files into shards; loader; metrics on ERA5 itself.
2. Tokenizer sweep, judged on the reconstruction gate. Fixed budget, then freeze.
3. Base emulator; reproduce the LUCIE-3D climatology table.
4. H3 (free once the base exists).
5. H2 (needs a retrain with scale dropout; could be folded into step 3).
6. H1.

## Open decisions

- Time step: 6-hourly (matches LUCIE) or hourly (6× the data).
- Tokenizer: joint over all channels or grouped by variable; latent grid 6×12 or 12×24.
- Deterministic or stochastic decoder.
- Which statistics are rewarded in H1 and which are held out.
- Whether to train a scaled-up LUCIE-3D as a compute-matched baseline.
- Optional fourth hypothesis: probing and steering of climate modes.

## Known issues to carry forward

- The GUST Bridges emulators were trained on tokens covering frames [0, 30000), which includes the validation window. Use explicit split bounds everywhere in GUST-3.
- Radiation channels in the Bridges copy of the LUCIE data are hourly accumulations (about 6× too small); see `LUCIE_DATA.md`.
- `~/gust2` has several months of uncommitted work that exists only on the laptop.
