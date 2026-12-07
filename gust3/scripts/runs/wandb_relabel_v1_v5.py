"""Relabel the existing gust3-tokenizer runs by code version. Renames and tags only."""
import wandb

V = {
    "v1": ("v1 · commit on", ["commit-on"]),
    "dbg": ("v1-debug · divergence branches", ["commit-on", "debug"]),
    "v2": ("v2 · commit off, learned scales", ["commit-off", "shape-5444333"]),
    "v3": ("v3 · + tracked scales, out weightnorm", ["commit-off", "shape-5444333", "scales-tracked", "out-weightnorm"]),
    "v4": ("v4 · + residual centring", ["commit-off", "shape-5444333", "scales-tracked", "out-weightnorm", "resid-centred"]),
    "v5": ("v5 · + BN centre", ["commit-off", "shape-5444333", "scales-tracked", "out-weightnorm", "resid-centred", "bn-centre"]),
}
RUNS = {
    # id: (version, display name, quantizer, outcome note)
    "run1_B_phaedra": ("v1", "v1 · B · phaedra", "phaedra",
        "Commitment on (Phaedra weights). Diverged at ~1 pass (step ~5,250): encoder output grew 10x, FSQ inputs saturated, commitment took over; never recovered."),
    "dbg_ctrl_cudnn": ("dbg", "v1-dbg · control (cuDNN attention)", "phaedra",
        "Reproduces run 1 from scratch: broke at ~5,500, aborted 6,400."),
    "dbg_xla_attn": ("dbg", "v1-dbg · XLA attention", "phaedra",
        "Same as control with XLA attention: unstable (spike at 4,750). Attention path ruled out."),
    "b_ctrl": ("dbg", "v1-dbg · branch @4500 · control", "phaedra",
        "Same config from the step-4,500 checkpoint: survived to 6,500 (break is stochastic)."),
    "b_nocommit": ("dbg", "v1-dbg · branch @4500 · commitment off", "phaedra",
        "Commitment off: stable, best reconstruction (0.0336)."),
    "b_freeze": ("dbg", "v1-dbg · branch @4500 · frozen scales", "phaedra",
        "Learned factors frozen: broke at ~6,250."),
    "b_lr5e-5": ("dbg", "v1-dbg · branch @4500 · lr 5e-5", "phaedra",
        "Half learning rate: broke at ~6,000."),
    "run1b_B_phaedra": ("v2", "v2 · B · phaedra", "phaedra",
        "Commitment off, shape levels (5,4,4,4,3,3,3). Coarse 2x4 FSQ input drifted into saturation; saturation abort at step 7,250."),
    "run2_B_fsq": ("v2", "v2 · B · fsq", "fsq",
        "Plain FSQ, no commitment. Same coarse drift; stopped at 7,500."),
    "run1c_B_phaedra": ("v3", "v3 · B · phaedra", "phaedra",
        "Tracked per-scale factors + encoder output weightnorm. Stable past 2 passes (recon 0.030) but the encoder learned a constant per latent channel (>99% of latent power); coarse codes 0 bits. Stopped at 12,250."),
    "run2b_B_fsq": ("v3", "v3 · B · fsq", "fsq",
        "Same as v3 phaedra. Same constant offset; one transient saturation spike at ~10,000. Stopped at 12,300."),
    "run1d_B_phaedra": ("v4", "v4 · B · phaedra", "phaedra",
        "+ residual centring per scale/channel. Coarse codes revived, but the offset drifted faster (encoder RMS 7.6 by 2,800). Stopped at 3,850."),
    "run2c_B_fsq": ("v4", "v4 · B · fsq", "fsq",
        "Same as v4 phaedra. Offset jump outran the running averages: spike at 2,650. Stopped at 3,800."),
    "run1e_B_phaedra": ("v5", "v5 · B · phaedra", "phaedra",
        "+ BatchNorm-style centring of the encoder output. Offset fixed, coarse codes alive, recon 0.036 at 6,400; but the latent's overall size drifted up 5x (scale has no gradient). Stopped at 6,400."),
    "run2d_B_fsq": ("v5", "v5 · B · fsq", "fsq",
        "Same as v5 phaedra; latent size drifted down 25x. Stopped at 6,250."),
}
api = wandb.Api()
for r in api.runs(f"{api.default_entity}/gust3-tokenizer"):
    if r.id not in RUNS:
        print("left as is:", r.id)
        continue
    v, name, q, note = RUNS[r.id]
    group, vtags = V[v]
    r.name, r.group, r.notes = name, group, note
    r.tags = sorted(set(["arm-B", q, "superseded" if v != "dbg" else "debug"] + vtags))
    r.update()
    print(f"{r.id:18s} -> {name:42s} | group: {group}")
