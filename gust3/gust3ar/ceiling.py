"""The ceiling read: the sampling temperature for a long rollout from tokens alone.

1. Target. Per scale k, the entropy of the training tokens at that scale, pooled over
   positions, on consecutive non-overlapping 250-frame windows of the training record,
   averaged over windows: H_data,k.
2. Probe. One free-running trajectory from the first validation frame for 250 steps,
   every scale sampled at temperature T. The same entropy on its emitted tokens: H_roll,k(T).
3. Criterion. max over the finest three scales of H_roll,k(T) - H_data,k.
4. Search. Probe at T = 1. Criterion negative: raise T in steps of 0.2; positive: lower it.
   Stop at the sign change and interpolate linearly between the two bracketing probes: T*.
5. Deploy. Sample every scale at T* (done by gust3ar.rollout; see scripts/runs/ar_ceiling.sh).

Differs from the paper's read (gust3ar.calibrate) in the stopping rule (largest gap of the
finest three scales, not the mean of the finest two) and the target (250-frame windows,
the probe's length, not the whole record).

    python -m gust3ar.ceiling --ckpt $G/ar/<run>/final --out $G/ar/<run>/ceiling.json
"""
import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from .calibrate import entropy
from .nsp_model import build_teacher_forced_mask, generate_t1_frame_cached
from .rollout import load_model
from .samplers import SamplerConfig
from .train import load_split, position_support

WINDOW = 250
TARGET_CACHE = "/opt/dlami/nvme/gust3/analysis/v9_token_stats/ceiling_target_w250.json"


def windowed_target(train_ids, off, V, window=WINDOW):
    n = len(train_ids) // window
    H = np.array([entropy(train_ids[i * window:(i + 1) * window], off, V) for i in range(n)])
    return H.mean(0).tolist(), H.std(0).tolist(), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", default="/opt/dlami/nvme/gust3/tokens/v9_fsq4375_pass010")
    ap.add_argument("--start_frame", type=int, default=508440)
    ap.add_argument("--steps", type=int, default=WINDOW)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n_fine", type=int, default=3)
    ap.add_argument("--dT", type=float, default=0.2)
    ap.add_argument("--T_min", type=float, default=0.1)
    ap.add_argument("--T_max", type=float, default=6.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()

    ids, frames, layout = load_split(a.tokens, "val")
    start = int(np.flatnonzero(frames == a.start_frame)[0])
    V, off = int(layout["code_sizes"][0]), layout["offsets"]
    train_ids, _, _ = load_split(a.tokens, "train", 12, 508440)
    if os.path.exists(TARGET_CACHE):
        tgt = json.load(open(TARGET_CACHE))
    else:
        m, s, n = windowed_target(train_ids, off, V, WINDOW)
        tgt = {"H_data": m, "H_data_sd": s, "n_windows": n, "window": WINDOW}
        json.dump(tgt, open(TARGET_CACHE, "w"), indent=1)
    H_data = np.asarray(tgt["H_data"])

    M = position_support(train_ids, V)
    del train_ids
    config, model, eh, state = load_model(a.ckpt, layout)
    scale_masks = jnp.array(np.stack([M[off[k]:off[k + 1]].any(0) for k in range(config.n_scales)]))
    position_mask = jnp.array(M)
    s0, s1 = config.scales, config.scales[:-1]
    p0 = ((sum(h * w for h, w in s0) + 127) // 128) * 128
    p1 = ((sum(h * w for h, w in s1) + 127) // 128) * 128
    attn_bias = build_teacher_forced_mask(s0, p0, s1, p1)
    trainable = config.trainable_scale_indices
    keys = jax.random.split(jax.random.PRNGKey(a.seed), a.steps)
    fine = list(range(len(off) - 1 - a.n_fine, len(off) - 1))

    def probe(T):
        cfg = SamplerConfig(method="ancestral", temperature=float(T))
        step = jax.jit(lambda t0, k: generate_t1_frame_cached(
            model, eh, config, t0, s0, p0, s1, p1, attn_bias, scale_masks, trainable, k,
            position_mask=position_mask, sampler_cfg=cfg))
        x = jnp.asarray(ids[start])
        em = np.zeros((a.steps, ids.shape[1]), np.uint16)
        for s in range(a.steps):
            x = step(x, keys[s])
            em[s] = np.asarray(x)
        H = np.asarray(entropy(em, off, V))
        gap = H - H_data
        return {"T": round(float(T), 4), "H_roll": H.tolist(), "gap": gap.tolist(),
                "criterion": float(gap[fine].max()), "argmax_scale": int(fine[int(np.argmax(gap[fine]))])}

    probes = [probe(1.0)]
    print(f"T=1.00  criterion {probes[-1]['criterion']:+.4f}", flush=True)
    direction = 1.0 if probes[0]["criterion"] < 0 else -1.0
    T_star = None
    while True:
        T = round(probes[-1]["T"] + direction * a.dT, 4)
        if T < a.T_min or T > a.T_max:
            break
        probes.append(probe(T))
        c0, c1 = probes[-2]["criterion"], probes[-1]["criterion"]
        print(f"T={T:.2f}  criterion {c1:+.4f}", flush=True)
        if np.sign(c1) != np.sign(c0) or c1 == 0:
            T0, T1 = probes[-2]["T"], probes[-1]["T"]
            T_star = T0 + (0 - c0) * (T1 - T0) / (c1 - c0)
            break
    names = [f"{h}x{w}" for h, w in layout["ladder"]]
    res = {"ckpt": a.ckpt, "start_frame": a.start_frame, "steps": a.steps, "seed": a.seed,
           "fine_scales": [names[k] for k in fine], "H_data_windowed": tgt["H_data"],
           "n_windows": tgt["n_windows"], "probes": probes, "T_star": T_star,
           "n_probes": len(probes), "frames_generated": len(probes) * a.steps,
           "seconds": time.time() - t_start}
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"T* = {T_star}  ({len(probes)} probes, {res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
