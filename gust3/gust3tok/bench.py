"""Timing run (check 6): training frames per second and peak memory against batch size.

    python -m gust3tok.bench --batches 16,32,64,128 --n_devices 4 [--real --data_root ...]

Synthetic data by default (pure compute). With --real, batches come from the loader, which
also measures whether the GPUs wait for data. Batch sizes are totals across devices.
"""
from __future__ import annotations

import argparse
import json
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from . import data as D
from .model import ModelConfig, Tokenizer
from .quantizers import DEFAULT_LOSS_WEIGHTS
from .train import Step, make_mesh, make_optimizer


def run(batch, args, mesh):
    over = json.loads(args.model_json) if args.model_json else {}
    cfg = ModelConfig(quantizer=args.quantizer, ladder=args.ladder, **over)
    model = Tokenizer(cfg, key=jax.random.PRNGKey(0))
    opt = make_optimizer()
    opt_state = opt.init(eqx.filter(model, eqx.is_inexact_array))
    rep, bsh = NamedSharding(mesh, P()), NamedSharding(mesh, P("batch"))
    model, opt_state = jax.device_put((model, opt_state), rep)
    from .msrq import target_spread
    track = np.asarray(target_spread(model.rq.quantizer))
    step = Step(model, D.load_static(), D.area_weights(), {}, opt, track_scales=track,
                ladder_weight=args.ladder_weight, trunc_mode=args.trunc_mode)
    ma = step.compile_and_check(jnp.float32(1e-4), model, opt_state,
                                jax.ShapeDtypeStruct((batch, 36, 256, 512), jnp.float16, sharding=bsh),
                                jax.random.PRNGKey(0))
    if args.real:
        import os
        loader = D.BatchLoader(D.ShardReader(os.path.join(args.data_root, "frames_v1")),
                               D.FrameOrder(123), batch, workers=args.workers)
        get = lambda: next(loader)[1]
    else:
        xs = np.random.default_rng(0).standard_normal((batch, 36, 256, 512)).astype(np.float16)
        get = lambda: xs
    key = jax.random.PRNGKey(0)
    t0 = time.time()
    model, opt_state, aux, _ = step(jnp.float32(1e-4), model, opt_state, jax.device_put(get(), bsh), key)
    jax.block_until_ready(aux["total"])
    compile_s = time.time() - t0
    # Pipelined, as in training: queue the step, then fetch and copy the next batch while
    # it runs; block only every few steps (as the training loop does when it logs).
    waits, h2d = [], []
    if args.device_prefetch:
        def host_iter():
            while True:
                yield None, get()
        dev_it = D.DevicePrefetcher(host_iter(), bsh, args.device_prefetch)
        xd = next(dev_it)[1]
    else:
        xd = jax.device_put(get(), bsh)
    t0 = time.time()
    for i in range(args.steps):
        model, opt_state, aux, _ = step(jnp.float32(1e-4), model, opt_state, xd, key)
        tw = time.time()
        if args.device_prefetch:
            xd = next(dev_it)[1]
            waits.append(time.time() - tw)
            h2d.append(0.0)
        else:
            x = get()
            waits.append(time.time() - tw)
            th = time.time()
            xd = jax.device_put(x, bsh)
            h2d.append(time.time() - th)
        if (i + 1) % 5 == 0:
            jax.block_until_ready(aux["total"])
    jax.block_until_ready(aux["total"])
    total = time.time() - t0
    t = total / args.steps
    if args.profile:
        import os
        os.makedirs(args.profile, exist_ok=True)
        with jax.profiler.trace(os.path.join(args.profile, f"b{batch}"), create_perfetto_trace=True):
            for i in range(3):
                model, opt_state, aux, _ = step(jnp.float32(1e-4), model, opt_state, xd, key)
            jax.block_until_ready(aux["total"])
    if args.device_prefetch:
        dev_it.close()
    if args.real:
        loader.close()
    mem = [d.memory_stats().get("peak_bytes_in_use", 0) / 2**30 for d in mesh.devices.flat]
    return {"batch": batch, "devices": mesh.size, "s_per_step": float(t),
            "frames_per_s": batch / float(t), "data_wait_frac": float(np.sum(waits) / total),
            "host_to_device_dispatch_frac": float(np.sum(h2d) / total),
            "step_GiB_analysis": (ma.temp_size_in_bytes + ma.argument_size_in_bytes) / 2**30,
            "compile_s": compile_s, "peak_GiB_per_device": max(mem)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="8,16,32,64")
    ap.add_argument("--n_devices", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--quantizer", default="phaedra")
    ap.add_argument("--ladder", default="B")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--data_root", default="/opt/dlami/nvme/gust3")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device_prefetch", type=int, default=2)
    ap.add_argument("--model_json", default=None)
    ap.add_argument("--trunc_mode", default="off", choices=["off", "random", "all"])
    ap.add_argument("--ladder_weight", type=float, default=1.0)
    ap.add_argument("--profile", default=None, help="directory for a profiler trace of 3 steps")
    a = ap.parse_args()
    batches = [int(v) for v in a.batches.split(",")]
    if len(batches) > 1:
        # one process per batch size, so memory from the previous size is fully released
        import subprocess, sys
        res = []
        for b in batches:
            argv = [sys.executable, "-m", "gust3tok.bench"] + \
                [x for x in sys.argv[1:]] + ["--batches", str(b), "--out", ""]
            p = subprocess.run(argv, capture_output=True, text=True)
            lines = [l for l in p.stdout.splitlines() if l.startswith("{") or "failed" in l]
            print("\n".join(lines) or f"batch {b}: no result\n{p.stderr[-800:]}", flush=True)
            got = [json.loads(l) for l in lines if l.startswith("{")]
            res += got
            if not got:
                break
        if a.out:
            with open(a.out, "w") as f:
                json.dump(res, f, indent=1)
        return
    mesh = make_mesh(a.n_devices or None)
    res = []
    for b in batches:
        try:
            r = run(b, a, mesh)
        except Exception as e:          # out of memory ends the sweep
            print(f"batch {b}: failed ({type(e).__name__}: {str(e)[:200]})")
            break
        print(json.dumps(r), flush=True)
        res.append(r)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
