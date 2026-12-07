"""Token extraction (TOKENIZER_SPEC.md section 12, "Token extraction").

Whole encoder and quantizer in float32 (matmul precision "highest"), fixed batch layout
(the last batch is padded to the full size), input always the float16 standardized frame,
deterministic XLA kernels, and one frame per step of a compiled loop, so the ids do not
depend on the batch size or the number of devices.

    python -m gust3tok.extract --ckpt RUN/cooldown_pass_005/final --out TOK --split train \
        --gpus 3,4,5,6
    python -m gust3tok.extract --compare TOK_A TOK_B         # determinism check 3
    python -m gust3tok.extract ... --split train --every 6   # 00/06/12/18 UTC only

Each process uses one GPU. With --gpus, one process per listed GPU encodes a contiguous
part of the frames, and the parts are merged at the end. Every frame is encoded by the same
single-device program, so the ids do not depend on the number of GPUs.

Output in --out:
    frames.npy              (n,) frame indices
    ids_<code>.npy          (n, positions) one file per code (shape, amp | fsq | bits);
                            uint16 when the code has at most 65,536 ids, else int32.
                            Positions run scale by scale, coarse to fine, row-major
                            (latitude south to north, then longitude) inside a scale.
    layout.json             ladder, offsets per scale, code names and sizes, checkpoint
"""
from __future__ import annotations

import os

# Deterministic GPU kernels and no autotuning: without these, two identical runs give a few
# different amplitude ids (the 1,022-level code turns 1-ulp differences into id changes).
# Must be set before JAX starts.
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                           " --xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0").strip()

import argparse
import json
import time

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from . import data as D


def make_encode(static):
    st = jnp.asarray(static, jnp.float32)

    @eqx.filter_jit
    def encode(model, x):
        with jax.default_matmul_precision("highest"):
            def one(xx):
                z = model.encoder(xx.astype(jnp.float32), st)
                ids = model.rq(z.astype(jnp.float32)).ids
                n_codes = len(ids[0])
                return tuple(jnp.concatenate([idk[c].reshape(-1) for idk in ids])
                             for c in range(n_codes))
            # One frame at a time inside the program (lax.map): the per-frame computation is
            # then the same compiled loop body whatever the batch size or device count, so
            # the ids do not depend on them. (A vmapped batch compiles differently per
            # batch shape and flips a few amplitude ids.)
            return jax.lax.map(one, x)
    return encode


def to_f32(model):
    return jax.tree.map(lambda a: a.astype(jnp.float32)
                        if eqx.is_array(a) and jnp.issubdtype(a.dtype, jnp.floating) else a, model)


def extract(ckpt, out, frames, batch=32, data_root="/opt/dlami/nvme/gust3", workers=16,
            log=print, n_gpus_total=1):
    """Single device. Writes frames.npy, ids_<code>.npy and layout.json into out."""
    from .train import load_checkpoint
    jax.config.update("jax_default_matmul_precision", "highest")
    # At least 2 frames per batch: a 1-trip loop is unrolled by XLA into a different
    # program, which flips a few amplitude ids (seen at batch 1 against batches 2-4).
    batch = max(batch, 2)
    model, _, state = load_checkpoint(ckpt)
    model = jax.device_put(to_f32(model), jax.devices()[0])
    q = model.rq.quantizer
    ladder = model.rq.ladder
    npos = int(sum(h * w for h, w in ladder))
    reader = D.ShardReader(os.path.join(data_root, "frames_v1"), np.float16)
    encode = make_encode(D.load_static())
    os.makedirs(out, exist_ok=True)
    frames = np.asarray(frames, np.int64)
    np.save(os.path.join(out, "frames.npy"), frames)
    files = []
    for name, size in zip(q.code_names, q.code_sizes):
        dt = np.uint16 if size <= 65536 else np.int32
        files.append(np.lib.format.open_memmap(os.path.join(out, f"ids_{name}.npy"), "w+", dt,
                                               (len(frames), npos)))
    offsets = np.concatenate([[0], np.cumsum([h * w for h, w in ladder])]).tolist()
    with open(os.path.join(out, "layout.json"), "w") as f:
        json.dump({"ladder": ladder, "offsets": offsets, "positions": npos,
                   "codes": list(q.code_names), "code_sizes": list(q.code_sizes),
                   "checkpoint": os.path.abspath(ckpt), "step": state["step"],
                   "batch": batch, "n_gpus": n_gpus_total, "device": str(jax.devices()[0]),
                   "dtype": "float32, matmul precision highest"}, f, indent=1)
    t0 = time.time()
    for i in range(0, len(frames), batch):
        fr = frames[i:i + batch]
        n = len(fr)
        x = D.read_frames(reader, fr, workers)
        if n < batch:
            x = np.concatenate([x, np.repeat(x[-1:], batch - n, 0)], 0)
        ids = encode(model, jnp.asarray(x))
        for f_, a in zip(files, ids):
            f_[i:i + n] = np.asarray(a)[:n]
        if (i // batch) % 100 == 0:
            r = (i + n) / max(time.time() - t0, 1e-9)
            log(f"{i + n}/{len(frames)} frames, {r:.1f} frames/s")
    for f_ in files:
        f_.flush()
    return out


def compare(a, b):
    la, lb = (json.load(open(os.path.join(d, "layout.json"))) for d in (a, b))
    fa, fb = (np.load(os.path.join(d, "frames.npy")) for d in (a, b))
    common, ia, ib = np.intersect1d(fa, fb, return_indices=True)
    print(f"{a}: batch {la['batch']}, {la.get('n_gpus')} GPUs; "
          f"{b}: batch {lb['batch']}, {lb.get('n_gpus')} GPUs; {len(common)} common frames")
    ok = True
    for name in la["codes"]:
        x = np.load(os.path.join(a, f"ids_{name}.npy"), mmap_mode="r")[ia]
        y = np.load(os.path.join(b, f"ids_{name}.npy"), mmap_mode="r")[ib]
        diff = x != y
        print(f"  {name}: {diff.sum()} of {diff.size} ids differ "
              f"({diff.any(1).sum()} frames affected)")
        ok &= not diff.any()
    print("IDENTICAL" if ok else "DIFFERENT")
    return ok


def merge(out, n):
    """Concatenate out/part_0..part_{n-1} (contiguous frame ranges) into out/."""
    import shutil
    parts = [os.path.join(out, f"part_{i}") for i in range(n)]
    lay = json.load(open(os.path.join(parts[0], "layout.json")))
    fr = np.concatenate([np.load(os.path.join(p, "frames.npy")) for p in parts])
    np.save(os.path.join(out, "frames.npy"), fr)
    for name in lay["codes"]:
        srcs = [np.load(os.path.join(p, f"ids_{name}.npy"), mmap_mode="r") for p in parts]
        dst = np.lib.format.open_memmap(os.path.join(out, f"ids_{name}.npy"), "w+",
                                        srcs[0].dtype, (len(fr), srcs[0].shape[1]))
        i = 0
        for a in srcs:
            dst[i:i + len(a)] = a
            i += len(a)
        dst.flush()
    lay["n_gpus"] = n
    with open(os.path.join(out, "layout.json"), "w") as f:
        json.dump(lay, f, indent=1)
    for p in parts:                      # parts were created by this run; merged copy kept
        shutil.rmtree(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--out")
    ap.add_argument("--split", choices=["train", "val", "test"])
    ap.add_argument("--frames", help="lo,hi frame range (instead of --split)")
    ap.add_argument("--every", type=int, default=1,
                    help="keep frames with index %% every == 0 (6: 00/06/12/18 UTC, as evaluate)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--gpus", default=None, help="comma list of GPU ids, one process each")
    ap.add_argument("--part", default=None, help="internal: i/n")
    ap.add_argument("--data_root", default="/opt/dlami/nvme/gust3")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        raise SystemExit(0 if compare(*a.compare) else 1)
    lo, hi = (map(int, a.frames.split(",")) if a.frames else
              {"train": D.TRAIN, "val": D.VAL, "test": D.TEST}[a.split])
    frames = np.arange(lo, hi)
    frames = frames[frames % a.every == 0]
    if a.gpus and len(a.gpus.split(",")) > 1:
        import subprocess, sys
        gpus = a.gpus.split(",")
        n = len(gpus)
        procs = []
        for i, g in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g)
            argv = [sys.executable, "-m", "gust3tok.extract", "--ckpt", a.ckpt, "--out", a.out,
                    "--frames", f"{lo},{hi}", "--every", str(a.every), "--batch", str(a.batch), "--part", f"{i}/{n}",
                    "--data_root", a.data_root]
            procs.append(subprocess.Popen(argv, env=env))
        codes = [p.wait() for p in procs]
        if any(codes):
            raise SystemExit(f"part failed: exit codes {codes}")
        merge(a.out, n)
        return
    if a.gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus      # before JAX touches the GPU
    out, n_total = a.out, 1
    if a.part:
        i, n = map(int, a.part.split("/"))
        frames = np.array_split(frames, n)[i]
        out, n_total = os.path.join(a.out, f"part_{i}"), n
    extract(a.ckpt, out, frames, a.batch, a.data_root, n_gpus_total=n_total)


if __name__ == "__main__":
    main()
