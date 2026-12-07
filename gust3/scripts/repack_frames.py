#!/usr/bin/env python3
"""Repack the mirrored ERA5 zarr chunks into frame-major training shards.

Source: one blosc chunk per (variable, level, 48-hour block), array (48, lon, lat) float32.
Output: one .npy per 48-hour block, array (48, 36, lat, lon) float16, standardized per channel.
        A frame is one contiguous 9.4 MB read: np.load(path, mmap_mode="r")[row].

  stats  --src ZARR --out DIR [--blocks a,b,c]   per-channel mean/std over training frames
  pack   --src ZARR --out DIR [--blocks a,b,c]   write shards (needs stats; skips finished shards)
  check  --src ZARR --out DIR --blocks a,b,c     compare shards with a direct decode
  verify --out DIR                               count shards, summarize pack logs

Needs numpy and numcodecs.
"""
import argparse, glob, hashlib, json, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLOSC_NTHREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import numcodecs
from numcodecs import blosc as _blosc
from multiprocessing import Pool

_blosc.use_threads = False

NT, NLON, NLAT, BLK = 561264, 512, 256, 48
NBLK = NT // BLK                                   # 11693, exact
LEV = {10: 5, 50: 8, 200: 14, 300: 17, 500: 21, 700: 25, 850: 30, 1000: 36}
LEVELS = [10, 50, 200, 300, 500, 700, 850, 1000]
VARS3D = [("u_component_of_wind", "u"), ("v_component_of_wind", "v"),
          ("temperature", "t"), ("geopotential", "z")]
SURF = [("2m_temperature", "t2m"), ("mean_sea_level_pressure", "msl"),
        ("total_precipitation", "tp6h_log"), ("total_column_water_vapour", "tcwv")]
CHANNELS = [(v, LEV[L], "%s%d" % (s, L)) for v, s in VARS3D for L in LEVELS] + \
           [(v, None, s) for v, s in SURF]
NC = len(CHANNELS)                                 # 36
TP_C = [n for _, _, n in CHANNELS].index("tp6h_log")
TP_EPS = 1e-5                                      # metres; FourCastNet (arXiv 2202.11214)

# frame index = hours since 1959-01-01T00
FIRST_VALID = 12                                   # ERA5 hourly precipitation is missing for 1959-01-01 00-06 UTC
                                                   # (checked over the whole record), so the first full 6-hour
                                                   # window ends at hour 12; frames 0-11 are stored but not indexed
SPLIT = {"train": [FIRST_VALID, 508440],           # 1959-01-01T05 .. 2016-12-31T23
         "val": [508440, 525960],                  # 2017-01-01 .. 2018-12-31
         "test": [525960, 561024],                 # 2019-01-01 .. 2022-12-31
         "unused": [561024, 561264]}               # 2023-01-01 .. 2023-01-10
_DEC = numcodecs.Blosc()


def read_file(path):
    """Read a whole file, then drop its pages from the page cache.

    The mirror is far larger than RAM. Without this the page cache stays full and every
    worker stalls in kernel memory reclaim (measured: 86% memory-pressure stall at 96 workers).
    """
    fd = os.open(path, os.O_RDONLY)
    try:
        n = os.fstat(fd).st_size
        parts = []
        got = 0
        while got < n:
            b = os.read(fd, n - got)
            if not b:
                break
            parts.append(b)
            got += len(b)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    assert got == n, path
    return parts[0] if len(parts) == 1 else b"".join(parts)


def chunk(src, var, key, shape, out=None):
    raw = read_file(os.path.join(src, var, key))
    if out is not None:
        _DEC.decode(raw, out=out)
        a = out
    else:
        a = np.frombuffer(_DEC.decode(raw), dtype="<f4")
    assert a.size == int(np.prod(shape)), (var, key, a.size)
    return a.reshape(shape)


def field(src, var, li, b):
    """(48, lat, lon) float32 for one channel of one block. Source axes are (time, lon, lat)."""
    key = "%d.%d.0.0" % (b, li) if li is not None else "%d.0.0" % b
    return chunk(src, var, key, (BLK, NLON, NLAT)).transpose(0, 2, 1)


def precip6(src, b):
    """log(1 + P6 / eps); P6 = sum of clipped hourly precipitation over the 6 hours ending at the frame."""
    cur = field(src, "total_precipitation", None, b)
    if b == 0:                                     # hours 0-6 are missing in the source; store 0, exclude via FIRST_VALID
        assert np.isnan(cur[:7]).all() and not np.isnan(cur[7:]).any()
        cur = np.nan_to_num(cur, nan=0.0)
    cur = np.maximum(cur, 0).astype(np.float64)
    if b > 0:
        prev = np.maximum(field(src, "total_precipitation", None, b - 1)[-5:], 0).astype(np.float64)
    else:
        prev = np.zeros((5, NLAT, NLON))
    cs = np.cumsum(np.concatenate([prev, cur], axis=0), axis=0)        # 53 hours
    s6 = cs[5:] - np.concatenate([np.zeros((1, NLAT, NLON)), cs[:-6]], axis=0)[: BLK]
    return np.log1p(s6 / TP_EPS).astype(np.float32)


_BUF = {}


def _buf(name, shape, dtype):
    if name not in _BUF:
        _BUF[name] = np.empty(shape, dtype=dtype)
    return _BUF[name]


def load_block(src, b):
    """(48, 36, lat, lon) float32 in a per-process buffer that the next call overwrites."""
    x = _buf("x", (BLK, NC, NLAT, NLON), np.float32)
    dec = _buf("dec", (BLK * NLON * NLAT,), np.float32)
    for c, (var, li, name) in enumerate(CHANNELS):
        if c == TP_C:
            x[:, c] = precip6(src, b)
        else:
            key = "%d.%d.0.0" % (b, li) if li is not None else "%d.0.0" % b
            x[:, c] = chunk(src, var, key, (BLK, NLON, NLAT), out=dec).transpose(0, 2, 1)
    return x


def lat_weights():
    lat = -89.6484375 + 0.703125 * np.arange(NLAT)
    w = np.cos(np.deg2rad(lat))
    return w / w.sum()


def _stats_block(a):
    src, b = a
    g = b * BLK + np.arange(BLK)
    m = (g >= SPLIT["train"][0]) & (g < SPLIT["train"][1])
    if not m.any():
        return None
    x = load_block(src, b)
    rows = np.nonzero(m)[0]
    w = lat_weights()
    sq = _buf("sq", (NLAT, NLON), np.float64)
    out = np.zeros((NC, 6))
    for c in range(NC):
        rs = np.zeros(NLAT)
        rss = np.zeros(NLAT)
        mn, mx = np.inf, -np.inf
        for t in rows:
            f = x[t, c]
            rs += f.sum(axis=1, dtype=np.float64)
            np.multiply(f, f, out=sq, dtype=np.float64)
            rss += sq.sum(axis=1)
            mn = min(mn, float(f.min()))
            mx = max(mx, float(f.max()))
        out[c] = (rs.sum(), rss.sum(), (rs * w).sum(), (rss * w).sum(), mn, mx)
    return b, int(m.sum()), out


def cmd_stats(src, out, blocks, procs):
    os.makedirs(out, exist_ok=True)
    last_train_block = (SPLIT["train"][1] - 1) // BLK
    blocks = blocks if blocks else list(range(0, last_train_block + 1))
    n = 0
    acc = np.zeros((NC, 4))
    mn = np.full(NC, np.inf)
    mx = np.full(NC, -np.inf)
    t0 = time.time()
    with Pool(procs) as p:
        for i, r in enumerate(p.imap_unordered(_stats_block, [(src, b) for b in blocks], chunksize=4)):
            if r is None:
                continue
            _, k, o = r
            n += k
            acc += o[:, :4]
            mn = np.minimum(mn, o[:, 4])
            mx = np.maximum(mx, o[:, 5])
            if i % 500 == 0:
                print("stats %d/%d blocks, %.0f s" % (i + 1, len(blocks), time.time() - t0), flush=True)
    npts = n * NLAT * NLON
    mean = acc[:, 0] / npts
    std = np.sqrt(acc[:, 1] / npts - mean ** 2)
    mean_w = acc[:, 2] / (n * NLON)
    std_w = np.sqrt(acc[:, 3] / (n * NLON) - mean_w ** 2)
    st = {"definition": "plain mean and population standard deviation per channel over all grid points "
                        "and all training frames (no area weighting); precipitation after the log transform. "
                        "mean_area/std_area are the cos(latitude)-weighted equivalents, for reference only.",
          "frames": n, "frame_range": SPLIT["train"] if len(blocks) > last_train_block else "subset %s" % blocks,
          "channels": [c[2] for c in CHANNELS], "mean": mean.tolist(), "std": std.tolist(),
          "mean_area": mean_w.tolist(), "std_area": std_w.tolist(), "min": mn.tolist(), "max": mx.tolist()}
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(st, f, indent=1)
    print("stats over %d frames in %.0f s" % (n, time.time() - t0))
    for c in range(NC):
        print("%-9s mean %12.5g std %11.5g | area mean %12.5g std %11.5g | min %11.4g max %11.4g"
              % (st["channels"][c], mean[c], std[c], mean_w[c], std_w[c], mn[c], mx[c]))


def load_stats(out):
    p = os.path.join(out, "stats.json")
    raw = open(p, "rb").read()
    st = json.loads(raw)
    assert st["channels"] == [c[2] for c in CHANNELS]
    return (np.array(st["mean"], dtype=np.float32)[None, :, None, None],
            np.array(st["std"], dtype=np.float32)[None, :, None, None],
            hashlib.sha256(raw).hexdigest())


def shard_path(out, b):
    return os.path.join(out, "blocks", "%05d.npy" % b)


SHARD_BYTES = BLK * NC * NLAT * NLON * 2 + 128


def _pack_block(a):
    src, out, b, mean, std = a
    dst = shard_path(out, b)
    if os.path.exists(dst) and os.path.getsize(dst) == SHARD_BYTES:
        return {"b": b, "skip": True}
    x = load_block(src, b)
    z = _buf("z", (BLK, NC, NLAT, NLON), np.float16)
    zmax = np.zeros(NC)
    err = np.zeros(NC)
    for c in range(NC):
        xc = x[:, c]
        assert np.isfinite(xc).all(), "non-finite source values in block %d channel %d" % (b, c)
        xc -= mean[0, c, 0, 0]
        xc /= std[0, c, 0, 0]
        zmax[c] = float(np.abs(xc).max())
        assert zmax[c] < 6.0e4, "float16 overflow in block %d channel %d" % (b, c)
        z[:, c] = xc
        err[c] = float(np.abs(z[:, c].astype(np.float32) - xc).max())
    tmp = dst + ".tmp%d" % os.getpid()
    with open(tmp, "wb") as f:
        np.save(f, z)
        f.flush()
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    assert os.path.getsize(tmp) == SHARD_BYTES, os.path.getsize(tmp)
    os.replace(tmp, dst)
    return {"b": b, "skip": False, "zmax": zmax.tolist(), "err": err.tolist()}


def cmd_pack(src, out, blocks, procs):
    mean, std, sha = load_stats(out)
    os.makedirs(os.path.join(out, "blocks"), exist_ok=True)
    mp = os.path.join(out, "meta.json")
    if os.path.exists(mp):
        old = json.load(open(mp))
        assert old["stats_sha256"] == sha, "stats.json changed since packing started; refusing to mix shards"
    lat = -89.6484375 + 0.703125 * np.arange(NLAT)
    lon = 0.703125 * np.arange(NLON)
    meta = {"source": "WeatherBench2 ERA5 1959-2023_01_10-full_37-1h-512x256_equiangular_conservative.zarr",
            "shard": "blocks/%05d.npy, block b holds frames b*48 .. b*48+47",
            "array": "(48, 36, 256, 512) float16 = (time, channel, latitude, longitude)",
            "latitude": "south to north, %.7f to %.7f" % (lat[0], lat[-1]),
            "longitude": "eastward from 0, %.7f to %.7f" % (lon[0], lon[-1]),
            "frame_index": "hours since 1959-01-01T00 UTC",
            "values": "standardized: (x - mean) / std with stats.json; physical = value * std + mean",
            "precipitation": "tp6h_log = log(1 + P6/1e-5), P6 in metres = sum of hourly total_precipitation "
                             "(negatives clipped to 0) over the 6 hours ending at the frame time",
            "first_valid_frame": FIRST_VALID, "split_frames": SPLIT, "n_frames": NT, "n_blocks": NBLK,
            "block": BLK, "channels": [c[2] for c in CHANNELS],
            "channel_source": [[c[0], c[1]] for c in CHANNELS], "stats_sha256": sha}
    with open(mp, "w") as f:
        json.dump(meta, f, indent=1)
    # static fields, (lat, lon) float32
    st = np.stack([chunk(src, v, "0.0", (NLON, NLAT)).T for v in ("land_sea_mask", "geopotential_at_surface")])
    np.save(os.path.join(out, "static.npy"), st.astype(np.float32))
    np.savez(os.path.join(out, "coords.npz"), latitude=lat, longitude=lon,
             static_names=np.array(["land_sea_mask", "geopotential_at_surface"]))
    blocks = blocks if blocks else list(range(NBLK))
    t0 = time.time()
    done = 0
    with open(os.path.join(out, "pack_log.jsonl"), "a", buffering=1) as log, Pool(procs) as p:
        for r in p.imap_unordered(_pack_block, [(src, out, b, mean, std) for b in blocks], chunksize=2):
            done += 1
            if not r["skip"]:
                log.write(json.dumps(r) + "\n")
            if done % 200 == 0 or done == len(blocks):
                print("pack %d/%d blocks, %.0f s" % (done, len(blocks), time.time() - t0), flush=True)
    print("pack finished in %.0f s" % (time.time() - t0))


def cmd_check(src, out, blocks):
    mean, std, _ = load_stats(out)
    names = [c[2] for c in CHANNELS]
    rng = np.random.default_rng(0)
    for b in blocks:
        z = np.load(shard_path(out, b), mmap_mode="r")
        assert z.shape == (BLK, NC, NLAT, NLON) and z.dtype == np.float16
        worst = 0.0
        for c, (var, li, name) in enumerate(CHANNELS):
            if c == TP_C:
                continue
            ref = field(src, var, li, b)                               # independent decode
            t, i, j = rng.integers(0, BLK, 2000), rng.integers(0, NLAT, 2000), rng.integers(0, NLON, 2000)
            phys = z[t, c, i, j].astype(np.float64) * std[0, c, 0, 0] + mean[0, c, 0, 0]
            worst = max(worst, float(np.abs(phys - ref[t, i, j]).max() / std[0, c, 0, 0]))
        # precipitation by hand, hour by hour, at a few points and rows (rows 0-4 cross the block boundary)
        perr = 0.0
        tp = np.maximum(np.nan_to_num(chunk(src, "total_precipitation", "%d.0.0" % b, (BLK, NLON, NLAT)), nan=0.0), 0).astype(np.float64)
        tpp = np.maximum(chunk(src, "total_precipitation", "%d.0.0" % (b - 1), (BLK, NLON, NLAT)), 0).astype(np.float64) if b > 0 else None
        for r in (0, 1, 4, 5, 6, 23, 47):
            for _ in range(200):
                i, j = int(rng.integers(0, NLAT)), int(rng.integers(0, NLON))
                s = 0.0
                for h in range(r - 5, r + 1):
                    s += tp[h, j, i] if h >= 0 else (tpp[BLK + h, j, i] if tpp is not None else 0.0)
                want = np.log1p(s / TP_EPS)
                got = float(z[r, TP_C, i, j]) * std[0, TP_C, 0, 0] + mean[0, TP_C, 0, 0]
                perr = max(perr, abs(got - want) / std[0, TP_C, 0, 0])
        print("block %5d: worst round-trip error %.2e std (fields), %.2e std (precipitation by hand)" % (b, worst, perr))
    b = blocks[-1]
    z = np.load(shard_path(out, b), mmap_mode="r")
    phys = np.asarray(z[0], dtype=np.float64) * std[0, :, 0, 0][:, None, None] + mean[0, :, 0, 0][:, None, None]
    w = lat_weights()[:, None]
    print("area-mean of each channel, block %d frame 0:" % b)
    for k in range(0, NC, 8):
        print("  " + "  ".join("%s=%.5g" % (names[c], (phys[c] * w).sum() / NLON) for c in range(k, min(k + 8, NC))))
    c = names.index("t2m")
    zm = phys[c].mean(axis=1)
    print("zonal-mean t2m, south to north, every 16th row: " + " ".join("%.0f" % v for v in zm[::16]))
    st = np.load(os.path.join(out, "static.npy"))
    print("static: land fraction (area) %.3f, max surface height %.0f m" % ((st[0] * w).sum() / NLON, st[1].max() / 9.80665))


def _drop(paths):
    n = 0
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
            n += 1
        except OSError:
            pass
    return n


def cmd_dropcache(root, procs):
    """Drop page-cache pages of every file under root (our own files only; needs no privileges)."""
    paths = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs]
    k = max(1, len(paths) // (procs * 8))
    with Pool(procs) as p:
        n = sum(p.imap_unordered(_drop, [paths[i:i + k] for i in range(0, len(paths), k)]))
    print("dropped cache for %d files under %s" % (n, root))


def cmd_verify(out):
    files = sorted(glob.glob(os.path.join(out, "blocks", "*.npy")))
    bad = [f for f in files if os.path.getsize(f) != SHARD_BYTES]
    have = {int(os.path.basename(f)[:5]) for f in files}
    missing = [b for b in range(NBLK) if b not in have]
    tmp = glob.glob(os.path.join(out, "blocks", "*.tmp*"))
    zmax = np.zeros(NC)
    err = np.zeros(NC)
    n = 0
    for line in open(os.path.join(out, "pack_log.jsonl")):
        r = json.loads(line)
        zmax = np.maximum(zmax, r["zmax"])
        err = np.maximum(err, r["err"])
        n += 1
    names = [c[2] for c in CHANNELS]
    print("shards %d of %d, wrong size %d, missing %d, leftover temp files %d, total %.3f TB"
          % (len(files), NBLK, len(bad), len(missing), len(tmp), len(files) * SHARD_BYTES / 1e12))
    print("log entries %d | largest |z| %.1f (%s) | largest float16 rounding error %.2e std (%s)"
          % (n, zmax.max(), names[int(zmax.argmax())], err.max(), names[int(err.argmax())]))
    print("largest |z| per channel: " + " ".join("%s=%.1f" % (names[c], zmax[c]) for c in range(NC)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["stats", "pack", "check", "verify", "dropcache"])
    ap.add_argument("--src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default="")
    ap.add_argument("--procs", type=int, default=64)
    a = ap.parse_args()
    blocks = [int(s) for s in a.blocks.split(",") if s]
    if a.cmd == "stats":
        cmd_stats(a.src, a.out, blocks, a.procs)
    elif a.cmd == "pack":
        cmd_pack(a.src, a.out, blocks, a.procs)
    elif a.cmd == "check":
        cmd_check(a.src, a.out, blocks)
    elif a.cmd == "dropcache":
        cmd_dropcache(a.out, a.procs)
    else:
        cmd_verify(a.out)
