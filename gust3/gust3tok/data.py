"""Frame reading, the random frame order, and a prefetching batch loader.

Shards: ``<root>/blocks/NNNNN.npy``, array (48, 36, 256, 512), block b holds frames 48b to
48b+47. One frame is contiguous on disk, so a frame is one ``pread``. After each read the
file's cache pages for that range are dropped (``posix_fadvise(DONTNEED)``): without it,
many parallel readers fill the page cache and stall the node in memory reclaim (seen during
the repack, 2026-11-17).

Frame order: one random permutation of the training frames per pass, seeded by
(seed, pass). The frames of a batch are a pure function of (seed, frames seen so far,
batch size), so the data position in a checkpoint is just the number of frames seen.
"""
from __future__ import annotations

import json
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

BLOCK = 48
FRAME_SHAPE = (36, 256, 512)
TRAIN = (12, 508440)            # frames [12, 508440): 1959-01-01 12 UTC to 2016 end
VAL = (508440, 525960)
TEST = (525960, 561024)
PRECIP = 34                     # channel index of tp6h_log / tp6h

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_META = os.path.join(os.path.dirname(HERE), "data_meta")


# ---------------------------------------------------------------- metadata


def load_stats(path=None):
    path = path or os.path.join(DATA_META, "stats.json")
    with open(path) as f:
        s = json.load(f)
    return np.asarray(s["mean"], np.float64), np.asarray(s["std"], np.float64), s["channels"]


def load_static(path=None):
    """(2, 256, 512) float32: land-sea mask as supplied, surface geopotential standardized
    by its own plain mean and standard deviation over the grid."""
    st = np.load(path or os.path.join(DATA_META, "static.npy")).astype(np.float64)
    st[1] = (st[1] - st[1].mean()) / st[1].std()
    return st.astype(np.float32)


def latitudes(path=None):
    return np.load(path or os.path.join(DATA_META, "coords.npz"))["latitude"]


def area_weights(path=None):
    """cos(latitude), scaled to mean 1, shape (256,)."""
    w = np.cos(np.deg2rad(latitudes(path)))
    return (w / w.mean()).astype(np.float32)


# ---------------------------------------------------------------- frame order


class FrameOrder:
    """Global position g -> frame. Pass p = g // N uses permutation seeded by (seed, p)."""

    def __init__(self, seed: int, lo: int = TRAIN[0], hi: int = TRAIN[1]):
        self.seed, self.lo, self.n = seed, lo, hi - lo
        self._cache = {}

    def _perm(self, p):
        if p not in self._cache:
            if len(self._cache) > 2:
                self._cache.pop(min(self._cache))
            self._cache[p] = np.random.default_rng([self.seed, p]).permutation(self.n)
        return self._cache[p]

    def frames(self, start: int, count: int) -> np.ndarray:
        g = np.arange(start, start + count, dtype=np.int64)
        p, i = np.divmod(g, self.n)
        out = np.empty(count, np.int64)
        for pp in np.unique(p):
            sel = p == pp
            out[sel] = self._perm(int(pp))[i[sel]]
        return out + self.lo


# ---------------------------------------------------------------- reading


class ShardReader:
    """Reads single frames from ``<root>/blocks/NNNNN.npy`` with pread + DONTNEED."""

    def __init__(self, root: str, dtype=np.float16, first_block: int = 0):
        self.root = root
        self.dtype = np.dtype(dtype)
        self.frame_bytes = int(np.prod(FRAME_SHAPE)) * self.dtype.itemsize
        self.first_block = first_block
        self._offset = None

    def path(self, block):
        return os.path.join(self.root, "blocks", "%05d.npy" % block)

    def _header(self, fd):
        with os.fdopen(os.dup(fd), "rb") as f:
            f.seek(0)
            ver = np.lib.format.read_magic(f)
            rd = (np.lib.format.read_array_header_1_0 if ver == (1, 0)
                  else np.lib.format.read_array_header_2_0)
            shape, fortran, dtype = rd(f)
            off = f.tell()
        assert shape == (BLOCK,) + FRAME_SHAPE and not fortran and dtype == self.dtype, \
            (shape, fortran, dtype)
        return off

    def read(self, frame: int, out: np.ndarray | None = None) -> np.ndarray:
        b, t = divmod(int(frame), BLOCK)
        if out is None:
            out = np.empty(FRAME_SHAPE, self.dtype)
        fd = os.open(self.path(b), os.O_RDONLY)
        try:
            if self._offset is None:
                self._offset = self._header(fd)
            off = self._offset + t * self.frame_bytes
            buf = memoryview(out.reshape(-1).view(np.uint8))
            n = 0
            while n < self.frame_bytes:
                k = os.preadv(fd, [buf[n:]], off + n)
                if k <= 0:
                    raise IOError(f"short read {self.path(b)} frame {frame}")
                n += k
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, off, self.frame_bytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return out


class BatchLoader:
    """Prefetching loader: batch i holds the frames at global positions
    [start + i*B, start + (i+1)*B) of the frame order.

    Reads run in a thread pool (pread releases the GIL); ``prefetch`` batches are kept
    ahead. Yields (frames (B,), array (B, 36, 256, 512) float16).
    """

    def __init__(self, reader: ShardReader, order: FrameOrder, batch_size: int,
                 start: int = 0, workers: int = 32, prefetch: int = 3):
        self.reader, self.order, self.B = reader, order, batch_size
        self.pos = start
        self.pool = ThreadPoolExecutor(workers)
        self.q = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        pos = self.pos
        while not self._stop.is_set():
            frames = self.order.frames(pos, self.B)
            arr = np.empty((self.B,) + FRAME_SHAPE, np.float16)
            try:
                futs = [self.pool.submit(self.reader.read, f, arr[i]) for i, f in enumerate(frames)]
                for fu in futs:
                    fu.result()
            except Exception as e:          # surface read errors to the consumer
                if self._stop.is_set():     # closed while reading: just stop
                    return
                self.q.put(e)
                return
            while not self._stop.is_set():
                try:
                    self.q.put((frames, arr), timeout=0.5)
                    break
                except queue.Full:
                    continue
            pos += self.B

    def __iter__(self):
        return self

    def __next__(self):
        item = self.q.get()
        if isinstance(item, Exception):
            raise item
        self.pos += self.B
        return item

    def close(self):
        self._stop.set()
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        self.pool.shutdown(wait=False, cancel_futures=True)


def read_frames(reader: ShardReader, frames, workers: int = 16) -> np.ndarray:
    out = np.empty((len(frames),) + FRAME_SHAPE, reader.dtype)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda a: reader.read(a[1], out[a[0]]), enumerate(frames)))
    return out


# ---------------------------------------------------------------- unit conversion


def standardized_to_physical(x, mean, std, xp=np):
    """(…, 36, H, W) standardized -> physical units. Precipitation: clip the transformed
    value at zero, then 1e-5 * (exp(v) - 1) metres (6-hour sum)."""
    m = xp.asarray(mean, x.dtype).reshape(-1, 1, 1)
    s = xp.asarray(std, x.dtype).reshape(-1, 1, 1)
    p = x * s + m
    v = xp.maximum(p[..., PRECIP, :, :], 0.0)
    tp = 1e-5 * (xp.exp(v) - 1.0)
    if xp is np:
        p = p.copy()
        p[..., PRECIP, :, :] = tp
        return p
    return p.at[..., PRECIP, :, :].set(tp)


def physical_to_standardized(p, mean, std, xp=np):
    """Inverse of the above (precipitation: log(1 + P/1e-5) on P clipped at 0)."""
    m = xp.asarray(mean, p.dtype).reshape(-1, 1, 1)
    s = xp.asarray(std, p.dtype).reshape(-1, 1, 1)
    v = xp.log1p(xp.maximum(p[..., PRECIP, :, :], 0.0) / 1e-5)
    if xp is np:
        p = p.copy()
        p[..., PRECIP, :, :] = v
    else:
        p = p.at[..., PRECIP, :, :].set(v)
    return (p - m) / s


def eval_frames(split=VAL, every_hours: int = 6) -> np.ndarray:
    """Frames at 00, 06, 12, 18 UTC (every_hours=6) in a split."""
    lo, hi = split
    f = np.arange(lo, hi)
    return f[f % every_hours == 0]


class DevicePrefetcher:
    """Copies the next ``depth`` batches to the devices in a background thread, so the
    host-to-device transfer (about 0.9 GB per step at batch 96) runs while the current
    step computes. Wraps any iterator of (frames, host array); yields (frames, device array).
    """

    def __init__(self, it, sharding, depth: int = 2):
        import jax
        self._jax = jax
        self.it, self.sharding = it, sharding
        self.q = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            for frames, arr in self.it:
                if self._stop.is_set():
                    return
                xd = self._jax.device_put(arr, self.sharding)
                xd.block_until_ready()          # the copy is done before the step needs it
                while not self._stop.is_set():
                    try:
                        self.q.put((frames, xd), timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            self.q.put(e)

    def __iter__(self):
        return self

    def __next__(self):
        item = self.q.get()
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self._stop.set()
