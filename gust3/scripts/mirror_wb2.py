#!/usr/bin/env python3
"""Mirror selected chunks of the public WeatherBench2 ERA5 zarr store to local disk.

Standard library only. Chunks are copied byte for byte (no decoding), so the
local folder is itself a valid zarr v2 store holding a subset of the arrays.

  plan   --root DIR            fetch metadata, write filtered .zmetadata and manifest
  run    --root DIR [--procs N --threads M --limit K]
  status --root DIR
  verify --root DIR
"""
import argparse, base64, glob, hashlib, http.client, json, os, queue, random, re, sys, threading, time
from multiprocessing import Process

HOST = "storage.googleapis.com"
PREFIX = "/weatherbench2/datasets/era5/1959-2023_01_10-full_37-1h-512x256_equiangular_conservative.zarr"
UA = "zarr-mirror/1.0"

# level value (hPa) -> index on the store's 37-level axis (decoded and checked 2026-11-14)
LEV = {10: 5, 50: 8, 200: 14, 300: 17, 500: 21, 700: 25, 850: 30, 1000: 36}
MAIN_LEVELS = [10, 50, 200, 300, 500, 700, 850, 1000]
VARS_3D = {
    "u_component_of_wind": MAIN_LEVELS,
    "v_component_of_wind": MAIN_LEVELS,
    "temperature": MAIN_LEVELS,
    "geopotential": MAIN_LEVELS,
    "specific_humidity": [300, 500, 700, 850, 1000],
}
VARS_2D = [
    "2m_temperature", "mean_sea_level_pressure", "total_precipitation",
    "total_column_water_vapour", "10m_u_component_of_wind", "10m_v_component_of_wind",
    "surface_pressure", "sea_surface_temperature", "sea_ice_cover",
    "mean_top_downward_short_wave_radiation_flux",
]
COORDS = ["level", "latitude", "longitude", "time"]


def get(path, tries=6):
    for a in range(tries):
        try:
            c = http.client.HTTPSConnection(HOST, timeout=60)
            c.request("GET", PREFIX + "/" + path, headers={"User-Agent": UA})
            r = c.getresponse()
            body = r.read()
            if r.status == 200:
                return body
            if r.status == 404:
                return None
            raise IOError("http %d" % r.status)
        except Exception:
            if a == tries - 1:
                raise
            time.sleep(1 + a)


def plan(root):
    os.makedirs(os.path.join(root, "_mirror"), exist_ok=True)
    meta = json.loads(get(".zmetadata"))
    md = meta["metadata"]
    arrays = sorted(k[:-8] for k in md if k.endswith("/.zarray"))
    static = [a for a in arrays if a not in COORDS and len(md[a + "/.zarray"]["shape"]) == 2]
    keep = COORDS + static + VARS_2D + list(VARS_3D)
    for v in keep:
        assert v + "/.zarray" in md, v
    small, big = [], []
    for v in COORDS + static:
        z = md[v + "/.zarray"]
        n = [-(-s // c) for s, c in zip(z["shape"], z["chunks"])]
        if len(n) == 1:
            small += ["%s/%d" % (v, i) for i in range(n[0])]
        else:
            assert n == [1, 1]
            small.append(v + "/0.0")
    nt = None
    for v in VARS_2D + list(VARS_3D):
        z = md[v + "/.zarray"]
        assert z["chunks"][0] == 48 and z["chunks"][-2:] == [512, 256], (v, z["chunks"])
        n = -(-z["shape"][0] // 48)
        nt = n if nt is None else nt
        assert n == nt
    for t in range(nt):                      # time-major: spreads requests over many prefixes
        for v in VARS_2D:
            big.append("%s/%d.0.0" % (v, t))
        for v, levs in VARS_3D.items():
            for L in levs:
                big.append("%s/%d.%d.0.0" % (v, t, LEV[L]))
    # filtered metadata so the local store only advertises what was pulled
    fm = {k: v for k, v in md.items() if "/" not in k or k.split("/")[0] in keep}
    with open(os.path.join(root, ".zmetadata"), "w") as f:
        json.dump({"metadata": fm, "zarr_consolidated_format": 1}, f, indent=1)
    for k, v in fm.items():
        p = os.path.join(root, k)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            json.dump(v, f, indent=1)
    with open(os.path.join(root, "_mirror", "manifest.txt"), "w") as f:
        f.write("\n".join(small + big) + "\n")
    with open(os.path.join(root, "_mirror", "selection.json"), "w") as f:
        json.dump({"source": "https://" + HOST + PREFIX, "levels_hPa_to_index": LEV,
                   "vars_3d": VARS_3D, "vars_2d": VARS_2D, "static": static,
                   "time_chunks": nt, "note": "3D arrays keep the 37-level axis; levels not listed were not pulled and read as NaN"}, f, indent=1)
    print("arrays kept: %d  objects: %d (%d small + %d chunks), time chunks %d"
          % (len(keep), len(small) + len(big), len(small), len(big), nt))


class Conn:
    def __init__(self):
        self.c = None

    def get(self):
        if self.c is None:
            self.c = http.client.HTTPSConnection(HOST, timeout=120)
        return self.c

    def reset(self):
        try:
            if self.c is not None:
                self.c.close()
        except Exception:
            pass
        self.c = None


def fetch(conn, key, root):
    dst = os.path.join(root, key)
    if os.path.exists(dst):
        return "skip", 0, ""
    tmp = "%s.part%d_%d" % (dst, os.getpid(), threading.get_ident())
    err = ""
    for attempt in range(8):
        try:
            c = conn.get()
            c.request("GET", PREFIX + "/" + key, headers={"User-Agent": UA})
            r = c.getresponse()
            if r.status == 404:
                r.read()
                return "missing", 0, ""
            if r.status != 200:
                r.read()
                raise IOError("http %d" % r.status)
            n = int(r.getheader("Content-Length"))
            m = re.search(r"md5=([A-Za-z0-9+/=]+)", r.getheader("x-goog-hash") or "")
            h = hashlib.md5()
            got = 0
            with open(tmp, "wb", buffering=0) as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    h.update(b)
                    got += len(b)
            if got != n:
                raise IOError("short read %d of %d" % (got, n))
            if m and base64.b64encode(h.digest()).decode() != m.group(1):
                raise IOError("md5 mismatch")
            os.replace(tmp, dst)
            return ("ok" if m else "ok_nomd5"), got, ""
        except Exception as e:
            err = repr(e)[:200]
            conn.reset()
            time.sleep(min(30.0, 0.5 * 2 ** attempt) * (0.5 + random.random()))
    try:
        os.remove(tmp)
    except OSError:
        pass
    return "fail", 0, err


def worker_proc(idx, keys, root, threads):
    q = queue.Queue()
    for k in keys:
        q.put(k)
    st = {"ok": 0, "ok_nomd5": 0, "skip": 0, "missing": 0, "fail": 0, "bytes": 0}
    lock = threading.Lock()
    logdir = os.path.join(root, "_mirror")
    bad = open(os.path.join(logdir, "problems.%03d.txt" % idx), "a", buffering=1)

    def loop():
        conn = Conn()
        while True:
            try:
                k = q.get_nowait()
            except queue.Empty:
                break
            s, n, err = fetch(conn, k, root)
            with lock:
                st[s] += 1
                st["bytes"] += n
                if s in ("missing", "fail", "ok_nomd5"):
                    bad.write("%s\t%s\t%s\n" % (s, k, err))
        conn.reset()

    ts = [threading.Thread(target=loop, daemon=True) for _ in range(threads)]
    for t in ts:
        t.start()
    prog = open(os.path.join(logdir, "progress.%03d.jsonl" % idx), "a", buffering=1)
    while True:
        alive = any(t.is_alive() for t in ts)
        with lock:
            rec = dict(st, t=time.time(), left=q.qsize(), done=not alive)
        prog.write(json.dumps(rec) + "\n")
        if not alive:
            break
        time.sleep(10)


def run(root, procs, threads, limit):
    keys = open(os.path.join(root, "_mirror", "manifest.txt")).read().split()
    if limit:
        keys = keys[:limit]
    with open(os.path.join(root, "_mirror", "run.pid"), "w") as f:
        f.write(str(os.getpid()))
    for p in glob.glob(os.path.join(root, "_mirror", "progress.*.jsonl")):
        os.remove(p)
    ps = [Process(target=worker_proc, args=(i, keys[i::procs], root, threads)) for i in range(procs)]
    t0 = time.time()
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    print("finished in %.0f s" % (time.time() - t0))


def status(root):
    tot = {}
    rate = 0.0
    files = sorted(glob.glob(os.path.join(root, "_mirror", "progress.*.jsonl")))
    done = 0
    for p in files:
        lines = open(p).read().strip().split("\n")
        if not lines or not lines[0]:
            continue
        a = json.loads(lines[-1])
        for k, v in a.items():
            if k not in ("t", "done"):
                tot[k] = tot.get(k, 0) + v
        done += bool(a.get("done"))
        if len(lines) >= 4 and not a.get("done"):
            b = json.loads(lines[-4])
            rate += (a["bytes"] - b["bytes"]) / max(a["t"] - b["t"], 1e-9)
    n = len(open(os.path.join(root, "_mirror", "manifest.txt")).read().split())
    got = tot.get("ok", 0) + tot.get("ok_nomd5", 0) + tot.get("skip", 0)
    print("manifest %d | this run: downloaded %d (%.2f TB), already present %d, missing(404) %d, failed %d, queued %d"
          % (n, tot.get("ok", 0) + tot.get("ok_nomd5", 0), tot.get("bytes", 0) / 1e12, tot.get("skip", 0),
             tot.get("missing", 0), tot.get("fail", 0), tot.get("left", 0)))
    print("workers %d, finished %d | current rate %.2f GB/s | no-md5 objects %d"
          % (len(files), done, rate / 1e9, tot.get("ok_nomd5", 0)))
    if rate > 0 and got:
        per = tot.get("bytes", 0) / max(tot.get("ok", 0) + tot.get("ok_nomd5", 0), 1)
        print("estimated time left %.1f h" % (tot.get("left", 0) * per / rate / 3600))


def verify(root):
    keys = open(os.path.join(root, "_mirror", "manifest.txt")).read().split()
    absent = [k for k in keys if not os.path.exists(os.path.join(root, k))]
    parts = glob.glob(os.path.join(root, "*", "*.part*"))
    size = 0
    for k in keys:
        try:
            size += os.path.getsize(os.path.join(root, k))
        except OSError:
            pass
    print("manifest %d, present %d, absent %d, leftover partial files %d, total %.3f TB"
          % (len(keys), len(keys) - len(absent), len(absent), len(parts), size / 1e12))
    with open(os.path.join(root, "_mirror", "absent.txt"), "w") as f:
        f.write("\n".join(absent) + ("\n" if absent else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "status", "verify"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "plan":
        plan(a.root)
    elif a.cmd == "run":
        run(a.root, a.procs, a.threads, a.limit)
    elif a.cmd == "status":
        status(a.root)
    else:
        verify(a.root)
