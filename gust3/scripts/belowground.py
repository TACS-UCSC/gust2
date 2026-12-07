import json, sys, numpy as np
sys.path.insert(0, "/opt/dlami/nvme/gust3/scripts")
import repack_frames as R
from multiprocessing import Pool
S = "/opt/dlami/nvme/gust3/era5_1h_512x256.zarr"; O = "/opt/dlami/nvme/gust3/frames_v1"
LEVS = [1000, 850, 700, 500]
def sp_block(b):
    x = R.chunk(S, "surface_pressure", "%d.0.0" % b, (48, 512, 256)).transpose(0, 2, 1) / 100.0   # hPa, (t, lat, lon)
    return x.sum(axis=0, dtype=np.float64), x.min(axis=0), [(x < p).mean(axis=0) for p in LEVS]
if __name__ == "__main__":
    blocks = list(range(7, R.NBLK, 97))            # 121 blocks spread over all years and seasons
    with Pool(48) as p: res = p.map(sp_block, blocks)
    mean = sum(r[0] for r in res) / (48 * len(res)); mn = np.min([r[1] for r in res], axis=0)
    frac = [np.mean([r[2][k] for r in res], axis=0) for k in range(4)]
    st = np.load(O + "/static.npy"); land = st[0] > 0.5
    w = np.cos(np.deg2rad(-89.6484375 + 0.703125 * np.arange(256)))[:, None] * np.ones((1, 512)); w /= w.sum()
    print("share of the globe (by area) where the level is below the surface; %d sampled 48-hour blocks" % len(blocks))
    print("level   on average in time   always-ish (mean sp < p)   ever in sample (min sp < p)   ocean part of the time-average")
    for k, p in enumerate(LEVS):
        print("%4d    %6.2f%%              %6.2f%%                    %6.2f%%                       %6.2f%%"
              % (p, 100 * (w * frac[k]).sum(), 100 * (w * (mean < p)).sum(), 100 * (w * (mn < p)).sum(), 100 * (w * frac[k] * ~land).sum()))
    np.save(O + "/../logs/mean_sp_hpa_sample.npy", mean.astype(np.float32))
    # are the wind outliers inside a static mask?
    names = [c[2] for c in R.CHANNELS]
    rows = [json.loads(l) for l in open(O + "/pack_log.jsonl")]
    for name, p in [("u1000", 1000), ("v1000", 1000), ("u850", 850), ("v850", 850), ("u700", 700), ("v700", 700)]:
        c = names.index(name)
        bl = [r["b"] for r in rows if r["zmax"][c] > 8]
        tot = 0; inside = {0: 0, 25: 0, 50: 0}
        for b in bl[:400]:
            z = np.abs(np.load(R.shard_path(O, b), mmap_mode="r")[:, c].astype(np.float32)) > 8
            pts = z.any(axis=0); tot += int(z.sum())
            for m in inside: inside[m] += int((z & (mean < p + m)[None]).sum())
        print("%-6s blocks with |z|>8: %4d (checked %d) | points with |z|>8: %6d | inside static mask with margin 0/25/50 hPa: %s"
              % (name, len(bl), min(len(bl), 400), tot, " / ".join("%.1f%%" % (100 * inside[m] / max(tot, 1)) for m in (0, 25, 50))))
