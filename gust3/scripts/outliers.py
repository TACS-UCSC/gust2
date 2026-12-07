import json, sys, numpy as np
sys.path.insert(0, "/opt/dlami/nvme/gust3/scripts")
import repack_frames as R
O = "/opt/dlami/nvme/gust3/frames_v1"
names = [c[2] for c in R.CHANNELS]
rows = [json.loads(l) for l in open(O + "/pack_log.jsonl")]
rows.sort(key=lambda r: r["b"])
Z = np.array([r["zmax"] for r in rows]); B = np.array([r["b"] for r in rows])
print("blocks (of %d) whose largest |z| exceeds a threshold, per channel:" % len(B))
for c in np.argsort(-Z.max(axis=0))[:10]:
    print("  %-6s max %.1f | >8: %5d  >12: %5d  >20: %5d | median block max %.1f" % (names[c], Z[:, c].max(), (Z[:, c] > 8).sum(), (Z[:, c] > 12).sum(), (Z[:, c] > 20).sum(), np.median(Z[:, c])))
st = json.load(open(O + "/stats.json")); mean = np.array(st["mean"]); std = np.array(st["std"])
lat = -89.6484375 + 0.703125 * np.arange(256); lon = 0.703125 * np.arange(512)
sp_static = np.load(O + "/static.npy")[1] / 9.80665
base = np.datetime64("1959-01-01T00")
for name in ["u1000", "u850", "v1000", "u10"]:
    c = names.index(name)
    top = B[np.argsort(-Z[:, c])[:3]]
    for b in top:
        z = np.load(R.shard_path(O, int(b)), mmap_mode="r")[:, c].astype(np.float32)
        t, i, j = np.unravel_index(np.abs(z).argmax(), z.shape)
        n10 = int((np.abs(z) > 10).sum())
        print("%-6s block %5d %s  lat %6.1f lon %6.1f  value %8.1f (z=%5.1f)  surface height %5.0f m  points with |z|>10 in block: %d  neighbours: %s"
              % (name, b, str(base + np.timedelta64(int(b) * 48 + int(t), "h")), lat[i], lon[j], z[t, i, j] * std[c] + mean[c], z[t, i, j], sp_static[i, j], n10,
                 " ".join("%.0f" % (z[t, i, (j + d) % 512] * std[c] + mean[c]) for d in (-2, -1, 1, 2))))
    yrs = 1959 + (B[Z[:, c] > 12] * 48 / 8766).astype(int)
    if len(yrs): print("   years of blocks with |z|>12:", dict(zip(*np.unique(yrs // 10 * 10, return_counts=True))))
