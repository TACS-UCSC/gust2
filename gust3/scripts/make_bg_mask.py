import sys, json, numpy as np
sys.path.insert(0, "/opt/dlami/nvme/gust3/scripts")
import repack_frames as R
from multiprocessing import Pool
S = "/opt/dlami/nvme/gust3/era5_1h_512x256.zarr"; O = "/opt/dlami/nvme/gust3/frames_v1"
LEVS = [1000, 850, 700]; MARGIN = 0.0   # a 25 hPa margin masks the whole 1000 hPa level (mean surface pressure never exceeds 1022 hPa)
def f(b):
    g = b * 48 + np.arange(48); m = (g >= R.SPLIT["train"][0]) & (g < R.SPLIT["train"][1])
    x = R.chunk(S, "surface_pressure", "%d.0.0" % b, (48, 512, 256)).transpose(0, 2, 1)[m]
    return x.sum(axis=0, dtype=np.float64), int(m.sum())
if __name__ == "__main__":
    last = (R.SPLIT["train"][1] - 1) // 48
    with Pool(96) as p: res = p.map(f, range(last + 1), chunksize=16)
    n = sum(r[1] for r in res); mean = sum(r[0] for r in res) / n / 100.0      # hPa, (lat, lon)
    mask = np.stack([mean < p + MARGIN for p in LEVS])                        # True = below ground
    w = np.cos(np.deg2rad(-89.6484375 + 0.703125 * np.arange(256)))[:, None] * np.ones((1, 512)); w /= w.sum()
    np.save(O + "/below_ground_mask.npy", mask); np.save(O + "/mean_surface_pressure_hpa.npy", mean.astype(np.float32))
    json.dump({"levels_hPa": LEVS, "margin_hPa": MARGIN, "rule": "True where mean surface pressure over the training frames < level + margin",
               "frames": n, "array": "(3, 256, 512) bool = (level, latitude south to north, longitude)",
               "area_fraction": [float((w * m).sum()) for m in mask]}, open(O + "/below_ground_mask.json", "w"), indent=1)
    print("frames", n, "mean sp range %.0f-%.0f hPa" % (mean.min(), mean.max()), "masked area:", ["%d hPa %.1f%%" % (p, 100 * (w * m).sum()) for p, m in zip(LEVS, mask)])
