import sys, numpy as np
sys.path.insert(0, "/opt/dlami/nvme/gust3/scripts")
import repack_frames as R
from multiprocessing import Pool
S = "/opt/dlami/nvme/gust3/era5_1h_512x256.zarr"
def f(b):
    x = R.chunk(S, "total_precipitation", "%d.0.0" % b, (48, 512, 256))
    n = np.isnan(x).reshape(48, -1).mean(axis=1)
    return b, [(int(h), float(n[h])) for h in np.nonzero(n)[0]], float(np.nanmin(x)), float(np.nanmax(x))
if __name__ == "__main__":
    bad = []; mn = 1e9; mx = -1e9
    with Pool(96) as p:
        for b, hrs, a, c in p.imap_unordered(f, range(R.NBLK), chunksize=16):
            mn = min(mn, a); mx = max(mx, c)
            if hrs: bad.append((b, hrs))
    bad.sort()
    print("blocks with NaN precipitation:", len(bad))
    for b, hrs in bad[:10]:
        print(" block", b, "hours", [h for h, _ in hrs], "nan fraction", sorted({round(v, 3) for _, v in hrs}))
    print("precipitation min %.3e max %.4f m over the whole record" % (mn, mx))
