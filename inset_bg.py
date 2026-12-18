"""Score candidate inset windows by large-scale background structure in partial stacks (glints, scattered light)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
P = Path(sys.argv[1]); CO = P / "coadds_v2"; SIDE = 400
o = pd.read_parquet(P / "data" / "objects_xy.parquet")
src = np.zeros((3300, 3300), bool)
src[np.clip(o.y.astype(int), 0, 3299), np.clip(o.x.astype(int), 0, 3299)] = True
src = ndi.binary_dilation(src, iterations=10)
bright = o[(o.r_psfFlux > 10 ** ((31.4 - 19) / 2.5)) | (o.i_psfFlux > 10 ** ((31.4 - 19) / 2.5))]
lss = []
for st in (20, 60, 110, 160):
    z = np.load(CO / f"s{st:04d}.npz")
    sig = z["sigma"]
    acc = np.zeros((3300, 3300))
    for j, b in enumerate("gri"):
        im = np.sinh(z[b].astype(np.float32)).astype(np.float64)
        im[src] = np.nan
        w = np.isfinite(im)
        sm = ndi.uniform_filter(np.where(w, im, 0), 60) / np.maximum(ndi.uniform_filter(w.astype(float), 60), 1e-3)
        acc += (sm / sig[j]) ** 2
    lss.append(np.sqrt(acc / 3))
lss = np.mean(lss, axis=0)  # large-scale structure in units of per-pixel noise
det = o.det_step.to_numpy()
rows = []
for x0 in range(60, 3300 - SIDE - 60, 50):
    for y0 in range(60, 3300 - SIDE - 60, 50):
        if ((bright.x > x0 - 80) & (bright.x < x0 + SIDE + 80) & (bright.y > y0 - 80) & (bright.y < y0 + SIDE + 80)).any():
            continue
        m = (o.x > x0) & (o.x < x0 + SIDE) & (o.y > y0) & (o.y < y0 + SIDE)
        late = int((m & (o.det_step > 0) & (o.det_step < 10 ** 6)).sum())
        rows.append((x0, y0, late, float(np.percentile(lss[y0:y0 + SIDE, x0:x0 + SIDE], 90))))
r = pd.DataFrame(rows, columns=["x0", "y0", "late", "lss90"])
cur = r[(r.x0 == 2560) & (r.y0 == 1010)]
print("current:", cur.to_dict("records"))
print("lss90 quantiles over windows:", r.lss90.quantile([.1, .5, .9]).round(3).to_dict())
good = r[r.lss90 < r.lss90.quantile(0.2)].sort_values("late", ascending=False)
print(good.head(8).to_string(index=False))
