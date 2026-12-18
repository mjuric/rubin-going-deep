"""Choose a SIDE x SIDE inset with many objects that appear late (only in the deeper stack) and no bright stars."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
P = Path(sys.argv[1]); SIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 400; CO = P / (sys.argv[3] if len(sys.argv) > 3 else "coadds_v2")
meta = json.loads((CO / "meta.json").read_text()); S = meta["steps"]
sig = np.array([np.load(CO / f"s{s:04d}.npz")["sigma"] for s in range(S)])  # (S, 3)
o = pd.read_parquet(P / "data" / "objects_xy.parquet")
fin = sig[-1]
neff = {b: (np.median(o[f"{b}_psfFluxErr"].dropna()) / fin[j]) ** 2 for j, b in enumerate("gri")}
det = np.full(len(o), S, int)
for j, b in enumerate("gri"):
    f = np.nan_to_num(o[f"{b}_psfFlux"].to_numpy())
    lim = 5 * sig[:, j] * np.sqrt(neff[b])  # (S,)
    ok = f[:, None] > lim[None, :]
    first = np.where(ok.any(1), ok.argmax(1), S)
    det = np.minimum(det, first)
o["det_step"] = det
o.to_parquet(P / "data" / "objects_xy.parquet")
bright = o[(o.r_psfFlux > 10 ** ((31.4 - 19) / 2.5)) | (o.i_psfFlux > 10 ** ((31.4 - 19) / 2.5))]
best = []
for x0 in range(60, 3300 - SIDE - 60, 50):
    for y0 in range(60, 3300 - SIDE - 60, 50):
        if ((bright.x > x0 - 80) & (bright.x < x0 + SIDE + 80) & (bright.y > y0 - 80) & (bright.y < y0 + SIDE + 80)).any():
            continue
        m = (o.x > x0) & (o.x < x0 + SIDE) & (o.y > y0) & (o.y < y0 + SIDE)
        n0 = int((m & (o.det_step == 0)).sum()); late = int((m & (o.det_step > 0) & (o.det_step < S)).sum())
        best.append((late, n0, x0, y0))
best.sort(reverse=True)
print("top windows (late-detected, detected at start, x0, y0):", best[:5])
late, n0, x0, y0 = best[0]
json.dump({"x0": x0, "y0": y0, "side": SIDE}, open(P / "data" / "inset.json", "w"))
print("chosen", x0, y0)
