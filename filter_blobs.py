"""Flag blobs to draw: drop static repeaters (same spot in >= NREP visits: variables, residual cores) and report."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
OFFMAX, ELLMAX = 1.2, 0.25
PROFMIN = 3.0  # core (r<2px) / annulus (4-8px) mean: a PSF gives ~5-10, rings and smudges < 2
CMIN, SNRMIN = float(sys.argv[3]) if len(sys.argv) > 3 else 0.35, 10.0
P = Path(sys.argv[1]); NREP = int(sys.argv[2]) if len(sys.argv) > 2 else 3
cat = pd.read_parquet(P / "blobs" / "catalog.parquet")
xy = cat[["x", "y"]].to_numpy()
t = cKDTree(xy)
nb = t.query_ball_point(xy, r=3.0)
night = np.floor(cat.mjd.to_numpy() - 0.5).astype(int)
cat["nrep"] = [len(set(night[i])) for i in nb]  # distinct nights: asteroids move between nights
cat["draw"] = cat.nrep < NREP
# point-like: flux concentration c = F(r<3px)/F(r<8px) (a PSF with FWHM ~0.9" gives ~0.65-0.75; extended
# smudges, ghosts/rings and noise give less), plus S/N floor
conc = np.full(len(cat), np.nan)
off = np.full(len(cat), np.nan)
ell = np.full(len(cat), np.nan)
prof = np.full(len(cat), np.nan)
from scipy import ndimage as ndi
for (band, visit), sub in cat.groupby(["band", "visit"]):
    z = np.load(P / "blobs" / band / f"{visit}.npz")
    for i, r in sub.iterrows():
        k = int(np.argmin(np.hypot(z["x"] - r.x, z["y"] - r.y)))
        s = z[f"s{k}"]
        yy, xx = np.mgrid[0:s.shape[0], 0:s.shape[1]]
        rr = np.hypot(xx + z["x0"][k] - r.x, yy + z["y0"][k] - r.y)
        f8 = s[rr < 8].sum()
        j = cat.index.get_loc(i)
        conc[j] = s[rr < 3].sum() / f8 if f8 > 0 else 0
        w = np.clip(s, 0, None) * (rr < 8)
        if w.sum() > 0:
            X, Y = xx + z["x0"][k], yy + z["y0"][k]
            mx, my = (w * X).sum() / w.sum(), (w * Y).sum() / w.sum()
            sm = s * (rr < 8)
            py, px = np.unravel_index(np.argmax(np.where(rr < 4, ndi.gaussian_filter(s, 1.0), -np.inf)), s.shape)
            off[j] = np.hypot(px + z["x0"][k] - mx, py + z["y0"][k] - my)
            cxx, cyy, cxy = (w * (X - mx) ** 2).sum() / w.sum(), (w * (Y - my) ** 2).sum() / w.sum(), (w * (X - mx) * (Y - my)).sum() / w.sum()
            core, ring = s[rr < 2].mean(), s[(rr >= 4) & (rr < 8)].mean()
            prof[j] = core / max(ring, 1e-9) if ring > 0 else 99.0
            ell[j] = np.hypot(cxx - cyy, 2 * cxy) / (cxx + cyy)
cat["conc"] = conc
cat["off"] = off
cat["ell"] = ell
cat["prof"] = prof
cat["draw"] &= (cat.conc > CMIN) & (cat.conc < 0.8) & (cat.snr >= SNRMIN) & (cat.snr <= 150) & (cat.off < OFFMAX) & (cat.ell < ELLMAX) & (cat.prof > PROFMIN)
busy2 = cat[cat.draw].groupby("visit").size()
cat.loc[cat.visit.isin(busy2[busy2 > 10].index), "draw"] = False
busy = cat[cat.draw].groupby("visit").size()
cat.loc[cat.visit.isin(busy[busy > 30].index), "draw"] = False
print("busy visits dropped:", int((busy > 30).sum()))
cat.to_parquet(P / "blobs" / "catalog.parquet")
d = cat[cat.draw]
per = d.groupby("visit").size().reindex(cat.visit.unique(), fill_value=0)
print(f"draw {len(d)} of {len(cat)} blobs; per visit median {per.median():.0f}, 90% {per.quantile(.9):.0f}, max {per.max()}")
print("top visits:", per.sort_values().tail(5).to_dict())
print("snr quantiles of drawn:", d.snr.quantile([.1, .5, .9]).round(1).to_dict())
