"""Extract moving/transient objects from each visit: significant, compact, positive outliers vs the median stack
(asteroids; also flaring variables), excluding satellite trails, glints and anything on a static source.

Writes <project>/blobs/<band>/<visit>.npz with per-blob x, y (patch pixels), flux (nJy), snr, and a residual
stamp (nJy/pixel, background-free, feathered at the edge) with its lower-left corner (x0, y0).
Also <project>/blobs/catalog.parquet with one row per blob.

Usage: python extract.py <project dir> [workers]
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

PROJ = Path(sys.argv[1])
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 24
sys.argv = ["clean.py", str(PROJ / "warps"), str(PROJ / "unused")]
import clean  # noqa: E402  (reads sys.argv at import)

OUT = PROJ / "blobs"
SNR_MIN = 8.0   # integrated S/N of a blob
PAD = 8         # px around the component in the stamp
NSIG = 4.0      # threshold on the 2 px-smoothed residual
EDGE = 15       # px from CCD edges / masked regions
STARZONE = {}
REL = 0.7       # residual must exceed this fraction of the deep stack at the same spot


def extract(f):
    band = f.parent.name
    out = OUT / band / f.name
    z = np.load(f)
    img = z["img"].astype(np.float64)
    good = np.isfinite(img)
    img = img - clean.background(img, clean.SRCMASK[band])
    ref = clean.REF[band]
    resid = np.where(good, img - ref, 0.0)
    sig = np.sqrt(1 / float(z["w"]))
    s1 = ndi.gaussian_filter(resid, 2.0)
    n1 = 1.4826 * np.median(np.abs(s1[good]))
    # positive, significant, and brighter than whatever is in the deep stack at that spot (so seeing
    # mismatch on stars and galaxies doesn't count, but asteroids crossing faint galaxies do)
    bad = (s1 > NSIG * n1) & (s1 > REL * np.abs(ndi.gaussian_filter(ref, 2.0))) & good
    # no blobs near bright stars (spikes, bleed trails, halos rotate with the camera) or near CCD edges
    bad &= ~STARZONE[band] & ndi.binary_erosion(good, iterations=EDGE)
    keep, trail = clean.compact(bad)
    keep &= ~trail
    lab, n = ndi.label(keep, structure=np.ones((3, 3)))
    rows, stamps = [], []
    H, W = img.shape
    for j, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        y0, y1 = max(sl[0].start - PAD, 0), min(sl[0].stop + PAD, H)
        x0, x1 = max(sl[1].start - PAD, 0), min(sl[1].stop + PAD, W)
        comp = lab[y0:y1, x0:x1] == j
        ap = ndi.binary_dilation(comp, iterations=3) & good[y0:y1, x0:x1]
        r = resid[y0:y1, x0:x1]
        flux = float(r[ap].sum())
        snr = flux / (sig * np.sqrt(ap.sum()))
        if flux <= 0 or snr < SNR_MIN:
            continue
        # feathered stamp: the residual inside a softened aperture, so pasted blobs have no hard edges
        soft = ndi.gaussian_filter(ndi.binary_dilation(comp, iterations=5).astype(float), 2.0)
        stamp = (np.where(good[y0:y1, x0:x1], r, 0.0) * np.clip(soft * 1.5, 0, 1)).astype(np.float32)
        w = np.clip(r, 0, None) * comp
        cy, cx = ndi.center_of_mass(w) if w.sum() > 0 else ndi.center_of_mass(comp)
        rows.append((float(x0 + cx), float(y0 + cy), flux, snr, x0, y0))
        stamps.append(stamp)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(rows, float).reshape(-1, 6)
    np.savez(out, x=arr[:, 0], y=arr[:, 1], flux=arr[:, 2], snr=arr[:, 3], x0=arr[:, 4].astype(int),
             y0=arr[:, 5].astype(int), mjd=z["mjd"], **{f"s{k}": s for k, s in enumerate(stamps)})
    return band, int(f.stem), float(z["mjd"]), arr


def main():
    files = clean.build_refs(PROJ / "warps")
    for b, ref in clean.REF.items():
        sm = ndi.gaussian_filter(ref, 2.0)
        # ~r<18.5 stars get a 16" zone, ~r<16.5 (diffraction spikes, bleed trails) a 50" zone
        STARZONE[b] = ndi.binary_dilation(sm > 5000, iterations=80) | ndi.binary_dilation(sm > 30000, iterations=250)
        print(b, "star exclusion zone covers %.3f of the patch" % STARZONE[b].mean(), flush=True)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        res = pool.map(extract, files, chunksize=4)
    cat = [dict(band=b, visit=v, mjd=m, x=r[0], y=r[1], flux=r[2], snr=r[3]) for b, v, m, a in res for r in a]
    cat = pd.DataFrame(cat)
    cat.to_parquet(OUT / "catalog.parquet")
    per = cat.groupby("visit").size().reindex([v for _, v, _, _ in res], fill_value=0)
    print(f"{len(cat)} blobs in {len(res)} visits; per visit median {per.median():.0f}, 90% {per.quantile(0.9):.0f}, "
          f"max {per.max()}", flush=True)


if __name__ == "__main__":
    main()
