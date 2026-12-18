"""Warp every g/r/i DP2 visit_image overlapping one deep_coadd patch onto the patch's pixel grid.

One output per visit (all its CCDs combined): warps/<band>/<visit>.npz with
  img   float32 (H, W), calibrated nJy/pixel, NaN where no good data
  w     scalar inverse-variance weight (1 / median variance of the visit's good warped pixels)
  mjd   exposure midpoint (TAI MJD)
Images are read from the DP2 Butler on the Rubin Science Platform (data.lsst.cloud); set ACCESS_TOKEN (see env.sh).
Usage: python warp.py <outdir> <tract> <patch> [workers]
"""
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

OUT, TRACT, PATCH = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 16
REPO, COLL, SKYMAP = "https://data.lsst.cloud/api/butler/repo/dp2/butler.yaml", "dp2", "lsst_cells_v2"
BAD = ["BAD", "CR", "NO_DATA", "EDGE", "STREAK"]  # keep SAT/SUSPECT: interpolated star cores, fine for display

_b = None


def butler():
    global _b
    if _b is None:
        from lsst.daf.butler import Butler
        _b = Butler(REPO, collections=COLL)
    return _b


def get_visit_image(visit, det):
    """Download one visit_image as an afw Exposure. The RSP Butler server sometimes fails under load: retry."""
    for attempt in range(5):
        try:
            return butler().get("visit_image", instrument="LSSTCam", visit=visit, detector=det).to_legacy()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(15)


def patch_geom():
    sm = butler().get("skyMap", skymap=SKYMAP)
    ti = sm[TRACT]
    pi = ti[PATCH]
    return ti.getWcs(), pi.getOuterBBox()


def warp_visit(args):
    band, visit, dets = args
    out = OUT / band / f"{visit}.npz"
    if out.exists():
        return band, visit, "cached"
    import lsst.afw.math as afwMath
    wcs, bbox = patch_geom()
    warper = afwMath.Warper("lanczos3")
    H, W = bbox.getHeight(), bbox.getWidth()
    acc = np.zeros((H, W), np.float64)
    n = np.zeros((H, W), np.float32)
    var = []
    mjd = None
    for det in dets:
        exp = get_visit_image(visit, det)
        mi = exp.photoCalib.calibrateImage(exp.maskedImage)  # nJy (identity if already calibrated)
        exp.setMaskedImage(mi)
        if mjd is None:
            mjd = exp.visitInfo.date.get(system=exp.visitInfo.date.MJD)
        wexp = warper.warpExposure(wcs, exp, destBBox=bbox)
        im = wexp.image.array
        m = wexp.mask
        bad = (m.array & m.getPlaneBitMask([p for p in BAD if p in m.getMaskPlaneDict()])) != 0
        good = ~bad & np.isfinite(im)
        acc[good] += im[good]
        n[good] += 1
        v = wexp.variance.array[good]
        if v.size:
            var.append(np.median(v))
    img = np.where(n > 0, acc / np.maximum(n, 1), np.nan).astype(np.float32)
    if not var or np.isnan(img).all():
        return band, visit, "empty"
    (OUT / band).mkdir(parents=True, exist_ok=True)
    np.savez(out.with_suffix(".part.npz"), img=img, w=1.0 / float(np.median(var)), mjd=mjd)
    out.with_suffix(".part.npz").replace(out)
    return band, visit, f"{len(dets)} ccd"


def main():
    b = butler()
    jobs = []
    for band in "gri":
        refs = b.query_datasets("visit_image", where=f"skymap='{SKYMAP}' AND tract={TRACT} AND patch={PATCH} "
                                                     f"AND band='{band}'", limit=None)
        per = {}
        for r in refs:
            per.setdefault(r.dataId["visit"], []).append(r.dataId["detector"])
        jobs += [(band, v, sorted(d)) for v, d in per.items()]
    print(f"{len(jobs)} visits to warp", flush=True)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        for k, (band, visit, msg) in enumerate(pool.imap_unordered(warp_visit, jobs)):
            if k % 25 == 0 or msg == "empty":
                print(k, band, visit, msg, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
