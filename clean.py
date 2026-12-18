"""Clean warped visits: flatten each visit's background, then mask pixels that disagree with the band's
per-pixel median of all visits (satellite trails, glints/scattered-light bands, asteroids, transients).

Usage: python clean.py <warps dir> <out dir> [workers]
Writes <out>/<band>/<visit>.npz (same format as warp.py; masked pixels NaN; adds frac_masked).
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

IN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 24
BOX = 128          # px (25.6"): background mesh
NSIG_SMALL = 4.0   # trails, asteroids: residual smoothed with a 2 px Gaussian
NSIG_LARGE = 3.0   # broad bands: residual averaged over 32 px boxes
FRAC_TOL = 0.25    # allowed fractional deviation vs the reference (PSF/seeing mismatch on real objects)
GROW = 4           # px dilation of the rejection mask

REF = SRCMASK = None
import os
KEEP_COMPACT = os.environ.get("KEEP_COMPACT", "0") == "1"
MAX_AREA, MAX_LEN, MAX_ELONG = 1500, 60, 3.0
LINE_VOTES = 100  # 4x-pooled pixels along one line (~600 px full-res) => satellite trail  # px, px, sqrt(eigenvalue ratio) for a "compact" outlier


def compact(mask):
    """Connected components of the outlier mask that are small and round (asteroids, flaring sources)."""
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    for j, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if max(h, w) > MAX_LEN:
            continue
        yy, xx = np.nonzero(lab[sl] == j)
        if yy.size > MAX_AREA:
            continue
        if yy.size >= 5:
            ev = np.linalg.eigvalsh(np.cov(np.vstack([yy, xx])) + 0.25 * np.eye(2))
            if np.sqrt(ev[1] / ev[0]) > MAX_ELONG:
                continue
        keep[j] = True
    # fragmented satellite trails: outlier pixels covering a long straight line -> mask a band along it
    band = np.zeros(mask.shape, bool)
    from skimage.transform import hough_line, hough_line_peaks
    ds = 4
    H, W = mask.shape
    grown = ndi.binary_dilation(mask, iterations=GROW)
    pool = grown[:H // ds * ds, :W // ds * ds].reshape(H // ds, ds, W // ds, ds).any(axis=(1, 3))
    hs, ang, dist = hough_line(pool, theta=np.linspace(-np.pi / 2, np.pi / 2, 720, endpoint=False))
    bg = np.median(hs[hs > 0])
    for _, th, rho in zip(*hough_line_peaks(hs, ang, dist, threshold=max(LINE_VOTES, 8 * bg), min_distance=5,
                                            min_angle=5)):
        yy, xx = np.mgrid[0:H, 0:W]
        band |= np.abs(xx * np.cos(th) + yy * np.sin(th) - rho * ds - (ds - 1) / 2 * (np.cos(th) + np.sin(th))) < 14
    if band.any():
        hit = np.unique(lab[band & (lab > 0)])
        keep[hit] = False
    return keep[lab], band


def median_stack(files):
    """Per-pixel nanmedian over visits, computed in row blocks to bound memory."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex:
        cube = np.stack(list(ex.map(lambda f: np.load(f)["img"], files)))  # each file read once
    H = cube.shape[1]
    out = np.empty(cube.shape[1:], np.float32)
    step = 64

    def blk(y):
        out[y:y + step] = np.nanmedian(cube[:, y:y + step], axis=0)
    with ThreadPoolExecutor(24) as ex:
        list(ex.map(blk, range(0, H, step)))
    del cube
    return out


def background(img, srcmask):
    """Smooth background: sigma-clipped median in BOX x BOX cells (sources masked), bilinear upsampled."""
    H, W = img.shape
    ny, nx = -(-H // BOX), -(-W // BOX)
    grid = np.full((ny, nx), np.nan)
    for j in range(ny):
        for i in range(nx):
            c = img[j * BOX:(j + 1) * BOX, i * BOX:(i + 1) * BOX]
            m = srcmask[j * BOX:(j + 1) * BOX, i * BOX:(i + 1) * BOX]
            v = c[~m & np.isfinite(c)]
            if v.size > 0.2 * BOX * BOX:
                med = np.median(v)
                mad = 1.4826 * np.median(np.abs(v - med))
                v = v[np.abs(v - med) < 3 * mad]
                grid[j, i] = np.median(v) if v.size else med
    if np.isnan(grid).all():
        return np.zeros_like(img)
    # fill empty cells with the nearest filled one, then upsample
    idx = ndi.distance_transform_edt(np.isnan(grid), return_distances=False, return_indices=True)
    grid = grid[tuple(idx)]
    bg = ndi.zoom(grid, (H / ny, W / nx), order=1)[:H, :W]
    return bg


def outliers(img, good, band, z):
    """Pixels deviating from the band's median stack (not on real objects). Returns (mask, residual, sigma)."""
    ref = REF[band]
    resid = np.where(good, img - ref, 0.0)
    sig = np.sqrt(1 / float(z["w"]))
    # small scale: 2 px Gaussian; noise of the smoothed residual measured robustly
    s1 = ndi.gaussian_filter(resid, 2.0)
    n1 = 1.4826 * np.median(np.abs(s1[good])) or sig
    tol = FRAC_TOL * np.abs(ndi.gaussian_filter(np.where(good, ref, 0.0), 2.0))
    bad = (np.abs(s1) > NSIG_SMALL * n1 + tol) & ~SRCMASK[band]  # never cut real objects (seeing mismatch)
    # large scale: 32 px box average (broad glint / scattered-light bands)
    s2 = ndi.uniform_filter(resid, 32)
    n2 = 1.4826 * np.median(np.abs(s2[good])) or sig / 32
    bad |= np.abs(s2) > NSIG_LARGE * n2 + 0.02 * np.abs(ndi.uniform_filter(np.where(good, ref, 0.0), 32))
    bad &= ~SRCMASK[band]
    bad &= good
    return bad, resid, sig


def clean(f):
    band = f.parent.name
    out = OUT / band / f.name
    if out.exists():
        return 0.0
    z = np.load(f)
    img = z["img"].astype(np.float64)
    good = np.isfinite(img)
    img = img - background(img, SRCMASK[band])
    bad, resid, sig = outliers(img, good, band, z)
    if KEEP_COMPACT:
        keep, trail = compact(bad)  # leave asteroids / variables in; mask only trails, glints, bands
        bad = (bad & ~keep) | (trail & good)
    bad = ndi.binary_dilation(bad, iterations=GROW)
    img[bad] = np.nan
    img[~good] = np.nan
    out.parent.mkdir(parents=True, exist_ok=True)
    frac = float(bad[good].mean()) if good.any() else 0.0
    np.savez(out.with_suffix(".part.npz"), img=img.astype(np.float32), w=z["w"], mjd=z["mjd"], frac_masked=frac)
    out.with_suffix(".part.npz").replace(out)
    return frac


def build_refs(indir):
    global REF, SRCMASK
    REF, SRCMASK = {}, {}
    files = []
    for band in "gri":
        fs = sorted((indir / band).glob("*.npz"))
        files += fs
        ref = median_stack(fs)
        # flatten the reference too, then a source mask from it
        sig = 1.4826 * np.nanmedian(np.abs(ref - np.nanmedian(ref)))
        src = ndi.binary_dilation(np.nan_to_num(ref) > 3 * sig, iterations=6)
        ref = ref - background(ref, src)
        sig = 1.4826 * np.nanmedian(np.abs(ref - np.nanmedian(ref)))
        SRCMASK[band] = ndi.binary_dilation(np.nan_to_num(ref) > 2.5 * sig, iterations=6)
        REF[band] = np.nan_to_num(ref)
        print(band, len(fs), "visits; reference done", flush=True)
    return files


def main():
    global REF, SRCMASK
    files = build_refs(IN)
    with mp.get_context("fork").Pool(WORKERS) as pool:
        fr = pool.map(clean, files, chunksize=4)
    fr = np.array(fr)
    print(f"masked fraction per visit: median {np.median(fr):.4f}, 95% {np.percentile(fr, 95):.4f}, "
          f"max {fr.max():.3f}", flush=True)


if __name__ == "__main__":
    main()
