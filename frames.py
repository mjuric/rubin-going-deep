"""Stage B: render animation frames from the stage-A coadds.

Frame list: HOLD0 frames on step 0, then one frame per step, then HOLD1 frames on the last step.
Usage: python frames.py <project dir> [--scale 1|2] [--tag _4k] [--task i --ntasks n] [--only f0:f1]
Writes <project>/frames<tag>/fNNNN.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from astropy.visualization import make_lupton_rgb
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("project")
ap.add_argument("--scale", type=int, default=1)
ap.add_argument("--tag", default="")
ap.add_argument("--task", type=int, default=0)
ap.add_argument("--ntasks", type=int, default=1)
ap.add_argument("--only", default=None)
ap.add_argument("--hold0", type=int, default=45)
ap.add_argument("--hold1", type=int, default=120)
ap.add_argument("--coadds", default="coadds")
ap.add_argument("--overlay", action="store_true", help="draw each visit's moving objects at single-exposure brightness")
ap.add_argument("--tau", type=float, default=20, help="overlay fade time constant, frames")
ap.add_argument("--dim", type=float, default=0.3, help="overlay brightness relative to single-exposure flux")
ap.add_argument("--black-k", type=float, default=2.5, help="main-image black level, in units of the current stack noise after display binning")
ap.add_argument("--logo", default="none", choices=["footer", "top", "topleft", "image", "none"], help="Rubin @ JuricLab logo placement (default: no logo)")
ap.add_argument("--credit", default="", help="credit line in the footer, e.g. \"Animation: Jane Doe\" (default: none)")
ap.add_argument("--no-caption", action="store_true", help="omit captions and the asteroid label (intro layout plate)")
ap.add_argument("--inset", action="store_true", help="zoomed inset with circles on newly detected objects")
ap.add_argument("--psf", type=float, default=0.0, help="if > 0, draw each object as a Gaussian of this sigma (patch px) at its measured flux instead of its residual stamp")
ap.add_argument("--glow", type=float, default=0.0, help="halo peak relative to the blob peak")
ap.add_argument("--glow-sigma", type=float, default=7.0, help="glow Gaussian sigma, patch pixels")
a = ap.parse_args()

P = Path(a.project)
CO = P / a.coadds
meta = json.loads(((CO / "meta.json") if (CO / "meta.json").exists() else (P / "meta.json")).read_text())
STEPS = meta["steps"]
STRETCH, Q = 12.0, 9.0
W, H, S = 1920 * a.scale, 1080 * a.scale, a.scale
BG, INK, MUTED, ACCENT, FAINT = (7, 10, 18), (236, 239, 244), (138, 148, 164), (120, 190, 255), (70, 78, 94)
FR = P / f"frames{a.tag}"
FR.mkdir(exist_ok=True)

mpl = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
_fc = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _fc:
        nim = Path("/usr/share/fonts/urw-base35") / ("NimbusSans-Bold.otf" if bold else "NimbusSans-Regular.otf")
        f_ = nim if nim.exists() else mpl / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        _fc[key] = ImageFont.truetype(str(f_), size * S)
    return _fc[key]


# ---- counters -------------------------------------------------------------------------------------------
vis = pd.read_parquet(P / "data" / "visit.parquet").set_index("visit")
exptime = {b: vis.loc[meta["visits"][b], "expTime"].to_numpy(float) for b in "gri"}
obj = pd.read_parquet(P / "data" / "objects.parquet")
final = np.load(CO / f"s{STEPS - 1:04d}.npz")
# effective number of pixels in a PSF-flux measurement, calibrated so the full-depth per-pixel noise reproduces the
# catalog's median PSF-flux error (faint, background-dominated objects)
NEFF = {}
for j, b in enumerate("gri"):
    e = obj[f"{b}_psfFluxErr"].dropna()
    NEFF[b] = (np.median(e) / final["sigma"][j]) ** 2
FLUX = {b: obj[f"{b}_psfFlux"].to_numpy(float) for b in "gri"}


def counters(z):
    k, sig = z["k"], z["sigma"]
    nvis = sum(k)
    texp = 0.0
    for j, b in enumerate("gri"):
        kk = k[j]
        n = int(kk)
        texp += exptime[b][:n].sum() + (kk - n) * (exptime[b][n] if n < len(exptime[b]) else 0)
    lim = {b: 5 * sig[j] * np.sqrt(NEFF[b]) for j, b in enumerate("gri")}
    det = np.zeros(len(obj), bool)
    for b in "gri":
        det |= np.nan_to_num(FLUX[b]) > lim[b]
    m5r = 31.4 - 2.5 * np.log10(lim["r"])
    return nvis, texp, m5r, int(det.sum())


M5_FIRST = counters(np.load(CO / "s0000.npz"))[2]
_, TEXP_TOT, M5_LAST, NDET_TOT = counters(final)
NTOT = sum(len(meta["visits"][b]) for b in "gri")


def fmt_time(s):
    h = s / 3600
    return f"{s / 60:.0f} min" if h < 1 else f"{h:.1f} hrs"


# ---- layout ---------------------------------------------------------------------------------------------
IMG = 1000 * S
IX, IY = 40 * S, 40 * S
PX = IX + IMG + 60 * S  # right panel
TITLE = "Rubin DP2: going deep"
SUB1 = "One 11′ × 11′ patch of the COSMOS field,"
SUB2 = "stacking LSSTCam exposures one after another"


frames = [0] * a.hold0 + list(range(STEPS)) + [STEPS - 1] * a.hold1

# ---- moving-object overlay --------------------------------------------------------------------------------
BLOBS = {}  # band -> list of (entry frame, x0, y0, stamp incl. glow)
if a.overlay:
    from scipy import ndimage as ndi
    cat = pd.read_parquet(P / "blobs" / "catalog.parquet")
    cat = cat[cat.draw]
    for j, b in enumerate("gri"):
        order = {v: n for n, v in enumerate(meta["visits"][b])}
        kf = np.array([meta["k"][b][st] for st in frames])  # visits stacked at each frame
        BLOBS[b] = []
        for (visit,), sub in cat[cat.band == b].groupby(["visit"]):
            n = order[int(visit)]
            # the visit appears when it is half blended into the stack
            ent = int(np.searchsorted(kf, n + 0.5)) if n >= meta["k0"] else 0
            z = np.load(P / "blobs" / b / f"{visit}.npz")
            for _, r in sub.iterrows():
                k = int(np.argmin(np.hypot(z["x"] - r.x, z["y"] - r.y)))
                st = z[f"s{k}"]
                if a.psf > 0:
                    # clean point source at the measured position and flux (no noise, no stamp edges)
                    hw = int(5 * a.psf) + 1
                    yy, xx = np.mgrid[-hw:hw + 1, -hw:hw + 1]
                    fx, fy = r.x - int(r.x), r.y - int(r.y)
                    st = r.flux / (2 * np.pi * a.psf ** 2) * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / (2 * a.psf ** 2))
                    BLOBS[b].append((ent, int(r.x) - hw, int(r.y) - hw, (a.dim * st).astype(np.float32)))
                    continue
                pad = int(4 * a.glow_sigma)
                big = np.pad(st, pad)
                # halo peak = glow x blob peak, for a PSF of sigma ~2 px
                big = big + a.glow * (4 + a.glow_sigma ** 2) / 4 * ndi.gaussian_filter(big, a.glow_sigma)
                BLOBS[b].append((ent, int(z["x0"][k]) - pad, int(z["y0"][k]) - pad, (a.dim * big).astype(np.float32)))
    print("overlay blobs:", {b: len(v) for b, v in BLOBS.items()}, flush=True)


def overlay(img, b, f):
    H_, W_ = img.shape
    for ent, x0, y0, st in BLOBS.get(b, ()):
        age = f - ent
        if age < 0 or age > 6 * a.tau:
            continue
        al = min(1.0, (age + 1) / 3) * np.exp(-age / a.tau)
        ys, xs = slice(max(y0, 0), min(y0 + st.shape[0], H_)), slice(max(x0, 0), min(x0 + st.shape[1], W_))
        img[ys, xs] += al * st[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]
    return img


# ---- one-time label pointing at two asteroids near the top (~10 s in) ------------------------------------------
AST_LABEL = dict(f0=385, f1=470, fade=24, text="Colored dashes are asteroids",
                 origins=[(405, 375), (478, 375)],  # fixed line start points, 1080p screen px
                 anchors=[(402, 347), (478, 342)],  # 1080p screen positions of the two tracks at ~frame 420
                 pos=(440, 392))                    # label center, 1080p screen px (lines start just above it)


def track_pos(anchor, f):
    """Screen position (1080p px) of the most recently entered overlay dot near an anchor."""
    best = None
    for b in "gri":
        for ent, x0, y0, st in BLOBS.get(b, ()):
            if ent > f:
                continue
            cx, cy = x0 + st.shape[1] / 2, y0 + st.shape[0] / 2
            sx, sy = 40 + cx * 1000 / 3300, 40 + (3300 - cy) * 1000 / 3300
            if np.hypot(sx - anchor[0], sy - anchor[1]) < 35 and (best is None or ent > best[0]):
                best = (ent, sx, sy)
    return (best[1], best[2]) if best else anchor


def draw_ast_label(im, f):
    L = AST_LABEL
    if f is None or not (L["f0"] <= f < L["f1"]):
        return
    al = min(1.0, (f - L["f0"] + 1) / L["fade"], (L["f1"] - f) / L["fade"])
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    do = ImageDraw.Draw(ov)
    fn = font(20)
    tw = do.textlength(L["text"], font=fn)
    cx, cy = L["pos"][0] * S, L["pos"][1] * S
    for (ox_, oy_), (ax, ay) in zip(L["origins"], (track_pos(p, f) for p in L["anchors"])):
        ax, ay = ax * S, ay * S
        ex, ey = ox_ * S, oy_ * S  # fixed start point
        v = np.array([ax - ex, ay - ey]); dist = np.hypot(*v)
        tx, ty = np.array([ax, ay]) - v / dist * 8 * S  # stop short of the dot
        do.line((ex, ey, tx, ty), fill=(160, 168, 182, int(170 * al)), width=S)
    do.rounded_rectangle((cx - tw / 2 - 8 * S, cy - 14 * S, cx + tw / 2 + 8 * S, cy + 14 * S), radius=14 * S,
                         fill=(5, 8, 14, int(190 * al)))
    do.text((cx - tw / 2, cy - 12 * S), L["text"], font=fn, fill=INK + (int(255 * al),))
    im.alpha_composite(ov)


INS = None
if a.inset:
    INS = json.loads((P / "data" / "inset.json").read_text())
    ox = pd.read_parquet(P / "data" / "objects_xy.parquet")
    # detection step per object, same rule as the counter: PSF flux > 5 sigma in any band at the stack's depth
    sig_steps = np.array([np.load(CO / f"s{st:04d}.npz")["sigma"] for st in range(STEPS)])
    det = np.full(len(ox), STEPS, int)
    for j, b in enumerate("gri"):
        fl = np.nan_to_num(ox[f"{b}_psfFlux"].to_numpy())
        ok = fl[:, None] > (5 * sig_steps[:, j] * np.sqrt(NEFF[b]))[None, :]
        det = np.minimum(det, np.where(ok.any(1), ok.argmax(1), STEPS))
    x0_, y0_, sd_ = INS["x0"], INS["y0"], INS["side"]
    m = (ox.x > x0_) & (ox.x < x0_ + sd_) & (ox.y > y0_) & (ox.y < y0_ + sd_)
    INS_OBJ = pd.DataFrame({"x": ox.x[m], "y": ox.y[m], "det": det[m.to_numpy()]})
    # count only objects that become detectable by the full stack, so the count ends at N of N
    INS_OBJ = INS_OBJ[INS_OBJ.det < STEPS].reset_index(drop=True)
    # frame at which each object's detection step is first shown
    step_of_frame = np.array(frames)
    INS_OBJ["fdet"] = [int(np.argmax(step_of_frame >= dd)) if dd < STEPS else 10 ** 9 for dd in INS_OBJ.det]
    INS_N = len(INS_OBJ)
    INSIDE = 440 * S  # inset size on screen
    _col = W - 40 * S - PX
    INS_POS = (PX + 100 * S, 440 * S)  # inset left edge 100 px into the right column


from scipy import ndimage as ndi
INSET_LUMA, INSET_CHROMA = 1.0, 3.0  # Gaussian sigmas (patch px) for brightness and color smoothing in the inset
# black level: ~1 noise unit of the final stack after the brightness smoothing (Gaussian sigma s scales white noise
# by 1 / (2 sqrt(pi) s))
INSET_BLACK = float(np.mean(np.load(CO / f"s{STEPS - 1:04d}.npz")["sigma"])) / (2 * np.sqrt(np.pi) * 1.0)
INSET_BOOST = 1.8   # inset shown this much brighter than the main image (fixed for the whole movie)
LEADER_ALPHA = int(__import__('os').environ.get('LEADER_ALPHA', 153))  # leader-line opacity (60%), 0-255
FLASH = 24          # frames a new detection circle flashes before settling


def draw_inset(im, d, bands, f):
    x0, y0, sd = INS["x0"], INS["y0"], INS["side"]
    # display-only noise reduction for the magnified inset: light smoothing of brightness (well below the seeing),
    # stronger smoothing of color (removes the per-filter "confetti"), and a black level of ~1 noise unit
    m_ = 12
    ya, yb, xa, xb = max(y0 - m_, 0), y0 + sd + m_, max(x0 - m_, 0), x0 + sd + m_
    sm = {b: ndi.gaussian_filter(bands[b][ya:yb, xa:xb].astype(np.float64), INSET_LUMA) for b in "gri"}
    lum = (sm["g"] + sm["r"] + sm["i"]) / 3
    sm = {b: lum + ndi.gaussian_filter(sm[b] - lum, INSET_CHROMA) for b in "gri"}
    g, r, i = (sm[b][y0 - ya:y0 - ya + sd, x0 - xa:x0 - xa + sd] for b in "gri")
    crop = make_lupton_rgb(i, r, g, stretch=STRETCH / INSET_BOOST, Q=Q, minimum=INSET_BLACK)
    tile = Image.fromarray(crop[::-1]).resize((INSIDE, INSIDE), Image.LANCZOS).convert("RGBA")
    # circles on their own layer, clipped to the inset by construction
    layer = Image.new("RGBA", (INSIDE, INSIDE), (0, 0, 0, 0))
    dl = ImageDraw.Draw(layer)
    zs = INSIDE / sd
    rad = 9 * S
    ndet_here = 0
    for _, o in INS_OBJ.iterrows():
        if f is None or o.fdet > f:
            continue
        ndet_here += 1
        age = f - o.fdet if o.fdet > 0 else FLASH
        cx, cy = (o.x - x0) * zs, (sd - (o.y - y0)) * zs
        k = max(0.0, 1 - age / FLASH)  # 1 when just detected -> 0 when settled
        rr = rad * (1 + 0.6 * k)
        alpha = int(150 + 105 * k)
        dl.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=ACCENT + (alpha,), width=(2 if k > 0.3 else 1) * S + (S if k > 0 else 0) * 0)
    tile = Image.alpha_composite(tile, layer).convert("RGB")
    ix, iy = INS_POS
    im.paste(tile, (ix, iy))
    d.rectangle((ix - S, iy - S, ix + INSIDE, iy + INSIDE), outline=ACCENT + (170,), width=S)
    Hp = bands["g"].shape[0]
    sc = IMG / Hp
    bx0, bx1 = IX + x0 * sc, IX + (x0 + sd) * sc
    by0, by1 = IY + (Hp - (y0 + sd)) * sc, IY + (Hp - y0) * sc
    d.rectangle((bx0, by0, bx1, by1), outline=ACCENT + (235,), width=2 * S)
    # faint gray leader lines joining corresponding corners (top-left, bottom-right) of the box and the zoom
    # drawn on a transparent layer so the alpha blends (ImageDraw on an RGBA image overwrites instead)
    lov = Image.new("RGBA", im.size, (0, 0, 0, 0)); dl_ = ImageDraw.Draw(lov)
    dl_.line((bx0, by0, ix, iy), fill=(150, 160, 175, LEADER_ALPHA), width=S)
    dl_.line((bx1, by1, ix + INSIDE, iy + INSIDE), fill=(150, 160, 175, LEADER_ALPHA), width=S)
    im.alpha_composite(lov)
    d = ImageDraw.Draw(im, "RGBA")
    tx, yb = ix + INSIDE + 24 * S, iy + INSIDE - 132 * S  # count block bottom-aligned with the inset
    d.text((tx, yb - 4 * S), f"{ndet_here}", font=font(52, True), fill=ACCENT)
    d.text((tx + 2 * S, yb + 58 * S), f"of {INS_N} objects", font=font(19), fill=INK)
    d.text((tx + 2 * S, yb + 84 * S), "in the zoom", font=font(19), fill=INK)
    d.text((tx + 2 * S, yb + 110 * S), "detected so far", font=font(19), fill=MUTED)


CAPTIONS = [  # (first frame, last frame, text); crossfaded
    (0, 150, "The first exposures show only the brightest galaxies"),
    (150, 380, "Each exposure adds depth: fainter galaxies emerge from the noise"),
    # (asteroid caption is shown next to two asteroids instead; see AST_LABEL)
    (470, 590, "Circles in the zoom mark objects as they become detectable"),
    (600, 10 ** 6, None),  # final summary, filled in at render time
]
CAP_FADE = 24


def draw_caption(im, f):
    for f0, f1, text in CAPTIONS:
        if not (f0 <= f < f1):
            continue
        if text is None:
            text = f"{fmt_time(TEXP_TOT).replace('hrs', 'hours')} of exposure: {NDET_TOT:,} galaxies and stars in one patch"
        al = min(1.0, 1.0 if f0 == 0 else (f - f0 + 1) / CAP_FADE, (f1 - f) / CAP_FADE)
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        do = ImageDraw.Draw(ov)
        cf = font(24)
        tw = do.textlength(text, font=cf)
        x0, y1 = IX + 24 * S, IY + IMG - 30 * S
        do.rounded_rectangle((x0, y1 - 52 * S, x0 + tw + 40 * S, y1), radius=26 * S, fill=(5, 8, 14, int(200 * al)))
        do.text((x0 + 20 * S, y1 - 41 * S), text, font=cf, fill=INK + (int(255 * al),))
        im.alpha_composite(ov)


if a.logo != "none":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
    import juriclab_brand as brand
    LOGO = brand.make_logo({"footer": 22, "topleft": 22}.get(a.logo, 19) * S)


def render(step, path, f=None):
    z = np.load(CO / f"s{step:04d}.npz")
    g, r, i = (np.sinh(z[b].astype(np.float32)) for b in "gri")
    if a.overlay and f is not None:
        g, r, i = overlay(g, "g", f), overlay(r, "r", f), overlay(i, "i", f)
    # black level follows the current stack's noise as seen after display binning (~3.3x), floored at the final's
    sc_bin = (g.shape[0] / IMG) * S
    black = max(0.6 * float(np.mean(final["sigma"])), a.black_k * float(np.mean(z["sigma"])) / sc_bin)
    rgb = make_lupton_rgb(i, r, g, stretch=STRETCH, Q=Q, minimum=black)
    tile = Image.fromarray(rgb[::-1]).resize((IMG, IMG), Image.LANCZOS)
    im = Image.new("RGBA", (W, H), BG + (255,))
    im.paste(tile, (IX, IY))
    d = ImageDraw.Draw(im, "RGBA")
    nvis, texp, m5r, ndet = counters(z)

    HY = 40 if a.logo == "topleft" else 0  # header moves down to make room for the logo above the title
    d.text((PX, (52 + HY) * S), "Rubin DP2: going deep", font=font(46, True), fill=INK)
    d.text((PX, (112 + HY) * S), f"{NTOT} LSSTCam exposures of one 11′ × 11′ patch", font=font(21), fill=MUTED)
    d.text((PX, (140 + HY) * S), "of the COSMOS field, stacked in time order", font=font(21), fill=MUTED)
    # four equal statistics, each with a thin bar showing progress toward its final value
    stats = [(f"{nvis:,.0f}", "exposures stacked", nvis / NTOT),
             (fmt_time(texp), "exposure time", texp / TEXP_TOT),
             (f"{ndet:,}", "galaxies and stars\ndetected", ndet / NDET_TOT),
             (f"{m5r:.1f}", "depth, r magnitude", (m5r - M5_FIRST) / (M5_LAST - M5_FIRST))]
    colw = (W - 40 * S - PX) / 4
    for k, (val, lab, frac) in enumerate(stats):
        cx = PX + k * colw
        d.text((cx, (212 + HY) * S), val, font=font(44, True), fill=ACCENT)
        d.multiline_text((cx + 2 * S, (266 + HY) * S), lab, font=font(17), fill=MUTED, spacing=4 * S)
        bw = colw - 28 * S
        d.rounded_rectangle((cx + 2 * S, (326 + HY) * S, cx + 2 * S + bw, (330 + HY) * S), radius=2 * S, fill=(30, 36, 48))
        d.rounded_rectangle((cx + 2 * S, (326 + HY) * S, cx + 2 * S + max(4 * S, min(1.0, frac) * bw), (330 + HY) * S), radius=2 * S,
                            fill=(150, 165, 185))
    d.text((PX + 2 * S, (344 + HY) * S), "bars: progress toward the full stack", font=font(15), fill=FAINT)
    if a.inset:
        draw_inset(im, d, {"g": g, "r": r, "i": i}, f)
    if f is not None and not a.no_caption:
        draw_ast_label(im, f)
        draw_caption(im, f)
        d = ImageDraw.Draw(im, "RGBA")

    RX = W - 40 * S  # right edge of the footer text and logo
    up = 44 * S if a.logo == "footer" else 0  # footer moves up to make room for the logo under it
    for txt, yy, fs, col in [("Color: i, r, g filters as red, green, blue  ·  fixed brightness scale (zoom 1.8× brighter, lightly smoothed)",
                              H - 98 * S - up, 15, MUTED),
                             ("Data: NSF–DOE Vera C. Rubin Observatory, Data Preview 2  ·  RA 150.1°, Dec +2.2°", H - 76 * S - up, 15, MUTED),
                             (a.credit, H - 52 * S - up, 17, INK)]:
        d.text((RX - d.textlength(txt, font=font(fs)), yy), txt, font=font(fs), fill=col)
    if a.logo == "footer":  # bottom edge level with the bottom of the image
        im.alpha_composite(LOGO, (int(RX - LOGO.width), int(IY + IMG - LOGO.height)))
    elif a.logo == "topleft":  # above the title, top edge level with the top of the image
        im.alpha_composite(LOGO, (int(PX), int(IY)))
    elif a.logo == "image":  # inside the image, top-left corner, on a soft dark backing
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); do = ImageDraw.Draw(ov)
        lx, ly = IX + 24 * S, IY + 22 * S
        do.rounded_rectangle((lx - 14 * S, ly - 10 * S, lx + LOGO.width + 14 * S, ly + LOGO.height + 10 * S), radius=(LOGO.height // 2 + 10 * S), fill=(5, 8, 14, 170))
        im.alpha_composite(ov); im.alpha_composite(LOGO, (int(lx), int(ly)))
    elif a.logo == "top":  # vertically centred on the title's cap height
        im.alpha_composite(LOGO, (int(RX - LOGO.width), int(52 * S + 30 * S - LOGO.height / 2)))
    im.convert("RGB").save(path)


idx = list(range(len(frames)))
if a.only:
    f0, f1 = map(int, a.only.split(":"))
    idx = idx[f0:f1]
else:
    idx = idx[a.task::a.ntasks]
# frames showing the same step are rendered once and copied
done = {}
for f in idx:
    out = FR / f"f{f:04d}.png"
    if out.exists():
        continue
    s = frames[f]
    if s in done and not a.overlay:
        out.write_bytes(done[s].read_bytes())
    else:
        render(s, out, f)
        done[s] = out
print("rendered", len(idx), "frames; total", len(frames), flush=True)
