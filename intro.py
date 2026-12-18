"""Intro frames: the full Moon to scale on a DSS2 (Palomar) sky, then a zoom into the patch, landing on the movie's
first frame with a Palomar -> Rubin crossfade.

Inputs: intro/hips/big_dss2_clean.png (7680x4320, 1.5 deg wide, from hips2fits, trail removed by dss_clean.py),
intro/moon/moon.0311.jpg (NASA SVS 5415, full Moon), and a layout plate: frame 0 of the movie rendered with
frames.py --no-caption --logo none; see run.sh (frames_intro_L<tag>/f0000.png).
Usage: python intro.py <project> [--scale 1|2] [--tag _4k] [--task i --ntasks n] [--only f0:f1]
Writes <project>/frames_intro<tag>/iNNNN.png.
"""
import argparse
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("project")
ap.add_argument("--scale", type=int, default=1)
ap.add_argument("--tag", default="")
ap.add_argument("--task", type=int, default=0)
ap.add_argument("--ntasks", type=int, default=1)
ap.add_argument("--only", default=None)
ap.add_argument("--logo", action="store_true", help="draw the Rubin @ JuricLab logo (as frames.py --logo image)")
a = ap.parse_args()
P = Path(a.project); S = a.scale; W, H = 1920 * S, 1080 * S
OUT = P / f"frames_intro{a.tag}"; OUT.mkdir(exist_ok=True)
INK, MUTED, ACCENT = (236, 239, 244), (138, 148, 164), (120, 190, 255)
IX = IY = 40 * S; IMG = 1000 * S
NF = 440  # ~14.7 s at 30 fps

def font(sz, bold=False):
    return ImageFont.truetype("/usr/share/fonts/urw-base35/NimbusSans-" + ("Bold.otf" if bold else "Regular.otf"), sz * S)

# ---- sky (DSS2) and geometry, in sky pixels ----------------------------------------------------------------
sky = Image.open(P / "intro" / "hips" / "big_dss2_clean.png").convert("RGB")
SW, SH = sky.size
PS = 1.5 * 3600 / SW                         # arcsec per sky px
PCX, PCY = SW / 2 + 0.45 * 31 * 60 / PS, SH / 2  # patch centre (view was centred 0.45 Moon diameters east of it)
PSIDE = 660 / PS                             # the movie's 11' (3300 px x 0.2") image
MD = 31.0 * 60 / PS                          # Moon diameter (mean, 31.0')
MCX, MCY = PCX - 1.15 * MD, PCY + 0.05 * MD  # Moon to the east (left) of the patch
pyr = [sky]
while pyr[-1].size[0] > 1000:
    im_ = pyr[-1]; pyr.append(im_.resize((im_.size[0] // 2, im_.size[1] // 2), Image.LANCZOS))

def sky_view(cx, cy, z):
    """Screen image (W x H) with sky point (cx, cy) at the screen centre and z screen px per sky px."""
    lvl = 0
    while lvl + 1 < len(pyr) and z * 2 ** (lvl + 1) <= 1.0:
        lvl += 1
    f = 2 ** lvl; zz = z * f; img = pyr[lvl]
    return img.transform((W, H), Image.AFFINE, (1 / zz, 0, cx / f - W / 2 / zz, 0, 1 / zz, cy / f - H / 2 / zz),
                         resample=Image.BICUBIC)

moon = Image.open(P / "intro" / "moon" / "moon.0311.jpg").convert("RGB")
_a = np.asarray(moon).mean(2); _ys, _xs = np.nonzero(_a > 25)
moon = moon.crop((_xs.min(), _ys.min(), _xs.max() + 1, _ys.max() + 1))

L = Image.open(P / f"frames_intro_L{a.tag}" / "f0000.png").convert("RGBA")    # layout plate: movie frame 0, no caption
L0 = Image.open(P / f"frames_intro_L0{a.tag}" / "f0000.png").convert("RGBA")  # ... and without the zoom inset
if a.logo:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
    import juriclab_brand as brand
    LOGO = brand.make_logo(19 * S)
CAP_FONT = font(24)

# ---- timeline (frames at 30 fps; every fade is >= 24 frames) ------------------------------------------------
def ease(t):
    t = min(max(t, 0.0), 1.0); return t * t * (3 - 2 * t)
def ramp(f, f0, f1):
    return ease((f - f0) / (f1 - f0))

T_MOON = (30, 80)          # empty sky, then the Moon fades in
T_BOX = (100, 150)         # patch box fades in
T_ZOOM = (230, 330)        # zoom into the patch (the Moon simply leaves the frame)
T_BOXOUT = (320, 350)      # patch box fades out as it becomes the image border
T_RUBIN = (320, 380)       # Palomar -> Rubin, starting as the zoom lands
T_LOCBOX = (320, 345)      # the zoom region's box appears on the image
T_CHROME = (340, 400)      # layout (title, counters, footer; no inset) fades in around the image ...
T_FLY = (340, 400)         # ... while the inset grows out of its box
T_FINAL = (400, 425)       # settle onto the full layout plate (= movie frame 0)

Z0 = W / SW                                  # whole 1.5 deg view across the screen
Z1 = IMG / PSIDE                             # patch fills the image area
P0 = np.array([(PCX - SW / 2) * Z0 + W / 2, H / 2])   # patch centre on screen at the start
P1 = np.array([IX + IMG / 2, IY + IMG / 2])           # ... and at the end

def camera(f):
    t = ramp(f, *T_ZOOM)
    z = math.exp(math.log(Z0) + t * (math.log(Z1) - math.log(Z0)))
    ps = P0 + t * (P1 - P0)                  # patch centre on screen
    return PCX - (ps[0] - W / 2) / z, PCY - (ps[1] - H / 2) / z, z

FADE = 24
FIRST_CAPTION = "The first exposures show only the brightest galaxies"  # the movie's own first caption
CAPS = [(40, 165, "The full Moon, to scale", "Background: Palomar Observatory Sky Survey (DSS2)", True),
        (165, 254, "This movie follows one small patch, a third of the Moon's width", None, True),
        (360, 10 ** 6, FIRST_CAPTION, None, False)]

def caption(im, f):
    for f0, f1, text, sub, fades_out in CAPS:
        if not (f0 <= f < f1):
            continue
        al = ramp(f, f0, f0 + FADE) * ((1 - ramp(f, f1 - FADE, f1)) if fades_out else 1.0)
        if al <= 0:
            continue
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); do = ImageDraw.Draw(ov)
        tw = do.textlength(text, font=CAP_FONT)
        x0, y1 = IX + 24 * S, IY + IMG - 30 * S
        do.rounded_rectangle((x0, y1 - 52 * S, x0 + tw + 40 * S, y1), radius=26 * S, fill=(5, 8, 14, int(200 * al)))
        do.text((x0 + 20 * S, y1 - 41 * S), text, font=CAP_FONT, fill=INK + (int(255 * al),))
        if sub:
            do.text((x0 + 22 * S, y1 + 8 * S), sub, font=font(16), fill=MUTED + (int(255 * al),))
        im.alpha_composite(ov)

def logo(im):  # same as frames.py --logo image
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); do = ImageDraw.Draw(ov)
    lx, ly = IX + 24 * S, IY + 22 * S
    do.rounded_rectangle((lx - 14 * S, ly - 10 * S, lx + LOGO.width + 14 * S, ly + LOGO.height + 10 * S),
                         radius=(LOGO.height // 2 + 10 * S), fill=(5, 8, 14, 170))
    im.alpha_composite(ov); im.alpha_composite(LOGO, (int(lx), int(ly)))

# zoom inset geometry (as in frames.py): region in patch px, its box on the image, and the inset on screen
import json
_ins = json.loads((P / "data" / "inset.json").read_text())
_sc = IMG / 3300
LOC = (IX + _ins["x0"] * _sc, IY + (3300 - _ins["y0"] - _ins["side"]) * _sc,
       IX + (_ins["x0"] + _ins["side"]) * _sc, IY + (3300 - _ins["y0"]) * _sc)
INS = (1200 * S, 440 * S, 1640 * S, 880 * S)
INS_TILE = L.crop(INS)
COUNT_BOX = (1650 * S, 720 * S, 1910 * S, 900 * S)  # the "N of 207 objects" block right of the inset
COUNT = L.crop(COUNT_BOX)

def with_alpha(img, al):
    img = img.copy(); img.putalpha(Image.eval(img.getchannel("A"), lambda v: int(v * al))); return img

def overlay_draw(im, fn):
    """Draw semi-transparent shapes blended over an RGBA image (ImageDraw on RGBA overwrites instead of blending)."""
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0)); fn(ImageDraw.Draw(ov)); im.alpha_composite(ov)

def render(f, path):
    cx, cy, z = camera(f)
    im = sky_view(cx, cy, z).convert("RGBA")
    to_s = lambda x, y: ((x - cx) * z + W / 2, (y - cy) * z + H / 2)
    # Moon: fades in on an empty sky, then stays; the zoom carries it out of the frame
    m_al = ramp(f, *T_MOON)
    mx, my = to_s(MCX, MCY); md = MD * z
    if m_al > 0.01 and mx + md / 2 > 0 and mx - md / 2 < W:
        mm = moon.resize((max(2, int(md)), max(2, int(md))), Image.LANCZOS)
        mask = Image.new("L", mm.size, 0)
        ImageDraw.Draw(mask).ellipse((0, 0, mm.size[0] - 1, mm.size[1] - 1), fill=int(255 * m_al))
        im.paste(mm, (int(mx - md / 2), int(my - md / 2)), mask)
    # the patch box
    b_al = ramp(f, *T_BOX) * (1 - ramp(f, *T_BOXOUT))
    (bx0, by0), (bx1, by1) = to_s(PCX - PSIDE / 2, PCY - PSIDE / 2), to_s(PCX + PSIDE / 2, PCY + PSIDE / 2)
    if b_al > 0.01:
        overlay_draw(im, lambda d: d.rectangle((bx0, by0, bx1, by1), outline=ACCENT + (int(255 * b_al),), width=2 * S))
    # Palomar -> Rubin inside the image, as soon as the zoom lands
    r_al = ramp(f, *T_RUBIN)
    if r_al > 0:
        im.alpha_composite(with_alpha(L0.crop((IX, IY, IX + IMG, IY + IMG)), r_al), (IX, IY))
    # layout without the inset fades in around the image area
    c_al = ramp(f, *T_CHROME)
    if c_al > 0:
        chrome = L0.copy()
        hole = Image.new("L", im.size, int(255 * c_al)); ImageDraw.Draw(hole).rectangle((IX, IY, IX + IMG - 1, IY + IMG - 1), fill=0)
        chrome.putalpha(hole); im.alpha_composite(chrome)
    # the zoom region's box, then the inset growing out of it, pulling the leader lines behind it
    if f >= T_LOCBOX[0]:
        overlay_draw(im, lambda d: d.rectangle(LOC, outline=ACCENT + (int(255 * ramp(f, *T_LOCBOX)),), width=2 * S))
    if f >= T_FLY[0]:
        t = ramp(f, *T_FLY)
        r = [LOC[k] + t * (INS[k] - LOC[k]) for k in range(4)]
        lal = ramp(f, T_FLY[0], T_FLY[0] + 24)
        overlay_draw(im, lambda d: (d.line((LOC[0], LOC[1], r[0], r[1]), fill=(150, 160, 175, int(153 * lal)), width=S),
                                    d.line((LOC[2], LOC[3], r[2], r[3]), fill=(150, 160, 175, int(153 * lal)), width=S)))
        tile = INS_TILE.resize((max(2, int(r[2] - r[0])), max(2, int(r[3] - r[1]))), Image.LANCZOS)
        im.alpha_composite(with_alpha(tile, lal), (int(r[0]), int(r[1])))
        cal = ramp(f, T_FLY[0] + 25, T_FLY[1] + 10)  # the count fades in while the inset is still growing
        if cal > 0:
            im.alpha_composite(with_alpha(COUNT, cal), (COUNT_BOX[0], COUNT_BOX[1]))
    if f >= T_FINAL[0]:
        im = Image.blend(im, L, ramp(f, *T_FINAL))
    if a.logo:
        logo(im)
    caption(im, f)
    im.convert("RGB").save(path)


idx = list(range(NF))
if a.only:
    f0, f1 = map(int, a.only.split(":")); idx = idx[f0:f1]
else:
    idx = idx[a.task::a.ntasks]
for f in idx:
    render(f, OUT / f"i{f:04d}.png")
print("rendered", len(idx), flush=True)
