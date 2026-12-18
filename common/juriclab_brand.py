"""Rubin @ JuricLab logo (optional: frames.py --logo, intro.py --logo).

Drawn as on rubin.juriclab.org: the UW "W" mark (21 x 14 at 0.92 rem text), a 10 px gap, then "Rubin" in Unbounded
500 and " @ JuricLab" in Unbounded 300, letter-spacing 0.02 em, ink #e9edf7. All sizes scale with the text size.

    import sys; sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
    import juriclab_brand
    juriclab_brand.draw_logo(img, (x, y), text_px=20, anchor="rt")

Assets next to this file: uw-mark.svg, Unbounded.ttf (SIL Open Font License, OFL.txt).
Needs Pillow and the rsvg-convert program (librsvg) to rasterize the W mark.
"""
import io
import subprocess
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
INK = (233, 237, 247)


def _font(size, weight):
    f = ImageFont.truetype(str(HERE / "Unbounded.ttf"), size)
    f.set_variation_by_axes([weight])
    return f


@lru_cache(maxsize=None)
def make_logo(text_px):
    """RGBA image of the logo with its wordmark set at text_px pixels."""
    k = text_px / 14.72                      # the site's 0.92 rem
    mark_h = round(14 * k)
    png = subprocess.run(["rsvg-convert", "-h", str(mark_h * 4), str(HERE / "uw-mark.svg")], capture_output=True,
                         check=True).stdout
    mark = Image.open(io.BytesIO(png)).convert("RGBA")
    mark = mark.resize((round(mark.width * mark_h / mark.height), mark_h), Image.LANCZOS)
    runs = [("Rubin", _font(text_px, 500)), (" @ JuricLab", _font(text_px, 300))]
    track = 0.02 * text_px
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    width = sum(tmp.textlength(ch, font=f) + track for t, f in runs for ch in t)
    asc, desc = runs[0][1].getmetrics()
    gap = round(10 * k)
    h = max(asc + desc, mark_h)
    im = Image.new("RGBA", (mark.width + gap + int(width) + 2, h), (0, 0, 0, 0))
    im.paste(mark, (0, (h - mark_h) // 2), mark)
    d = ImageDraw.Draw(im)
    x = mark.width + gap
    cap = runs[0][1].getbbox("R")            # centre the cap height on the mark
    y = (h - (cap[3] - cap[1])) / 2 - cap[1]
    for t, f in runs:
        for ch in t:
            d.text((x, y), ch, font=f, fill=INK + (255,))
            x += tmp.textlength(ch, font=f) + track
    return im


def draw_logo(img, xy, text_px, anchor="lt", backing=None):
    """Composite the logo onto an RGBA image. anchor: 'l'/'r' (x is the left/right edge) + 't'/'b' (y is the
    top/bottom edge). backing: None, or an RGBA fill for a rounded pill behind the logo (e.g. (5, 8, 14, 170))."""
    logo = make_logo(int(text_px))
    x, y = xy
    if anchor[0] == "r":
        x -= logo.width
    if anchor[1] == "b":
        y -= logo.height
    x, y = int(x), int(y)
    if backing is not None:
        pad_x, pad_y = round(text_px * 0.74), round(text_px * 0.53)
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(ov).rounded_rectangle((x - pad_x, y - pad_y, x + logo.width + pad_x, y + logo.height + pad_y),
                                             radius=logo.height // 2 + pad_y, fill=backing)
        img.alpha_composite(ov)
    img.alpha_composite(logo, (x, y))
    return img
