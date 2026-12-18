"""Remove the satellite trail from the DSS2 background: find the line (Hough on a red-minus-blue map), then fill a
narrow band along it by interpolating across the band row by row."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.transform import hough_line, hough_line_peaks
P = Path(sys.argv[1])
im = np.asarray(Image.open(P / "intro" / "hips" / "big_dss2.png").convert("RGB")).astype(np.float32)
small = im[::4, ::4]
rb = ndi.gaussian_filter(small[..., 0] - small[..., 2], 1.0)
m = rb > np.percentile(rb, 99.0)
m &= ~ndi.binary_dilation(small.mean(2) > np.percentile(small.mean(2), 99.7), iterations=3)  # not on stars
h, ang, dist = hough_line(m, theta=np.linspace(-np.pi / 2, np.pi / 2, 1440, endpoint=False))
_, a_, d_ = hough_line_peaks(h, ang, dist, num_peaks=3)
print("peaks (angle deg, dist px@1/4):", [(round(np.degrees(a), 2), round(d, 1)) for a, d in zip(a_, d_)])
a, d = a_[0], d_[0] * 4
H, W = im.shape[:2]
yy, xx = np.mgrid[0:H, 0:W]
r = xx * np.cos(a) + yy * np.sin(a) - d  # signed distance from the line, full-res px
HW = 9
band = np.abs(r) <= HW
# fill: for each pixel in the band, average the two pixels just outside the band along the line normal
nx, ny = np.cos(a), np.sin(a)
out = im.copy()
ys, xs = np.nonzero(band)
rr = r[ys, xs]
w1 = (rr + HW) / (2 * HW)  # 0 at -HW side, 1 at +HW side
for sgn, wt in ((-1, 1 - w1), (1, w1)):
    off = (sgn * (HW + 2) - rr)
    sx = np.clip(np.round(xs + off * nx).astype(int), 0, W - 1); sy = np.clip(np.round(ys + off * ny).astype(int), 0, H - 1)
    if sgn == -1:
        acc = wt[:, None] * im[sy, sx]
    else:
        acc += wt[:, None] * im[sy, sx]
out[ys, xs] = acc
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(P / "intro" / "hips" / "big_dss2_clean.png")
x0 = int(np.clip((d - (H / 2) * np.sin(a)) / np.cos(a), 0, W - 1)) if abs(np.cos(a)) > 1e-3 else W // 2
Image.fromarray(im[H // 2 - 200:H // 2 + 200, x0 - 300:x0 + 300].astype(np.uint8)).save(P / "intro" / "trail_before.png")
Image.fromarray(np.clip(out, 0, 255)[H // 2 - 200:H // 2 + 200, x0 - 300:x0 + 300].astype(np.uint8)).save(P / "intro" / "trail_after.png")
print("line at mid-height x =", x0)
