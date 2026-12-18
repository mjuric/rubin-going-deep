"""Stage A: build the partial g/r/i coadds for every animation step in one pass.

Steps are spaced evenly in depth: band b stacks k_b(t) = K0 * (N_b / K0)**t visits (time order), t = 0..1.
Fractional k adds the next visit with a fractional weight, so depth grows smoothly between whole visits.
Each step is saved as coadds/s<NNNN>.npz with arcsinh-compressed float16 images (g, r, i) and per-band
k (visits) and sigma (per-pixel noise, nJy). meta.json has the per-band visit lists.

Usage: python coadds.py <project dir> [steps=300] [k0=3]
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

P = Path(sys.argv[1])
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 300
K0 = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
CLEAN = sys.argv[4] if len(sys.argv) > 4 else "clean"
OUT = P / (sys.argv[5] if len(sys.argv) > 5 else "coadds")
OUT.mkdir(exist_ok=True)

files = {}
for band in "gri":
    rows = sorted((float(np.load(f)["mjd"]), f) for f in (P / CLEAN / band).glob("*.npz"))
    files[band] = [f for _, f in rows]
N = {b: len(v) for b, v in files.items()}
SCHED = sys.argv[6] if len(sys.argv) > 6 else "depth"
if SCHED == "depth":
    # evenly spaced in depth per band
    t = np.linspace(0, 1, STEPS)
    K = {b: K0 * (N[b] / K0) ** t for b in "gri"}
else:
    # hybrid: the first FAST steps go from K0 to 10*K0 per band evenly in depth (noise melting), the rest add
    # visits at a constant rate (moving objects appear at a steady pace); all bands progress proportionally
    FAST = int(SCHED.split(":")[1]) if ":" in SCHED else 120
    K = {}
    for b in "gri":
        k_fast_end = 10 * K0
        kk = np.empty(STEPS)
        kk[:FAST] = K0 * (k_fast_end / K0) ** np.linspace(0, 1, FAST)
        kk[FAST:] = np.linspace(k_fast_end, N[b], STEPS - FAST + 1)[1:]
        K[b] = np.minimum(kk, N[b])
for b in "gri":
    K[b][-1] = N[b]
(OUT / "meta.json").write_text(json.dumps({"steps": STEPS, "k0": K0, "visits": {b: [int(f.stem) for f in files[b]] for b in "gri"},
                                          "k": {b: K[b].tolist() for b in "gri"}}))


def load(f):
    z = np.load(f)
    im = z["img"].astype(np.float64)
    w = float(z["w"])
    good = np.isfinite(im)
    return np.where(good, im * w, 0.0), np.where(good, w, 0.0)


class Band:
    def __init__(self, b):
        self.b, self.n, self.S, self.SW = b, 0, None, None
        self.ex = ThreadPoolExecutor(2)
        self.next = self.ex.submit(load, files[b][0])

    def advance(self, k):
        """Whole visits up to floor(k) in the running sums; returns the image with the fractional next one."""
        while self.n < int(k):
            s, sw = self.next.result()
            self.S = s if self.S is None else self.S + s
            self.SW = sw if self.SW is None else self.SW + sw
            self.n += 1
            if self.n < N[self.b]:
                self.next = self.ex.submit(load, files[self.b][self.n])
        f = k - self.n
        S, SW = self.S, self.SW
        if f > 1e-6 and self.n < N[self.b]:
            s, sw = self.next.result()
            S, SW = S + f * s, SW + f * sw
        img = np.where(SW > 0, S / np.maximum(SW, 1e-30), 0.0)
        sigma = float(np.sqrt(1 / np.median(SW[SW > 0])))
        return img, sigma


bands = {b: Band(b) for b in "gri"}
for s in range(STEPS):
    out = OUT / f"s{s:04d}.npz"
    res = {b: bands[b].advance(K[b][s]) for b in "gri"}
    if out.exists():
        continue
    np.savez(out.with_suffix(".part.npz"), **{b: np.arcsinh(res[b][0]).astype(np.float16) for b in "gri"},
             k=np.array([K[b][s] for b in "gri"]), sigma=np.array([res[b][1] for b in "gri"]))
    out.with_suffix(".part.npz").replace(out)
    if s % 20 == 0:
        print(s, {b: round(K[b][s], 2) for b in "gri"}, {b: round(res[b][1], 2) for b in "gri"}, flush=True)
print("done", flush=True)
