# Rubin DP2: going deep

An animation of one 11′ × 11′ patch of the COSMOS field as 424 Rubin Observatory exposures in g, r and i are
stacked one after another. The brightness scale stays fixed, so you watch the noise melt away and ~10,000
galaxies and stars emerge. The r-band 5σ point-source depth goes from 24.3 to 26.5 mag; the total exposure
time is 3.5 hours.

Everything is built from scratch out of the single exposures in **Rubin Data Preview 2 (DP2)**, pulled from
the **Rubin Science Platform** (RSP, [data.lsst.cloud](https://data.lsst.cloud)) with the LSST Science
Pipelines. It's a compact, end-to-end example of working with Rubin data from your own machine: finding
images with the Butler, warping them onto a common grid, cleaning, coadding, finding asteroids, and
cross-checking against the DP2 catalogs.

The movie opens with the full Moon drawn to scale on a Palomar Observatory Sky Survey (DSS2) view of the
area, zooms into the patch (about a third of the Moon's width), and crossfades from Palomar to Rubin. Then:

- asteroids caught in single exposures appear as colored dots in the filter they were seen in, and fade out;
- a zoom on an 80″ region marks each object with a circle as it becomes detectable;
- four counters track exposures, exposure time, objects detected and depth.

Credit: Mario Juric (X: @mjuric). Data: NSF–DOE Vera C. Rubin Observatory, Data Preview 2. Intro background:
Digitized Sky Survey (DSS2; STScI, from Palomar Observatory plates) via CDS hips2fits. Moon: NASA's Scientific
Visualization Studio (Moon Phase and Libration 2025). Optional logo font: Unbounded (SIL Open Font License).

![final frame](output/cosmos_going_deep_final.png)

## What you need

- **An RSP account with DP2 access.** DP2 is available to Rubin data rights holders through
  [data.lsst.cloud](https://data.lsst.cloud). Create an access token at
  [data.lsst.cloud/auth/tokens](https://data.lsst.cloud/auth/tokens) with image and TAP read access, and save
  it to `~/.data.lsst.cloud.token` (one line, `chmod 600`).
- **A Linux x86_64 machine** that can run the LSST Science Pipelines binaries (tested on Rocky Linux 9,
  glibc 2.34). More cores help: the default run uses 64 parallel workers.
- **Disk:** ~16 GB for the LSST stack, ~85 GB for the working directory (warped exposures 18 GB, cleaned
  exposures 18 GB, coadd steps 33 GB, frames). The downloaded exposures are not kept.
- **Memory:** the coadd stage needs ~35 GB; the clean stage ~18 GB with 24 workers, and more with more workers.
  Tested on a machine with 1.5 TB; on a smaller one, use fewer workers.
- **Network:** every overlapping detector image (1,453 of them) is downloaded once; this took about 10 minutes
  on a university network.

## Setup

These steps are written so that you, or a coding agent you point at this file, can follow them literally.

### 1. Install the LSST Science Pipelines

Install a recent weekly from prebuilt binaries (no compilation) into a directory of your choice:

```bash
export LSST_STACK=$HOME/lsst_stack          # or anywhere with ~16 GB free
mkdir -p $LSST_STACK && cd $LSST_STACK
curl -OL https://ls.st/lsstinstall
bash lsstinstall -X w_2026_51 -S -P -p $LSST_STACK/conda   # -X: exact environment; -S: binaries only
source loadLSST.sh
eups distrib install -t w_2026_51 lsst_distrib             # 5-15 min in total, depending on network
```

**w_2026_51 needs one fix.** Its Butler client requires `httpx2>=2.18`, but its environment ships 2.17.1, so
every query against the RSP fails with `TypeError: ... unexpected keyword argument 'max_line_length'`.
Upgrade just those two packages with pip:

```bash
source $LSST_STACK/loadLSST.sh
pip install --no-deps httpx2==2.18.1 httpcore2==2.18.1
```

Use `pip --no-deps`, not `conda install "httpx2>=2.18"`: conda resolves the pin by downgrading the whole
environment, which breaks `lsst.afw`. Later weeklies may not need this; skip it if `python -c "import httpx2;
print(httpx2.__version__)"` already prints 2.18 or newer.

### 2. Check that everything works

```bash
cd /path/to/this/repository
export LSST_STACK=$HOME/lsst_stack
source env.sh            # loads the stack, sets ACCESS_TOKEN from ~/.data.lsst.cloud.token
python find.py
```

Expected output (the bbox and counts are what the rest of the pipeline assumes):

```
tract 9813 patch 45 bbox (minimum=(14850, 11850), maximum=(18149, 15149)) pixscale 0.1999999999699461
g visit_images: 302 visits: 87
  deep_coadd: 1
r visit_images: 597 visits: 175
  deep_coadd: 1
i visit_images: 554 visits: 162
  deep_coadd: 1
```

If this fails with an authentication error, check the token file and its scopes. If it fails with
`max_line_length`, apply the httpx2 fix above.

### 3. Run

In a new shell, set up the environment again first:

```bash
cd /path/to/this/repository
export LSST_STACK=$HOME/lsst_stack
source env.sh
./run.sh /path/to/workdir 64     # work directory, number of parallel workers; ~25 min with 64, ~10 of it downloading
```

Options, given before the work directory:

| Option | |
|---|---|
| `--credit TEXT` | A credit line in the footer, e.g. `--credit "Animation: Jane Doe · @janedoe"`. None by default |
| `--logo` | Draw the Rubin @ JuricLab logo in the image's top-left corner. Off by default; needs `rsvg-convert` (librsvg) |

`run.sh` runs every stage in order and prints each command as it goes. The finished movies are
`<workdir>/cosmos_going_deep.mp4` (1920×1080) and `<workdir>/cosmos_going_deep_4k.mp4` (3840×2160), each 38 s
(1,145 frames at 30 fps). `ffprobe` and `ffmpeg` are on your `PATH` after `source env.sh`, if you want to check them. If a stage
fails, fix the cause and re-run `run.sh`: the slow stages (warp, clean, coadd, movie frames) skip outputs
that already exist. Up to ~80 `RuntimeWarning: invalid value encountered in divide` lines from
`lupton_rgb.py` during the frame stage are expected and harmless.

## How it works

| Stage | Script | What it does |
|---|---|---|
| Find | `find.py` | Locates the `lsst_cells_v2` patch at the centre of COSMOS and counts the overlapping exposures (a check; not part of `run.sh`) |
| Catalogs | `fetch_data.py`, `objects_xy.py` | DP2 `Object`s in the patch and `Visit` exposure times, via the RSP TAP service; pixel positions of the objects on the patch grid |
| Warp | `warp.py` | Downloads every g/r/i `visit_image` (detector image) that overlaps the patch through the RSP Butler, and warps it onto the patch's pixel grid with `lsst.afw` Lanczos3. Bad pixels, cosmic rays, edges and satellite streaks flagged by the pipelines are dropped; saturated star cores are kept |
| Clean | `clean.py` | Subtracts a 25″-mesh background per exposure, and masks pixels that deviate from the per-band median stack (satellite trails, also found with a Hough line search; glints; asteroids), never on real objects |
| Coadd | `coadds.py` | 540 stacking steps. Per band, the number of exposures grows exponentially from 3 to 30 over the first 120 steps, then linearly to all of them; exposures are added in time order, inverse-variance weighted |
| Asteroids | `extract.py`, `filter_blobs.py` | Compact positive outliers in each exposure versus the median stack, away from bright stars and trails, then cuts on shape, S/N, repeats at the same spot on different nights, and busy exposures |
| Zoom | `data/inset.json` (`pick_inset.py`, `inset_bg.py`) | The zoomed region: many late-appearing objects, no bright stars, little scattered light. The chosen region is included, so `run.sh` doesn't re-pick it |
| Intro inputs | `fetch_intro.sh`, `dss_clean.py` | The DSS2 sky (8K, 0.7″/px) from CDS hips2fits and the NASA full Moon; removes a satellite trail from the DSS2 plate |
| Frames | `frames.py`, `intro.py` | Lupton asinh color (i, r, g → R, G, B) with the same stretch in every frame and a black level that follows the noise of the current stack; asteroid dots, zoom, counters, captions; then the intro, which lands exactly on movie frame 0 |
| Encode | `run.sh` | The intro frames then the movie frames, at 30 fps, with ffmpeg (included in the LSST stack) |

The counters: exposure time comes from `dp2.Visit.expTime`. Detected objects are DP2 `Object`s in the patch
above 5σ (PSF flux) in any of g, r, i at the current depth. The depth uses the per-pixel noise of the stack,
scaled to a PSF-flux error calibrated against the catalog's median `psfFluxErr` at full depth.

## Working with the RSP from your own machine

A few things this project had to figure out, useful beyond it:

- **Butler:** `Butler("https://data.lsst.cloud/api/butler/repo/dp2/butler.yaml", collections="dp2")`. The
  client reads your token from the `ACCESS_TOKEN` environment variable (`env.sh` sets it).
- **Images come back as `lsst.images` types.** In DP2, `visit_image` is an `lsst.images.VisitImage`, not an
  `lsst.afw.image.Exposure`. `.to_legacy()` converts it for code that needs `afw`, such as the warper.
  `lsst.images` has no resampling of its own; Rubin's pipelines also warp with `afw`.
- **One Butler client per process.** A Butler client created before `fork()` fails on its first request in
  the child process. `warp.py` creates a fresh one in each worker (a `Pool` initializer). With that, 64
  parallel downloads ran without a single error.
- **Catalogs:** `common/rsp.py` is a small client for the RSP's TAP, SIA, DataLink and cutout services,
  using only `requests` and `astropy`. It doesn't need the LSST stack.

## Files

| File | |
|---|---|
| `env.sh` | Loads the LSST stack (`$LSST_STACK`) and sets `ACCESS_TOKEN` |
| `run.sh` | The whole pipeline |
| `find.py`, `fetch_data.py`, `objects_xy.py`, `warp.py` | Data access (RSP Butler and TAP) |
| `clean.py`, `coadds.py`, `extract.py`, `filter_blobs.py` | Image processing (numpy/scipy) |
| `pick_inset.py`, `inset_bg.py`, `data/inset.json` | Choosing the zoom region |
| `fetch_intro.sh`, `dss_clean.py`, `intro.py`, `frames.py` | Intro and frame rendering |
| `common/rsp.py` | Minimal RSP client (TAP, SIA, DataLink, cutouts) |
| `common/juriclab_brand.py`, `uw-mark.svg`, `Unbounded.ttf`, `OFL.txt` | The optional logo (`--logo`) |

## License

BSD 3-Clause (see `LICENSE`), except the font `common/Unbounded.ttf` (SIL Open Font License, `common/OFL.txt`)
and the University of Washington mark `common/uw-mark.svg`, which are used only for the optional logo.
