#!/bin/bash
# Run the whole pipeline on one machine: ./run.sh [--logo] [--credit TEXT] <workdir> [ncpu]
#   --logo         draw the Rubin @ JuricLab logo in the image's top-left corner (off by default)
#   --credit TEXT  credit line in the footer, e.g. --credit "Animation: Jane Doe" (none by default)
# Needs the LSST stack (which includes ffmpeg) and an RSP token: source env.sh first.
set -euo pipefail
LOGO=none; CREDIT=""
while [[ ${1:-} == --* ]]; do
    case $1 in
        --logo) LOGO=image ;;
        --credit) CREDIT=$2; shift ;;
        *) echo "unknown option: $1" >&2; exit 1 ;;
    esac
    shift
done
P=$(realpath -m "${1:?work dir}"); N=${2:-32}
set -x
cd "$(dirname "$0")"
mkdir -p "$P/data"; cp data/inset.json "$P/data/"

# Inputs: catalogs, and every g/r/i visit_image overlapping the patch warped onto the patch grid
python fetch_data.py "$P"
python objects_xy.py "$P"
python warp.py "$P/warps" 9813 45 16  # more parallel downloads overload the RSP Butler

# Clean the warps, build the 540 coadd steps, find the asteroids
python clean.py "$P/warps" "$P/clean" "$N"
python coadds.py "$P" 540 3 clean coadds_v2 hybrid:120
python extract.py "$P" "$N"
python filter_blobs.py "$P"

# Intro inputs, then layout plates (movie frame 0 without captions or logo, with and without the zoom inset)
./fetch_intro.sh "$P"
python dss_clean.py "$P"
C=(--coadds coadds_v2 --overlay --psf 2.0 --dim 1.0 --no-caption --logo none --credit "$CREDIT" --only 0:1)
for s in 1 2; do
    t=$([ $s = 2 ] && echo _4k || true)
    python frames.py "$P" "${C[@]}" --inset --tag _intro_L$t --scale $s
    python frames.py "$P" "${C[@]}" --tag _intro_L0$t --scale $s
done

# Movie and intro frames at 1080p and 4K, N tasks in parallel
F=(--coadds coadds_v2 --overlay --psf 2.0 --dim 1.0 --inset --logo $LOGO --credit "$CREDIT")
I=(); [ $LOGO = none ] || I=(--logo)
seq 0 $((N - 1)) | xargs -P "$N" -I{} python frames.py "$P" "${F[@]}" --task {} --ntasks "$N"
seq 0 $((N - 1)) | xargs -P "$N" -I{} python intro.py "$P" "${I[@]}" --task {} --ntasks "$N"
seq 0 $((N - 1)) | xargs -P "$N" -I{} python frames.py "$P" "${F[@]}" --tag _4k --scale 2 --task {} --ntasks "$N"
seq 0 $((N - 1)) | xargs -P "$N" -I{} python intro.py "$P" "${I[@]}" --tag _4k --scale 2 --task {} --ntasks "$N"

# Encode: intro frames, then movie frames
for t in "" _4k; do
    rm -rf "$P/seq$t"; mkdir "$P/seq$t"; k=0
    for f in "$P"/frames_intro$t/i*.png "$P"/frames$t/f*.png; do
        ln -s "$f" "$P/seq$t/s$(printf %04d $k).png"; k=$((k + 1))
    done
    ffmpeg -y -framerate 30 -i "$P/seq$t/s%04d.png" -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p \
        "$P/cosmos_going_deep$t.mp4"
done
