#!/bin/bash
# Inputs for the intro (intro.py): the DSS2 (Palomar) sky from CDS hips2fits and the full Moon from NASA SVS.
# (The logo and its font live in ../common.)
set -euo pipefail
D=${1:?project dir}
mkdir -p "$D/intro/hips" "$D/intro/moon"
# 1.5 deg x 0.84 deg at 0.7"/px, centred 0.45 Moon diameters east of patch 45 (RA 150.1645, Dec 2.1481)
curl -sS -o "$D/intro/hips/big_dss2.png" "https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=CDS%2FP%2FDSS2%2Fcolor&width=7680&height=4320&fov=1.5&projection=TAN&coordsys=icrs&rotation_angle=0&ra=150.39717778226685&dec=2.1480972&format=png"
# full Moon, 2025-01-13 22h UT (NASA SVS 5415, Moon Phase and Libration 2025)
curl -sSL -o "$D/intro/moon/moon.0311.jpg" "https://svs.gsfc.nasa.gov/vis/a000000/a005400/a005415/frames/730x730_1x1_30p/moon.0311.jpg"
