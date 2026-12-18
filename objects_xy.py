"""Patch pixel positions of DP2 Objects (for the inset's detection circles)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from lsst.daf.butler import Butler
P = Path(sys.argv[1])
b = Butler("https://data.lsst.cloud/api/butler/repo/dp2/butler.yaml", collections="dp2")
ti = b.get("skyMap", skymap="lsst_cells_v2")[9813]
wcs, bb = ti.getWcs(), ti[45].getOuterBBox()
o = pd.read_parquet(P / "data" / "objects.parquet")
x, y = wcs.skyToPixelArray(o.coord_ra.to_numpy(), o.coord_dec.to_numpy(), degrees=True)
o["x"], o["y"] = x - bb.getMinX(), y - bb.getMinY()
o.to_parquet(P / "data" / "objects_xy.parquet")
print(len(o), "objects; x range", round(o.x.min()), round(o.x.max()))
