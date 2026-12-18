"""Catalog inputs for the counters and the zoom, from the RSP TAP service: DP2 Objects in the patch, and visit
exposure times. Writes <dir>/data/objects.parquet and <dir>/data/visit.parquet.
Usage: python fetch_data.py <dir> [tract] [patch]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "common"))
from rsp import RSP  # noqa: E402

D = Path(sys.argv[1]) / "data"
TRACT = int(sys.argv[2]) if len(sys.argv) > 2 else 9813
PATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 45
D.mkdir(parents=True, exist_ok=True)
rsp = RSP()

o = rsp.tap(f"""SELECT objectId, coord_ra, coord_dec, refExtendedness, g_psfFlux, g_psfFluxErr, r_psfFlux, r_psfFluxErr,
                i_psfFlux, i_psfFluxErr FROM dp2.Object WHERE tract={TRACT} AND patch={PATCH}""")
o.to_pandas().to_parquet(D / "objects.parquet")
v = rsp.tap("SELECT visit, band, expTime, expMidptMJD FROM dp2.Visit")
v.to_pandas().to_parquet(D / "visit.parquet")
print(len(o), "objects,", len(v), "visits")
