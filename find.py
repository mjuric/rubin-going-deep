"""Find the deep_coadd patch at the centre of COSMOS and count the g/r/i visit images that overlap it."""
import collections
import lsst.geom as geom
from lsst.daf.butler import Butler
b = Butler("https://data.lsst.cloud/api/butler/repo/dp2/butler.yaml", collections="dp2")
sm = b.get("skyMap", skymap="lsst_cells_v2")
c = geom.SpherePoint(150.12, 2.21, geom.degrees)  # COSMOS
ti = sm.findTract(c); pi = ti.findPatch(c)
tract, patch = ti.tract_id, ti.getSequentialPatchIndex(pi)
bb = pi.getOuterBBox(); print("tract", tract, "patch", patch, "bbox", bb, "pixscale", ti.getWcs().getPixelScale().asArcseconds())
for band in "gri":
    refs = b.query_datasets("visit_image", where=f"skymap='lsst_cells_v2' AND tract={tract} AND patch={patch} AND band='{band}'", limit=None)
    v = collections.Counter(r.dataId["visit"] for r in refs)
    print(band, "visit_images:", len(refs), "visits:", len(v))
    dc = b.query_datasets("deep_coadd", where=f"skymap='lsst_cells_v2' AND tract={tract} AND patch={patch} AND band='{band}'")
    print("  deep_coadd:", len(dc))
