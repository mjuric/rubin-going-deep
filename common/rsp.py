"""Minimal client for Rubin images and catalogs on the RSP (data.lsst.cloud), using only requests + astropy.

Auth: an RSP access token (https://data.lsst.cloud/auth/tokens), read from $RSP_TOKEN, $ACCESS_TOKEN or ~/.data.lsst.cloud.token,
sent as "Authorization: Bearer <token>". Services used (all IVOA standard):

  TAP       {BASE}/api/tap            ADQL over dp1, dp2, dp02_dc2_catalogs, and ivoa.ObsCore (the image index)
  SIA v2    {BASE}/api/sia/<release>  image search (release: dp02, dp1, dp2)
  DataLink  {BASE}/api/datalink/links links for one image: '#this' is a signed GCS URL to the whole FITS file
  SODA      {BASE}/api/cutout/sync    server-side cutouts (CIRCLE / POLYGON; CUTOUTDETAIL=Image|MaskedImage|Exposure)

The signed download URL needs no token and expires; resolve it right before downloading.

    from rsp import RSP
    rsp = RSP()
    imgs = rsp.sia("dp2", 150.1, 2.2, 0.01, calib=3)                      # deep/template coadds + difference images
    imgs = imgs[imgs["dataproduct_subtype"] == "lsst.deep_coadd"]
    rsp.download(imgs[0], "coadd.fits")                                   # whole file: image, mask, variance, PSF, ...
    rsp.cutout(imgs[0], "cut.fits", circle=(150.1, 2.2, 0.01))            # just the pixels you need
    t = rsp.tap("SELECT TOP 10 * FROM ivoa.ObsCore WHERE obs_collection = 'LSST.DP2' AND lsst_tract = 9813")
"""
import io
import os

import requests
from astropy.io.votable import parse, parse_single_table

BASE = "https://data.lsst.cloud"


def _token():
    tok = os.environ.get("RSP_TOKEN") or os.environ.get("ACCESS_TOKEN")
    if not tok:
        with open(os.path.expanduser("~/.data.lsst.cloud.token")) as fp:
            tok = fp.read()
    return tok.strip()


class RSP:
    def __init__(self, base=BASE, token=None):
        self.base = base
        self.s = requests.Session()
        self.s.headers["Authorization"] = f"Bearer {token or _token()}"

    def _votable(self, url, **params):
        r = self.s.get(url, params=params, timeout=600)
        r.raise_for_status()
        return parse(io.BytesIO(r.content))

    def tap(self, adql, maxrec=None):
        """Synchronous ADQL query; returns an astropy Table. (Use /api/tap/async for long-running queries.)"""
        data = {"LANG": "ADQL", "QUERY": adql}
        if maxrec is not None:
            data["MAXREC"] = maxrec
        r = self.s.post(f"{self.base}/api/tap/sync", data=data, timeout=3600)
        r.raise_for_status()
        return parse_single_table(io.BytesIO(r.content)).to_table(use_names_over_ids=True)

    def sia(self, release, ra, dec, radius, calib=None, maxrec=1000, **params):
        """SIA v2 search in a circle (deg). calib: 1 raw, 2 visit_image, 3 coadds/difference images.
        Extra params pass through as SIA v2 (BAND is a wavelength in metres, e.g. BAND="6.2e-7" for r; TIME is MJD).
        Results carry lsst_band/tract/patch/visit/detector: filtering on lsst_band client-side is often simplest."""
        p = {"POS": f"CIRCLE {ra} {dec} {radius}", "MAXREC": maxrec, **params}
        if calib is not None:
            p["CALIB"] = calib
        return self._votable(f"{self.base}/api/sia/{release}/query", **p).get_first_table().to_table(use_names_over_ids=True)

    def links(self, row_or_did):
        """DataLink table for one image (an SIA/ObsCore row, or its obs_publisher_did)."""
        did = row_or_did if isinstance(row_or_did, str) else row_or_did["obs_publisher_did"]
        return self._votable(f"{self.base}/api/datalink/links", ID=did).get_first_table().to_table(use_names_over_ids=True)

    def url(self, row_or_did):
        """Fresh signed URL of the whole FITS file."""
        return next(str(l["access_url"]) for l in self.links(row_or_did) if l["semantics"] == "#this")

    def download(self, row_or_did, path, chunk=1 << 22):
        with requests.get(self.url(row_or_did), stream=True, timeout=600) as r:  # signed URL: no auth header
            r.raise_for_status()
            with open(path, "wb") as fp:
                for b in r.iter_content(chunk):
                    fp.write(b)
        return path

    def cutout(self, row_or_did, path, circle=None, polygon=None, detail="Image"):
        """SODA cutout. circle=(ra, dec, r) deg; polygon=[ra1, dec1, ra2, dec2, ...]. detail: Image|MaskedImage|Exposure."""
        did = row_or_did if isinstance(row_or_did, str) else row_or_did["obs_publisher_did"]
        p = {"ID": did, "CUTOUTDETAIL": detail}
        if circle is not None:
            p["CIRCLE"] = " ".join(map(str, circle))
        if polygon is not None:
            p["POLYGON"] = " ".join(map(str, polygon))
        r = self.s.get(f"{self.base}/api/cutout/sync", params=p, timeout=600)
        r.raise_for_status()
        with open(path, "wb") as fp:
            fp.write(r.content)
        return path
