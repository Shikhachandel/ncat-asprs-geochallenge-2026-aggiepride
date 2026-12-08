"""Checks the Sentinel-2 loader (offset fix + cloud mask + median) on local fake STAC items,
so the download step is tested without internet. Run: python tests/test_download_offline.py"""
import sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pystac
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from burnmap.download import S2_BANDS, load_s2_composite  # noqa: E402

N, RES, X0, Y0, EPSG = 50, 20.0, 600000.0, 4400000.0, 32610
tr = from_origin(X0, Y0, RES, RES)
from rasterio.warp import transform_bounds  # noqa: E402
BB = list(transform_bounds(f"EPSG:{EPSG}", "EPSG:4326", X0, Y0 - N * RES, X0 + N * RES, Y0))
tmp = Path(tempfile.mkdtemp())


def tif(path, arr):
    with rasterio.open(path, "w", driver="GTiff", height=N, width=N, count=1, dtype="uint16",
                       crs=f"EPSG:{EPSG}", transform=tr, nodata=0) as d:
        d.write(arr.astype("uint16"), 1)


def item(day, baseline, true_refl, scl_val, cloud_box):
    off = 1000 if baseline >= 4 else 0
    assets = {}
    for b in S2_BANDS:
        p = tmp / f"{day}_{b}.tif"; tif(p, np.full((N, N), true_refl * 10000 + off))
        assets[b] = p
    scl = np.full((N, N), scl_val); scl[cloud_box] = 9
    p = tmp / f"{day}_SCL.tif"; tif(p, scl); assets["SCL"] = p
    geom = {"type": "Polygon", "coordinates": [[[BB[0], BB[1]], [BB[2], BB[1]], [BB[2], BB[3]],
                                                 [BB[0], BB[3]], [BB[0], BB[1]]]]}
    it = pystac.Item(id=day, geometry=geom, bbox=BB,
                     datetime=datetime.fromisoformat(day).replace(hour=18, tzinfo=timezone.utc),
                     properties={"s2:processing_baseline": f"{baseline:05.2f}",
                                 "proj:epsg": EPSG, "proj:shape": [N, N],
                                 "proj:transform": list(tr)[:6]},
                     stac_extensions=["https://stac-extensions.github.io/projection/v1.1.0/schema.json"])
    for k, p in assets.items():
        it.add_asset(k, pystac.Asset(href=str(p), media_type="image/tiff; application=geotiff"))
    return it


# day 1: old baseline, refl 0.20, cloud in top-left; day 2: new baseline (+1000 DN), refl 0.20,
# cloud bottom-right; day 3: dark burn-scar class (SCL=2) must be KEPT, refl 0.20
items = [item("2021-12-20", 3.0, 0.20, 4, np.s_[:10, :10]),
         item("2022-02-10", 5.09, 0.20, 4, np.s_[40:, 40:]),
         item("2022-03-01", 5.09, 0.20, 2, np.s_[0:0, 0:0])]
# shrink 1 pixel so the bbox grid sits inside the data
d = 0.0003
bbox = [BB[0] + d, BB[1] + d, BB[2] - d, BB[3] - d]
from odc.geo.geobox import GeoBox  # noqa: E402
gb = GeoBox((N, N), tr, f"EPSG:{EPSG}")
out, n_clear, gbox, dates = load_s2_composite(items, geobox=gb)
v = out["B08"]
assert np.allclose(np.nanmedian(v), 0.20, atol=1e-3), np.nanmedian(v)   # offset removed
assert n_clear.max() == 3 and n_clear.min() == 2, (n_clear.min(), n_clear.max())
assert np.isfinite(v).all()
print("dates:", dates, "| median B08:", round(float(np.nanmedian(v)), 4),
      "| clear count min/max:", n_clear.min(), n_clear.max())
print("OK: offset fixed, clouds masked, SCL=2 kept")

# same items, but let odc-stac build the grid from bbox + crs + resolution (the real first call)
out2, n2, gbox2, _ = load_s2_composite(items, bbox=bbox, crs=f"EPSG:{EPSG}", resolution=RES)
assert np.allclose(np.nanmedian(out2["B08"]), 0.20, atol=1e-3)
print("OK: bbox/crs/resolution path, grid", gbox2.shape, gbox2.crs.epsg)

# ---- Sentinel-1 RTC (linear gamma0 float) + orbit pick + WorldCover
from burnmap.download import _pick_orbit, load_s1_median_db, load_worldcover  # noqa: E402


def ftif(path, arr, dtype):
    with rasterio.open(path, "w", driver="GTiff", height=N, width=N, count=1, dtype=dtype,
                       crs=f"EPSG:{EPSG}", transform=tr) as d:
        d.write(arr.astype(dtype), 1)


def s1(day, orbit, vv):
    it = item(day, 5.0, 0.2, 4, np.s_[0:0, 0:0])
    it.properties["sat:relative_orbit"] = orbit
    it.assets.clear()
    for b, val in (("vv", vv), ("vh", vv / 5)):
        p = tmp / f"s1_{day}_{b}.tif"; ftif(p, np.full((N, N), val), "float32")
        it.add_asset(b, pystac.Asset(href=str(p), media_type="image/tiff"))
    return it


pre1 = [s1("2024-06-01", 35, 0.1), s1("2024-06-13", 137, 0.5)]
post1 = [s1("2024-10-01", 35, 0.01)]
o = _pick_orbit(pre1, post1)
assert o == 35, o
a = load_s1_median_db([i for i in pre1 if i.properties["sat:relative_orbit"] == o], gb)
assert np.allclose(a["vv"], -10, atol=1e-3), np.nanmean(a["vv"])
wc_it = item("2021-01-01", 0, 0, 4, np.s_[0:0, 0:0]); wc_it.assets.clear()
p = tmp / "wc.tif"; ftif(p, np.full((N, N), 40), "uint8")
wc_it.add_asset("map", pystac.Asset(href=str(p), media_type="image/tiff"))
wc = load_worldcover([wc_it], gb)
assert (wc == 40).all()
print("OK: SAR orbit pick + dB conversion, WorldCover load")
