"""Small Python helpers called from the ENVI/IDL pipeline (03_envi_workflows/burn_pipeline_envi.pro).

    python -m burnmap.envi_bridge polygonize <mask.tif> <out_stem> <fire_id> <method> <threshold>

Turns the ENVI perimeter raster (1 = inside, 0 = outside) into a perimeter polygon with the same
attribute table as the Python pipeline: <out_stem>.shp / .gpkg / .geojson.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import rasterio

from .postprocess import polygonize

SIMPLIFY_M = 20


def polygonize_file(mask_tif, out_stem, fire_id, method, threshold):
    with rasterio.open(mask_tif) as s:
        m = np.nan_to_num(s.read(1)).astype("uint8") > 0
        transform, crs = s.transform, s.crs
    gdf = polygonize(m, transform, crs, SIMPLIFY_M)
    gdf["fire_id"] = fire_id
    gdf["method"] = method
    gdf["threshold"] = float(threshold)
    gdf["source"] = "ENVI/IDL"
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gdf.to_file(out_stem.with_suffix(".gpkg"), driver="GPKG")
        gdf.to_file(out_stem.with_suffix(".shp"))
        gdf.to_crs(4326).to_file(out_stem.with_suffix(".geojson"), driver="GeoJSON")
    acres = float(gdf["area_acres"].sum()) if len(gdf) else 0.0
    print(f"POLYGON_OK {acres:.0f} acres -> {out_stem.with_suffix('.shp')}")


def main(argv):
    if len(argv) >= 6 and argv[0] == "polygonize":
        polygonize_file(*argv[1:6])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
