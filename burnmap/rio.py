"""Small raster read/write helpers (all outputs are float32/uint8 GeoTIFFs on one grid)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine


def write_stack(path, arrays, names, transform: Affine, crs, nodata=np.nan, dtype="float32"):
    """arrays: list of 2-D arrays (same shape). Band names stored as descriptions + sidecar json."""
    path = Path(path)
    data = np.stack([np.asarray(a, dtype=dtype) for a in arrays])
    profile = dict(
        driver="GTiff", height=data.shape[1], width=data.shape[2], count=data.shape[0],
        dtype=dtype, crs=crs, transform=transform, compress="deflate", tiled=True,
        blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER",
    )
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
        for i, n in enumerate(names, start=1):
            dst.set_band_description(i, n)
    with open(path.with_suffix(".bands.json"), "w") as f:
        json.dump(list(names), f)


def read_stack(path):
    """Returns (data[band, y, x], names, transform, crs)."""
    path = Path(path)
    with rasterio.open(path) as src:
        data = src.read()
        transform, crs = src.transform, src.crs
        names = list(src.descriptions)
    side = path.with_suffix(".bands.json")
    if side.exists():
        names = json.load(open(side))
    return data, names, transform, crs


def read_band(path, name):
    data, names, transform, crs = read_stack(path)
    return data[names.index(name)], transform, crs


def write_single(path, array, transform, crs, name, nodata=None, dtype=None):
    dtype = dtype or str(np.asarray(array).dtype)
    write_stack(path, [array], [name], transform, crs, nodata=nodata, dtype=dtype)


def pixel_area_ha(transform: Affine) -> float:
    return abs(transform.a * transform.e) / 10_000.0
