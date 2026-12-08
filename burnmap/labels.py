"""Step 3 - training labels from an official perimeter (NIFC / MTBS).

  1 = burned   : inside the perimeter, away from its edge, and dNBR >= inside_min_dnbr
  0 = unburned : in a ring outside the perimeter, away from its edge
 -1 = ignore   : the edge zone (perimeters are hand-drawn and a few pixels off),
                 unburned islands inside the perimeter, and anything else
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt

from .rio import read_band, write_single


def reference_mask(ref_path, shape, transform, crs) -> np.ndarray:
    ref = gpd.read_file(ref_path)
    if ref.crs is None:
        raise ValueError(f"{ref_path} has no CRS")
    ref = ref.to_crs(crs)
    ref = ref[ref.geometry.notna() & ~ref.geometry.is_empty]
    if ref.empty:
        raise ValueError(f"{ref_path} has no geometries")
    return rasterize(((g, 1) for g in ref.geometry), out_shape=shape, transform=transform,
                     fill=0, dtype="uint8", all_touched=False).astype(bool)


def build(dnbr, inside, valid, pixel_m, lcfg):
    edge_px = lcfg["edge_buffer_m"] / pixel_m
    ring_px = lcfg["outside_ring_m"] / pixel_m
    d_in = distance_transform_edt(inside)        # distance to the outside, for inside pixels
    d_out = distance_transform_edt(~inside)      # distance to the fire, for outside pixels
    lab = np.full(dnbr.shape, -1, "int8")
    lab[inside & (d_in > edge_px) & (dnbr >= lcfg["inside_min_dnbr"])] = 1
    lab[~inside & (d_out > edge_px) & (d_out <= ring_px)] = 0
    lab[~valid] = -1
    return lab


def run(cfg, paths, log=print):
    if not cfg["reference_perimeter"]:
        log("  no reference_perimeter in config -> no labels (fine for map-only fires)")
        return None
    dnbr, transform, crs = read_band(paths["features"] / "features.tif", "dNBR")
    from .rio import read_stack
    feats, _, _, _ = read_stack(paths["features"] / "features.tif")
    valid = np.all(np.isfinite(feats), axis=0)
    inside = reference_mask(cfg["reference_perimeter"], dnbr.shape, transform, crs)
    lab = build(dnbr, inside, valid, abs(transform.a), cfg["labels"])
    write_single(paths["labels"] / "labels.tif", lab, transform, crs, "label",
                 nodata=-1, dtype="int8")
    write_single(paths["labels"] / "reference_mask.tif", inside.astype("uint8"), transform,
                 crs, "reference", nodata=None, dtype="uint8")
    n1, n0 = int((lab == 1).sum()), int((lab == 0).sum())
    log(f"  labels: {n1:,} burned / {n0:,} unburned pixels")
    if n1 < 500 or n0 < 500:
        log("  WARNING: very few labels - check the perimeter overlaps the bbox and dates")
    return n1, n0
