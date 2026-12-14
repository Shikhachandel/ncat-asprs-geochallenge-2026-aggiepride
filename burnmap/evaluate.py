"""Step 6 - accuracy against the official perimeter, and Step 7 - impact tables."""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from .labels import reference_mask
from .rio import pixel_area_ha, read_stack

WORLDCOVER = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland",
              50: "Built-up", 60: "Bare / sparse", 70: "Snow / ice", 80: "Water",
              90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss / lichen"}


def _reference_raster(path, shape, transform, crs):
    """Vector perimeter (gpkg/shp/geojson) or raster product (tif: >0 = burned) on our grid."""
    from pathlib import Path
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        import rasterio
        from rasterio.warp import Resampling, reproject
        out = np.zeros(shape, "float32")
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), out, dst_transform=transform, dst_crs=crs,
                      resampling=Resampling.nearest)
        return out > 0, float((out > 0).sum() * pixel_area_ha(transform) * 2.47105)
    g = gpd.read_file(path).to_crs(crs)
    return reference_mask(path, shape, transform, crs), float(g.geometry.area.sum() / 4046.8564224)


def boundary_f1(burned, ref, tol_px=2):
    """Boundary F1: share of our perimeter edge within tol_px pixels of the official edge
    (precision) and of the official edge within tol_px of ours (recall). 2 px = 40 m at 20 m.
    IoU rewards big interiors; boundary F1 checks the line itself."""
    from scipy import ndimage
    def edge(m):
        m = m.astype(bool)
        return m & ~ndimage.binary_erosion(m, border_value=0)
    eb, er = edge(burned), edge(ref)
    if not eb.any() or not er.any():
        return 0.0
    db = ndimage.distance_transform_edt(~eb)      # distance to our edge
    dr = ndimage.distance_transform_edt(~er)      # distance to the official edge
    p = float((dr[eb] <= tol_px).mean()); r = float((db[er] <= tol_px).mean())
    return 2 * p * r / max(p + r, 1e-9)


def score(burned, valid, ref, ref_acres, map_acres, px_ha):
    b, r = burned[valid], ref[valid]
    tp = int((b & r).sum()); fp = int((b & ~r).sum()); fn = int((~b & r).sum())
    tn = int((~b & ~r).sum())
    n = tp + fp + fn + tn
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    po = (tp + tn) / max(n, 1)
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / max(n * n, 1)
    return {"iou": tp / max(tp + fp + fn, 1), "f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "precision": prec, "recall": rec, "kappa": (po - pe) / max(1 - pe, 1e-9),
            "omission_acres": fn * px_ha * 2.47105, "commission_acres": fp * px_ha * 2.47105,
            "mapped_acres": map_acres, "reference_acres": ref_acres,
            "area_difference_pct": 100 * (map_acres - ref_acres) / max(ref_acres, 1e-9),
            "valid_pct": float(valid.mean() * 100),
            "boundary_f1": boundary_f1(burned & valid, ref & valid)}


def validate(cfg, paths, burned, valid, perim_gdf, method="main", log=print):
    """Scores one method against the official perimeter and any extra_references.
    Rows are appended to 06_validation/<fire>_comparison.csv (one row per method x reference)."""
    refs = {}
    if cfg["reference_perimeter"]:
        refs["official"] = cfg["reference_perimeter"]
    refs.update({k: v for k, v in cfg["extra_references"].items()})
    if not refs:
        log("  no reference perimeter -> validation skipped")
        return None
    _, _, transform, crs = read_stack(paths["features"] / "severity.tif")
    px_ha = pixel_area_ha(transform)
    map_acres = float(perim_gdf["area_acres"].sum()) if len(perim_gdf) else 0.0
    out, rows = {}, []
    for name, path in refs.items():
        if not path.exists():
            log(f"  reference '{name}' not found: {path}")
            continue
        ref, ref_acres = _reference_raster(path, burned.shape, transform, crs)
        m = score(burned, valid, ref, ref_acres, map_acres, px_ha)
        out[name] = m
        rows.append({"fire_id": cfg["fire_id"], "method": method, "reference": name, **m})
        log(f"  {method:<8} vs {name:<9} IoU={m['iou']:.3f} F1={m['f1']:.3f} "
            f"omission={m['omission_acres']:,.0f} ac commission={m['commission_acres']:,.0f} ac "
            f"area diff={m['area_difference_pct']:+.1f}%")
    csv = paths["validation"] / f"{cfg['fire_id']}_comparison.csv"
    df = pd.DataFrame(rows)
    if csv.exists():
        old = pd.read_csv(csv)
        df = pd.concat([old[old["method"] != method], df], ignore_index=True)
    df.to_csv(csv, index=False)
    return out


NOTE = ("Official perimeters are hand-drawn and include unburned islands, so IoU < 1 even for "
        "a perfect burn map. Compare methods against each other, not against 1.0.")


def impact(cfg, paths, burned, perim_gdf, log=print):
    out = {}
    wc_path = paths["raw"] / "worldcover.tif"
    if wc_path.exists():
        wc, _, transform, _ = read_stack(wc_path)
        wc = wc[0]
        px_ac = pixel_area_ha(transform) * 2.47105
        rows = []
        for code, name in WORLDCOVER.items():
            ac = float(((wc == code) & burned).sum() * px_ac)
            if ac > 0:
                rows.append({"land_cover": name, "code": code, "burned_acres": ac})
        df = pd.DataFrame(rows).sort_values("burned_acres", ascending=False) if rows else \
            pd.DataFrame(columns=["land_cover", "code", "burned_acres"])
        df.to_csv(paths["impact"] / f"{cfg['fire_id']}_landcover_acres.csv", index=False)
        out["landcover"] = df.to_dict("records")
        for r in rows:
            if r["code"] in (40, 50):
                log(f"  {r['land_cover']}: {r['burned_acres']:,.0f} acres burned")

    if len(perim_gdf):
        poly = perim_gdf.geometry.iloc[0]
        rows = []
        for name, path in cfg["impact_layers"].items():
            if not path.exists():
                log(f"  impact layer '{name}' not found: {path}")
                continue
            g = _read_clipped(path, perim_gdf)
            if g.crs is None:
                log(f"  impact layer '{name}' has no CRS - skipped")
                continue
            g = g.to_crs(perim_gdf.crs)
            hit = g[g.intersects(poly)]
            geom_type = hit.geom_type.iloc[0] if len(hit) else ""
            row = {"layer": name, "features_inside": int(len(hit))}
            if "Line" in geom_type:
                row["length_km_inside"] = float(hit.intersection(poly).length.sum() / 1000)
            elif "Polygon" in geom_type:
                row["area_acres_inside"] = float(hit.intersection(poly).area.sum() / 4046.8564224)
            rows.append(row)
            log(f"  {name}: {row['features_inside']:,} features inside the perimeter")
        if rows:
            pd.DataFrame(rows).to_csv(paths["impact"] / f"{cfg['fire_id']}_assets.csv",
                                      index=False)
            out["assets"] = rows
    json.dump(out, open(paths["impact"] / f"{cfg['fire_id']}_impact.json", "w"), indent=2)
    return out


def _read_clipped(path, perim_gdf):
    """Read only features near the fire - national roads/buildings files are huge.
    The bbox must be in the layer's own CRS, so look that up first."""
    if str(path).lower().endswith(".parquet"):
        g = gpd.read_parquet(path)
        return g.cx[slice(*_bounds(perim_gdf, g.crs)[0::2]), slice(*_bounds(perim_gdf, g.crs)[1::2])] \
            if g.crs is not None else g
    import pyogrio
    lcrs = pyogrio.read_info(path).get("crs")
    bb = tuple(_bounds(perim_gdf, lcrs)) if lcrs else None
    return gpd.read_file(path, bbox=bb)


def _bounds(gdf, crs):
    return gdf.to_crs(crs).total_bounds
