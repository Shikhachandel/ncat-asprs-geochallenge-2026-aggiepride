"""Create fake fires so the whole pipeline can be tested offline (no Planetary Computer).

python tests/make_synthetic.py   -> writes outputs/synth_*/01_raw/*.tif, data/synth_*.gpkg,
                                    configs/synth_*.yaml
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from burnmap.config import fire_paths, load_config  # noqa: E402
from burnmap.rio import write_stack, write_single  # noqa: E402

CRS = "EPSG:32610"
N, RES = 400, 20.0
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
VEG = dict(B02=0.03, B03=0.05, B04=0.04, B05=0.09, B06=0.22, B07=0.27, B08=0.30, B8A=0.31,
           B11=0.18, B12=0.09)
BURN = dict(B02=0.05, B03=0.06, B04=0.07, B05=0.08, B06=0.10, B07=0.11, B08=0.12, B8A=0.13,
            B11=0.20, B12=0.19)
FIELD = dict(B02=0.08, B03=0.10, B04=0.12, B05=0.15, B06=0.19, B07=0.21, B08=0.22, B8A=0.23,
             B11=0.28, B12=0.20)
WATER = dict(B02=0.05, B03=0.06, B04=0.04, B05=0.03, B06=0.02, B07=0.02, B08=0.02, B8A=0.02,
             B11=0.01, B12=0.005)


def make(fire_id, seed, cx, cy, a, b):
    rng = np.random.default_rng(seed)
    x0, y0 = 500_000 + seed * 20_000, 4_400_000
    tr = from_origin(x0, y0, RES, RES)
    yy, xx = np.mgrid[0:N, 0:N]
    ell = ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2
    burned = ell <= 1
    island = ((xx - cx - a * 0.3) ** 2 + (yy - cy) ** 2) <= (a * 0.15) ** 2
    burned &= ~island
    field = (xx > 20) & (xx < 60) & (yy > 320) & (yy < 370)   # harvested field: non-fire change
    lake = (xx > 340) & (yy > 300)                               # permanent water, both dates

    pre, post = [], []
    for band in BANDS:
        noise = lambda: rng.normal(0, 0.012, (N, N))   # noqa: E731
        p = np.full((N, N), VEG[band]) + noise()
        q = np.full((N, N), VEG[band]) + noise() + 0.005          # small seasonal shift
        q[burned] = BURN[band] + rng.normal(0, 0.02, burned.sum())
        q[field] = FIELD[band] + rng.normal(0, 0.01, field.sum())
        p[lake] = WATER[band]; q[lake] = WATER[band]
        pre.append(np.clip(p, 0.001, 1).astype("float32"))
        post.append(np.clip(q, 0.001, 1).astype("float32"))
    # cloud/smoke hole in the post image: one corner clear, one over the burn edge
    cloud = (((xx - 350) ** 2 + (yy - 40) ** 2) <= 25 ** 2) | \
            (((xx - (cx - a)) ** 2 + (yy - cy) ** 2) <= 30 ** 2)
    for q in post:
        q[cloud] = np.nan

    cfg_path = ROOT / "configs" / f"{fire_id}.yaml"
    cfg_path.write_text(
        f"fire_id: {fire_id}\n"
        f"bbox: [-123.0, 39.0, -122.9, 39.1]   # unused offline\n"
        f'pre_dates: "2024-06-01/2024-06-30"\npost_dates: "2024-09-01/2024-09-30"\n'
        f"use_sar: true\nuse_worldcover: true\n"
        f"reference_perimeter: data/{fire_id}_ref.gpkg\n"
        f"impact_layers:\n  roads: data/{fire_id}_roads.gpkg\n"
        f"postprocess: {{min_patch_ha: 2, max_hole_ha: 5}}\n")
    raw = fire_paths(load_config(cfg_path))["raw"]
    write_stack(raw / "s2_pre.tif", pre, BANDS, tr, CRS)
    write_stack(raw / "s2_post.tif", post, BANDS, tr, CRS)

    vv_pre = rng.normal(-8, 1, (N, N)); vh_pre = rng.normal(-14, 1, (N, N))
    vv_post = vv_pre + rng.normal(0, 0.7, (N, N)); vh_post = vh_pre + rng.normal(0, 0.7, (N, N))
    vh_post[burned] -= 2.5
    write_stack(raw / "s1_pre.tif", [vv_pre, vh_pre], ["vv_db", "vh_db"], tr, CRS)
    write_stack(raw / "s1_post.tif", [vv_post, vh_post], ["vv_db", "vh_db"], tr, CRS)

    wc = np.full((N, N), 10, "uint8"); wc[:, :120] = 40; wc[300:, 250:] = 50; wc[:, 380:] = 30
    write_single(raw / "worldcover.tif", wc, tr, CRS, "worldcover", nodata=0, dtype="uint8")

    # reference perimeter = outer ellipse (official perimeters ignore islands)
    cxm, cym = x0 + (cx + 0.5) * RES, y0 - (cy + 0.5) * RES
    from shapely import affinity
    poly = affinity.scale(Point(cxm, cym).buffer(1, 128), a * RES, b * RES)
    ref = gpd.GeoDataFrame({"name": [fire_id]}, geometry=[poly], crs=CRS)
    (ROOT / "data").mkdir(exist_ok=True)
    ref.to_crs(4326).to_file(ROOT / "data" / f"{fire_id}_ref.gpkg", driver="GPKG")
    roads = gpd.GeoDataFrame({"id": [1, 2]}, geometry=[
        LineString([(x0, cym), (x0 + N * RES, cym)]),
        LineString([(x0 + 10, y0 - 10), (x0 + 200, y0 - 300)])], crs=CRS)
    roads.to_crs(4269).to_file(ROOT / "data" / f"{fire_id}_roads.gpkg", driver="GPKG")

    true_acres = burned.sum() * RES * RES / 4046.856
    print(f"{fire_id}: true burned = {true_acres:,.0f} acres")


if __name__ == "__main__":
    make("synth_a", 1, 200, 200, 120, 80)
    make("synth_b", 2, 180, 220, 90, 110)
    make("synth_c", 3, 210, 190, 140, 70)
