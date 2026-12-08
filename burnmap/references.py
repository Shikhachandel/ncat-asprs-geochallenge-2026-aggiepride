"""Training fires for the machine-learning models (LightGBM, Prithvi fine-tune).

Why these fires: official NIFC WFIGS perimeters exist, size 8k-55k acres (fast download),
and they cover the land cover of BOTH test fires:
  * Utah / Colorado-Plateau shrub, sage, pinyon-juniper, grass, forest  -> like Pine Gulch
  * South-Florida sawgrass / wet prairie prescribed burns                -> like First Point
NONE of the two challenge fires is in this list (no leakage).

Perimeters come from the NIFC "WFIGS Interagency Fire Perimeters" service (2020 onward,
has discovery + containment dates). Checked 6 Dec 2026: every OBJECTID below exists.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

WFIGS = ("https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
         "WFIGS_Interagency_Perimeters/FeatureServer/0/query")

# fire_id, WFIGS name, OBJECTID, state, pre window, post window, note
TRAINING_FIRES = [
    ("pack_creek_2021", "Pack Creek", 14515, "US-UT",
     "2021-05-01/2021-06-08", "2021-07-05/2021-08-15", "La Sal Mtns, PJ + oak + conifer, 8,951 ac"),
    ("bear_2021", "Bear", 14458, "US-UT",
     "2021-05-01/2021-06-07", "2021-07-02/2021-08-10", "Carbon/Duchesne Co, PJ + sage, 12,174 ac"),
    ("flatt_2021", "Flatt", 14305, "US-UT",
     "2021-05-10/2021-06-17", "2021-07-01/2021-08-10", "Iron Co, sage + grass, 14,366 ac"),
    ("knolls_2020", "Knolls", 8627, "US-UT",
     "2020-05-15/2020-06-27", "2020-07-06/2020-08-15", "Saratoga Springs, cheatgrass + sage, 12,584 ac"),
    ("deer_springs_2024", "Deer Springs", 35691, "US-UT",
     "2024-05-25/2024-07-06", "2024-08-02/2024-09-15", "Kane Co, ponderosa + PJ, 11,766 ac"),
    ("tarpon_2023", "Tarpon (BIL)", 21260, "US-FL",
     "2023-01-01/2023-02-08", "2023-02-11/2023-03-15", "Everglades NP sawgrass Rx burn, 52,542 ac"),
    ("windmill_bc_2022", "Windmill B and C (DR311)", 15031, "US-FL",
     "2021-11-20/2022-01-03", "2022-02-24/2022-03-25", "Big Cypress prairie Rx burn, 34,571 ac"),
]

BUFFER_KM = 6.0      # bbox = perimeter + 6 km (labels use a 5 km unburned ring outside)


def _get(params, tries=4):
    import requests
    last = None
    for k in range(tries):
        try:
            r = requests.get(WFIGS, params=params, timeout=120)
            r.raise_for_status()
            js = r.json()
            if "error" in js:
                raise RuntimeError(js["error"])
            return js
        except Exception as e:      # network hiccup -> wait and retry
            last = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"WFIGS query failed after {tries} tries: {last}")


def fetch_perimeter(name, objectid, state, out_path, log=print):
    """Download one official perimeter as GeoJSON (EPSG:4326). Tries the OBJECTID first,
    then the incident name + state (OBJECTIDs can change when NIFC rebuilds the service)."""
    out_path = Path(out_path)
    if out_path.exists() and out_path.stat().st_size > 500:
        return json.load(open(out_path))
    base = {"outFields": "OBJECTID,poly_IncidentName,poly_GISAcres,attr_FireDiscoveryDateTime,"
                         "attr_ContainmentDateTime,attr_POOState",
            "returnGeometry": "true", "outSR": "4326", "f": "geojson"}
    js = _get({**base, "where": f"OBJECTID={int(objectid)}"})
    feats = [f for f in js.get("features", [])
             if (f["properties"].get("poly_IncidentName") or "").lower() == name.lower()]
    if not feats:
        safe = name.replace("'", "''")
        js = _get({**base, "where": f"poly_IncidentName='{safe}' AND attr_POOState='{state}'"})
        feats = sorted(js.get("features", []),
                       key=lambda f: -(f["properties"].get("poly_GISAcres") or 0))[:1]
    if not feats or not feats[0].get("geometry"):
        raise RuntimeError(f"no perimeter found for {name} ({state})")
    gj = {"type": "FeatureCollection", "features": feats[:1]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(gj))
    ac = feats[0]["properties"].get("poly_GISAcres")
    log(f"  {name}: perimeter saved ({ac:,.0f} ac) -> {out_path.name}")
    return gj


def _bounds(gj):
    xs, ys = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for cc in c:
                walk(cc)
    for f in gj["features"]:
        walk(f["geometry"]["coordinates"])
    return min(xs), min(ys), max(xs), max(ys)


def bbox_with_buffer(gj, km=BUFFER_KM):
    x0, y0, x1, y1 = _bounds(gj)
    lat = (y0 + y1) / 2
    dy = km / 111.0
    dx = km / (111.0 * max(math.cos(math.radians(lat)), 0.2))
    return [round(x0 - dx, 4), round(y0 - dy, 4), round(x1 + dx, 4), round(y1 + dy, 4)]


def make_training_configs(ref_dir, cfg_dir, log=print):
    """Fetch every perimeter and write configs/training/<fire>.yaml. Returns config paths.
    A fire whose perimeter cannot be fetched is skipped (the rest still work)."""
    ref_dir, cfg_dir = Path(ref_dir), Path(cfg_dir)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for fid, name, oid, state, pre, post, note in TRAINING_FIRES:
        ref = ref_dir / f"{fid}_perimeter.geojson"
        try:
            gj = fetch_perimeter(name, oid, state, ref, log)
        except Exception as e:
            log(f"  SKIP {fid}: {e}")
            continue
        bbox = bbox_with_buffer(gj)
        p = cfg_dir / f"{fid}.yaml"
        p.write_text(
            f"# TRAINING fire (never a test fire). {note}\n"
            f"# perimeter: NIFC WFIGS OBJECTID {oid}; bbox = perimeter + {BUFFER_KM:g} km\n"
            f"fire_id: {fid}\n"
            f"bbox: [{', '.join(str(v) for v in bbox)}]\n"
            f'pre_dates: "{pre}"\n'
            f'post_dates: "{post}"\n'
            f"max_cloud: 40\n"
            f"use_sar: false          # optical-only training keeps every fire on the same features\n"
            f"use_worldcover: false\n"
            f"reference_perimeter: {ref.as_posix()}\n"
            f"impact_layers: {{}}\nextra_references: {{}}\n")
        out.append(p)
    log(f"  {len(out)} training configs in {cfg_dir}")
    if not out:
        raise RuntimeError("no training perimeter could be downloaded (internet / NIFC down?)")
    return out
