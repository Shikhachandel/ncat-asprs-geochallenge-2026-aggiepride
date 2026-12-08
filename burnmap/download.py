"""Step 1 - download cloud-free pre/post composites from Microsoft Planetary Computer.

Sentinel-2 L2A (surface reflectance, already atmospherically corrected), optional
Sentinel-1 RTC radar, optional ESA WorldCover land cover. Everything is loaded onto one
UTM grid so every later step can work pixel-by-pixel.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
# Scene Classification Layer classes kept as "clear":
# 2 = dark area pixels (burn scars often land here, so NEVER drop it), 4 = vegetation,
# 5 = not vegetated (bare / burned), 6 = water (KEPT: wet/flooded marsh burns, e.g. the
# Lake Okeechobee lakebed; permanent water is removed later with NDWI on both dates),
# 7 = unclassified.  Dropped: 0 nodata, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow.
SCL_CLEAR = (2, 4, 5, 6, 7)
PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"


# ----------------------------------------------------------------------------- search
def _catalog():
    import planetary_computer
    import pystac_client
    return pystac_client.Client.open(PC_STAC, modifier=planetary_computer.sign_inplace)


def _date_key(item):
    return item.datetime.date().isoformat()


def search_s2(bbox, dates, max_cloud, max_dates):
    """Return the items of the `max_dates` least-cloudy acquisition DATES (all tiles of a date
    are kept together, so a fire spanning two MGRS tiles is fully covered)."""
    items = list(_catalog().search(
        collections=["sentinel-2-l2a"], bbox=bbox, datetime=dates,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    ).items())
    if not items:
        raise RuntimeError(f"No Sentinel-2 scenes for {dates} with cloud < {max_cloud}%. "
                           "Widen the date window or raise max_cloud.")
    by_date = defaultdict(list)
    for it in items:
        by_date[_date_key(it)].append(it)
    ranked = sorted(by_date, key=lambda d: np.mean([i.properties.get("eo:cloud_cover", 100)
                                                     for i in by_date[d]]))
    keep = ranked[:max_dates]
    return [it for d in keep for it in by_date[d]]


def search_s1(bbox, dates):
    return list(_catalog().search(collections=["sentinel-1-rtc"], bbox=bbox,
                                  datetime=dates).items())


def search_worldcover(bbox):
    items = list(_catalog().search(collections=["esa-worldcover"], bbox=bbox).items())
    if not items:
        return []

    def year(it):  # WorldCover has 2020 and 2021 versions; keep the newest
        return str(it.properties.get("start_datetime") or it.datetime)[:4]
    newest = max(year(i) for i in items)
    return [i for i in items if year(i) == newest]


# ----------------------------------------------------------------------------- load
def _offset_for(item) -> float:
    """Processing baseline >= 04.00 (from Jan 2022) adds +1000 to every DN.
    Without removing it, NBR/dNBR are biased whenever pre and post straddle 2022."""
    pb = str(item.properties.get("s2:processing_baseline", "00.00"))
    try:
        return 1000.0 if float(pb) >= 4.0 else 0.0
    except ValueError:
        return 0.0


def load_s2_composite(items, bbox=None, crs=None, resolution=None, geobox=None):
    """Median, cloud-masked reflectance composite.
    Returns (dict band -> 2-D float32 reflectance 0..1, clear-date count, geobox, dates)."""
    import odc.stac  # noqa: F401  (registers .odc accessor)

    kw = dict(bands=S2_BANDS + ["SCL"], groupby="solar_day",
              resampling={"SCL": "nearest", "*": "bilinear"})
    if geobox is not None:
        kw["geobox"] = geobox
    else:
        kw.update(bbox=bbox, crs=crs, resolution=resolution)
    ds = odc.stac.load(items, **kw)
    gbox = ds.odc.geobox

    # one offset per acquisition date (all tiles of a date share the baseline in practice)
    offsets = {}
    for it in items:
        offsets[_date_key(it)] = max(offsets.get(_date_key(it), 0.0), _offset_for(it))
    dates = [str(np.datetime_as_string(t, unit="D")) for t in ds.time.values]
    off = np.array([offsets.get(d, 0.0) for d in dates], dtype="float32")[:, None, None]

    scl = ds["SCL"].values
    clear = np.isin(scl, SCL_CLEAR)
    out = {}
    for b in S2_BANDS:
        dn = ds[b].values.astype("float32")
        refl = (dn - off) / 10000.0
        refl[(dn == 0) | ~clear] = np.nan
        refl = np.clip(refl, 0, 1.5)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                out[b] = np.nanmedian(refl, axis=0).astype("float32")
    n_clear = clear.sum(axis=0).astype("uint8")
    return out, n_clear, gbox, dates


def _pick_orbit(pre_items, post_items):
    """Use one relative orbit for both dates - mixing orbits changes look angle and adds
    fake 'change' in radar backscatter."""
    def orbits(items):
        c = defaultdict(int)
        for it in items:
            c[it.properties.get("sat:relative_orbit")] += 1
        return c
    a, b = orbits(pre_items), orbits(post_items)
    common = [o for o in a if o in b and o is not None]
    if not common:
        return None
    return max(common, key=lambda o: a[o] + b[o])


def load_s1_median_db(items, geobox):
    import odc.stac  # noqa: F401
    ds = odc.stac.load(items, bands=["vv", "vh"], geobox=geobox, groupby="solar_day",
                       resampling="bilinear")
    out = {}
    for b in ("vv", "vh"):
        lin = ds[b].values.astype("float32")
        lin[(lin <= 0) | ~np.isfinite(lin)] = np.nan
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(lin, axis=0)
        out[b] = (10 * np.log10(med)).astype("float32")
    return out


def load_worldcover(items, geobox):
    import odc.stac  # noqa: F401
    ds = odc.stac.load(items, bands=["map"], geobox=geobox, resampling="nearest")
    return ds["map"].values.max(axis=0).astype("uint8")


# ----------------------------------------------------------------------------- step
def run(cfg, paths, log=print):
    from .config import utm_epsg
    from .rio import write_stack, write_single

    crs = cfg["crs"] if cfg["crs"] != "auto" else f"EPSG:{utm_epsg(cfg['bbox'])}"
    log(f"  grid: {crs} at {cfg['resolution']} m")

    pre_items = search_s2(cfg["bbox"], cfg["pre_dates"], cfg["max_cloud"], cfg["max_dates"])
    log(f"  pre-fire : {len(pre_items)} S2 items")
    pre, pre_n, gbox, pre_dates = load_s2_composite(pre_items, bbox=cfg["bbox"], crs=crs,
                                                    resolution=cfg["resolution"])
    post_items = search_s2(cfg["bbox"], cfg["post_dates"], cfg["max_cloud"], cfg["max_dates"])
    log(f"  post-fire: {len(post_items)} S2 items")
    post, post_n, _, post_dates = load_s2_composite(post_items, geobox=gbox)

    transform = gbox.affine
    crs_out = f"EPSG:{gbox.crs.epsg}" if gbox.crs.epsg else gbox.crs.to_wkt()
    write_stack(paths["raw"] / "s2_pre.tif", [pre[b] for b in S2_BANDS], S2_BANDS,
                transform, crs_out)
    write_stack(paths["raw"] / "s2_post.tif", [post[b] for b in S2_BANDS], S2_BANDS,
                transform, crs_out)
    write_stack(paths["raw"] / "clear_count.tif", [pre_n, post_n], ["pre", "post"],
                transform, crs_out, nodata=None, dtype="uint8")
    meta = {"crs": crs_out, "shape": list(gbox.shape), "pre_dates": pre_dates,
            "post_dates": post_dates, "pre_items": [i.id for i in pre_items],
            "post_items": [i.id for i in post_items], "sar": None, "worldcover": False}

    if cfg["use_sar"]:
        # some scenes (e.g. over Florida) are single-pol VV or HH - keep only VV+VH scenes
        dual = lambda items: [i for i in items if {"vv", "vh"} <= set(i.assets)]  # noqa: E731
        s1_pre = dual(search_s1(cfg["bbox"], cfg["pre_dates"]))
        s1_post = dual(search_s1(cfg["bbox"], cfg["post_dates"]))
        orbit = _pick_orbit(s1_pre, s1_post)
        if orbit is None:
            log("  SAR: no relative orbit covers both windows -> skipped")
        else:
            s1_pre = [i for i in s1_pre if i.properties.get("sat:relative_orbit") == orbit]
            s1_post = [i for i in s1_post if i.properties.get("sat:relative_orbit") == orbit]
            log(f"  SAR: orbit {orbit}, {len(s1_pre)} pre / {len(s1_post)} post items")
            try:
                a, b = load_s1_median_db(s1_pre, gbox), load_s1_median_db(s1_post, gbox)
            except Exception as e:  # radar is optional: never let it stop the run
                log(f"  SAR failed ({type(e).__name__}: {e}) -> optical only")
                a = b = None
        if orbit is not None and a is not None:
            write_stack(paths["raw"] / "s1_pre.tif", [a["vv"], a["vh"]], ["vv_db", "vh_db"],
                        transform, crs_out)
            write_stack(paths["raw"] / "s1_post.tif", [b["vv"], b["vh"]], ["vv_db", "vh_db"],
                        transform, crs_out)
            meta["sar"] = {"orbit": orbit, "pre": [i.id for i in s1_pre],
                           "post": [i.id for i in s1_post]}

    if cfg["use_worldcover"]:
        wc_items = search_worldcover(cfg["bbox"])
        if wc_items:
            wc = load_worldcover(wc_items, gbox)
            write_single(paths["raw"] / "worldcover.tif", wc, transform, crs_out,
                         "worldcover", nodata=0, dtype="uint8")
            meta["worldcover"] = True
            log("  WorldCover: saved")

    json.dump(meta, open(paths["raw"] / "download_meta.json", "w"), indent=2)
    return meta
