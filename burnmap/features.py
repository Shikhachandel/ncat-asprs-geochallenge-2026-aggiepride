"""Step 2 - spectral indices, change features, permanent-water mask, automatic dNBR threshold.

Optical (Sentinel-2)
  NBR   = (NIR - SWIR2)/(NIR + SWIR2)            healthy plants high, burned ground low
  dNBR  = NBR_pre - NBR_post                       main burn signal (USGS / MTBS standard)
  RdNBR, RBR                                       dNBR scaled by pre-fire NBR (sparse grass/shrub)
  NBR2  = (SWIR1 - SWIR2)/(SWIR1 + SWIR2)          char + dryness, separates burn from water
  BAIS2 = (1 - sqrt(B06*B07*B8A/B04)) * ((B12-B8A)/sqrt(B12+B8A) + 1)
                                                   red-edge burn index made for Sentinel-2
  MIRBI = 10*SWIR2 - 9.8*SWIR1 + 2                 burn scar vs dark soil
Radar (Sentinel-1, works through smoke/cloud)
  dVV, dVH (dB), dRatio, dRVI                      loss of canopy volume scattering
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from .rio import read_stack, write_single, write_stack

SAR_FEATURES = ("VV_post", "VH_post", "dVV", "dVH", "dRatio", "dRVI")


def _nd(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((a - b) / (a + b)).astype("float32")


def _bais2(d):
    with np.errstate(divide="ignore", invalid="ignore"):
        a = 1 - np.sqrt(np.clip(d["B06"] * d["B07"] * d["B8A"] / d["B04"], 0, None))
        b = (d["B12"] - d["B8A"]) / np.sqrt(np.clip(d["B12"] + d["B8A"], 1e-6, None)) + 1
    return np.clip(a * b, -10, 10).astype("float32")


def _mirbi(d):
    return (10 * d["B12"] - 9.8 * d["B11"] + 2).astype("float32")


def _rvi(s1):
    vv, vh = 10 ** (s1["vv_db"] / 10), 10 ** (s1["vh_db"] / 10)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (4 * vh / (vv + vh)).astype("float32")


def water_mask(pre, post, thr):
    """Permanent water = MNDWI (green vs SWIR1) above thr on BOTH dates.
    MNDWI, not NDWI: on turbid Lake Okeechobee NDWI is about 0 (fails) while MNDWI is about
    +0.7 for water and -0.6 for land. A dry lakebed that burned is water on neither date,
    so it is kept."""
    m_pre, m_post = _nd(pre["B03"], pre["B11"]), _nd(post["B03"], post["B11"])
    return (m_pre > thr) & (m_post > thr)


def dnbr_offset(dnbr):
    """Median dNBR of the scene = change that is NOT fire (season, sun angle, phenology).
    MTBS subtracts this 'dNBR offset' before thresholding; most of the box is unburned."""
    v = dnbr[np.isfinite(dnbr)]
    return float(np.median(v)) if v.size else 0.0


def compute(pre: dict, post: dict, s1_pre=None, s1_post=None):
    """pre/post: dict band -> reflectance array. Returns (list of arrays, list of names)."""
    nbr_pre, nbr_post = _nd(pre["B08"], pre["B12"]), _nd(post["B08"], post["B12"])
    ndvi_pre, ndvi_post = _nd(pre["B08"], pre["B04"]), _nd(post["B08"], post["B04"])
    nbr2_pre, nbr2_post = _nd(pre["B11"], pre["B12"]), _nd(post["B11"], post["B12"])
    dnbr = nbr_pre - nbr_post
    with np.errstate(divide="ignore", invalid="ignore"):
        rdnbr = dnbr / np.sqrt(np.maximum(np.abs(nbr_pre), 0.001))
        rbr = dnbr / (nbr_pre + 1.001)
    feats = {
        "dNBR": dnbr,
        "RdNBR": np.clip(rdnbr, -5, 5),
        "RBR": rbr,
        "dNDVI": ndvi_pre - ndvi_post,
        "dNBR2": nbr2_pre - nbr2_post,
        "BAIS2_post": _bais2(post),
        "dBAIS2": _bais2(post) - _bais2(pre),
        "MIRBI_post": _mirbi(post),
        "dMIRBI": _mirbi(post) - _mirbi(pre),
        "NBR_pre": nbr_pre,
        "NBR_post": nbr_post,
        "NDVI_pre": ndvi_pre,
        "NDVI_post": ndvi_post,
        "NBR2_post": nbr2_post,
        "B04_post": post["B04"],
        "B08_post": post["B08"],
        "B11_post": post["B11"],
        "B12_post": post["B12"],
        "dB08": pre["B08"] - post["B08"],
        "dB12": post["B12"] - pre["B12"],
    }
    if s1_pre is not None and s1_post is not None:
        feats.update({
            "VV_post": s1_post["vv_db"],
            "VH_post": s1_post["vh_db"],
            "dVV": s1_post["vv_db"] - s1_pre["vv_db"],
            "dVH": s1_post["vh_db"] - s1_pre["vh_db"],
            "dRatio": (s1_post["vh_db"] - s1_post["vv_db"]) - (s1_pre["vh_db"] - s1_pre["vv_db"]),
            "dRVI": _rvi(s1_pre) - _rvi(s1_post),
        })
    names = list(feats)
    return [feats[n].astype("float32") for n in names], names


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's method: the cut that best splits a histogram into two groups."""
    v = values[np.isfinite(values)]
    if v.size < 100:
        return float("nan")
    hist, edges = np.histogram(v, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centers[np.argmax(between)])


def auto_threshold(dnbr: np.ndarray, tcfg: dict, log=print) -> float:
    if tcfg["method"] == "fixed":
        return float(tcfg["fixed_value"])
    t = otsu(np.clip(dnbr, -0.5, 1.3))
    if not np.isfinite(t):
        log(f"  Otsu failed -> fixed {tcfg['fixed_value']}")
        return float(tcfg["fixed_value"])
    tc = float(np.clip(t, tcfg["otsu_min"], tcfg["otsu_max"]))
    if tc != t:
        why = "burn is a small part of the scene" if tc > t else "very severe burn"
        log(f"  Otsu gave {t:.3f}, clamped to {tc:.3f} ({why}); check the dNBR histogram")
    return tc


def run(cfg, paths, log=print):
    pre_a, names, transform, crs = read_stack(paths["raw"] / "s2_pre.tif")
    post_a, _, _, _ = read_stack(paths["raw"] / "s2_post.tif")
    pre = dict(zip(names, pre_a))
    post = dict(zip(names, post_a))
    s1_pre = s1_post = None
    if cfg["use_sar"] and (paths["raw"] / "s1_pre.tif").exists():
        a, n, _, _ = read_stack(paths["raw"] / "s1_pre.tif")
        b, _, _, _ = read_stack(paths["raw"] / "s1_post.tif")
        s1_pre, s1_post = dict(zip(n, a)), dict(zip(n, b))
    elif cfg["use_sar"]:
        log("  use_sar is on but no SAR was downloaded -> optical features only")

    arrays, fnames = compute(pre, post, s1_pre, s1_post)
    water = water_mask(pre, post, cfg["water_mndwi"])
    for a in arrays:
        a[water] = np.nan
    write_stack(paths["features"] / "features.tif", arrays, fnames, transform, crs)
    write_single(paths["features"] / "water_mask.tif", water.astype("uint8"), transform, crs,
                 "permanent_water", dtype="uint8")

    dnbr_raw = arrays[fnames.index("dNBR")]
    offset = dnbr_offset(dnbr_raw)
    dnbr = dnbr_raw - offset                         # offset-corrected dNBR for threshold + severity
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        thr = auto_threshold(dnbr, cfg["threshold"], log)
    sev = np.zeros(dnbr.shape, "uint8")              # USGS (Key & Benson) classes, 0 = no data
    breaks = [-np.inf, -0.10, 0.10, 0.27, 0.44, 0.66, np.inf]
    for k in range(6):
        sev[(dnbr >= breaks[k]) & (dnbr < breaks[k + 1])] = k + 1
    sev[~np.isfinite(dnbr)] = 0
    write_single(paths["features"] / "severity.tif", sev, transform, crs, "severity_class",
                 nodata=0, dtype="uint8")
    optical = [n for n in fnames if n not in SAR_FEATURES]
    sar = [n for n in fnames if n in SAR_FEATURES]
    cloud_gap = ~np.isfinite(dnbr) & ~water
    json.dump({"dnbr_threshold": thr, "dnbr_offset": offset, "features": fnames, "optical_features": optical,
               "sar_features": sar, "water_pct": float(water.mean() * 100),
               "optical_gap_pct": float(cloud_gap.mean() * 100)},
              open(paths["features"] / "features_meta.json", "w"), indent=2)
    log(f"  {len(optical)} optical + {len(sar)} radar features, dNBR offset = {offset:+.3f}, "
        f"threshold on corrected dNBR = {thr:.3f}, "
        f"permanent water {water.mean() * 100:.1f}%, optical gaps {cloud_gap.mean() * 100:.1f}%")
    return fnames, thr


SEVERITY_NAMES = {1: "Enhanced regrowth", 2: "Unburned", 3: "Low", 4: "Moderate-low",
                  5: "Moderate-high", 6: "High"}
