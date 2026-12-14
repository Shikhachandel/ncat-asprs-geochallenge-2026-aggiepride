"""Step 9 - one fair comparison of every method on the same fire, same grid, same cleaning.

Method        per-pixel score                       cut-off
dNBR          dNBR minus scene offset (no training)  Otsu (automatic, per fire)
LightGBM      P(burned) from 20 spectral features    Otsu on the probability (per fire)
Prithvi-ZS    P(burned), published BurnScars model   0.5
Prithvi-FT    P(burned), fine-tuned on our fires     0.5
Consensus     dNBR burned AND Prithvi-ZS P >= 0.5     dNBR Otsu + 0.5
Every score goes through the SAME cleaning (closing, 50 ha patches, main fire, fill holes) and
is scored against the official perimeter (or, without one, the reported incident acres).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from . import evaluate, postprocess  # noqa: E402
from .maps import _extent, _false_color, _scalebar  # noqa: E402
from .rio import pixel_area_ha, read_stack  # noqa: E402

METHODS = [  # key, label, score file in prediction/ (None = dNBR from features)
    ("dnbr", "dNBR + Otsu", None),
    ("lgbm", "LightGBM", "burn_probability.tif"),
    ("prithvi_zs", "Prithvi zero-shot", "prithvi_probability.tif"),
    ("prithvi_ft", "Prithvi fine-tuned", "prithvi_ft_probability.tif"),
    ("consensus", "dNBR + Prithvi consensus", "prithvi_probability.tif"),
]
COLORS = {"dnbr": "#00e5ff", "lgbm": "#ff4dff", "prithvi_zs": "#7CFC00", "prithvi_ft": "#ffffff",
          "consensus": "#ffa500"}


def _threshold(paths, key):
    if key in ("dnbr", "consensus"):
        return json.load(open(paths["features"] / "features_meta.json"))["dnbr_threshold"]
    if key == "lgbm":
        m = paths["prediction"] / "prediction_meta.json"
        return json.load(open(m))["prob_threshold"] if m.exists() else 0.5
    return 0.5


def available(paths):
    return [(k, lab) for k, lab, f in METHODS
            if f is None or (paths["prediction"] / f).exists()]


def run(cfg, paths, log=print):
    out_dir = paths["validation"] / "methods"
    _, _, transform, crs = read_stack(paths["features"] / "severity.tif")
    px_ha = pixel_area_ha(transform)
    ref = ref_acres = None
    if cfg["reference_perimeter"] and cfg["reference_perimeter"].exists():
        shape = read_stack(paths["features"] / "severity.tif")[0][0].shape
        ref, ref_acres = evaluate._reference_raster(cfg["reference_perimeter"], shape,
                                                    transform, crs)
    reported = cfg.get("reported_acres")
    rows, perims = [], {}
    import time
    for key, label in available(paths):
        thr = _threshold(paths, key)
        t0 = time.perf_counter()
        m, gdf, acres, valid = postprocess.run(cfg, paths, key, thr, lambda *_: None, out_dir)
        secs = time.perf_counter() - t0
        perims[key] = gdf
        row = {"fire_id": cfg["fire_id"], "method": label, "threshold": round(float(thr), 3),
               "mapped_acres": round(acres), "cleaning_seconds": round(secs, 1),
               "valid_pct": round(float(valid.mean() * 100), 1)}
        if ref is not None:
            s = evaluate.score(m, valid, ref, ref_acres, acres, px_ha)
            row.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
            row["reference"] = "official perimeter"
        elif reported:
            row.update({"reference_acres": reported,
                        "area_difference_pct": round(100 * (acres - reported) / reported, 1),
                        "reference": "reported incident acres (no official polygon)"})
        rows.append(row)
        msg = f"  {label:<20} {acres:>9,.0f} ac"
        if "iou" in row:
            msg += (f"  IoU={row['iou']:.3f} F1={row['f1']:.3f} P={row['precision']:.3f} "
                    f"R={row['recall']:.3f} bF1={row['boundary_f1']:.3f}")
        elif "area_difference_pct" in row:
            msg += f"  vs reported {reported:,.0f} ac: {row['area_difference_pct']:+.1f}%"
        log(msg)
    df = pd.DataFrame(rows)
    df.to_csv(paths["validation"] / f"{cfg['fire_id']}_methods_comparison.csv", index=False)
    _figure(cfg, paths, perims)
    return df


def _figure(cfg, paths, perims):
    import geopandas as gpd
    post, names, transform, crs = read_stack(paths["raw"] / "s2_post.tif")
    img = _false_color(post, names)
    ext = _extent(transform, post.shape[1:])
    ref = None
    if cfg["reference_perimeter"] and cfg["reference_perimeter"].exists():
        ref = gpd.read_file(cfg["reference_perimeter"]).to_crs(crs)
    keys = list(perims)
    n = len(keys)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    asp = (ext[3] - ext[2]) / max(ext[1] - ext[0], 1)
    fig, axes = plt.subplots(rows, cols, figsize=(6.5, 6.5 / cols * asp * rows + 0.3),
                             squeeze=False)
    labels = dict((k, lab) for k, lab, _ in METHODS)
    for ax in axes.ravel():
        ax.axis("off")
    for i, k in enumerate(keys):
        ax = axes.ravel()[i]
        ax.imshow(img, extent=ext, interpolation="nearest")
        if ref is not None:
            ref.boundary.plot(ax=ax, color="yellow", lw=0.8, ls="--")
        if len(perims[k]):
            perims[k].boundary.plot(ax=ax, color=COLORS[k], lw=0.9)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.text(0.02, 0.97, f"({chr(97 + i)}) {labels[k]}", transform=ax.transAxes,
                va="top", fontsize=7, bbox=dict(fc="w", ec="none", alpha=0.8, pad=1.5))
        if i == 0:
            _scalebar(ax, ext)
    handles = [Line2D([], [], color="k", lw=1.2, label="Mapped perimeter (colour per panel)")]
    if ref is not None:
        handles.append(Line2D([], [], color="yellow", lw=1.2, ls="--", label="Official perimeter"))
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7, frameon=False)
    fig.subplots_adjust(wspace=0.03, hspace=0.03, bottom=0.06)
    fig.savefig(paths["maps"] / f"{cfg['fire_id']}_methods_comparison.png", dpi=300,
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def summary(tables, out_dir, log=print):
    """All fires in one CSV + a short Markdown table (paste into the StoryMap)."""
    df = pd.concat(tables, ignore_index=True)
    df.to_csv(out_dir / "methods_comparison_all_fires.csv", index=False)
    cols = [c for c in ("fire_id", "method", "mapped_acres", "reference_acres", "iou", "f1",
                        "precision", "recall", "boundary_f1", "area_difference_pct",
                        "valid_pct") if c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df[cols].iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else
                                       (f"{v:,.0f}" if isinstance(v, (int, float)) and abs(v) > 100
                                        else str(v)) for v in r) + " |")
    (out_dir / "methods_comparison_all_fires.md").write_text("\n".join(lines) + "\n")
    log(f"  comparison table: {out_dir / 'methods_comparison_all_fires.csv'}")
    return df
