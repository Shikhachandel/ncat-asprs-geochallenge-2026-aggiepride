"""Step 8 - publication-ready figures (300 dpi, no titles baked in; add captions in the paper/StoryMap)."""
from __future__ import annotations

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .features import SEVERITY_NAMES  # noqa: E402
from .rio import read_stack  # noqa: E402

SEV_COLORS = ["#1a9850", "#d9d9d9", "#fee08b", "#fdae61", "#f46d43", "#a50026"]
DPI = 300


def _false_color(stack, names):
    """SWIR2-NIR-Red: burned = dark red/brown, vegetation = green."""
    rgb = np.dstack([stack[names.index(b)] for b in ("B12", "B08", "B04")]).astype("float32")
    out = np.zeros_like(rgb)
    for i in range(3):
        v = rgb[..., i]
        lo, hi = np.nanpercentile(v, [2, 98]) if np.isfinite(v).any() else (0, 1)
        out[..., i] = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
    out[~np.isfinite(rgb).all(axis=2)] = 1.0
    return out


def _extent(transform, shape):
    x0, y0 = transform.c, transform.f
    return [x0, x0 + transform.a * shape[1], y0 + transform.e * shape[0], y0]


def _scalebar(ax, extent):
    width_m = extent[1] - extent[0]
    nice = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]
    L = max([n for n in nice if n <= width_m / 4] or [nice[0]])
    x = extent[0] + 0.05 * width_m
    y = extent[2] + 0.05 * (extent[3] - extent[2])
    ax.plot([x, x + L], [y, y], color="k", lw=3, solid_capstyle="butt")
    ax.plot([x, x + L], [y, y], color="w", lw=1.2, solid_capstyle="butt")
    ax.text(x + L / 2, y + 0.015 * (extent[3] - extent[2]),
            f"{L / 1000:g} km" if L >= 1000 else f"{L} m", ha="center", va="bottom",
            fontsize=8, color="k", bbox=dict(fc="w", ec="none", alpha=0.7, pad=1))


def _base(img, extent, cmap=None, norm=None):
    fig, ax = plt.subplots(figsize=(6.5, 6.5 * (extent[3] - extent[2]) / (extent[1] - extent[0])
                                    if extent[1] > extent[0] else 6.5))
    im = ax.imshow(img, extent=extent, cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    _scalebar(ax, extent)
    return fig, ax, im


def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def run(cfg, paths, perim_gdf, log=print):
    pre, names, transform, crs = read_stack(paths["raw"] / "s2_pre.tif")
    post, _, _, _ = read_stack(paths["raw"] / "s2_post.tif")
    ext = _extent(transform, pre.shape[1:])
    fid = cfg["fire_id"]
    ref = None
    if cfg["reference_perimeter"]:
        ref = gpd.read_file(cfg["reference_perimeter"]).to_crs(crs)

    for tag, stack in (("pre", pre), ("post", post)):
        fig, ax, _ = _base(_false_color(stack, names), ext)
        _save(fig, paths["maps"] / f"{fid}_{tag}_falsecolor.png")

    sev, _, _, _ = read_stack(paths["features"] / "severity.tif")
    sev = np.ma.masked_equal(sev[0], 0)
    fig, ax, _ = _base(sev, ext, ListedColormap(SEV_COLORS), BoundaryNorm(np.arange(0.5, 7.5), 6))
    ax.legend(handles=[Patch(color=c, label=SEVERITY_NAMES[i + 1]) for i, c in
                       enumerate(SEV_COLORS)], loc="upper right", fontsize=7, framealpha=0.85,
              title="dNBR severity", title_fontsize=7)
    _save(fig, paths["maps"] / f"{fid}_dnbr_severity.png")

    prob_path = paths["prediction"] / "burn_probability.tif"
    if prob_path.exists():
        prob, _, _, _ = read_stack(prob_path)
        fig, ax, im = _base(prob[0], ext, cmap="inferno")
        im.set_clim(0, 1)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("Probability of burned", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        _save(fig, paths["maps"] / f"{fid}_burn_probability.png")

    fig, ax, _ = _base(_false_color(post, names), ext)
    handles = []
    if len(perim_gdf):
        perim_gdf.boundary.plot(ax=ax, color="#00e5ff", lw=1.1)
        handles.append(Line2D([], [], color="#00e5ff", lw=1.5, label="Mapped perimeter"))
    if ref is not None:
        ref.boundary.plot(ax=ax, color="yellow", lw=1.0, ls="--")
        handles.append(Line2D([], [], color="yellow", lw=1.5, ls="--",
                              label="Reference perimeter"))
    src_path = paths["prediction"] / "prediction_source.tif"
    if src_path.exists():
        src = read_stack(src_path)[0][0]
        if (src == 2).any():   # area mapped from radar only (optical hidden by cloud/smoke)
            ax.contourf(np.linspace(ext[0], ext[1], src.shape[1]),
                        np.linspace(ext[3], ext[2], src.shape[0]), (src == 2).astype(float),
                        levels=[0.5, 1.5], colors="none", hatches=["////"])
            handles.append(Patch(facecolor="none", edgecolor="k", hatch="////",
                                 label="Radar-only (cloud/smoke gap)"))
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel(""); ax.set_ylabel("")
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.85)
    _save(fig, paths["maps"] / f"{fid}_perimeter_overlay.png")
    log(f"  maps saved to {paths['maps']}")
