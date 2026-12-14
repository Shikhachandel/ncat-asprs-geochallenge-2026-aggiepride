"""Why does dNBR over-map Lee and Turner Gulch (2025)?  Test cleaning options on EVERY fire
with an official perimeter (8 development fires + the 2 unseen 2025 fires, reported apart).

    conda activate burnmap
    python experiments/test_cleaning.py

Variants (dNBR, same offset + Otsu threshold as the pipeline):
  A  current        seed-and-grow 0.10, fill all holes, keep main fire (+1 km)
  B  no grow        no seed-and-grow
  C  holes<=500ha   seed-and-grow, but only holes up to 500 ha are filled
  D  no grow+500    no seed-and-grow, holes up to 500 ha
  E  largest only   seed-and-grow, keep only the largest patch (link 0 m)
  F  dNBR & Prithvi pixel burned only if BOTH dNBR (variant A burned pixels) and Prithvi >= 0.5
                    agree, then the same cleaning (fires that have a Prithvi map)
Writes 05_validation/experiments/cleaning_test.csv and prints IoU per fire + means.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from burnmap import evaluate, postprocess  # noqa: E402
from burnmap.config import challenge_root, fire_paths, load_config  # noqa: E402
from burnmap.rio import pixel_area_ha, read_stack  # noqa: E402

VARIANTS = {
    "A_current": dict(grow=True, fill_holes="all", link_m=1000),
    "B_no_grow": dict(grow=False, fill_holes="all", link_m=1000),
    "C_holes500": dict(grow=True, fill_holes=500, link_m=1000),
    "D_nogrow_holes500": dict(grow=False, fill_holes=500, link_m=1000),
    "E_largest_only": dict(grow=True, fill_holes="all", link_m=0),
    "F_dnbr_and_prithvi": dict(grow=True, fill_holes="all", link_m=1000, prithvi=True),
}


def configs():
    files = [f for f in sorted(glob.glob(str(ROOT / "configs" / "*.yaml")))
             if not Path(f).stem.startswith(("template", "synth", "_"))]
    files += sorted(glob.glob(str(ROOT / "configs" / "training" / "*.yaml")))
    files += sorted(glob.glob(str(ROOT / "configs" / "unseen" / "*.yaml")))
    return files


def main():
    rows = []
    for f in configs():
        cfg = load_config(f)
        group = "unseen_2025" if "unseen" in Path(f).parts else "development"
        p = fire_paths(cfg)
        ff = p["features"] / "features.tif"
        if not ff.exists() or not cfg["reference_perimeter"]:
            continue
        names = json.load(open(ff.with_suffix(".bands.json")))
        meta = json.load(open(p["features"] / "features_meta.json"))
        with rasterio.open(ff) as s:
            dnbr = s.read(names.index("dNBR") + 1).astype("float32")
            transform, crs = s.transform, s.crs
        score = dnbr - meta["dnbr_offset"]
        wm = p["features"] / "water_mask.tif"
        if wm.exists():
            score[read_stack(wm)[0][0] == 1] = np.nan
        thr = meta["dnbr_threshold"]
        valid = np.isfinite(score)
        px_ha = pixel_area_ha(transform)
        ref, ref_ac = evaluate._reference_raster(cfg["reference_perimeter"], score.shape,
                                                 transform, crs)
        seed = np.nan_to_num(score, nan=-9) >= thr
        pr_path = p["prediction"] / "prithvi_probability.tif"
        prith = read_stack(pr_path)[0][0] >= 0.5 if pr_path.exists() else None
        for name, v in VARIANTS.items():
            if v.get("prithvi") and prith is None:
                continue
            pc = dict(cfg["postprocess"], fill_holes=v["fill_holes"], link_m=v["link_m"])
            low = postprocess.grow_low(thr, pc)
            m = postprocess.grow(seed, score, low, valid) if v["grow"] and low < thr else seed
            if v.get("prithvi"):
                m = m & prith
            perim, _ = postprocess.clean(m, valid, px_ha, pc, abs(transform.a))
            acres = float(perim.sum() * px_ha * 2.47105)
            sc = evaluate.score(perim, valid, ref, ref_ac, acres, px_ha)
            rows.append({"fire_id": cfg["fire_id"], "group": group, "variant": name,
                         "iou": round(sc["iou"], 3), "acres": round(acres),
                         "ref_acres": round(ref_ac), "missed_ac": round(sc["omission_acres"]),
                         "false_ac": round(sc["commission_acres"])})
            print(f"  {cfg['fire_id']:<20} {name:<20} IoU {sc['iou']:.3f}  {acres:>9,.0f} ac "
                  f"(ref {ref_ac:,.0f})", flush=True)
    df = pd.DataFrame(rows)
    out = (challenge_root() or ROOT) / "05_validation" / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "cleaning_test.csv", index=False)
    t = df.pivot(index="fire_id", columns="variant", values="iou")
    for g in ("development", "unseen_2025"):
        ids = df.loc[df.group == g, "fire_id"].unique()
        t.loc[f"MEAN {g}"] = t.loc[ids].mean()
    print("\nIoU by cleaning variant:")
    print(t.round(3).to_string())
    print(f"\nsaved {out / 'cleaning_test.csv'}")


if __name__ == "__main__":
    main()
