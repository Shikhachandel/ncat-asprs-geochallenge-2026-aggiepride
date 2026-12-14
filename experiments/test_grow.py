"""Does dNBR seed-and-grow help?  Tested on EVERY fire with an official perimeter
(7 training fires + Pine Gulch), so the setting is chosen on many fires, not tuned to one.

    conda activate burnmap
    python experiments/test_grow.py

For each fire: same dNBR, offset and Otsu threshold as the pipeline, then the lower cut
(threshold - delta, never below 0.10) for several delta values. Prints IoU per fire and the
mean; writes 05_validation/experiments/grow_test.csv.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from burnmap import evaluate, postprocess  # noqa: E402
from burnmap.config import challenge_root, fire_paths, load_config  # noqa: E402
from burnmap.rio import pixel_area_ha, read_stack  # noqa: E402

DELTAS = [0.0, 0.05, 0.10, 0.15, 0.20]


def main():
    files = [f for f in sorted(glob.glob(str(ROOT / "configs" / "*.yaml")))
             if not Path(f).stem.startswith(("template", "synth", "_"))]
    files += sorted(glob.glob(str(ROOT / "configs" / "training" / "*.yaml")))
    rows = []
    for f in files:
        cfg = load_config(f)
        p = fire_paths(cfg)
        ff = p["features"] / "features.tif"
        if not ff.exists():
            continue
        names = json.load(open(ff.with_suffix(".bands.json")))
        meta = json.load(open(p["features"] / "features_meta.json"))
        import rasterio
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
        ref = ref_ac = None
        if cfg["reference_perimeter"] and Path(cfg["reference_perimeter"]).exists():
            ref, ref_ac = evaluate._reference_raster(cfg["reference_perimeter"], score.shape,
                                                     transform, crs)
        seed = np.nan_to_num(score, nan=-9) >= thr
        for d in DELTAS:
            pc = dict(cfg["postprocess"], grow_delta=d)
            low = postprocess.grow_low(thr, pc) if d > 0 else thr
            m = postprocess.grow(seed, score, low, valid) if low < thr else seed
            perim, _ = postprocess.clean(m, valid, px_ha, cfg["postprocess"], abs(transform.a))
            acres = float(perim.sum() * px_ha * 2.47105)
            r = {"fire_id": cfg["fire_id"], "delta": d, "threshold": round(thr, 3),
                 "low_cut": round(low, 3), "acres": round(acres)}
            if ref is not None:
                sc = evaluate.score(perim, valid, ref, ref_ac, acres, px_ha)
                r.update(iou=round(sc["iou"], 3), missed_ac=round(sc["omission_acres"]),
                         false_ac=round(sc["commission_acres"]), ref_acres=round(ref_ac))
            rows.append(r)
            print(f"  {cfg['fire_id']:<20} delta {d:.2f}  cut {low:.3f}  {acres:>9,.0f} ac"
                  + (f"  IoU {r['iou']:.3f}" if "iou" in r else ""))
    df = pd.DataFrame(rows)
    out = (challenge_root() or ROOT) / "05_validation" / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "grow_test.csv", index=False)
    if "iou" in df:
        t = df.dropna(subset=["iou"]).pivot(index="fire_id", columns="delta", values="iou")
        t.loc["MEAN (all fires with official perimeter)"] = t.mean()
        print("\nIoU by delta (0 = no growing):")
        print(t.round(3).to_string())
    print(f"\nsaved {out / 'grow_test.csv'}")


if __name__ == "__main__":
    main()
