"""Did NASA/IBM train Prithvi BurnScars on our test fires? (leakage check)

Downloads the public HLS Burn Scars dataset (the data the Prithvi BurnScars model was trained
and validated on), reads the location of every 512 x 512 chip, and reports every chip that
overlaps a test fire's box in the fire's year.

    conda activate prithvi312
    python tests/check_prithvi_leakage.py

No overlap  -> Prithvi never saw the fire: its score is a fair unseen-fire result.
Overlap     -> Prithvi saw the fire in training: its score is NOT a fair test.
"""
import re
import tarfile
from pathlib import Path

import rasterio
from huggingface_hub import hf_hub_download
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parent.parent
FIRES = {  # name: (min lon, min lat, max lon, max lat, year)  - same boxes as configs/
    "pine_gulch_2020": (-108.90, 39.18, -108.20, 39.72, 2020),
    "first_point_2026": (-81.02, 26.98, -80.76, 27.20, 2026),
}


def overlaps(a, b):
    return not (a[2] < b[0] or a[0] > b[2] or a[3] < b[1] or a[1] > b[3])


def main():
    out = ROOT / "models" / "hls_burn_scars"
    out.mkdir(parents=True, exist_ok=True)
    print("downloading HLS Burn Scars dataset (about 1-3 GB, once) ...")
    tgz = hf_hub_download("ibm-nasa-geospatial/hls_burn_scars", "hls_burn_scars.tar.gz",
                          repo_type="dataset", local_dir=str(out))
    hits, n = [], 0
    with tarfile.open(tgz, "r:gz") as tar:
        for m in tar:
            if not m.name.endswith("_merged.tif"):
                continue
            n += 1
            f = tar.extractfile(m)
            with rasterio.MemoryFile(f.read()) as mem, mem.open() as src:
                b = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            yr = re.search(r"\.(\d{4})(\d{3})\.", m.name)
            year = int(yr.group(1)) if yr else None
            split = "train" if "/training/" in m.name else ("val" if "/validation/" in m.name else "?")
            for fire, (*box, fy) in FIRES.items():
                if overlaps(b, box):
                    hits.append((fire, Path(m.name).name, year, split, fy == year))
    print(f"\nchecked {n} chips")
    if not hits:
        print("RESULT: no chip overlaps any test fire -> Prithvi never saw them. Fair test.")
    for fire, name, year, split, same_year in hits:
        flag = "SAME YEAR -> LEAKAGE" if same_year else "other year (same place, not this fire)"
        print(f"  {fire}: {name}  year={year}  split={split}  {flag}")
    if any(h[4] for h in hits):
        print("RESULT: LEAKAGE - report the Prithvi score on that fire as 'seen in training'.")


if __name__ == "__main__":
    main()
