"""Clean test on fires NO model has seen (2025 fires: after Prithvi's HLS Burn Scars data,
2018-2021, and not in our LightGBM training list). Acts as a "hidden fire" dry run too.

    conda activate burnmap
    python experiments/setup_unseen_fires.py          # fetch official perimeters + write configs

then (same env)
    python run.py all     configs/unseen/lee_2025.yaml
    python run.py predict configs/unseen/lee_2025.yaml --model models/lgbm_training_fires.joblib
    conda run -n prithvi312 python prithvi_run.py zeroshot configs/unseen/lee_2025.yaml
    python run.py compare configs/unseen/lee_2025.yaml
(and the same for turner_gulch_2025), or simply:  python experiments/run_unseen.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from burnmap.config import challenge_root  # noqa: E402
from burnmap.references import bbox_with_buffer, fetch_perimeter  # noqa: E402

# fire_id, WFIGS name, OBJECTID, state, pre window, post window, note
FIRES = [
    ("lee_2025", "Lee", 43001, "US-CO", "2025-06-15/2025-08-01", "2025-09-25/2025-10-31",
     "Rio Blanco Co. CO, discovered 2 Aug 2025, 137,758 ac (similar size/cover to Pine Gulch)"),
    ("turner_gulch_2025", "Turner Gulch", 50407, "US-CO", "2025-05-25/2025-07-09",
     "2025-09-05/2025-10-15", "Mesa Co. CO, 10 Jul - 3 Sep 2025, 31,699 ac"),
]


def main():
    ref_dir = (challenge_root() or ROOT) / "01_data" / "reference" / "unseen"
    cfg_dir = ROOT / "configs" / "unseen"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for fid, name, oid, state, pre, post, note in FIRES:
        ref = ref_dir / f"{fid}_perimeter.geojson"
        gj = fetch_perimeter(name, oid, state, ref)
        bbox = bbox_with_buffer(gj, km=5.0)
        (cfg_dir / f"{fid}.yaml").write_text(
            f"# UNSEEN test fire (not in any training data). {note}\n"
            f"# official perimeter: NIFC WFIGS OBJECTID {oid}\n"
            f"fire_id: {fid}\n"
            f"bbox: [{', '.join(str(v) for v in bbox)}]\n"
            f'pre_dates: "{pre}"\n'
            f'post_dates: "{post}"\n'
            f"max_cloud: 40\n"
            f"use_sar: false\n"
            f"use_worldcover: true\n"
            f"reference_perimeter: {ref.as_posix()}\n"
            f"impact_layers: {{}}\nextra_references: {{}}\n")
        print(f"  {fid}: config -> {cfg_dir / (fid + '.yaml')}")


if __name__ == "__main__":
    main()
