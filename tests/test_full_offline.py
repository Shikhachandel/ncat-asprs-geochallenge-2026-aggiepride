"""Runs the real download.run() wiring with the STAC search replaced by local fake items,
then the full 'all' command path. Run: python tests/test_full_offline.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import test_download_offline as T  # noqa: E402  (builds fake items)
from burnmap import download  # noqa: E402

pre = [T.item("2024-06-10", 5.09, 0.30, 4, T.np.s_[0:0, 0:0])]
post = [T.item("2024-09-20", 5.09, 0.12, 4, T.np.s_[:5, :5])]
download.search_s2 = lambda bbox, dates, mc, md: pre if dates.startswith("2024-06") else post
download.search_worldcover = lambda bbox: [T.wc_it]
download.search_s1 = lambda bbox, dates: T.pre1 if dates.startswith("2024-06") else T.post1

cfg_path = ROOT / "configs" / "_offline_test.yaml"
cfg_path.write_text(
    f"fire_id: _offline_test\nbbox: {T.bbox}\n"
    'pre_dates: "2024-06-01/2024-06-30"\npost_dates: "2024-09-01/2024-09-30"\n'
    "use_sar: true\nresolution: 20\npostprocess: {min_patch_ha: 0.1}\n")
sys.argv = ["run.py", "all", str(cfg_path)]
import run  # noqa: E402
run.main()
print("OK: full offline run")
