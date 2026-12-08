"""Prithvi branch offline: chip export, configs, tiling + mosaic with a fake model.
Run after make_synthetic + prepare:  python tests/test_prithvi_offline.py"""
import sys
from pathlib import Path

import numpy as np
import rasterio
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from burnmap import prithvi  # noqa: E402
from burnmap.config import fire_paths, load_config  # noqa: E402
from burnmap.rio import read_stack  # noqa: E402

cfgs = [load_config(ROOT / "configs" / f"synth_{k}.yaml") for k in "abc"]
out = ROOT / "outputs" / "_prithvi_test_chips"
counts = prithvi.export_chips(cfgs, out, val_fire="synth_c")
assert counts["synth_c"][0] == "val" and counts["synth_a"][1] > 0, counts
img = sorted((out / "train").glob("*_merged.tif"))[0]
msk = Path(str(img).replace("_merged.tif", ".mask.tif"))
with rasterio.open(img) as s:
    a = s.read(); assert a.shape == (6, 512, 512) and s.dtypes[0] == "float32"
    assert 0 <= np.nanmax(a) <= 1.5, "reflectance must be 0-1 like HLS burn scars"
with rasterio.open(msk) as s:
    m = s.read(1); assert set(np.unique(m)) <= {-1, 0, 1}, np.unique(m)
for lora in (True, False):
    cfgp = prithvi.write_finetune_config(out, lora)
    y = yaml.safe_load(cfgp.read_text())
    assert y["data"]["init_args"]["img_grep"] == "*_merged.tif"
    assert ("peft_config" in y["model"]["init_args"]["model_args"]) == lora
print("OK: chips", counts, "| configs parse")


def fake_model(chips, pred):
    """Pretend Prithvi: burned where SWIR2 is high. Writes <stem>_pred.tif like terratorch."""
    for f in chips.glob("*_merged.tif"):
        with rasterio.open(f) as s:
            b = s.read(); prof = s.profile
        prof.update(count=1, dtype="uint8")
        with rasterio.open(pred / f.name.replace(".tif", "_pred.tif"), "w", **prof) as d:
            d.write((b[5] > 0.15).astype("uint8"), 1)


c = cfgs[2]
paths = fire_paths(c)
frac = prithvi.run_predict(c, paths, "x.pt", "x.yaml", runner=fake_model)
post, names, _, _ = read_stack(paths["raw"] / "s2_post.tif")
truth = post[names.index("B12")] > 0.15
ok = np.isfinite(frac)
assert frac.shape == truth.shape
assert ((frac[ok] >= 0.5) == truth[ok]).mean() > 0.999, "mosaic must reproduce chip predictions"
print("OK: tiling + mosaic round-trip, shape", frac.shape)

# large scene -> many overlapping chips (stitching seams)
from rasterio.transform import from_origin  # noqa: E402
from burnmap.rio import write_stack  # noqa: E402
big = {"raw": ROOT / "outputs" / "_prithvi_big" / "01_raw",
       "prediction": ROOT / "outputs" / "_prithvi_big" / "04_prediction"}
for p in big.values():
    p.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
H, W = 1100, 1300
bands = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
arr = [rng.uniform(0.01, 0.3, (H, W)).astype("float32") for _ in bands]
arr[-1][100:400, 200:900] = 0.25; arr[-1][700:1000, 900:1250] = 0.02
write_stack(big["raw"] / "s2_post.tif", arr, bands, from_origin(500000, 4400000, 20, 20),
            "EPSG:32613")
frac = prithvi.run_predict({"fire_id": "big"}, big, "x.pt", "x.yaml", runner=fake_model)
truth = arr[-1] > 0.15
assert ((frac >= 0.5) == truth).mean() > 0.999
print("OK: big scene", (H, W), "stitched from", len(list((big['prediction'] / 'prithvi' / 'chips').glob('*.tif'))), "chips")
