# Burn Perimeter Workflow — ASPRS / NV5 GeoChallenge 2026

**Deadline: 18 Dec 2026, 11:59 PM ET.** Deliverable: an ArcGIS StoryMap + reproducible code.
Test fires: **Pine Gulch 2020 (Colorado)** and **First Point 2026 (Lake Okeechobee, Florida)**.
A third, hidden fire is used for judging.

Judging weights, and how this workflow answers each one:

| Criterion | Weight | What we show |
|---|---|---|
| Repeatability | **35%** | `run.py new` builds a config for any fire from 4 facts; label-free default (dNBR + Otsu) needs no training; leave-one-fire-out scores |
| Analytic performance | 25% | comparison table per fire: dNBR vs LightGBM vs Prithvi vs official perimeter |
| Operational readiness | 15% | one command; radar fills cloud/smoke gaps; outputs as SHP/GPKG/GeoJSON |
| Communication | 15% | 300 dpi maps, impact tables (cropland, built-up, roads) for the StoryMap |
| Documentation | 10% | this README, logged runs, `run_summary.json` per fire |

```
config ─► 1 download ─► 2 features ─► 3 labels ─► 4 model ─► 5 perimeter ─► 6 validate ─► 7 impact ─► 8 maps
          S2 L2A +      NBR dNBR RdNBR  from        LightGBM    clean +        every method  land cover   PNG
          S1 radar +    BAIS2 MIRBI     official    + radar     polygon        vs official   roads etc.
          WorldCover    NBR2 radar      perimeter   gap-fill                   one table
                        water mask                  (or Otsu)
```

## 0. Compare all methods with ONE command (dNBR vs LightGBM vs Prithvi)

```bat
cd C:\Users\yrghimire\Chapter\conferences\asprs\asrps_geochallenge\02_code\burn_perimeter
conda activate burnmap
python run_all_methods.py
```
Leave it running (first run: a few hours - 7 training fires are downloaded, the `prithvi` env and
the 1.3 GB Prithvi weights are installed once). Re-running skips finished steps.
Status: `04_outputs\ALL_METHODS_STATUS.txt`. Results:
`05_validation\methods_comparison_all_fires.csv / .md`, `04_outputs\<fire>\maps\<fire>_methods_comparison.png`.

| Method | Training | Input | Cut-off |
|---|---|---|---|
| dNBR + Otsu (baseline) | none | pre + post Sentinel-2 | Otsu on offset-corrected dNBR |
| LightGBM | 7 training fires (`configs\training`), tuned by leave-one-fire-out | 20 change features | Otsu on probability |
| Prithvi zero-shot | none by us (NASA/IBM BurnScars) | post-fire 6 bands | 0.5 |
| Prithvi fine-tuned | 12 epochs on the 7 training fires, 1 fire held out | post-fire 6 bands | 0.5 |

Training fires (NIFC WFIGS, `burnmap/references.py`): Pack Creek 2021, Bear 2021, Flatt 2021,
Knolls 2020, Deer Springs 2024 (Utah shrub / pinyon-juniper / forest, like Pine Gulch) and
Tarpon 2023, Windmill B&C 2022 (south-Florida sawgrass / prairie, like First Point).
The two test fires are never used for training. Same cleaning (50 ha, main fire, fill holes)
and same permanent-water mask for every method, so the comparison is fair.

## 1. Setup (once)

```bat
:: unzip asrps_geochallenge_v3.zip over C:\Users\yrghimire\Chapter\conferences\asprs\
:: (adds 02_code\burn_perimeter, 03_envi_workflows\envi_steps.md, 06_storymap\storymap_outline.md,
::  01_data\reference\download_perimeters.md - your existing READMEs are not touched)
cd C:\Users\yrghimire\Chapter\conferences\asprs\asrps_geochallenge\02_code\burn_perimeter
conda env create -f environment.yml
conda activate burnmap
python tests\make_synthetic.py
python run.py prepare configs\synth_a.yaml configs\synth_b.yaml configs\synth_c.yaml --skip-download
python run.py train configs\synth_a.yaml configs\synth_b.yaml --model models\synth.joblib
python run.py map configs\synth_c.yaml --model models\synth.joblib
```
`done ->` at the end = installed correctly (fake fires, no internet). More offline checks:
`python tests\test_download_offline.py`, `python tests\test_prithvi_offline.py`.

## 2. The two challenge fires

Inside the team folder the code writes automatically to: `01_data\raw\<fire>` (imagery),
`01_data\processed\<fire>` (features, labels, predictions), `04_outputs\<fire>` (perimeter,
maps, impact), `05_validation\<fire>` (comparison tables), `04_outputs\pipeline.log`.

1. Download official perimeters into `01_data\reference\` (see `download_perimeters.md`):
   - Pine Gulch 2020 → MTBS (mtbs.gov) or NIFC "InterAgency Fire Perimeter History" →
     `01_data\reference\pine_gulch_2020_perimeter.gpkg`
   - First Point 2026 → NIFC Open Data "WFIGS Interagency Fire Perimeters" →
     `01_data\reference\first_point_2026_perimeter.gpkg`
2. **Check each config's bbox and dates** (set from news reports, not the perimeter).
3. Run, label-free first:
   ```bat
   python run.py all configs\pine_gulch_2020.yaml
   python run.py all configs\first_point_2026.yaml
   ```
4. Train on extra fires with official perimeters (different land cover: forest, shrub, grass,
   wetland; 4–8 fires), then map the test fires with the model:
   ```bat
   python run.py train configs\fire1.yaml configs\fire2.yaml configs\fire3.yaml --model models\burn.joblib
   python run.py map configs\pine_gulch_2020.yaml --model models\burn.joblib
   ```
   **Never train on a test fire** — that is the leak judges look for.

Florida is the hard one: the fire burned **exposed lakebed** next to open water, vegetation was
freeze-killed before the fire (small dNBR), and wetland burn signals fade within 1–3 months
(Fire 2021, 4:52). The workflow keeps the lakebed (water is masked only where it is water on
*both* dates), adds BAIS2 / MIRBI / NBR2 / radar, and the config uses a short post window.

## 3. Hidden fire (judging day)

```bat
python run.py new --name hidden_fire --bbox <minlon> <minlat> <maxlon> <maxlat> --start <ignition> --end <containment> --sar
python run.py all configs\hidden_fire.yaml --model models\burn.joblib
```
Wet/warm region? add `--post-days 25`. Snowy mountains? make sure the post window ends before snow.

## 4. Commands

| Command | Does |
|---|---|
| `new` | writes a config from name, bbox, ignition/containment dates |
| `prepare cfg` | download + features + labels |
| `train a b c --model m` | LightGBM (+ radar-only model), leave-one-fire-out scores, feature importance |
| `map cfg [--model m]` | perimeter, validation table, impact, maps. No model = dNBR + Otsu |
| `all cfg [--model m]` | prepare + map |
| `chips a b --out dir` | 512×512 chips + TerraTorch configs for Prithvi fine-tuning |
| `prithvi cfg --ckpt --pconfig` | Prithvi map; next `map` adds it to the comparison table |

## 5. Outputs (`outputs\<fire_id>\`)

| Folder | Content |
|---|---|
| `01_raw` | S2 pre/post composites (10 bands), S1 radar (dB), WorldCover, scene IDs |
| `02_features` | 20 optical + 6 radar features, severity classes, permanent-water mask |
| `03_labels` | training labels from the official perimeter |
| `04_prediction` | probability, **prediction_source** (1 optical, 2 radar gap-fill), masks |
| `05_perimeter` | perimeter SHP / GPKG / GeoJSON + acres by severity |
| `06_validation` | **`<fire>_comparison.csv`** — every method vs every reference |
| `07_impact` | acres burned per land cover; roads/buildings inside (if layers given) |
| `08_maps` | false colour pre/post, severity, probability, perimeter overlay (hatched = radar-only) |

## 6. Research behind each choice

| Choice | Evidence |
|---|---|
| LightGBM, not a U-Net from scratch | Pixel gradient boosting matched/beat U-Net at 20 m on unseen fires (github.com/Flavi1P/burned-area-s2, 2026) |
| Otsu on the probability | best label-free threshold on unseen fires, same study |
| Leave-one-fire-out | only 4.3% of 1,573 burned-area studies test on new fires (Remote Sensing 2026, 18:4219) |
| Radar | S1 works through smoke/cloud; optical+radar fusion beat either alone (github.com/yotarazona/nrbr) |
| Prithvi-EO-2.0 | burn-scar IoU 87.5 on US HLS; with LoRA best cross-region results on 3,820 US/Canada fires (arXiv 2605.04989) |
| Water mask on both dates | permanent water NDWI > 0.14 (Fire 2021, 4:52 – SE US wetland burns) |
| Analyst-drawn references | MTBS perimeters and severity breaks are analyst choices (mtbs.gov/mapping-methods) |

## 7. ENVI version (for the StoryMap)

Licences: NV5 gives temporary access; **ask which modules** (Deep Learning and Machine
Learning are separate). ENVI Agent runs inside **VS Code** (IDL for VS Code ≥ 6.0, ENVI ≥ 6.2,
Copilot or own API key) and **cannot run SAR tools yet**.

| Step | This code | ENVI 6.x |
|---|---|---|
| NBR / dNBR | `features.py` | Spectral Indices + Band Math `float(b2-b1)` (ENVI Burn Indices tutorial) |
| Severity | `features.py` | Color Slice with the same USGS breaks |
| Threshold | Otsu | Image Change workflow auto-threshold |
| Classifier | LightGBM | ENVI Machine Learning / Deep Learning pixel model in ENVI Modeler |
| Our PyTorch/Prithvi model | `prithvi.py` | export to **ONNX** → ENVI custom task |
| Clean-up, polygon | `postprocess.py` | Sieve / Clump → Classification to Vector |
| Whole chain | `run.py` | ENVI Modeler (like ArcGIS ModelBuilder) |
| AI layer | — | ENVI Agent prompt, e.g. "compute dNBR for these two rasters" |

## 8. Known limits (say them before the judges do)

- Official perimeters include unburned islands → IoU never reaches 1. Compare methods.
- Labels = perimeter + dNBR ≥ 0.10 inside → mild circularity; leave-one-fire-out still uses unseen fires.
- Prithvi was trained on 30 m HLS single post-fire chips; we feed 20 m S2. Check zero-shot
  results; fine-tune before trusting. The TerraTorch LoRA block may need key-name changes for
  your TerraTorch version (plain fine-tuning config is generated too).
- Radar gap-fill is less accurate than optical (synthetic test: radar-only IoU ≈ 0.87 vs 0.99) —
  it fills holes, it does not replace optical.
- Download, Prithvi inference and fine-tuning are tested offline only; first real run is the real test.
