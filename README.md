# Wildfire Burn Perimeter Workflow
### Team AggiePride · North Carolina A&T State University · 2026 ASPRS / NV5 GeoChallenge

A reusable, one-command workflow that maps the **burn perimeter** and **burned acres** of any
wildfire from free satellite imagery. You give it a fire name, a bounding box and two dates. It
returns a GIS-ready perimeter polygon, burn-severity classes, maps, and an accuracy report.

| | |
|---|---|
| **Input** | Fire name, bounding box (lon/lat), ignition and containment dates |
| **Data** | Sentinel-2 L2A (optical), Sentinel-1 RTC (radar), ESA WorldCover. All free, streamed from Microsoft Planetary Computer |
| **Methods** | dNBR + Otsu (default, no training) · LightGBM · Prithvi-EO-2.0 (NASA/IBM foundation model) |
| **Output** | Perimeter (`.shp`, `.gpkg`, `.geojson`), acres by severity, 300 dpi maps, validation table |
| **Runs on** | Windows / Linux / macOS, Python 3.11 (conda). GPU optional (Prithvi only) |

---

## Results

Validated against official perimeters. Every method uses the same cleaning steps and the same
water mask.

| Fire | Reference | dNBR + Otsu | LightGBM | Prithvi (zero-shot) |
|---|---|---|---|---|
| **Pine Gulch 2020**, Colorado (shrub, pinyon-juniper) | NIFC perimeter, 138,812 ac | **IoU 0.82**, F1 0.90, precision 0.998 | IoU 0.49 | IoU 0.93 ¹ |
| **First Point 2026**, Florida (wetland, lakebed) | Reported 8,612 ac (no official polygon) | 10,252 ac | 8,333 ac | 10,129 ac |

¹ Prithvi's public training set (HLS Burn Scars, US fires 2018–2021) may already include Pine
Gulch. This score is being checked, and we do not claim it as an unseen-fire result until then.

**Default method: dNBR + Otsu.** It needs no training data, works on any land cover, and gave
almost no false burn on Pine Gulch (263 ac). The machine-learning methods are offered as
options and are reported side by side.

---

## Quick start

### 1. Install (once)
```bash
git clone https://github.com/Yadav-Raj-Ghimire/ncat-asprs-geochallenge-2026-aggiepride.git
cd ncat-asprs-geochallenge-2026-aggiepride
conda env create -f environment.yml
conda activate burnmap
```

### 2. Map a fire (any fire, including a new one)
```bash
python run.py new --name my_fire --bbox -108.90 39.18 -108.20 39.72 --start 2020-07-31 --end 2020-09-23
python run.py all configs/my_fire.yaml
```
`new` writes a config file. It picks the pre-fire window (45 days before ignition) and the
post-fire window (after containment) automatically. `all` downloads the imagery, maps the
perimeter, and writes every output.

Options for `new`:

| Flag | Meaning |
|---|---|
| `--sar` | also use Sentinel-1 radar (helps under cloud or smoke) |
| `--ref path` | official perimeter file, to compute accuracy (IoU, F1) |
| `--post-days 25` | shorter post-fire window (wetlands, where burn signals fade fast) |

### 3. Reproduce our results
```bash
python run.py all configs/pine_gulch_2020.yaml
python run.py all configs/first_point_2026.yaml
python run_all_methods.py        # dNBR vs LightGBM vs Prithvi, one comparison table
```

---

## How it works

```
 Inputs ──► 1 Download ──► 2 Indices ──► 3 Burn map ──► 4 Clean ──► 5 Polygon ──► 6 Validate
 name,      Sentinel-2     NBR, dNBR,     dNBR + Otsu    remove      outer        IoU, F1,
 bbox,      cloud-masked   RdNBR, RBR,    (or LightGBM / patches     perimeter    omission,
 dates      median of 4    BAIS2, MIRBI,  Prithvi        < 50 ha,    + acres by   commission
            clearest dates radar dVV/dVH  probability)   keep main   severity     acres
            + water mask                                 fire, fill
                                                         holes
```

| Step | What it does | Why |
|---|---|---|
| Download | Sentinel-2 L2A at 20 m; clouds and shadows removed with the SCL layer; median of the 4 clearest dates before and after the fire | A median of several dates removes leftover cloud and haze |
| Water mask | MNDWI on both dates; water on both dates is excluded | Lakes and rivers otherwise look "burned" |
| dNBR offset | Subtracts the scene median of dNBR (as MTBS does) | Removes the change caused by season, not fire |
| Threshold | Otsu (automatic), limited to 0.10–0.30 | No hand-tuned number per fire |
| Cleaning | Patches < 50 ha removed; keeps the largest burn and patches within 1 km; fills holes | Produces one outer perimeter, like official NIFC perimeters |
| Severity | USGS dNBR classes (low, moderate-low, moderate-high, high) | Standard reporting |

**Machine-learning options**
- **LightGBM**, trained on 7 other fires with official perimeters (Utah and south Florida),
  scored with leave-one-fire-out: each fire is tested by a model that never saw it.
  The challenge fires are never used for training.
- **Prithvi-EO-2.0-300M BurnScars** (NASA/IBM), run in its own environment on a GPU. Used
  zero-shot, and optionally fine-tuned on the same 7 training fires.

---

## Outputs

| Path | Content |
|---|---|
| `04_outputs/<fire>/perimeter/` | `<fire>_perimeter.shp / .gpkg / .geojson`, `<fire>_severity_acres.csv` |
| `04_outputs/<fire>/maps/` | Pre/post false colour, severity map, perimeter overlay, method comparison (300 dpi PNG) |
| `04_outputs/<fire>/impact/` | Burned acres by land cover (ESA WorldCover) |
| `05_validation/` | `<fire>_comparison.csv`, `methods_comparison_all_fires.csv / .md` |
| `04_outputs/pipeline.log` | Full log of every run (dates, scenes, thresholds) |

Perimeter attribute table: `fire_id`, `method`, `threshold`, `area_ha`, `area_acres`,
`n_parts`, `burned_acres_without_islands` (shapefile shortens long names to 10 characters).

Paths above are for the team folder layout. In a plain clone of this repository the same files
are written under `outputs/<fire>/` (`05_perimeter`, `06_validation`, `08_maps`, ...).

---

## Repository layout

```
run.py                 main command: new | prepare | train | map | all | predict | compare
run_all_methods.py     runs and compares every method in one go
prithvi_run.py         Prithvi zero-shot and fine-tuning (separate GPU environment)
burnmap/
  config.py            settings and folder layout
  download.py          Sentinel-2 / Sentinel-1 / WorldCover from Planetary Computer
  features.py          spectral and radar indices, water mask, dNBR offset, Otsu
  labels.py            training labels from official perimeters (ML only)
  model.py             LightGBM training, leave-one-fire-out, prediction
  prithvi.py           Prithvi tiling, prediction, fine-tuning
  postprocess.py       cleaning and polygon creation
  evaluate.py          IoU, F1, omission/commission, land-cover impact
  compare.py           side-by-side comparison of all methods
  references.py        official perimeters of the training fires (NIFC WFIGS)
  maps.py              publication-quality figures
configs/               one YAML file per fire (pine_gulch_2020, first_point_2026, template)
tests/                 offline tests on synthetic fires (no internet needed)
docs/                  developer notes
```

---

## ENVI integration

The workflow is being packaged as an **ENVI custom task** (ENVI 6.3, following NV5's
[starter repository](https://github.com/envi-idl/2026-asprs-geochallenge)) so it runs from the
ENVI Toolbox and from **ENVI Agent** in VS Code. The default dNBR method can also be rebuilt
with ENVI's own tools (Band Math → Threshold → Sieve/Clump → Classification to Vector) as a
cross-check.

---

## Testing

```bash
python tests/make_synthetic.py
python tests/test_full_offline.py           # whole pipeline on synthetic fires
python tests/test_all_methods_offline.py    # all methods (needs torch + terratorch)
```

---

## Data sources

- Sentinel-2 L2A, Sentinel-1 RTC and ESA WorldCover via [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/)
- Official perimeters: NIFC [WFIGS Interagency Fire Perimeters](https://data-nifc.opendata.arcgis.com/)
- Prithvi-EO-2.0 BurnScars: [ibm-nasa-geospatial on Hugging Face](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars)

## Team

Team **AggiePride**, North Carolina A&T State University, ASPRS Student Chapter.
Contact: Yadav Raj Ghimire ([@Yadav-Raj-Ghimire](https://github.com/Yadav-Raj-Ghimire))
