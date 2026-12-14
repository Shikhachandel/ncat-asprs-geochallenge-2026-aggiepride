# ENVI / IDL: burn perimeter

Two ways to use it in **ENVI 6.3**:

- **A. From your own two images (easiest, for anyone):** pre-fire + post-fire image in, polygon + acres out. Pure ENVI/IDL: no Python, no internet, no training.
- **B. Full team pipeline:** the same rules plus LightGBM, Prithvi and the consensus method, on the imagery our Python step downloads from Planetary Computer.

## A. Burn Perimeter From Images (non-experts and organisers)

**Install once:** copy `burn_from_images.pro`, `burn_pipeline_envi.pro` and `BurnPerimeterFromImages.task` into your ENVI custom-code folder (`%USERPROFILE%\.idl\envi\custom_code6_3`), then restart ENVI. The tool appears in the **Toolbox** as *Burn Perimeter From Images (AggiePride)*.

**Run:**
1. Open the pre-fire and post-fire images in ENVI. Use Sentinel-2 or Landsat 8/9 surface reflectance, with little cloud over the fire.
2. Toolbox → *Burn Perimeter From Images* → choose the two images → **OK**.
3. Result: a red burned/unburned layer, a shapefile polygon, and a summary with acres and quality warnings.

**Bands** are found from the image wavelengths. Without wavelengths, the band count is used: 10 = our Sentinel-2 files, 12/13 = full Sentinel-2 L2A, 7 = Landsat. Raw Sentinel-2 digital numbers from 2022 onward need *Reflectance offset* = 1000.

**IDL console:**
```idl
e = envi()
pre  = e.OpenRaster('C:\data\pre.tif')
post = e.OpenRaster('C:\data\post.tif')
burn_from_images, PRE_RASTER=pre, POST_RASTER=post, ACRES=ac, SUMMARY=s
print, s
```

**ENVI Modeler (one-click model):** Modeler → drag in *Input Parameters*, *Burn Perimeter From Images* and *Output Parameters*.
- Connect Input → `PRE_RASTER` and `POST_RASTER`.
- Connect `OUTPUT_VECTOR_URI`, `ACRES` and `SUMMARY` → Output.
- Save as `BurnPerimeter.model`. Anyone can then run it from the Toolbox.

**ENVI Agent (VS Code chat):**
> Open C:\data\pre.tif and C:\data\post.tif in ENVI and run the BurnPerimeterFromImages task on them. Show me the summary.

## B. Full pipeline (team data, all methods)

| Method | Runs in | Threshold | Needs |
|---|---|---|---|
| `dnbr` | ENVI/IDL only | Otsu on season-corrected dNBR (0.10–0.30) + seed-and-grow | Sentinel-2 composites in `01_data\raw\<fire>` |
| `lgbm` | IDL calls Python (`burnmap` env) | Otsu on probability (0.2–0.8) | trained model in `models\` |
| `prithvi` | IDL calls Python (`prithvi312` env, GPU) | 0.5 | Prithvi weights |
| `consensus` | IDL (+ Prithvi map) | burned only where dNBR AND Prithvi ≥ 0.5 agree | Prithvi map |
| `all` | all four | | |

**Shared cleaning** (identical in Python and IDL):
1. Water mask (MNDWI > 0.20 on both dates).
2. 1-pixel closing.
3. Patches < 50 ha removed.
4. Largest burn kept. Consensus also keeps patches within 1 km.
5. Holes filled.

```idl
cd, 'C:\Users\yrghimire\Chapter\conferences\asprs\asrps_geochallenge\03_envi_workflows'
.compile burn_pipeline_envi
burn_pipeline_envi, 'pine_gulch_2020', METHOD='all'
```

ENVI task version: `BurnPerimeter.task` (inputs FIRE, METHOD; output SUMMARY).

Outputs go to `03_envi_workflows\outputs\<fire>\<method>\`:
- `score.tif`
- `burn_perimeter.tif`
- `<fire>_<method>_perimeter.shp`

A row is also added to `outputs\envi_results.csv` (acres, IoU, F1, …).

## Files

| File | Role |
|---|---|
| `burn_from_images.pro` + `BurnPerimeterFromImages.task` | A: two images → polygon + acres |
| `burn_pipeline_envi.pro` | B: full pipeline; also holds the shared helpers (Otsu, grow, clean) |
| `burn_perimeter_task.pro` + `BurnPerimeter.task` | B as an ENVI task |
| `burn_dnbr_envi.pro` | first dNBR-only version (reference) |
