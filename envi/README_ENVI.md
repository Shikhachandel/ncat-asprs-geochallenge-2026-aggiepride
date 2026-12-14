# ENVI / IDL pipeline: burn perimeter

The same workflow as the Python pipeline, run from **ENVI 6.3**. You can use it three ways:
the IDL console, an ENVI task, or ENVI Agent in VS Code.

| Method | Where it runs | Threshold | Needs |
|---|---|---|---|
| `dnbr` | ENVI/IDL only | Otsu on offset-corrected dNBR (0.10–0.30) | Sentinel-2 composites (`01_data\raw\<fire>`) |
| `lgbm` | IDL calls Python (`burnmap` env) | Otsu on probability (0.2–0.8) | trained model `02_code\burn_perimeter\models\lgbm_training_fires.joblib` |
| `prithvi` | IDL calls Python (`prithvi312` env, GPU) | 0.5 | Prithvi weights (downloaded once) |
| `all` | all three | as above | as above |

All methods share the same steps, written in IDL:
permanent-water mask (MNDWI > 0.20 on both dates), patches under 50 ha removed, the largest
burn and patches within 1 km kept, holes filled. The perimeter is scored against the official
perimeter when one exists (IoU, F1, missed and false acres).

## 1. IDL console (IDL Workbench `ENVI>` prompt, or IDL in VS Code)

Type each line on its own:
```idl
cd, 'C:\Users\yrghimire\Chapter\conferences\asprs\asrps_geochallenge\03_envi_workflows'
burn_pipeline_envi, 'pine_gulch_2020', METHOD='all'
burn_pipeline_envi, 'first_point_2026', METHOD='all'
```
Other options: `METHOD='dnbr'` (default), `'lgbm'`, `'prithvi'`; `/RERUN` re-runs the Python
model; `/HEADLESS` runs ENVI without its window.

## 2. ENVI task (same tool that ENVI Agent can call)

```idl
cd, 'C:\Users\yrghimire\Chapter\conferences\asprs\asrps_geochallenge\03_envi_workflows'
task = ENVITask('C:\Users\yrghimire\Chapter\conferences\asprs\asrps_geochallenge\03_envi_workflows\BurnPerimeter.task')
task.FIRE = 'pine_gulch_2020'
task.METHOD = 'all'
task.Execute
print, task.SUMMARY
```

## 3. ENVI Agent (VS Code chat)

Start IDL first (IDL icon in the left bar → Start IDL), choose the NV5 OpenAI model, then type:

> Change the IDL directory to C:\Users\yrghimire\Chapter\conferences\asprs\asrps_geochallenge\03_envi_workflows
> and run: burn_pipeline_envi, 'pine_gulch_2020', METHOD='all', /HEADLESS. Then show me the summary table.

If the agent asks before replacing files: it only replaces its own earlier results in
`03_envi_workflows\outputs\<fire>`, never the input data. Answer yes.

## Outputs

```
03_envi_workflows\outputs\
  envi_results.csv                      one row per run: method, threshold, acres, IoU, F1, ...
  <fire>\<method>\
     score.tif                          dNBR or probability that was thresholded
     burn_perimeter.tif (.dat)          1 = inside the perimeter
     <fire>_<method>_perimeter.shp      polygon with acres (also .gpkg, .geojson)
```

## Files in this folder

| File | Role |
|---|---|
| `burn_pipeline_envi.pro` | the pipeline (all methods) |
| `burn_perimeter_task.pro` + `BurnPerimeter.task` | ENVI task wrapper |
| `burn_dnbr_envi.pro` | first, dNBR-only version (kept for reference) |
