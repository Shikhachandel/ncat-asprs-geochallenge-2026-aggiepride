;+
; :Description:
;    ENVI/IDL version of the AggiePride burn-perimeter pipeline. Same inputs, same rules and
;    same outputs as the Python pipeline, run from ENVI:
;
;      METHOD='dnbr'     dNBR -> minus scene median -> Otsu (0.10-0.30)        (pure ENVI/IDL)
;      METHOD='lgbm'     LightGBM probability (Python model, called from IDL) -> Otsu (0.2-0.8)
;      METHOD='prithvi'  Prithvi-EO-2.0 probability (GPU, called from IDL)    -> 0.5
;      METHOD='consensus' burned only where dNBR AND Prithvi (P >= 0.5) agree
;      METHOD='all'      all four, one summary table
;
;    Every method then goes through the SAME cleaning, written in IDL:
;      water mask (MNDWI > 0.20 on both dates) -> closing (1 px) -> patches < 50 ha removed
;      -> largest burn only (consensus: + patches within 1 km) -> holes filled -> polygon
;
; :How to run (IDL Workbench "ENVI>" prompt, or the IDL console in VS Code):
;    cd, 'C:\Users\yrghimire\Chapter\conferences\asprs\asrps_geochallenge\03_envi_workflows'
;    burn_pipeline_envi, 'pine_gulch_2020'                    ; dNBR (default)
;    burn_pipeline_envi, 'pine_gulch_2020', METHOD='all'      ; dNBR + LightGBM + Prithvi
;    burn_pipeline_envi, 'first_point_2026', METHOD='lgbm'
;
; :Keywords:
;    METHOD     'dnbr' (default), 'lgbm', 'prithvi' or 'all'
;    RERUN      re-run the Python model even if its probability map already exists
;    NO_GROW    switch off dNBR seed-and-grow (default on: threshold-0.10, never below 0.10)
;    HEADLESS   run ENVI without its window (used by ENVI Agent / scripts)
;    MIN_HA     smallest burn patch kept, hectares (default 50)
;    LINK_M     patches closer than this to the main burn are kept, metres (default 0 =
;               largest burn only; consensus uses 1000). Tested on 10 fires (cleaning_test.csv)
;    ROOT       team folder (default: the folder above 03_envi_workflows)
;    CONDA      path to conda.exe (default: CONDA_EXE environment variable, then miniconda3)
;    RESULT     (output) one line per method: method, threshold, acres, IoU
;
; :Outputs:
;    03_envi_workflows\outputs\<fire>\<method>\
;        score.tif               dNBR or probability used
;        burn_perimeter.tif      1 = inside perimeter (ENVI raster, also .dat)
;        <fire>_<method>_perimeter.shp / .gpkg / .geojson   polygon with acres
;    03_envi_workflows\outputs\envi_results.csv   one row per run (appended)
;-


;----------------------------------------------------------------------------- pure IDL helpers
function bpe_otsu, v, lo, hi
  ; Otsu threshold of the values v, searched between lo and hi
  compile_opt idl2
  h = histogram(v, MIN=lo, MAX=hi, NBINS=256, LOCATIONS=x)
  c = x + (x[1] - x[0]) / 2.0
  p = double(h) / (total(h) > 1)
  w0 = total(p, /CUMULATIVE)
  m = total(p * c, /CUMULATIVE)
  mt = m[-1]
  den = w0 * (1d - w0)
  sb = dblarr(n_elements(c))
  good = where(den gt 0, ng)
  if ng gt 0 then sb[good] = (mt * w0[good] - m[good])^2 / den[good]
  !null = max(sb, imax)
  return, float(c[imax])
end


function bpe_fill_holes, mask
  ; holes = background regions that do not touch the image edge
  compile_opt idl2
  dims = size(mask, /DIMENSIONS)
  bg = bytarr(dims[0] + 4, dims[1] + 4)
  bg[1:-2, 1:-2] = 1b
  bg[2:-3, 2:-3] = mask eq 0
  lab = label_region(bg, /ALL_NEIGHBORS, /ULONG)
  outside = lab[1, 1]
  inner = lab[2:-3, 2:-3]
  return, byte(mask or ((inner gt 0) and (inner ne outside)))
end


function bpe_clean, burned, px_m, min_ha, link_m, CLEAN=clean
  ; burned: byte mask. Returns the outer perimeter mask; CLEAN = burned pixels kept (no holes filled)
  compile_opt idl2
  dims = size(burned, /DIMENSIONS)
  px_ha = (px_m * px_m) / 1.0e4
  ; closing with a 1-pixel disk joins 1-pixel gaps (same as the Python pipeline)
  kc = [[0b, 1b, 0b], [1b, 1b, 1b], [0b, 1b, 0b]]
  b = bytarr(dims[0] + 4, dims[1] + 4)
  b[2:-3, 2:-3] = burned gt 0
  b = (erode(dilate(b, kc), kc))[2:-3, 2:-3] or (burned gt 0)   ; closing = dilate then erode
  pad = bytarr(dims[0] + 2, dims[1] + 2)
  pad[1:-2, 1:-2] = b
  lab = (label_region(pad, /ALL_NEIGHBORS, /ULONG))[1:-2, 1:-2]
  hist = histogram(lab, MIN=0, REVERSE_INDICES=ri)
  keep = bytarr(n_elements(hist))
  big = where(hist ge ceil(min_ha / px_ha), nbig)
  if nbig gt 0 then keep[big] = 1b
  keep[0] = 0b
  clean = bytarr(dims)
  if total(keep) eq 0 then return, clean
  sizes = hist * keep
  !null = max(sizes, ilarge)
  if link_m le 0 then begin                 ; largest burn only
    clean[ri[ri[ilarge]:ri[ilarge + 1] - 1]] = 1b
    return, bpe_fill_holes(clean)
  endif
  ; main fire zone = largest patch dilated by link_m (on a 10x coarser grid = fast)
  f = 10
  r = (ceil(link_m / (px_m * f)) > 1)
  nsx = (dims[0] / f) > 1 & nsy = (dims[1] / f) > 1
  main = bytarr(dims)
  main[ri[ri[ilarge]:ri[ilarge + 1] - 1]] = 1b
  sx = (nsx * f) < dims[0] & sy = (nsy * f) < dims[1]
  small = rebin(float(main[0:sx - 1, 0:sy - 1]), nsx, nsy) gt 0
  k = shift(dist(2 * r + 1), r, r) le r
  zone = bytarr(dims)
  zone[0:sx - 1, 0:sy - 1] = rebin(dilate(byte(small), k), sx, sy, /SAMPLE)
  for i = 1L, n_elements(hist) - 1 do begin
    if keep[i] eq 0 then continue
    idx = ri[ri[i]:ri[i + 1] - 1]
    if max(zone[idx]) gt 0 then clean[idx] = 1b
  endfor
  return, bpe_fill_holes(clean)
end


function bpe_metrics, perim, ref, px_ha
  ; IoU, F1, precision, recall, missed / false acres against the official perimeter mask
  compile_opt idl2
  a = perim gt 0 & b = ref gt 0
  tp = total(a and b, /DOUBLE) & fp = total(a and ~b, /DOUBLE) & fn = total(~a and b, /DOUBLE)
  ac = px_ha * 2.47105d
  return, {iou: tp / ((tp + fp + fn) > 1), f1: 2 * tp / ((2 * tp + fp + fn) > 1), $
    precision: tp / ((tp + fp) > 1), recall: tp / ((tp + fn) > 1), $
    missed_acres: fn * ac, false_acres: fp * ac}
end


;----------------------------------------------------------------------------- seed-and-grow
function bpe_grow, seed, score, low
  ; keep pixels with score >= low that are connected to a seed pixel (hysteresis / paint bucket)
  compile_opt idl2
  dims = size(seed, /DIMENSIONS)
  cand = bytarr(dims)
  ok = where(finite(score), nok)
  if nok gt 0 then cand[ok] = score[ok] ge low
  pad = bytarr(dims[0] + 2, dims[1] + 2)
  pad[1:-2, 1:-2] = cand
  lab = (label_region(pad, /ALL_NEIGHBORS, /ULONG))[1:-2, 1:-2]
  hit = bytarr(max(lab) + 1)
  is = where(seed and cand, ns)
  if ns gt 0 then hit[lab[is]] = 1b
  hit[0] = 0b
  return, byte(hit[lab] or seed)
end


;----------------------------------------------------------------------------- paths
function bpe_j, parts
  ; join path parts with the system separator (\ on Windows)
  compile_opt idl2
  return, strjoin(parts, path_sep())
end


;----------------------------------------------------------------------------- Python calls
function bpe_conda, conda
  compile_opt idl2
  if n_elements(conda) gt 0 && file_test(conda) then return, conda
  c = getenv('CONDA_EXE')
  if c ne '' && file_test(c) then return, c
  home = getenv('USERPROFILE')
  foreach cand, home + ['\AppData\Local\miniconda3\Scripts\conda.exe', $
    '\miniconda3\Scripts\conda.exe', '\anaconda3\Scripts\conda.exe', $
    '\AppData\Local\anaconda3\Scripts\conda.exe'] do if file_test(cand) then return, cand
  return, ''
end


function bpe_python, conda, env, code_dir, args, LOG=log
  ; runs: conda run -n <env> python <args>   inside the code folder; returns exit status
  compile_opt idl2
  if conda eq '' then begin
    print, '  !! conda.exe not found - pass CONDA=''<path to conda.exe>'''
    return, -1
  endif
  cmd = 'cd /d "' + code_dir + '" && "' + conda + '" run --no-capture-output -n ' + env + $
    ' python ' + args
  print, '  $ conda run -n ' + env + ' python ' + args
  spawn, cmd, out, err, EXIT_STATUS=st, /HIDE
  log = [out, err]
  keep = where(strtrim(log, 2) ne '', nk)
  if nk gt 0 then for i = (nk - 8) > 0, nk - 1 do print, '    | ' + log[keep[i]]
  return, st
end


;----------------------------------------------------------------------------- ENVI helpers
pro bpe_save, e, data, uri_noext, sref
  ; ENVI raster (.dat) + GeoTIFF copy; replaces earlier files of the same name
  compile_opt idl2
  foreach ext, ['.dat', '.hdr', '.tif', '.dat.enp'] do $
    if file_test(uri_noext + ext) then file_delete, uri_noext + ext, /QUIET
  r = ENVIRaster(data, URI=uri_noext + '.dat', SPATIALREF=sref)
  r.Save
  r.Export, uri_noext + '.tif', 'TIFF'
  r.Close
end


pro bpe_close_outputs, e, out
  ; close rasters from an earlier run that are still open in ENVI (so files can be replaced)
  compile_opt idl2
  catch, err
  if err ne 0 then begin
    catch, /CANCEL
    return
  endif
  foreach d, e.Data.Get() do if obj_valid(d) && isa(d, 'ENVIRaster') then $
    if strpos(strlowcase(d.URI), strlowcase(out)) eq 0 then d.Close
  catch, /CANCEL
end


pro bpe_show, e, post, perim_tif
  ; display post-fire image + perimeter in the ENVI window (skipped when headless)
  compile_opt idl2
  catch, err
  if err ne 0 then begin
    catch, /CANCEL
    return
  endif
  view = e.GetView()
  if ~obj_valid(view) then return
  !null = view.CreateLayer(post, BANDS=[9, 6, 2])
  !null = view.CreateLayer(e.OpenRaster(perim_tif))
  catch, /CANCEL
end


;----------------------------------------------------------------------------- main
pro burn_pipeline_envi, fire, METHOD=method, RERUN=rerun, HEADLESS=headless, MIN_HA=min_ha, $
  LINK_M=link_m, ROOT=root, CONDA=conda, RESULT=result, NO_GROW=no_grow
  compile_opt idl2
  if n_elements(fire) eq 0 then fire = 'pine_gulch_2020'
  if n_elements(method) eq 0 then method = 'dnbr'
  if n_elements(min_ha) eq 0 then min_ha = 50.0
  if n_elements(link_m) eq 0 then link_m = 0.0
  if n_elements(root) eq 0 then begin
    here = file_dirname(routine_filepath('burn_pipeline_envi'))
    root = file_dirname(here)
  endif
  method = strlowcase(method)
  methods = method eq 'all' ? ['dnbr', 'lgbm', 'prithvi', 'consensus'] : [method]

  sep  = path_sep()
  raw  = bpe_j([root, '01_data', 'raw', fire, ''])
  proc = bpe_j([root, '01_data', 'processed', fire, ''])
  code = bpe_j([root, '02_code', 'burn_perimeter'])
  outf = bpe_j([root, '03_envi_workflows', 'outputs', fire, ''])
  csv  = bpe_j([root, '03_envi_workflows', 'outputs', 'envi_results.csv'])
  if ~file_test(raw + 's2_post.tif') then message, 'No imagery for ' + fire + $
    '. Download it first:  python run.py prepare configs/' + fire + '.yaml'
  cfg = file_test(bpe_j([code, 'configs', fire + '.yaml'])) ? 'configs/' + fire + '.yaml' : $
    'configs/training/' + fire + '.yaml'

  e = envi(/CURRENT)
  if ~obj_valid(e) then e = keyword_set(headless) ? envi(/HEADLESS) : envi()

  ; ---- 1. Sentinel-2 bands (order B02 B03 B04 B05 B06 B07 B08 B8A B11 B12; 0-based index)
  print, '== ' + fire + '  [reading Sentinel-2 pre/post composites]'
  pre  = e.OpenRaster(raw + 's2_pre.tif')
  post = e.OpenRaster(raw + 's2_post.tif')
  n0 = float(pre.GetData(BANDS=6))  & s0 = float(pre.GetData(BANDS=9))
  n1 = float(post.GetData(BANDS=6)) & s1 = float(post.GetData(BANDS=9))
  g0 = float(pre.GetData(BANDS=1))  & w0 = float(pre.GetData(BANDS=8))
  g1 = float(post.GetData(BANDS=1)) & w1 = float(post.GetData(BANDS=8))
  sref = post.SPATIALREF
  px_m = abs((sref.PIXEL_SIZE)[0])
  px_ha = px_m * px_m / 1.0e4
  dims = size(n1, /DIMENSIONS)

  ; ---- 2. permanent water (MNDWI > 0.20 on both dates) + valid pixels
  water = (((g0 - w0) / (g0 + w0)) gt 0.20) and (((g1 - w1) / (g1 + w1)) gt 0.20)
  dnbr = (n0 - s0) / (n0 + s0) - (n1 - s1) / (n1 + s1)
  iw = where(water, nw)
  if nw gt 0 then dnbr[iw] = !values.f_nan
  print, '  permanent water: ', 100.0 * nw / n_elements(water), ' %', FORMAT='(A,F5.1,A)'

  ; reference (official perimeter rasterised by the Python pipeline, same grid)
  ref = !null
  if file_test(proc + bpe_j(['labels', 'reference_mask.tif'])) then begin
    rr = e.OpenRaster(proc + bpe_j(['labels', 'reference_mask.tif']))
    rd = rr.GetData()
    rr.Close                               ; release the file so Python can rewrite it later
    if array_equal(size(rd, /DIMENSIONS), dims) then ref = rd gt 0
  endif

  conda_exe = bpe_conda(conda)
  bpe_close_outputs, e, outf
  result = []

  foreach m, methods do begin
    print, ''
    print, '-- method: ' + m
    od = outf + m + sep
    file_mkdir, od
    score = !null & thr = !values.f_nan & met = !null

    case m of
      'dnbr': begin
        ok = where(finite(dnbr), nok)
        offset = median(dnbr[ok])
        score = dnbr - offset
        t_raw = bpe_otsu((score[ok] > (-1.0)) < 1.5, -1.0, 1.5)
        thr = (t_raw > 0.10) < 0.30
        print, '  dNBR offset (scene median) = ', offset, '   Otsu = ', t_raw, ' -> used ', thr, $
          FORMAT='(A,F6.3,A,F6.3,A,F6.3)'
      end
      'lgbm': begin
        prob = proc + bpe_j(['prediction', 'burn_probability.tif'])
        model = bpe_j([code, 'models', 'lgbm_training_fires.joblib'])
        if ~file_test(model) then begin
          print, '  !! no trained LightGBM model (' + model + ') - run run_all_methods.py once'
        endif else if keyword_set(rerun) || ~file_test(prob) then begin
          !null = bpe_python(conda_exe, 'burnmap', code, 'run.py predict ' + cfg + $
            ' --model models/lgbm_training_fires.joblib --skip-download')
        endif
        if file_test(prob) then begin
          pr = e.OpenRaster(prob) & score = float(pr.GetData()) & pr.Close
          if nw gt 0 then score[iw] = !values.f_nan
          ok = where(finite(score), nok)
          t_raw = bpe_otsu(score[ok], 0.0, 1.0)
          thr = (t_raw > 0.2) < 0.8
          print, '  probability Otsu = ', t_raw, ' -> used ', thr, FORMAT='(A,F6.3,A,F6.3)'
        endif
      end
      'prithvi': begin
        prob = proc + bpe_j(['prediction', 'prithvi_probability.tif'])
        if keyword_set(rerun) || ~file_test(prob) then $
          !null = bpe_python(conda_exe, 'prithvi312', code, 'prithvi_run.py zeroshot ' + cfg)
        if file_test(prob) then begin
          pr = e.OpenRaster(prob) & score = float(pr.GetData()) & pr.Close
          if nw gt 0 then score[iw] = !values.f_nan
          thr = 0.5
          print, '  Prithvi zero-shot probability, threshold 0.5'
        endif
      end
      'consensus': begin
        prob = proc + bpe_j(['prediction', 'prithvi_probability.tif'])
        if keyword_set(rerun) || ~file_test(prob) then $
          !null = bpe_python(conda_exe, 'prithvi312', code, 'prithvi_run.py zeroshot ' + cfg)
        if file_test(prob) then begin
          pr = e.OpenRaster(prob) & pz = float(pr.GetData()) & pr.Close
          ok = where(finite(dnbr), nok)
          offset = median(dnbr[ok])
          score = dnbr - offset
          t_raw = bpe_otsu((score[ok] > (-1.0)) < 1.5, -1.0, 1.5)
          thr = (t_raw > 0.10) < 0.30
          print, '  consensus: dNBR (threshold ', thr, ', seed-and-grow) AND Prithvi P >= 0.5', $
            FORMAT='(A,F5.3,A)'
        endif
      end
      else: print, '  !! unknown method ' + m + $
        " (use 'dnbr', 'lgbm', 'prithvi', 'consensus' or 'all')"
    endcase

    if n_elements(score) eq 0 then begin
      print, '  skipped: no score for this method'
      result = [result, string(m, FORMAT='(A-9)') + '  not available']
      continue
    endif

    ; ---- 3. same cleaning for every method
    burned = bytarr(dims)
    ok = where(finite(score), nok)
    burned[ok] = score[ok] ge thr
    if (m eq 'dnbr' || m eq 'consensus') && ~keyword_set(no_grow) then begin
      low = (thr - 0.10) > 0.10           ; same rule as the Python pipeline (grow_delta 0.10)
      if low lt thr then begin
        burned = bpe_grow(burned, score, low)
        print, '  seed-and-grow: seeds >= ', thr, ', grown to connected >= ', low, $
          FORMAT='(A,F5.3,A,F5.3)'
      endif
    endif
    if m eq 'consensus' then begin
      pv = where(~finite(pz) or (pz lt 0.5), npv)
      if npv gt 0 then burned[pv] = 0b
    endif
    lk = m eq 'consensus' ? 1000.0 : link_m   ; consensus: tested with 1 km linking
    perim = bpe_clean(burned, px_m, min_ha, lk, CLEAN=clean)
    acres = total(perim, /DOUBLE) * px_ha * 2.47105d
    acres_burned = total(burned and perim, /DOUBLE) * px_ha * 2.47105d

    ; ---- 4. save rasters + polygon
    bpe_save, e, score, od + 'score', sref
    bpe_save, e, perim, od + 'burn_perimeter', sref
    stem = od + fire + '_' + m + '_perimeter'
    !null = bpe_python(conda_exe, 'burnmap', code, '-m burnmap.envi_bridge polygonize "' + $
      od + 'burn_perimeter.tif" "' + stem + '" ' + fire + ' ' + m + ' ' + $
      strtrim(string(thr, FORMAT='(F6.3)'), 2))

    ; ---- 5. report
    line = string(m, thr, long(round(acres)), long(round(acres_burned)), $
      FORMAT='(A-9,"  threshold ",F6.3,"  perimeter ",I9," ac   burned (no islands) ",I9," ac")')
    if n_elements(ref) gt 0 then begin
      met = bpe_metrics(perim, ref, px_ha)
      line += string(met.iou, met.f1, FORMAT='("   IoU ",F5.3,"  F1 ",F5.3)')
    endif
    print, '  ' + line
    result = [result, line]

    ; summary table (appended, one row per run)
    new = ~file_test(csv)
    openw, lun, csv, /GET_LUN, /APPEND
    if new then printf, lun, 'date,fire_id,method,threshold,perimeter_acres,burned_acres,' + $
      'iou,f1,precision,recall,missed_acres,false_acres'
    s = n_elements(met) eq 0 ? ',,,,,' : string(met.iou, met.f1, met.precision, met.recall, $
      long(round(met.missed_acres)), long(round(met.false_acres)), FORMAT='(4(F0.4,","),I0,",",I0)')
    printf, lun, systime(/UTC) + ',' + fire + ',' + m + ',' + $
      strtrim(string(thr, FORMAT='(F6.3)'), 2) + ',' + strtrim(long(round(acres)), 2) + ',' + $
      strtrim(long(round(acres_burned)), 2) + ',' + s
    free_lun, lun

    if m eq methods[-1] then bpe_show, e, post, od + 'burn_perimeter.tif'
  endforeach

  print, ''
  print, '=== ' + fire + ' : summary ==='
  foreach l, result do print, '  ' + l
  print, '  outputs: ' + outf
  print, '  table  : ' + csv
end
