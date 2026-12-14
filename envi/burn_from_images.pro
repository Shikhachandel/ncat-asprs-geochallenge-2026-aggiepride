;+
; :Description:
;    Burn perimeter from TWO images (pre-fire and post-fire) - no Python, no download, no
;    training. For non-experts and organisers: open your own Sentinel-2 or Landsat images in
;    ENVI, run this task (Toolbox > AggiePride > Burn Perimeter From Images, ENVI Modeler, or
;    ENVI Agent), get a shapefile polygon and the burned acres.
;
;    Rules are the same as burn_pipeline_envi (tested on 10 fires):
;      dNBR = NBR_pre - NBR_post, minus its scene median (seasonal correction)
;      permanent water (MNDWI > 0.20 on both dates) removed
;      Otsu threshold clamped to 0.10-0.30, seed-and-grow down to threshold - 0.10
;      1-px closing -> patches < MIN_HA removed -> largest burn kept -> holes filled
;
; :Bands:
;    Found automatically from the images' wavelength metadata. Without it:
;      10 bands = Sentinel-2 (B02 B03 B04 B05 B06 B07 B08 B8A B11 B12), as written by our
;                 Python download;  12/13 bands = Sentinel-2 L2A full band set;
;      7 bands  = Landsat 8/9 Collection 2 surface reflectance (B1-B7).
;    Otherwise give GREEN_BAND, NIR_BAND, SWIR1_BAND, SWIR2_BAND (0-based).
;
; :Example (IDL console):
;    e = envi()
;    pre  = e.OpenRaster('C:\data\pre.tif')
;    post = e.OpenRaster('C:\data\post.tif')
;    burn_from_images, PRE_RASTER=pre, POST_RASTER=post, ACRES=ac, SUMMARY=s
;    print, s
;-


function bfi_band, r, target_um, given, std_index
  ; 0-based band index: keyword > wavelength metadata > standard band order
  compile_opt idl2
  if n_elements(given) gt 0 then return, long(given)
  catch, err
  if err eq 0 then begin
    wl = r.METADATA['wavelength']
    catch, /CANCEL
    if n_elements(wl) eq r.NBANDS then begin
      wl = float(wl)
      if max(wl) gt 100 then wl = wl / 1000.0          ; nm -> micrometres
      !null = min(abs(wl - target_um), i)
      if abs(wl[i] - target_um) lt 0.15 then return, i
    endif
  endif else catch, /CANCEL
  case r.NBANDS of
    10: return, std_index[0]
    12: return, std_index[1]
    13: return, std_index[2]
    7:  return, std_index[3]
    else: message, 'Cannot tell which band is which (' + strtrim(r.NBANDS, 2) + $
      ' bands, no wavelengths). Set GREEN_BAND, NIR_BAND, SWIR1_BAND and SWIR2_BAND.'
  endcase
end


function bfi_core, g0, n0, w0, s0, g1, n1, w1, s1, px_m, min_ha, NO_GROW=no_grow, $
  THRESHOLD=thr, OFFSET=offset, WATER_PCT=water_pct, VALID_PCT=valid_pct, DNBR=score
  ; pure IDL: band arrays (green, nir, swir1, swir2) before (0) and after (1) -> perimeter mask
  compile_opt idl2
  valid = finite(n0) and finite(s0) and finite(n1) and finite(s1) and $
    ((n0 + s0) ne 0) and ((n1 + s1) ne 0)
  water = (((g0 - w0) / (g0 + w0)) gt 0.20) and (((g1 - w1) / (g1 + w1)) gt 0.20)
  dnbr = (n0 - s0) / (n0 + s0) - (n1 - s1) / (n1 + s1)
  bad = where(~valid or water or ~finite(dnbr), nbad)
  if nbad gt 0 then dnbr[bad] = !values.f_nan
  water_pct = 100.0 * total(water and valid) / (total(valid) > 1)
  valid_pct = 100.0 * total(finite(dnbr)) / n_elements(dnbr)
  ok = where(finite(dnbr), nok)
  if nok lt 100 then message, 'Fewer than 100 usable pixels - check that the two images overlap.'
  offset = median(dnbr[ok])
  score = dnbr - offset
  t_raw = bpe_otsu((score[ok] > (-1.0)) < 1.5, -1.0, 1.5)
  thr = (t_raw > 0.10) < 0.30
  dims = size(score, /DIMENSIONS)
  burned = bytarr(dims)
  burned[ok] = score[ok] ge thr
  if ~keyword_set(no_grow) then begin
    low = (thr - 0.10) > 0.10
    if low lt thr then burned = bpe_grow(burned, score, low)
  endif
  return, bpe_clean(burned, px_m, min_ha, 0.0)
end


pro burn_from_images, PRE_RASTER=pre, POST_RASTER=post, MIN_HA=min_ha, NO_GROW=no_grow, $
  GREEN_BAND=gb, NIR_BAND=nb, SWIR1_BAND=w1b, SWIR2_BAND=s2b, REFL_OFFSET=refl_offset, $
  OUTPUT_VECTOR_URI=vec_uri, OUTPUT_RASTER_URI=ras_uri, ACRES=acres, SUMMARY=summary
  compile_opt idl2
  t0 = systime(/SECONDS)
  ; helper functions (Otsu, grow, clean) live in burn_pipeline_envi.pro
  !null = where(strupcase(routine_info(/FUNCTIONS)) eq 'BPE_CLEAN', nfound)
  if nfound eq 0 then resolve_routine, 'burn_pipeline_envi', /COMPILE_FULL_FILE
  if ~obj_valid(pre) || ~obj_valid(post) then message, 'Give PRE_RASTER and POST_RASTER.'
  if n_elements(min_ha) eq 0 then min_ha = 50.0
  if n_elements(refl_offset) eq 0 then refl_offset = 0.0
  e = envi(/CURRENT)

  ; ---- 1. put the pre-fire image on the post-fire grid (if they differ)
  if pre.NCOLUMNS ne post.NCOLUMNS || pre.NROWS ne post.NROWS then begin
    gt_ = ENVITask('BuildGridDefinitionFromRaster')
    gt_.INPUT_RASTER = post
    gt_.Execute
    pre = ENVISpatialGridRaster(pre, GRID_DEFINITION=gt_.OUTPUT_GRIDDEFINITION)
  endif

  ; ---- 2. bands (std index order: S2 10-band, S2 12-band, S2 13-band, Landsat 7-band)
  ig  = bfi_band(post, 0.56, gb,  [1, 2, 2, 2])
  in  = bfi_band(post, 0.865, nb, [6, 8, 8, 4])
  iw1 = bfi_band(post, 1.61, w1b, [8, 10, 11, 5])
  is2 = bfi_band(post, 2.19, s2b, [9, 11, 12, 6])
  g0 = float(pre.GetData(BANDS=ig)) - refl_offset  & n0 = float(pre.GetData(BANDS=in)) - refl_offset
  w0 = float(pre.GetData(BANDS=iw1)) - refl_offset & s0 = float(pre.GetData(BANDS=is2)) - refl_offset
  g1 = float(post.GetData(BANDS=ig)) - refl_offset & n1 = float(post.GetData(BANDS=in)) - refl_offset
  w1 = float(post.GetData(BANDS=iw1)) - refl_offset & s1 = float(post.GetData(BANDS=is2)) - refl_offset

  ; ---- 3. pixel size in metres (geographic grids converted at the image centre)
  sref = post.SPATIALREF
  px = abs((sref.PIXEL_SIZE)[0])
  if px lt 0.01 then begin                      ; degrees
    lat = 0.0
    catch, err
    if err eq 0 then begin
      sref.ConvertFileToMap, post.NCOLUMNS / 2.0, post.NROWS / 2.0, mx, my
      lat = my
    endif
    catch, /CANCEL
    px = px * 111320.0 * sqrt(cos(lat * !dtor) > 0.1)
  endif
  px_ha = px * px / 1.0e4

  ; ---- 4. map the burn
  perim = bfi_core(g0, n0, w0, s0, g1, n1, w1, s1, px, min_ha, NO_GROW=no_grow, $
    THRESHOLD=thr, OFFSET=off, WATER_PCT=wpct, VALID_PCT=vpct, DNBR=score)
  acres = total(perim, /DOUBLE) * px_ha * 2.47105d

  ; ---- 5. outputs: classification raster + shapefile
  if n_elements(ras_uri) eq 0 || ras_uri eq '' then ras_uri = e.GetTemporaryFilename('.dat')
  if n_elements(vec_uri) eq 0 || vec_uri eq '' then vec_uri = e.GetTemporaryFilename('.shp')
  meta = ENVIRasterMetadata()
  meta.AddItem, 'classes', 2
  meta.AddItem, 'class names', ['Unclassified', 'Burned']
  meta.AddItem, 'class lookup', [[0, 0, 0], [255, 0, 0]]
  meta.AddItem, 'band names', 'Burn perimeter'
  cls = ENVIRaster(byte(perim), URI=ras_uri, SPATIALREF=sref, METADATA=meta)
  cls.Save
  vec_ok = 0b
  catch, err
  if err eq 0 then begin
    tv = ENVITask('ClassificationToShapefile')
    tv.INPUT_RASTER = cls
    tv.OUTPUT_VECTOR_URI = vec_uri
    tv.Execute
    vec_ok = 1b
  endif
  catch, /CANCEL

  ; ---- 6. report (quality warnings a non-expert can act on)
  warn = []
  if vpct lt 70 then warn = [warn, 'only ' + strtrim(round(vpct), 2) + $
    '% of pixels usable (clouds/no-data) - use clearer images']
  if thr eq 0.10 || thr eq 0.30 then warn = [warn, 'automatic threshold hit its limit (' + $
    string(thr, FORMAT='(F4.2)') + ') - burn may be weak or the season changed; check the map']
  if acres lt 100 then warn = [warn, 'very small burn (< 100 acres) - check the images cover the fire']
  if wpct gt 30 then warn = [warn, 'more than 30% water in the scene']
  lines = ['Burned area (perimeter): ' + string(acres, FORMAT='(I0)') + ' acres (' + $
      string(acres / 2.47105d, FORMAT='(I0)') + ' ha)', $
    'Threshold (dNBR, seasonal-corrected): ' + string(thr, FORMAT='(F5.3)') + $
      '   scene median removed: ' + string(off, FORMAT='(F6.3)'), $
    'Usable pixels: ' + string(vpct, FORMAT='(F5.1)') + '%   permanent water: ' + $
      string(wpct, FORMAT='(F5.1)') + '%', $
    'Perimeter raster: ' + ras_uri, $
    'Perimeter polygon: ' + (vec_ok ? vec_uri : '(shapefile export failed - use the raster)'), $
    'Processing time: ' + string(systime(/SECONDS) - t0, FORMAT='(F6.1)') + ' s']
  if n_elements(warn) gt 0 then lines = [lines, 'WARNING: ' + warn] $
  else lines = [lines, 'Quality checks: OK']
  summary = strjoin(lines, string(10b))
  print, summary
end
