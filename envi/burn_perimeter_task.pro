;+
; ENVI task wrapper around burn_pipeline_envi (used by BurnPerimeter.task, ENVI Toolbox and
; ENVI Agent). FIRE = fire id (folder name in 01_data\raw), METHOD = dnbr | lgbm | prithvi | consensus | all.
; SUMMARY returns one line per method (threshold, acres, IoU).
;-
pro burn_perimeter_task, FIRE=fire, METHOD=method, SUMMARY=summary
  compile_opt idl2
  if n_elements(method) eq 0 then method = 'dnbr'
  burn_pipeline_envi, fire, METHOD=method, RESULT=res
  summary = strjoin(res, string(10b))
end
