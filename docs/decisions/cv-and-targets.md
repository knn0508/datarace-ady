# Decision: validation protocol and target handling
- Forward-chaining folds A/B/C (src/common/cv.py); fold A (same season as test) counts double.
  Models are selected by the CV summary, not the public LB.
- Horizon split: near (<=46 days, ~public LB) vs far (>46 days, ~private LB) reported per fold.
- Target = occupancy as given; sample_weight = 1/n_segments; predictions clipped at >=0 only.
- Baseline (src/common/baseline.py): weighted historical mean per train_n x segment_order x dow.
  CV: A 0.1841, B 0.1539, C 0.2579, summary 0.1950. Every other model must beat this.
- Leakage: tests/test_leakage.py checks fit/features ignore rows and labels after the origin.

## Update 2026-11-27: selection on test trains; 709/710 regime
- Test contains only trains 27, 28, 709, 710, 731-734. Selection metric = CV restricted to these
  trains (`cv.fold_scores_tt`, `cv.TEST_TRAINS`; scoring filter only, never a fit input). Registry
  keeps the all-trains numbers, the notes column carries the test-trains-only summary.
- Down-weighting/excluding extra trains (71-74, 735, 736) in the fit is allowed as an experiment.
- 709/710 regime: the organiser note (reduced local cars Apr-Nov 2025) is the only regime
  information known before 2026-03-01. Data after Nov 2025 (occ ~.37-.7, rising in Jan-Feb 2026)
  is consistent with normal stock. Decision: reduced_stock flag = 1 for 2025-04-01..2025-11-30
  only, 0 otherwise INCLUDING the test months. Nothing about Mar-Jun 2026 stock may be assumed
  from outside the data.

## Decision: raw dep_hour is NOT a feature (2026-11-27)
- `departure_time` is derived from the last sold ticket, so in train it moves with demand
  (train 731: corr(trip dep time, trip mean occupancy) = +0.47). In test it is constant per train.
  CV rewards it (TT sum .1199 -> .1160) only because validation rows carry the same target-derived
  value; at test time that signal is absent. This is a target proxy, not a legitimate feature.
- Use `dep_hour_mode` (per-train mode, same in train and test) only. Extra trains stay in the fit
  (excluding them: TT sum .1303 vs .1199).
