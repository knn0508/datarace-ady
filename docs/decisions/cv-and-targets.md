# Decision: validation protocol and target handling
- Forward-chaining folds A/B/C (src/common/cv.py); fold A (same season as test) counts double.
  Models are selected by the CV summary, not the public LB.
- Horizon split: near (<=46 days, ~public LB) vs far (>46 days, ~private LB) reported per fold.
- Target = occupancy as given; sample_weight = 1/n_segments; predictions clipped at >=0 only.
- Baseline (src/common/baseline.py): weighted historical mean per train_n x segment_order x dow.
  CV: A 0.1841, B 0.1539, C 0.2579, summary 0.1950. Every other model must beat this.
- Leakage: tests/test_leakage.py checks fit/features ignore rows and labels after the origin.
