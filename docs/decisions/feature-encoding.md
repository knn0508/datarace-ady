# Feature encoding: leave-window-out profiles (Agent 02)

`src/features/build.py::build_features(df, origin)` hides every target with trip_date > origin,
then builds shrunk target encodings (train_n x segment x dow/month levels, empirical-Bayes,
K=5) from history only.

- **Rows with trip_date <= origin (training rows):** every group sum/count excludes history rows
  of the same group within +-WINDOW (60) days of the row's date. This removes the row's own trip,
  its neighbouring days and same-month neighbours, so the nearest known day is ~horizon days
  away, as for validation/test rows. (Whole-trip and leave-one-row-out both left train/val
  mismatch; fold A suffered.)
- **Rows with trip_date > origin (val/test):** nothing is excluded; they see the full history
  <= origin. This holds for the final fit (origin 2026-02-28): test rows get full history, the
  training rows get leave-window-out.
- Other features: last-year same day (364 d) and +-7 d window, YoY ratio / recent level (per train,
  56-d window anchored at origin for val/test rows and at trip_date-60d for training rows, so no own-trip leak; yoy is mostly NaN in fold A because there is little history a year earlier),
  static columns, horizon, and Agent 01's date-only calendar (`cal_*`).
- Test: `tests/test_features_leak.py` (post-origin targets perturbed -> features unchanged).
