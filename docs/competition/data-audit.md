# Data audit (Agent 01) — aggregates only
- id = train_n_tripdate_from_to parses 100% (train & test); no duplicate ids; no nulls.
- rows per trip == n_segments for every trip; n_segments constant within trip; capacity constant per train_n and identical in train/test; segment_order -> from-station unique per train_n.
- Train: 3353 trips / 14 trains; test: 807 trips / 8 trains (27,28,709,710,731-734). Extra trains 71-74,735,736 are train-only (flag `is_extra`). No unseen stations/routes in test.
- No missing days after 2024-06-14. Trips/day: train mean 4.9 (1..10), test 6.6 (6..8) -> test has fewer extra trains, regular service only.
- occupancy: mean .593, no zeros, no negatives, max 2.36, 1.55% of rows > 1.
- Trains 27/28 (Ganja-Qabala): only 48 trips each in train (from 2026-01-12), mean occ ~.20, but 122 trips each in test -> big risk for wRMSE, little history.
- 709/710 weekend/holiday only (196/198 train trips, 38/37 test trips).
- Extra-train (demand-peak) days: data/processed/peak_days.parquet (train period only; never in test).
- Drift: train occupancy by quarter .53-.68; 2025Q4/2026Q1 lower (.52/.53) while extra trains were frequent in 2025-10..12 (44/34/24 trips/month) -> level shift risk; 731-734 route extended to Gazakh from 2025-06-15 (13 segments vs 12).
- Adversarial validation not run yet: dates make train/test trivially separable; useful check is on non-date features (planned).
# Files
src/data/load.py (load_train/load_test, cached in data/interim), src/data/calendar.py -> data/processed/calendar.parquet (2024-01-01..2026-06-30), peak_days.parquet.
