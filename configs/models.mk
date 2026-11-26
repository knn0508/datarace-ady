# Final model list. Each target writes artifacts/oof|test/<name>.parquet and a registry row.
# Add 03's GBM commands and 05's blend entry once they are final (marked TODO).
MODEL_TARGETS = m_baseline m_alt_routed_v2 m_alt_two_stage

m_baseline:
	$(PY) scripts/run_baseline.py
m_alt_two_stage:
	$(PY) -m src.models.alt.run_cv alt_two_stage two_stage
m_alt_routed_v2:
	$(PY) -m src.models.alt.run_cv alt_routed_v2 routed

# TODO(03): m_lgbm / m_xgb / m_cat (python -m src.models.gbm.run_cv <name> <kind>, TUNED=1, fixed seeds)
# TODO(05): BLEND_CMD must write $(SUB) (artifacts/submissions/submission.csv) from OOF/test artifacts
BLEND_CMD = @echo "TODO(05): blend entry point not wired yet" && false
