# Agent 00 owns this file. Add the end-to-end `all` target once the pipeline exists:
#   make all  = raw data -> features -> models -> blend -> submission.csv -> validate
PY ?= python
SUB ?= artifacts/submissions/submission.csv

.PHONY: test validate
test:
	$(PY) -m pytest -q

validate:
	$(PY) scripts/validate_submission.py --test data/raw/test.csv --sub $(SUB)
