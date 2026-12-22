# Reproduction targets. On Windows without make, run the python commands directly.
PY ?= python

.PHONY: verify test queue-phase0 tables cmpb

# Recompute all metrics from saved predictions, rebuild tables and paper assets (CPU only)
verify:
	$(PY) scripts/verify.py

test:
	$(PY) -m pytest -q

# Resumable: re-running skips finished jobs and resumes interrupted training
queue-phase0:
	$(PY) scripts/run_queue.py configs/queues/phase0.yaml

tables:
	$(PY) scripts/make_table.py --split test
	$(PY) scripts/make_paper_assets.py

# Journal version (Computer Methods and Programs in Biomedicine); needs tectonic on PATH
cmpb:
	cd paper/cmpb && tectonic -X compile main.tex && tectonic -X compile supplementary.tex
	$(PY) scripts/check_cmpb.py
