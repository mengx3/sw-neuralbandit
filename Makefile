PY ?= python
WORKERS ?= 4

.PHONY: install test data smoke fast full figures-fast clean-smoke

install:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

test:
	$(PY) -m pytest -q

data:
	$(PY) scripts/prepare_data.py

smoke:
	$(PY) experiments/reproduce.py --scale smoke --workers 2
	$(PY) experiments/compare.py   --scale smoke --workers 2
	$(PY) experiments/analyze.py   --scale smoke --group reproduce
	$(PY) experiments/analyze.py   --scale smoke --group compare

fast:
	$(PY) experiments/reproduce.py --scale fast --workers $(WORKERS)
	$(PY) experiments/compare.py   --scale fast --workers $(WORKERS)
	$(PY) experiments/ablation.py  --which window budget iw propensity --scale fast --workers $(WORKERS)

full:
	$(PY) experiments/compare.py   --scale full --workers $(WORKERS)
	$(PY) experiments/reproduce.py --scale full --workers $(WORKERS)

figures-fast:
	for g in reproduce compare ablation_window ablation_budget ablation_iw ablation_propensity; do \
	  $(PY) experiments/analyze.py --scale fast --group $$g; done

clean-smoke:
	rm -rf results/runs/*_smoke results/figures/*_smoke_* results/tables/*_smoke*
