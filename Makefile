PYTHON ?= .venv/bin/python
PROFILE ?= development
export PYTHONPATH := src
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
CLI = $(PYTHON) -m ddtl.cli
.PHONY: setup test lint audit smoke analytical data reproduce benchmark monte-carlo figures manuscript-tables publication
setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements.lock
	.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
test:
	$(PYTHON) -m pytest -q
lint:
	$(PYTHON) -m ruff check src tests
audit:
	$(CLI) audit
smoke:
	$(CLI) smoke --profile smoke
analytical:
	$(CLI) analytical --profile $(PROFILE)
data:
	$(CLI) acquire
	$(CLI) validate-data
	$(CLI) harmonize
reproduce:
	$(CLI) historical --extended --profile $(PROFILE)
benchmark:
	$(CLI) benchmark --profile $(PROFILE)
monte-carlo:
	$(CLI) monte-carlo --profile $(PROFILE)
figures:
	$(CLI) figures --profile $(PROFILE)
manuscript-tables:
	$(CLI) manuscript-tables --profile $(PROFILE)
publication:
	$(MAKE) data
	$(MAKE) reproduce PROFILE=publication
	$(CLI) analytical --profile publication
	$(CLI) monte-carlo --profile publication
	$(CLI) full-cdf --profile publication
	$(CLI) benchmark --profile publication
	$(CLI) train --profile publication
	$(CLI) benchmark-models --profile publication --models majority prevalence tree rf mlp stack
	$(CLI) calibration --profile publication
	$(CLI) optimize --profile publication
	$(CLI) internal --profile publication
	$(CLI) ablation --profile publication
	$(CLI) stress --profile publication
	$(CLI) demographics --profile publication
	$(CLI) duplicate-sensitivity --profile publication
	$(CLI) feature-sensitivity --profile publication
	$(CLI) explain --profile publication
	$(CLI) reliance --profile publication
	$(CLI) comorbidity --profile publication
	$(CLI) survey --profile publication
	$(CLI) survey-joint --profile publication
	$(CLI) figures --profile publication
	$(CLI) manuscript-tables --profile publication
