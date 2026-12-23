PY ?= python3
export PYTHONPATH := $(CURDIR)/src

.PHONY: test lint data jobs ranks experiments tables figures paper logo clean

test:
	$(PY) -m pytest

lint:
	ruff check src tests scripts bench/stats.py bench/extra_data.py

data:
	$(PY) scripts/fetch_data.py --set pilot

jobs:
	$(PY) scripts/make_jobs.py

ranks:
	$(PY) bench/stats.py

experiments:
	$(PY) scripts/paper_experiments.py fft roll digits novelty select --out results/paper

tables:
	$(PY) scripts/paper_tables.py --results results --out docs/manuscripts/limune-paper/tables

figures:
	$(PY) scripts/paper_figures.py all --results results/paper --results-root results \
		--ranks results/phase1/ranks71_published --out docs/manuscripts/limune-paper/figures

paper:
	$(MAKE) -C docs/manuscripts paper

logo:
	$(PY) docs/assets/make_logo.py
	rsvg-convert -w 512 docs/assets/limune-logo.svg -o docs/assets/limune-logo.png
	rsvg-convert -w 1560 docs/assets/limune-wordmark.svg -o docs/assets/limune-wordmark.png

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
