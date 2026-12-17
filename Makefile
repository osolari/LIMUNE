PY ?= python3
export PYTHONPATH := $(CURDIR)/src

.PHONY: test lint data jobs ranks logo clean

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

logo:
	$(PY) docs/assets/make_logo.py
	rsvg-convert -w 512 docs/assets/limune-logo.svg -o docs/assets/limune-logo.png
	rsvg-convert -w 1560 docs/assets/limune-wordmark.svg -o docs/assets/limune-wordmark.png

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
