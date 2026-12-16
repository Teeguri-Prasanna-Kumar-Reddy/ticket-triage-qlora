PYTHON ?= python

.PHONY: data test lint

data:
	$(PYTHON) -m src.data_prep --config configs/train.yaml

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests

