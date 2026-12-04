.PHONY: test all
PYTHON = python
test:
	$(PYTHON) -m pytest -q
all: test
	$(PYTHON) scripts/run_all.py

