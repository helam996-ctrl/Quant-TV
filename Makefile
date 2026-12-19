.PHONY: check test lint build

check:
	python3.11 scripts/check.py

test:
	python3.11 -m pytest -q tests/test_phase*.py tests/ui
