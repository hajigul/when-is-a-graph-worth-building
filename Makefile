.PHONY: help setup test lint quick bench report serve demo clean

help:
	@echo "setup   create .venv and install"
	@echo "test    run the test suite"
	@echo "lint    run ruff"
	@echo "quick   two-minute sweep, then fit and report"
	@echo "bench   the full sweep reported in the README"
	@echo "serve   start the web app at http://127.0.0.1:8000"
	@echo "demo    rebuild Demo.html, the standalone single-file version"

setup:
	python3 -m venv .venv && ./.venv/bin/pip install --upgrade pip && ./.venv/bin/pip install -e ".[dev]"

test:
	./.venv/bin/pytest

lint:
	./.venv/bin/ruff check src tests

quick:
	./.venv/bin/graphdecide run --config configs/quick.yaml
	./.venv/bin/graphdecide fit --name quick
	./.venv/bin/graphdecide report --name quick

bench:
	./.venv/bin/graphdecide run --config configs/main.yaml
	./.venv/bin/graphdecide fit --name main
	./.venv/bin/graphdecide report --name main

demo:
	./.venv/bin/graphdecide export --file Demo.html

serve:
	./.venv/bin/graphdecide serve

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__ results/scratch
