PYTHON ?= 3.14
BIN := .venv/bin
DIST_DIR ?= dist

.PHONY: help setup lint test check docs build

help:
	@echo "make setup  Create or reuse .venv, install dependencies and enable pre-commit"
	@echo "make lint   Check code style and citation metadata"
	@echo "make test   Run the package and release validation tests"
	@echo "make check  Run lint and test"
	@echo "make docs   Render the README with Sphinx and test Python examples"
	@echo "make build  Build and validate the wheel and source distribution in dist/"

$(BIN)/python:
	uv venv --python $(PYTHON) .venv

setup: $(BIN)/python
	uv pip install --python $(BIN)/python -e ".[dev,docs]" cffconvert
	$(BIN)/pre-commit install

lint:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/cffconvert --validate

test:
	$(BIN)/python -m pytest
	$(BIN)/python -m unittest discover -s .github/scripts/tests -v

check: lint test

docs:
	$(BIN)/python -m sphinx -W --keep-going -b html docs docs/_build/html
	$(BIN)/python -m sphinx -W --keep-going -b doctest docs docs/_build/doctest
	$(BIN)/python -m pytest -q -o addopts= --doctest-modules src/gmeterpy

build:
	@set -eu; \
	mkdir -p "$(DIST_DIR)"; \
	stage=$$(mktemp -d "$(DIST_DIR)/.build.XXXXXXXX"); \
	trap 'rm -rf "$$stage"' EXIT; \
	$(BIN)/python -m build --installer uv --outdir "$$stage"; \
	$(BIN)/twine check --strict "$$stage"/*; \
	$(BIN)/check-wheel-contents "$$stage"/*.whl; \
	$(BIN)/python .github/scripts/validate_release.py gmeterpy --directory "$$stage"; \
	mv "$$stage"/*.whl "$$stage"/*.tar.gz "$(DIST_DIR)/"
