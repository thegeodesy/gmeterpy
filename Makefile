PYTHON ?= 3.14
BIN := .venv/bin

.PHONY: help setup lint test check docs build

help:
	@echo "make setup  Create or reuse .venv, install dependencies and enable pre-commit"
	@echo "make lint   Check code style and citation metadata"
	@echo "make test   Run the package and release validation tests"
	@echo "make check  Run lint and test"
	@echo "make docs   Build HTML documentation and run doctests"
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
	$(BIN)/python -m sphinx -W -b doctest docs docs/_build/doctest

build:
	$(BIN)/python -m build --installer uv
	$(BIN)/twine check --strict dist/*
	$(BIN)/check-wheel-contents dist/*.whl
