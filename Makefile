# Catalog RAG — developer workflow.
# `make setup && make data && make app` is the happy path. CI runs `setup-ci`,
# `data`, `test`, `lint`. Uses a local .venv so nothing leaks into the system
# Python.

PY ?= python3.11
VENV := .venv
BIN := $(VENV)/bin

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

$(BIN)/python:
	$(PY) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip

.PHONY: setup
setup: $(BIN)/python ## Full local install (real transformer embeddings + dev tools)
	$(BIN)/pip install -e ".[st,llm,dev]"

.PHONY: setup-ci
setup-ci: $(BIN)/python ## Lean install for CI/tests (deterministic fallback embedder)
	$(BIN)/pip install -e ".[dev]"

.PHONY: data
data: ## Build the seeded synthetic catalog + precompute embeddings
	$(BIN)/python data/build_catalog.py

.PHONY: test
test: ## Run the test suite
	$(BIN)/python -m pytest

.PHONY: lint
lint: ## Lint with ruff
	$(BIN)/ruff check .

.PHONY: fmt
fmt: ## Auto-fix lint + format
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

.PHONY: app
app: ## Launch the Streamlit app (demo mode works with no API key)
	$(BIN)/streamlit run app/streamlit_app.py

.PHONY: clean
clean: ## Remove venv, caches, and generated data
	rm -rf $(VENV) .pytest_cache .ruff_cache **/__pycache__ \
		data/catalog.json data/embeddings.npz
