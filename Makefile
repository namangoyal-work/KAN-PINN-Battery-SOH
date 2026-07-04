# Developer shortcuts. Run `make help` for a list.
.PHONY: help install install-dev lint format test coverage clean

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install: ## Install runtime dependencies
	pip install -r requirements.txt

install-dev: install ## Install dev tools and pre-commit hooks
	pip install -r requirements-dev.txt
	pre-commit install

lint: ## Run linter and format check (same as CI)
	ruff check .
	ruff format --check .

format: ## Auto-fix lint issues and reformat
	ruff check --fix .
	ruff format .

test: ## Run unit tests
	pytest

coverage: ## Run tests with the CI coverage gate
	pytest --cov=src --cov-report=term-missing --cov-fail-under=85

clean: ## Remove caches and generated artifacts
	rm -rf .pytest_cache .ruff_cache .coverage model evaluation_plot.png
	find . -type d -name __pycache__ -exec rm -rf {} +
