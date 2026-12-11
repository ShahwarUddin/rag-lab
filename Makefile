.PHONY: install lint fmt type test check

install:
	uv sync --all-groups

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff check --fix .
	uv run ruff format .

type:
	uv run mypy

test:
	uv run pytest

check: lint type test
