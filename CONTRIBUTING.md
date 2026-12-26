# Contributing to rag-lab

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-groups      # or: make install
cp .env.example .env      # optional: API keys; code degrades gracefully without them
```

## Checks

CI (`.github/workflows/ci.yml`) runs exactly these commands; run them before every commit and never commit red.

| Purpose      | Command                                               | Make target  |
|--------------|-------------------------------------------------------|--------------|
| Lint         | `uv run ruff check .` and `uv run ruff format --check .` | `make lint`  |
| Format (fix) | `uv run ruff check --fix .` and `uv run ruff format .`   | `make fmt`   |
| Types        | `uv run mypy` (strict)                                | `make type`  |
| Tests        | `uv run pytest`                                       | `make test`  |
| Everything   | lint + types + tests                                  | `make check` |

Unit tests must run offline and fast (under 10 s total) using tiny fixtures in `tests/fixtures/`. Anything that needs a model download, a GPU or an API key is marked `@pytest.mark.integration` and is skipped by default.

## Dependencies

Add dependencies with `uv add` (or `uv add --dev` for tooling) and commit the updated `uv.lock`. Use well-known, maintained packages from PyPI only: no pre-releases, no git, URL or path sources.

## Branches

- Small, safe changes (docs, tests, refactors, bug fixes, CI fixes) go directly on `main`.
- New features, or changes touching more than about five files, go on a `feat/<slug>` branch created from `main` and are merged through a pull request.
- Never force-push or rewrite published history.

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/): `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`. Write the subject in the imperative mood ("add BM25 index", not "added") and use the body to explain *why* the change is needed. Keep commits to one logical unit each, and never commit secrets: keys live in `.env`, which is gitignored.

## Code conventions

- Each pipeline stage is a small protocol/ABC in `src/rag_lab/<stage>/base.py` with implementations beside it, registered by name so YAML configs can refer to them.
- Type hints everywhere, docstrings on public classes and functions, no bare `except`.
- Small modules, functions over frameworks, no global state.
- Prompts live in `src/rag_lab/<stage>/prompts/<name>_<version>.txt`. Never edit a released prompt in place: answers and judgements are cached by prompt version, not text. Add a new version file and pin it in `tests/fixtures/prompt_sha256.json` (`tests/test_prompt_files.py` fails on any change to a pinned file).
- Experiment outputs go under `runs/` (gitignored); copy a summary table into `README.md` only once it is final.
