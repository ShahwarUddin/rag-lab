# rag-lab: working conventions

## What this is
A reproducible lab for building and evaluating retrieval-augmented generation (RAG) pipelines: pluggable chunkers, embedders, retrievers, rerankers and generators, benchmarked on public datasets with retrieval and answer-quality metrics, plus an agentic RAG mode. See `ROADMAP.md` for the plan and current state.

## Stack and commands
- Python 3.12, `uv`, src layout (`src/rag_lab`), pydantic v2, typer CLI (`rag-lab`), pytest, ruff, mypy (strict).
- Install: `uv sync --all-groups`
- Lint: `uv run ruff check .` and `uv run ruff format --check .` (fix with `uv run ruff format .`)
- Types: `uv run mypy`
- Tests: `uv run pytest`
- CI (`.github/workflows/ci.yml`) runs exactly these; keep it green. `uv.lock` is committed; run `uv lock` after changing dependencies.

## Code conventions
- Every pipeline stage is a small protocol/ABC in `src/rag_lab/<stage>/base.py` with implementations beside it; register implementations in a simple registry so YAML configs can name them.
- Type hints everywhere, docstrings on public classes and functions, no bare `except`.
- Tests next to the behaviour: unit tests must run offline and fast (<10 s total) using tiny fixtures under `tests/fixtures/`; anything needing a model or an API key is marked `@pytest.mark.integration` and skipped by default.
- Keep modules small; prefer functions over frameworks; no global state.
- Results of experiments go under `runs/` (gitignored) as JSON + markdown; a summary table is copied into `README.md` only when it is final.

## Data and models (offline)
- The machine has no internet except PyPI. Hugging Face runs in offline mode; approved assets are in the local cache and resolve with `huggingface_hub.snapshot_download(repo_id, repo_type=..., local_files_only=True)`.
- Available: models `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3`, `intfloat/e5-large-v2`; datasets `BeIR/fiqa`, `BeIR/fiqa-qrels`, `BeIR/scifact`, `BeIR/scifact-qrels`.
- GPU: one CUDA device may be visible; always fall back to CPU when `torch.cuda.is_available()` is false, and keep batch sizes configurable.
- API keys come from `.env` (gitignored) via `python-dotenv`: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `COHERE_API_KEY`. Code must degrade gracefully when a key is absent.

## Git
- Conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `chore:`), imperative subject, body explains why.
- Small safe changes on `main`; features on `feat/<slug>` branches.
- The author of every commit and every line of text in this repository is Shahwar Uddin. No co-author trailers, no mention of assistants or AI tooling anywhere.
