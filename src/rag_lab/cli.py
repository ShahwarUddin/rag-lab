"""Command line entry point."""

from __future__ import annotations

import typer
from rich import print as rprint

from rag_lab import __version__

app = typer.Typer(help="Build, run and evaluate RAG pipelines.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """rag-lab: build, run and evaluate retrieval-augmented generation pipelines."""


@app.command()
def version() -> None:
    """Print the installed version."""
    rprint(f"rag-lab {__version__}")


if __name__ == "__main__":
    app()
