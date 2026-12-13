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


data_app = typer.Typer(help="Inspect retrieval datasets.", no_args_is_help=True)
app.add_typer(data_app, name="data")


@data_app.command("list")
def data_list() -> None:
    """List the dataset names that configs can refer to."""
    from rag_lab.datasets import available_datasets

    for name in available_datasets():
        rprint(name)


@data_app.command("stats")
def data_stats(
    name: str = typer.Argument(help="Dataset name, see `rag-lab data list`."),
    split: str = typer.Option("test", help="Qrels split to load."),
    limit: int | None = typer.Option(None, min=0, help="Keep at most this many queries."),
    corpus_limit: int | None = typer.Option(
        None, min=0, help="Shrink the corpus to this many documents (judged ones always kept)."
    ),
) -> None:
    """Load a dataset and print its size statistics."""
    from rag_lab.datasets import get_loader

    try:
        loader = get_loader(name)
    except KeyError as exc:
        raise typer.BadParameter(str(exc.args[0]), param_hint="NAME") from exc
    ds = loader.load(split=split, limit=limit, corpus_limit=corpus_limit)
    rprint(f"[bold]{ds.name}[/bold] ({ds.split})")
    for key, value in ds.stats().items():
        rprint(f"  {key}: {value}")


if __name__ == "__main__":
    app()
