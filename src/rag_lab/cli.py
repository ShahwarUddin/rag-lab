"""Command line entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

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


@app.command("run")
def run(
    config: Annotated[
        Path,
        typer.Option(exists=True, dir_okay=False, help="Experiment YAML, e.g. configs/rag_*.yaml."),
    ],
    limit: Annotated[
        int | None, typer.Option(min=0, help="Override the dataset query limit for a quick run.")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Override the config's output_dir.")
    ] = None,
    force: Annotated[
        bool, typer.Option(help="Re-run even if this config hash already has results.")
    ] = False,
) -> None:
    """Run a whole RAG experiment (retrieve, generate, judge) and write JSON + markdown."""
    from pydantic import ValidationError

    from rag_lab.experiment import ExperimentConfig, run_experiment, write_report
    from rag_lab.experiment.runner import run_directory

    try:
        cfg = ExperimentConfig.from_yaml(config)
    except ValidationError as exc:
        raise typer.BadParameter(str(exc), param_hint="--config") from exc
    updates: dict[str, object] = {}
    if limit is not None:
        updates["dataset"] = cfg.dataset.model_copy(update={"limit": limit})
    if output_dir is not None:
        updates["output_dir"] = output_dir
    cfg = ExperimentConfig.model_validate(cfg.model_copy(update=updates).model_dump())

    existing = run_directory(cfg) / "results.md"
    if existing.is_file() and not force:
        typer.echo(existing.read_text(encoding="utf-8"))
        rprint(f"cached run {existing.parent} (use --force to re-run)")
        return
    report = run_experiment(cfg)
    directory = write_report(report)
    typer.echo(report.to_markdown())
    rprint(f"written to {directory}")


eval_app = typer.Typer(help="Evaluate pipeline stages.", no_args_is_help=True)
app.add_typer(eval_app, name="eval")


@eval_app.command("retrieval")
def eval_retrieval(
    config: Annotated[
        Path,
        typer.Option(
            exists=True, dir_okay=False, help="YAML config, e.g. configs/retrieval_fiqa.yaml."
        ),
    ],
    limit: Annotated[
        int | None, typer.Option(min=0, help="Override the dataset query limit for a quick run.")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option(help="Override the config's output_dir.")
    ] = None,
) -> None:
    """Benchmark the retrievers in the --config file and write JSON + markdown under runs/."""
    from pydantic import ValidationError

    from rag_lab.eval.config import RetrievalEvalConfig
    from rag_lab.eval.runner import run_retrieval_eval, write_report

    try:
        cfg = RetrievalEvalConfig.from_yaml(config)
    except ValidationError as exc:
        raise typer.BadParameter(str(exc), param_hint="--config") from exc
    updates: dict[str, object] = {}
    if limit is not None:
        updates["dataset"] = cfg.dataset.model_copy(update={"limit": limit})
    if output_dir is not None:
        updates["output_dir"] = output_dir
    cfg = cfg.model_copy(update=updates)

    report = run_retrieval_eval(cfg)
    directory = write_report(report)
    typer.echo(report.to_markdown())
    rprint(f"written to {directory}")


@eval_app.command("fusion")
def eval_fusion(
    run_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="A run directory with rankings.json."),
    ],
    components: Annotated[
        list[str],
        typer.Option("--component", "-c", help="Retriever names to fuse; the first is swept."),
    ],
    metric: Annotated[str, typer.Option(help="Metric to maximise.")] = "ndcg@10",
    steps: Annotated[int, typer.Option(min=1, help="Grid steps for the first weight.")] = 10,
    rrf_k: Annotated[
        list[int] | None, typer.Option("--rrf-k", help="RRF constants to try (repeatable).")
    ] = None,
) -> None:
    """Sweep RRF weights over the saved rankings of a retrieval run (no models are run)."""
    from rag_lab.eval.fusion import tune_from_run

    if len(components) < 2:
        raise typer.BadParameter("give at least two --component names", param_hint="--component")
    try:
        settings, best = tune_from_run(run_dir, components, metric, steps, rrf_k or [60])
    except KeyError as exc:
        raise typer.BadParameter(str(exc.args[0]), param_hint="--component") from exc
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--metric") from exc
    if (run_dir / "chunk_rankings.json").is_file():
        typer.echo("Fusing chunk rankings, as the hybrid retriever does on a chunked corpus.\n")
    typer.echo(f"| weights ({', '.join(components)}) | rrf_k | {metric} |")
    typer.echo("|---|---:|---:|")
    for s in settings:
        weights = ", ".join(f"{w:g}" for w in s.weights)
        typer.echo(f"| {weights} | {s.rrf_k} | {s.metrics[metric]:.4f} |")
    score = best.metrics[metric]
    typer.echo(f"\nbest: weights={list(best.weights)} rrf_k={best.rrf_k} {metric}={score:.4f}")


@eval_app.command("compare")
def eval_compare(
    run_dir: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=False, help="A run directory with rankings.json."),
    ],
    baseline: Annotated[str, typer.Option(help="Retriever every other one is compared with.")],
    metric: Annotated[str, typer.Option(help="Per-query metric to test.")] = "ndcg@10",
    resamples: Annotated[int, typer.Option(min=1, help="Samples per test.")] = 10_000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Paired significance tests on the saved rankings of a retrieval run (no models are run)."""
    from rag_lab.eval.runner import comparisons_markdown, load_run
    from rag_lab.eval.significance import compare_runs, parse_metric

    try:
        parse_metric(metric)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--metric") from exc
    run = load_run(run_dir)
    try:
        comparisons = compare_runs(
            run.rankings, run.dataset.qrels, baseline, metric, resamples=resamples, seed=seed
        )
    except KeyError as exc:
        raise typer.BadParameter(str(exc.args[0]), param_hint="--baseline") from exc
    typer.echo("\n".join(comparisons_markdown(comparisons)))


@eval_app.command("verdicts")
def eval_verdicts(
    run_dir: Annotated[
        Path,
        typer.Argument(
            exists=True, file_okay=False, help="A SciFact `rag-lab run` directory (answers.jsonl)."
        ),
    ],
    baseline: Annotated[
        str | None, typer.Option(help="Pipeline the others are compared with (paired tests).")
    ] = None,
    write: Annotated[bool, typer.Option(help="Also write verdicts.md into the run.")] = False,
    resamples: Annotated[int, typer.Option(min=1, help="Samples per test.")] = 10_000,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Score a SciFact run against the original SUPPORT / CONTRADICT / NEI claim labels."""
    import json

    from rag_lab.datasets.scifact_claims import load_claim_labels
    from rag_lab.eval.runner import comparisons_markdown
    from rag_lab.eval.significance import compare_scores
    from rag_lab.eval.verdicts import (
        per_claim_correct,
        read_verdict_items,
        score_verdicts,
        verdicts_markdown,
    )

    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    dataset = results["config"]["dataset"]
    if dataset["name"] != "scifact":
        raise typer.BadParameter(f"claim labels exist for SciFact only, not {dataset['name']!r}")
    try:
        labels = load_claim_labels(dataset["split"])
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="RUN_DIR") from exc
    items, unlabelled = read_verdict_items(run_dir / "answers.jsonl", labels)
    if baseline is not None and baseline not in items:
        raise typer.BadParameter(
            f"no pipeline {baseline!r} in {sorted(items)}", param_hint="--baseline"
        )
    lines = verdicts_markdown({name: score_verdicts(rows.values()) for name, rows in items.items()})
    if unlabelled:
        lines += ["", f"{unlabelled} answers to unlabelled claims were skipped."]
    if baseline is not None:
        correct = {name: per_claim_correct(rows) for name, rows in items.items()}
        comparisons = compare_scores(
            correct, baseline, "verdict accuracy", resamples=resamples, seed=seed
        )
        lines += ["", *comparisons_markdown(comparisons)]
    text = "\n".join(lines)
    typer.echo(text)
    if write:
        (run_dir / "verdicts.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    app()
