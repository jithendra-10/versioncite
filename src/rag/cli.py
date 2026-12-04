"""Command line: rag fetch-docs | index | query | eval | stats."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from rag.config import get_settings
from rag.embed import get_embedder
from rag.evals.runner import load_golden, render_markdown, run_retrieval_eval, write_report
from rag.indexer import index_chunks
from rag.ingest.k8s_docs import build_chunks, fetch_docs
from rag.retrieval import DenseRetriever
from rag.store import make_store

app = typer.Typer(help="Production RAG over versioned Kubernetes docs.", no_args_is_help=True)

VersionOpt = Annotated[str, typer.Option("--version", "-v", help="Docs release, e.g. 1.36")]


@app.command("fetch-docs")
def fetch_docs_cmd(version: VersionOpt) -> None:
    """Sparse-clone kubernetes/website release-<version> (content/en/docs only)."""
    settings = get_settings()
    dest = fetch_docs(version, settings.raw_dir)
    typer.echo(f"Docs for {version} at {dest}")


@app.command()
def index(
    version: VersionOpt,
    section: Annotated[
        list[str] | None,
        typer.Option(help="Top-level docs folder to include (repeatable), e.g. concepts"),
    ] = None,
    exclude: Annotated[
        list[str] | None,
        typer.Option(help="Path prefix to skip (repeatable), e.g. reference/kubernetes-api"),
    ] = None,
    docs_root: Annotated[Path | None, typer.Option(help="Override the docs folder")] = None,
) -> None:
    """Chunk the docs for one version and (re)index anything new, changed or removed."""
    settings = get_settings()
    root = docs_root or settings.docs_root(version)
    if not root.exists():
        raise typer.BadParameter(f"{root} not found. Run: rag fetch-docs --version {version}")

    started = time.perf_counter()
    chunks = build_chunks(root, version, section, settings.chunk_max_chars, exclude)
    typer.echo(f"Chunked {len({c.doc_id for c in chunks})} docs into {len(chunks)} chunks")

    embedder = get_embedder(settings.embedder)
    store = make_store(settings.store, settings.database_url)
    try:

        def progress(done: int, total: int) -> None:
            elapsed = time.perf_counter() - started
            typer.echo(f"  embedded {done}/{total} ({elapsed / 60:.1f} min)")

        stats = index_chunks(chunks, embedder, store, version, on_progress=progress)
    finally:
        store.close()
    typer.echo(
        f"Indexed {version}: +{stats.added} added, ~{stats.updated} updated, "
        f"-{stats.deleted} deleted, {stats.unchanged} unchanged "
        f"({time.perf_counter() - started:.1f}s)"
    )


@app.command()
def query(
    text: str,
    version: Annotated[str | None, typer.Option("--version", "-v")] = None,
    k: Annotated[int, typer.Option("--k", "-k", help="Number of chunks to show")] = 5,
) -> None:
    """Show the top-k retrieved chunks for a question."""
    settings = get_settings()
    store = make_store(settings.store, settings.database_url)
    try:
        retriever = DenseRetriever(get_embedder(settings.embedder), store)
        for hit in retriever.retrieve(text, k=k, version=version):
            c = hit.chunk
            typer.echo(f"\n[{hit.rank}] {hit.score:.3f}  {c.title} > {c.section or '(intro)'}")
            typer.echo(f"    {c.url}")
            typer.echo(
                "    " + c.text[:240].replace("\n", " ") + ("..." if len(c.text) > 240 else "")
            )
    finally:
        store.close()


@app.command("eval")
def eval_cmd(
    golden: Annotated[Path, typer.Option(help="Golden set (JSONL)")] = Path(
        "evals/golden/k8s.jsonl"
    ),
    config: Annotated[str, typer.Option(help="Name for this run in the report")] = "dense-baseline",
) -> None:
    """Score retrieval on the golden set and write a report to evals/reports/."""
    settings = get_settings()
    items = load_golden(golden)
    store = make_store(settings.store, settings.database_url)
    try:
        retriever = DenseRetriever(get_embedder(settings.embedder), store)
        report = run_retrieval_eval(items, retriever, config, golden.as_posix())
    finally:
        store.close()
    json_path, md_path = write_report(report, settings.reports_dir)
    typer.echo(render_markdown(report))
    typer.echo(f"Wrote {md_path} and {json_path}")


@app.command()
def stats(version: Annotated[str | None, typer.Option("--version", "-v")] = None) -> None:
    """Count indexed chunks."""
    settings = get_settings()
    store = make_store(settings.store, settings.database_url)
    try:
        typer.echo(f"{store.count(version)} chunks" + (f" for {version}" if version else ""))
    finally:
        store.close()


if __name__ == "__main__":
    app()
