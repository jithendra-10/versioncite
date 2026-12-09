"""Command line: fetch-docs | index | query | ask | eval | eval-answers | rescore-answers |
sweep-rerank | context-cost | stats | fetch-cheatsheets | index-cheatsheets | serve-mcp."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from rag.answer import Answerer
from rag.config import Settings, get_settings
from rag.embed import get_embedder
from rag.evals.answers import (
    AnswerReport,
    render_answer_report,
    rescore_answer_report,
    run_answer_eval,
    write_answer_report,
)
from rag.evals.runner import load_golden, render_markdown, run_retrieval_eval, write_report
from rag.evals.sweep import render_sweep, run_rerank_sweep, write_sweep
from rag.indexer import index_chunks
from rag.ingest.k8s_docs import build_chunks, fetch_docs
from rag.llm import LLM, LLMError, get_llm
from rag.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    RerankingRetriever,
    Retriever,
    VersionAwareRetriever,
)
from rag.store import VectorStore, make_store
from rag.versions import is_release

app = typer.Typer(
    help="VersionCite: release-aware, cited answers over versioned docs.", no_args_is_help=True
)

VersionOpt = Annotated[str, typer.Option("--version", "-v", help="Docs release, e.g. 1.36")]
RetrieverOpt = Annotated[
    str | None,
    typer.Option("--retriever", help="dense, bm25 or hybrid (default: RAG_RETRIEVER)"),
]
RerankOpt = Annotated[
    str | None,
    typer.Option(help="Cross-encoder id to rerank with, or 'none' (default: RAG_RERANKER)"),
]
VersionAwareOpt = Annotated[
    bool | None,
    typer.Option(
        "--version-aware/--no-version-aware",
        help="Pick the release from the question (default: RAG_VERSION_AWARE)",
    ),
]
CandidatesOpt = Annotated[int | None, typer.Option(help="First-stage hits passed to the reranker")]

RETRIEVERS = ("dense", "bm25", "hybrid")


def build_retriever(
    store: VectorStore,
    kind: str | None = None,
    rerank: str | None = None,
    candidates: int | None = None,
    version_aware: bool | None = None,
) -> tuple[Retriever, str]:
    """The retrieval pipeline for one ablation config, plus a short config name."""
    settings = get_settings()
    kind = kind or settings.retriever
    if kind not in RETRIEVERS:
        raise typer.BadParameter(f"Unknown retriever {kind!r}: use one of: dense, bm25, hybrid")
    rerank = settings.reranker if rerank is None else rerank
    if rerank.lower() in ("", "none"):
        rerank = ""

    retriever: Retriever
    if kind == "bm25":
        retriever = BM25Retriever(store)
    else:
        retriever = DenseRetriever(get_embedder(settings.embedder), store)
        if kind == "hybrid":
            retriever = HybridRetriever([retriever, BM25Retriever(store)])
    name = kind
    if rerank:
        n = candidates or settings.rerank_candidates
        reranker = CrossEncoderReranker(
            rerank, max_length=settings.rerank_max_length, quantize=settings.rerank_quantize
        )
        retriever = RerankingRetriever(retriever, reranker, candidates=n)
        name += "-rerank"
    if settings.version_aware if version_aware is None else version_aware:
        versions = store.versions()
        # Only numbered releases are picked from the question; a corpus label ("owasp")
        # names a whole index, so there is nothing to choose between.
        if versions and all(is_release(v) for v in versions):
            default = settings.default_version or None
            retriever = VersionAwareRetriever(retriever, versions, default)
            name += "-va"
    return retriever, name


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
        f"-{stats.deleted} deleted, {stats.unchanged} unchanged, "
        f"{stats.reused} vectors reused from other versions "
        f"({time.perf_counter() - started:.1f}s)"
    )


@app.command("fetch-cheatsheets")
def fetch_cheatsheets_cmd() -> None:
    """Sparse-clone the OWASP Cheat Sheet Series (cheatsheets/ only, CC BY-SA 4.0)."""
    from rag.ingest.owasp import fetch_cheatsheets, source_commit

    dest = fetch_cheatsheets(get_settings().raw_dir)
    typer.echo(f"Cheat sheets at {dest} (commit {source_commit(dest)[:12]})")


@app.command("index-cheatsheets")
def index_cheatsheets_cmd(
    store_spec: Annotated[
        str, typer.Option("--store", help="Its own index, apart from the Kubernetes releases")
    ] = "local:data/index-owasp",
) -> None:
    """Chunk and index the OWASP cheat sheets under the version label `owasp`."""
    from rag.ingest.owasp import VERSION, build_cheatsheet_chunks, source_commit

    settings = get_settings()
    checkout = settings.raw_dir / "owasp-cheatsheets"
    if not checkout.exists():
        raise typer.BadParameter(f"{checkout} not found. Run: rag fetch-cheatsheets")
    started = time.perf_counter()
    chunks = build_cheatsheet_chunks(checkout / "cheatsheets", settings.chunk_max_chars)
    commit = source_commit(checkout)
    typer.echo(
        f"Chunked {len({c.doc_id for c in chunks})} cheat sheets into {len(chunks)} chunks "
        f"(commit {commit[:12]})"
    )
    embedder = get_embedder(settings.embedder)
    store = make_store(store_spec, settings.database_url)
    try:

        def progress(done: int, total: int) -> None:
            elapsed = time.perf_counter() - started
            typer.echo(f"  embedded {done}/{total} ({elapsed / 60:.1f} min)")

        stats = index_chunks(chunks, embedder, store, VERSION, on_progress=progress)
    finally:
        store.close()
    typer.echo(
        f"Indexed {VERSION}: +{stats.added} added, ~{stats.updated} updated, "
        f"-{stats.deleted} deleted, {stats.unchanged} unchanged "
        f"({time.perf_counter() - started:.1f}s)"
    )


@app.command("serve-mcp")
def serve_mcp_cmd(
    store_spec: Annotated[str, typer.Option("--store", help="'postgres' or 'local:<dir>'")],
    corpus: Annotated[str, typer.Option(help="What the index holds, told to the model")] = (
        "the indexed documentation"
    ),
) -> None:
    """Serve retrieval over MCP (stdio): one read-only tool, search_docs."""
    from rag.mcp_server import main

    main(["--store", store_spec, "--corpus", corpus])


@app.command()
def query(
    text: str,
    version: Annotated[str | None, typer.Option("--version", "-v")] = None,
    k: Annotated[int, typer.Option("--k", "-k", help="Number of chunks to show")] = 5,
    retriever_kind: RetrieverOpt = None,
    rerank: RerankOpt = None,
    version_aware: VersionAwareOpt = None,
) -> None:
    """Show the top-k retrieved chunks for a question."""
    settings = get_settings()
    store = make_store(settings.store, settings.database_url)
    try:
        retriever, _ = build_retriever(store, retriever_kind, rerank, None, version_aware)
        typer.echo(f"Retriever: {retriever.name}")
        if isinstance(retriever, VersionAwareRetriever) and not version:
            typer.echo(f"Searching release(s): {', '.join(retriever.resolve(text))}")
        for hit in retriever.retrieve(text, k=k, version=version):
            c = hit.chunk
            label = f"{c.title} > {c.section or '(intro)'}"
            typer.echo(f"\n[{hit.rank}] {hit.score:.3f}  v{c.version}  {label}")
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
    config: Annotated[
        str | None, typer.Option(help="Name for this run in the report (default: from options)")
    ] = None,
    retriever_kind: RetrieverOpt = None,
    rerank: RerankOpt = None,
    candidates: CandidatesOpt = None,
    version_aware: VersionAwareOpt = None,
    version_mode: Annotated[
        str,
        typer.Option(help="oracle: pass each question's release as a filter; query: don't"),
    ] = "oracle",
) -> None:
    """Score retrieval on the golden set and write a report to evals/reports/."""
    if version_mode not in ("oracle", "query"):
        raise typer.BadParameter("version-mode is oracle or query")
    settings = get_settings()
    items = load_golden(golden)
    store = make_store(settings.store, settings.database_url)
    try:
        retriever, default_name = build_retriever(
            store, retriever_kind, rerank, candidates, version_aware
        )
        name = config or f"{default_name}-{version_mode}"
        report = run_retrieval_eval(
            items,
            retriever,
            name,
            golden.as_posix(),
            version_mode="oracle" if version_mode == "oracle" else "query",
        )
    finally:
        store.close()
    json_path, md_path = write_report(report, settings.reports_dir)
    typer.echo(render_markdown(report))
    typer.echo(f"Wrote {md_path} and {json_path}")


def _int_list(value: str) -> list[int]:
    return [int(v) for v in value.split(",") if v.strip()]


@app.command("sweep-rerank")
def sweep_rerank(
    model: Annotated[str, typer.Option(help="Cross-encoder id")] = "BAAI/bge-reranker-v2-m3",
    golden: Annotated[Path, typer.Option(help="Golden set (JSONL)")] = Path(
        "evals/golden/k8s.jsonl"
    ),
    retriever_kind: RetrieverOpt = "hybrid",
    candidates: Annotated[str, typer.Option(help="Comma-separated counts")] = "10,20,30",
    max_length: Annotated[str, typer.Option(help="Comma-separated token caps")] = "256,512",
    quantize: Annotated[str, typer.Option(help="Comma-separated: fp32, int8")] = "fp32,int8",
) -> None:
    """Measure reranker quality and latency across candidates, token caps and precision."""
    settings = get_settings()
    modes = [q.strip() for q in quantize.split(",") if q.strip()]
    if any(m not in ("fp32", "int8") for m in modes):
        raise typer.BadParameter("quantize takes fp32 and/or int8")
    items = load_golden(golden)
    store = make_store(settings.store, settings.database_url)
    try:
        first_stage, _ = build_retriever(store, retriever_kind, "none")
        report = run_rerank_sweep(
            items,
            first_stage,
            lambda n, q: CrossEncoderReranker(model, max_length=n, quantize=q),
            model,
            golden.as_posix(),
            candidates=_int_list(candidates),
            max_lengths=_int_list(max_length),
            quantizations=["" if m == "fp32" else m for m in modes],
            on_progress=typer.echo,
        )
    finally:
        store.close()
    json_path, md_path = write_sweep(report, settings.reports_dir)
    typer.echo(render_sweep(report))
    typer.echo(f"Wrote {md_path} and {json_path}")


def make_llm(settings: Settings, judge: bool = False) -> LLM:
    if judge and (settings.judge_base_url or settings.judge_model):
        return get_llm(
            settings.judge_base_url or settings.llm_base_url,
            settings.judge_model or settings.llm_model,
            settings.llm_api_key,
            settings.llm_timeout,
        )
    return get_llm(
        settings.llm_base_url, settings.llm_model, settings.llm_api_key, settings.llm_timeout
    )


@app.command("llm-check")
def llm_check() -> None:
    """Send one tiny prompt to the configured LLM endpoint and report speed."""
    settings = get_settings()
    llm = make_llm(settings)
    try:
        reply = llm.chat([{"role": "user", "content": "Reply with the single word: ready"}], 8)
    except LLMError as exc:
        typer.echo(f"LLM not reachable: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"{llm.name}: {reply.text!r} in {reply.latency_ms / 1000:.1f}s")


@app.command()
def ask(
    question: str,
    version: Annotated[str | None, typer.Option("--version", "-v")] = None,
    retriever_kind: RetrieverOpt = None,
    rerank: RerankOpt = None,
) -> None:
    """Answer a question from the docs, with numbered citations (or an abstention)."""
    settings = get_settings()
    store = make_store(settings.store, settings.database_url)
    try:
        retriever, _ = build_retriever(store, retriever_kind, rerank)
        answerer = Answerer(
            retriever,
            make_llm(settings),
            max_sources=settings.answer_sources,
            max_chars=settings.answer_max_chars,
            max_tokens=settings.answer_max_tokens,
        )
        try:
            answer = answerer.answer(question, version=version)
        except LLMError as exc:
            typer.echo(f"LLM error: {exc}", err=True)
            raise typer.Exit(1) from exc
    finally:
        store.close()
    typer.echo(answer.text)
    if answer.citations:
        typer.echo("\nSources:")
        for s in answer.citations:
            typer.echo(f"  [{s.number}] v{s.version} {s.title} > {s.section or '(intro)'}")
            typer.echo(f"      {s.url}")
    if answer.invalid_citations:
        typer.echo(f"\n(cited sources that do not exist: {answer.invalid_citations})")
    typer.echo(
        f"\n(retrieval {answer.retrieval_ms:.0f} ms, generation "
        f"{answer.generation_ms / 1000:.1f} s, {answer.prompt_tokens} prompt tokens)"
    )


@app.command("eval-answers")
def eval_answers(
    golden: Annotated[Path, typer.Option(help="Golden set (JSONL)")] = Path(
        "evals/golden/k8s.jsonl"
    ),
    config: Annotated[str | None, typer.Option(help="Name for this run")] = None,
    ids: Annotated[str, typer.Option(help="Comma-separated item ids to run (default: all)")] = "",
    limit: Annotated[int, typer.Option(help="Run only the first N items (0 = all)")] = 0,
    judge: Annotated[bool, typer.Option("--judge/--no-judge", help="Grade with an LLM")] = True,
    retriever_kind: RetrieverOpt = None,
    rerank: RerankOpt = None,
    version_mode: Annotated[
        str, typer.Option(help="query: the system finds the release; oracle: it is given")
    ] = "query",
) -> None:
    """Answer golden questions and score abstention, citations, exact facts and the judge."""
    if version_mode not in ("oracle", "query"):
        raise typer.BadParameter("version-mode is oracle or query")
    settings = get_settings()
    items = load_golden(golden)
    if ids:
        wanted = {i.strip() for i in ids.split(",") if i.strip()}
        items = [i for i in items if i.id in wanted]
    if limit:
        items = items[:limit]
    store = make_store(settings.store, settings.database_url)
    try:
        retriever, name = build_retriever(store, retriever_kind, rerank)
        answerer = Answerer(
            retriever,
            make_llm(settings),
            max_sources=settings.answer_sources,
            max_chars=settings.answer_max_chars,
            max_tokens=settings.answer_max_tokens,
        )
        report = run_answer_eval(
            items,
            answerer,
            config or f"{name}-{settings.llm_model}",
            golden.as_posix(),
            judge=make_llm(settings, judge=True) if judge else None,
            version_mode="oracle" if version_mode == "oracle" else "query",
            on_progress=typer.echo,
            judge_max_tokens=settings.judge_max_tokens,
        )
    finally:
        store.close()
    json_path, md_path = write_answer_report(report, settings.reports_dir)
    typer.echo(render_answer_report(report))
    typer.echo(f"Wrote {md_path} and {json_path}")


@app.command("rescore-answers")
def rescore_answers(
    report_json: Annotated[Path, typer.Argument(help="A saved answer report (.json)")],
    golden: Annotated[Path, typer.Option(help="Golden set (JSONL)")] = Path(
        "evals/golden/k8s.jsonl"
    ),
) -> None:
    """Re-run the deterministic checks on saved answers (no model calls)."""
    settings = get_settings()
    report = AnswerReport.model_validate_json(report_json.read_text(encoding="utf-8"))
    rescored = rescore_answer_report(report, load_golden(golden))
    rescored.config = f"{report.config}-rescored"
    json_path, md_path = write_answer_report(rescored, settings.reports_dir)
    typer.echo(render_answer_report(rescored))
    typer.echo(f"Wrote {md_path} and {json_path}")


@app.command("context-cost")
def context_cost(
    version: VersionOpt,
    section: Annotated[
        list[str] | None, typer.Option(help="Docs folder to include (repeatable)")
    ] = None,
    exclude: Annotated[list[str] | None, typer.Option(help="Path prefix to skip")] = None,
    docs: Annotated[int, typer.Option(help="Documents to sample")] = 16,
    per_doc: Annotated[int, typer.Option(help="Contiguous chunks per sampled document")] = 6,
    max_doc_chars: Annotated[int, typer.Option(help="Document budget per prompt")] = 16_000,
    seed: Annotated[int, typer.Option(help="Sampling seed")] = 0,
) -> None:
    """Time Contextual Retrieval (one LLM call per chunk) on a sample of documents."""
    from rag.contextual import measure_context_cost, render_context_report, write_context_report
    from rag.ingest.k8s_docs import chunk_document, iter_documents

    settings = get_settings()
    root = settings.docs_root(version)
    if not root.exists():
        raise typer.BadParameter(f"{root} not found. Run: rag fetch-docs --version {version}")
    documents = list(iter_documents(root, version, section, exclude))
    report = measure_context_cost(
        make_llm(settings),
        documents,
        lambda d: chunk_document(d, settings.chunk_max_chars),
        version,
        n_docs=docs,
        per_doc=per_doc,
        max_doc_chars=max_doc_chars,
        seed=seed,
        on_progress=typer.echo,
    )
    json_path, md_path = write_context_report(report, settings.reports_dir)
    typer.echo(render_context_report(report))
    typer.echo(f"Wrote {md_path} and {json_path}")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Interface to bind; keep 127.0.0.1 locally")] = (
        "127.0.0.1"
    ),
    port: Annotated[int, typer.Option(help="Port")] = 8000,
) -> None:
    """Run the web app: ask the docs, or upload versioned documents and ask those."""
    try:
        import uvicorn

        from rag.api import app_from_settings
    except ImportError as exc:
        raise typer.BadParameter("The web app needs the api extra: uv sync --extra api") from exc
    typer.echo(f"VersionCite on http://{host}:{port}")
    uvicorn.run(app_from_settings(), host=host, port=port, log_level="info")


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
