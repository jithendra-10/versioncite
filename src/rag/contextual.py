"""Contextual Retrieval: an LLM writes a short note placing each chunk in its document.

The note is prepended to the chunk before embedding and BM25 indexing, so a chunk
like "Set it to 0 to disable" also carries which page, feature and setting it is
about. The price is one LLM call per chunk with the whole document in the prompt,
which is why ``measure_context_cost`` exists: it times that call on a sample before
anyone commits to contextualizing a full index.

Prompt order matters for cost: the document comes first and is identical for every
chunk of the same page, so a server with a prefix cache (llama.cpp ``llama-server``,
most hosted APIs) only processes it once per document. A document longer than the
budget is cut to a window around the chunk, which differs per chunk and so cannot
be cached.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from rag.evals.metrics import percentile
from rag.llm import LLM, LLMError, Message
from rag.models import Chunk, Document

CONTEXT_SYSTEM = (
    "You write retrieval context for chunks of Kubernetes documentation. Reply with one "
    "or two plain sentences that situate the chunk within the whole document (which "
    "page, feature, object or setting it is about), to improve search retrieval of the "
    "chunk. Reply with the context only, nothing else."
)


def document_window(body: str, chunk_text: str, max_chars: int) -> tuple[str, bool]:
    """The document text the model sees, and whether it is the whole document.

    A document within budget is returned whole (the same for every chunk, so cacheable);
    a longer one is cut to ``max_chars`` centred on the chunk.
    """
    if len(body) <= max_chars:
        return body, True
    at = body.find(chunk_text[:200])
    centre = (at + len(chunk_text) // 2) if at >= 0 else 0
    start = max(0, min(centre - max_chars // 2, len(body) - max_chars))
    return body[start : start + max_chars], False


def build_context_messages(doc: Document, document_text: str, chunk: Chunk) -> list[Message]:
    return [
        {"role": "system", "content": CONTEXT_SYSTEM},
        {
            "role": "user",
            "content": (
                f'<document title="{doc.title}">\n{document_text}\n</document>\n\n'
                f"Here is the chunk to situate within the document:\n"
                f"<chunk>\n{chunk.text}\n</chunk>"
            ),
        },
    ]


def contextual_embed_text(chunk: Chunk, context: str) -> str:
    """What gets embedded and BM25-indexed: the context note, then the usual text."""
    return f"{context.strip()}\n\n{chunk.embed_text()}" if context.strip() else chunk.embed_text()


class ChunkContextResult(BaseModel):
    chunk_id: str
    doc_id: str
    doc_chars: int
    whole_document: bool
    context: str
    latency_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    error: str | None = None


class ContextCostReport(BaseModel):
    llm: str
    version: str
    created_at: str
    seed: int
    max_doc_chars: int
    sample_docs: int
    sample_chunks: int
    index_docs: int
    index_chunks: int
    seconds_per_chunk: dict[str, float]
    tokens_per_chunk: dict[str, float]
    whole_document_share: float
    error_rate: float
    projected_hours: dict[str, float]
    items: list[ChunkContextResult]


def sample_documents(
    docs: Sequence[Document],
    n_docs: int,
    per_doc: int,
    chunk_fn: Callable[[Document], list[Chunk]],
    seed: int,
) -> list[tuple[Document, list[Chunk]]]:
    """Documents drawn with probability proportional to their chunk count, without
    replacement, each with a contiguous run of at most ``per_doc`` of its chunks.

    Uniform document sampling over-represents short pages, whose chunks are cheap; the
    cost of a release sits in long ones. Contiguous chunks keep the prefix cache
    behaving as in a real run.
    """
    rng = random.Random(seed)
    chunked = [(d, chunk_fn(d)) for d in docs]
    # Efraimidis-Spirakis: the n largest keys u ** (1 / weight) are a weighted sample.
    keyed = sorted(
        ((rng.random() ** (1 / len(cs)), i) for i, (_, cs) in enumerate(chunked) if cs),
        reverse=True,
    )
    picked: list[tuple[Document, list[Chunk]]] = []
    for _, i in keyed[:n_docs]:
        doc, chunks = chunked[i]
        start = rng.randrange(len(chunks) - per_doc + 1) if len(chunks) > per_doc else 0
        picked.append((doc, chunks[start : start + per_doc]))
    return picked


def measure_context_cost(
    llm: LLM,
    docs: Sequence[Document],
    chunk_fn: Callable[[Document], list[Chunk]],
    version: str,
    n_docs: int = 16,
    per_doc: int = 6,
    max_doc_chars: int = 16_000,
    max_tokens: int = 120,
    seed: int = 0,
    on_progress: Callable[[str], None] | None = None,
) -> ContextCostReport:
    """Contextualize every chunk of a sample of documents and time each call.

    Chunks of one document run back to back so the server's prefix cache behaves as it
    would in a real indexing run. Because documents are drawn in proportion to their
    chunk count, the mean over documents of each one's seconds per chunk estimates the
    release's seconds per chunk (Hansen-Hurwitz); the projection multiplies it by the
    release's chunk count. That is arithmetic on a sample, labelled as such, not a run.
    """
    sample = sample_documents(docs, n_docs, per_doc, chunk_fn, seed)
    items: list[ChunkContextResult] = []
    done = 0
    total = sum(len(cs) for _, cs in sample)
    for doc, chunks in sample:
        for chunk in chunks:
            document_text, whole = document_window(doc.body, chunk.text, max_doc_chars)
            messages = build_context_messages(doc, document_text, chunk)
            start = time.perf_counter()
            try:
                response = llm.chat(messages, max_tokens=max_tokens)
            except LLMError as exc:
                items.append(
                    ChunkContextResult(
                        chunk_id=chunk.chunk_id,
                        doc_id=doc.doc_id,
                        doc_chars=len(doc.body),
                        whole_document=whole,
                        context="",
                        latency_ms=round((time.perf_counter() - start) * 1000, 1),
                        prompt_tokens=0,
                        cached_tokens=0,
                        completion_tokens=0,
                        error=str(exc)[:300],
                    )
                )
                continue
            latency = response.latency_ms or (time.perf_counter() - start) * 1000
            items.append(
                ChunkContextResult(
                    chunk_id=chunk.chunk_id,
                    doc_id=doc.doc_id,
                    doc_chars=len(doc.body),
                    whole_document=whole,
                    context=response.text,
                    latency_ms=round(latency, 1),
                    prompt_tokens=response.prompt_tokens,
                    cached_tokens=response.cached_tokens,
                    completion_tokens=response.completion_tokens,
                )
            )
            done += 1
            if on_progress:
                on_progress(f"[{done}/{total}] {chunk.chunk_id}: {latency / 1000:.1f}s")

    ok = [i for i in items if i.error is None]
    seconds = [i.latency_ms / 1000 for i in ok]
    by_doc: dict[str, list[float]] = {}
    for i in ok:
        by_doc.setdefault(i.doc_id, []).append(i.latency_ms / 1000)
    doc_means = [sum(v) / len(v) for v in by_doc.values()]
    mean = sum(doc_means) / len(doc_means) if doc_means else 0.0
    index_chunks = sum(len(chunk_fn(d)) for d in docs)

    def avg(values: list[int]) -> float:
        return round(sum(values) / len(values), 1) if values else 0.0

    return ContextCostReport(
        llm=llm.name,
        version=version,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        seed=seed,
        max_doc_chars=max_doc_chars,
        sample_docs=len(sample),
        sample_chunks=len(items),
        index_docs=len(docs),
        index_chunks=index_chunks,
        seconds_per_chunk={
            "mean": round(mean, 2),
            "p50": round(percentile(seconds, 50), 2),
            "p95": round(percentile(seconds, 95), 2),
        },
        tokens_per_chunk={
            "prompt": avg([i.prompt_tokens for i in ok]),
            "cached": avg([i.cached_tokens for i in ok]),
            "completion": avg([i.completion_tokens for i in ok]),
        },
        whole_document_share=round(sum(i.whole_document for i in items) / len(items), 3)
        if items
        else 0.0,
        error_rate=round((len(items) - len(ok)) / len(items), 3) if items else 0.0,
        projected_hours={
            "this_version": round(mean * index_chunks / 3600, 1),
        },
        items=items,
    )


def render_context_report(report: ContextCostReport) -> str:
    s, t = report.seconds_per_chunk, report.tokens_per_chunk
    lines = [
        f"# Contextual Retrieval cost: release {report.version}",
        "",
        f"- LLM: `{report.llm}`",
        f"- Run at: {report.created_at}, seed {report.seed}, document budget "
        f"{report.max_doc_chars:,} characters",
        f"- Sample: {report.sample_chunks} chunks from {report.sample_docs} documents "
        f"(release has {report.index_chunks:,} chunks in {report.index_docs:,} documents)",
        f"- Whole document in the prompt: {report.whole_document_share:.0%} of chunks; "
        f"errors: {report.error_rate:.0%}",
        "",
        "| Seconds per chunk (weighted mean) | p50 | p95 | Prompt tokens | of which cached "
        "| Output tokens | Projected hours, whole release |",
        "|---|---|---|---|---|---|---|",
        f"| {s['mean']:.1f} | {s['p50']:.1f} | {s['p95']:.1f} | {t['prompt']:.0f} "
        f"| {t['cached']:.0f} | {t['completion']:.0f} "
        f"| {report.projected_hours['this_version']:.1f} |",
        "",
        "Documents are sampled in proportion to their chunk count, so the mean over "
        "documents of seconds per chunk estimates the release's; the projection is that "
        "times the release's chunk count, not a full run.",
        "",
        "## Sample contexts",
        "",
    ]
    for item in report.items[:15]:
        text = item.error and f"error: {item.error}" or item.context.replace("\n", " ")
        lines.append(f"- `{item.chunk_id}` ({item.latency_ms / 1000:.1f} s): {text}")
    return "\n".join(lines) + "\n"


def write_context_report(report: ContextCostReport, reports_dir: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at.replace(":", "").replace("-", "")
    base = f"{stamp}-context-cost-{report.version}"  # "1.36" is not a file suffix
    json_path, md_path = reports_dir / f"{base}.json", reports_dir / f"{base}.md"
    json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8", newline="\n")
    md_path.write_text(render_context_report(report), encoding="utf-8", newline="\n")
    return json_path, md_path
