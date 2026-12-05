"""Reranker latency/quality sweep: candidates x max tokens x precision, one first stage.

The first stage runs once per question. For each reranker variant the candidates
are scored in blocks (top 10, then 11-20, ...), timing each block, so one pass
gives both the scores and the latency for every candidate count. A cross-encoder
scores each query-chunk pair on its own, so the top-10 scores from that pass are
exactly the scores a 10-candidate run would compute.
"""

from __future__ import annotations

import gc
import json
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from rag.evals.metrics import percentile
from rag.evals.runner import METRICS, _mean, _score, doc_keys
from rag.models import GoldenItem, SearchHit
from rag.retrieval import Reranker, Retriever, rerank_hits


class SweepRow(BaseModel):
    quantize: str  # "" = fp32, "int8"; "-" for the first stage without a reranker
    max_length: int
    candidates: int
    overall: dict[str, float]
    latency_ms: dict[str, float]
    misses: list[str]


class SweepReport(BaseModel):
    reranker: str
    first_stage: str
    golden_file: str
    created_at: str
    n_scored: int
    rows: list[SweepRow]


def _row(
    quantize: str,
    max_length: int,
    candidates: int,
    rankings: list[list[str]],
    items: list[GoldenItem],
    latencies: list[float],
) -> SweepRow:
    scores = [_score(r, set(i.relevant_doc_ids)) for r, i in zip(rankings, items, strict=True)]
    return SweepRow(
        quantize=quantize,
        max_length=max_length,
        candidates=candidates,
        overall=_mean(scores),
        latency_ms={
            "p50": round(percentile(latencies, 50), 1),
            "p95": round(percentile(latencies, 95), 1),
        },
        misses=[i.id for i, s in zip(items, scores, strict=True) if s["recall@5"] == 0],
    )


def run_rerank_sweep(
    items: Sequence[GoldenItem],
    first_stage: Retriever,
    make_reranker: Callable[[int, str], Reranker],
    reranker_name: str,
    golden_file: str,
    candidates: Sequence[int] = (10, 20, 30),
    max_lengths: Sequence[int] = (256, 512),
    quantizations: Sequence[str] = ("", "int8"),
    fetch_k: int = 20,
    on_progress: Callable[[str], None] | None = None,
) -> SweepReport:
    scored = [i for i in items if i.type != "unanswerable"]
    sizes = sorted(set(candidates))
    depth = max(fetch_k, sizes[-1])

    hits: list[list[SearchHit]] = []
    first_ms: list[float] = []
    for item in scored:
        start = time.perf_counter()
        hits.append(first_stage.retrieve(item.question, k=depth, version=item.version))
        first_ms.append((time.perf_counter() - start) * 1000)

    rows = [
        _row(
            "-",
            0,
            0,
            [doc_keys(hs[:fetch_k], i.version) for hs, i in zip(hits, scored, strict=True)],
            scored,
            first_ms,
        )
    ]
    for quantize in quantizations:
        for max_length in max_lengths:
            reranker = make_reranker(max_length, quantize)
            if scored:  # warm-up, so the first timed question is not paying for it
                reranker.score(scored[0].question, [hits[0][0].chunk.embed_text()])
            rankings: dict[int, list[list[str]]] = {n: [] for n in sizes}
            latencies: dict[int, list[float]] = {n: [] for n in sizes}
            for item, hs, base_ms in zip(scored, hits, first_ms, strict=True):
                texts = [h.chunk.embed_text() for h in hs]
                scores: list[float] = []
                elapsed, prev = 0.0, 0
                for n in sizes:
                    start = time.perf_counter()
                    scores += reranker.score(item.question, texts[prev:n])
                    elapsed += (time.perf_counter() - start) * 1000
                    prev = n
                    ranked = rerank_hits(hs, scores[:n], fetch_k)
                    rankings[n].append(doc_keys(ranked, item.version))
                    latencies[n].append(base_ms + elapsed)
            for n in sizes:
                rows.append(_row(quantize, max_length, n, rankings[n], scored, latencies[n]))
            if on_progress:
                label = quantize or "fp32"
                on_progress(f"{label}, max {max_length} tok: done")
            del reranker
            gc.collect()

    return SweepReport(
        reranker=reranker_name,
        first_stage=first_stage.name,
        golden_file=golden_file,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        n_scored=len(scored),
        rows=rows,
    )


def render_sweep(report: SweepReport) -> str:
    lines = [
        "# Reranker sweep",
        "",
        f"- Reranker: `{report.reranker}`",
        f"- First stage: `{report.first_stage}`",
        f"- Golden set: `{report.golden_file}` ({report.n_scored} scored)",
        f"- Run at: {report.created_at}",
        "- Latency is end to end per question: first stage plus reranking, on this machine.",
        "",
        "| Precision | Max tokens | Candidates | "
        + " | ".join(METRICS)
        + " | Misses | p50 ms | p95 ms |",
        "|---|---|---|" + "---|" * len(METRICS) + "---|---|---|",
    ]
    for r in report.rows:
        if r.quantize == "-":
            head = "no reranker | - | -"
        else:
            head = f"{r.quantize or 'fp32'} | {r.max_length} | {r.candidates}"
        metrics = " | ".join(f"{r.overall[m]:.3f}" for m in METRICS)
        lines.append(
            f"| {head} | {metrics} | {len(r.misses)} | "
            f"{r.latency_ms['p50']:.0f} | {r.latency_ms['p95']:.0f} |"
        )
    lines += ["", "## Misses per row", ""]
    for r in report.rows:
        label = (
            "no reranker"
            if r.quantize == "-"
            else (f"{r.quantize or 'fp32'}, {r.max_length} tok, top {r.candidates}")
        )
        lines.append(f"- {label}: {', '.join(f'`{m}`' for m in r.misses) or 'none'}")
    return "\n".join(lines) + "\n"


def write_sweep(report: SweepReport, reports_dir: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at.replace(":", "").replace("-", "")
    base = reports_dir / f"{stamp}-rerank-sweep"
    json_path, md_path = base.with_suffix(".json"), base.with_suffix(".md")
    json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8", newline="\n")
    md_path.write_text(render_sweep(report), encoding="utf-8", newline="\n")
    return json_path, md_path
