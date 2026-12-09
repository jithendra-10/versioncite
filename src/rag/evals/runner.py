"""Run a golden set through a retriever and write JSON + Markdown reports."""

from __future__ import annotations

import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from rag.evals.metrics import dedupe, hit_at_k, ndcg_at_k, percentile, recall_at_k, reciprocal_rank
from rag.models import GoldenItem, SearchHit
from rag.retrieval import Retriever

METRICS = ("recall@5", "ndcg@5", "hit@1", "mrr@10", "wrongver@5")
LOWER_IS_BETTER = {"wrongver@5"}
VersionMode = Literal["oracle", "query"]


class ItemResult(BaseModel):
    id: str
    type: str
    scores: dict[str, float]
    retrieved_doc_ids: list[str]
    relevant_doc_ids: list[str]
    latency_ms: float


class EvalReport(BaseModel):
    config: str
    retriever: str
    golden_file: str
    created_at: str
    n_items: int
    n_scored: int  # answerable items; unanswerable ones are judged at generation time (M4)
    # "oracle": each question's release is passed as a filter (a version picker).
    # "query": no filter; the retriever works the release out from the question itself.
    version_mode: str = "oracle"
    overall: dict[str, float]
    by_type: dict[str, dict[str, float]]
    latency_ms: dict[str, float]
    items: list[ItemResult]


def load_golden(path: Path) -> list[GoldenItem]:
    items = [
        GoldenItem.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("//")
    ]
    ids = [i.id for i in items]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate golden ids: {sorted(duplicates)}")
    return items


def doc_keys(hits: list[SearchHit], version: str) -> list[str]:
    """Distinct documents in rank order. A page from another release than the question's
    is keyed "<version>:<doc_id>", so it can never count as relevant."""
    return dedupe(
        h.chunk.doc_id if h.chunk.version == version else f"{h.chunk.version}:{h.chunk.doc_id}"
        for h in hits
    )


def _score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    top = ranked[:5]
    return {
        "recall@5": recall_at_k(ranked, relevant, 5),
        "ndcg@5": ndcg_at_k(ranked, relevant, 5),
        "hit@1": hit_at_k(ranked, relevant, 1),
        "mrr@10": reciprocal_rank(ranked, relevant, 10),
        # Share of the top 5 documents that come from the wrong release (doc ids have no ':').
        "wrongver@5": sum(":" in key for key in top) / len(top) if top else 0.0,
    }


def _mean(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {m: 0.0 for m in METRICS}
    return {m: sum(r[m] for r in rows) / len(rows) for m in METRICS}


def run_retrieval_eval(
    items: list[GoldenItem],
    retriever: Retriever,
    config: str,
    golden_file: str,
    fetch_k: int = 20,
    version_mode: VersionMode = "oracle",
) -> EvalReport:
    results: list[ItemResult] = []
    latencies: list[float] = []
    for item in items:
        if item.type == "unanswerable":
            continue
        start = time.perf_counter()
        version = item.version if version_mode == "oracle" else None
        hits = retriever.retrieve(item.question, k=fetch_k, version=version)
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
        ranked = doc_keys(hits, item.version)
        results.append(
            ItemResult(
                id=item.id,
                type=item.type,
                scores=_score(ranked, set(item.relevant_doc_ids)),
                retrieved_doc_ids=ranked[:10],
                relevant_doc_ids=item.relevant_doc_ids,
                latency_ms=round(latency, 2),
            )
        )

    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for r in results:
        grouped[r.type].append(r.scores)
    return EvalReport(
        config=config,
        retriever=retriever.name,
        golden_file=golden_file,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        n_items=len(items),
        n_scored=len(results),
        version_mode=version_mode,
        overall=_mean([r.scores for r in results]),
        by_type={t: _mean(rows) for t, rows in sorted(grouped.items())},
        latency_ms={
            "p50": round(percentile(latencies, 50), 2),
            "p95": round(percentile(latencies, 95), 2),
        },
        items=results,
    )


def render_markdown(report: EvalReport) -> str:
    def row(label: str, scores: dict[str, float], n: int | str) -> str:
        cells = " | ".join(f"{scores[m]:.3f}" if m in scores else "-" for m in METRICS)
        return f"| {label} | {n} | {cells} |"

    lat = report.latency_ms
    counts: dict[str, int] = defaultdict(int)
    for item in report.items:
        counts[item.type] += 1
    lines = [
        f"# Retrieval eval: `{report.config}`",
        "",
        f"- Retriever: `{report.retriever}`",
        f"- Golden set: `{report.golden_file}` ({report.n_items} items, {report.n_scored} scored)",
        f"- Run at: {report.created_at}",
        f"- Version mode: `{report.version_mode}`",
        f"- Retrieval latency: p50 {lat['p50']} ms, p95 {lat['p95']} ms",
        "",
        "| Slice | n | " + " | ".join(METRICS) + " |",
        "|---|---|" + "---|" * len(METRICS),
        row("**overall**", report.overall, report.n_scored),
        *(row(t, s, counts[t]) for t, s in report.by_type.items()),
        "",
        "## Misses (no relevant doc in top 5)",
        "",
    ]
    misses = [i for i in report.items if i.scores["recall@5"] == 0]
    lines += [f"- `{m.id}` ({m.type}): got {m.retrieved_doc_ids[:3]}" for m in misses] or ["- none"]
    return "\n".join(lines) + "\n"


def write_report(report: EvalReport, reports_dir: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at.replace(":", "").replace("-", "")
    base = f"{stamp}-{report.config}"  # a config may contain dots
    json_path, md_path = reports_dir / f"{base}.json", reports_dir / f"{base}.md"
    # Explicit LF so reports commit cleanly on Windows (repo enforces eol=lf).
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8", newline="\n")
    md_path.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return json_path, md_path
