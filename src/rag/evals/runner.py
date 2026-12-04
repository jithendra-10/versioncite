"""Run a golden set through a retriever and write JSON + Markdown reports."""

from __future__ import annotations

import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from rag.evals.metrics import dedupe, hit_at_k, ndcg_at_k, percentile, recall_at_k, reciprocal_rank
from rag.models import GoldenItem
from rag.retrieval import Retriever

METRICS = ("recall@5", "ndcg@5", "hit@1", "mrr@10")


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


def _score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    return {
        "recall@5": recall_at_k(ranked, relevant, 5),
        "ndcg@5": ndcg_at_k(ranked, relevant, 5),
        "hit@1": hit_at_k(ranked, relevant, 1),
        "mrr@10": reciprocal_rank(ranked, relevant, 10),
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
) -> EvalReport:
    results: list[ItemResult] = []
    latencies: list[float] = []
    for item in items:
        if item.type == "unanswerable":
            continue
        start = time.perf_counter()
        hits = retriever.retrieve(item.question, k=fetch_k, version=item.version)
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
        ranked = dedupe(h.chunk.doc_id for h in hits)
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
        return f"| {label} | {n} | " + " | ".join(f"{scores[m]:.3f}" for m in METRICS) + " |"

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
    base = reports_dir / f"{stamp}-{report.config}"
    json_path, md_path = base.with_suffix(".json"), base.with_suffix(".md")
    # Explicit LF so reports commit cleanly on Windows (repo enforces eol=lf).
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8", newline="\n")
    md_path.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    return json_path, md_path
