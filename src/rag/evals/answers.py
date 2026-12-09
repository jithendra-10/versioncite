"""Answer evals: abstention, citations, exact facts, and an optional LLM judge.

Deterministic checks come first because they need no model to grade them:

- abstention: unanswerable questions should get the abstain phrase, answerable ones not;
- citations: every cited number must exist, and cited pages are compared with the
  golden labels (a page from the wrong release never counts);
- exact facts: ``answer_keys`` in the golden set, for flags, ports and defaults.

The judge grades what string checks cannot (faithfulness to the sources, agreement
with a free-text reference). Its verdicts are only as good as its calibration against
hand labels, which is why every verdict and its reason are saved per item.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from rag.answer import Answer, Answerer
from rag.evals.metrics import percentile
from rag.llm import LLM, LLMError
from rag.models import GoldenItem

_CITE_RE = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_DASH_RE = re.compile("[–—]")  # en and em dashes read as "-"
_SPACED_DASH_RE = re.compile(r"(?<=\w)\s*-\s*(?=\w)")  # "30000 - 32767" -> "30000-32767"


def _normalize(text: str) -> str:
    text = _CITE_RE.sub(" ", text).lower()
    text = _SPACED_DASH_RE.sub("-", _DASH_RE.sub("-", text))
    return re.sub(r"\s+", " ", text).strip()


def key_match(answer_text: str, keys: Sequence[Sequence[str]]) -> bool:
    """Every group must match; a group matches if any alternative appears as a token."""
    text = _normalize(answer_text)
    return all(any(_key_re(_normalize(alt)).search(text) for alt in group) for group in keys)


def _key_re(key: str) -> re.Pattern[str]:
    # A number must not follow a dot ("6" is not in "1.6"); a field name may
    # (".spec.ttlSecondsAfterFinished" contains "ttlSecondsAfterFinished").
    before = r"(?<![\w.])" if key[:1].isdigit() else r"(?<!\w)"
    return re.compile(rf"{before}{re.escape(key)}(?!\w)")


class Verdict(BaseModel):
    faithful: bool | None = None
    correct: bool | None = None
    reason: str = ""
    raw: str = ""
    cost: float = 0.0


JUDGE_PROMPT = """You grade an answer to a question about Kubernetes.

SOURCES (the only evidence the answer was allowed to use):
{sources}

QUESTION: {question}
REFERENCE ANSWER: {reference}
ANSWER TO GRADE: {answer}

Decide:
- faithful: true if every factual claim in the answer is supported by the sources, else false.
- correct: true if the answer agrees with the reference answer on what the question asks,
  false if it contradicts or misses it.

Reply with only a JSON object:
{{"faithful": true or false, "correct": true or false, "reason": "one short sentence"}}"""

# Without a reference answer only faithfulness is graded. Passing a placeholder such as
# "none" as the reference made a small judge read it as "the right answer is none".
JUDGE_PROMPT_NO_REFERENCE = """You grade an answer to a question about Kubernetes.

SOURCES (the only evidence the answer was allowed to use):
{sources}

QUESTION: {question}
ANSWER TO GRADE: {answer}

Decide:
- faithful: true if every factual claim in the answer is supported by the sources, else false.

Reply with only a JSON object:
{{"faithful": true or false, "reason": "one short sentence"}}"""


def parse_verdict(raw: str) -> Verdict:
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(raw[start : end + 1])
            return Verdict(
                faithful=data.get("faithful") if isinstance(data.get("faithful"), bool) else None,
                correct=data.get("correct") if isinstance(data.get("correct"), bool) else None,
                reason=str(data.get("reason") or "")[:300],
                raw=raw[:1000],
            )
        except (json.JSONDecodeError, AttributeError):
            pass
    return Verdict(raw=raw[:1000])  # unparseable: counted as "no verdict", never as a pass


def judge_answer(judge: LLM, item: GoldenItem, answer: Answer, max_tokens: int = 1000) -> Verdict:
    fields = {"sources": answer.context or "(none)", "question": item.question}
    if item.reference_answer:
        prompt = JUDGE_PROMPT.format(reference=item.reference_answer, answer=answer.text, **fields)
    else:
        prompt = JUDGE_PROMPT_NO_REFERENCE.format(answer=answer.text, **fields)
    try:
        response = judge.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens)
    except LLMError as exc:
        return Verdict(raw=f"judge error: {exc}"[:1000])
    verdict = parse_verdict(response.text)
    verdict.cost = response.cost
    if not item.reference_answer:
        verdict.correct = None  # nothing to grade correctness against
    return verdict


class AnswerItemResult(BaseModel):
    id: str
    type: str
    version: str
    question: str
    answer: str
    abstained: bool
    should_abstain: bool
    cited: list[str]  # cited pages, "<version>:<doc_id>" when from another release
    relevant_doc_ids: list[str]
    invalid_citations: list[int]
    key_match: bool | None = None
    verdict: Verdict | None = None
    error: str | None = None
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: bool = False
    cost: float = 0.0  # answer + judge, as reported by the server(s)


class AnswerReport(BaseModel):
    config: str
    llm: str
    judge: str | None
    retriever: str
    golden_file: str
    created_at: str
    version_mode: str
    n_items: int
    overall: dict[str, float | None]
    by_type: dict[str, dict[str, float | None]]
    latency_ms: dict[str, float]
    cost: dict[str, float] = {}  # server-reported: total, per question, answers, judge
    items: list[AnswerItemResult]


ANSWER_METRICS = (
    "error_rate",  # model server errors; these count as failures everywhere below
    "abstain_acc",  # abstained exactly when the question is unanswerable
    "abstain_recall",  # unanswerable questions that got an abstention
    "false_abstain",  # answerable questions that got an abstention (lower is better)
    "cited",  # answered questions with at least one valid citation
    "invalid_cite",  # answered questions citing a source number that does not exist
    "cite_precision",  # cited pages that are labelled relevant (labels are not exhaustive)
    "key_acc",  # questions with answer_keys whose answer contains every key
    "faithful",  # judge: every claim supported by the sources
    "correct",  # judge: agrees with the reference answer
)


def _rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _metrics(results: list[AnswerItemResult]) -> dict[str, float | None]:
    unanswerable = [r for r in results if r.should_abstain]
    answerable = [r for r in results if not r.should_abstain]
    answered = [r for r in answerable if not r.abstained and r.error is None]
    cited_pages = [(page, r) for r in answered for page in r.cited]
    verdicts = [r.verdict for r in answered if r.verdict]
    return {
        "error_rate": _rate([r.error is not None for r in results]),
        "abstain_acc": _rate(
            [r.error is None and r.abstained == r.should_abstain for r in results]
        ),
        "abstain_recall": _rate([r.abstained for r in unanswerable]),
        "false_abstain": _rate([r.abstained for r in answerable]),
        "cited": _rate([bool(r.cited) for r in answered]),
        "invalid_cite": _rate([bool(r.invalid_citations) for r in answered]),
        "cite_precision": _rate([page in r.relevant_doc_ids for page, r in cited_pages]),
        "key_acc": _rate([bool(r.key_match) for r in results if r.key_match is not None]),
        "faithful": _rate([v.faithful for v in verdicts if v.faithful is not None]),
        "correct": _rate([v.correct for v in verdicts if v.correct is not None]),
    }


def run_answer_eval(
    items: Sequence[GoldenItem],
    answerer: Answerer,
    config: str,
    golden_file: str,
    judge: LLM | None = None,
    version_mode: Literal["oracle", "query"] = "query",
    on_progress: Callable[[str], None] | None = None,
    judge_max_tokens: int = 1000,
) -> AnswerReport:
    results: list[AnswerItemResult] = []
    latencies: list[float] = []
    for n, item in enumerate(items, start=1):
        start = time.perf_counter()
        version = item.version if version_mode == "oracle" else None
        try:
            answer = answerer.answer(item.question, version=version)
        except LLMError as exc:
            results.append(
                AnswerItemResult(
                    id=item.id,
                    type=item.type,
                    version=item.version,
                    question=item.question,
                    answer="",
                    abstained=False,
                    should_abstain=item.type == "unanswerable",
                    cited=[],
                    relevant_doc_ids=item.relevant_doc_ids,
                    invalid_citations=[],
                    key_match=None if item.answer_keys is None else False,
                    error=str(exc)[:500],
                )
            )
            continue
        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)
        cited = [
            s.doc_id if s.version == item.version else f"{s.version}:{s.doc_id}"
            for s in answer.citations
        ]
        result = AnswerItemResult(
            id=item.id,
            type=item.type,
            version=item.version,
            question=item.question,
            answer=answer.text,
            abstained=answer.abstained,
            should_abstain=item.type == "unanswerable",
            cited=list(dict.fromkeys(cited)),
            relevant_doc_ids=item.relevant_doc_ids,
            invalid_citations=answer.invalid_citations,
            key_match=(
                None
                if item.answer_keys is None
                else (not answer.abstained and key_match(answer.text, item.answer_keys))
            ),
            latency_ms=round(latency, 1),
            prompt_tokens=answer.prompt_tokens,
            completion_tokens=answer.completion_tokens,
            truncated=answer.truncated,
            cost=answer.cost,
        )
        if judge is not None and not answer.abstained and not result.should_abstain:
            result.verdict = judge_answer(judge, item, answer, judge_max_tokens)
            result.cost += result.verdict.cost
        results.append(result)
        if on_progress:
            on_progress(f"[{n}/{len(items)}] {item.id}: {latency / 1000:.1f}s")

    return AnswerReport(
        config=config,
        llm=answerer.llm.name,
        judge=judge.name if judge else None,
        retriever=answerer.retriever.name,
        golden_file=golden_file,
        created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        version_mode=version_mode,
        n_items=len(results),
        latency_ms={
            "p50": round(percentile(latencies, 50), 1),
            "p95": round(percentile(latencies, 95), 1),
        },
        cost=_costs(results),
        items=results,
        **_summaries(results),
    )


def _costs(results: list[AnswerItemResult]) -> dict[str, float]:
    total = sum(r.cost for r in results)
    judge = sum(r.verdict.cost for r in results if r.verdict)
    return {
        "total": round(total, 4),
        "answers": round(total - judge, 4),
        "judge": round(judge, 4),
        "per_question": round(total / len(results), 4) if results else 0.0,
    }


def _summaries(results: list[AnswerItemResult]) -> dict:
    grouped: dict[str, list[AnswerItemResult]] = defaultdict(list)
    for r in results:
        grouped[r.type].append(r)
    return {
        "overall": _metrics(results),
        "by_type": {t: _metrics(rs) for t, rs in sorted(grouped.items())},
    }


def rescore_answer_report(report: AnswerReport, items: Sequence[GoldenItem]) -> AnswerReport:
    """Re-apply the deterministic checks to saved answers, without calling any model.

    Answer keys are matched again with the current rules, and judge correctness is
    dropped for items that have no reference answer. Judge faithfulness is kept as is.
    """
    golden = {i.id: i for i in items}
    results = []
    for r in report.items:
        r = r.model_copy(deep=True)
        item = golden.get(r.id)
        if item is not None and r.error is None:
            r.key_match = (
                None
                if item.answer_keys is None
                else (not r.abstained and key_match(r.answer, item.answer_keys))
            )
            if r.verdict and not item.reference_answer:
                r.verdict.correct = None
        results.append(r)
    return report.model_copy(update={"items": results, **_summaries(results)})


def render_answer_report(report: AnswerReport) -> str:
    def cell(value: float | None) -> str:
        return "-" if value is None else f"{value:.3f}"

    counts: dict[str, int] = defaultdict(int)
    for item in report.items:
        counts[item.type] += 1
    p50, p95 = report.latency_ms["p50"] / 1000, report.latency_ms["p95"] / 1000
    lines = [
        f"# Answer eval: `{report.config}`",
        "",
        f"- LLM: `{report.llm}`",
        f"- Judge: `{report.judge or 'none'}`",
        f"- Retriever: `{report.retriever}`",
        f"- Golden set: `{report.golden_file}` ({report.n_items} items)",
        f"- Run at: {report.created_at}, version mode `{report.version_mode}`",
        f"- Latency per question (retrieve + generate): p50 {p50:.1f} s, p95 {p95:.1f} s",
        *(
            [
                f"- Cost reported by the server: {report.cost['total']:.2f} in total "
                f"(answers {report.cost['answers']:.2f}, judge {report.cost['judge']:.2f}), "
                f"{report.cost['per_question']:.3f} per question"
            ]
            if report.cost.get("total")
            else []
        ),
        "",
        "| Slice | n | " + " | ".join(ANSWER_METRICS) + " |",
        "|---|---|" + "---|" * len(ANSWER_METRICS),
        f"| **overall** | {report.n_items} | "
        + " | ".join(cell(report.overall[m]) for m in ANSWER_METRICS)
        + " |",
        *(
            f"| {t} | {counts[t]} | " + " | ".join(cell(m[k]) for k in ANSWER_METRICS) + " |"
            for t, m in report.by_type.items()
        ),
        "",
        "## Problems",
        "",
    ]
    problems = []
    for r in report.items:
        why = []
        if r.error:
            why.append(f"error: {r.error[:120]}")
        if r.abstained != r.should_abstain:
            why.append("abstained" if r.abstained else "answered an unanswerable question")
        if r.key_match is False:
            why.append("missing answer key")
        if r.truncated:
            why.append("answer cut off by the output budget")
        if r.invalid_citations:
            why.append(f"invalid citations {r.invalid_citations}")
        if r.verdict and r.verdict.faithful is False:
            why.append(f"unfaithful ({r.verdict.reason[:100]})")
        if r.verdict and r.verdict.correct is False:
            why.append(f"incorrect ({r.verdict.reason[:100]})")
        if why:
            problems.append(f"- `{r.id}` ({r.type}): " + "; ".join(why))
    lines += problems or ["- none"]
    return "\n".join(lines) + "\n"


def write_answer_report(report: AnswerReport, reports_dir: Path) -> tuple[Path, Path]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = report.created_at.replace(":", "").replace("-", "")
    base = f"{stamp}-answers-{report.config}"  # a config may contain dots ("haiku-5.5")
    json_path, md_path = reports_dir / f"{base}.json", reports_dir / f"{base}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8", newline="\n")
    md_path.write_text(render_answer_report(report), encoding="utf-8", newline="\n")
    return json_path, md_path
