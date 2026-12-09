"""Answers with citations and abstention, the answer eval, and the HTTP LLM client. Offline."""

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from rag.answer import ABSTAIN_TEXT, Answerer, format_sources, is_abstention, parse_citations
from rag.embed import HashEmbedder
from rag.evals.answers import (
    judge_answer,
    key_match,
    parse_verdict,
    render_answer_report,
    rescore_answer_report,
    run_answer_eval,
    write_answer_report,
)
from rag.evals.runner import load_golden
from rag.indexer import index_chunks
from rag.ingest.k8s_docs import build_chunks
from rag.llm import LLMError, OpenAICompatibleLLM, ScriptedLLM
from rag.models import Chunk, GoldenItem, SearchHit
from rag.retrieval import BM25Retriever, VersionAwareRetriever
from rag.store.local import LocalStore

FIXTURES = Path(__file__).parent / "fixtures"
VERSION = "1.36"
LIFECYCLE = "concepts/workloads/pods/pod-lifecycle"


def _hit(n: int, text: str = "Some text.", version: str = VERSION) -> SearchHit:
    chunk = Chunk(
        chunk_id=f"{version}:doc{n}:0",
        doc_id=f"doc{n}",
        version=version,
        title=f"Doc {n}",
        section="Intro",
        anchor="",
        url=f"https://example.test/doc{n}",
        text=text,
        content_hash=str(n),
    )
    return SearchHit(chunk=chunk, score=1.0, rank=n)


def test_format_sources_numbers_and_budget():
    text, sources = format_sources([_hit(1, "a" * 100), _hit(2, "b" * 100), _hit(3)], 400)
    assert [s.number for s in sources] == [1, 2]  # the third would exceed the budget
    assert '<source id="1" release="1.36" title="Doc 1" section="Intro">' in text
    # A first source bigger than the whole budget is truncated, never dropped.
    text, sources = format_sources([_hit(1, "x" * 5000)], 300)
    assert len(sources) == 1 and len(text) <= 320
    assert format_sources([], 300) == ("", [])


def test_parse_citations_and_abstention():
    _, sources = format_sources([_hit(1), _hit(2), _hit(3)], 10_000)
    cited, invalid = parse_citations("Yes [2]. Also [1, 3] and [2] again, not [9].", sources)
    assert [s.number for s in cited] == [2, 1, 3] and invalid == [9]
    assert is_abstention(ABSTAIN_TEXT) and is_abstention("I do not know.") and is_abstention("")
    assert not is_abstention("The default is 30 seconds [1]. I don't know about 1.20.")


@pytest.fixture
def store(tmp_path: Path) -> LocalStore:
    docs = tmp_path / "docs"
    shutil.copytree(FIXTURES / "docs", docs)
    s = LocalStore(tmp_path / "index")
    index_chunks(build_chunks(docs, VERSION, max_chars=400), HashEmbedder(), s, VERSION)
    return s


def test_answerer_cites_sources_and_skips_llm_without_hits(store: LocalStore):
    llm = ScriptedLLM(lambda messages: "<think>hmm</think>Pods get 30 seconds [1]. See [7].")
    answerer = Answerer(BM25Retriever(store), llm, max_sources=3)
    answer = answerer.answer("pod termination grace period", version=VERSION)
    assert answer.text == "Pods get 30 seconds [1]. See [7]."  # reasoning block stripped
    assert not answer.abstained and answer.invalid_citations == [7]
    assert answer.citations[0].number == 1 and answer.citations[0].version == VERSION
    assert answer.versions == [VERSION] and answer.context.startswith('<source id="1"')
    assert "context" not in answer.model_dump()  # source text stays out of saved reports
    system, user = llm.calls[0]
    assert "only facts stated in the sources" in system["content"]
    assert user["content"].endswith("Question: pod termination grace period")

    nothing = answerer.answer("zebrafish quantum entanglement", version=VERSION)
    assert nothing.abstained and nothing.text == ABSTAIN_TEXT and len(llm.calls) == 1


def test_key_match_is_token_exact_and_ignores_citations():
    assert key_match("The default is 6 retries [2].", [["6", "six"]])
    assert not key_match("Kubernetes v1.36 docs [6].", [["6", "six"]])
    assert key_match("Ports 30000 – 32767 [1]", [["30000-32767"]])
    assert key_match("Use kubectl drain --ignore-daemonsets.", [["--ignore-daemonsets"]])
    assert key_match("Allow, Forbid or Replace", [["Allow"], ["Forbid"], ["Replace"]])
    assert not key_match("Allow or Forbid", [["Allow"], ["Forbid"], ["Replace"]])
    assert key_match("Up to 1 MiB [3].", [["1MiB", "1 MiB"]])
    # Field names may follow a dot; numbers may not.
    assert key_match("Set `.spec.ttlSecondsAfterFinished` [1].", [["ttlSecondsAfterFinished"]])
    assert not key_match("Version 1.6 [1].", [["6"]])


def test_parse_verdict_is_strict():
    v = parse_verdict('Sure: {"faithful": true, "correct": false, "reason": "says GA"}')
    assert v.faithful is True and v.correct is False and v.reason == "says GA"
    assert parse_verdict('{"faithful": "yes"}').faithful is None  # not a boolean: no verdict
    garbage = parse_verdict("I think it is fine")
    assert garbage.faithful is None and garbage.correct is None and garbage.raw


def test_answer_eval_scores_abstention_keys_citations_and_judge(store: LocalStore, tmp_path):
    items = load_golden(FIXTURES / "golden.jsonl")
    items.append(
        GoldenItem(
            id="key-1",
            question="What is the default grace period for pod termination?",
            type="exact_string",
            version=VERSION,
            relevant_doc_ids=[LIFECYCLE],
            reference_answer="30 seconds",
            answer_keys=[["30 seconds"]],
        )
    )

    def reply(messages):
        question = messages[-1]["content"].rsplit("Question: ", 1)[-1]
        if "grace period" in question:
            return "The default grace period is 30 seconds [1]."
        if any(i.type == "unanswerable" and i.question == question for i in items):
            return ABSTAIN_TEXT
        return "It works like this [1] and [5]."

    retriever = VersionAwareRetriever(BM25Retriever(store), store.versions())
    judge = ScriptedLLM(lambda m: '{"faithful": true, "correct": null, "reason": "ok"}', "judge")
    report = run_answer_eval(
        items, Answerer(retriever, ScriptedLLM(reply)), "t", "golden.jsonl", judge=judge
    )
    o = report.overall
    assert o["error_rate"] == 0 and o["abstain_acc"] == 1.0 and o["abstain_recall"] == 1.0
    assert o["false_abstain"] == 0 and o["key_acc"] == 1.0 and o["faithful"] == 1.0
    assert o["correct"] is None  # the judge gave no correctness verdicts
    assert 0 < o["invalid_cite"] <= 1  # "[5]" does not exist when fewer sources were shown
    by_id = {r.id: r for r in report.items}
    assert by_id["key-1"].cited == [LIFECYCLE] and by_id["key-1"].verdict.reason == "ok"
    assert all(r.verdict is None for r in report.items if r.should_abstain)
    md = render_answer_report(report)
    assert "| **overall** |" in md and "## Problems" in md
    dotted = write_answer_report(report.model_copy(update={"config": "m-5.5"}), tmp_path)
    assert [p.name.split("answers-")[1] for p in dotted] == ["m-5.5.json", "m-5.5.md"]
    json_path, md_path = write_answer_report(report, tmp_path)
    assert json_path.name.endswith("answers-t.json") and b"\r\n" not in md_path.read_bytes()
    assert '"context"' not in json_path.read_text(encoding="utf-8")


def test_answer_eval_counts_server_errors_as_failures(store: LocalStore):
    def boom(messages):
        raise LLMError("server down")

    item = GoldenItem(
        id="x",
        question="startup probe",
        type="exact_string",
        version=VERSION,
        relevant_doc_ids=[LIFECYCLE],
        answer_keys=[["probe"]],
    )
    report = run_answer_eval([item], Answerer(BM25Retriever(store), ScriptedLLM(boom)), "e", "g")
    assert report.overall["error_rate"] == 1.0 and report.overall["abstain_acc"] == 0.0
    assert report.overall["key_acc"] == 0.0 and "error: server down" in render_answer_report(report)


class _Handler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def do_POST(self):  # noqa: N802 - http.server API
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Handler.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), **body})
        if body["model"] == "thinker":  # spent the whole budget reasoning
            reply = {"choices": [{"finish_reason": "length", "message": {"content": ""}}]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())
            return
        if body["model"] == "broken":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"model crashed")
            return
        reply = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": "<think>x</think> ready"}}
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 1, "cost": 0.25},
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *args):
        pass


def test_openai_compatible_client_against_a_stub_server():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        llm = OpenAICompatibleLLM(base + "/", "local-model", api_key="test-key", timeout=10)
        reply = llm.chat([{"role": "user", "content": "hi"}], max_tokens=5)
        assert reply.text == "ready" and reply.prompt_tokens == 12 and reply.latency_ms > 0
        assert reply.cost == 0.25 and reply.finish_reason == "stop"
        sent = _Handler.seen[-1]
        assert sent["path"] == "/v1/chat/completions" and sent["auth"] == "Bearer test-key"
        assert sent["max_tokens"] == 5 and sent["temperature"] == 0.0 and not sent["stream"]

        hi = [{"role": "user", "content": "x"}]
        with pytest.raises(LLMError, match="without an answer"):
            OpenAICompatibleLLM(base, "thinker", timeout=10).chat(hi)
        with pytest.raises(LLMError, match="HTTP 500: model crashed"):
            OpenAICompatibleLLM(base, "broken", timeout=10).chat([{"role": "user", "content": "x"}])
    finally:
        server.shutdown()
    with pytest.raises(LLMError, match="Cannot reach"):
        OpenAICompatibleLLM(base, "local-model", timeout=2).chat([{"role": "user", "content": "x"}])


def test_judge_skips_correctness_without_a_reference():
    from rag.answer import Answer

    answer = Answer(
        question="q",
        versions=[],
        text="StatefulSet [1].",
        abstained=False,
        citations=[],
        invalid_citations=[],
        sources=[],
        llm="x",
        context="<source/>",
    )
    judge = ScriptedLLM(lambda m: '{"faithful": true, "correct": false, "reason": "r"}', "j")
    no_ref = GoldenItem(
        id="a", question="q", type="single_hop", version=VERSION, relevant_doc_ids=["d"]
    )
    v = judge_answer(judge, no_ref, answer)
    assert v.faithful is True and v.correct is None
    assert "REFERENCE ANSWER" not in judge.calls[-1][0]["content"]
    with_ref = no_ref.model_copy(update={"reference_answer": "StatefulSet"})
    assert judge_answer(judge, with_ref, answer).correct is False
    assert "REFERENCE ANSWER: StatefulSet" in judge.calls[-1][0]["content"]


def test_rescore_reapplies_keys_and_drops_unreferenced_correctness(store: LocalStore):
    items = [
        GoldenItem(
            id="k",
            question="Which Job field cleans up finished Jobs?",
            type="exact_string",
            version=VERSION,
            relevant_doc_ids=[LIFECYCLE],
            reference_answer="ttlSecondsAfterFinished",
            answer_keys=[["ttlSecondsAfterFinished"]],
        ),
        GoldenItem(
            id="n",
            question="pod termination grace period",
            type="single_hop",
            version=VERSION,
            relevant_doc_ids=[LIFECYCLE],
        ),
    ]
    llm = ScriptedLLM(lambda m: "Use .spec.ttlSecondsAfterFinished [1].")
    judge = ScriptedLLM(lambda m: '{"faithful": true, "correct": false, "reason": "r"}', "j")
    report = run_answer_eval(items, Answerer(BM25Retriever(store), llm), "r", "g", judge=judge)
    # Simulate a report saved by older rules: key missed, correctness graded without reference.
    for r in report.items:
        r.key_match = False if r.id == "k" else None
        r.verdict.correct = False
    old = report.model_copy(update=_summaries_of(report.items))
    new = rescore_answer_report(old, items)
    by_id = {r.id: r for r in new.items}
    assert by_id["k"].key_match is True and by_id["k"].verdict.correct is False
    assert by_id["n"].verdict.correct is None and by_id["n"].verdict.faithful is True
    assert new.overall["key_acc"] == 1.0 and new.overall["correct"] == 0.0
    assert old.items[0].key_match is False  # the saved report is not modified


def _summaries_of(results):
    from rag.evals.answers import _summaries

    return _summaries(list(results))
