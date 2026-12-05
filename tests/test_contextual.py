"""Contextual Retrieval prompts, document windows and the cost measurement. Offline."""

from pathlib import Path

from rag.contextual import (
    build_context_messages,
    contextual_embed_text,
    document_window,
    measure_context_cost,
    render_context_report,
    write_context_report,
)
from rag.ingest.k8s_docs import chunk_document, iter_documents
from rag.llm import LLMError, ScriptedLLM, _cached_tokens

FIXTURES = Path(__file__).parent / "fixtures"


def test_document_window_whole_or_centred():
    assert document_window("short doc", "short", 100) == ("short doc", True)
    body = "a" * 500 + "TARGET chunk" + "b" * 500
    window, whole = document_window(body, "TARGET chunk", 100)
    assert not whole and len(window) == 100 and "TARGET chunk" in window
    # A chunk not found in the body falls back to the document start.
    assert document_window(body, "missing", 50) == (body[:50], False)


def test_messages_put_the_document_first_for_prefix_caching():
    doc = next(iter_documents(FIXTURES / "docs", "1.36"))
    chunks = chunk_document(doc, 400)
    first = build_context_messages(doc, doc.body, chunks[0])
    last = build_context_messages(doc, doc.body, chunks[-1])
    shared = first[1]["content"].split("<chunk>")[0]
    assert shared == last[1]["content"].split("<chunk>")[0]  # identical prefix per document
    assert first[1]["content"].startswith(f'<document title="{doc.title}">')
    assert contextual_embed_text(chunks[0], " About pods. ").startswith("About pods.\n\n")
    assert contextual_embed_text(chunks[0], "") == chunks[0].embed_text()


def test_cached_tokens_from_either_server_format():
    assert _cached_tokens({"usage": {"prompt_tokens_details": {"cached_tokens": 7}}}) == 7
    assert _cached_tokens({"timings": {"cache_n": 12}}) == 12
    assert _cached_tokens({}) == 0


def test_measure_context_cost_samples_times_and_projects(tmp_path: Path):
    docs = list(iter_documents(FIXTURES / "docs", "1.36"))
    calls = {"n": 0}

    def reply(messages):
        calls["n"] += 1
        if calls["n"] == 2:
            raise LLMError("server down")
        return "This chunk is about pod lifecycle."

    report = measure_context_cost(
        ScriptedLLM(reply),
        docs,
        lambda d: chunk_document(d, 400),
        "1.36",
        n_docs=2,
        per_doc=3,
        seed=1,
    )
    assert report.sample_docs == 2 and report.sample_chunks == len(report.items)
    assert all(
        sum(i.doc_id == d for i in report.items) <= 3 for d in {i.doc_id for i in report.items}
    )
    assert report.error_rate > 0 and sum(i.error is not None for i in report.items) == 1
    assert report.index_chunks == sum(len(chunk_document(d, 400)) for d in docs)
    assert report.projected_hours["this_version"] >= 0
    md = render_context_report(report)
    assert "Projected hours" in md and "error: server down" in md
    json_path, md_path = write_context_report(report, tmp_path)
    assert json_path.name.endswith("context-cost-1.36.json") and md_path.suffix == ".md"
    # Same seed, same sample.
    again = measure_context_cost(
        ScriptedLLM(lambda m: "x"),
        docs,
        lambda d: chunk_document(d, 400),
        "1.36",
        n_docs=2,
        per_doc=3,
        seed=1,
    )
    assert [i.chunk_id for i in again.items] == [i.chunk_id for i in report.items]


def test_sampling_favours_documents_with_more_chunks():
    from rag.contextual import sample_documents
    from rag.models import Document

    def doc(name: str) -> Document:
        return Document(doc_id=name, version="1", title=name, url="u", body=name, source_path=name)

    docs = [doc("big")] + [doc(f"small{i}") for i in range(9)]
    sizes = {"big": 90}

    def chunks(d):
        return [c for c in range(sizes.get(d.doc_id, 1))]

    hits = sum(
        sample_documents(docs, 1, 5, chunks, seed)[0][0].doc_id == "big" for seed in range(200)
    )
    assert hits > 150  # weight 90 of 99: picked ~91% of the time; uniform would be ~10%
    ((_, run),) = sample_documents([docs[0]], 1, 5, chunks, 3)
    assert len(run) == 5 and run == list(range(run[0], run[0] + 5))  # contiguous
