"""End to end on fixture docs: chunk -> index -> retrieve -> eval, with the offline embedder."""

import os
import shutil
from pathlib import Path

import pytest

from rag.embed import HashEmbedder
from rag.evals.runner import load_golden, render_markdown, run_retrieval_eval, write_report
from rag.indexer import index_chunks
from rag.ingest.k8s_docs import build_chunks
from rag.retrieval import BM25Retriever, DenseRetriever
from rag.store.base import EmbedderMismatchError
from rag.store.local import LocalStore

FIXTURES = Path(__file__).parent / "fixtures"
LIFECYCLE = "concepts/workloads/pods/pod-lifecycle"
PROBES = "tasks/configure-pod-container/configure-liveness-readiness-startup-probes"
VERSION = "1.36"


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    shutil.copytree(FIXTURES / "docs", root)
    return root


def _index(docs: Path, store_dir: Path):
    store = LocalStore(store_dir)
    stats = index_chunks(build_chunks(docs, VERSION, max_chars=400), HashEmbedder(), store, VERSION)
    store.close()
    return stats


def test_chunks_carry_metadata(docs: Path):
    chunks = build_chunks(docs, VERSION)
    by_section = {c.section: c for c in chunks if c.doc_id == LIFECYCLE}
    restart = by_section["Pod phase > Container restart policy"]
    assert restart.url.endswith(f"/docs/{LIFECYCLE}/#container-restart-policy")
    assert restart.embed_text().startswith("Pod Lifecycle > Pod phase > Container restart policy")
    assert "What's next" in by_section
    assert any("Feature state: Kubernetes v1.14 [stable]" in c.text for c in chunks)
    # _index.md with only a description becomes its own small doc
    assert any(c.doc_id == "concepts" for c in chunks)


def test_section_filter(docs: Path):
    chunks = build_chunks(docs, VERSION, sections=["tasks"])
    assert chunks and all(c.doc_id.startswith("tasks/") for c in chunks)
    kept = build_chunks(docs, VERSION, exclude=["concepts/workloads"])
    assert kept and not any(c.doc_id.startswith("concepts/workloads") for c in kept)


def test_incremental_indexing_and_deletion(docs: Path, tmp_path: Path):
    store_dir = tmp_path / "index"
    first = _index(docs, store_dir)
    assert first.added > 0 and first.updated == first.deleted == 0

    again = _index(docs, store_dir)
    assert again.added == again.updated == again.deleted == 0
    assert again.unchanged == first.added

    probe_doc = docs / f"{PROBES}.md"
    probe_doc.write_text(probe_doc.read_text().replace("non-zero", "with a non-zero status"))
    changed = _index(docs, store_dir)
    assert changed.updated == 1

    probe_doc.unlink()
    removed = _index(docs, store_dir)
    assert removed.deleted > 0
    assert LocalStore(store_dir).count(VERSION) == removed.total


def test_embedder_change_is_rejected(docs: Path, tmp_path: Path):
    store_dir = tmp_path / "index"
    _index(docs, store_dir)
    store = LocalStore(store_dir)
    with pytest.raises(EmbedderMismatchError):
        index_chunks(build_chunks(docs, VERSION), HashEmbedder(dim=64), store, VERSION)


def test_retrieval_and_eval_report(docs: Path, tmp_path: Path):
    store_dir = tmp_path / "index"
    _index(docs, store_dir)
    retriever = DenseRetriever(HashEmbedder(), LocalStore(store_dir))

    hits = retriever.retrieve("TCP liveness probe container port", k=3, version=VERSION)
    assert hits[0].chunk.doc_id.startswith("tasks/configure-pod-container/")
    assert [h.rank for h in hits] == [1, 2, 3]
    assert retriever.retrieve("anything", k=3, version="0.0") == []

    items = load_golden(FIXTURES / "golden.jsonl")
    report = run_retrieval_eval(items, retriever, "fixture", "golden.jsonl")
    assert report.n_items == 4 and report.n_scored == 3
    assert report.overall["recall@5"] == 1.0
    md = render_markdown(report)
    assert "| **overall** | 3 |" in md

    json_path, md_path = write_report(report, tmp_path / "reports")
    assert json_path.exists() and md_path.exists()


@pytest.mark.postgres
@pytest.mark.skipif(not os.getenv("RAG_TEST_DATABASE_URL"), reason="RAG_TEST_DATABASE_URL not set")
def test_postgres_store_roundtrip(docs: Path):
    from rag.store.postgres import PostgresStore

    store = PostgresStore(os.environ["RAG_TEST_DATABASE_URL"])
    store.conn.execute("DROP TABLE IF EXISTS chunks")
    store.conn.execute("DELETE FROM index_meta")
    try:
        stats = index_chunks(build_chunks(docs, VERSION), HashEmbedder(), store, VERSION)
        assert store.count(VERSION) == stats.added
        hits = DenseRetriever(HashEmbedder(), store).retrieve(
            "TCP liveness probe container port", k=3, version=VERSION
        )
        assert hits[0].chunk.doc_id.startswith("tasks/configure-pod-container/")

        bm25 = BM25Retriever(store)
        keyword = bm25.retrieve("periodSeconds failureThreshold", k=3, version=VERSION)
        assert keyword and keyword[0].chunk.doc_id == PROBES
        assert [h.rank for h in keyword] == list(range(1, len(keyword) + 1))
        assert bm25.retrieve("periodSeconds", k=3, version="0.0") == []
        # Punctuation in a user question must not reach a query parser.
        assert bm25.retrieve("what's a probe? (TCP: port)", k=3) is not None
    finally:
        store.close()
