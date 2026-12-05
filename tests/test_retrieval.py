"""BM25, reciprocal rank fusion and reranking, offline."""

import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from rag.embed import HashEmbedder
from rag.evals.runner import load_golden, render_markdown, run_retrieval_eval
from rag.evals.sweep import render_sweep, run_rerank_sweep, write_sweep
from rag.indexer import index_chunks
from rag.ingest.k8s_docs import build_chunks
from rag.lexical import BM25Index, tokenize
from rag.models import Chunk, SearchHit
from rag.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    HybridRetriever,
    RerankingRetriever,
    VersionAwareRetriever,
    rerank_hits,
    rrf_fuse,
)
from rag.store.local import LocalStore
from rag.versions import detect_versions, sort_versions

FIXTURES = Path(__file__).parent / "fixtures"
PROBES = "tasks/configure-pod-container/configure-liveness-readiness-startup-probes"
VERSION = "1.36"


def _chunk(chunk_id: str, text: str = "x") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        version=VERSION,
        title=chunk_id,
        section="",
        anchor="",
        url=f"https://example.test/{chunk_id}",
        text=text,
        content_hash="0",
    )


def _hits(*ids: str) -> list[SearchHit]:
    return [SearchHit(chunk=_chunk(i), score=0.0, rank=r) for r, i in enumerate(ids, start=1)]


def test_tokenize_splits_camel_case_and_drops_stopwords():
    tokens = tokenize("How do I set runAsNonRoot on the kube-apiserver?")
    assert "runasnonroot" in tokens and {"run", "non", "root"} <= set(tokens)
    assert {"kube", "apiserver", "set"} <= set(tokens)
    assert not {"how", "do", "i", "on", "the"} & set(tokens)


def test_bm25_prefers_rare_terms_and_shorter_docs():
    index = BM25Index(
        ["a", "b", "c"],
        [
            "pod pod pod container",
            "pod eviction under node memory pressure",
            "pod " * 50 + "eviction",
        ],
    )
    ranked = index.search("node pressure eviction", k=3)
    assert [doc for doc, _ in ranked][:2] == ["b", "c"]
    assert index.search("nothing matches this", k=3) == []
    assert BM25Index([], []).search("pod", k=3) == []


def test_rrf_rewards_agreement_and_is_deterministic():
    fused = rrf_fuse([_hits("a", "b", "c"), _hits("c", "b", "d")], k=4)
    # c (ranks 3 and 1) edges out b (2 and 2); both beat docs only one list found.
    assert [h.chunk.chunk_id for h in fused] == ["c", "b", "a", "d"]
    assert [h.rank for h in fused] == [1, 2, 3, 4]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)
    assert fused[1].score == pytest.approx(2 / 62)
    # A tie keeps first-seen order.
    assert [h.chunk.chunk_id for h in rrf_fuse([_hits("x"), _hits("y")], k=2)] == ["x", "y"]


class _KeywordReranker:
    """Scores a text by how often it contains the word 'startup'."""

    name = "fake-reranker"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(t.lower().count("startup")) for t in texts]


@pytest.fixture
def store(tmp_path: Path) -> LocalStore:
    docs = tmp_path / "docs"
    shutil.copytree(FIXTURES / "docs", docs)
    s = LocalStore(tmp_path / "index")
    index_chunks(build_chunks(docs, VERSION, max_chars=400), HashEmbedder(), s, VERSION)
    return s


def test_bm25_and_hybrid_retrievers_on_local_store(store: LocalStore):
    bm25 = BM25Retriever(store)
    hits = bm25.retrieve("periodSeconds failureThreshold", k=3, version=VERSION)
    assert hits[0].chunk.doc_id == PROBES
    assert bm25.retrieve("periodSeconds", k=3, version="0.0") == []

    hybrid = HybridRetriever([DenseRetriever(HashEmbedder(), store), bm25], candidates=10)
    assert hybrid.name == "rrf(dense[hash:256], bm25)"
    fused = hybrid.retrieve("startup probe failureThreshold", k=5, version=VERSION)
    assert len(fused) == 5 and fused[0].chunk.doc_id == PROBES
    with pytest.raises(ValueError):
        HybridRetriever([bm25])


def test_bm25_index_is_rebuilt_after_writes(store: LocalStore):
    assert store.text_search("zebrafish", k=3) == []
    store.upsert([_chunk("1.36:new:0", "zebrafish sidecar")], HashEmbedder().embed_documents(["z"]))
    assert store.text_search("zebrafish", k=3)[0].chunk.chunk_id == "1.36:new:0"
    store.delete(["1.36:new:0"])
    assert store.text_search("zebrafish", k=3) == []


def test_reranker_reorders_first_stage_candidates(store: LocalStore):
    first = BM25Retriever(store)
    reranked = RerankingRetriever(first, _KeywordReranker(), candidates=10)
    hits = reranked.retrieve("probe", k=3, version=VERSION)
    assert len(hits) == 3 and [h.rank for h in hits] == [1, 2, 3]
    assert "startup" in hits[0].chunk.embed_text().lower()
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert reranked.name == "rerank[fake-reranker, top 10](bm25)"


def test_rerank_hits_reorders_only_the_scored_head():
    hits = _hits("a", "b", "c", "d")
    ranked = rerank_hits(hits, [0.1, 0.9], k=4)
    assert [h.chunk.chunk_id for h in ranked] == ["b", "a", "c", "d"]
    assert [h.rank for h in ranked] == [1, 2, 3, 4]
    assert [h.chunk.chunk_id for h in rerank_hits(hits, [0.1, 0.9], k=1)] == ["b"]


def test_reranking_retriever_returns_k_even_with_fewer_candidates(store: LocalStore):
    class Counting(_KeywordReranker):
        seen = 0

        def score(self, query, texts):
            Counting.seen = len(texts)
            return super().score(query, texts)

    first = DenseRetriever(HashEmbedder(), store)  # returns every chunk, unlike BM25
    hits = RerankingRetriever(first, Counting(), candidates=2).retrieve(
        "probe", k=5, version=VERSION
    )
    assert Counting.seen == 2 and len(hits) == 5


def test_cross_encoder_scores_come_back_in_input_order():
    class FakeModel:
        def predict(self, pairs, batch_size, show_progress_bar):
            lengths = [len(t) for _, t in pairs]
            assert lengths == sorted(lengths)  # batched shortest first
            return [float(n) for n in lengths]

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker._model, reranker.batch_size = FakeModel(), 8
    assert reranker.score("q", ["ccc", "a", "bb"]) == [3.0, 1.0, 2.0]
    assert reranker.score("q", []) == []


def test_rerank_sweep_rows_and_report(store: LocalStore, tmp_path: Path):
    items = load_golden(FIXTURES / "golden.jsonl")
    made: list[tuple[int, str]] = []

    def make(max_length: int, quantize: str) -> _KeywordReranker:
        made.append((max_length, quantize))
        return _KeywordReranker()

    report = run_rerank_sweep(
        items,
        HybridRetriever([DenseRetriever(HashEmbedder(), store), BM25Retriever(store)]),
        make,
        "fake-reranker",
        "golden.jsonl",
        candidates=(2, 4),
        max_lengths=(128,),
        quantizations=("", "int8"),
    )
    assert made == [(128, ""), (128, "int8")]
    assert report.n_scored == 3
    assert [(r.quantize, r.candidates) for r in report.rows] == [
        ("-", 0),
        ("", 2),
        ("", 4),
        ("int8", 2),
        ("int8", 4),
    ]
    assert all(r.latency_ms["p95"] >= r.latency_ms["p50"] >= 0 for r in report.rows)
    md = render_sweep(report)
    assert "| no reranker | - | - |" in md and "| int8 | 128 | 4 |" in md
    json_path, md_path = write_sweep(report, tmp_path)
    assert json_path.exists() and md_path.read_bytes().count(b"\r\n") == 0


@pytest.fixture
def two_versions(tmp_path: Path) -> LocalStore:
    docs = tmp_path / "docs"
    shutil.copytree(FIXTURES / "docs", docs)
    s = LocalStore(tmp_path / "multi")
    for v in ("1.35", VERSION):
        index_chunks(build_chunks(docs, v, max_chars=400), HashEmbedder(), s, v)
    return s


def test_detect_versions_only_counts_indexed_releases():
    known = ["1.33", "1.34", "1.35", "1.36"]
    assert detect_versions("In Kubernetes 1.34, is it beta?", known) == ["1.34"]
    assert detect_versions("kubelet v1.35.2 flags", known) == ["1.35"]
    assert detect_versions("from 1.33 to v1.36", known) == ["1.33", "1.36"]
    assert detect_versions("wait 1.5 seconds on 10.1.34.2", known) == []
    assert detect_versions("Kubernetes 1.30", known) == []
    assert sort_versions(["1.10", "1.9", "1.36", "1.9"]) == ["1.9", "1.10", "1.36"]


def test_version_aware_retriever_picks_the_release(two_versions: LocalStore):
    bm25 = BM25Retriever(two_versions)
    aware = VersionAwareRetriever(bm25, two_versions.versions())
    assert aware.default == VERSION and aware.name.startswith("version-aware[default 1.36]")

    # Unfiltered search mixes releases: every section exists twice.
    mixed = bm25.retrieve("startup probe failureThreshold", k=6)
    assert {h.chunk.version for h in mixed} == {"1.35", VERSION}

    assert {h.chunk.version for h in aware.retrieve("startup probe", k=6)} == {VERSION}
    named = aware.retrieve("startup probe in Kubernetes 1.35", k=6)
    assert {h.chunk.version for h in named} == {"1.35"}
    assert aware.resolve("probe", version="1.35") == ["1.35"]  # explicit filter wins
    both = aware.retrieve("startup probe 1.35 vs 1.36", k=6)
    assert {h.chunk.version for h in both} == {"1.35", VERSION}

    with pytest.raises(ValueError):
        VersionAwareRetriever(bm25, two_versions.versions(), default="1.20")
    with pytest.raises(ValueError):
        VersionAwareRetriever(bm25, [])


def test_wrong_version_hits_never_count_as_relevant(two_versions: LocalStore):
    items = [i for i in load_golden(FIXTURES / "golden.jsonl") if i.type != "unanswerable"]
    naive = run_retrieval_eval(items, BM25Retriever(two_versions), "n", "g", version_mode="query")
    aware = run_retrieval_eval(
        items,
        VersionAwareRetriever(BM25Retriever(two_versions), two_versions.versions()),
        "a",
        "g",
        version_mode="query",
    )
    oracle = run_retrieval_eval(items, BM25Retriever(two_versions), "o", "g")
    assert naive.version_mode == "query" and oracle.version_mode == "oracle"
    assert naive.overall["wrongver@5"] > 0
    assert aware.overall["wrongver@5"] == oracle.overall["wrongver@5"] == 0
    assert aware.overall["recall@5"] == oracle.overall["recall@5"]
    assert any(k.startswith("1.35:") for r in naive.items for k in r.retrieved_doc_ids)
    assert "Version mode: `query`" in render_markdown(naive)
