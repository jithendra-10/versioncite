"""Retrievers: dense, BM25, hybrid (reciprocal rank fusion) and a reranking wrapper.

Each one is a single config in the ablation table, so they compose instead of
branching: ``Reranking(Hybrid([Dense, BM25]))`` is the full M2 pipeline.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from rag.embed import Embedder
from rag.models import SearchHit
from rag.store.base import VectorStore


class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int = 10, version: str | None = None) -> list[SearchHit]: ...


class DenseRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store
        self.name = f"dense[{embedder.name}]"

    def retrieve(self, query: str, k: int = 10, version: str | None = None) -> list[SearchHit]:
        return self.store.search(self.embedder.embed_query(query), k=k, version=version)


class BM25Retriever:
    def __init__(self, store: VectorStore) -> None:
        self.store = store
        self.name = "bm25"

    def retrieve(self, query: str, k: int = 10, version: str | None = None) -> list[SearchHit]:
        return self.store.text_search(query, k=k, version=version)


def rrf_fuse(rankings: Sequence[Sequence[SearchHit]], k: int, rrf_k: int = 60) -> list[SearchHit]:
    """Reciprocal rank fusion: score = sum over rankings of 1 / (rrf_k + rank).

    Ranks only, never raw scores, so cosine and BM25 scales never need calibrating.
    Ties keep first-seen order, which makes runs reproducible.
    """
    scores: dict[str, float] = {}
    first: dict[str, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            chunk_id = hit.chunk.chunk_id
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            first.setdefault(chunk_id, hit)
    order = sorted(scores, key=lambda cid: -scores[cid])[:k]  # sorted() is stable
    return [
        SearchHit(chunk=first[cid].chunk, score=scores[cid], rank=r)
        for r, cid in enumerate(order, start=1)
    ]


class HybridRetriever:
    """Runs each retriever for ``candidates`` hits and fuses them with RRF."""

    def __init__(self, retrievers: Sequence[Retriever], candidates: int = 50, rrf_k: int = 60):
        if len(retrievers) < 2:
            raise ValueError("Hybrid retrieval needs at least two retrievers")
        self.retrievers = list(retrievers)
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.name = "rrf(" + ", ".join(r.name for r in self.retrievers) + ")"

    def retrieve(self, query: str, k: int = 10, version: str | None = None) -> list[SearchHit]:
        n = max(k, self.candidates)
        rankings = [r.retrieve(query, k=n, version=version) for r in self.retrievers]
        return rrf_fuse(rankings, k=k, rrf_k=self.rrf_k)


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """A sentence-transformers cross-encoder, e.g. BAAI/bge-reranker-v2-m3."""

    def __init__(self, model_name: str, max_length: int = 512, batch_size: int = 16) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "Local rerankers need the 'embed' extra: uv sync --extra embed"
            ) from exc
        self._model = CrossEncoder(model_name, max_length=max_length)
        self.batch_size = batch_size
        self.name = model_name

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        scores = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]


class RerankingRetriever:
    """Fetches ``candidates`` hits from a first stage, reorders them with a reranker."""

    def __init__(self, first_stage: Retriever, reranker: Reranker, candidates: int = 30) -> None:
        self.first_stage = first_stage
        self.reranker = reranker
        self.candidates = candidates
        self.name = f"rerank[{reranker.name}, top {candidates}]({first_stage.name})"

    def retrieve(self, query: str, k: int = 10, version: str | None = None) -> list[SearchHit]:
        hits = self.first_stage.retrieve(query, k=max(k, self.candidates), version=version)
        scores = self.reranker.score(query, [h.chunk.embed_text() for h in hits])
        order = sorted(range(len(hits)), key=lambda i: -scores[i])[:k]
        return [
            SearchHit(chunk=hits[i].chunk, score=scores[i], rank=r)
            for r, i in enumerate(order, start=1)
        ]
