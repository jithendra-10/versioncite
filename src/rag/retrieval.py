"""Retrievers. M1 has dense-only search; hybrid search and reranking come in M2."""

from __future__ import annotations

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
