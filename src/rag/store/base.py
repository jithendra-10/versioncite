"""Vector store interface. Every store also records which embedder built it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from rag.models import Chunk, SearchHit


class EmbedderMismatchError(RuntimeError):
    """The index was built with a different embedder than the one in use now."""


class VectorStore(Protocol):
    def check_embedder(self, name: str, dim: int) -> None:
        """Record the embedder on first use; raise EmbedderMismatchError if it changed."""

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None: ...

    def delete(self, chunk_ids: Sequence[str]) -> None: ...

    def hashes(self, version: str) -> dict[str, str]:
        """chunk_id -> content_hash for one version, used for incremental indexing."""

    def vectors_for_hashes(self, content_hashes: Sequence[str]) -> dict[str, np.ndarray]:
        """content_hash -> stored vector, from any version. Lets a new release reuse the
        embeddings of every chunk whose embedded text did not change."""

    def versions(self) -> list[str]:
        """Indexed versions, oldest first."""

    def search(self, query: np.ndarray, k: int, version: str | None = None) -> list[SearchHit]:
        """Dense search: nearest chunks to a query embedding."""

    def text_search(self, query: str, k: int, version: str | None = None) -> list[SearchHit]:
        """BM25 keyword search over title, section and text."""

    def count(self, version: str | None = None) -> int: ...

    def flush(self) -> None:
        """Persist pending writes (a checkpoint during long indexing runs)."""

    def close(self) -> None: ...
