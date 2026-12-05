"""File-backed exact-search store: no database needed. Good for tests and small corpora."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from rag.lexical import BM25Index
from rag.models import Chunk, SearchHit
from rag.store.base import EmbedderMismatchError
from rag.versions import sort_versions


class LocalStore:
    """Writes to disk on close(), so batch upserts stay cheap."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._meta: dict[str, str] = {}
        self._dirty = False
        self._bm25: dict[str | None, BM25Index] = {}  # per version, rebuilt after writes
        self._load()

    # -- persistence -------------------------------------------------------
    def _load(self) -> None:
        meta_file = self.path / "meta.json"
        if not meta_file.exists():
            return
        self._meta = json.loads(meta_file.read_text(encoding="utf-8"))
        lines = (self.path / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        chunks = [Chunk.model_validate_json(line) for line in lines if line]
        vectors = np.load(self.path / "vectors.npy") if chunks else np.zeros((0, 0))
        for chunk, vec in zip(chunks, vectors, strict=True):
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = vec

    def _save(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        ids = list(self._chunks)
        (self.path / "chunks.jsonl").write_text(
            "".join(self._chunks[i].model_dump_json() + "\n" for i in ids), encoding="utf-8"
        )
        dim = int(self._meta.get("dim", 0))
        matrix = np.stack([self._vectors[i] for i in ids]) if ids else np.zeros((0, dim))
        np.save(self.path / "vectors.npy", matrix.astype(np.float32))
        (self.path / "meta.json").write_text(json.dumps(self._meta), encoding="utf-8")

    # -- VectorStore -------------------------------------------------------
    def check_embedder(self, name: str, dim: int) -> None:
        if not self._meta:
            self._meta = {"embedder": name, "dim": str(dim)}
            self._dirty = True
            return
        if self._meta.get("embedder") != name or int(self._meta.get("dim", 0)) != dim:
            raise EmbedderMismatchError(
                f"Index at {self.path} was built with {self._meta.get('embedder')} "
                f"(dim {self._meta.get('dim')}); current embedder is {name} (dim {dim})."
            )

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        for chunk, vec in zip(chunks, vectors, strict=True):
            self._chunks[chunk.chunk_id] = chunk
            self._vectors[chunk.chunk_id] = np.asarray(vec, dtype=np.float32)
        self._dirty = True
        self._bm25.clear()

    def delete(self, chunk_ids: Sequence[str]) -> None:
        for chunk_id in chunk_ids:
            self._chunks.pop(chunk_id, None)
            self._vectors.pop(chunk_id, None)
        self._dirty = True
        self._bm25.clear()

    def hashes(self, version: str) -> dict[str, str]:
        return {i: c.content_hash for i, c in self._chunks.items() if c.version == version}

    def vectors_for_hashes(self, content_hashes: Sequence[str]) -> dict[str, np.ndarray]:
        wanted = set(content_hashes)
        found: dict[str, np.ndarray] = {}
        for chunk_id, chunk in self._chunks.items():
            if chunk.content_hash in wanted and chunk.content_hash not in found:
                found[chunk.content_hash] = self._vectors[chunk_id]
        return found

    def versions(self) -> list[str]:
        return sort_versions({c.version for c in self._chunks.values()})

    def search(self, query: np.ndarray, k: int, version: str | None = None) -> list[SearchHit]:
        ids = [i for i, c in self._chunks.items() if version is None or c.version == version]
        if not ids:
            return []
        matrix = np.stack([self._vectors[i] for i in ids])
        scores = matrix @ np.asarray(query, dtype=np.float32)  # vectors are L2-normalized
        order = np.argsort(-scores, kind="stable")[:k]
        return [
            SearchHit(chunk=self._chunks[ids[j]], score=float(scores[j]), rank=r)
            for r, j in enumerate(order, start=1)
        ]

    def text_search(self, query: str, k: int, version: str | None = None) -> list[SearchHit]:
        index = self._bm25.get(version)
        if index is None:
            chunks = [c for c in self._chunks.values() if version is None or c.version == version]
            index = BM25Index([c.chunk_id for c in chunks], [c.embed_text() for c in chunks])
            self._bm25[version] = index
        return [
            SearchHit(chunk=self._chunks[chunk_id], score=score, rank=r)
            for r, (chunk_id, score) in enumerate(index.search(query, k), start=1)
        ]

    def count(self, version: str | None = None) -> int:
        return sum(1 for c in self._chunks.values() if version is None or c.version == version)

    def flush(self) -> None:
        if self._dirty:
            self._save()
            self._dirty = False

    def close(self) -> None:
        if self._dirty:
            self._save()
            self._dirty = False
