"""Incremental indexing: embed only new or changed chunks, delete chunks that disappeared."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from pydantic import BaseModel

from rag.embed import Embedder
from rag.models import Chunk
from rag.store.base import VectorStore


class IndexStats(BaseModel):
    version: str
    added: int = 0
    updated: int = 0
    deleted: int = 0
    unchanged: int = 0
    reused: int = 0  # added or updated chunks whose vector came from another version

    @property
    def total(self) -> int:
        return self.added + self.updated + self.unchanged


def index_chunks(
    chunks: Sequence[Chunk],
    embedder: Embedder,
    store: VectorStore,
    version: str,
    batch_size: int = 64,
    on_progress: Callable[[int, int], None] | None = None,
    flush_every: int = 10,
) -> IndexStats:
    """Embed and store new or changed chunks; delete chunks gone from the source.

    The store is flushed every ``flush_every`` batches, so an interrupted run
    resumes where it stopped: finished chunks come back as unchanged.

    A chunk whose embedded text already exists in the store (usually the same section
    in another release) reuses that vector instead of being embedded again. The
    content hash covers exactly the embedded text, and the store is pinned to one
    embedder, so the reused vector is the one the embedder would produce.
    """
    if any(c.version != version for c in chunks):
        raise ValueError(f"All chunks must belong to version {version}")
    store.check_embedder(embedder.name, embedder.dim)

    existing = store.hashes(version)
    stats = IndexStats(version=version)
    todo: list[Chunk] = []
    for chunk in chunks:
        previous = existing.get(chunk.chunk_id)
        if previous is None:
            stats.added += 1
            todo.append(chunk)
        elif previous != chunk.content_hash:
            stats.updated += 1
            todo.append(chunk)
        else:
            stats.unchanged += 1

    # Deletion propagation: anything indexed for this version that is no longer in the source.
    current_ids = {c.chunk_id for c in chunks}
    stale = [chunk_id for chunk_id in existing if chunk_id not in current_ids]
    if stale:
        store.delete(stale)
        stats.deleted = len(stale)

    cached = store.vectors_for_hashes(sorted({c.content_hash for c in todo}))
    if cached:
        reuse = [c for c in todo if c.content_hash in cached]
        for start in range(0, len(reuse), 1000):
            batch = reuse[start : start + 1000]
            store.upsert(batch, np.stack([cached[c.content_hash] for c in batch]))
        stats.reused = len(reuse)
        todo = [c for c in todo if c.content_hash not in cached]
        store.flush()

    for n, start in enumerate(range(0, len(todo), batch_size), start=1):
        batch = todo[start : start + batch_size]
        store.upsert(batch, embedder.embed_documents([c.embed_text() for c in batch]))
        if n % flush_every == 0:
            store.flush()
        if on_progress:
            on_progress(min(start + batch_size, len(todo)), len(todo))
    store.flush()
    return stats
