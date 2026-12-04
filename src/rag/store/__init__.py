"""Store factory."""

from __future__ import annotations

from pathlib import Path

from rag.store.base import EmbedderMismatchError, VectorStore

__all__ = ["EmbedderMismatchError", "VectorStore", "make_store"]


def make_store(spec: str, database_url: str) -> VectorStore:
    """'postgres' or 'local:<dir>'."""
    if spec == "postgres":
        from rag.store.postgres import PostgresStore

        return PostgresStore(database_url)
    if spec.startswith("local:"):
        from rag.store.local import LocalStore

        return LocalStore(Path(spec.removeprefix("local:")))
    raise ValueError(f"Unknown store {spec!r}: use 'postgres' or 'local:<dir>'")
