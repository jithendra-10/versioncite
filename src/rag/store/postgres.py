"""PostgreSQL store: pgvector for dense search, ParadeDB pg_search for BM25."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from rag.models import Chunk, SearchHit
from rag.store.base import EmbedderMismatchError
from rag.versions import sort_versions

_COLUMNS = "chunk_id, doc_id, version, title, section, anchor, url, text, content_hash"


class PostgresStore:
    def __init__(self, database_url: str) -> None:
        self.conn = psycopg.connect(database_url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS index_meta (key text PRIMARY KEY, value text NOT NULL)"
        )

    def _ensure_chunks_table(self, dim: int) -> None:
        self.conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id     text PRIMARY KEY,
                doc_id       text NOT NULL,
                version      text NOT NULL,
                title        text NOT NULL,
                section      text NOT NULL,
                anchor       text NOT NULL,
                url          text NOT NULL,
                text         text NOT NULL,
                content_hash text NOT NULL,
                search_text  text NOT NULL,
                embedding    vector({int(dim)}) NOT NULL
            )
            """
        )
        # search_text is Chunk.embed_text() ("Title > Section" + text): what the embedder sees.
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS pg_search")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS chunks_bm25 ON chunks "
            "USING bm25 (chunk_id, search_text) WITH (key_field = 'chunk_id')"
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS chunks_version_idx ON chunks (version)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS chunks_hash_idx ON chunks (content_hash)")
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
            "ON chunks USING hnsw (embedding vector_cosine_ops)"
        )

    def check_embedder(self, name: str, dim: int) -> None:
        rows = dict(self.conn.execute("SELECT key, value FROM index_meta").fetchall())
        if not rows:
            self.conn.execute(
                "INSERT INTO index_meta (key, value) VALUES ('embedder', %s), ('dim', %s)",
                (name, str(dim)),
            )
        elif rows.get("embedder") != name or int(rows.get("dim", 0)) != dim:
            raise EmbedderMismatchError(
                f"Database index was built with {rows.get('embedder')} (dim {rows.get('dim')}); "
                f"current embedder is {name} (dim {dim}). Drop the chunks table to rebuild."
            )
        self._ensure_chunks_table(dim)

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        rows = [
            (
                c.chunk_id,
                c.doc_id,
                c.version,
                c.title,
                c.section,
                c.anchor,
                c.url,
                c.text,
                c.content_hash,
                c.embed_text(),
                np.asarray(v, dtype=np.float32),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        with self.conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO chunks ({_COLUMNS}, search_text, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (chunk_id) DO UPDATE SET
                    doc_id = EXCLUDED.doc_id, version = EXCLUDED.version,
                    title = EXCLUDED.title, section = EXCLUDED.section,
                    anchor = EXCLUDED.anchor, url = EXCLUDED.url, text = EXCLUDED.text,
                    content_hash = EXCLUDED.content_hash,
                    search_text = EXCLUDED.search_text, embedding = EXCLUDED.embedding
                """,
                rows,
            )

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            self.conn.execute("DELETE FROM chunks WHERE chunk_id = ANY(%s)", (list(chunk_ids),))

    def hashes(self, version: str) -> dict[str, str]:
        if not self._has_chunks_table():
            return {}
        rows = self.conn.execute(
            "SELECT chunk_id, content_hash FROM chunks WHERE version = %s", (version,)
        ).fetchall()
        return dict(rows)

    def vectors_for_hashes(self, content_hashes: Sequence[str]) -> dict[str, np.ndarray]:
        if not content_hashes or not self._has_chunks_table():
            return {}
        rows = self.conn.execute(
            "SELECT DISTINCT ON (content_hash) content_hash, embedding FROM chunks "
            "WHERE content_hash = ANY(%s)",
            (list(content_hashes),),
        ).fetchall()
        # pgvector hands back a Vector object (not an array) in recent versions.
        return {
            h: np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, dtype=np.float32)
            for h, v in rows
        }

    def versions(self) -> list[str]:
        if not self._has_chunks_table():
            return []
        rows = self.conn.execute("SELECT DISTINCT version FROM chunks").fetchall()
        return sort_versions(r[0] for r in rows)

    def search(self, query: np.ndarray, k: int, version: str | None = None) -> list[SearchHit]:
        q = np.asarray(query, dtype=np.float32)
        rows = self.conn.execute(
            f"""
            SELECT {_COLUMNS}, 1 - (embedding <=> %(q)s) AS score
            FROM chunks
            WHERE %(v)s::text IS NULL OR version = %(v)s
            ORDER BY embedding <=> %(q)s
            LIMIT %(k)s
            """,
            {"q": q, "v": version, "k": k},
        ).fetchall()
        return _hits(rows)

    def text_search(self, query: str, k: int, version: str | None = None) -> list[SearchHit]:
        if not self._has_chunks_table():
            return []
        # ||| is ParadeDB's match-any operator: the query is tokenized, not parsed, so
        # punctuation in a user question cannot break it.
        rows = self.conn.execute(
            f"""
            SELECT {_COLUMNS}, pdb.score(chunk_id) AS score
            FROM chunks
            WHERE search_text ||| %(t)s AND (%(v)s::text IS NULL OR version = %(v)s)
            ORDER BY score DESC, chunk_id
            LIMIT %(k)s
            """,
            {"t": query, "v": version, "k": k},
        ).fetchall()
        return _hits(rows)

    def count(self, version: str | None = None) -> int:
        if not self._has_chunks_table():
            return 0
        row = self.conn.execute(
            "SELECT count(*) FROM chunks WHERE %(v)s::text IS NULL OR version = %(v)s",
            {"v": version},
        ).fetchone()
        return int(row[0]) if row else 0

    def _has_chunks_table(self) -> bool:
        row = self.conn.execute("SELECT to_regclass('public.chunks')").fetchone()
        return bool(row and row[0])

    def flush(self) -> None:
        pass  # autocommit: every batch is already durable

    def close(self) -> None:
        self.conn.close()


def _hits(rows: list[tuple]) -> list[SearchHit]:
    """Rows of (_COLUMNS..., score) to ranked hits."""
    fields = _COLUMNS.split(", ")
    return [
        SearchHit(
            chunk=Chunk(**dict(zip(fields, row[:-1], strict=True))),
            score=float(row[-1]),
            rank=rank,
        )
        for rank, row in enumerate(rows, start=1)
    ]
