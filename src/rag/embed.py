"""Embedders. Real runs use a sentence-transformers model (BGE-M3 by default).

``HashEmbedder`` is a tiny lexical hashing embedder for tests and offline smoke
runs. It is not a baseline worth reporting.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashEmbedder:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hash:{dim}"

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for token in _TOKEN_RE.findall(text.lower()):
            h = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._embed(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 16, max_seq_length: int = 1024) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "Local embedding models need the 'embed' extra: uv sync --extra embed"
            ) from exc
        self._model = SentenceTransformer(model_name)
        # Chunks are capped at ~2000 chars, so a long max length only wastes memory.
        self._model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.name = model_name
        # sentence-transformers renamed this method; support both spellings.
        get_dim = getattr(self._model, "get_embedding_dimension", None)
        if get_dim is None:
            get_dim = self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim())

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 256,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def get_embedder(spec: str) -> Embedder:
    """'hash' or 'hash:<dim>' for the test embedder, otherwise a sentence-transformers id."""
    if spec == "hash" or spec.startswith("hash:"):
        _, _, dim = spec.partition(":")
        return HashEmbedder(int(dim) if dim else 256)
    return SentenceTransformerEmbedder(spec)
