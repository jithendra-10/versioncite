"""Runtime settings, read from environment variables (prefix RAG_) or a .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # "postgres" uses database_url; "local:<dir>" keeps a file-backed index (no Docker needed).
    store: str = "postgres"
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    # A sentence-transformers model id, or "hash" / "hash:<dim>" for the offline test embedder.
    embedder: str = "BAAI/bge-m3"

    # Retrieval pipeline: "dense", "bm25" or "hybrid" (dense + BM25 fused with RRF).
    retriever: str = "hybrid"
    # A sentence-transformers cross-encoder id to rerank with; empty means no reranking.
    reranker: str = ""
    rerank_candidates: int = 10  # top 10 matched top 30 in the M2 sweep at 1/3 the cost
    # Tokens per query-chunk pair, and "" (fp32) or "int8" (dynamic quantization, CPU).
    rerank_max_length: int = 512
    rerank_quantize: str = ""

    # Pick the release from the question ("in 1.34"); otherwise search default_version
    # (empty = newest indexed). Off = search every indexed release at once.
    version_aware: bool = True
    default_version: str = ""

    # Answer generation: any OpenAI-compatible chat endpoint. Defaults fit llama.cpp's
    # llama-server on its default port; Ollama is http://localhost:11434/v1.
    llm_base_url: str = "http://localhost:8080/v1"
    llm_model: str = "qwen3-4b-instruct-2507"
    llm_api_key: str = ""  # only for hosted APIs; never commit it
    llm_timeout: float = 600.0
    # The judge defaults to the answering model; point it elsewhere to grade with another.
    judge_base_url: str = ""
    judge_model: str = ""
    # Output budgets include hidden reasoning on models that think before answering.
    judge_max_tokens: int = 1000
    answer_sources: int = 5
    answer_max_chars: int = 9000  # source text budget; small local models are slow to read
    answer_max_tokens: int = 400

    # The web app's "My documents": a separate index, so untrusted uploads never mix
    # into the measured docs index. "local:<dir>" or "postgres" (shares the database).
    uploads_store: str = "local:data/index-uploads"
    # Shown before server-reported costs in the web app, e.g. "₹" or "$"; empty hides cost.
    cost_unit: str = ""

    raw_dir: Path = Path("data/raw")
    reports_dir: Path = Path("evals/reports")

    chunk_max_chars: int = 2000

    def docs_root(self, version: str) -> Path:
        return self.raw_dir / f"website-{version}" / "content" / "en" / "docs"


def get_settings() -> Settings:
    return Settings()
