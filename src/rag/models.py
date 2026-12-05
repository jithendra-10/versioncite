"""Core data types shared by ingestion, retrieval and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Document(BaseModel):
    """One source page, cleaned of front matter and templating."""

    doc_id: str  # stable, version-independent id, e.g. "concepts/workloads/pods/pod-lifecycle"
    version: str  # e.g. "1.36"
    title: str
    url: str
    body: str
    source_path: str


class Chunk(BaseModel):
    """A retrievable unit: one heading section (or a slice of a long one)."""

    chunk_id: str
    doc_id: str
    version: str
    title: str
    section: str  # heading path, "Heading > Subheading"; empty for the intro
    anchor: str
    url: str  # deep link including the #anchor when there is one
    text: str
    content_hash: str

    def embed_text(self) -> str:
        """Text sent to the embedder: the heading path gives each chunk its context."""
        header = f"{self.title} > {self.section}" if self.section else self.title
        return f"{header}\n\n{self.text}"


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    rank: int  # 1-based


QuestionType = Literal[
    "single_hop", "multi_hop", "exact_string", "version_conflict", "unanswerable"
]


class GoldenItem(BaseModel):
    """One evaluation question. Relevance is judged at document level."""

    id: str
    question: str
    type: QuestionType
    version: str
    relevant_doc_ids: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    # Deterministic answer check for crisp facts: every group must match, and a group
    # matches if any of its alternatives appears (case-insensitive, whole token).
    # e.g. [["30 seconds", "30s"]] or [["Allow"], ["Forbid"], ["Replace"]].
    answer_keys: list[list[str]] | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _check_relevance(self) -> GoldenItem:
        if self.type == "unanswerable" and self.relevant_doc_ids:
            raise ValueError(f"{self.id}: unanswerable items must not list relevant_doc_ids")
        if self.type != "unanswerable" and not self.relevant_doc_ids:
            raise ValueError(f"{self.id}: answerable items need at least one relevant_doc_id")
        return self
