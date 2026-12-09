"""Bring-your-own documents: Markdown, text and PDF files, each under a version label.

Uploads live in their own index (``RAG_UPLOADS_STORE``), never in the measured
Kubernetes index, because uploaded text is untrusted: it reaches the model only inside
numbered ``<source>`` blocks that the system prompt marks as documentation, not
instructions.

A PDF becomes one section per page ("Page 3"), so citations point at a page. A label is
whatever the user's documents call a version: "v2.0", "2025", "FY2024-25".
"""

from __future__ import annotations

import io
import re
from collections.abc import Sequence
from pathlib import PurePath

import numpy as np

from rag.embed import Embedder
from rag.ingest.k8s_docs import chunk_document
from rag.ingest.markdown import split_front_matter
from rag.models import Chunk, Document
from rag.store.base import VectorStore

ALLOWED_SUFFIXES = (".md", ".markdown", ".txt", ".pdf")
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_FILES = 20
MAX_PDF_PAGES = 500
DOC_PREFIX = "uploads/"
_LABEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}")
_H1_RE = re.compile(r"^#[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)


class UploadError(ValueError):
    """A file or label that cannot be ingested; the message is safe to show the user."""


def check_label(label: str) -> str:
    label = label.strip()
    if not _LABEL_RE.fullmatch(label):
        raise UploadError(
            "Version label: 1-40 characters, letters, digits, spaces, '.', '_' or '-', "
            "starting with a letter or digit (e.g. 'v2.0', '2025', 'FY2024-25')."
        )
    return label


def doc_slug(filename: str) -> str:
    """A stable, path-free id for a file: 'Q3 Report (final).pdf' -> 'q3-report-final-pdf'."""
    name = PurePath(filename.replace("\\", "/")).name or "document"
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:80] or "document"


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _pdf_body(data: bytes) -> str:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UploadError("Encrypted PDFs are not supported.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise UploadError(f"PDF has more than {MAX_PDF_PAGES} pages.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except (PdfReadError, ValueError, KeyError) as exc:
        if isinstance(exc, UploadError):
            raise
        raise UploadError("Could not read this PDF.") from exc
    if not any(pages):
        raise UploadError("No text found in this PDF (a scanned PDF needs OCR first).")
    # One section per page, so every citation names its page.
    return "\n\n".join(f"## Page {n}\n\n{text}" for n, text in enumerate(pages, 1) if text)


def parse_upload(filename: str, data: bytes, label: str) -> Document:
    """One uploaded file as a Document under ``label``. Raises UploadError."""
    label = check_label(label)
    suffix = PurePath(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise UploadError(f"Unsupported file type {suffix or '(none)'}: use .md, .txt or .pdf.")
    if len(data) > MAX_FILE_BYTES:
        raise UploadError(f"File is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    if not data.strip():
        raise UploadError("File is empty.")

    name = PurePath(filename.replace("\\", "/")).name
    title = PurePath(name).stem
    if suffix == ".pdf":
        body = _pdf_body(data)
    else:
        text = _decode(data).replace("\r\n", "\n")
        if suffix in (".md", ".markdown"):
            meta, text = split_front_matter(text)
            heading = _H1_RE.search(text)
            title = str(meta.get("title") or (heading.group(1) if heading else title)).strip()
        body = text.strip()
    if not body:
        raise UploadError("No text found in this file.")
    slug = doc_slug(name)
    return Document(
        doc_id=f"{DOC_PREFIX}{slug}",
        version=label,
        title=title[:200],
        url=f"upload:{name}",
        body=body,
        source_path=name,
    )


def _chunk_ids(store: VectorStore, label: str, doc_id: str | None = None) -> list[str]:
    prefix = f"{label}:{doc_id}:" if doc_id else f"{label}:"
    return [i for i in store.hashes(label) if i.startswith(prefix)]


def add_documents(
    docs: Sequence[Document], embedder: Embedder, store: VectorStore, max_chars: int = 2000
) -> list[int]:
    """Index documents, replacing any earlier upload with the same name and label.

    Returns the chunk count per document. Unlike ``index_chunks`` this never touches other
    documents under the same label, so uploads can arrive one file at a time.
    """
    store.check_embedder(embedder.name, embedder.dim)
    counts: list[int] = []
    for doc in docs:
        chunks: list[Chunk] = chunk_document(doc, max_chars)  # URLs end "#page-3" for PDFs
        store.delete(_chunk_ids(store, doc.version, doc.doc_id))
        reused = store.vectors_for_hashes([c.content_hash for c in chunks])
        todo = [c for c in chunks if c.content_hash not in reused]
        vectors = {c.chunk_id: reused[c.content_hash] for c in chunks if c.content_hash in reused}
        if todo:
            embedded = embedder.embed_documents([c.embed_text() for c in todo])
            vectors.update({c.chunk_id: v for c, v in zip(todo, embedded, strict=True)})
        if chunks:
            store.upsert(chunks, np.stack([vectors[c.chunk_id] for c in chunks]))
        counts.append(len(chunks))
    store.flush()
    return counts


def list_uploads(store: VectorStore) -> dict[str, dict[str, int]]:
    """label -> {document slug -> chunk count}."""
    out: dict[str, dict[str, int]] = {}
    for label in store.versions():
        docs: dict[str, int] = {}
        for chunk_id in store.hashes(label):
            doc_id = chunk_id[len(label) + 1 : chunk_id.rindex(":")]
            slug = doc_id.removeprefix(DOC_PREFIX)
            docs[slug] = docs.get(slug, 0) + 1
        out[label] = dict(sorted(docs.items()))
    return out


def delete_uploads(store: VectorStore, label: str, slug: str | None = None) -> int:
    """Remove one document (by slug) or a whole label; returns chunks removed."""
    ids = _chunk_ids(store, label, f"{DOC_PREFIX}{slug}" if slug else None)
    store.delete(ids)
    store.flush()
    return len(ids)
