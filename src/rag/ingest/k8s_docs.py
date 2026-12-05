"""Load Kubernetes documentation (kubernetes/website, content/en/docs) for one release."""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

from rag.ingest.markdown import (
    FeatureGates,
    clean_hugo,
    feature_gate_summary,
    pack,
    split_front_matter,
    split_sections,
)
from rag.models import Chunk, Document

REPO_URL = "https://github.com/kubernetes/website.git"


def fetch_docs(version: str, raw_dir: Path) -> Path:
    """Shallow, sparse clone of one release branch: only content/en/docs is checked out."""
    dest = raw_dir / f"website-{version}"
    if dest.exists():
        return dest
    raw_dir.mkdir(parents=True, exist_ok=True)
    branch = f"release-{version}"
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            "--branch",
            branch,
            REPO_URL,
            str(dest),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(dest), "sparse-checkout", "set", "content/en/docs"], check=True
    )
    return dest


def doc_id_for(relative_path: str) -> str:
    """'concepts/workloads/pods/_index.md' -> 'concepts/workloads/pods'."""
    stem = relative_path.removesuffix(".md")
    if stem == "_index":
        return "index"
    return stem.removesuffix("/_index")


def docs_url(version: str, doc_id: str) -> str:
    """Versioned docs site, e.g. https://v1-36.docs.kubernetes.io/docs/concepts/.../"""
    host = f"https://v{version.replace('.', '-')}.docs.kubernetes.io"
    path = "" if doc_id == "index" else f"{doc_id}/"
    return f"{host}/docs/{path}"


FEATURE_GATES_DIR = "reference/command-line-tools-reference/feature-gates"


def load_feature_gates(docs_root: Path) -> FeatureGates:
    """Gate name -> stages, from the per-gate pages of this release."""
    gates: FeatureGates = {}
    folder = docs_root / FEATURE_GATES_DIR
    if not folder.is_dir():
        return gates
    for path in sorted(folder.glob("*.md")):
        meta, _ = split_front_matter(path.read_text(encoding="utf-8", errors="replace"))
        stages = meta.get("stages")
        if isinstance(stages, list) and stages:
            gates[str(meta.get("title") or path.stem).strip()] = [
                s for s in stages if isinstance(s, dict)
            ]
    return gates


def iter_documents(
    docs_root: Path,
    version: str,
    sections: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
) -> Iterator[Document]:
    """Yield cleaned documents.

    ``sections`` keeps only these top-level folders, e.g. ["concepts"].
    ``exclude`` drops path prefixes, e.g. ["reference/kubernetes-api"].
    """
    wanted = {s.strip("/") for s in sections} if sections else None
    feature_gates = load_feature_gates(docs_root)
    skipped = tuple(e.strip("/") + "/" for e in exclude or ())
    for path in sorted(docs_root.rglob("*.md")):
        relative = path.relative_to(docs_root).as_posix()
        if wanted and relative.split("/", 1)[0] not in wanted:
            continue
        if skipped and relative.startswith(skipped):
            continue
        meta, body = split_front_matter(path.read_text(encoding="utf-8", errors="replace"))
        if meta.get("draft") is True:
            continue
        body = clean_hugo(body, version, feature_gates)
        stages = meta.get("stages")
        if meta.get("content_type") == "feature_gate" and isinstance(stages, list):
            # The stage history lives only in front matter; without it a gate page says
            # what the gate does but never when it went beta or GA.
            summary = feature_gate_summary([s for s in stages if isinstance(s, dict)])
            body = f"{summary}\n\n{body}"
        description = str(meta.get("description") or "").strip()
        if description:
            body = f"{description}\n\n{body}".strip()
        if not body:
            continue
        doc_id = doc_id_for(relative)
        yield Document(
            doc_id=doc_id,
            version=version,
            title=str(meta.get("title") or doc_id.rsplit("/", 1)[-1]).strip(),
            url=docs_url(version, doc_id),
            body=body,
            source_path=relative,
        )


def chunk_document(doc: Document, max_chars: int = 2000) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in split_sections(doc.body):
        for piece in pack(section.text, max_chars):
            index = len(chunks)
            url = f"{doc.url}#{section.anchor}" if section.anchor else doc.url
            chunk = Chunk(
                chunk_id=f"{doc.version}:{doc.doc_id}:{index}",
                doc_id=doc.doc_id,
                version=doc.version,
                title=doc.title,
                section=" > ".join(section.path),
                anchor=section.anchor,
                url=url,
                text=piece,
                content_hash="",
            )
            chunk.content_hash = hashlib.sha256(chunk.embed_text().encode()).hexdigest()[:16]
            chunks.append(chunk)
    return chunks


def build_chunks(
    docs_root: Path,
    version: str,
    sections: Iterable[str] | None = None,
    max_chars: int = 2000,
    exclude: Iterable[str] | None = None,
) -> list[Chunk]:
    return [
        chunk
        for doc in iter_documents(docs_root, version, sections, exclude)
        for chunk in chunk_document(doc, max_chars)
    ]
