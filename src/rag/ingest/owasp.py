"""Load the OWASP Cheat Sheet Series (OWASP/CheatSheetSeries, cheatsheets/*.md, CC BY-SA 4.0).

A second corpus next to the Kubernetes docs: secure-coding guidance for the PR Security
Auditor (02-multi-agent-pipeline), served through the retrieval MCP server
(``rag.mcp_server``). It goes in its own index (``RAG_STORE=local:data/index-owasp``) under
one version label, ``owasp``, so it never mixes with the versioned Kubernetes releases.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterator
from pathlib import Path

from rag.ingest.k8s_docs import chunk_document
from rag.models import Chunk, Document

REPO_URL = "https://github.com/OWASP/CheatSheetSeries.git"
SITE = "https://cheatsheetseries.owasp.org/cheatsheets"
VERSION = "owasp"
_TITLE = re.compile(r"^#\s+(.+?)\s*$")


def fetch_cheatsheets(raw_dir: Path) -> Path:
    """Shallow, sparse clone of the default branch: only ``cheatsheets/`` is checked out.
    Returns the checkout; its commit is what the index was built from."""
    dest = raw_dir / "owasp-cheatsheets"
    if not dest.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO_URL, str(dest)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(dest), "sparse-checkout", "set", "cheatsheets"], check=True
        )
    return dest


def source_commit(checkout: Path) -> str:
    out = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return out.stdout.strip() or "unknown"


def iter_cheatsheets(folder: Path) -> Iterator[Document]:
    """One document per cheat sheet. The ``# Title`` line becomes the title, so section
    paths start at the ``##`` headings."""
    for path in sorted(folder.glob("*.md")):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        title = path.stem.replace("_", " ")
        if lines and (match := _TITLE.match(lines[0])):
            title, lines = match.group(1), lines[1:]
        body = "\n".join(lines).strip()
        if not body:
            continue
        yield Document(
            doc_id=path.stem,
            version=VERSION,
            title=title,
            url=f"{SITE}/{path.stem}.html",
            body=body,
            source_path=f"cheatsheets/{path.name}",
        )


def build_cheatsheet_chunks(folder: Path, max_chars: int = 2000) -> list[Chunk]:
    return [chunk for doc in iter_cheatsheets(folder) for chunk in chunk_document(doc, max_chars)]
