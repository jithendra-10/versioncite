"""Retrieval as an MCP server (M6): one read-only tool, ``search_docs``, over any index.

The PR Security Auditor (02-multi-agent-pipeline) starts it over stdio on the OWASP cheat
sheets index, so its reviewers can look up secure-coding guidance::

    rag serve-mcp --store local:data/index-owasp --corpus "OWASP Cheat Sheet Series"

The same server works on the Kubernetes index (``--store local:data/index``), where the
``version`` argument picks a release. It uses the retrieval pipeline the CLI uses
(``RAG_RETRIEVER``, ``RAG_RERANKER``, version-aware by default) and loads the embedding model
on the first search, not at start-up, so a client's handshake is not held up by it.

Output is plain text, one numbered passage per hit with its title, section, document id and
deep link, so the caller can cite it. Nothing is written anywhere: the store is opened
read-only in practice (the server never calls ``upsert`` or ``delete``).
"""

from __future__ import annotations

import argparse
import threading
from collections.abc import Callable

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from rag.retrieval import Retriever

READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
MAX_K = 10
MAX_QUERY_CHARS = 500


def render_hits(hits, max_chars: int) -> str:
    out = []
    for hit in hits:
        c = hit.chunk
        text = c.text if len(c.text) <= max_chars else c.text[:max_chars].rstrip() + " [...]"
        heading = f"{c.title} > {c.section}" if c.section else c.title
        out.append(f"[{hit.rank}] {heading}\ndoc: {c.doc_id} ({c.version})\nurl: {c.url}\n\n{text}")
    return "\n\n---\n\n".join(out)


def build_server(
    make_retriever: Callable[[], Retriever],
    corpus: str = "the indexed documentation",
    max_chars: int = 1500,
) -> MCPServer:
    """``make_retriever`` runs once, on the first search (it loads the embedding model)."""
    server = MCPServer(
        "rag",
        instructions=f"Search {corpus}. Cite passages by their url.",
        log_level="WARNING",
    )
    lock = threading.Lock()
    state: dict[str, Retriever] = {}

    def retriever() -> Retriever:
        with lock:
            if "r" not in state:
                state["r"] = make_retriever()
            return state["r"]

    @server.tool(
        annotations=READ_ONLY,
        description=(
            f"Search {corpus} and return the k best passages (default 5, at most {MAX_K}), "
            "each with its title, section and url. Ask in plain words, e.g. 'prevent SQL "
            "injection with parameterized queries'. `version` limits the search to one "
            "indexed version; leave it empty otherwise."
        ),
    )
    def search_docs(query: str, k: int = 5, version: str = "") -> str:
        query = " ".join(query.split())
        if not query:
            raise ToolError("query is empty")
        if len(query) > MAX_QUERY_CHARS:
            raise ToolError(f"query is longer than {MAX_QUERY_CHARS} characters")
        k = max(1, min(k, MAX_K))
        hits = retriever().retrieve(query, k=k, version=version or None)
        if not hits:
            return f"no passages found for {query!r}"
        return render_hits(hits, max_chars)

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Retrieval MCP server (stdio)")
    parser.add_argument("--store", required=True, help="'postgres' or 'local:<dir>'")
    parser.add_argument("--corpus", default="the indexed documentation", help="for the model")
    parser.add_argument("--max-chars", type=int, default=1500, help="text per passage")
    args = parser.parse_args(argv)

    def make_retriever() -> Retriever:
        from rag.cli import build_retriever
        from rag.config import get_settings
        from rag.store import make_store

        store = make_store(args.store, get_settings().database_url)
        retriever, _ = build_retriever(store)
        return retriever

    build_server(make_retriever, args.corpus, args.max_chars).run()


if __name__ == "__main__":
    main()
