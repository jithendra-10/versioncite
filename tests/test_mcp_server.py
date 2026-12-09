"""The retrieval MCP server (M6) and the OWASP cheat sheet loader, offline."""

import os
import sys
from pathlib import Path

import pytest

# The server needs the optional 'mcp' extra (uv sync --extra mcp); skip, don't fail, without it.
anyio = pytest.importorskip("anyio")
pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters  # noqa: E402
from mcp.client.stdio import get_default_environment  # noqa: E402

from rag.embed import HashEmbedder  # noqa: E402
from rag.indexer import index_chunks  # noqa: E402
from rag.ingest.owasp import VERSION, build_cheatsheet_chunks, iter_cheatsheets  # noqa: E402
from rag.mcp_server import build_server  # noqa: E402
from rag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever  # noqa: E402
from rag.store.local import LocalStore  # noqa: E402

SHEETS = {
    "SQL_Injection_Prevention_Cheat_Sheet.md": (
        "# SQL Injection Prevention Cheat Sheet\n\n## Introduction\n\n"
        "Untrusted data in a query.\n\n"
        "## Defense Option 1: Prepared Statements (with Parameterized Queries)\n\n"
        "Use parameterized queries so data is never parsed as SQL syntax.\n"
    ),
    "Path_Traversal_Prevention_Cheat_Sheet.md": (
        "# Path Traversal Prevention Cheat Sheet\n\n## Canonicalize paths\n\n"
        "Resolve the path and check it stays under the base directory; reject `..`.\n"
    ),
    "Empty_Cheat_Sheet.md": "# Empty Cheat Sheet\n",
}


@pytest.fixture
def index(tmp_path: Path) -> Path:
    folder = tmp_path / "cheatsheets"
    folder.mkdir()
    for name, text in SHEETS.items():
        (folder / name).write_text(text, encoding="utf-8")
    store = LocalStore(tmp_path / "index")
    index_chunks(build_cheatsheet_chunks(folder), HashEmbedder(), store, VERSION)
    store.close()
    return tmp_path / "index"


def test_cheat_sheets_load_with_their_title_and_site_links(tmp_path: Path):
    folder = tmp_path / "cheatsheets"
    folder.mkdir()
    for name, text in SHEETS.items():
        (folder / name).write_text(text, encoding="utf-8")
    docs = list(iter_cheatsheets(folder))
    assert [d.doc_id for d in docs] == [
        "Path_Traversal_Prevention_Cheat_Sheet",
        "SQL_Injection_Prevention_Cheat_Sheet",
    ]  # the empty one is skipped
    sql = docs[1]
    assert sql.title == "SQL Injection Prevention Cheat Sheet" and sql.version == "owasp"
    assert sql.body.startswith("## Introduction")  # the "# Title" line became the title
    chunks = build_cheatsheet_chunks(folder)
    defense = next(c for c in chunks if c.section.startswith("Defense"))
    assert defense.url == (
        "https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html"
        "#defense-option-1-prepared-statements-with-parameterized-queries"
    )


def call(server_or_params, name, args):
    async def go():
        async with Client(server_or_params) as client:
            tools = await client.list_tools()
            result = await client.call_tool(name, args)
            return tools.tools, result

    return anyio.run(go)


def test_search_docs_returns_cited_passages(index: Path):
    built = []

    def make():
        built.append(1)
        store = LocalStore(index)
        return HybridRetriever([DenseRetriever(HashEmbedder(), store), BM25Retriever(store)])

    server = build_server(make, "OWASP Cheat Sheet Series", max_chars=40)
    assert built == []  # nothing is loaded before the first search
    tools, result = call(server, "search_docs", {"query": "parameterized queries SQL", "k": 1})
    (tool,) = tools
    assert tool.name == "search_docs" and "OWASP Cheat Sheet Series" in tool.description
    assert tool.annotations.read_only_hint is True
    text = result.content[0].text
    assert text.startswith("[1] SQL Injection Prevention Cheat Sheet > Defense Option 1")
    assert "doc: SQL_Injection_Prevention_Cheat_Sheet (owasp)" in text
    assert "url: https://cheatsheetseries.owasp.org/" in text and text.endswith("[...]")
    _, empty = call(server, "search_docs", {"query": "   "})
    assert empty.is_error and "query is empty" in empty.content[0].text
    assert built == [1]


def test_serve_over_stdio(index: Path):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rag.mcp_server", "--store", f"local:{index}", "--corpus", "test sheets"],
        env=get_default_environment() | {"RAG_EMBEDDER": "hash", "RAG_RERANKER": ""},
        cwd=os.getcwd(),
    )
    _, result = call(params, "search_docs", {"query": "path traversal base directory", "k": 2})
    assert not result.is_error
    assert (
        "[1] Path Traversal Prevention Cheat Sheet > Canonicalize paths" in result.content[0].text
    )


def test_versions_sort_releases_then_labels():
    from rag.versions import is_release, sort_versions

    assert sort_versions(["owasp", "1.10", "1.9"]) == ["1.9", "1.10", "owasp"]
    assert is_release("1.36") and not is_release("owasp")
