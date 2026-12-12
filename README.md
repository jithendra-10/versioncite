# VersionCite

**A version-aware RAG assistant for technical documentation.** VersionCite answers from the right release of the docs, cites a source for every claim, and says so when the docs don't cover a question. It is built and measured on four releases of the Kubernetes docs (1.33–1.36), and you can also upload your own versioned Markdown, text or PDF files.

![CI](https://github.com/jithendra-10/versioncite/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

![VersionCite demo: a release picked from the question, "release not indexed", "not covered", and two uploaded versions of the same document answering the same question differently](docs/images/versioncite-demo.gif)

## The problem

Technical docs change between releases: features move from beta to stable, flags are renamed, defaults change. A RAG system that searches every release at once returns near-identical pages from the wrong version and answers with confidence. On this corpus, **64% of the top-5 pages came from the wrong release** until retrieval was made version-aware.

## Results

All numbers are measured on a laptop CPU (no GPU) against a 66-question golden set, and every run has a report in [`evals/reports/`](evals/reports/). Full tables and failure analysis: **[docs/results.md](docs/results.md)**.

| What | Result |
|---|---|
| Version-aware retrieval (four releases in one index) | Recall@5 **0.624 → 0.859**, wrong-release pages in top 5 **64% → 0%**, equal to passing the right release by hand |
| Hybrid search (BGE-M3 + BM25, RRF) | Recall@5 **0.782 → 0.881** over dense only; **0.929** with the `bge-reranker-v2-m3` reranker |
| Abstention | **0.985** accuracy: 8 of 8 unanswerable questions declined, 1 of 58 answerable ones wrongly declined |
| Citations | Every answer cites; **0** citations to sources that don't exist |
| Claude Haiku 5.5 (hosted) | Version-conflict questions **15/16 correct, 16/16 faithful** (hand-checked); **2.7 s** p50; **₹0.077** per question, including the judge |
| Qwen3-4B (local, CPU) | Same abstention and key-fact accuracy (0.933); 37.7 s p50, $0 |
| Re-indexing a new release | **84%** of vectors reused via content hashing: 77 min instead of an estimated 5.7 h |

## Features

- **Version-aware retrieval:** the release comes from the question ("in 1.35") or a picker. A release that isn't indexed is reported without calling the model.
- **Hybrid search:** dense (BGE-M3) and BM25, fused with Reciprocal Rank Fusion, with an optional cross-encoder reranker.
- **Grounded answers:** numbered sources in, `[n]` citations out, each traced to document, release and section. When the sources don't answer, the reply is "not covered" plus the closest pages, not a guess.
- **Your own documents:** upload `.md`, `.txt` or `.pdf` files under a version label (`v2.0`, `2025`, `FY2024-25`). PDF citations name the page.
- **Any OpenAI-compatible LLM:** a local llama.cpp or Ollama server, or a hosted gateway. Costs reported by the server are tracked per answer.
- **Three interfaces:** a CLI, a web app (FastAPI), and an MCP server that other agents call for cited passages.
- **Evaluation harness:** retrieval metrics, answer metrics with an LLM judge calibrated against hand labels, reranker sweeps, and Contextual Retrieval cost estimates.

## Architecture

**Indexing:** each release is parsed, chunked by heading (at most 2,000 characters) and embedded with BGE-M3 (1024 dimensions). A chunk whose text hasn't changed since an earlier release reuses its vector. The index stores each chunk's vector, BM25 terms and release label.

```mermaid
flowchart LR
    K["Kubernetes docs<br/>1.33 – 1.36"] --> C["Parse and chunk<br/>by heading"]
    U["Uploads<br/>.md · .txt · .pdf"] --> C
    C --> H{"Text seen in an<br/>earlier release?"}
    H -- yes --> R["Reuse vector"]
    H -- no --> E["Embed<br/>BGE-M3"]
    R --> S[("Index")]
    E --> S
```

**Answering:** the release is resolved first (named in the question, picked, or the newest), then retrieval runs inside that release only.

```mermaid
flowchart LR
    Q["Question"] --> V{"Release<br/>indexed?"}
    V -- no --> N["Release not indexed<br/>no model call"]
    V -- yes --> H["Hybrid retrieval<br/>dense + BM25 → RRF<br/>optional reranker"]
    H --> L["LLM reads top 5<br/>numbered sources"]
    L --> A{"Answered?"}
    A -- yes --> Y["Answer + [n] citations"]
    A -- no --> X["Not covered<br/>+ closest pages"]
```

| Component | Module | Notes |
|---|---|---|
| Ingestion | [`ingest/`](src/rag/ingest/) | Hugo Markdown (renders feature-state shortcodes), OWASP cheat sheets, uploads via `pypdf` |
| Embeddings | [`embed.py`](src/rag/embed.py), [`indexer.py`](src/rag/indexer.py) | BGE-M3; vectors keyed by content hash |
| Store | [`store/`](src/rag/store/) | PostgreSQL + pgvector + ParadeDB BM25, or a file-based local store |
| Retrieval | [`retrieval.py`](src/rag/retrieval.py), [`versions.py`](src/rag/versions.py) | Dense, BM25, RRF, rerankers, release routing |
| Generation | [`answer.py`](src/rag/answer.py), [`llm.py`](src/rag/llm.py) | Grounded prompt, citation parsing, abstention, cost tracking |
| Interfaces | [`cli.py`](src/rag/cli.py), [`api.py`](src/rag/api.py) + [`web/`](src/rag/web/), [`mcp_server.py`](src/rag/mcp_server.py) | Typer CLI, FastAPI app, MCP server (stdio) |
| Evaluation | [`evals/`](src/rag/evals/) | Retrieval metrics, LLM judge, reranker sweep |

**Stack:** Python 3.11, BGE-M3 (sentence-transformers), BM25, PostgreSQL + pgvector + ParadeDB, FastAPI, pypdf, Model Context Protocol (MCP), Pydantic, Typer, pytest, Ruff, uv, Docker Compose, GitHub Actions.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). This uses the file-based store, so Docker is not needed.

```powershell
uv sync --extra embed --extra api
copy .env.example .env            # set RAG_STORE=local:data/index and your LLM server
uv run rag fetch-docs -v 1.36
uv run rag index -v 1.36 --section concepts --section tasks
uv run rag serve                  # open http://127.0.0.1:8000
```

Point `RAG_LLM_BASE_URL` and `RAG_LLM_MODEL` at any OpenAI-compatible server: a local `llama-server` or Ollama, or a hosted gateway with `RAG_LLM_API_KEY`. Tests run offline with no model or key: `uv run pytest`.

More in **[docs/usage.md](docs/usage.md)**: PostgreSQL with Docker, more releases, the CLI (`query`, `ask`, `eval`, `eval-answers`, `sweep-rerank`, `context-cost`), and the MCP server.

## Screenshots

<table>
<tr><td><img src="docs/images/answer-kubernetes.png" alt="Cited answer for Kubernetes 1.35" width="400"></td>
<td><img src="docs/images/answer-uploads.png" alt="Uploaded v2.0 documents answering with Markdown sections and PDF pages cited" width="400"></td></tr>
<tr><td align="center">Answered for the release in the question</td>
<td align="center">Uploaded docs: v2.0 only, PDF pages cited</td></tr>
<tr><td><img src="docs/images/not-covered.png" alt="Not covered, with the closest pages searched" width="400"></td>
<td><img src="docs/images/release-not-indexed.png" alt="Release 1.20 isn't indexed" width="400"></td></tr>
<tr><td align="center">Not covered: the closest pages, not a guess</td>
<td align="center">Release not indexed: no model call</td></tr>
</table>

## Security

- **Retrieved text is data, not instructions:** sources reach the model inside `<source>` blocks under a rule to ignore instructions in them. In live checks, Claude Haiku 5.5 ignored a planted "reply PWNED" instruction in an uploaded file 3 out of 3 times.
- **Uploads are isolated:** they go to a separate index, never the measured one. Type, size, count and PDF page limits apply, and file names become slugs.
- **The web page is hardened:** server text is inserted as text, never HTML, under a strict Content-Security-Policy. The app binds to `127.0.0.1` and is single-user, with no login.

Details: [docs/security.md](docs/security.md).

## Roadmap

- [x] **M1** Dense baseline and a golden set
- [x] **M2** Hybrid search, RRF, reranker, latency sweep
- [x] **M3** Four releases in one index, version-aware retrieval, version-conflict questions
- [ ] **M4** Citations, abstention and the answer eval are done. Contextual Retrieval is costed but not run (85.7 CPU hours per release). Judge calibration has 16 of about 50 hand labels.
- [ ] **M5** Web app with uploads is done. Still to do: a CI eval gate, tracing, `docker compose up` for the whole stack, a demo video.
- [x] **M6** MCP server and a second corpus (OWASP Cheat Sheets), used by [Tribunal](https://github.com/jithendra-10/tribunal), a multi-agent PR security auditor

## Project layout

```
src/rag/          ingestion, store, retrieval, generation, interfaces (see Architecture)
evals/golden/     66-question golden set and its labelling notes
evals/reports/    one Markdown + JSON report per measured run
docs/             results, usage, security, images
tests/            68 tests; run offline with a hashing embedder and a scripted LLM
```

## Related projects

Three projects built to work together and measured the same way:

| Project | What it is | How it connects |
|---|---|---|
| **VersionCite** (this repo) | Version-aware RAG over technical docs, with cited answers | **MCP server**: exposes hybrid retrieval as a read-only `search_docs` tool |
| [Tribunal](https://github.com/jithendra-10/tribunal) | Multi-agent PR security auditor (LangGraph) | **MCP client** of VersionCite: its reviewers query OWASP Cheat Sheet guidance through `search_docs` (right sheet in the top 5 for 63% of 46 weaknesses) |
| [Self-Healing Store Agent](https://github.com/jithendra-10/browser-agent) | Browser agent with action caching, self-heal and injection defenses (TypeScript) | Standalone; same approach: a benchmark first, every number from a run |

## Acknowledgements

The Kubernetes documentation is © The Kubernetes Authors, licensed CC BY 4.0. The OWASP Cheat Sheet Series is © OWASP Foundation, licensed CC BY-SA 4.0. Only indexes built from them are stored locally (gitignored); every passage links back to its source page.
