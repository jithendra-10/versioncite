# Usage

Every command, from indexing to evals. The [README](../README.md) has the short version.

## Index the Kubernetes docs and query them

```powershell
uv sync --extra embed          # BGE-M3 needs the 'embed' extra (pulls in torch)
copy .env.example .env
docker compose up -d           # Postgres + pgvector + pg_search
uv run rag fetch-docs -v 1.36  # sparse clone of kubernetes/website release-1.36
uv run rag index -v 1.36 --section concepts --section tasks
uv run rag fetch-docs -v 1.35; uv run rag index -v 1.35 --section concepts --section tasks
#   ^ later releases reuse the vectors of every unchanged chunk: ~85% of a release
uv run rag query "is in-place pod resize GA in 1.35?"   # picks the release from the question
uv run rag eval --retriever dense                     # one ablation row per config
uv run rag eval --retriever hybrid
uv run rag eval --retriever hybrid --rerank BAAI/bge-reranker-v2-m3   # ~2.3 GB, slow on CPU
uv run rag eval --version-mode query --no-version-aware   # what happens without version handling
uv run rag sweep-rerank --model BAAI/bge-reranker-v2-m3   # reranker latency/quality grid
```

No Docker? Set `RAG_STORE=local:data/index` for a file-based index with exact dense search and an in-memory BM25 index. Its tokenizer is not ParadeDB's, so BM25 scores can differ slightly between the two stores; the M1 and M2 numbers in [results](results.md) come from the local store.
Tests run offline with a hashing embedder and a scripted LLM: `uv run pytest`.

## Answers: connect an LLM

**Answers need an LLM server.** Anything that speaks the OpenAI `/v1/chat/completions` protocol works; set `RAG_LLM_BASE_URL` and `RAG_LLM_MODEL`. The default expects llama.cpp's `llama-server` on port 8080 with the model in `models/`:

```powershell
# one-time: the official Windows CPU build from github.com/ggml-org/llama.cpp/releases (llama-bXXXX-bin-win-cpu-x64.zip)
#           and the model: huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF (Qwen3-4B-Instruct-2507-Q4_K_M.gguf, 2.5 GB)
llama-server -m models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 8192 -t 6 --port 8080
uv run rag llm-check                                   # one tiny prompt, reports speed
uv run rag ask "is in-place pod resize GA in 1.35?"    # cited answer or an abstention
uv run rag eval-answers --limit 5                      # answer eval on the first 5 golden items
uv run rag context-cost -v 1.36 --section concepts     # time Contextual Retrieval on a sample of pages
```

With Ollama instead: `ollama pull qwen3:4b`, then `RAG_LLM_BASE_URL=http://localhost:11434/v1` and `RAG_LLM_MODEL=qwen3:4b`. The `llama-cpp-python` CPU wheels were tried first and crash on AVX2-only CPUs such as the Ryzen 5600H (illegal instruction); the official `llama-server` build picks the CPU code path at runtime.

Supported doc releases: 1.33–1.36 (the `release-1.x` branches of kubernetes/website).

## Retrieval over MCP

**Retrieval over MCP** (M6, `src/rag/mcp_server.py`). Install the `mcp` extra, then serve any index over stdio:

```powershell
uv sync --extra embed --extra mcp
uv run rag fetch-cheatsheets                   # sparse clone of OWASP/CheatSheetSeries (cheatsheets/ only)
uv run rag index-cheatsheets                   # -> data/index-owasp, version label "owasp"
uv run rag serve-mcp --store local:data/index-owasp --corpus "OWASP Cheat Sheet Series"
uv run rag serve-mcp --store local:data/index --corpus "Kubernetes docs"   # version= picks a release
```

The tool returns numbered passages with title, section, document id and deep link, so a caller can cite them. The embedding model loads on the first search, not at start-up, so a client's handshake is not held up by it. Version-aware retrieval stays on for the Kubernetes index and is skipped for a corpus label such as `owasp`.

The OWASP Cheat Sheet Series is © OWASP Foundation, licensed CC BY-SA 4.0 (cheatsheetseries.owasp.org). Only the index built from it lives here (`data/index-owasp/`, gitignored); passages keep their link back to the source page.

## Web app

**Web app** (`src/rag/api.py`, `src/rag/web/`). Install the `api` extra, then open http://127.0.0.1:8000:

```powershell
uv sync --extra embed --extra api
uv run rag serve                               # FastAPI + one static page; API docs at /api/docs
```

Two tabs: **Kubernetes docs** (the measured index, release picked from the question or a picker) and **My documents** (upload `.md`, `.txt` or `.pdf` files under a version label such as `v2.0`, `2025` or `FY2024-25`, then ask them, one version or all). Set `RAG_COST_UNIT` (e.g. `₹`) to show the cost the LLM server reports under each answer.
