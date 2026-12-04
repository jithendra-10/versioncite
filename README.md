# Production RAG: Versioned Docs Assistant

> Status: **M1 done**: Kubernetes 1.36 docs indexed (1,173 pages, 7,155 chunks), 50-question golden set, dense baseline measured. Next: M2 (hybrid + reranker). Every number in this README is measured, never estimated. Until a run produces it, it stays `TBD`.

## What it is

A question-answering assistant over **multiple versions of a public technical documentation set**. Each answer includes citations to the exact document, version and section. If the evidence is missing, the assistant says so instead of guessing.

**Domain:** Kubernetes docs (CC BY 4.0), across 3–4 minor versions. The docs change between releases: APIs get deprecated, flags renamed, defaults changed. That makes for hard, realistic questions where "the right answer depends on the version". The Python docs across 3.11–3.13 would work as a fallback.

## Why it's not a tutorial clone

- **Hybrid retrieval:** dense search and BM25 run side by side, and the results are merged with Reciprocal Rank Fusion. This finds exact strings like flags, error codes and API fields that pure vector search misses.
- **Two-stage retrieval:** over-fetch 30–50 candidates, then a cross-encoder reranker keeps the top 5.
- **Contextual Retrieval:** each chunk gets a short LLM-written summary of where it sits in its document, prepended before indexing.
- **Version-aware:** documents have stable IDs, version metadata and change detection. Deleted pages are removed from the index too.
- **Answers you can check:** every claim maps to a document ID, version and section. A dedicated test set covers questions the docs can't answer.

## Architecture

```
ingest ──► parse (layout/tables) ──► chunk by structure ──► contextualize ──► embed + BM25 index
                                                                                   │
query ──► (optional rewrite) ──► hybrid search ──► RRF ──► rerank top-k ──► answer + citations
                                                                                   │
                                                              traces · cost · eval results
```

## Stack (pick one, then pin the version)

| Layer | Choice | Notes |
|---|---|---|
| Parsing | Docling | Handles layout, tables and code blocks |
| Store | PostgreSQL + `pgvector` + ParadeDB `pg_search` | One database for dense search, BM25 and metadata filters |
| Embeddings | `BGE-M3` (open) | Swap in a hosted model if you need to |
| Reranker | Cohere Rerank 4 Fast, or `BGE-Reranker-v2` (open) | Retune score thresholds whenever you change rerankers |
| LLM | One main model plus one cheap model for contextualizing chunks | Use prompt caching for the contextualization step |
| Evals | Ragas or DeepEval, run in CI | |
| Tracing | Langfuse or Arize Phoenix (self-hosted) | |
| API / UI | FastAPI + a minimal web UI | |

## Evaluation plan

**Golden set (150+ questions)**, split by type:
- Single-hop factual
- Multi-hop
- Exact-string lookups (flags, fields, error messages)
- **Version-conflict:** the answer differs between versions
- **Unanswerable:** the system should abstain

**Ablation table** (the headline result):

| Config | Recall@5 | nDCG@5 | Faithfulness | Abstain accuracy | p95 latency | $/query |
|---|---|---|---|---|---|---|
| Dense only (baseline) | 0.782 | 0.710 | TBD | TBD | 269 ms (retrieval) | TBD |
| + BM25 hybrid (RRF) | TBD | TBD | TBD | TBD | TBD | TBD |
| + Reranker | TBD | TBD | TBD | TBD | TBD | TBD |
| + Contextual Retrieval | TBD | TBD | TBD | TBD | TBD | TBD |

Retrieval metrics are document-level on the 42 answerable questions of golden set v1 (50 items). Faithfulness, abstain accuracy and cost need answer generation, which starts in M4.

**Failure attribution:** tag each failed question by where it broke (retrieval, context assembly or generation) instead of reporting one accuracy number.

**Judge calibration:** hand-label about 50 answers and report how often the LLM judge agrees with you.

**CI gate:** a pull request fails if Recall@5 or faithfulness drops more than a set threshold.

## Security

- Apply permission and tenant filters **before** retrieval. Demo this with a "restricted docs" role.
- Treat document text as untrusted. Test that instructions planted in a doc aren't followed.

## Milestones

1. **M1:** ingest one version, run dense-only search, write the first 50 golden questions, run the baseline eval. _Done._
2. **M2:** add hybrid search, RRF and the reranker; ablation table v1.
3. **M3:** add multiple versions, version-aware retrieval and the version-conflict questions.
4. **M4:** add Contextual Retrieval, citations, abstention and judge calibration.
5. **M5:** CI eval gate, tracing, cost dashboard, `docker compose up`, demo video.
6. **M6 (optional):** expose retrieval as an **MCP server** so the Multi-Agent Pipeline (PR Security Auditor) can call it.

## Quickstart

```powershell
uv sync --extra embed          # BGE-M3 needs the 'embed' extra (pulls in torch)
copy .env.example .env
docker compose up -d           # Postgres + pgvector + pg_search
uv run rag fetch-docs -v 1.36  # sparse clone of kubernetes/website release-1.36
uv run rag index -v 1.36 --section concepts --section tasks
uv run rag query "how do startup probes work" -v 1.36
uv run rag eval --golden evals/golden/k8s.jsonl --config dense-baseline
```

No Docker? Set `RAG_STORE=local:data/index` for a file-based index with exact search.
Tests run offline with a hashing embedder: `uv run pytest`.

Supported doc releases: 1.33–1.36 (the `release-1.x` branches of kubernetes/website).

## Planned layout

```
ingest/    retrieval/    api/    ui/    evals/{golden,runs,reports}/    docker/    docs/
```

## Results

### Dense baseline (M1)

Report: [`evals/reports/20261204T113253Z-dense-baseline.md`](evals/reports/20261204T113253Z-dense-baseline.md). BGE-M3 (1024-dim, max 1024 tokens), exact cosine search, CPU only, Kubernetes 1.36 docs without the generated API/config/kubectl/kubeadm reference pages.

| Slice | n | Recall@5 | nDCG@5 | Hit@1 | MRR@10 |
|---|---|---|---|---|---|
| **Overall** | 42 | 0.782 | 0.710 | 0.619 | 0.740 |
| Exact string | 14 | 0.893 | 0.876 | 0.857 | 0.875 |
| Multi-hop | 8 | 0.750 | 0.706 | 0.750 | 0.838 |
| Single-hop | 20 | 0.717 | 0.595 | 0.400 | 0.607 |

Retrieval latency (query embedding + search): p50 215 ms, p95 269 ms.

**What the misses say** (5 of 42 have no relevant page in the top 5):
- **Paraphrased questions are the weak spot**, not exact lookups. Single-hop Hit@1 is only 0.40: questions written the way a user talks ("a helper container that keeps running", "stop my container running as root") land near related pages instead of the one that answers them.
- **Two misses are ranking, not recall:** StatefulSet (rank 6) and sidecar containers (rank 7) are retrieved but ranked low. A reranker should fix this kind.
- **Two are vocabulary gaps:** "node low on memory" never reaches *node-pressure eviction*, and "stop running as root" never reaches *security context* in the top 10. Hybrid search alone may not fix these; Contextual Retrieval is the candidate.
- **One exact-fact miss:** "which port does the kubelet API listen on" retrieves kubelet pages that mention the port in passing, not the ports table. BM25 should help here.
- **Glossary pages crowd the results** (`reference/glossary/*`): short, on-topic, rarely the answer. Worth testing a down-weight or exclusion in M2.

Labels were not changed after seeing results. Questions where a second page could fairly count (e.g. Pod Security Standards for the root question) are queued for review in golden set v2.

## What I'd change

_Fill this in after shipping._
