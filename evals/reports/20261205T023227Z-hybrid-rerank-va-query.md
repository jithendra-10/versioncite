# Retrieval eval: `hybrid-rerank-va-query`

- Retriever: `version-aware[default 1.36](rerank[BAAI/bge-reranker-v2-m3, max 512 tok, top 10](rrf(dense[BAAI/bge-m3], bm25)))`
- Golden set: `evals/golden/k8s.jsonl` (66 items, 58 scored)
- Run at: 2026-12-05T02:32:27Z
- Version mode: `query`
- Retrieval latency: p50 12697.06 ms, p95 16942.47 ms

| Slice | n | recall@5 | ndcg@5 | hit@1 | mrr@10 | wrongver@5 |
|---|---|---|---|---|---|---|
| **overall** | 58 | 0.894 | 0.814 | 0.759 | 0.845 | 0.000 |
| exact_string | 14 | 0.929 | 0.902 | 0.857 | 0.893 | 0.000 |
| multi_hop | 8 | 0.875 | 0.828 | 0.875 | 0.900 | 0.000 |
| single_hop | 20 | 0.950 | 0.799 | 0.700 | 0.799 | 0.000 |
| version_conflict | 16 | 0.802 | 0.749 | 0.688 | 0.833 | 0.000 |

## Misses (no relevant doc in top 5)

- `k8s-e14` (exact_string): got ['concepts/security/controlling-access', 'concepts/security/api-server-bypass-risks', 'concepts/architecture/control-plane-node-communication']
