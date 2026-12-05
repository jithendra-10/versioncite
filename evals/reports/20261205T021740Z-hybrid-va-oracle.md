# Retrieval eval: `hybrid-va-oracle`

- Retriever: `version-aware[default 1.36](rrf(dense[BAAI/bge-m3], bm25))`
- Golden set: `evals/golden/k8s.jsonl` (66 items, 58 scored)
- Run at: 2026-12-05T02:17:40Z
- Version mode: `oracle`
- Retrieval latency: p50 213.92 ms, p95 1040.61 ms

| Slice | n | recall@5 | ndcg@5 | hit@1 | mrr@10 | wrongver@5 |
|---|---|---|---|---|---|---|
| **overall** | 58 | 0.859 | 0.775 | 0.707 | 0.803 | 0.000 |
| exact_string | 14 | 0.929 | 0.840 | 0.714 | 0.804 | 0.000 |
| multi_hop | 8 | 0.875 | 0.830 | 0.875 | 0.917 | 0.000 |
| single_hop | 20 | 0.850 | 0.719 | 0.600 | 0.723 | 0.000 |
| version_conflict | 16 | 0.802 | 0.761 | 0.750 | 0.844 | 0.000 |

## Misses (no relevant doc in top 5)

- `k8s-s04` (single_hop): got ['tasks/administer-cluster/nodelocaldns', 'tasks/manage-daemon/pods-some-nodes', 'concepts/configuration/manage-resources-containers']
- `k8s-s15` (single_hop): got ['tasks/configure-pod-container/user-namespaces', 'concepts/security/application-security-checklist', 'concepts/security/linux-kernel-security-constraints']
- `k8s-e14` (exact_string): got ['concepts/security/api-server-bypass-risks', 'concepts/architecture/control-plane-node-communication', 'tutorials/cluster-management/kubelet-standalone']
