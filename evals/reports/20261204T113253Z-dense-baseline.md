# Retrieval eval: `dense-baseline`

- Retriever: `dense[BAAI/bge-m3]`
- Golden set: `evals/golden/k8s.jsonl` (50 items, 42 scored)
- Run at: 2026-12-04T11:32:53Z
- Retrieval latency: p50 215.2 ms, p95 268.8 ms

| Slice | n | recall@5 | ndcg@5 | hit@1 | mrr@10 |
|---|---|---|---|---|---|
| **overall** | 42 | 0.782 | 0.710 | 0.619 | 0.740 |
| exact_string | 14 | 0.893 | 0.876 | 0.857 | 0.875 |
| multi_hop | 8 | 0.750 | 0.706 | 0.750 | 0.838 |
| single_hop | 20 | 0.717 | 0.595 | 0.400 | 0.607 |

## Misses (no relevant doc in top 5)

- `k8s-s04` (single_hop): got ['concepts/workloads/resource-managers', 'tasks/configure-pod-container/assign-memory-resource', 'concepts/configuration/manage-resources-containers']
- `k8s-s05` (single_hop): got ['concepts/workloads/controllers/cron-jobs', 'concepts/storage/persistent-volumes', 'concepts/security/multi-tenancy']
- `k8s-s14` (single_hop): got ['concepts/workloads/pods', 'tasks/configure-pod-container/attach-handler-lifecycle-event', 'concepts/workloads/pods/init-containers']
- `k8s-s15` (single_hop): got ['concepts/security/application-security-checklist', 'concepts/security/pod-security-standards', 'concepts/security/linux-kernel-security-constraints']
- `k8s-e14` (exact_string): got ['concepts/security/api-server-bypass-risks', 'reference/access-authn-authz/kubelet-authn-authz', 'tutorials/cluster-management/kubelet-standalone']
