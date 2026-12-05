# Answer eval: `hybrid-qwen3-4b`

- LLM: `qwen3-4b-instruct-2507 @ http://localhost:8080/v1`
- Judge: `qwen3-4b-instruct-2507 @ http://localhost:8080/v1`
- Retriever: `version-aware[default 1.36](rrf(dense[BAAI/bge-m3], bm25))`
- Golden set: `evals/golden/k8s.jsonl` (66 items)
- Run at: 2026-12-05T11:07:21Z, version mode `query`
- Latency per question (retrieve + generate): p50 37.7 s, p95 56.4 s

| Slice | n | error_rate | abstain_acc | abstain_recall | false_abstain | cited | invalid_cite | cite_precision | key_acc | faithful | correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 66 | 0.000 | 0.985 | 1.000 | 0.017 | 1.000 | 0.000 | 0.659 | 0.867 | 0.982 | 0.912 |
| exact_string | 14 | 0.000 | 0.929 | - | 0.071 | 1.000 | 0.000 | 0.733 | 0.857 | 1.000 | 1.000 |
| multi_hop | 8 | 0.000 | 1.000 | - | 0.000 | 1.000 | 0.000 | 0.769 | - | 1.000 | 1.000 |
| single_hop | 20 | 0.000 | 1.000 | - | 0.000 | 1.000 | 0.000 | 0.529 | 1.000 | 1.000 | 0.900 |
| unanswerable | 8 | 0.000 | 1.000 | 1.000 | - | - | - | - | - | - | - |
| version_conflict | 16 | 0.000 | 1.000 | - | 0.000 | 1.000 | 0.000 | 0.724 | - | 0.938 | 0.812 |

## Problems

- `k8s-s05` (single_hop): incorrect (The reference answer is 'none', indicating no workload type satisfies the condition, but the answer )
- `k8s-s16` (single_hop): incorrect (The reference answer states 'none', indicating no DNS name can be used, but the provided answer give)
- `k8s-e04` (exact_string): missing answer key
- `k8s-e13` (exact_string): abstained; missing answer key
- `k8s-v01` (version_conflict): unfaithful (The answer incorrectly states the feature is no longer beta, while the sources confirm it remains be); incorrect (The answer incorrectly states the feature is no longer beta, while the sources confirm it remains be)
- `k8s-v05` (version_conflict): incorrect (The reference answer states user namespaces are beta and enabled by default since v1.33, but the ans)
- `k8s-v07` (version_conflict): incorrect (The answer incorrectly states that the volume type is available without enabling the feature gate, w)
