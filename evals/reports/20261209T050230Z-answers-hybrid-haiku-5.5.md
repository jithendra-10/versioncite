# Answer eval: `hybrid-haiku-5.5`

- LLM: `anthropic/claude-haiku-5.5 @ https://api.aicredits.in/v1`
- Judge: `anthropic/claude-haiku-5.5 @ https://api.aicredits.in/v1`
- Retriever: `version-aware[default 1.36](rrf(dense[BAAI/bge-m3], bm25))`
- Golden set: `evals/golden/k8s.jsonl` (66 items)
- Run at: 2026-12-09T05:02:30Z, version mode `query`
- Latency per question (retrieve + generate): p50 2.7 s, p95 4.7 s
- Cost reported by the server: 5.08 in total (answers 2.74, judge 2.34), 0.077 per question

| Slice | n | error_rate | abstain_acc | abstain_recall | false_abstain | cited | invalid_cite | cite_precision | key_acc | faithful | correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **overall** | 66 | 0.000 | 0.985 | 1.000 | 0.017 | 1.000 | 0.000 | 0.639 | 0.933 | 0.982 | 0.967 |
| exact_string | 14 | 0.000 | 0.929 | - | 0.071 | 1.000 | 0.000 | 0.706 | 0.929 | 1.000 | 1.000 |
| multi_hop | 8 | 0.000 | 1.000 | - | 0.000 | 1.000 | 0.000 | 0.611 | - | 1.000 | - |
| single_hop | 20 | 0.000 | 1.000 | - | 0.000 | 1.000 | 0.000 | 0.526 | 1.000 | 0.950 | 1.000 |
| unanswerable | 8 | 0.000 | 1.000 | 1.000 | - | - | - | - | - | - | - |
| version_conflict | 16 | 0.000 | 1.000 | - | 0.000 | 1.000 | 0.000 | 0.743 | - | 1.000 | 0.938 |

## Problems

- `k8s-s08` (single_hop): unfaithful (The answer says a request is what the container is 'guaranteed' for scheduling, but the sources neve)
- `k8s-e13` (exact_string): abstained; missing answer key
- `k8s-v01` (version_conflict): incorrect (All claims are supported by the sources, but the answer declines to say whether the feature is still)
