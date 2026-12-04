# Golden set

`k8s.jsonl` holds one JSON object per line. Questions are written against the real
docs after they are fetched, and every `relevant_doc_ids` entry must be a doc id that
exists in the index (the path under `content/en/docs` without `.md`, with `_index`
dropped).

```json
{"id": "k8s-001", "question": "...", "type": "single_hop", "version": "1.36",
 "relevant_doc_ids": ["concepts/workloads/pods/pod-lifecycle"],
 "reference_answer": "optional, used for generation evals in M4", "notes": "optional"}
```

| type | What it tests | Target share |
|---|---|---|
| `single_hop` | One page answers it | ~30% |
| `multi_hop` | Needs two or more pages | ~15% |
| `exact_string` | Flags, field names, error messages: where dense search struggles | ~20% |
| `version_conflict` | The answer differs between releases (filled in from M3) | ~20% |
| `unanswerable` | Docs don't cover it; the system should abstain (scored in M4) | ~15% |

Rules:

- Write questions the way a user would ask them, not by copying the page's wording.
  Copying inflates scores.
- Every question gets a second look by a person before it goes in.
- Never tune the system against a question and then keep it in the set unchanged;
  hold out a slice (`notes: "holdout"`) for honest reporting.
