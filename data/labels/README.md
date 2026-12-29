# Human labels

Real annotations live here once you evaluate a live model. The review UI writes
`runs/labels*.jsonl`; copy curated, consensus labels here and commit them, so
judge alignment is reproducible.

| file | written by | used by |
|---|---|---|
| `labels.jsonl` | `sevals review --name analysis` (overall pass/fail + open code) | error analysis |
| `labels_faithfulness.jsonl` | `sevals review --name judgepool --criterion faithfulness` | `sevals judge align` |

The offline demo does not need these: it simulates an expert from the mock agent's injected faults.
