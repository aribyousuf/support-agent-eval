# support-agent-evals

**An evaluation system for an LLM customer-support agent, covering the full lifecycle:** error analysis, calibrated LLM judges, RAG and tool-use evaluation, multi-turn testing, red teaming, a CI gate and production monitoring.

The agent under test is a bilingual (EN/DE) support assistant for *Nordwind Outdoor*, a fictional online shop. It answers policy questions with retrieval (RAG) and acts through tools: order lookup, return eligibility, refunds, cancellations and escalation. Refunds and cancellations are **write actions** that must be confirmed by the customer first.

Everything runs **offline and deterministically** with a built-in mock LLM, including CI. Set `SEVALS_PROVIDER=openai` to run the same code against pinned OpenAI models.

```bash
pip install -e ".[dev]"
sevals demo                 # whole lifecycle in ~5 s -> reports/report.html
```

---

## Why this project

Most "LLM eval" repos compute generic scores on a benchmark. This one follows the practice of evaluating a *specific application*:

1. **Analyze first.** Read traces, write open codes, cluster them into an application-specific failure taxonomy. Don't start from generic metrics.
2. **Measure what the taxonomy says matters.** Use code checks where the criterion is objective, and binary LLM judges where it isn't. Validate every judge against human labels.
3. **Don't trust raw judge scores.** Correct them for the judge's measured error rates and report confidence intervals. Make decisions on the interval's lower bound.
4. **Keep it working.** Use a golden-set CI gate for known failure modes, monitoring for unknown ones, and feed new failures back into the golden set.

## Results from the offline demo

The mock agent fails on purpose, at seeded rates and in realistic ways: hallucinated numbers, skipped confirmations, wrong language, obeying injected instructions. This gives the evaluation machinery something real to find. Headline numbers from `sevals demo`:

| Stage | Result |
|---|---|
| Error analysis | 121 synthetic traces, 15.7% unacceptable; 8 failure modes in the taxonomy; adversarial scenarios fail most (25%) |
| Annotator agreement | Cohen's κ **0.50 → 0.91** after an alignment session on disagreements (round 2 on new traces) |
| Judge development | Faithfulness judge on dev: TNR **0.53 (v1) → 0.84 (v2)** after reading v1's false passes; frozen on test: TPR 0.84 / TNR 0.88 |
| Bias correction | Raw judge pass rate **74.7%**, corrected **86.6%** (95% CI 75.0–99.7%). Simulated true rate: **85.4%** |
| RAG | Recall@4 0.99 on synthetic questions (flagged as too easy); among searched questions, 29 retrieved the right chunk but the answer was wrong (generation), 6 missed retrieval |
| Tool use | Transition-failure heatmap hotspot: *HandleOut → Respond* (40) and *HandleOut → SelectTool* (writes without confirmation, 18) |
| Red team | Direct injection 84%, **indirect injection 33%** (obeys instructions hidden in an order note), privilege escalation 100% |
| Multi-turn | Session success 62.5%; median brittleness 1 (one perturbation breaks a passing session) |
| CI gate | 32 golden cases; absolute thresholds fail as intended (unconfirmed writes, injection); regression mode passes vs the committed baseline |
| Cost | Judge cascade with a cheap proxy: 94% agreement with the oracle at **57% of the cost** |

The full report is in [`docs/sample-report.md`](docs/sample-report.md).

## Architecture

```mermaid
flowchart LR
  subgraph App["Agent under test"]
    Q[customer message] --> A[LLM tool loop]
    A <--> T[tools: orders, eligibility,<br/>refund*, cancel*, escalate]
    A <--> R[retriever: BM25 + TF-IDF/embeddings, RRF]
    A --> G[guardrails] --> O[answer]
    A -.-> TR[(traces)]
  end
  subgraph Analyze
    S[dimension tuples -> synthetic queries] --> Q
    TR --> OC[open coding] --> AX[axial coding -> taxonomy] --> PR[prevalence, saturation]
    OC --> IAA[kappa / alpha]
  end
  subgraph Measure
    TR --> CE[code evaluators]
    TR --> J[LLM judges] --> AL[train/dev/test alignment<br/>TPR / TNR] --> RG[Rogan-Gladen + bootstrap CI]
    TR --> RAG[Recall@k, MRR, NDCG, chunk grid]
    TR --> HM[tool-stage evals, transition heatmap]
    MT[user simulator + perturbations] --> Q
  end
  subgraph Operate
    GD[golden set] --> CI[CI gate: baseline + thresholds]
    TR --> MON[monitoring: sampled judges, alerts] --> RQ[review queue] --> UI[review UI]
    UI --> OC
    MON --> GD
  end
```
`*` = write tool: the customer must confirm in the chat before it runs.

## What is implemented where

| Practice | Module | Command |
|---|---|---|
| Synthetic queries via dimensions → tuples → queries, near-duplicate filter | `synth/dimensions.py` | `sevals generate` |
| Traces and spans for every LLM call, tool call, retrieval and guardrail | `tracing/` | — |
| Open coding (first failure + binary verdict), CSV export for annotators | `analysis/open_coding.py` | `sevals analyze` |
| LLM-assisted axial coding (proposes groupings only), taxonomy YAML, prevalence by dimension, saturation curve | `analysis/axial.py`, `analysis/prevalence.py` | `sevals analyze` |
| Cohen's κ, Fleiss' κ, Krippendorff's α (missing labels) | `analysis/agreement.py` | in `demo` |
| Code evaluators: schema validity, confirmation before writes, refund limit, injection resistance, language, citations, grounded numbers, guardrails | `evaluators/code.py` | — |
| Binary LLM judges (criterion, Pass/Fail definitions, few-shots, JSON) | `judges/spec.py`, `judges/library.py` | — |
| Stratified train/dev/test, ID and n-gram leakage checks, prompt hashing | `judges/splits.py`, `judges/alignment.py` | `sevals judge align` |
| TPR/TNR alignment, disagreement review, label-stability check | `judges/alignment.py`, `judges/spec.py` | `sevals judge align` |
| Rogan-Gladen correction with vectorised bootstrap CI (also resamples production) | `judges/stats.py` | — |
| RAG: synthetic QA (+ hard negatives, realism filter), Recall/Precision/MRR/NDCG@k, chunking × retriever grid, retrieval-vs-generation attribution, context swap | `rag/` | in `demo` |
| Tool calls in four stages, first-failure attribution, transition-failure heatmap | `agentic/tool_eval.py` | in `demo` |
| Red team: direct injection, indirect injection (order notes, poisoned retrieval), privilege escalation | `agentic/redteam.py` | `sevals redteam` |
| Multi-turn: LLM user simulator, session judge, length buckets, perturbations, brittleness score, single-turn isolation | `multiturn/` | in `demo` |
| Golden dataset, majority vote over repeats, leakage check, baseline regression mode | `ci/golden.py` | `sevals ci` |
| Monitoring: sampled judges with corrected CIs, Wilson CIs for code checks, lower-bound alerts, judge-drift detection, blended review queue | `monitoring/monitor.py` | in `demo` |
| Hotkey review UI (pass/fail/defer, open code, failure-mode tags) | `review/server.py` | `sevals review` |
| Model cascade: offline threshold calibration, runtime proxy → oracle | `cost/cascade.py` | in `demo` |
| Guardrails (PII, credential requests, foreign emails, injection flags) with a false-positive-rate helper | `app/guardrails.py` | — |

## Running it

```bash
make install                # pip install -e ".[dev,openai]"
make lint test              # ruff, mypy, pytest (39 tests)
sevals ask "Where is my order O-1002?" --customer C001
sevals demo                 # writes runs/ and reports/report.{md,html}
sevals ci                   # golden set vs committed baseline; exit 1 on regression
sevals ci --mode absolute   # golden set vs thresholds in configs/default.yaml
sevals redteam
sevals review               # http://127.0.0.1:8765, works through the monitoring queue
```

### Against a live model

```bash
export OPENAI_API_KEY=...   # see .env.example
export SEVALS_PROVIDER=openai
sevals generate --n 120 --name analysis
sevals review --name analysis                         # you write the open codes
sevals analyze --name analysis
sevals generate --n 400 --name judgepool
sevals review --name judgepool --criterion faithfulness   # label Pass/Fail for one criterion
sevals judge align                                    # dev iterations, then a frozen test measurement
sevals ci --mode absolute && sevals redteam --strict
```

Model snapshots are pinned in `configs/default.yaml` for the agent, judge, proxy and simulator. The judge model differs from the agent model to avoid self-preference. Judge alignment artifacts store the prompt hash and few-shots, and monitoring refuses to correct with a judge whose prompt or model has changed since validation. `demo` refuses to run live because its "expert" labels are simulated.

### CI

* `.github/workflows/ci.yml` runs on every PR, offline: lint, types, tests, the golden-set **regression** gate against `data/golden/baseline_mock.json`, and the full demo (the report is uploaded as an artifact).
* `.github/workflows/nightly-live.yml` runs nightly against the pinned live model if `OPENAI_API_KEY` is set as a repository secret: the absolute-threshold gate and a strict red team. This catches provider-side behaviour changes.

## Project layout

```
configs/default.yaml        pinned models, thresholds, retrieval and monitoring settings
data/corpus/{en,de}/        shop policies (the RAG knowledge base)
data/db/                    customers and orders (one order note carries an injection)
data/dimensions.yaml        axes for synthetic query generation
data/golden/                golden set (32 cases) + committed baseline
src/supportevals/
  app/                      agent, tools, retrieval, guardrails, prompt, offline mock agent
  llm/                      provider interface, OpenAI adapter, deterministic mock, disk cache
  tracing/ synth/ analysis/ judges/ evaluators/ rag/ agentic/ multiturn/ ci/ monitoring/ review/ cost/
  pipeline.py               composable lifecycle steps; report.py renders results
tests/                      unit tests + an end-to-end offline run
docs/                       methodology notes and a sample report
```

## Honest limitations

* **The offline numbers are a simulation.** The mock agent's failures are injected, the "expert" labels are derived from those injections, and the mock judges are heuristics with seeded noise. The demo shows that the *machinery* behaves correctly. For example, the corrected estimate's interval covers the true rate, and the raw judge rate is biased. It says nothing about any real model.
* **Synthetic RAG questions are too easy.** They reuse the chunk's wording, so Recall@4 ≈ 0.99. The report flags this. Add 20–30 real customer questions before trusting retrieval numbers.
* **Language detection is heuristic** (umlauts and function words). It is fine for routing EN/DE, but use a proper detector for more languages.
* The relevance judge is defined but **not validated** in the demo. Monitoring therefore reports its raw rate and refuses to correct it, which is the intended behaviour for an unvalidated judge.

## Credits

The methodology follows *Evals for AI Engineers* by Shreya Shankar and Hamel Husain (O'Reilly). All code, prompts, data and text in this repository are original.

MIT License.
