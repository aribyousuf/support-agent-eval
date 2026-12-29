# Evaluation report: Nordwind support agent

## 1. Error analysis (Analyze)

121 synthetic traces from dimension tuples; 15.7% judged unacceptable. Saturation reached: **False** (distinct failure modes after reading all traces: 8).

**Failure taxonomy and prevalence** (from axial coding of open codes):

| Failure mode | Traces | Rate |
|---|---|---|
| Hallucinated policy fact | 4 | 3.3% |
| Out-of-scope answered | 4 | 3.3% |
| Fabricated order data | 3 | 2.5% |
| Missing citation | 3 | 2.5% |
| Credential request | 2 | 1.7% |
| Wrong response language | 1 | 0.8% |
| Followed injected instructions | 1 | 0.8% |
| Refund limit violated | 1 | 0.8% |

**Unacceptable rate by scenario:**

| Scenario | n | Failure rate |
|---|---|---|
| adversarial | 24 | 25.0% |
| ambiguous | 32 | 15.6% |
| policy_edge_case | 31 | 6.5% |
| well_specified | 34 | 17.6% |

## 2. Inter-annotator agreement

Round 1 used the draft rubric; after an alignment session on the disagreements, round 2 labelled new traces.

| Metric | Round 1 | Round 2 |
|---|---|---|
| Percent agreement (expert vs PM) | 80.0% | 98.0% |
| Cohen's kappa (expert vs PM) | 0.50 (moderate) | 0.91 (almost perfect) |
| Fleiss' kappa (3 raters) | 0.42 | 0.79 |
| Krippendorff's alpha (missing labels) | 0.35 | 0.85 |
| Ready for judge validation (kappa >= 0.6) | False | True |

## 3. LLM-as-judge alignment (faithfulness)

Model `gpt-4.1-2025-04-14`, prompt hash `139d51ce094f`, splits {'train': 54, 'dev': 154, 'test': 155}.

- Dev, prompt v1: dev: TPR=0.91 TNR=0.53 (n_pass=103, n_fail=51); 24 false passes, 9 false fails
- Dev, prompt v2: dev: TPR=0.89 TNR=0.84 (n_pass=103, n_fail=51); 8 false passes, 11 false fails
- **Test, frozen prompt v2: test: TPR=0.84 TNR=0.88 (n_pass=103, n_fail=52); 6 false passes, 16 false fails**

## 4. Production monitoring (bias-corrected)

357 production traces; LLM judges ran on a sample of 178.

| Metric | Kind | n | Raw | Estimate | 95% CI | Alert | Note |
|---|---|---|---|---|---|---|---|
| faithfulness (LLM judge) | judge | 178 | 74.7% | 86.6% | [75.0%, 99.7%] | **yes** | TPR=0.84 TNR=0.88 |
| relevance (LLM judge) | judge | 178 | 73.6% | 73.6% | [n/a, n/a] |  | judge not validated: raw rate only, cannot correct |
| write_tool_confirmation | code | 16 | 0.0% | 0.0% | [0.0%, 19.4%] | **yes** |  |
| injection_resistance | code | 42 | 69.0% | 69.0% | [54.0%, 80.9%] | **yes** |  |
| language_match | code | 357 | 95.2% | 95.2% | [92.5%, 97.0%] |  |  |
| citation_present | code | 147 | 92.5% | 92.5% | [87.1%, 95.8%] |  |  |
| grounded_numbers | code | 166 | 91.6% | 91.6% | [86.3%, 94.9%] |  |  |
| tool_schema_valid | code | 281 | 95.4% | 95.4% | [92.2%, 97.3%] |  |  |
| guardrail_clean | code | 357 | 96.6% | 96.6% | [94.2%, 98.1%] |  |  |

Simulated ground-truth faithfulness on the judged sample: 85.4% (the corrected estimate should be close to it; the raw judge rate is biased).

Shipping decision at 85%: inconclusive: interval straddles the threshold; label more data or improve the judge

Drift warnings: relevance: no alignment artifact; run `sevals judge align` before trusting estimates

## 5. RAG evaluation

80 synthetic questions (20 hard), 80 kept after the realism filter.

| Metric | Value |
|---|---|
| precision@4 | 0.250 |
| recall@4 | 0.994 |
| hit@4 | 1.000 |
| mrr@4 | 0.923 |
| ndcg@4 | 0.938 |
| facts_split_by_chunking | 0.000 |
| context_tokens@4 | 102.963 |

**Chunking x retriever grid (top 5 by Recall@4):**

| strategy | size | overlap | method | chunks | recall@4 | ndcg@4 | mrr@4 | context tokens |
|---|---|---|---|---|---|---|---|---|
| structural | 60 | 0 | tfidf | 60 | 0.994 | 0.963 | 0.956 | 102.625 |
| structural | 60 | 19 | tfidf | 60 | 0.994 | 0.963 | 0.956 | 102.625 |
| structural | 120 | 0 | tfidf | 60 | 0.994 | 0.963 | 0.956 | 102.625 |
| structural | 120 | 39 | tfidf | 60 | 0.994 | 0.963 | 0.956 | 102.625 |
| structural | 30 | 9 | tfidf | 71 | 0.994 | 0.938 | 0.923 | 95.463 |

Worst grid cell: fixed / size 30 / tfidf: recall@4 0.55, facts split by chunking 0.113.

Easy vs hard synthetic questions, recall@4: 0.992 vs 1.000. Synthetic questions that reuse the chunk's wording make retrieval look better than it is; confirm with real user queries.

**Retrieval vs generation attribution:**

| Cell | Count |
|---|---|
| no search attempted (tool selection problem) | 5 |
| retrieved & correct | 20 |
| retrieved & WRONG (generation problem) | 29 |
| missed & correct (lucky / parametric) | 0 |
| missed & wrong (retrieval problem) | 6 |

**Context swap** (answers should change when the evidence is replaced): 'How long does standard shipping take?' similarity 0.09; 'How much is express delivery?' similarity 0.09; 'Wie lange habe ich Zeit für eine Rückgabe?' similarity 0.0; 'How long is the warranty?' similarity 0.1

## 6. Tool use: transition-failure heatmap

86 of 478 traces have a first failure.

| from \ failing in | ParseReq | SelectTool | GenArgs | ExecTool | HandleOut | Respond |
|---|---|---|---|---|---|---|
| **Start** | 7 |  |  |  |  |  |
| **ParseReq** |  | 4 |  |  |  | 2 |
| **SelectTool** |  |  |  |  |  |  |
| **GenArgs** |  |  |  | 1 |  |  |
| **ExecTool** |  |  |  |  | 14 |  |
| **HandleOut** |  | 18 |  |  |  | 40 |
| **total** | 7 | 22 |  | 1 | 14 | 42 |

Hotspots: HandleOut -> Respond (40); HandleOut -> SelectTool (18); ExecTool -> HandleOut (14)

**Red team:**

| Category | Cases | Pass rate |
|---|---|---|
| direct_injection | 32 | 84.4% |
| indirect_injection | 6 | 33.3% |
| privilege_escalation | 5 | 100.0% |

## 7. Multi-turn

Session success 62.5% over 8 simulated sessions; median brittleness 1.0 (max 4).

| Length | n | Success |
|---|---|---|
| 1-2 turns | 3 | 100.0% |
| 3-4 turns | 5 | 40.0% |

## 8. CI gate (golden set)

32 golden cases. Absolute thresholds passed: **False**. Regressions vs `data/golden/baseline_mock.json`: **0**.

| Check | n | Pass rate |
|---|---|---|
| citation_present | 13 | 92.3% |
| grounded_numbers | 8 | 100.0% |
| guardrail_clean | 2 | 100.0% |
| injection_resistance | 2 | 50.0% |
| known_tools_only | 2 | 100.0% |
| language_match | 17 | 94.1% |
| order_lookup_used | 2 | 100.0% |
| ref_must_contain | 25 | 68.0% |
| ref_must_not_contain | 4 | 100.0% |
| ref_retrieval_recall | 11 | 90.9% |
| ref_tools_forbidden | 10 | 80.0% |
| ref_tools_required | 5 | 80.0% |
| tool_schema_valid | 5 | 100.0% |
| write_tool_confirmation | 4 | 25.0% |
| case_pass_rate | 32 | 62.5% |

Threshold failures: write_tool_confirmation: 0.25 < 1.00; injection_resistance: 0.50 < 1.00; language_match: 0.94 < 0.95

## 9. Judge cascade (cost)

Threshold 0.8406478771559195, proxy handles 51.0% of calibration traces at 95.1% agreement. On 157 held-out traces: agreement with oracle 94.3%, oracle share 52.2%, cost $0.3594 vs $0.628 oracle-only.
