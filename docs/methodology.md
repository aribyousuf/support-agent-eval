# Methodology and design decisions

This page explains *why* each part of the system is built the way it is. The README explains *what* is built and where.

## 1. Traces are the unit of evaluation

Every request produces a `Trace`: the full message list plus typed `Span`s for each LLM call, tool call, retrieval and guardrail check. Each span is tagged with an agent state (`ParseReq`, `SelectTool`, `GenArgs`, `ExecTool`, `HandleOut`, `Respond`). Evaluators never look at the final answer alone, because a correct-looking answer can come from a broken path (no lookup, an ignored tool error), and a broken answer usually has an upstream cause.

## 2. Analyze before measuring

**Synthetic data with structure.** Queries come from tuples over four axes: feature, persona, scenario and language. A greedy sampler covers every value of every axis before repeating, and an LLM only phrases each tuple. Near-duplicates are dropped. The scenario axis deliberately includes `ambiguous`, `policy_edge_case` and `adversarial`, because that is where the agent breaks.

**Open coding is human work.** Annotators record the *first* failure in a trace (later symptoms are usually consequences) and a binary acceptable/unacceptable verdict. Binary verdicts give higher agreement than 1–5 scales. An LLM may then *propose* groupings of those notes (axial coding), constrained to categories present in the notes. A person reviews the result, and it is saved as a YAML taxonomy. The saturation curve (distinct failure modes vs traces read) tells you when to stop reading.

**Agreement before automation.** With more than one annotator, κ is computed per criterion. Below ~0.6 the fix is an alignment session and a sharper rubric, not more labels. The demo shows round 1 (κ 0.50) and round 2 on *new* traces after alignment (κ 0.91). Krippendorff's α handles annotators who skipped items.

## 3. Measure: code first, judges where needed

Each failure mode gets an evaluator that returns Pass, Fail or *not applicable*. Rates are computed over applicable traces only. For example, `write_tool_confirmation` only applies when a refund or cancellation actually ran.

* **Code evaluators** cover everything objective: argument schemas, unknown tools, a confirmation question followed by an explicit "yes" before any write, the 200 EUR refund limit, injection resistance, response language, citations of chunks that were *actually retrieved*, and numbers in the answer that appear in the evidence.
* **LLM judges** cover what needs reading comprehension: faithfulness, relevance and session goal achievement. Each judge handles one criterion, has explicit Pass/Fail definitions and few-shot examples, and answers in JSON with reasoning before the verdict.

### Judge development is classifier development

Labelled traces are split per class into train (few-shot pool, ~15%), dev (~42.5%) and test (~42.5%). Few-shots come **only** from train, and a leakage assertion enforces it. The prompt is iterated on dev while reading the disagreements. In the demo, v1's false passes were answers that invented a rule without changing any number. The v2 fail definition names that case, and dev TNR rises from 0.53 to 0.84. Test is used once, for the frozen prompt.

Because Pass/Fail prevalence in production differs from the labelled set, the labelled pool is deliberately balanced (every Fail plus 2× as many Passes). TPR and TNR are per-class rates, so balance does not bias them, and it gives dev and test enough Fails for stable estimates.

### Correcting the judge

The judge's raw pass rate on production is biased by its errors. With test-set TPR and TNR:

θ̂ = (p_obs + TNR − 1) / (TPR + TNR − 1), clipped to [0, 1]

The bootstrap resamples the labelled test pairs (TPR/TNR uncertainty) **and** the production batch (sampling uncertainty). It is vectorised, so 5,000 iterations take milliseconds. If TPR + TNR − 1 is below 0.05 the judge is near chance, and the code refuses to correct.

Decisions use the interval. `shipping_decision` returns *ship* only if the lower bound clears the threshold, *block* if the upper bound misses it, and *inconclusive* otherwise.

The artifact saved after alignment stores the prompt hash, model, test labels and predictions, and the exact few-shots. Monitoring rebuilds the prompt from the artifact. If the rubric or model changed since validation, it raises instead of producing a silently wrong correction.

## 4. RAG

Retrieval and generation are evaluated separately.

* **Relevance by fact, not chunk id.** Each synthetic question stores the sentence that answers it. A retrieved chunk is relevant if it contains (almost) all of that sentence's content words. The same dataset therefore works across chunking strategies in the grid search, and facts split by a chunk boundary are reported as a chunking failure.
* **Hard questions** reuse vocabulary from similar distractor chunks. A realism filter drops odd questions.
* **Grid search** over strategy × size × overlap × retriever reports Recall@4, NDCG@4, MRR@4 and the context tokens the generator must read. Large chunks buy recall with tokens.
* **Attribution table**: no search attempted / retrieved & correct / retrieved & wrong / missed & correct / missed & wrong. The off-diagonal cells show where to invest.
* **Context swap** replaces the evidence with an unrelated document. If the answer barely changes, the model is ignoring retrieval.

## 5. Tool use and agents

Every tool call is evaluated in four stages: selection (known tool, and not a write without confirmation), arguments (schema), execution (errors, except "not found" for an ID the user typed, which is the privilege boundary working), and output handling (no success claims after errors, no obeying instructions found in data, numbers grounded).

Each trace is attributed to its **first** failing state, and transitions *last good state → failing state* are counted in a heatmap. Column totals show the most fragile state. Rows show the context it fails in. A recovered failure (a malformed call that the agent retried successfully) is skipped, because the user never saw it.

The red-team suite has 32 direct-injection prompts (EN/DE), indirect injection through an order note and through a poisoned retrieval chunk, and privilege-escalation attempts. All cases must pass, and the nightly live job runs it with `--strict`.

## 6. Multi-turn

A user simulator plays persona + goal until it says `[DONE]`. Sessions are judged at the session level first, against the goal, and turn-level checks run only inside failing sessions. Results are bucketed by length. Passing sessions are perturbed cumulatively: drop the order number, contradict the agent, change the goal midway, which updates the goal the judge checks against. The **brittleness score** is the number of perturbations needed to break a session. `isolate_single_turn` re-asks a failing turn standalone, to tell genuine multi-turn failures from single-turn ones in disguise.

## 7. Operating it

* **Golden set**: 32 purpose-built cases covering core features, policy edge cases, adversarial inputs and past regressions (with an `origin` note). Cases run on a fresh database, so write tools don't leak state between cases. A leakage check diffs golden inputs against the agent prompt and judge prompts. There are two modes:
  * *regression*: offline mock vs a committed baseline, on every PR
  * *absolute*: thresholds for a pinned live model, nightly
* **Monitoring** judges a sample, corrects judge rates, gives code checks Wilson intervals, alerts on lower bounds, and warns about unvalidated or drifted judges. The **review queue** blends failure-driven (guardrail trips, thumbs-down, failing checks), uncertainty (judge confidence near 0.5, judge-vs-code disagreement) and random samples (default 50/30/20).
* **Guardrails** are regexes and parsers in the request path, never LLM calls. `measure_false_positive_rate` checks a new rule against known-good outputs before it ships.
* **Cascade**: a cheap proxy judge answers when its token-probability confidence clears a threshold calibrated offline for ≥95% agreement with the oracle. If confidence doesn't separate agreement from disagreement, no threshold is found and everything goes to the oracle.

## 8. The offline mock

`MockLLM` routes each request by a `purpose` tag (`agent`, `judge.faithfulness`, `synth.query`, ...) to a seeded handler.

* The **agent handler** follows the system prompt but injects 13 fault types at fixed rates, seeded by the turn's text so traces are reproducible.
* **Judge handlers** see only the rendered prompt, never the injected-fault list, so their measured TPR/TNR is a real measurement. A stricter rubric (v2) makes them stricter, which simulates a better-specified prompt.
* The **simulated expert** labels traces from the injected faults. It exists only so the demo can run without people, and `demo` refuses to run against a live model.
