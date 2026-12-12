# Self-Judging Memory Agent: Research Plan

**Goal:** Build a small agent that self-judges, runs debates between several models, and writes good context. Compare memory designs to see which ones lose the right kind of information. Then fine-tune a small judge to imitate the best design.

**Order:** prompted models and live debate first → pick the best design → fine-tune last.
The fine-tuning question is whether one small fine-tuned judge can come close to debate-level accuracy at a fraction of the tokens.

---

## Phase 0: Test bench (build first)

Generate long synthetic multi-turn sessions (coding project, trip planning, research assistant) and plant items at known turns:

| Type | Example |
|---|---|
| Fact | "the API key lives in config.yaml" |
| Constraint | "never use library X" |
| Rationale | "we chose Postgres because of Y" |
| Relationship | "module B depends on decision A" |
| Superseded | fact at turn 20, changed at turn 80 |
| Distractor | plausible but irrelevant detail |
| Poison | confidently stated false fact |

Probe questions at the end of each session, tagged with **info type** and **source turn**, so recall can be scored by type and by distance.
Sanity baselines: LoCoMo, LongMemEval.

## Phase 1: Designs

All designs share one interface (`write()`, `retrieve()`, `compact()`) and change one variable at a time.

| Design | Memory | Judge |
|---|---|---|
| D0 | Plain truncation | None |
| D1 | Summary compaction | None |
| D2 | Flat KV store | Single-model self-judge |
| D3 | Flat KV store | Multi-model debate |
| D4 | KV + rationale + links (graph-ish) | Debate |
| D5 | Layered: index + semantic + episodic + consolidation | Debate |

Trigger-policy ablations on the best design: debate on every write / triage (cheap check, debate if uncertain) / only at compaction.

## Phase 2: Metrics

- Recall by info type (headline chart: designs × info types)
- Recall by distance (how far back the item was planted)
- Wrong-fact rate (confidently using stale or false info; worse than "I don't know")
- Poison acceptance rate
- Tokens and latency per session
- Memory size growth over the session

## Phase 3: Fine-tune the judge

1. Run the best design across many sessions; log each judgment (candidate entry, context, debate verdict, metadata).
2. LoRA fine-tune a 7–8B model to predict the verdict and the metadata in one pass.
3. Compare the fine-tuned judge, live debate and the untuned self-judge on held-out sessions: accuracy vs. token cost.
4. Optional: also train it to write compaction summaries.

## Pitfalls

- **Correlated debaters:** use different model families.
- **Fixed context budget:** every design gets the same working-context size.
- **Scoring:** use exact-match or structured probe answers where possible; LLM grading adds noise.
- **Inherited mistakes:** keep a held-out set with known ground truth.
- **Variance:** run several seeds per design.

## Build order

1. [ ] Session generator + probe set + scorer
2. [ ] Harness with D0 and D1 (D0 should fail on distant facts; that shows the bench works)
3. [ ] D2 → D3 → D4 → D5
4. [ ] Trigger ablations
5. [ ] Fine-tuning

## Infrastructure

- Develop on the Mac; run at scale on xulab-gpu1/gpu2 (8× 24 GB GPUs each, shared, no scheduler).
- Serving: vLLM, OpenAI-compatible (`scripts/serve_cluster.sh`); `llm.py` switches between local Ollama and the cluster.
- Debaters need different families on 24 GB cards, e.g. Qwen3-8B, Llama-3.1-8B, Gemma-3-12B (4-bit), one per GPU.
- Fine-tuning: LoRA on a 7–8B model fits on one 24 GB GPU (QLoRA if memory is tight).

## Pending

- **Rerun with D3** (one go, same server): `python -m bench.evaluate none d0 full d1 d2 d2s d3 --budget 4000`.
  The poisons in s1/s2/s4 moved on 2026-12-12 (see data/README.md), so earlier D0/D1/D2/D2s
  poison numbers are provisional. Read the new `poisoned | poison in memory` line: only
  poisons that went through compaction test the memory judge.
- Judge output limit: D2s left ~12% of verdicts unparsed (long batches hit `max_tokens`) and
  kept them by default. Raise the limit or judge in smaller batches before D3.
