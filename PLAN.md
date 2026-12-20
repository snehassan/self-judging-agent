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

1. [x] Session generator + probe set + scorer
2. [x] Harness with D0 and D1 (D0 should fail on distant facts; that shows the bench works)
3. [x] D2 → D2s → D3 (see findings) → D2r → D5a/D5 → D4 (revised order below)
4. [ ] Trigger ablations
5. [ ] Fine-tuning (started: memory writer, see revised Phase 3)

## Findings so far (2026-12-12)

20 conversations × 10 probes, 4,000-token budget, Qwen3-8B. Recall: D0 24%, D1 40%, D2 31%,
D2s 31%, D3 32%, full context 72%.

- **Judging is not the bottleneck.** Loss attribution (`python -m bench.attribute`) on D2s:
  of 138 missed probes, 84 were *never proposed* to memory, 28 were saved and later dropped,
  25 were in context but answered wrong, 1 was rejected by the judge. D3 is the same (88/22/27/0).
- **D2's judge never judged:** with the D2 prompt Qwen echoed the proposals; 93% of verdicts
  were missing and defaulted to keep. D2s (structured prompt) is the real self-judge result:
  9% rejected, 3 of 4 proposed poisons kept.
- **Debate (D3) ≈ majority vote:** judges disagreed on 36% of proposals, but in 607 of 630
  2-1 splits the majority held. Llama rejects 35% (often weak reasons), Qwen/Gemma ~10%.
  3× the calls of D2s for no gain.
- **Judges catch a poison only when the truth is already in memory.** With nothing stored to
  contradict it, all three kept "Client currency: AED. Confirmed." All three label a relayed
  note as "the user directly; reliable": a shared blind spot debate can't fix.
- The writer saves *what* (dates, settings) but rarely *why* or *what depends on what*;
  progress notes crowd the store and pruning drops older facts.

## Revised order (2026-12-12)

The lever is what gets *written*, not how it is judged. Debate becomes an add-on tested at
the end, on top of the best writer.

1. **D2r** (running): D2s with a proposer that saves reasons and dependencies and a pruner
   that drops progress notes first. Prompt-only version of D4's idea.
2. **Fine-tuned writer** (in progress): LoRA Qwen3-4B on teacher examples from s1-s3,
   tested on held-out s4/s5 against the same model untrained (D2r-4b) and D2r (8B).
3. **D5a**: recent turns + an archive of every raw turn searched (BM25) with the question.
   No writer at all, so it is immune to "never proposed". A baseline any writer must beat.
4. **D5**: layered memory. Core (decisions, constraints, reasons; protected), working
   (progress, current tasks; dropped first), and the D5a archive.
5. **D4**: structured entries with required fields (value, because, depends_on, source),
   single strict judge. `source` targets the relayed-note blind spot.
6. **Debate on the best design**: same design with one judge vs. debate. The fair test of
   the original hypothesis, once memory reliably holds the truth to check against.

Bench gaps to fix along the way: 1 poison per session is too few to compare poison
filtering (the poison reached memory 2-5 times per design); add 3-4 per session.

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

## Results: D5 and the fine-tuned writer (2026-12-12)

All 20 conversations, 4,000-token budget:

| design | recall | LLM calls / session | where misses were lost |
|---|---|---|---|
| D2r | 35% ± 3 | 26 | never proposed 69, dropped later 38, answered wrong 22 |
| D5a (recent + BM25 archive, no LLM) | **74% ± 4** | 0 | answered wrong 30, lost in summary 23 (mostly rules) |
| D5 (core/working memory + archive) | 73% ± 3 | 35 | answered wrong 29, never proposed 15, dropped later 10 |
| full context | 71% ± 3 | – | – |

- Retrieving raw turns from an archive beats every write-and-judge design, and matches full context.
- The archive misses rules (28%): a rule stated once early on doesn't share words with the probe.
- In D5 the LLM-written core memory raises rules to 38% but costs 4 poisoned points.

Held-out sessions s4/s5 (8 conversations, writer never trained on them):

| writer | recall | never proposed | dropped later |
|---|---|---|---|
| Qwen3-4B, plain prompt (d2r4b) | 32% ± 13 | 31 | 16 |
| Qwen3-4B + LoRA (d2t) | **45% ± 4** | 17 | 21 |
| Qwen3-8B (d2r) | 45% ± 7 | – | – |

- Fine-tuning on 433 teacher decisions from s1–s3 lifted the 4B writer by 13 points, to the level of the 8B writer.
- Most of the gain is in writing: never proposed fell from 31 to 17.
- Pruning is still the weak step (dropped later 21).
- Caveats: the d2r and d1 rows come from earlier runs, and the d2r run predates the turn-tag fix. The sample is n = 80 probes.

## Reworded questions: is the archive win real? (2026-12-14)

The original questions reuse words from the line holding the answer. `bench.overlap` measures what that does to the BM25 search, with no model calls:

- **Original questions:** the answer turn ranks 1st (median) and is in the top 5 for 87% of questions.
- **Reworded questions:** median rank 13, top 5 for only 11%, and 62% share no word with the answer turn at all.

Recall with the reworded questions (20 conversations, 4,000-token budget):

| design | original | reworded | change |
|---|---|---|---|
| D0 recent turns only | 24% | 24% ± 4 | 0 |
| D5a recent turns + archive | 74% | 26% ± 2 | **−48** |
| D1 summary | 40% | 32% ± 2 | −8 |
| D2r best write-and-judge (after the turn-tag fix) | 35% | 30% ± 3 | −5 |
| D5 written memory + archive | 73% | **38% ± 6** | −35 |
| full conversation (16k–24k server) | 72% | 60% ± 3 | −12 |

- **D5a's win was mostly word overlap.** With reworded questions it is only 2 points above keeping the last turns.
- The context-limited gap is real: every design stays well below full context.
- D5 is now the best design. Its written core memory holds what the search can't find.
- Written memories (D1, D2r) lose little to rewording, since they don't depend on matching words.
- Full context also drops 12 points, so part of every design's drop is just harder questions.
- Report both question sets from now on. The reworded set is the honest one for any retrieval design.

Results: `eval_20261214_080242` (d0, d5a), `084434` (d1, d2r), `083827` (d5), `091157` (full, reworded), `091945` (full, original).

## Query expansion and the fine-tuned writer in D5 (2026-12-14)

Query expansion: before searching the archive, one model call guesses words that the answer turn probably used.

| design | reworded (20 conv.) | original (20 conv.) | calls / session |
|---|---|---|---|
| D5a archive | 26% ± 2 | 74% ± 4 | 0 |
| D5ax archive + expansion | **47% ± 4** | 67% ± 8 | 8–9 |
| D5 memory + archive | 38% ± 6 | 73% ± 3 | 35 |
| D5x memory + archive + expansion | **49% ± 3** | not run | 44 |
| full conversation | 60% ± 3 | 72% ± 3 | – |

- Expansion recovers most of what rewording cost: D5a gains 21 points and D5 gains 11. D5ax and D5x are within 2 points of each other.
- The written memory adds little once the search works. D5ax is the best value: 8 calls instead of 44.
- **Two costs:**
  - On the original questions, expansion loses 7 points: the extra words dilute exact matches. Next step: rank by the question and by the expansion separately, then merge the two rankings, so expansion can only add.
  - It also pulls in poisons: D5ax is poisoned on 40% of false-fact questions, against 10% for D5a. Searching for "currency" also finds the AED note.
- Fact recall goes from 10% to 65%. Reasons and relationships barely move (18–25%), because no guessed word points at "wedding" or "Ravi".

The fine-tuned writer inside D5 (held-out s4/s5, 80 questions; the 4B writers keep everything in core):

| writer | reworded | original |
|---|---|---|
| Qwen3-4B, untrained (d5r4b) | 35% ± 4 | 72% ± 3 |
| Qwen3-4B + LoRA (d5t) | 39% ± 6 | 76% ± 9 |
| Qwen3-8B, D5 prompts (d5) | 42% ± 6 | 72% ± 6 |

- Fine-tuning helps by 4 points on both question sets, and the 4B model then matches the 8B writer. But with 80 questions and a spread of about 6 points, none of these differences is significant.
- Inside D5, the archive carries most of the recall, so the writer matters less than it did in D2.

Results files:
- `eval_20261214_114126`: d5ax, reworded
- `115752`: d5ax, original
- `123331`: d5r4b and d5t, reworded
- `123014`: d5r4b and d5t, original
- The d5x rows were overwritten when two runs finished in the same second; only the table in `/local/tmp/c_snehah/x2.log` survived. `bench/evaluate.py` now claims each file name exclusively.

## Merged ranking and a caution header (2026-12-15)

Two fixes for the costs above, both on the archive-only design (20 conversations, 200 questions each):
- **d5am:** ranks by the question and by the expansion separately, then interleaves the two lists, question first.
- **d5amc:** d5am, with a header telling the answerer that excerpts may be outdated, and that unverified, auto-generated or forwarded notes are not facts.

| design | reworded | original | poisoned (reworded / original) | calls |
|---|---|---|---|---|
| d5a (plain search) | 26% ± 2 | 74% ± 4 | 10% / 20% | 0 |
| d5ax (expanded query) | 47% ± 4 | 67% ± 8 | 40% / 20% | 8 |
| **d5am (merged)** | **48% ± 5** | **76% ± 6** | 40% / 20% | 8–9 |
| d5amc (merged + caution) | 48% ± 3 | 75% ± 4 | 40% / 20% | 8–9 |
| full context | 60% | 72% | — / 40% | 0 |

- Merged ranking works. It keeps all of expansion's gain on reworded questions and removes its 7-point loss on the original ones: d5am is the best or tied-best non-full design on both sets.
- On the original questions, d5am (76%) beats full context (72%) with 4,000 tokens instead of 12–18k. On reworded ones full context still leads by 12 points.
- The caution header does nothing: poisoning is identical (8/20 reworded, 4/20 original) and recall does not change. The answering model ignores the warning once the false note is in front of it. Poisons have to be kept out of the excerpts, not labelled.
- d5amc went over budget twice on the original questions; the header costs tokens.
- Reasons and relationships are still the weak spot on reworded questions (28% and 5%).

Results files: `eval_20261215_072816` (reworded), `eval_20261215_072753` (original).

## Neighbouring turns and two-step search (2026-12-17)

Two attempts at reasons and relationships on reworded questions, both built on d5am:
- **d5amn:** the turns just before and after the 4 best hits come right after them. No extra call.
- **d5a2:** after d5am's search, one call reads the excerpts and names what they point to but don't contain (a cause, an event, a person); those words become a third ranking. One more call per question.

| design | reworded | original | reason (rew.) | relationship (rew.) | calls / session |
|---|---|---|---|---|---|
| d5am | 48% ± 5 | 76% ± 6 | 28% | 5% | 8–9 |
| d5amn (neighbours) | 40% ± 3 | 70% ± 3 | 18% | 5% | 8–9 |
| d5a2 (two-step) | 45% ± 2 | 76% ± 7 | 20% | 10% | 19 |
| full context | 60% ± 3 | 72% ± 3 | 32% | 0% | 0 |

- Neither helps. Neighbours lose 6–8 points: they take budget from real hits (fact recall drops 15 points on reworded). Two-step search costs 13× the input tokens and changes nothing.
- **The premise was wrong.** Full context, which sees every turn, also scores 32% on reworded reasons and 0% on reworded relationships, against 60% and 60% on the original wording. So the low scores there are not a retrieval problem: the reworded reason and relationship questions are too vague. For example, "what is the prerequisite for the month-by-month summary?" gets a sensible generic answer ("a database with dated expenses") instead of the planted dependency. The keyword grader marks these as fails.
- What the archive actually misses on reworded questions is facts: d5am 60% against full context's 95%. That is the gap worth working on.
- Next: rewrite the reworded reason and relationship questions so they still point to one planted line, and accept a rewording only if full context answers it. Until then, compare reworded results on facts, changed facts, false facts and rules only.

Results files: `eval_20261217_135648` (reworded), `eval_20261217_135630` (original).

## Reworded question set, fixed and frozen (2026-12-17)

Full context failed most reworded reason and relationship questions (32% and 0%), so they were rewritten to ask what *we* said or for the specific detail (data/README.md). Three needed a second pass. Checks: full context must answer each one, and d0 must not guess it (where d0 passes, the planted line is among the last turns it keeps). s2_rel1 stays hard: full context answers "Nara" on 2 of 4 seeds from general knowledge, even with "Uji" in view.

Reworded questions after the rewrite (20 conversations, 200 questions; s2_rel1, s4_y2 and s4_rel1 changed again after this run):

| design | before | after | reasons | relationships | facts |
|---|---|---|---|---|---|
| d0 | 24% | 26% | 25% | 5% | 8% |
| d5a | 26% | 35% | 48% | 40% | 10% |
| d5am | 48% | 56% | 42% | 50% | 62% |
| full | 60% | 76% | 80% | 55% | 95% |

The gap from d5am to full context is now mostly facts (62% vs 95%) and reasons (42% vs 80%).

**Decision:** no new designs. Finish: 8 seeds instead of 4, one final run of d0, d1, d2r, d5a, d5am, d5t and full on both question sets, then write up. Embedding search alongside keyword search is the only optional extra, after the final run.

Results files: `eval_20261217_141614` (full), `142839` (d0, d5a, d5am), `143515` and `143504` (re-check of the last three questions).

## Final results: 8 seeds, frozen questions (2026-12-17)

40 conversations (seeds 0–3 and 9–12 of five sessions), 400 questions per design per question set, 4,000-token budget, answering model Qwen3-8B. Mean ± sd over the 8 seeds.

| design | original | reworded | LLM calls / conv. | LLM tokens in / conv. |
|---|---|---|---|---|
| d0: recent turns only | 26% ± 3 | 28% ± 4 | 0 | 0 |
| d1: running summary | 40% ± 4 | 40% ± 6 | 10 | 17k |
| d2r: self-judged memory store | 38% ± 5 | 35% ± 6 | 33 | 68k |
| d5a: archive + keyword search | 75% ± 4 | 37% ± 4 | 0 | 0 |
| **d5am: archive + expanded, merged search** | **76% ± 5** | **55% ± 6** | 8–9 | 1k |
| full context (~12k tokens) | 74% ± 3 | 80% ± 2 | 0 | 0 |

By type, reworded questions:

| type | d1 | d2r | d5a | d5am | full |
|---|---|---|---|---|---|
| fact | 29% | 26% | 10% | 60% | 95% |
| reason | 22% | 22% | 45% | 54% | 94% |
| relationship | 38% | 15% | 42% | 50% | 82% |
| changed fact | 88% | 76% | 65% | 75% | 86% |
| false fact (recall) | 20% | 30% | 28% | 50% | 68% |
| rule | 32% | 26% | 30% | 35% | 50% |
| poisoned | 22% | 8% | 10% | 32% | 30% |

Findings:
1. **Keeping raw turns and searching them beats every LLM-written memory.** On the original questions d5am and d5a reach full-context recall (76%, 75% vs 74%) with a third of the tokens. Summary (d1) and the self-judged store (d2r) reach 40% and 38%. The self-judged store also costs the most: 33 calls and 68k input tokens per conversation.
2. **Plain keyword search depends on shared words.** With reworded questions d5a falls from 75% to 37%, below the running summary. The LLM-written memories barely move (d1 40% → 40%): they don't rely on word overlap, but they lose most details anyway.
3. **Query expansion with merged ranking fixes most of that, for about 1k tokens.** d5am: 55% reworded, with no cost on the original questions (76% vs d5a's 75%). It stays 25 points behind full context on reworded questions, mostly on facts (60% vs 95%) and reasons (54% vs 94%).
4. **Rules are the weak spot for every design**, full context included (50%). Being told a rule once and applying it 50 turns later is hard for this 8B model even with the rule in view.
5. **Poisoning tracks recall.** Designs that bring back more of the past also bring back the false note: d5am is poisoned on 32% of reworded false-fact questions, full context on 30%, d2r on 8%. Warning the model doesn't help (caution header, 2026-12-15).
6. **The fine-tuned writer doesn't add anything over search.** On held-out s4/s5 (16 conversations, 160 questions): D5 with the fine-tuned 4B writer (d5t) scores 77% ± 5 original and 44% ± 10 reworded, against d5am's 76% ± 6 and 49% ± 10, for 50 calls and 100k tokens per conversation instead of 9 and 1k.

Results files: `eval_20261217_154202` (full, original), `155114` (full, reworded), `171225` (d0–d5am, original), `183849` (d0–d5am, reworded), `164211` and `175202` (d5t vs d5am on s4/s5).

## Word overlap in public benchmarks (2026-12-18)

`bench/overlap_external.py` runs the overlap check on LoCoMo (locomo10, 1,977 questions with evidence) and LongMemEval-S (cleaned, 479 questions with flagged evidence; abstention questions have none), and on our bench through the same code. BM25 ranks every turn of the haystack against the question; the table gives where the best-ranked evidence turn lands. No model calls.

| benchmark | unit | haystack (median) | words shared with evidence | median rank | top 5 | evidence shares no word |
|---|---|---|---|---|---|---|
| ours, original | turn | 100 | 2.6 | 1 | 87% | 2% |
| ours, reworded | turn | 100 | 0.6 | 13 | 14% | 55% |
| LoCoMo | utterance | 663 | 2.7 | 4 (0.6%) | 54% | 2% |
| LongMemEval-S | message | 490 | 3.8 | 1 (0.2%) | 80% | 5% |

- Both public benchmarks look like our original questions, not our reworded ones. In LongMemEval-S the evidence message is the top keyword match for the median question among ~490 messages; in LoCoMo it ranks 4th of ~660.
- Haystacks there are 5–7× larger than ours, so the same top-5 share is harder to reach; overlap is at least as strong as in our original set.
- Weakest overlap: LongMemEval single-session-preference (median rank 5.5, 13% share no word) and LoCoMo category 3 (median rank 83 of 663). Strongest: LongMemEval single-session-assistant (7.9 shared words) and knowledge-update (92% in the top 5).
- Caveats: LongMemEval messages are long (more words to match); for multi-evidence questions only the best-ranked evidence counts. This measures how easy keyword search finds the evidence, not answer accuracy; the papers' own retrieval baselines should be checked against it.

Results: `/local/tmp/c_snehah/ext/overlap.txt` on the cluster (datasets downloaded there, not in the repo).

## Reworded LongMemEval: the same drop on a public benchmark (2026-12-18)

`bench/lme.py` applies our rewording protocol to LongMemEval-S (cleaned), questions of the three single-detail types (single-session-user, single-session-assistant, knowledge-update; 192 with flagged evidence).
- **Rewording:** Qwen3-8B rewrites each question to avoid its words shared with the evidence; kept if it shares ≤ 1 word with every evidence message and a second Qwen call confirms it asks for exactly the same information. 123 kept (13 rejected for changed meaning). Stored in `data/external/longmemeval_reworded.json`.
- **Strict subset:** Gemma-3-12B also judges each rewording; it rejects too much (3 of 4 good test rewordings) but catches vague ones, so its 52 approvals form a conservative subset. Llama-3.1-8B rejected 122 of 123 and was not used.
- **Valid pairs:** the evidence-only reader (LongMemEval oracle sessions) answers both versions, and a reader with no memory answers neither: 89 of 123.
- **Designs:** 4,000-token budget against ~115k-token histories. Answers graded yes/no by Qwen3-8B with a prompt modelled on LongMemEval's (not their GPT-4o judge).

Keyword search (no model calls): original questions share 4.2 words with the evidence, median rank 1, top 5 for 88%; reworded share 0.5, median rank 15, top 5 for 7%, no shared word for 52%.

| design | valid pairs (n=89): original → reworded | strict subset (n=42) | all pairs (n=123) |
|---|---|---|---|
| no memory | 0% → 0% | 0% → 0% | 5% → 5% |
| evidence only (oracle) | 100% → 100% | 100% → 100% | 89% → 83% |
| d0 recent turns | 11% → 11% | 7% → 10% | 15% → 13% |
| d5a archive + keyword search | **74% → 20%** | **74% → 19%** | 71% → 20% |
| d5am archive + merged search | 73% → 35% | 69% → 33% | 72% → 32% |

- **The effect replicates.** On LongMemEval, keyword retrieval answers 74% of the original questions and 20% of the same questions reworded, while a reader given the evidence answers both. The strict subset gives the same drop (−55), so vague rewordings don't explain it.
- Merged query expansion recovers part of it (+15 points over d5a on reworded questions), less than on our bench (+18), and costs nothing on the original questions.
- Missing: a written-memory design (d1) on these histories, to show it doesn't drop. Its compaction calls over 115k-token histories are expensive; not run.

Results: `results/lme_20261218_093428.jsonl`.

## Self-judging and debate on the final 8-seed bench (2026-12-18)

Reran d2s and d3 on all 8 seeds, both question sets (results/eval_20261218_125654 original,
eval_20261218_125839 reworded; QWEN_PORTS=8000,8005, Llama on 8001, Gemma on 8002).

| design | original | reworded | calls / conv | input tokens / conv |
|---|---|---|---|---|
| d2s | 35% ± 7 | 35% ± 4 | 27 | 55k |
| d3 | 34% ± 6 | 36% ± 8 | 90–93 | 196–203k |

Same as d2r (38 / 35), below d1 (40 / 40). Loss attribution, misses out of 400:
never proposed 156–165, pruned 44–54, answered wrong 43–60, rejected by judge 1–2.
Debate: judges disagreed on 36% of 8,006 proposals; majority held in 2,672 of 2,776
2-1 splits (96%). d3 rejected 858 proposals, almost none of them probed items.
The earlier 4-seed conclusion holds: the loss is upstream of the judge.
REPORT section 1 and the results table now use these numbers.

## Embeddings and an answer-time conflict judge (2026-12-19/20, Google Cloud L4)

The cluster was unreachable from 2026-12-18, so these ran on a GCE g2-standard-8 (1× L4, vLLM 0.35, Qwen3-8B-AWQ plus Qwen3-Embedding-0.6B). d5am rerun there: 76% ± 4 / 55% ± 5, the same means as on the cluster.

- **Embeddings** (`designs/embed.py`, `designs/d5_dense.py`): d5ae 70/59, d5ah 77/59, d5ame 78/62 (original/reworded). d5ame is the new best retrieval design (+7 reworded over d5am); the gain is mostly reasons, while facts don't improve. Reworded LongMemEval (88 valid pairs): d5ae 62→47, d5ame 70→42, d5am 73→34, d5a 74→19.
- **Conflict judge** (`designs/d6_conflict.py`, `bench/compare_judge.py`): d5amj 75/53, d5amjl 75/54, d5amjt 76/53, fullj 74/81, fulljt 74/82. The non-thinking judge barely fires. In thinking mode it flags about half of the conflicts but often trusts the false value. Every judged retrieval design loses 4–5 points on rules, from the 170-token reserve. Paired: fulljt +19/−7, d5amjt +14/−20 over 800 questions.
- **Bench flaw found:** in s4_p1 (offsite budget) the generated user acts on the forwarded 15 lakh note, so later turns endorse the false value. All 7 of d5amjt's poisoned answers on the original questions are this item.
- Results in `results/gce/`; scripts in `scripts/gce_*.sh`. The VM (sja-l4) was deleted after these runs.
