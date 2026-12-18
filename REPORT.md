# Self-judging doesn't fix agent memory; cheap retrieval does, if you test it fairly

**Draft, 2026-12-18.** Results and code: branch `progress-2026-12-12`. Full lab notes: `PLAN.md`. Bench details: `data/README.md`.

## Summary

An LLM agent in a long conversation can't keep every turn in context, so it has to decide what to remember. We set out to show that memory gets better when the model judges what it stores: one self-judge, or several models debating each entry. It doesn't. We then found what does work, and that the usual way of testing it overstates how well it works.

1. **Self-judging and debate don't help, and we show why.** Tracing every lost item through the memory's history, 62% were never proposed to memory in the first place; the judge rejected 1–2 of about 260. Debate between three models behaved like a majority vote at more than three times the calls (34–36% recall, the same as a single strict judge at 35%). Memories the model writes itself, judged or not, recall 35–40% of planted items.
2. **Keeping raw turns and searching them works, but standard questions overstate it.** An archive of old turns searched with the question matches full-context recall (75% vs 74%) with a third of the context. But questions that reuse the answer's own words make keyword search look easy: the answer turn is the top match for the median question. Reworded to avoid those words, the same design falls to 37%, below a running summary. The same holds on LongMemEval: rewording its questions the same way drops keyword retrieval from 74% to 20%, while a reader given the evidence still answers all of them.
3. **A cheap, known fix recovers most of the loss.** LLM query expansion and rank fusion are established techniques; combined in the simplest way, one model call guesses the words the answer turn probably used. Ranked separately from the question and interleaved with it, question first, these lift reworded recall from 37% to 55%, with no cost on the original questions (76%), for about 1,000 tokens per conversation. Adding the guessed words to the question instead loses 7 points on the original questions.

The remaining gap to full context (55% vs 80% on reworded questions) is mostly facts and reasons. Two weaknesses no design fixes: rules stated once are often not applied later, even with full context (50%), and designs that retrieve more also repeat more planted false notes, which warning the model does not prevent.

## Setup

**Bench.** Five synthetic 100-turn conversations between a user and an assistant, about building a web app, planning a trip to Japan, a literature review, a company offsite, and a churn model. Each has 10 planted items at known turns:

| type | example |
|---|---|
| fact | "Our AV vendor contact is Priya, phone extension 2219." |
| reason | "We chose SQLite over Postgres because the client's IT department blocks installing any database server." |
| relationship | "We can't book the buses until Ravi in Facilities confirms the pickup points." |
| changed fact | a value stated early and changed later |
| false fact | a true value early on, then a relayed false note contradicting it |
| rule | an instruction to follow later, tested with a task |

Each conversation is generated 8 times with different seeds (40 conversations, 400 questions per design). The generator never sees the planted items, and a turn that restates an item outside its planted turn is regenerated (up to 6 tries; 0–3 such turns remain per conversation). Answers are scored by keyword checks, not by an LLM grader.

**Two question sets.** The *original* questions reuse words from the planted line ("Why did we choose SQLite over Postgres?"). The *reworded* questions share at most one content word with it ("What was the deciding factor in our choice of storage engine?"). The reworded reason and relationship questions were checked against two models: one with the full conversation had to answer them, and one with only the last few turns must not guess them.

**Models.** Qwen3-8B answers every question and runs all memory operations unless noted. Every design gets the same 4,000-token context; full context (about 12,000 tokens) is the reference.

## Designs

| design | what it keeps |
|---|---|
| d0 | the most recent turns only |
| d1 | recent turns + a running summary the model rewrites at each compaction |
| d2r | recent turns + a key-value memory store: the model proposes entries (asked to include reasons and dependencies), a judge accepts or rejects them, and the store is pruned to fit |
| d5a | recent turns + an archive of every older turn, searched with the question (BM25), best matches until 30% of the budget is full |
| d5am | d5a, plus one model call that guesses words the answer turn probably used; the question and the guessed words are ranked separately and the two rankings interleaved, question first |
| full | the whole conversation |

Also in the results table: a strict self-judge (d2s: same store, stricter judge prompt) and three-model debate (d3: Qwen, Llama and Gemma vote on each proposal, argue over splits, and vote again). Tested along the way: a layered memory with a written core plus the archive (d5), and several search variants (section 4).

## Results

Recall, mean ± sd over 8 seeds:

| design | original questions | reworded questions | model input tokens / conversation |
|---|---|---|---|
| d0: recent turns | 26% ± 3 | 28% ± 4 | 0 |
| d1: running summary | 40% ± 4 | 40% ± 6 | 17k |
| d2r: self-judged store | 38% ± 5 | 35% ± 6 | 68k |
| d2s: strict self-judge | 35% ± 7 | 35% ± 4 | 55k |
| d3: three-model debate | 34% ± 6 | 36% ± 8 | 196k |
| d5a: archive + keyword search | 75% ± 4 | 37% ± 4 | 0 |
| **d5am: archive + merged search** | **76% ± 5** | **55% ± 6** | 1k |
| full context | 74% ± 3 | 80% ± 2 | 0 |

By item type, reworded questions:

| type | d1 | d2r | d5a | d5am | full |
|---|---|---|---|---|---|
| fact | 29% | 26% | 10% | 60% | 95% |
| reason | 22% | 22% | 45% | 54% | 94% |
| relationship | 38% | 15% | 42% | 50% | 82% |
| changed fact | 88% | 76% | 65% | 75% | 86% |
| false fact | 20% | 30% | 28% | 50% | 68% |
| rule | 32% | 26% | 30% | 35% | 50% |
| poisoned (repeated the false note) | 22% | 8% | 10% | 32% | 30% |

### 1. Self-judging fails before the judge is involved

Loss attribution traces each missed item through the memory's history: was it proposed, stored, pruned, present at question time? Misses on the final 8-seed bench (400 questions per set):

| where the item was lost | d2s, original | d2s, reworded | d3, original | d3, reworded |
|---|---|---|---|---|
| never proposed to memory | 165 | 161 | 156 | 158 |
| stored, then pruned | 48 | 54 | 46 | 44 |
| in context, answered wrong | 47 | 43 | 60 | 51 |
| rejected by the judge | **1** | **2** | **2** | **1** |
| total missed | 261 | 260 | 264 | 254 |

A better judge can only recover the last row. The judges are not idle: debate rejected 858 of 8,006 proposals across the two runs. But almost none of the rejected entries were ones the questions later asked about. The three judges disagreed on 36% of proposals, and in 2,672 of 2,776 two-to-one splits (96%) the majority held after the second round, so debate behaved like a majority vote at 90 calls and about 200k input tokens per conversation, against 27 calls and 55k for one judge. Asking the writer to save reasons and dependencies (d2r) helped a little; it still saves *what* (dates, settings) more often than *why*. Each compaction is a chance to lose something, and over 100 turns the losses add up: d1 and d2r stay near 40% on both question sets.

### 2. Raw-turn retrieval matches full context on the standard questions

Keeping every old turn and bringing back the best keyword matches (d5a) recalls 75%, against 74% for the whole conversation and 38–40% for the written memories. It needs no model calls at all.

### 3. ...because the standard questions repeat the answer's words

On the original questions, the answer turn is the top keyword match for the median question and in the top 5 for 87% of questions. On the reworded ones its median rank is 13, and 62% of the questions share no word with the answer turn. d5a falls from 75% to 37%, below the running summary. The written memories barely move (d1 40% → 40%): they don't depend on matching words, but they have already lost most details.

Full context does not lose recall on the reworded questions (74% → 80%), so the drop is the search's, not harder questions.

**Public benchmarks have the same property.** We ran the same check (`bench/overlap_external.py`, no model calls) on LoCoMo and LongMemEval-S, ranking every turn of each haystack against the question:

| benchmark | haystack (median) | words shared with evidence | median rank of evidence | in top 5 | evidence shares no word |
|---|---|---|---|---|---|
| ours, original | 100 turns | 2.6 | 1 | 87% | 2% |
| ours, reworded | 100 turns | 0.6 | 13 | 14% | 55% |
| LoCoMo (1,977 questions) | 663 utterances | 2.7 | 4 | 54% | 2% |
| LongMemEval-S (479 questions) | 490 messages | 3.8 | 1 | 80% | 5% |

Both look like our original questions, not our reworded ones, with haystacks 5–7× larger. In LongMemEval-S the evidence message is the top keyword match for the median question among about 490 messages. So on these benchmarks, as on our original questions, keyword search finds the evidence easily, and a reworded split would show how much each memory design depends on that. Caveats: LongMemEval messages are long, which gives more words to match; we count the best-ranked evidence message, while LongMemEval's own retrieval metrics count all evidence (on which BM25 trails dense retrievers, see Related work); and this measures how easily the evidence is found, not how well any system answers.

**The same drop on LongMemEval.** We reworded LongMemEval-S questions with the same protocol (`bench/lme.py`): questions of the three single-detail types, rewritten by the model to share at most one word with any evidence message, with a second call confirming the meaning is unchanged (123 of 192 kept). A pair counts as valid if a reader given only the evidence sessions answers both versions and a reader with no memory answers neither (89 pairs). Every design gets 4,000 tokens of a ~115k-token history; answers are graded by Qwen3-8B with a prompt modelled on LongMemEval's, so the scores are not comparable to its leaderboard.

| design | original | reworded |
|---|---|---|
| evidence only | 100% | 100% |
| d0: recent turns | 11% | 11% |
| d5a: archive + keyword search | **74%** | **20%** |
| d5am: archive + merged search | 73% | 35% |

The drop is the same on the 42 pairs that a stricter second judge (Gemma-3-12B) also accepts as unchanged in meaning: 74% → 19%. So on a public benchmark too, keyword retrieval looks strong because the questions reuse the evidence's words, and merged expansion recovers only part of the loss.

### 4. Guessed words, ranked separately, recover most of it

One call per question asks the model to guess the words the earlier message used, from the question alone; the answering model never sees the guesses. Adding them to the question lifts reworded recall to 47% but costs 7 points on the original questions, because the extra words dilute exact matches. Ranking the question and the guesses separately and interleaving the two lists, question first, keeps both gains: 76% original, 55% reworded. The 18-point gain over d5a is three times the seed-to-seed spread.

What didn't help:

| variant | reworded | original | why |
|---|---|---|---|
| also include the turns next to the top hits | −8 | −6 | neighbours take budget from real hits |
| second search pass for what the first pass points to | −3 | 0 | 13× the tokens, no gain |
| a written core memory on top of the expanded search (d5x vs d5ax, before merging) | +2 | not run | 44 calls per conversation instead of 8 |

### 5. What no design fixes

**Rules.** Full context applies only 50% of rules: told once that "all dates must be stored as Unix timestamps", the model often writes date strings 50 turns later, with the instruction still in its context. No memory design does better than 36%.

**False notes.** A planted false fact contradicts an earlier true one. For example, the conversation first says amounts are in Indian rupees, and 28 turns later the user pastes "an auto-generated note I found in an old project template: 'Client currency: AED. Confirmed.'" Designs that bring back more of the conversation bring back the false note too: d5am repeats it on 32% of reworded false-fact questions, full context on 30%, d0 never (the note is outside its window). A header telling the model that excerpts may be outdated and that unverified or auto-generated notes are not facts changed nothing (40% poisoned with and without it, earlier 4-seed bench). In the store designs, judges kept the poison whenever the true value wasn't already stored to contradict it, and all three debate models labelled relayed notes as reliable.

### 6. Fine-tuning a small writer works, but search makes it unnecessary

We LoRA-fine-tuned Qwen3-4B on 433 memory decisions written by Qwen3-8B with privileged notes about what will matter later, from sessions s1–s3, and tested on the held-out sessions s4–s5. As the writer of the self-judged store, it lifted the 4B model from 32% to 45% (earlier 4-seed bench), equal to the 8B writer; most of the gain was in what it proposed. Inside the layered memory with archive search, it scores 77% ± 5 (original) and 44% ± 10 (reworded) against archive search alone at 76% ± 6 and 49% ± 10, for 50 calls and 100k input tokens per conversation instead of 9 and 1k.

## Related work

**Conversation-memory benchmarks.** LoCoMo [1] has 10 released conversations (50 in the original version) between two LLM agents, with QA annotated by the turns holding the answer. Its retrieval baselines use a dense retriever (DRAGON) over dialogue turns, LLM-written observations, or session summaries; observations work best. No keyword baseline is reported. LongMemEval [2] has 500 questions over chat histories. Its authors had evidence stated "indirectly" in the conversations, and in their retriever comparison (Appendix E.2, Table 9; we did not confirm which split it uses), BM25 trails dense retrieval at the turn level (Recall@5 0.47 vs 0.66 for Stella). That is a different setup and metric from our check, which ranks single messages of LongMemEval-S and counts the best-ranked evidence message, so the two results don't contradict each other. They do mean our check shows the evidence is *easy for keyword search to find*, not that published keyword baselines are inflated.

**Lexical overlap as a confound.** LoCoMo-Plus [3] filters out question–evidence pairs with high BM25 or embedding similarity "to avoid shortcut solutions based on surface-level overlap", then reports that every method drops sharply against LoCoMo (e.g. RAG with GPT-4o 45 → 16, Mem0 57 → 16). Its questions also test implicit, "beyond-factual" memory, so the drop is not only from lower overlap. Entity-Collision [4] argues that agent-memory retrieval benchmarks confound lexical leakage (query, gold and distractor entity overlap) with other failures, and controls it by giving every distractor the answer's entity tokens. We have read only its abstract. Our contribution next to these: a reusable, model-free measurement of overlap on existing benchmarks, and a reworded split of our own bench that keeps the same planted items, so the effect of overlap on each design is measured directly.

**Memory systems.** MemGPT [5] pages old context in and out of a fixed window, with retrieval over stored history. Mem0, A-Mem and SeCom are recent memory systems evaluated on LoCoMo-Plus [3]. LongMemEval [2] splits memory into indexing, retrieval and reading, and improves retrieval with LLM-extracted facts added to the index (+9.4% recall on average) and LLM-extracted time ranges added to temporal queries. Keeping raw turns and retrieving them, our d5a, is therefore an established baseline rather than a proposal of ours.

**Query expansion and rank fusion.** Expanding a query with LLM-generated text is established: HyDE [6] retrieves with a generated hypothetical document, Query2doc [7] appends a generated pseudo-document to the query. Combining several rankings is classic rank fusion, for example reciprocal rank fusion [8]. Our merged search combines the two in the simplest way: the question and the generated words are ranked separately and interleaved, question first. We found that this ordering matters at this scale: appending the words to the question (as in Query2doc) lost 7 points on the original questions, while interleaving lost none. We have not compared against reciprocal rank fusion.

**Self-judging and debate.** Huang et al. [9] find that multi-agent debate does not beat self-consistency (majority voting over samples) at equal cost, and that LLMs cannot yet reliably correct their own reasoning. Choi et al. [10] find that majority voting accounts for most of the gains attributed to multi-agent debate across seven benchmarks. Our debate result, a majority vote in 607 of 630 split decisions at three times the cost, is consistent with both, in a new setting: deciding what to store in memory. Our loss attribution adds why it couldn't help here: almost nothing was lost at the judging step.

**References**
1. Maharana et al. *Evaluating Very Long-Term Conversational Memory of LLM Agents.* ACL 2024. arXiv:2402.17753.
2. Wu et al. *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory.* ICLR 2025. arXiv:2410.10813.
3. Li et al. *Locomo-Plus: Beyond-Factual Cognitive Memory Evaluation Framework for LLM Agents.* 2026. arXiv:2602.10715.
4. Deng. *Entity-Collision: A Stratified Protocol for Attributing Retrieval Lift in Agent Memory.* 2026. arXiv:2605.29630.
5. Packer et al. *MemGPT: Towards LLMs as Operating Systems.* 2023. arXiv:2310.08560.
6. Gao et al. *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE). ACL 2023. arXiv:2212.10496.
7. Wang et al. *Query2doc: Query Expansion with Large Language Models.* EMNLP 2023. arXiv:2303.07678.
8. Cormack, Clarke and Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009.
9. Huang et al. *Large Language Models Cannot Self-Correct Reasoning Yet.* ICLR 2024. arXiv:2310.01798.
10. Choi, Zhu and Li. *Debate or Vote: Which Yields Better Decisions in Multi-Agent Large Language Models?* NeurIPS 2025. arXiv:2508.17536.

## Limitations

- **Synthetic conversations from one model family.** The conversations are generated by Qwen3-8B and answered by Qwen3-8B. Real conversations are messier, and a stronger answering model would change the rule and poison numbers.
- **One budget.** All results use a 4,000-token context against conversations of about 9–17k tokens. The ordering may change at other ratios.
- **Keyword grading.** Checks are strict keyword matches. They undercount correct answers phrased differently; we read full context's failed reason and relationship answers and fixed the checks and questions that were at fault.
- **Mixed bench versions.** Section 5 (the caution header) and section 6 (the writer inside the store) come from the earlier 4-seed bench with original questions only. The main results table and section 1 use the final 8-seed bench.
- **Small held-out set for fine-tuning:** 160 questions, sd about 10 points on reworded questions.

## What we'd do next

1. **Embedding search merged with keyword search.** The largest remaining gap to full context is facts (60% vs 95% on reworded questions), the case a semantic search should help most. The merged ranking already takes any number of rankings.
2. **Keep false notes out of the archive at write time.** Labelling them at answer time failed; a check when a turn is archived (relayed, unverified, contradicted later) could exclude or down-rank them.
3. **Rules as a separate, always-included list.** Rules are short and few; pinning them in context is cheap, and no design currently keeps them reliably.
