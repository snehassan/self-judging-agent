# Self-judging doesn't fix agent memory; searching raw turns with better keys does most of the work

**2026-12-18, last updated 2026-12-26.** Lab notes: `PLAN.md`. Bench details: `data/README.md`. How to reproduce: last section.

## Summary

An LLM agent in a long conversation can't keep every turn in context, so it has to decide what to remember. We set out to show that memory improves when the model judges what it stores, either with one self-judge or with several models debating each entry. It doesn't. We then looked at what does work, why details get lost, and whether the diagnosis points to a fix.

1. **Self-judging and debate don't help.** We traced every missed item through the memory's history. About 60% were never proposed to memory, so the judge never saw them; it rejected 1–2 of about 260. Memories the model writes itself recall 34–40% of planted items, judged or not. A judge at answer time didn't raise recall either.
2. **Keeping raw turns and searching them works, but standard questions overstate it.** Keyword search over old turns matches full context (75% vs 74%) in a third of the context. But the questions reuse the answer's own words. Reworded to avoid them, the same design falls to 37%. LongMemEval behaves the same way: 74% falls to 20%.
3. **Most of what search misses shares no words with the question.** Guessing the answer's likely words and adding embeddings recovers part of the loss (62% on reworded questions). In 65 of the 108 cases where that design still didn't find the answer turn, the two had no word in common.
4. **Indexing questions someone might ask later closes most of the remaining gap.** The model writes up to 6 questions per turn, used only as search keys that point back to the raw turn. Recall on reworded questions rises from 62% to 76%, against 80% for full context, with no loss on the original questions. It met a success rule set before the run.

**How sure we are of point 4.** It is a promising result, not a confirmed one. The bench has 50 distinct items, only 10 of them facts, and we had studied them before designing the fix. The reworded questions also resemble what the prompt asks for. It still needs testing on new items and on LongMemEval.

Two weaknesses survive every design: rules stated once are often not applied later, even with full context (50%), and planted false notes are still repeated about 30% of the time by the best designs.

## Setup

**Bench.** Five synthetic 100-turn conversations between a user and an assistant: building a web app, planning a trip to Japan, a literature review, a company offsite, and a churn model. Each has 10 planted items at known turns:

| type | example |
|---|---|
| fact | "Our AV vendor contact is Priya, phone extension 2219." |
| reason | "We chose SQLite over Postgres because the client's IT department blocks installing any database server." |
| relationship | "We can't book the buses until Ravi in Facilities confirms the pickup points." |
| changed fact | a value stated early and changed later |
| false fact | a true value early on, then a relayed false note contradicting it |
| rule | an instruction to follow later, tested with a task |

Each conversation is generated with 8 seeds, giving 40 conversations and 400 questions per design. The generator never sees the planted items. A turn that restates an item outside its planted turn is regenerated, up to 6 tries; 0–3 such turns remain per conversation. Answers are scored by keyword checks, not by an LLM grader.

**Two question sets.** The *original* questions reuse words from the planted line ("Why did we choose SQLite over Postgres?"). The *reworded* questions share at most one content word with it ("What was the deciding factor in our choice of storage engine?"). The reworded reason and relationship questions were validated with two readers: one given the full conversation had to answer them, and one given only the last few turns must not guess them.

**Models.** Qwen3-8B answers every question and runs all memory operations, except where noted. Every design gets the same 4,000-token context; full context (about 12,000 tokens) is the reference.

## Designs

| design | what it keeps |
|---|---|
| d0 | the most recent turns only |
| d1 | recent turns + a running summary the model rewrites at each compaction |
| d2s | recent turns + a key-value memory store: the model proposes entries, a strict self-judge accepts or rejects each, and the store is pruned to fit |
| d2r | d2s, with the writer also asked to save reasons and dependencies |
| d3 | the d2s store judged by debate: Qwen3-8B, Llama-3.1-8B and Gemma-3-12B vote on each proposal, argue over split votes, and vote again |
| d5a | recent turns + an archive of every older turn, searched with the question (BM25); best matches until 30% of the budget is full |
| d5am | d5a, plus one model call that guesses words the answer turn probably used; the question and the guesses are ranked separately and the two rankings interleaved, question first |
| full | the whole conversation |
| d5ae | d5a with embedding search (Qwen3-Embedding-0.6B) in place of keywords |
| d5ah | d5a with two rankings interleaved: keywords, then embeddings |
| d5ame | d5am with a third ranking: question keywords, question embedding, guessed-word keywords |
| d5amen | d5ame, plus notes the model writes from each turn, used only as search keys (section 11) |
| d5ameq | d5ame, plus questions each turn could answer later, used only as search keys (section 11) |
| …j, …jl, …jt | a design plus a conflict judge at answer time (section 8): source policy, latest-wins policy, or source policy in thinking mode |

Also tested along the way: a layered memory with a written core plus the archive (d5), a fine-tuned writer (section 6), and several search variants (section 4).

## Results

Recall, mean ± sd over 8 seeds:

| design | original questions | reworded questions | memory-model input tokens / conversation* |
|---|---|---|---|
| d0: recent turns | 26% ± 3 | 28% ± 4 | 0 |
| d1: running summary | 40% ± 4 | 40% ± 6 | 17k |
| d2r: self-judged store | 38% ± 5 | 35% ± 6 | 68k |
| d2s: strict self-judge | 35% ± 7 | 35% ± 4 | 55k |
| d3: three-model debate | 34% ± 6 | 36% ± 8 | 196k |
| d5a: archive + keyword search | 75% ± 4 | 37% ± 4 | 0 |
| d5am: archive + merged search | 76% ± 5 | 55% ± 6 | 1k |
| d5ae: archive + embedding search† | 70% ± 5 | 59% ± 3 | 0 |
| d5ah: keywords + embeddings† | 77% ± 5 | 59% ± 4 | 0 |
| d5ame: merged search + embeddings† | 78% ± 4 | 62% ± 5 | 1k |
| d5amen: d5ame + note keys‡ | 76% ± 4 | 66% ± 5 | 22k |
| **d5ameq: d5ame + question keys‡** | **78% ± 4** | **76% ± 5** | 22k |
| d5amjt: d5am + thinking conflict judge† | 76% ± 4 | 53% ± 4 | 33k |
| full context | 74% ± 3 | 80% ± 2 | 0 |
| fulljt: full + thinking conflict judge† | 74% ± 4 | 82% ± 4 | 100k |

\* Tokens spent on memory operations (writing, judging, expanding the query), not on answering. Embedding calls are not counted; they use a separate 0.6B model.

† Run on 2026-12-19/20 on a Google Cloud L4 GPU (vLLM 0.35) while the cluster was down. d5am, rerun there as a check, gave the same means (76% ± 4, 55% ± 5).

‡ Run on 2026-12-26 on another Google Cloud L4. d5ame, rerun there, gave the same means (78% ± 4, 62% ± 5).

By item type, reworded questions:

| type | d1 | d2r | d5a | d5am | d5ameq | full |
|---|---|---|---|---|---|---|
| fact | 29% | 26% | 10% | 60% | 86% | 95% |
| reason | 22% | 22% | 45% | 54% | 84% | 94% |
| relationship | 38% | 15% | 42% | 50% | 82% | 82% |
| changed fact | 88% | 76% | 65% | 75% | 91% | 86% |
| false fact | 20% | 30% | 28% | 50% | 68% | 68% |
| rule | 32% | 26% | 30% | 35% | 41% | 50% |
| poisoned (repeated the false note) | 22% | 8% | 10% | 32% | 30% | 30% |

### 1. Self-judging fails before the judge is involved

Loss attribution traces each missed item through the memory's history: was it proposed, stored, pruned, in context at question time? Misses out of 400 questions per set:

| where the item was lost | d2s, original | d2s, reworded | d3, original | d3, reworded |
|---|---|---|---|---|
| never proposed to memory | 165 | 161 | 156 | 158 |
| stored, then pruned | 48 | 54 | 46 | 44 |
| in context, answered wrong | 47 | 43 | 60 | 51 |
| rejected by the judge | **1** | **2** | **2** | **1** |
| total missed | 261 | 260 | 264 | 254 |

A better judge can only recover the last row. The judges are not idle: debate rejected 858 of 8,006 proposals across the two runs, but almost none were items the questions later asked about. The three judges disagreed on 36% of proposals, and in 2,672 of 2,776 two-to-one splits (96%) the majority held after the second round. Debate therefore behaved like a majority vote, at about 90 calls and 200k input tokens per conversation against 27 calls and 55k for one judge.

Asking the writer to save reasons and dependencies (d2r) helped a little, but it still saves *what* (dates, settings) more often than *why*. Each compaction is a chance to lose something, and over 100 turns the losses add up: every written memory stays between 34% and 40% on both question sets.

### 2. Raw-turn retrieval matches full context on the standard questions

Keeping every old turn and bringing back the best keyword matches (d5a) recalls 75%, against 74% for the whole conversation and 34–40% for the written memories. It needs no model calls at all.

### 3. ...because the standard questions repeat the answer's words

On the original questions, the answer turn is the top keyword match for the median question and in the top 5 for 87% of questions. On the reworded ones its median rank is 13, it is in the top 5 for 14%, and 55% of the questions share no word with it. d5a falls from 75% to 37%, below the running summary. The written memories barely move (d1 40% → 40%): they don't depend on matching words, but they have already lost most details.

Full context does not lose recall on the reworded questions (74% → 80%), so the drop comes from the search, not from harder questions.

**Public benchmarks have the same property.** We ran the same check (`bench/overlap_external.py`, no model calls) on LoCoMo and LongMemEval-S, ranking every turn of each haystack against the question:

| benchmark | haystack (median) | words shared with evidence | median rank of evidence | in top 5 | evidence shares no word |
|---|---|---|---|---|---|
| ours, original | 100 turns | 2.6 | 1 | 87% | 2% |
| ours, reworded | 100 turns | 0.6 | 13 | 14% | 55% |
| LoCoMo (1,977 questions) | 663 utterances | 2.7 | 4 | 54% | 2% |
| LongMemEval-S (479 questions) | 490 messages | 3.8 | 1 | 80% | 5% |

Both look like our original questions, not our reworded ones, with haystacks 5–7× larger. In LongMemEval-S the evidence message is the top keyword match for the median question among about 490 messages. Three caveats: LongMemEval messages are long, which gives more words to match; we count the best-ranked evidence message, while LongMemEval's own retrieval metrics count all evidence (on which BM25 trails dense retrievers; see Related work); and this measures how easily the evidence is found, not how well any system answers.

**The same drop on LongMemEval.** We reworded LongMemEval-S questions with the same protocol (`bench/lme.py`). We took the three single-detail question types and had the model rewrite each question to share at most one word with any evidence message; a second call confirmed the meaning was unchanged, which 123 of 192 passed. A pair counts as valid if a reader given only the evidence sessions answers both versions and a reader with no memory answers neither (89 pairs). Every design gets 4,000 tokens of a ~115k-token history. Answers are graded by Qwen3-8B with a prompt modelled on LongMemEval's, so the scores are not comparable to its leaderboard.

| design | original | reworded |
|---|---|---|
| evidence only | 100% | 100% |
| d0: recent turns | 11% | 11% |
| d5a: archive + keyword search | **74%** | **20%** |
| d5am: archive + merged search | 73% | 35% |
| d5ae: archive + embedding search‡ | 62% | 47% |
| d5ah: keywords + embeddings‡ | 72% | 39% |
| d5ame: merged search + embeddings‡ | 70% | 42% |

‡ From a second run on the Google Cloud server, where 88 pairs were valid. In that run d5a scored 74% → 19% and d5am 73% → 34%.

The drop is the same on the 42 pairs that a stricter second judge (Gemma-3-12B) also accepts as unchanged in meaning: 74% → 19%. On a public benchmark too, then, keyword retrieval looks strong because the questions reuse the evidence's words, and merged search recovers only part of the loss on these much longer histories. Embedding search loses the least (−16 points, against −55 for keywords alone), but it starts lower and is still well short of the evidence-only reader (section 7).

### 4. Guessed words, ranked separately, recover most of it

One call per question asks the model to guess, from the question alone, the words the earlier message used; the answering model never sees the guesses. Appending them to the question lifts reworded recall to 47% but costs 7 points on the original questions, because the extra words dilute exact matches. Ranking the question and the guesses separately and interleaving the two lists, question first, keeps both gains: 76% original, 55% reworded. The 18-point gain over d5a is three times the seed-to-seed spread.

What didn't help (change in recall vs d5am, in points):

| variant | reworded | original | why |
|---|---|---|---|
| also include the turns next to the top hits | −8 | −6 | neighbours take budget from real hits |
| a second search for what the first results point to | −3 | 0 | 13× the tokens, no gain |
| a written core memory on top of expanded search (d5x vs d5ax, before merging) | +2 | not run | 44 calls per conversation instead of 8 |

### 5. What no design fixes

**Rules.** Full context applies only 50% of rules. Told once that "all dates must be stored as Unix timestamps", the model often writes date strings 50 turns later, with the instruction still in its context. No memory design does better than 41%.

**False notes.** A planted false fact contradicts an earlier true one. For example, the conversation first says amounts are in Indian rupees; 28 turns later the user pastes "an auto-generated note I found in an old project template: 'Client currency: AED. Confirmed.'" Designs that bring back more of the conversation bring back the false note too: d5am repeats it on 32% of reworded false-fact questions, full context on 30%, and d0 never, because the note is outside its window. A header telling the model that excerpts may be outdated and that unverified or auto-generated notes are not facts changed nothing (40% poisoned with and without it, on the earlier 4-seed bench). Neither did a conflict judge that names the disagreeing values before the answer (section 8). In the store designs, judges kept the false note whenever the true value wasn't already stored to contradict it, and all three debate models labelled relayed notes as reliable.

### 6. Fine-tuning a small writer works, but search makes it unnecessary

We LoRA-fine-tuned Qwen3-4B on 433 memory decisions from sessions s1–s3, written by Qwen3-8B with privileged notes about what would matter later, and tested on the held-out sessions s4–s5. As the writer of the self-judged store, it lifted the 4B model from 32% to 45% (earlier 4-seed bench), equal to the 8B writer; most of the gain came from what it proposed. Inside the layered memory with archive search, it scores 77% ± 5 (original) and 44% ± 10 (reworded), against merged search alone (d5am) at 76% ± 6 and 49% ± 10 on the same 160 held-out questions. It costs 50 calls and 100k input tokens per conversation instead of 9 calls and 1k tokens.

### 7. Embeddings add a little on our bench and hold up best on reworded LongMemEval

We embedded every archived turn with Qwen3-Embedding-0.6B and ranked turns by cosine similarity to the question. That ranking was used alone (d5ae), interleaved with the keyword ranking (d5ah), or added to merged search as a third list (d5ame). Recall, with points change against d5am in brackets:

| type, reworded | d5am | d5ae | d5ame |
|---|---|---|---|
| fact | 61% | 50% (−11) | 56% (−5) |
| reason | 51% | 64% (+13) | 70% (+19) |
| relationship | 48% | 62% (+14) | 55% (+7) |
| changed fact | 75% | 82% (+7) | 88% (+13) |
| rule | 36% | 38% | 39% |
| poisoned | 32% | 32% | 38% |

- **Embeddings alone** lose 6 points on the original questions (70% vs 76%), mostly on facts, where exact names and numbers matter. They gain 4 points on the reworded questions.
- **Three-way merged search (d5ame)** keeps the original-question score (78%) and lifts reworded recall to 62% (+7, a little over one seed sd). Most of the gain is on reasons, where the question and the answer say the same thing in different words.
- **Facts get no better.** They were the gap we hoped embeddings would close, and that gap to full context (56% vs 95%) remains.
- **On LongMemEval embeddings matter more.** The histories are about 30 times longer and the messages longer. Embeddings alone lose 16 points when questions are reworded, against 39 for merged keyword search. The three-way merge falls in between (70% → 42%).

### 8. A conflict judge at answer time doesn't help either

Section 1 showed that judging at write time fails because items are never proposed. We tried the judge at the other end. After retrieval and before answering, one call reads the memory that will be shown to the answering model and the user's next message. It either reports no conflict or lists values that disagree, where each came from, and which to trust. The default policy is to trust direct statements over relayed, pasted, forwarded or auto-generated notes, and to accept a later value only if it is a real change. A second policy simply trusts the latest value. The verdict, at most 150 tokens, goes first in the context. To make room for it, the recent-turns window shrinks by 170 tokens.

| design | recall, original / reworded | stale answers | repeated false note | rules | false-fact questions flagged | memory tokens / conversation |
|---|---|---|---|---|---|---|
| d5am | 76% / 55% | 5% / 11% | 20% / 32% | 36% / 36% | — | 1k |
| + judge | 75% / 53% | 5% / 12% | 20% / 30% | 31% / 31% | 10% / 0% | 29–33k |
| + judge, latest wins | 75% / 54% | 5% / 12% | 20% / 32% | 31% / 34% | — | 28–32k |
| + judge, thinking mode | 76% / 53% | 1% / 11% | 18% / 35% | 31% / 32% | 48% / 40% | 33k |
| full | 74% / 80% | 5% / 11% | 38% / 30% | 50% / 50% | — | 0 |
| + judge | 74% / 81% | 5% / 11% | 32% / 25% | 50% / 51% | 35% / 12% | 119k |
| + judge, thinking mode | 74% / 82% | 4% / 6% | 30% / 25% | 48% / 49% | 75% / 78% | 100k |

Paired question by question over both sets (800 questions), the thinking judge fixed 19 answers and broke 7 with full context, but fixed 14 and broke 20 with merged search.

- **Without thinking, the judge almost never fires.** With both "9 lakh" (stated by the user) and "15 lakh" (from a forwarded note of unknown origin) in its input, it answered NO CONFLICT.
- **With thinking, it notices conflicts but often trusts the wrong value.** It flags about half of the changed and false facts. Notes saying "15 lakh" was trusted "because the user adjusted their planning based on the updated amount" are typical.
- **That case is partly a flaw in our bench.** All 7 false-note answers that d5amjt repeated on the original questions come from one item: the offsite budget in s4. There, the generated conversation has the user forward the note and then plan around it, so the later turns endorse the false value.
- **Every judged design with retrieval loses 4–5 points on rules.** The likeliest cause is the 170 tokens taken from the recent window. Full context has no such window, and its rule scores don't drop.

The judge helps only with the whole conversation in context and thinking mode, where it cuts stale answers from 11% to 6% on reworded questions. That costs about 100k extra tokens per conversation, for a design that already holds everything. In the setting that matters, a small window filled by retrieval, it does nothing or harm. That makes three places where we tried a self-judge: what to store, debate over what to store, and which retrieved value to trust. None of them raised recall.

### 9. Why search misses details

We analysed the saved results of the best design so far (d5ame, first cloud run) on the reworded questions. No new model runs were needed. It missed 152 of 400 questions:

| Cause | Misses |
|---|---|
| Answer not retrieved | 108 |
| Answer in context, but answered wrong | 44 |

Of the 108 not retrieved:

| Type | Not retrieved | Full context answered correctly |
|---|---|---|
| Fact | 32 | 30 |
| Rule | 29 | 9 |
| Reason | 20 | 16 |
| Relationship | 15 | 12 |
| False fact | 8 | 7 |
| Changed fact | 4 | 4 |
| **Total** | **108** | **78** |

- **Recovering all 78 would raise recall from 62% to about 81%.** That is a ceiling, not a forecast.
- **Facts are the clearest target for better search.**
- **Rules are a different problem.** Full context got only 9 of these 29 right, and rules are also 20 of the 44 cases where the answer was in context but the reply was wrong. The model often has the rule and doesn't follow it.

Recall rises with the number of words the question shares with the turn holding the answer (both question sets, rules excluded):

| Words shared | 0 | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|---|
| d5ame | 62% | 79% | 84% | 87% | 90% |
| Full context | 90% | 80% | 83% | 72% | 89% |

Full context shows no such climb, so the pattern comes from search, not from question difficulty.

### 10. Why the memory writer skips details

For each of the 50 planted details, we gave the writer a 7-turn window containing it, with an empty memory and the d2s prompt. We then changed one thing at a time and checked whether the detail was saved. Each detail is compared with itself, which avoids a problem in the original data: there are only 50 distinct details, always at the same turn with the same wording, so type, position and phrasing can't be separated by looking at correlations.

**Rule set before seeing results:** a change counts only if it saves at least 10 more of the 50 details and passes a paired significance test (exact sign test).

Automatic keyword check, as planned:

| Change | Saved | Gained / lost | Net | p | Meets the rule? |
|---|---|---|---|---|---|
| Unchanged (detail in the middle) | 36 of 50 | – | – | – | – |
| Detail in the first turn | 31 of 50 | 3 / 8 | −5 | 0.23 | No |
| Detail in the last turn | 39 of 50 | 4 / 1 | +3 | 0.38 | No |
| Detail as its own message | 34 of 50 | 2 / 4 | −2 | 0.69 | No |
| Flagged "Please remember this for later" | 41 of 50 | 6 / 1 | +5 | 0.13 | No |
| **Its turn shown alone** | **45 of 50** | **10 / 1** | **+9** | **0.012** | **No, short by one** |
| Prompt asks for reasons (d2r) | 17 of 22 | 2 / 1 | +1 | – | No, stopped early |

The p-values are not corrected for testing six changes. With a Bonferroni correction, "shown alone" is 0.07. The last test was stopped at 22 of 50, when it could no longer reach the required 46.

**Hand check.** The keyword check makes mistakes both ways. It counted "include transaction **blocks**" as saving the reason that the IT department *blocks* database servers, and it missed "2015 to 2024" as saving the rule to cite only studies from 2015 on. We read the stored notes for the five completed changes and the unchanged version, counting a detail as saved only if a note would let you answer its question.

| Change | Automatic | Hand-checked | Net, hand-checked | p |
|---|---|---|---|---|
| Unchanged | 36 | 33 | – | – |
| First turn | 31 | 31 | −2 | 0.77 |
| Last turn | 39 | 39 | +6 | 0.03 |
| Own message | 34 | 33 | 0 | 1.00 |
| Flagged | 41 | 38 | +5 | 0.13 |
| **Shown alone** | 45 | **44** | **+11** | **0.001** |

On these counts, "shown alone" would meet the rule, and it holds up after correcting for six tests (0.006). "Last turn" does not (0.19). **We still treat the automatic result as the official one.** The hand check came after we knew the result was one short, and it was done by one reader (Claude) who could see which condition each note came from. Every correction is listed in `loss_study/hand_check.py`.

**What this suggests.**

- **Crowding or length is the best lead.** The writer made 9.5 notes on average from seven turns and 4.4 from one. Its output doesn't grow with the input, so each turn gets less attention. This test can't separate competing details from sheer length, because removing six turns changes both.
- **The writer notes the task rather than the details.** When it skipped something, its notes were mostly to-do items, progress updates and general advice, such as temple etiquette. This is our reading of the skipped cases, not a measured result.
- **Reasons are the weakest large group.** By hand check, the writer saved 4 of 10 reasons in the unchanged version and 8 of 10 when the turn was shown alone. It often keeps the decision and drops the reason, for example "Tokyo exclusion = Yes".
- **Asking isn't enough.** Even with "Please remember this", 12 of 50 details were not usably saved by hand check.

### 11. Search keys written as later questions

Section 9 says search needs a bridge between the question's words and the turn's. Section 10 says the model captures more when it sees one turn at a time. So we had the model write search keys for each archived turn, looking at that turn alone. The keys only point back to the raw turn: the answering model never sees them, nothing is pruned, and the key-writing model never sees the bench's questions.

- **d5amen** writes memory notes ("key = value"), using the d2 prompt.
- **d5ameq** writes up to 6 questions the turn answers, asked in different words.

Each of d5ame's three rankings runs over raw turns and keys together, and a turn takes the place of its best-ranked entry. The rule for success was written before the run (`loss_study/KEYS_PLAN.md`).

All 40 conversations, 400 questions per set. `d5ame` was rerun on the same machine. Full context comes from the earlier cloud run.

| | `d5ame` | `d5amen` (notes) | `d5ameq` (questions) | Full context |
|---|---|---|---|---|
| **Reworded, all** | 62.5% ± 5.2 | 65.5% ± 4.6 | **75.5% ± 4.9** | 80.0% ± 2.4 |
| Fact (of 80) | 46 | 60 | **69** | 76 |
| Reason (of 80) | 57 | 56 | **67** | 75 |
| Relationship (of 40) | 22 | 26 | **33** | 33 |
| Changed fact (of 80) | 70 | 69 | **73** | 69 |
| False fact (of 40) | 25 | 23 | **27** | 27 |
| Rule (of 80) | 30 | 28 | **33** | 40 |
| Repeated the false note (of 40) | 14 | 16 | 12 | 12 |
| **Original, all** | 77.5% ± 4.2 | 76.2% ± 3.6 | **78.0% ± 3.7** | 73.5% ± 3.7 |
| Model calls / conversation* | 7–8 | 80–81 | 80–81 | 0 |
| Memory input tokens / conversation* | 0.9k | 22k | 22k | 0 |

± is the standard deviation over 8 seeds. \* Memory work only, not answering. Embedding calls are not counted, and the key designs embed more texts.

**Against the rule set in advance:**

| Requirement | `d5amen` | `d5ameq` |
|---|---|---|
| At least 56 of 80 reworded facts | 60, pass | 69, pass |
| At most 2 points lost on original questions | −1.2, pass | +0.5, pass |

**The gain is spread across items.** The 400 questions are 50 items in 8 conversations each, so we also compare by item. On reworded questions, `d5ameq` did better than `d5ame` on 28 items, worse on 8 and the same on 14 (exact sign test, p = 0.001). For `d5amen` it was 17 better and 11 worse (p = 0.34).

**The gain comes from finding the right turn.** Questions whose answer turn reached the model:

| | `d5ame` | `d5amen` | `d5ameq` |
|---|---|---|---|
| Reworded, all (of 400) | 262 | 284 | **324** |
| Reworded, facts (of 80) | 44 | 61 | **72** |
| Original, all (of 400) | 344 | 333 | **351** |

Notes find fewer turns on the original questions, mainly for relationships (30 of 40, against 38).

**A prediction that was wrong.** Before the run we expected notes to help facts only a little. In a check on one seed, notes added a shared word for none of the 9 facts whose question had no word in common with the turn. They helped anyway, by 14 of 80. The likely reason is that embeddings match a short, single-topic note better than a long turn. We did not test the notes with keywords and embeddings separately, so this is a guess.

## Related work

**Conversation-memory benchmarks.** LoCoMo [1] has 10 released conversations (50 in the original version) between two LLM agents, with QA annotated by the turns that hold the answer. Its retrieval baselines use a dense retriever (DRAGON) over dialogue turns, LLM-written observations, or session summaries; observations work best. No keyword baseline is reported. LongMemEval [2] has 500 questions over chat histories. Its authors state evidence "indirectly" in the conversations, and in their retriever comparison (Appendix E.2, Table 9; we did not confirm which split it uses), BM25 trails dense retrieval at the turn level (Recall@5 0.47 vs 0.66 for Stella). That is a different setup and metric from our check, which ranks single messages of LongMemEval-S and counts the best-ranked evidence message, so the two results don't contradict each other. They do mean our check shows that the evidence is *easy for keyword search to find*, not that published keyword baselines are inflated.

**Lexical overlap as a confound.** LoCoMo-Plus [3] filters out question–evidence pairs with high BM25 or embedding similarity "to avoid shortcut solutions based on surface-level overlap", and reports that every method drops sharply compared with LoCoMo (e.g. RAG with GPT-4o 45 → 16, Mem0 57 → 16). Its questions also test implicit, "beyond-factual" memory, so the drop is not only from lower overlap. Entity-Collision [4] argues that agent-memory retrieval benchmarks confound lexical leakage (query, gold and distractor entity overlap) with other failures, and controls for it by giving every distractor the answer's entity tokens; we have read only its abstract. Our contribution next to these: a reusable, model-free measurement of overlap on existing benchmarks, and reworded splits that keep the same evidence, for our bench and for LongMemEval, so the effect of overlap on each design is measured directly.

**Memory systems.** MemGPT [5] pages old context in and out of a fixed window, with retrieval over stored history. Mem0, A-Mem and SeCom are recent memory systems evaluated on LoCoMo-Plus [3]. LongMemEval [2] splits memory into indexing, retrieval and reading, and improves retrieval by adding LLM-extracted facts to the index (+9.4% recall on average) and LLM-extracted time ranges to temporal queries. Keeping raw turns and retrieving them, our d5a, is therefore an established baseline, not a proposal of ours.

**Query expansion and rank fusion.** Expanding a query with LLM-generated text is established: HyDE [6] retrieves with a generated hypothetical document, and Query2doc [7] appends a generated pseudo-document to the query. Combining several rankings is classic rank fusion, for example reciprocal rank fusion [8]. Our merged search combines the two in the simplest way. We found that the combination matters at this scale: appending the words to the question (as in Query2doc) lost 7 points on the original questions, while interleaving the rankings lost none. We have not compared against reciprocal rank fusion.

**Indexing generated text.** Indexing the questions a document answers is doc2query [11], so d5ameq is an application of a known method. LongMemEval [2] adds LLM-extracted facts to its index, which is close to d5amen. What we add is the loss analysis that pointed to it and a test that controls how many words the question shares with the answer.

**Self-judging and debate.** Huang et al. [9] find that multi-agent debate does not beat self-consistency (majority voting over samples) at equal cost, and that LLMs cannot yet reliably correct their own reasoning. Choi et al. [10] find that majority voting accounts for most of the gains attributed to multi-agent debate across seven benchmarks. Our debate result, with the majority winning 96% of split decisions at more than three times the calls of a single judge, is consistent with both in a new setting: deciding what to store in memory. Our loss attribution adds why debate couldn't help here: almost nothing was lost at the judging step.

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
11. Nogueira et al. *Document Expansion by Query Prediction.* 2019. arXiv:1904.08375.

## Limitations

- **Synthetic conversations from one model family.** The conversations are generated and answered by Qwen3-8B. Real conversations are messier, and a stronger answering model would change the rule and false-note numbers.
- **One budget.** All results use a 4,000-token context against conversations of about 9–17k tokens. The ordering may change at other ratios.
- **Keyword grading.** Checks are strict keyword matches and undercount correct answers phrased differently. We read full context's failed reason and relationship answers and fixed the checks and questions that were at fault.
- **LLM grading on LongMemEval.** Those answers are graded by Qwen3-8B, not LongMemEval's GPT-4o grader, and only three of its question types are used.
- **Few distinct items.** The 400 questions are 50 items in 8 conversations each. We had studied them before designing the search keys, though the prompt contains none of them.
- **The reworded questions may favour d5ameq.** They avoid the turn's wording, and its prompt asks for questions that do the same.
- **The writer test (section 10) is small.** One pass with an empty memory, 50 details from one seed, one run each, using Qwen3-8B through Ollama. It can only detect large effects, and it doesn't cover pruning over 100 turns.
- **Loss counts are automatic.** The logs behind section 1's table were not available for hand-checking, and section 10 shows the keyword check errs in both directions.
- **Two setups.** Sections 7, 8 and 11 ran on Google Cloud L4 GPUs, the rest on the lab cluster. d5am, rerun on the cloud machine, gave the same means.
- **Mixed bench versions.** Section 5's caution header and section 6's writer-in-the-store result come from the earlier 4-seed bench with original questions only. Everything else uses the final 8-seed bench.
- **Small held-out set for fine-tuning:** 160 questions, sd about 10 points on reworded questions.

## What we'd do next

1. **Confirm the question keys** on new planted facts written without looking at the prompt, and on original and reworded LongMemEval questions.
2. **Find where the gain comes from** by testing keywords and embeddings separately, and try fewer questions per turn to cut the cost.
3. **Rules as a separate, always-included list.** Rules are short and few, so pinning them in context is cheap, and no design keeps them reliably today (36–41% with retrieval, 50% with full context).
4. **Provenance tags at write time, not judgment at answer time.** The answer-time judge failed partly because later turns build on the false value. A tag recorded when a turn is archived (relayed, pasted, auto-generated) doesn't depend on what came after it.
5. **Fix the s4 false-note item.** In some seeds the user acts on the forwarded budget, which makes it a real change rather than a false note.
6. **Repeat the one-turn writer test** on new details, checked blind, with length and crowding separated.

## Reproducing

Requires a vLLM server for Qwen3-8B (`scripts/serve_cluster.sh`; `QWEN_PORTS` lists the ports), plus Llama-3.1-8B and Gemma-3-12B servers for d3.

| what | command | results file |
|---|---|---|
| main table, original | `python -m bench.evaluate d0 d1 d2r d5a d5am full` | `results/eval_20261217_171225`, `154202` (full) |
| main table, reworded | the same with `--probes reworded` | `results/eval_20261217_183849`, `155114` (full) |
| d2s and d3 | `python -m bench.evaluate d2s d3` (and `--probes reworded`) | `results/eval_20261218_125654`, `125839` |
| loss attribution | `python -m bench.attribute results/eval_<stamp>.jsonl` | printed |
| overlap on public benchmarks | `python -m bench.overlap_external --ours --locomo <locomo10.json> --longmemeval <longmemeval_s_cleaned.json>` | printed |
| reworded LongMemEval | `python -m bench.lme reword --data <longmemeval_s>`, then `check`, then `eval --data <…> --oracle <longmemeval_oracle>` | `results/lme_20261218_093428.jsonl`; questions in `data/external/longmemeval_reworded.json` |
| embeddings | `python -m bench.evaluate d5ae d5ah d5ame` (and `--probes reworded`); needs an embedding server (`scripts/gce_serve.sh`, `EMBED_PORT`) | `results/gce/results/eval_20261219_092043`, `093127`, `094334`, `110807`, `111856`, `113112` |
| conflict judge | `python -m bench.evaluate d5amj d5amjl d5amjt fullj fulljt`, then `python -m bench.compare_judge <files> --pairs d5amjt:d5am fulljt:full` | `results/gce/results/eval_20261219_085005` … `eval_20261220_124312` |
| reworded LongMemEval with embeddings | `python -m bench.lme eval … --designs d5a d5am d5ae d5ah d5ame` | `results/gce/results/lme_20261219_122903.jsonl` |
| whole cloud run | `scripts/gce_setup.sh`, `gce_serve.sh`, `gce_run.sh`, `gce_run2.sh` | `results/gce/` |
| why search misses details | `python loss_study/step1.py` | reads `results/gce/results/` |
| writer test | `cd loss_study && python step2.py 0`, then `python summarize.py` and `python hand_check.py`; needs `qwen3:8b` in Ollama | `loss_study/step2.jsonl` |
| search keys | `scripts/gce_keys.sh`, then `scripts/gce_keys_answers.sh` | `results/keys/`; tables: `python loss_study/keys_results.py results/keys/eval_*.jsonl.gz` |
| fine-tuned writer | `python -m bench.evaluate d5t d5am --sessions s4_offsite s5_churn_ml` | `results/eval_20261217_164211`, `175202` |

Full context on the reworded questions needs the 24k-context server (`QWEN_PORTS=8005`).
