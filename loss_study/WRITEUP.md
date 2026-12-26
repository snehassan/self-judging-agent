# Why agent memory loses details: a follow-up on loss attribution

**2026-12-26.** Follow-up to [`REPORT.md`](../REPORT.md). The experiment that came out of it: [`KEYS.md`](KEYS.md).

## Summary

The main report showed that a model writing its own memory loses most details before any judge sees them. This follow-up asks why, for both ways of keeping memory: searching old turns, and having the model write notes.

1. **Search fails mostly when the question and the answer share no words.** With the best search design, 65 of the 108 answer turns it failed to retrieve share no word with the question. Full context answered 78 of those 108 correctly, so most are real search failures, not unanswerable questions.
2. **Moving a detail or giving it its own message made no clear difference to whether the writer saved it.** Asking the writer to remember it may help a little, but it still missed some.
3. **Showing the writer one turn instead of seven helped most:** 45 of 50 details saved, against 36. This was one short of the threshold we set in advance, so we report it as the best lead, not a confirmed result. After hand-checking, the gap was wider (44 against 33).

## Background

The benchmark has five synthetic 100-turn conversations, each with 10 planted details (facts, reasons, relationships, changed facts, false facts and rules) that are asked about at the end. Each conversation was generated with 8 seeds, giving 400 questions per design. Qwen3-8B runs the memory and answers the questions.

In the main report, 156–165 of the roughly 260 misses in each written-memory run were details never proposed to memory. The judge rejected only 1 or 2.

## Part 1: Why search misses details

We analysed saved results for the best search design (d5ame: keywords, embeddings and guessed words) on the reworded questions. No new model runs were needed.

It missed 152 of 400 questions:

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
| Best search design | 62% | 79% | 84% | 87% | 90% |
| Full context | 90% | 80% | 83% | 72% | 89% |

Full context shows no such climb, so the pattern comes from search, not from question difficulty.

## Part 2: Why the writer skips details

### Method

For each of the 50 planted details, we gave the writer a 7-turn window containing it, with an empty memory and the original d2s prompt. We then changed one thing at a time and checked whether the detail was saved. Each detail is compared with itself, which avoids a problem in the original data: there are only 50 distinct details, always at the same turn with the same wording, so type, position and phrasing can't be separated by looking at correlations.

**Rule set before seeing results:** a change counts only if it saves at least 10 more of the 50 details and passes a paired significance test (exact sign test).

### Results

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

### Hand check

The keyword check makes mistakes both ways. It counted "include transaction **blocks**" as saving the reason that the IT department *blocks* database servers, and it missed "2015 to 2024" as saving the rule to cite only studies from 2015 on. We read the stored notes for the five completed changes and the unchanged version, counting a detail as saved only if a note would let you answer its question.

| Change | Automatic | Hand-checked | Net, hand-checked | p |
|---|---|---|---|---|
| Unchanged | 36 | 33 | – | – |
| First turn | 31 | 31 | −2 | 0.77 |
| Last turn | 39 | 39 | +6 | 0.03 |
| Own message | 34 | 33 | 0 | 1.00 |
| Flagged | 41 | 38 | +5 | 0.13 |
| **Shown alone** | 45 | **44** | **+11** | **0.001** |

On these counts, "shown alone" would meet the rule, and it holds up after correcting for six tests (0.006). "Last turn" does not (0.19). **We still treat the automatic result as the official one.** The hand check came after we knew the result was one short, and it was done by one reader (Claude) who could see which condition each note came from. Every correction is listed in `hand_check.py`.

### What this suggests

- **Crowding or length is the best lead.** The writer made 9.5 notes on average from seven turns and 4.4 from one. Its output doesn't grow with the input, so each turn gets less attention. This test can't separate competing details from sheer length, because removing six turns changes both.
- **The writer notes the task rather than the details.** When it skipped something, its notes were mostly to-do items, progress updates and general advice, such as temple etiquette. This is our reading of the skipped cases, not a measured result.
- **Reasons are the weakest large group.** By hand check, the writer saved 4 of 10 reasons in the unchanged version and 8 of 10 when the turn was shown alone. It often keeps the decision and drops the reason, for example "Tokyo exclusion = Yes".
- **Asking isn't enough.** Even with "Please remember this", 12 of 50 details were not usably saved by hand check.

## Limitations

- **One pass, empty memory.** Part 2 doesn't cover how memory fills up and gets pruned over 100 turns, which caused another 44–54 misses per run in the main report.
- **A small sample.** 50 details from one seed, one writer model, one run each. Only large effects can be detected.
- **A different model build.** Part 2 used Qwen3-8B through Ollama on a Mac. The main report used an AWQ version on vLLM.
- **Moving turns can break the flow** of the conversation slightly in the first-turn and last-turn tests.
- **Original logs unavailable.** The d2s and d3 logs are not in the repository and the lab cluster was unreachable, so we could not hand-check the original "never proposed" counts. Part 2 suggests that check makes some errors in both directions.

## What to do next

By the rule we set, this study stops here without building a fix. If it is picked up again:

1. **Confirm the "shown alone" result on new planted details**, with the hand check done blind to condition.
2. **Separate length from competition** by testing windows of 1, 2, 4 and 7 turns, and windows padded with filler that contains no details.
3. **Only then test smaller windows in full 100-turn runs.** One turn at a time would create roughly three times as many notes, so gains in writing could be lost again to pruning.

## Files

All in this folder. Run the scripts from here, for example `cd loss_study && python step1.py`.

| File | Contents |
|---|---|
| `step1.py` | Part 1 analysis |
| `step2.py`, `step2.jsonl` | Part 2 test and all 322 writer outputs |
| `summarize.py` | Automatic counts |
| `hand_check.py` | Hand corrections, with a reason for each, and corrected counts |

`step2.py` needs `qwen3:8b` in Ollama (`ollama pull qwen3:8b`). It skips calls already in `step2.jsonl`; `python step2.py 0` runs the rest.
