# Indexing the questions someone might ask later

**2026-12-26.** Follow-up to [`WRITEUP.md`](WRITEUP.md), which found that search fails mostly when a question shares no words with the turn that answers it.

## Summary

We kept every raw turn and added search keys that a model writes for each turn, looking at that turn alone. The keys only point back to the turn; the answering model never sees them.

- **Keys written as later questions lift recall on reworded questions from 62.5% to 75.5%**, with no loss on the original questions (77.5% to 78.0%). Full context scores 80.0% on the reworded questions with about three times the context.
- **Keys written as memory notes help facts, but little else** (65.5% overall).
- **Both designs passed the success rule we set before running** ([`KEYS_PLAN.md`](KEYS_PLAN.md)).
- **This is a lead, not a confirmed result.** The benchmark has only 10 distinct facts, which we had already studied, and its reworded questions resemble what the prompt asks for.

## Designs

| Design | What is searched |
|---|---|
| `d5ame` | Raw turns: keywords, embeddings, and words guessed from the question. The previous best. |
| `d5amen` | The same, plus notes ("key = value") written from each turn |
| `d5ameq` | The same, plus up to 6 questions per turn that the turn answers, asked in different words |

Each of `d5ame`'s three rankings runs over raw turns and keys together, and a turn takes the place of its best-ranked entry. All designs show raw turns only, within the same 4,000-token budget. Qwen3-8B writes the keys and answers the questions. The key-writing model never sees the benchmark's questions.

## Results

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

### Was the right turn found?

Questions whose answer turn reached the model:

| | `d5ame` | `d5amen` | `d5ameq` |
|---|---|---|---|
| Reworded, all (of 400) | 262 | 284 | **324** |
| Reworded, facts (of 80) | 44 | 61 | **72** |
| Original, all (of 400) | 344 | 333 | **351** |

The gain comes from search, as the diagnosis predicted. Notes find fewer turns on the original questions, mainly for relationships (30 of 40, against 38).

### A prediction that was wrong

Before the run we expected notes to help facts only a little. In a check on one seed, notes added a shared word for none of the 9 facts whose question had no word in common with the turn. They helped anyway, by 14 of 80. The likely reason is that embeddings match a short, single-topic note better than a long turn. We did not test the notes with keywords and embeddings separately, so this is a guess.

## Limitations

- **Few distinct facts.** Ten, each repeated in 8 conversations. We had studied them before writing the prompt, though the prompt contains none of them.
- **The test may favour the method.** The reworded questions avoid the turn's wording, and the prompt asks for questions that do the same.
- **Cost.** One extra call per archived turn, about 23 times the memory input tokens of `d5ame`.
- **Rules remain weak:** 33 of 80, against 40 with full context.
- **One model and one budget.** Synthetic conversations, Qwen3-8B, 4,000 tokens.

## Related work

Generating the questions a document answers and indexing them with it is **doc2query** (Nogueira et al., *Document Expansion by Query Prediction*, 2019, arXiv:1904.08375). **LongMemEval** (Wu et al., ICLR 2025, arXiv:2410.10813) adds LLM-extracted facts to its index and reports better recall, which is close to our notes design. The method here is therefore not new. What this adds is the loss analysis that pointed to it, and a test that controls how many words the question shares with the answer.

## Next steps

1. Repeat on new planted facts, written without looking at the prompt.
2. Run it on original and reworded LongMemEval questions.
3. Test keywords and embeddings separately, to see where the gain comes from.
4. Try fewer questions per turn to cut the cost.

## Reproducing

| What | Where |
|---|---|
| Designs and prompts | `designs/d5_keys.py` |
| Setup and search check on a GPU machine | `scripts/gce_keys.sh` |
| Full answers | `scripts/gce_keys_answers.sh` |
| Results | `results/keys/` |
| Tables | from the repo root: `python loss_study/keys_results.py results/keys/eval_*.jsonl.gz` |
