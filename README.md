# Self-Judging Memory Agent

Long conversations don't fit in a model's working context, so an agent has to compact
what it has seen, and something gets lost. This project asks **which memory designs
lose the right information**, and whether an agent that judges its own memory (alone or
by debating with other models) keeps more of what matters. Findings are in
[REPORT.md](REPORT.md); lab notes are in [PLAN.md](PLAN.md).

## What's been built

1. **Test bench** (`data/sessions/`, `bench/score.py`). There are 5 scenarios (coding a
   web app, a Japan trip, a literature review, a company offsite, a churn model). Each has
   10 items planted at known turns of a 100-turn conversation:
   - facts, rules, reasons and relationships
   - facts that change later
   - false facts (a lie inserted after the truth)
   - distractors

   Each item has a probe question with a mechanical check. The scorer separates
   "correct", "gave the stale value", "believed the lie" and "don't know". It is covered by
   unit tests (`tests/`).
2. **Guessability check** (`bench/baseline_nocontext.py`). Every probe was asked with no
   conversation at all, to find items a model could guess. Two rounds of fixes brought this
   to 0 guessable items, apart from chance hits.
3. **Conversation generator** (`bench/generate.py`). It writes realistic 100-turn
   conversations around the planted items:
   - each planted sentence is inserted word for word at its turn;
   - a leak check regenerates any turn that restates an item elsewhere, which would distort
     "how far back" a fact is;
   - consistency notes stop the generator from inventing values that contradict the plants.
4. **Evaluation harness** (`bench/evaluate.py`, `designs/`). Every memory design implements
   `write / compact / retrieve` and gets the same 4,000-token budget. The harness reports
   recall by item type and by distance, stale and poisoned answers, and cost.

## Results

Qwen3-8B, 4,000-token context, 40 conversations (5 scenarios, 8 seeds each), 400 questions per design. *Reworded* questions avoid the words used in the conversation.

| Design | Original questions | Reworded questions |
|---|---|---|
| Recent turns only | 26% | 28% |
| Running summary | 40% | 40% |
| Self-judged memory | 35% | 35% |
| Three-model debate | 34% | 36% |
| Keyword search over old turns | 75% | 37% |
| Merged keyword and embedding search | 78% | 62% |
| **The same, plus questions someone might ask later as search keys** | **78%** | **76%** |
| Full conversation (about 12,000 tokens) | 74% | 80% |

- **Self-judging and debate don't help.** Most lost details were never proposed to memory, so a judge never sees them.
- **Searching raw turns works,** but looks better than it is when questions reuse the answer's words.
- **Indexing likely later questions closes most of that gap.** This still needs confirming on new facts and a public benchmark.

The full write-up, with methods, limitations and related work, is in **[REPORT.md](REPORT.md)**.

## Running it

```
bash scripts/serve_cluster.sh <gpu> <model_dir> 8000 <mem_fraction> 22528   # vLLM server
python -m pytest -q                                                          # tests
python -m bench.generate --all [--seeds 1 2 3]                               # conversations
python -m bench.evaluate none d0 d1 full --budget 4000                       # compare designs
```
