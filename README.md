# Self-Judging Memory Agent

Long conversations don't fit in a model's working context, so an agent has to compact
what it has seen, and something gets lost. This project asks **which memory designs
lose the right information**, and whether an agent that judges its own memory (alone or
by debating with other models) keeps more of what matters. The full plan is in
[PLAN.md](PLAN.md).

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

## Results so far

Qwen3-8B (AWQ) via vLLM, 4,000-token memory budget. There are 20 conversations: the 5
scenarios, each generated with 4 different seeds. That gives 200 probes per design. The ±
is the standard deviation across the 4 seeds.

| Design | What it keeps | Recall | Fooled by the lie |
|---|---|---|---|
| No memory | nothing (floor) | 0% | 0% |
| D0 | most recent turns only | 26% ± 4 | 45% |
| D1 | running summary + recent turns | 39% ± 2 | 40% |
| Full context | whole conversation (ceiling) | 72% ± 3 | 40% |

Recall by item type:

| Type | D0 | D1 | Full |
|---|---|---|---|
| Facts | 8% | 38% | 98% |
| Rules followed | 18% | 32% | 48% |
| Reasons | 18% | 22% | 60% |
| Relationships | 5% | 15% | 60% |
| Changed facts (new value) | 72% | 80% | 92% |

- **The bench separates the designs clearly:** 0% < 26% < 39% < 72%, with small spread
  across seeds. D0 recalls 100% of items from the last 25 turns and 6% of items 51–75
  turns back.
- **Summarizing (D1) keeps *what*, loses *why*:** it lifts facts from 8% to 38% and rules
  from 18% to 32%. Reasons barely move (18% → 22%) and relationships stay low (15%). The
  summaries read like a progress log, and each rewrite pushes out older details.
- **Neither design resists the planted lie:** D0, D1 and even full context believe it about
  40–45% of the time. This is the gap a self-judging memory should close.
- **The ceiling is 72%, not 100%:** even with the whole conversation, this model ignores
  some rules and accepts some lies.

## Next steps

D2 (fact list + self-judge) → D3 (multi-model debate) → D4 (facts with reasons and links)
→ D5 (layered memory), then fine-tune a small model to imitate the best judge cheaply.

## Running it

```
bash scripts/serve_cluster.sh <gpu> <model_dir> 8000 <mem_fraction> 22528   # vLLM server
python -m pytest -q                                                          # tests
python -m bench.generate --all [--seeds 1 2 3]                               # conversations
python -m bench.evaluate none d0 d1 full --budget 4000                       # compare designs
```
