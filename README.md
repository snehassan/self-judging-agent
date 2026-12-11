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

Qwen3-8B (AWQ) via vLLM, 5 conversations, 50 probes per design, 4,000-token memory budget.

| Design | What it keeps | Recall | Fooled by the lie |
|---|---|---|---|
| No memory | nothing (floor) | 0% | 0% |
| D0 | most recent turns only | 22% | 60% |
| D1 | running summary + recent turns | 40% | 20% |
| Full context | whole conversation (ceiling) | 74% | 40% |

- **The bench works as intended:** D0 recalls 100% of items from the last 25 turns and
  close to 0% of older ones.
- **Summarizing (D1) keeps *what*, loses *why*:** facts 60%, rules 50%, but reasons 10% and
  relationships 0%. The summaries read like a progress log, and each rewrite pushes out
  older details.
- **Keeping only recent turns is easy to fool:** D0 keeps the late lie and drops the earlier
  truth.
- **The ceiling is 74%, not 100%:** even with the whole conversation, this model ignores
  some rules and accepts some lies.

These numbers come from 5–10 probes per type, so they are indicative. A run on 20
conversations (3 extra generated conversations per scenario) is in progress, to add
uncertainty ranges.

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
