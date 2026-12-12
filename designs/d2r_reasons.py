"""D2r: D2s with a proposer that saves reasons and dependencies, and a prioritised pruner.

Loss attribution on D2/D2s showed that ~60% of missed probes were never proposed at all:
the proposer saved *what* (dates, settings, tables) but almost never *why* or *what
depends on what*, and the store filled with progress notes that pruning then kept while
dropping older facts. D2r changes only the two prompts (and keeps each entry's turn
through pruning); the judge is still the D2s strict self-judge, so D2r vs D2s isolates
the prompts. The wording is generic: it names kinds of information, never bench items.
"""
from designs.d2_judged_store import MEMORY_SYSTEM
from designs.d2s_strict_judge import StrictJudgedStoreMemory

PROPOSE_PROMPT_R = """Current memory:
{store}

These conversation turns are about to leave the assistant's view:
<turns>
{turns}
</turns>

Propose changes to memory so the assistant keeps what it will need later. In order of priority:
1. Decisions with their reasons: put the reason in the value, e.g. "use X because Y".
2. Constraints and rules the user set (what must or must not be done), with who set them if it matters.
3. Dependencies and links: what waits on, depends on, or needs approval from what, e.g. "X waits on Y".
4. Key facts: names, numbers, dates, places, identifiers.
5. Changes: if something replaces an earlier value, UPDATE that entry with the new value.
Do not save progress or status notes (what was just done, the current step, drafts in progress),
pleasantries, or details that only mattered for one reply.

Write one line per change, in exactly one of these forms:
ADD: <short key> = <value>
UPDATE: <existing key> = <new value>
DELETE: <existing key>
If nothing is worth keeping, write NONE. Output only the change lines."""

PRUNE_PROMPT_R = """These are the entries in an AI assistant's long-term memory. The list is too long.

{store}

Rewrite the list to at most {words} words. Remove things in this order until it fits:
1. progress and status notes (what was done, the current step, drafts, pending or completed flags);
2. duplicates: merge them into one entry that keeps every distinct detail;
3. detail the conversation is unlikely to need again.
Keep decisions with their reasons, constraints and rules, dependencies, and key facts (names,
numbers, dates, identifiers): shorten their wording rather than dropping them.
Keep the 'key = value (turn N)' form, one entry per line; a merged entry keeps the latest turn
of the entries it merges. Output only the entries."""


class ReasonsJudgedStoreMemory(StrictJudgedStoreMemory):
    name = "d2r"
    keep_turn_tags = True  # read '(turn N)' back from the pruner, so merged entries keep their age

    def _propose_with_model(self, store: str, turns: str) -> str:
        return self.llm(PROPOSE_PROMPT_R.format(store=store, turns=turns), system=MEMORY_SYSTEM,
                        max_tokens=800, temperature=0.0)

    def _prune_with_model(self, store: str, words: int) -> str:
        return self.llm(PRUNE_PROMPT_R.format(store=store, words=words), system=MEMORY_SYSTEM,
                        max_tokens=int(self.store_budget * 1.2), temperature=0.0)
