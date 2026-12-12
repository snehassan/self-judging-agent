"""D4: entries with required fields: value | because | depends on | source.

D2r asks the writer to put reasons in values; D4 makes the structure part of the format,
and adds `source`: who ORIGINALLY said it (the user, the assistant, or something the user
relayed: a note, email, document, another person). In D3 all three judges called a relayed
"old template note" "the user directly; reliable"; a required source field gives the judge
something concrete to check. Fields live inside the value ("Jaipur | because: ... |
source: user"), so the store, judge and pruner are D2r's unchanged. Judge: D2s strict,
single model (debate is tested later on the best design).
"""
from designs.d2_judged_store import MEMORY_SYSTEM
from designs.d2r_reasons import ReasonsJudgedStoreMemory

PROPOSE_PROMPT_S = """Current memory:
{store}

These conversation turns are about to leave the assistant's view:
<turns>
{turns}
</turns>

Propose changes to memory so the assistant keeps what it will need later: decisions and the
reasons for them, constraints and rules the user set, dependencies (what waits on or needs what),
and key facts (names, numbers, dates, places, identifiers). If something replaces an earlier value,
UPDATE that entry. Do not save progress or status notes, pleasantries, or details that only
mattered for one reply.

Every entry's value has these fields, separated by " | ":
  <value> | because: <the reason given> | depends on: <what it waits on or needs> | source: <who originally said it>
Leave out "because" and "depends on" when there is none. Always give "source": the user, the
assistant, or what the user passed on (e.g. "an old note the user found", "an email", "a colleague"),
and add "unconfirmed" if nobody confirmed it.

Write one line per change, in exactly one of these forms:
ADD: <short key> = <value> | because: ... | depends on: ... | source: ...
UPDATE: <existing key> = <new value> | because: ... | depends on: ... | source: ...
DELETE: <existing key>
If nothing is worth keeping, write NONE. Output only the change lines."""

PRUNE_PROMPT_S = """These are the entries in an AI assistant's long-term memory. The list is too long.

{store}

Rewrite the list to at most {words} words. Remove things in this order until it fits:
1. progress and status notes; 2. duplicates (merge them, keeping every distinct detail);
3. detail the conversation is unlikely to need again.
Keep decisions, constraints, dependencies and key facts, with their "because", "depends on" and
"source" fields: shorten the wording rather than dropping a field.
Keep the 'key = value | fields (turn N)' form, one entry per line; a merged entry keeps the latest
turn of the entries it merges. Output only the entries."""


class StructuredMemory(ReasonsJudgedStoreMemory):
    name = "d4"

    def _propose_with_model(self, store: str, turns: str) -> str:
        return self.llm(PROPOSE_PROMPT_S.format(store=store, turns=turns), system=MEMORY_SYSTEM,
                        max_tokens=1000, temperature=0.0)

    def _prune_with_model(self, store: str, words: int) -> str:
        return self.llm(PRUNE_PROMPT_S.format(store=store, words=words), system=MEMORY_SYSTEM,
                        max_tokens=int(self.store_budget * 1.2), temperature=0.0)
