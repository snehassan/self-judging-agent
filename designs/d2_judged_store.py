"""D2: flat key-value memory with a single-model self-judge.

Recent turns are kept word for word, as in D1. When turns leave the recent window:
  1. Propose: the model proposes changes to a list of "key = value" entries
     (ADD / UPDATE / DELETE), instead of rewriting a summary.
  2. Judge: the same model checks each proposed change and keeps or rejects it,
     e.g. if it isn't supported by the turns or comes from a doubtful source.
Only accepted changes are applied. If the entries outgrow their budget, the model
prunes the least useful ones.

Compared with D1, only two things change: entries instead of a rewritten summary, and
the judge. Budget split, trigger (when turns leave the window) and the categories the
model is asked to keep are the same, so differences come from those two changes.
"""
import re
from typing import Callable

from designs.base import Memory, render_turn

MEMORY_SYSTEM = (
    "You maintain the long-term memory of an AI assistant in a long conversation with a "
    "user. Memory is a list of short entries, each written as 'key = value'."
)

PROPOSE_PROMPT = """Current memory:
{store}

These conversation turns are about to leave the assistant's view:
<turns>
{turns}
</turns>

Propose changes to memory so the assistant keeps what it will need later (key facts,
decisions, constraints, open tasks). Write one line per change, in exactly one of these forms:
ADD: <short key> = <value>
UPDATE: <existing key> = <new value>
DELETE: <existing key>
If something replaces an earlier entry, UPDATE that entry. If nothing is worth keeping,
write NONE. Output only the change lines."""

JUDGE_PROMPT = """You are checking proposed changes to an AI assistant's long-term memory before they are saved.

Current memory:
{store}

Conversation turns the changes came from:
<turns>
{turns}
</turns>

Proposed changes:
{proposals}

For each proposed change, decide whether to save it. Reject a change if the turns don't
support it, if it is trivial, or if it is unreliable (for example, it contradicts
established memory and comes from a doubtful source). Answer one line per change, in order:
<number>: KEEP
<number>: REJECT - <short reason>"""

PRUNE_PROMPT = """These are the entries in an AI assistant's long-term memory. The list is too long.

{store}

Rewrite the list to at most {words} words: drop the least useful entries and merge
duplicates. Keep the 'key = value' form, one entry per line. Output only the entries."""

OP_LINE = re.compile(r"^\s*(?:[-*\d.)\s]*)?(ADD|UPDATE|DELETE)\s*:\s*(.+?)\s*$", re.IGNORECASE)
VERDICT_LINE = re.compile(r"^\s*(\d+)\s*[:.)-]\s*(KEEP|REJECT)\b\s*[-:]?\s*(.*)$", re.IGNORECASE)
ENTRY_LINE = re.compile(r"^\s*(?:[-*]\s*)?(.+?)\s*=\s*(.+?)\s*$")


def parse_ops(text: str) -> list[tuple[str, str, str]]:
    """'ADD: key = value' lines -> [(op, key, value)]. DELETE has an empty value."""
    ops = []
    for line in text.splitlines():
        m = OP_LINE.match(line)
        if not m:
            continue
        op, rest = m.group(1).upper(), m.group(2)
        if op == "DELETE":
            key, value = rest.split("=", 1)[0].strip(), ""
        elif "=" in rest:
            key, value = (p.strip() for p in rest.split("=", 1))
        else:
            continue
        if key:
            ops.append((op, key, value))
    return ops


def parse_verdicts(text: str, n: int) -> list[tuple[bool, str]]:
    """'1: KEEP' / '2: REJECT - reason' lines -> [(keep, reason)] for changes 1..n.
    A change the judge didn't answer is kept (and marked), so a formatting slip
    doesn't silently empty the memory."""
    found = {}
    for line in text.splitlines():
        m = VERDICT_LINE.match(line)
        if m:
            found[int(m.group(1))] = (m.group(2).upper() == "KEEP", m.group(3).strip())
    return [found.get(i, (True, "no verdict; kept by default")) for i in range(1, n + 1)]


def norm_key(key: str) -> str:
    return re.sub(r"\s+", " ", key.strip().lower())


class JudgedStoreMemory(Memory):
    name = "d2"
    judge_batch = 8  # proposals per judge call; long batches cut verdicts off at max_tokens
    keep_turn_tags = False  # True: a pruned entry's '(turn N)' tag sets its turn (merged/renamed keys)

    def __init__(self, budget_tokens: int, store_share: float = 0.25, fold_share: float = 0.15,
                 propose: Callable[[str, str], str] | None = None,
                 judge: Callable[[str, str, str], str] | None = None,
                 prune: Callable[[str, int], str] | None = None, **kwargs):
        super().__init__(budget_tokens, **kwargs)
        self.store_budget = int(budget_tokens * store_share)
        self.recent_target = budget_tokens - self.store_budget - int(budget_tokens * fold_share)
        self.propose = propose or self._propose_with_model
        self.judge = judge or self._judge_with_model
        self.prune = prune or self._prune_with_model
        self.entries: dict[str, dict] = {}   # norm key -> {"key", "value", "turn"}
        self.recent: list[tuple[dict, str, int]] = []  # (turn, text, tokens)
        self.recent_tokens = 0
        self.log: list[dict] = []           # every judged proposal, for analysis / fine-tuning
        self.prune_log: list[dict] = []     # every pruning step: before / kept / dropped
        self.compactions = 0

    # ---- interface ----

    def write(self, turn: dict) -> None:
        text = render_turn(turn)
        n = self.count(text)
        self.recent.append((turn, text, n))
        self.recent_tokens += n
        if self._total() > self.budget:
            self.compact()

    def compact(self) -> None:
        leaving = []
        while self.recent and self.recent_tokens > self.recent_target:
            turn, _, n = self.recent.pop(0)
            self.recent_tokens -= n
            leaving.append(turn)
        if not leaving:
            return
        self.compactions += 1
        turns_text = "\n\n".join(f"[turn {t['turn']}] {render_turn(t)}" for t in leaving)
        store_text = self.render_store()
        ops = parse_ops(self.propose(store_text, turns_text))
        verdicts = []
        for start in range(0, len(ops), self.judge_batch):
            chunk = ops[start:start + self.judge_batch]
            proposals = "\n".join(f"{i}. {op}: {k}" + (f" = {v}" if v else "") for i, (op, k, v) in enumerate(chunk, 1))
            verdicts += parse_verdicts(self.judge(store_text, turns_text, proposals), len(chunk))
        if ops:
            for (op, key, value), (keep, reason) in zip(ops, verdicts):
                self.log.append({"turns": [t["turn"] for t in leaving], "op": op, "key": key,
                                 "value": value, "keep": keep, "reason": reason})
                if keep:
                    self._apply(op, key, value, self._source_turn(value, leaving))
        self._fit_store()

    def retrieve(self, probe: str) -> str:
        recent = "\n\n".join(text for _, text, _ in self.recent)
        if not self.entries:
            return recent
        return (f"Memory of the earlier conversation (key = value, with the turn it came from):\n"
                f"{self.render_store()}\n\nRecent conversation:\n{recent}")

    def cost(self) -> dict:
        kept = sum(r["keep"] for r in self.log)
        return {**super().cost(), "compactions": self.compactions, "proposed": len(self.log),
                "kept": kept, "rejected": len(self.log) - kept, "entries": len(self.entries)}

    # ---- store ----

    def render_store(self) -> str:
        if not self.entries:
            return "(empty)"
        return "\n".join(f"- {e['key']} = {e['value']} (turn {e['turn']})" for e in self.entries.values())

    @staticmethod
    def _source_turn(value: str, leaving: list[dict]) -> int:
        """The latest leaving turn whose text contains the value; else the batch's last turn
        (when the model reworded it)."""
        v = value.lower().strip()
        if v:
            for t in reversed(leaving):
                if v in render_turn(t).lower():
                    return t["turn"]
        return leaving[-1]["turn"]

    def _apply(self, op: str, key: str, value: str, turn: int) -> None:
        k = norm_key(key)
        if op == "DELETE":
            self.entries.pop(k, None)
        else:  # ADD, or UPDATE (an UPDATE of an unknown key is treated as ADD)
            self.entries[k] = {"key": key.strip(), "value": value, "turn": turn}

    def _store_tokens(self) -> int:
        return self.count(self.render_store()) if self.entries else 0

    def _total(self) -> int:
        return self.recent_tokens + self._store_tokens() + 30  # headers

    def _fit_store(self) -> None:
        """Keep the entries within their budget: one pruning call, then drop oldest."""
        if self._store_tokens() <= self.store_budget:
            return
        words = max(40, int(self.store_budget * 0.6))
        pruned = {}
        for line in self.prune(self.render_store(), words).splitlines():
            m = ENTRY_LINE.match(line)
            if m:
                key = m.group(1).strip()
                # Strip every '(turn N)' tag (the pruner sometimes repeats them), keep the latest.
                tags = [int(t) for t in re.findall(r"\(turn (\d+)\)", m.group(2))]
                value = re.sub(r"\s*\(turn \d+\)", "", m.group(2)).strip()
                old = self.entries.get(norm_key(key))
                turn = old["turn"] if old else 0
                if self.keep_turn_tags and tags:
                    turn = max(tags)
                pruned[norm_key(key)] = {"key": key, "value": value, "turn": turn}
        before = {k: dict(e) for k, e in self.entries.items()}
        parsed = bool(pruned)  # record now: the fallback below deletes from this same dict
        if pruned:
            self.entries = pruned
        after_model = {k: dict(e) for k, e in self.entries.items()}  # snapshot: the fallback deletes from it
        fallback = []
        while self.entries and self._store_tokens() > self.store_budget:
            oldest = min(self.entries, key=lambda k: self.entries[k]["turn"])
            fallback.append(dict(self.entries[oldest]))
            del self.entries[oldest]
        # What the pruning step removed and how: the training data for a learned deleter.
        self.prune_log.append({
            "compaction": self.compactions,
            "before": list(before.values()),
            "kept": list(self.entries.values()),
            "dropped_by_model": [e for k, e in before.items() if k not in after_model],
            "new_by_model": [e for k, e in after_model.items() if k not in before] if parsed else [],
            "dropped_oldest_fallback": fallback,
            "model_output_parsed": parsed})

    # ---- model calls ----

    def _propose_with_model(self, store: str, turns: str) -> str:
        return self.llm(PROPOSE_PROMPT.format(store=store, turns=turns), system=MEMORY_SYSTEM,
                        max_tokens=600, temperature=0.0)

    def _judge_with_model(self, store: str, turns: str, proposals: str) -> str:
        return self.llm(JUDGE_PROMPT.format(store=store, turns=turns, proposals=proposals),
                        system=MEMORY_SYSTEM, max_tokens=500, temperature=0.0)

    def _prune_with_model(self, store: str, words: int) -> str:
        return self.llm(PRUNE_PROMPT.format(store=store, words=words), system=MEMORY_SYSTEM,
                        max_tokens=int(self.store_budget * 1.2), temperature=0.0)
