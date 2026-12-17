"""D5a and D5: memory with a searchable archive of raw turns.

D5a (no writer): the recent window plus an archive of every turn that left it, searched with
the question (designs/archive.py). No model calls while writing, so nothing is lost by a
writer that never proposed it. Any memory writer has to beat this.

D5 (layered): D2r's writer and single strict judge, with two layers instead of one flat store,
plus the D5a archive:
  core     decisions, reasons, constraints, dependencies, key facts. Protected: pruned by the
           model only when the core itself outgrows its budget.
  working  current tasks, progress, open questions. Dropped first, oldest first, no model call.
  archive  every raw turn that left the window, searched with the question.
Budget (4,000): core 700, working 300, archive 1,000, the rest for recent turns.
"""
import re

from designs.archive import search_archive
from designs.base import Memory, render_turn
from designs.d2_judged_store import MEMORY_SYSTEM, norm_key
from designs.d2r_reasons import PRUNE_PROMPT_R, ReasonsJudgedStoreMemory


ARCHIVE_HEADER = "Relevant excerpts from earlier in the conversation:"


class ArchiveMemory(Memory):
    name = "d5a"
    archive_header = ARCHIVE_HEADER
    neighbors_of_top = 0  # see archive.search_archive

    def __init__(self, budget_tokens: int, archive_share: float = 0.3, **kwargs):
        super().__init__(budget_tokens, **kwargs)
        self.archive_budget = int(budget_tokens * archive_share)
        self.recent_budget = budget_tokens - self.archive_budget - 40  # headers
        self.recent: list[tuple[dict, str, int]] = []
        self.recent_tokens = 0
        self.archive: list[dict] = []

    def write(self, turn: dict) -> None:
        text = render_turn(turn)
        n = self.count(text)
        self.recent.append((turn, text, n))
        self.recent_tokens += n
        while self.recent and self.recent_tokens > self.recent_budget:
            old, _, k = self.recent.pop(0)
            self.recent_tokens -= k
            self.archive.append(old)

    def search_query(self, probe: str) -> str:
        """The text the archive is searched with. Plain: the question itself."""
        return probe

    def retrieve(self, probe: str) -> str:
        recent = "\n\n".join(text for _, text, _ in self.recent)
        found = search_archive(self.search_query(probe), self.archive, self.archive_budget, self.count,
                               self.neighbors_of_top)
        if not found:
            return recent
        return f"{self.archive_header}\n{found}\n\nRecent conversation:\n{recent}"

    def cost(self) -> dict:
        return {**super().cost(), "archived_turns": len(self.archive)}


PROPOSE_PROMPT_L = """Current memory:
{store}

These conversation turns are about to leave the assistant's view:
<turns>
{turns}
</turns>

Propose changes to memory so the assistant keeps what it will need later. Memory has two layers:
CORE: lasting information. In order of priority:
  1. decisions with their reasons: put the reason in the value, e.g. "use X because Y";
  2. constraints and rules the user set (what must or must not be done);
  3. dependencies and links: what waits on, depends on, or needs approval from what;
  4. key facts: names, numbers, dates, places, identifiers.
WORK: short-lived working notes: the current task, progress, open questions for the next steps.
If something replaces an earlier value, UPDATE that entry with the new value.
Do not save pleasantries or details that only mattered for one reply.

Write one line per change, in exactly one of these forms:
ADD CORE: <short key> = <value>
ADD WORK: <short key> = <value>
UPDATE: <existing key> = <new value>
DELETE: <existing key>
If nothing is worth keeping, write NONE. Output only the change lines."""

LAYER_OP = re.compile(r"^(\s*(?:[-*\d.)\s]*)?)(ADD|UPDATE)\s+(CORE|WORK)\s*:\s*(.+)$", re.IGNORECASE)


def split_layers(text: str) -> tuple[str, dict[str, str]]:
    """'ADD CORE: k = v' -> 'ADD: k = v' plus {norm key: 'core'}; other lines unchanged."""
    lines, layers = [], {}
    for line in text.splitlines():
        m = LAYER_OP.match(line)
        if m:
            rest = m.group(4)
            if "=" in rest:
                layers[norm_key(rest.split("=", 1)[0])] = m.group(3).lower()
            line = f"{m.group(1)}{m.group(2)}: {rest}"
        lines.append(line)
    return "\n".join(lines), layers


class LayeredMemory(ReasonsJudgedStoreMemory):
    name = "d5"
    archive_header = ARCHIVE_HEADER

    def __init__(self, budget_tokens: int, core_share: float = 0.175, work_share: float = 0.075,
                 archive_share: float = 0.25, **kwargs):
        super().__init__(budget_tokens, store_share=core_share + work_share, **kwargs)
        self.core_budget = int(budget_tokens * core_share)
        self.work_budget = int(budget_tokens * work_share)
        self.archive_budget = int(budget_tokens * archive_share)
        self.recent_target -= self.archive_budget
        self.archive: list[dict] = []
        self._layers: dict[str, str] = {}
        raw_propose = self.propose  # the model call, or an injected function in tests

        def propose(store: str, turns: str) -> str:
            # 'ADD CORE: k = v' -> 'ADD: k = v', remembering the layer for _apply.
            out, layers = split_layers(raw_propose(store, turns))
            self._layers.update(layers)
            return out
        self.propose = propose

    # ---- writing ----

    def _propose_with_model(self, store: str, turns: str) -> str:
        return self.llm(PROPOSE_PROMPT_L.format(store=store, turns=turns), system=MEMORY_SYSTEM,
                        max_tokens=800, temperature=0.0)

    def _apply(self, op: str, key: str, value: str, turn: int) -> None:
        k = norm_key(key)
        layer = self._layers.pop(k, None) or self.entries.get(k, {}).get("layer") or "core"
        super()._apply(op, key, value, turn)
        if k in self.entries:
            self.entries[k]["layer"] = layer

    def compact(self) -> None:
        before = [t for t, _, _ in self.recent]
        super().compact()
        still = {t["turn"] for t, _, _ in self.recent}
        self.archive += [t for t in before if t["turn"] not in still]

    # ---- store ----

    def _layer(self, name: str) -> dict:
        return {k: e for k, e in self.entries.items() if e.get("layer", "core") == name}

    @staticmethod
    def _render(entries: dict, tag: str = "") -> str:
        return "\n".join(f"- {tag}{e['key']} = {e['value']} (turn {e['turn']})" for e in entries.values())

    def render_store(self) -> str:
        if not self.entries:
            return "(empty)"
        return "\n".join(x for x in (self._render(self._layer("core")),
                                     self._render(self._layer("work"), "[work] ")) if x)

    def _total(self) -> int:
        return super()._total() + self.archive_budget + 40  # the extra section headers

    def _fit_store(self) -> None:
        # 1. Working notes beyond their budget go first, oldest first, no model call.
        work = self._layer("work")
        while work and self.count(self._render(work)) > self.work_budget:
            oldest = min(work, key=lambda k: work[k]["turn"])
            del work[oldest], self.entries[oldest]
        # 2. Core is pruned by the model only when it outgrows its own budget.
        core = self._layer("core")
        if core and self.count(self._render(core)) > self.core_budget:
            full_budget, self.store_budget = self.store_budget, self.core_budget
            self.entries = core
            super()._fit_store()
            for e in self.entries.values():
                e.setdefault("layer", "core")
            self.store_budget = full_budget
            self.entries.update(work)

    def _prune_with_model(self, store: str, words: int) -> str:
        return self.llm(PRUNE_PROMPT_R.format(store=store, words=words), system=MEMORY_SYSTEM,
                        max_tokens=int(self.core_budget * 1.2), temperature=0.0)

    # ---- reading ----

    def search_query(self, probe: str) -> str:
        return probe

    def retrieve(self, probe: str) -> str:
        recent = "\n\n".join(text for _, text, _ in self.recent)
        parts = []
        core, work = self._layer("core"), self._layer("work")
        if core:
            parts.append("Core memory (decisions, reasons, constraints, key facts):\n" + self._render(core))
        if work:
            parts.append("Working notes:\n" + self._render(work))
        found = search_archive(self.search_query(probe), self.archive, self.archive_budget, self.count)
        if found:
            parts.append(f"{self.archive_header}\n" + found)
        if not parts:
            return recent
        return "\n\n".join(parts) + f"\n\nRecent conversation:\n{recent}"

    def cost(self) -> dict:
        return {**super().cost(), "core": len(self._layer("core")), "work": len(self._layer("work")),
                "archived_turns": len(self.archive)}
