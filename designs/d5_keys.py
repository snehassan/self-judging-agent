"""d5ame with model-written search keys: one call per archived turn, looking at that turn alone.

The keys are only an index. Each points back to its raw turn, the raw turn is what is shown
to the answering model, and nothing is ever pruned. Each of d5ame's three rankings runs over
the raw turns and all keys together; a turn takes the place of its best-ranked entry.
    d5amen  keys are d2's memory notes ("key = value"), written from one turn
    d5ameq  keys are questions someone might ask later, in other words (as in doc2query)
Keys are cached on disk (KEYS_CACHE), so the two question sets share them. Cached calls still
count in the design's cost.
"""
import hashlib
import json
import os
import re
from pathlib import Path

from designs.archive import interleave, query_text, rank
from designs.base import render_turn
from designs.d2_judged_store import MEMORY_SYSTEM, PROPOSE_PROMPT, parse_ops
from designs.d5_dense import DenseMergedArchiveMemory

QUESTIONS_PROMPT = """Below is one exchange from a long conversation between a user and an assistant.
<turn>
{turn}
</turn>

Much later, the user may need something they said here but will not remember how they put it.
Write up to 6 short questions that this exchange answers. Cover each specific thing the USER
states: facts, names, numbers, dates, choices and their reasons, what depends on what, rules, changes.
Ask in different words from the exchange: use synonyms, describe a thing instead of naming it,
and do not put the answer in the question.

Example
User said: "My dentist appointment with Dr. Osei is on the 4th."
When am I getting my teeth checked?
Who is going to look at my teeth?

Write one question per line and nothing else."""

BULLET = re.compile(r"^\s*(?:[-*]|\d+[.)])\s*")


def split_questions(text: str) -> list[str]:
    lines = [BULLET.sub("", ln).strip() for ln in text.splitlines()]
    return [ln for ln in lines if ln.endswith("?")][:6]


def rank_turns(q, texts: list[str], keys: list[list[str]]) -> list[int]:
    """Turn indexes, best first, when raw turns and keys are ranked as one collection."""
    docs, owner = list(texts), list(range(len(texts)))
    for i, ks in enumerate(keys):
        docs += ks
        owner += [i] * len(ks)
    return list(dict.fromkeys(owner[j] for j in rank(q, docs)))


class KeyedArchiveMemory(DenseMergedArchiveMemory):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.keys: list[list[str]] = []

    def make_keys(self, turn: dict) -> list[str]:
        raise NotImplementedError

    def write(self, turn: dict) -> None:
        super().write(turn)
        for t in self.archive[len(self.keys):]:
            self.keys.append(self.make_keys(t))

    def cached_llm(self, prompt: str, **kwargs) -> str:
        folder = os.environ.get("KEYS_CACHE")
        if not folder:
            return self.llm(prompt, **kwargs)
        h = hashlib.sha256(json.dumps([prompt, sorted(kwargs.items())]).encode()).hexdigest()
        path = Path(folder) / f"{h}.txt"
        if path.exists():
            out = path.read_text()
            self.llm_calls += 1
            self.llm_tokens_in += self.count(prompt) + self.count(kwargs.get("system") or "")
            self.llm_tokens_out += self.count(out)
            return out
        out = self.llm(prompt, **kwargs)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(out)
        return out

    def retrieve(self, probe: str) -> str:
        recent = "\n\n".join(text for _, text, _ in self.recent)
        texts = [f"[turn {t['turn']}] {render_turn(t)}" for t in self.archive]
        queries = [q for q in self.search_query(probe) if query_text(q).strip()]
        chosen, used = [], 0
        for i in interleave([rank_turns(q, texts, self.keys) for q in queries]):
            n = self.count(texts[i])
            if used + n <= self.archive_budget:
                chosen.append(i)
                used += n
        if not chosen:
            return recent
        found = "\n\n".join(texts[i] for i in sorted(chosen))
        return f"{self.archive_header}\n{found}\n\nRecent conversation:\n{recent}"


class NoteKeyedArchiveMemory(KeyedArchiveMemory):
    name = "d5amen"

    def make_keys(self, turn: dict) -> list[str]:
        out = self.cached_llm(PROPOSE_PROMPT.format(store="(empty)", turns=f"[turn {turn['turn']}] {render_turn(turn)}"),
                              system=MEMORY_SYSTEM, max_tokens=600, temperature=0.0)
        return [f"{k} = {v}".replace("_", " ") for op, k, v in parse_ops(out) if op != "DELETE"]


class QuestionKeyedArchiveMemory(KeyedArchiveMemory):
    name = "d5ameq"

    def make_keys(self, turn: dict) -> list[str]:
        return split_questions(self.cached_llm(QUESTIONS_PROMPT.format(turn=render_turn(turn)),
                                               max_tokens=250, temperature=0.0))
