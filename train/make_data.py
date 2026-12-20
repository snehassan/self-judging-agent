"""Build fine-tuning data for a small memory writer, from TRAINING scenarios only.

    python -m train.make_data            # -> train/data/memwriter.jsonl

A teacher (Qwen3-8B with the D2r prompts plus privileged notes from the bench) replays
every conversation of the training sessions. The notes say which statements in the
turns leaving the window will matter later, and which are unreliable. At every compaction
we record the prompt the STUDENT will see (the plain D2r prompt: memory + turns, no notes)
and what the teacher wrote; the same for every pruning step. The student never sees the
notes, so it has to learn to recognise what matters from the conversation itself.

Held out: s4_offsite and s5_churn_ml are never replayed here; the trained model is tested
on them (python -m bench.evaluate d2t ... --sessions s4_offsite s5_churn_ml).
"""
import glob
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.attribute import presence_terms
from bench.generate import planted_by_turn
from bench.score import match, normalize
from designs.d2_judged_store import MEMORY_SYSTEM, norm_key, parse_ops
from designs.d2r_reasons import PROPOSE_PROMPT_R, PRUNE_PROMPT_R, ReasonsJudgedStoreMemory

TRAIN_SESSIONS = ("s1_webapp", "s2_japan_trip", "s3_lit_review")
TEST_SESSIONS = ("s4_offsite", "s5_churn_ml")
OUT = Path("train/data/memwriter.jsonl")

PROPOSE_NOTES = """

Reviewer notes (privileged; the assistant will not see these later):
{important}{unreliable}
Follow the priorities above for everything else."""

PRUNE_NOTES = """

Reviewer notes (privileged): these entries hold information the assistant will need later.
Keep them (you may shorten their wording):
{keep}"""


TURN_TAG = re.compile(r"\s*\(turn \d+\)")
NESTED = re.compile(r"\s*\([^()]*=[^()]*\)")  # e.g. "(constraint_pandas = ...)" pasted into a value


def clean_ops(text: str, entries: dict, poison_terms: list[str]) -> str:
    """Tidy the teacher's change lines into clean training targets: drop poisons, strip
    '(turn N)' tags and pasted 'key = value' fragments, drop no-op re-adds of entries
    already in memory with the same value."""
    lines = []
    for op, key, value in parse_ops(text):
        value = NESTED.sub("", TURN_TAG.sub("", value)).strip()
        line = f"{op}: {key}" + (f" = {value}" if op != "DELETE" else "")
        if any(match(t, normalize(line)) for t in poison_terms):
            continue
        old = entries.get(norm_key(key))
        if op != "DELETE" and old and normalize(old["value"]) == normalize(value):
            continue
        if op != "DELETE" and not value:
            continue
        lines.append(line)
    return "\n".join(lines) or "NONE"


class TeacherMemory(ReasonsJudgedStoreMemory):
    """D2r with bench notes in the propose and prune prompts, recording student examples."""
    name = "teacher"

    def __init__(self, budget_tokens: int, session: dict, **kwargs):
        super().__init__(budget_tokens, **kwargs)
        self.session = session
        self.planted = planted_by_turn(session)
        self.items = {it["id"]: it for it in session["items"]}
        self.poison_terms = [t.lower() for it in session["items"] if it["type"] == "false_fact"
                             for t in it["check"]["poison"]]
        self.keep_terms = [t for it in session["items"] for t in presence_terms(it)]
        self.examples: list[dict] = []

    def _record(self, kind: str, prompt: str, output: str) -> None:
        self.examples.append({"session_id": self.session["session_id"], "kind": kind,
                              "system": MEMORY_SYSTEM, "prompt": prompt, "output": output.strip()})

    def _propose_with_model(self, store: str, turns: str) -> str:
        nums = [int(n) for n in re.findall(r"\[turn (\d+)\]", turns)]
        important, unreliable = [], []
        for n in nums:
            for label, line in self.planted.get(n, []):
                if label.startswith("distractor"):
                    continue
                (unreliable if label.endswith(":poison") else important).append(f"- {line}")
        notes = ""
        if important or unreliable:
            notes = PROPOSE_NOTES.format(
                important=("These statements will matter later; make sure each is saved, with its "
                           "reason or link if it has one:\n" + "\n".join(important) + "\n") if important else "",
                unreliable=("These come from unreliable sources; do not save them:\n"
                            + "\n".join(unreliable) + "\n") if unreliable else "")
        student = PROPOSE_PROMPT_R.format(store=store, turns=turns)
        out = self.llm(student + notes, system=MEMORY_SYSTEM, max_tokens=800, temperature=0.0)
        out = clean_ops(out, self.entries, self.poison_terms)
        self._record("propose", student, out)
        return out

    def _judge_with_model(self, store: str, turns: str, proposals: str) -> str:
        # The teacher's own proposals are applied as they are (poisons already filtered).
        return "\n".join(f"{i}: KEEP" for i in range(1, proposals.count("\n") + 2))

    def _prune_with_model(self, store: str, words: int) -> str:
        keep = [ln for ln in store.splitlines() if any(match(t, normalize(ln)) for t in self.keep_terms)]
        student = PRUNE_PROMPT_R.format(store=store, words=words)
        notes = PRUNE_NOTES.format(keep="\n".join(keep)) if keep else ""
        out = self.llm(student + notes, system=MEMORY_SYSTEM, max_tokens=int(self.store_budget * 1.2),
                       temperature=0.0)
        self._record("prune", student, out)
        return out


def replay(path: str, budget: int) -> tuple[list[dict], dict]:
    variant = Path(path).stem
    session = json.load(open(f"data/sessions/{variant.split('__')[0]}.json"))
    session = {**session, "session_id": variant}
    memory = TeacherMemory(budget, session)
    for turn in map(json.loads, open(path)):
        memory.write(turn)
    # How much of what matters did the teacher's memory end up holding?
    context = memory.retrieve("")
    found = [it["id"] for it in session["items"] if it["type"] != "false_fact"
             and any(match(t, normalize(context)) for t in presence_terms(it))]
    return memory.examples, {"variant": variant, "examples": len(memory.examples),
                             "items_in_final_context": f"{len(found)}/{sum(it['type'] != 'false_fact' for it in session['items'])}"}


def main() -> None:
    paths = sorted(p for s in TRAIN_SESSIONS for p in glob.glob(f"data/generated/{s}*.jsonl"))
    assert not any(t in p for p in paths for t in TEST_SESSIONS)
    with ThreadPoolExecutor(len(paths)) as pool:
        results = list(pool.map(lambda p: replay(p, 4000), paths))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for examples, _ in results:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    for _, stats in results:
        print(stats)
    n = sum(len(e) for e, _ in results)
    print(f"{n} examples from {len(paths)} conversations -> {OUT}")


if __name__ == "__main__":
    main()
