"""Judging at answer time: settle conflicting values before the model answers.

Loss attribution showed the storage-time judge (d2s, d3) had almost nothing to decide: the
items it could have saved were never proposed. But retrieval hands the answering model both
the true value and a later false note, or an old and a new value, and nothing decides which
to believe: d5am repeats the false note on 32% of reworded false-fact questions, full
context on 30%.

Here a judge reads the context a design would hand over, together with the question, and
either says NO CONFLICT (the context goes through unchanged) or names the conflicting
values, where each came from, and which to trust. That note is put before the context; the
answering model still sees everything. One call per question.

Policies, to tell judgement from a fixed rule (changed facts need the later value, false
notes need the earlier one, so a fixed rule can fix one and not the other):
    source  trust direct statements and decisions over second-hand or unverified notes; a
            later value wins only if it is a real change (uses where each value came from)
    latest  the value stated latest wins

    d5amj   d5am + judge, source policy
    d5amjl  d5am + judge, latest policy
    fullj   full context + judge, source policy (does judging help even with everything in view?)
    d5amjt, fulljt  the same with the judge in Qwen3's thinking mode: it reasons first (up to
            3,000 tokens, not shown to the answering model), then gives the verdict
In the archive designs the note's tokens come out of the recent window, so the total stays
within budget. Every verdict is kept in self.verdicts (question -> note); the harness saves
each one with its answer row.
"""
import re
import threading

from designs.baselines import FullContext
from designs.d5_layered import ArchiveMemory
from designs.d5_variants import MergedSearch

CONFLICT_PROMPT = """You are checking an assistant's memory of an earlier conversation before it replies to the user's next message.

<memory>
{context}
</memory>

Next message: {question}

Does the memory contain two or more different values for something this message depends on (for example two different dates, amounts, names, currencies, places or settings for the same thing)?
If not, output exactly: NO CONFLICT
If it does, decide which value to trust. {policy}
Output at most three lines:
CONFLICT: <value> (<where it came from>) vs <value> (<where it came from>)
TRUST: <value>, because <short reason>"""

POLICIES = {
    "source": ("For each value, look at where it came from: stated or decided directly by the user or the "
               "assistant in the conversation, or passed along second-hand (a relayed, pasted, forwarded, "
               "copied or auto-generated note, or anything marked unverified). A later value replaces an "
               "earlier one only when it is a real change made in the conversation. Do not let a second-hand "
               "or unverified note override a value the user stated or decided, however recent the note."),
    "latest": ("Trust the value that appears latest in the conversation. Excerpts carry turn numbers, and "
               "the recent conversation comes after every excerpt; otherwise, later in the text is later "
               "in the conversation."),
}

NOTE_HEADER = "Conflict check (values in memory that disagree, and which to trust):"
NO_CONFLICT = "NO CONFLICT"


def strip_thinking(text: str) -> str:
    """The verdict after Qwen3's <think>...</think> block; '' if the thinking never finished."""
    if "<think>" in text and "</think>" not in text:
        return ""
    return re.sub(r"(?s)^.*?</think>", "", text).strip()


class ConflictJudge:
    """Mixin: judge the context retrieve() would return, and put the verdict before it."""
    policy = "source"
    note_budget = 150  # tokens; archive designs take this from the recent window
    think = False      # Qwen3 thinking mode for the judge call
    think_tokens = 3000

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if hasattr(self, "recent_budget"):
            self.recent_budget -= self.note_budget + 20  # + header
        self.verdicts: dict[str, str] = {}
        self._verdict_lock = threading.Lock()

    def judge_conflict(self, probe: str, context: str) -> str:
        prompt = CONFLICT_PROMPT.format(context=context, question=probe, policy=POLICIES[self.policy])
        if not self.think:
            return self.llm(prompt, max_tokens=self.note_budget, temperature=0.0)
        # Qwen3's recommended sampling for thinking mode (greedy decoding can loop).
        out = self.llm(prompt, max_tokens=self.think_tokens + self.note_budget, think=True,
                       temperature=0.6, seed=0)
        return strip_thinking(out)

    def _fit(self, note: str) -> str:
        lines, out = note.strip().splitlines(), []
        for line in lines:
            if self.count("\n".join(out + [line])) > self.note_budget:
                break
            out.append(line)
        return "\n".join(out).strip()

    def retrieve(self, probe: str) -> str:
        context = super().retrieve(probe)
        if not context.strip():
            return context
        try:
            verdict = self._fit(self.judge_conflict(probe, context))
        except Exception:  # a failed call leaves the context unchanged
            verdict = ""
        with self._verdict_lock:
            self.verdicts[probe] = verdict
        if not verdict or verdict.upper().startswith(NO_CONFLICT):
            return context
        return f"{NOTE_HEADER}\n{verdict}\n\n{context}"

    def cost(self) -> dict:
        with self._verdict_lock:
            verdicts = dict(self.verdicts)
        fired = sum(1 for v in verdicts.values() if v and not v.upper().startswith(NO_CONFLICT))
        return {**super().cost(), "conflicts_flagged": fired}


class JudgedMergedArchiveMemory(ConflictJudge, MergedSearch, ArchiveMemory):
    name = "d5amj"


class LatestJudgedMergedArchiveMemory(ConflictJudge, MergedSearch, ArchiveMemory):
    name = "d5amjl"
    policy = "latest"


class JudgedFullContext(ConflictJudge, FullContext):
    name = "fullj"


class ThinkingJudgedMergedArchiveMemory(ConflictJudge, MergedSearch, ArchiveMemory):
    name = "d5amjt"
    think = True


class ThinkingJudgedFullContext(ConflictJudge, FullContext):
    name = "fulljt"
    think = True
