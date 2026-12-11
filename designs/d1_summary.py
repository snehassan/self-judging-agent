"""D1: summary compaction, no judge.

Recent turns are kept word for word. When the memory is over budget, the oldest recent
turns are folded into a running summary by the model. Retrieval returns the summary
followed by the recent turns.

The summarizer prompt is deliberately generic, like a production chat app's: it does
not know which kinds of information the bench tests, so what it drops is a fair measure
of what plain summarization loses.
"""
from typing import Callable

from designs.base import Memory, render_turn

SUMMARY_SYSTEM = (
    "You maintain the running summary of a long conversation between a user and an AI "
    "assistant, so the assistant can continue the conversation without the full history."
)

SUMMARY_PROMPT = """Current summary of the earlier conversation:
<summary>
{summary}
</summary>

Next part of the conversation, which is about to be removed from the assistant's view:
<turns>
{turns}
</turns>

Write the updated summary: merge the new turns into the current summary. Keep what the
assistant will need later (key facts, decisions, constraints, open tasks); drop small talk.
If something in the new turns replaces an earlier statement, keep the newer one.
Write at most {words} words. Output only the summary text."""


class SummaryMemory(Memory):
    name = "d1"

    def __init__(self, budget_tokens: int, summary_share: float = 0.25, fold_share: float = 0.15,
                 summarize: Callable[[str, str, int], str] | None = None, **kwargs):
        """summary_share: part of the budget reserved for the summary (default 1,000 of 4,000).
        fold_share: extra headroom freed on each compaction, so the model isn't called on
        every turn (default ~600 tokens, i.e. a few turns per summary call)."""
        super().__init__(budget_tokens, **kwargs)
        self.summary_budget = int(budget_tokens * summary_share)
        self.recent_target = budget_tokens - self.summary_budget - int(budget_tokens * fold_share)
        self.summarize = summarize or self._summarize_with_model
        self.summary = ""
        self.recent: list[tuple[str, int]] = []  # (text, tokens)
        self.recent_tokens = 0
        self.compactions = 0

    # ---- interface ----

    def write(self, turn: dict) -> None:
        text = render_turn(turn)
        n = self.count(text)
        self.recent.append((text, n))
        self.recent_tokens += n
        if self._total() > self.budget:
            self.compact()

    def compact(self) -> None:
        folded = []
        while self.recent and self.recent_tokens > self.recent_target:
            text, n = self.recent.pop(0)
            self.recent_tokens -= n
            folded.append(text)
        if folded:
            self.summary = self._fit_summary(self.summarize(self.summary, "\n\n".join(folded), self._words()))
            self.compactions += 1

    def retrieve(self, probe: str) -> str:
        recent = "\n\n".join(text for text, _ in self.recent)
        if not self.summary:
            return recent
        return f"Summary of the earlier conversation:\n{self.summary}\n\nRecent conversation:\n{recent}"

    def cost(self) -> dict:
        return {**super().cost(), "compactions": self.compactions}

    # ---- helpers ----

    def _total(self) -> int:
        return self.recent_tokens + (self.count(self.summary) if self.summary else 0) + 20  # headers

    def _words(self) -> int:
        return max(50, int(self.summary_budget * 0.65))  # ~1.35 tokens per word, with margin

    def _summarize_with_model(self, summary: str, turns: str, words: int) -> str:
        prompt = SUMMARY_PROMPT.format(summary=summary or "(empty: this is the start)", turns=turns, words=words)
        return self.llm(prompt, system=SUMMARY_SYSTEM, max_tokens=int(self.summary_budget * 1.2),
                        temperature=0.0).strip()

    def _fit_summary(self, summary: str) -> str:
        """Enforce the summary budget: ask once for a shorter version, then cut if needed."""
        if self.count(summary) <= self.summary_budget:
            return summary
        summary = self.summarize("", f"(Shorten this summary.)\n{summary}", self._words() // 2)
        while summary and self.count(summary) > self.summary_budget:
            summary = summary[: int(len(summary) * 0.9)]
        return summary
