"""The interface every memory design implements.

The harness (bench/evaluate.py) feeds a design every turn of a session in order with
write(), then asks it for context with retrieve() before each probe question. A design
decides what to keep, and may call compact() itself whenever it's over budget.

The budget is the size of the working context a design may hand to the answering model.
Every design gets the same budget, otherwise comparisons aren't fair.

Designs that call a model while writing (summarizers, judges, debaters) should do it
through self.llm(), which counts calls and tokens so the harness can report the cost.
"""
import threading
from typing import Callable

from bench.tokens import count_tokens
from llm import chat


def render_turn(turn: dict) -> str:
    return f"USER: {turn['user']}\nASSISTANT: {turn['assistant']}"


class Memory:
    name = "base"
    uses_budget = True  # False only for reference points that ignore the budget on purpose

    def __init__(self, budget_tokens: int, count: Callable[[str], int] = count_tokens):
        self.budget = budget_tokens
        self.count = count
        self.llm_calls = 0
        self.llm_tokens_in = 0
        self.llm_tokens_out = 0
        self._cost_lock = threading.Lock()  # designs may call several models in parallel

    def llm(self, prompt: str, system: str | None = None, max_tokens: int = 1024, **kwargs) -> str:
        """Call the model and record the cost against this design."""
        out = chat(prompt, system=system, max_tokens=max_tokens, **kwargs)
        n_in = self.count(prompt) + (self.count(system) if system else 0)
        n_out = self.count(out)
        with self._cost_lock:
            self.llm_calls += 1
            self.llm_tokens_in += n_in
            self.llm_tokens_out += n_out
        return out

    def cost(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_tokens_in": self.llm_tokens_in,
                "llm_tokens_out": self.llm_tokens_out}

    def write(self, turn: dict) -> None:
        """Receive the next turn: {"turn", "user", "assistant", ...}."""
        raise NotImplementedError

    def compact(self) -> None:
        """Shrink what's stored to fit the budget. Optional; designs call it themselves."""

    def retrieve(self, probe: str) -> str:
        """Return the context (at most `budget` tokens) given to the model with this probe.
        Must be safe to call from several threads at once (the harness asks probes in parallel)."""
        raise NotImplementedError
