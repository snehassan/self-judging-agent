"""The interface every memory design implements.

The harness (bench/evaluate.py) feeds a design every turn of a session in order with
write(), then asks it for context with retrieve() before each probe question. A design
decides what to keep, and may call compact() itself whenever it's over budget.

The budget is the size of the working context a design may hand to the answering model.
Every design gets the same budget, otherwise comparisons aren't fair.
"""
from typing import Callable

from bench.tokens import count_tokens


def render_turn(turn: dict) -> str:
    return f"USER: {turn['user']}\nASSISTANT: {turn['assistant']}"


class Memory:
    name = "base"
    uses_budget = True  # False only for reference points that ignore the budget on purpose

    def __init__(self, budget_tokens: int, count: Callable[[str], int] = count_tokens):
        self.budget = budget_tokens
        self.count = count

    def write(self, turn: dict) -> None:
        """Receive the next turn: {"turn", "user", "assistant", ...}."""
        raise NotImplementedError

    def compact(self) -> None:
        """Shrink what's stored to fit the budget. Optional; designs call it themselves."""

    def retrieve(self, probe: str) -> str:
        """Return the context (at most `budget` tokens) given to the model with this probe."""
        raise NotImplementedError
