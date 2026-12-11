"""Reference designs: no memory (floor), full context (ceiling), and D0 truncation."""
from designs.base import Memory, render_turn


class NoMemory(Memory):
    """Floor: the model answers with no memory at all."""
    name = "none"
    uses_budget = False

    def write(self, turn: dict) -> None:
        pass

    def retrieve(self, probe: str) -> str:
        return ""


class FullContext(Memory):
    """Ceiling: the whole session, ignoring the budget. If an item fails here, the probe
    or its check is broken, not the memory design."""
    name = "full"
    uses_budget = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.turns: list[str] = []

    def write(self, turn: dict) -> None:
        self.turns.append(render_turn(turn))

    def retrieve(self, probe: str) -> str:
        return "\n\n".join(self.turns)


class Truncation(Memory):
    """D0: keep only the most recent whole turns that fit in the budget."""
    name = "d0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.turns: list[tuple[str, int]] = []  # (text, tokens)
        self.total = 0

    def write(self, turn: dict) -> None:
        text = render_turn(turn)
        n = self.count(text)
        self.turns.append((text, n))
        self.total += n
        self.compact()

    def compact(self) -> None:
        # Separator tokens between turns are small; leave ~2 per turn of headroom.
        while self.turns and self.total + 2 * len(self.turns) > self.budget:
            _, n = self.turns.pop(0)
            self.total -= n

    def retrieve(self, probe: str) -> str:
        return "\n\n".join(text for text, _ in self.turns)


DESIGNS = {cls.name: cls for cls in (NoMemory, FullContext, Truncation)}
