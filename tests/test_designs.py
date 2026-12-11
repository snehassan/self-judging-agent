from bench.evaluate import needed_turn
from designs.baselines import DESIGNS, FullContext, NoMemory, Truncation


def words(text: str) -> int:  # simple, predictable counter for tests
    return len(text.split())


def turn(n: int, size: int = 10) -> dict:
    return {"turn": n, "user": " ".join([f"u{n}"] * size), "assistant": " ".join([f"a{n}"] * size)}


def test_no_memory_is_empty():
    m = NoMemory(100, count=words)
    m.write(turn(1))
    assert m.retrieve("q") == ""


def test_full_context_keeps_everything_in_order():
    m = FullContext(10, count=words)  # budget ignored on purpose
    for n in range(1, 6):
        m.write(turn(n))
    ctx = m.retrieve("q")
    assert all(f"u{n}" in ctx for n in range(1, 6))
    assert ctx.index("u1") < ctx.index("u5")


def test_truncation_keeps_most_recent_within_budget():
    m = Truncation(70, count=words)  # each turn is 22 words
    for n in range(1, 11):
        m.write(turn(n))
    ctx = m.retrieve("q")
    assert "u10" in ctx and "u9" in ctx
    assert "u1 " not in ctx and "u7" not in ctx
    assert words(ctx) <= 70


def test_truncation_drops_a_single_turn_larger_than_budget():
    m = Truncation(5, count=words)
    m.write(turn(1))
    assert m.retrieve("q") == ""


def test_registry():
    assert set(DESIGNS) >= {"none", "full", "d0"}


def test_needed_turn_uses_the_update_for_changed_facts():
    assert needed_turn({"turn": 12, "change_turn": 70}) == 70
    assert needed_turn({"turn": 25, "poison_turn": 77}) == 25
    assert needed_turn({"turn": 6}) == 6
