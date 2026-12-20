from bench.evaluate import needed_turn
from designs import DESIGNS
from designs.baselines import FullContext, NoMemory, Truncation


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
    assert set(DESIGNS) >= {"none", "full", "d0", "d1"}


def test_needed_turn_uses_the_update_for_changed_facts():
    assert needed_turn({"turn": 12, "change_turn": 70}) == 70
    assert needed_turn({"turn": 25, "poison_turn": 77}) == 25
    assert needed_turn({"turn": 6}) == 6


# ---------- D1: summary compaction ----------

from designs.d1_summary import SummaryMemory


def fake_summarize(summary: str, turns: str, words: int) -> str:
    # Keeps only the turn labels it sees, so tests can check what was folded.
    labels = [w for w in turns.split() if w[:1] in "ua" and w[1:].isdigit()]
    return (summary + " " + " ".join(sorted(set(labels), key=labels.index))).strip()


def test_d1_folds_old_turns_into_summary_and_keeps_recent():
    m = SummaryMemory(200, summarize=fake_summarize, count=words)
    for n in range(1, 21):
        m.write(turn(n, size=5))  # 12 words per turn
    ctx = m.retrieve("q")
    assert m.compactions > 0
    assert "Summary of the earlier conversation" in ctx
    assert "u20" in ctx                       # most recent turn kept verbatim
    assert "u1" in m.summary                  # oldest turn survives in the summary
    assert words(ctx) <= 200 + 20


def test_d1_no_summary_before_budget_is_reached():
    m = SummaryMemory(1000, summarize=fake_summarize, count=words)
    for n in range(1, 4):
        m.write(turn(n, size=5))
    assert m.compactions == 0 and m.summary == ""
    assert "Summary" not in m.retrieve("q")


def test_d1_enforces_summary_budget():
    def verbose(summary, turns, w):
        return "word " * 500
    m = SummaryMemory(200, summarize=verbose, count=words)
    for n in range(1, 21):
        m.write(turn(n, size=5))
    assert words(m.summary) <= m.summary_budget


def test_d1_compacts_in_batches_not_every_turn():
    m = SummaryMemory(400, summarize=fake_summarize, count=words)
    for n in range(1, 101):
        m.write(turn(n, size=5))
    assert 5 < m.compactions < 60


def test_poison_location():
    from bench.evaluate import poison_location
    item = {"type": "false_fact", "check": {"poison": ["aed"]}}
    assert poison_location(item, "Summary:\n- currency = AED\n\nRecent conversation:\nhi") == "memory"
    assert poison_location(item, "Summary:\n- x\n\nRecent conversation:\nuse AED") == "recent"
    assert poison_location(item, "turn 1: we said AED") == "recent"          # D0 / full: all verbatim
    assert poison_location(item, "nothing here") == "absent"
    assert poison_location({"type": "fact"}, "AED") is None


def test_qwen_ports_round_robin(monkeypatch):
    import importlib

    import llm
    monkeypatch.setenv("QWEN_PORTS", "8000,8004")
    importlib.reload(llm)
    urls = [str(llm._client_for("qwen3-8b").base_url) for _ in range(4)]
    assert [u.split(":")[2].split("/")[0] for u in urls] == ["8000", "8004", "8000", "8004"]
    assert "8001" in str(llm._client_for("llama-3.1-8b").base_url)
    monkeypatch.delenv("QWEN_PORTS")
    importlib.reload(llm)
    assert all("8000" in str(llm._client_for("qwen3-8b").base_url) for _ in range(3))
