from designs import DESIGNS
from designs.d2_judged_store import parse_ops
from designs.d4_structured import PROPOSE_PROMPT_S, PRUNE_PROMPT_S, StructuredMemory


def test_fields_survive_parsing_and_storage():
    line = "ADD: venue = Jaipur | because: Goa resort booked for a wedding | source: user"
    ops = parse_ops(line)
    assert ops == [("ADD", "venue", "Jaipur | because: Goa resort booked for a wedding | source: user")]
    m = StructuredMemory(1000, propose=lambda s, t: line, judge=lambda s, t, p: "1: KEEP",
                         prune=lambda s, w: s, count=lambda t: len(t.split()))
    m.recent = [({"turn": 17, "user": "Goa resort booked for a wedding, so Jaipur", "assistant": "ok"}, "x", 1000)]
    m.recent_tokens = 1000
    m.compact()
    assert "venue = Jaipur | because: Goa resort booked for a wedding | source: user (turn 17)" in m.render_store()


def test_prompts():
    PROPOSE_PROMPT_S.format(store="s", turns="t")
    PRUNE_PROMPT_S.format(store="s", words=10)
    assert "source:" in PROPOSE_PROMPT_S and "unconfirmed" in PROPOSE_PROMPT_S


def test_registered():
    assert DESIGNS["d4"] is StructuredMemory
