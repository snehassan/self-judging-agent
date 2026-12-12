from designs import DESIGNS
from designs.d2s_strict_judge import StrictJudgedStoreMemory, parse_strict_verdicts


def test_parse_strict_verdicts():
    text = '''1.
evidence: "the port is 8742"
source: the user directly; reliable
conflict: none
verdict: KEEP - user stated it
**2.**
evidence: NONE
source: a guess; doubtful
conflict: currency = INR
**verdict:** REJECT - unconfirmed old note
'''
    v = parse_strict_verdicts(text, 3)
    assert v[0] == (True, "user stated it")
    assert v[1] == (False, "unconfirmed old note")
    assert v[2][0] is True and "default" in v[2][1]


def test_strict_judge_output_feeds_d2_pipeline():
    raw = '1.\nevidence: "x"\nverdict: KEEP - fine\n2.\nevidence: NONE\nverdict: REJECT - no support\n'

    class Fake(StrictJudgedStoreMemory):
        def llm(self, *a, **k):
            return raw

    m = Fake(1000, propose=lambda s, t: "ADD: a = 1\nADD: b = 2", prune=lambda s, w: s,
             count=lambda t: len(t.split()))
    m.recent = [({"turn": 1, "user": "a 1 b 2", "assistant": "ok"}, "a 1 b 2 ok", 1000)]
    m.recent_tokens = 1000
    m.compact()
    assert [r["keep"] for r in m.log] == [True, False]
    assert "a = 1" in m.render_store() and "b = 2" not in m.render_store()


def test_registered():
    assert DESIGNS["d2s"] is StrictJudgedStoreMemory
