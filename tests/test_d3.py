from designs import DESIGNS
from designs.d3_debate import JUDGES, DebateJudgedStoreMemory, majority


def strict(*verdicts):
    return "\n".join(f'{i}.\nevidence: "x"\nverdict: {v} - r{i}' for i, v in enumerate(verdicts, 1))


def make(round1: dict, round2: dict):
    """round1/round2: judge -> raw reply. Records every call."""
    calls = []

    class Fake(DebateJudgedStoreMemory):
        def llm(self, prompt, system=None, model=None, **kw):
            calls.append((model, "disagreed" in prompt))
            with self._cost_lock:
                self.llm_calls += 1
            return (round2 if "disagreed" in prompt else round1)[model]

    m = Fake(1000, propose=lambda s, t: "ADD: a = 1\nADD: b = 2\nADD: c = 3", prune=lambda s, w: s,
             count=lambda t: len(t.split()))
    m.recent = [({"turn": 1, "user": "a 1 b 2 c 3", "assistant": "ok"}, "x", 1000)]
    m.recent_tokens = 1000
    return m, calls


def test_majority():
    assert majority([True, True, False]) and not majority([False, False, True])


def test_unanimous_needs_no_debate():
    q, l, g = JUDGES
    m, calls = make({q: strict("KEEP", "REJECT", "KEEP"), l: strict("KEEP", "REJECT", "KEEP"),
                     g: strict("KEEP", "REJECT", "KEEP")}, {})
    m.compact()
    assert [r["keep"] for r in m.log] == [True, False, True]
    assert len(calls) == 3 and not any(d for _, d in calls)
    assert m.cost()["debated"] == 0


def test_disputed_goes_to_round_two_and_majority_decides():
    q, l, g = JUDGES
    # Proposal 2 is disputed (K, R, K). In round 2 Qwen switches to REJECT -> 2 of 3 reject.
    m, calls = make({q: strict("KEEP", "KEEP", "KEEP"), l: strict("KEEP", "REJECT", "KEEP"),
                     g: strict("KEEP", "KEEP", "KEEP")},
                    {q: "1: REJECT - doubtful note", l: "1: REJECT - unverified", g: "1: KEEP - fine"})
    m.compact()
    assert [r["keep"] for r in m.log] == [True, False, True]
    assert sum(d for _, d in calls) == 3          # one debate call per judge
    assert m.cost()["debated"] == 1
    d = m.debate_log[1]
    assert d["proposal"] == "ADD: b = 2" and d["round2"] is not None and d["keep"] is False
    assert "r1 KRK r2 RRK" in m.log[1]["reason"]
    assert "b = 2" not in m.render_store()


def test_missing_round_two_answer_keeps_round_one_vote():
    q, l, g = JUDGES
    m, _ = make({q: strict("KEEP", "REJECT", "KEEP"), l: strict("KEEP", "REJECT", "KEEP"),
                 g: strict("KEEP", "KEEP", "KEEP")},
                {q: "", l: "", g: "1: REJECT - agreed"})
    m.compact()
    assert m.log[1]["keep"] is False and "r2 RRR" in m.log[1]["reason"]


def test_registered():
    assert DESIGNS["d3"] is DebateJudgedStoreMemory


def test_failed_judge_abstains():
    q, l, g = JUDGES

    class Boom(Exception):
        pass

    calls = []

    class Fake(DebateJudgedStoreMemory):
        def llm(self, prompt, system=None, model=None, **kw):
            calls.append(model)
            if model == g:
                raise Boom("prompt too long")
            return {q: strict("KEEP", "REJECT", "KEEP"), l: strict("KEEP", "REJECT", "REJECT")}[model] \
                if "disagreed" not in prompt else {q: "1: REJECT - x", l: "1: REJECT - y"}[model]

    m = Fake(1000, propose=lambda s, t: "ADD: a = 1\nADD: b = 2\nADD: c = 3", prune=lambda s, w: s,
             count=lambda t: len(t.split()))
    m.recent = [({"turn": 1, "user": "x", "assistant": "y"}, "x", 1000)]
    m.recent_tokens = 1000
    m.compact()
    # Gemma abstains: b is rejected 2-0; c is split 1-1 in round 1, both reject in round 2.
    assert [r["keep"] for r in m.log] == [True, False, False]
    assert calls.count(g) == 1                     # not asked again in round 2
    assert m.cost()["failed_judge_calls"] == 1
    assert len(m.debate_log[0]["round1"]) == 2


def test_unreadable_judge_abstains_instead_of_keeping():
    q, l, g = JUDGES
    # Gemma returns blank text (the float16 failure): its votes must not count as KEEP.
    m, _ = make({q: strict("REJECT", "KEEP", "KEEP"), l: strict("REJECT", "KEEP", "KEEP"), g: ""}, {})
    m.compact()
    assert [r["keep"] for r in m.log] == [False, True, True]
    assert m.cost()["no_verdict"][g] == 3 and m.cost()["debated"] == 0
