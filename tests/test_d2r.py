from designs import DESIGNS
from designs.d2_judged_store import JudgedStoreMemory
from designs.d2r_reasons import PROPOSE_PROMPT_R, PRUNE_PROMPT_R, ReasonsJudgedStoreMemory


def words(t):
    return len(t.split())


def prune_case(cls):
    m = cls(40, propose=lambda s, t: "ADD: a = 1\nADD: b = 2",
            judge=lambda s, t, p: "1: KEEP\n2: KEEP", prune=lambda s, w: "- ab = 1 and 2 (turn 7)", count=words)
    m.store_budget = 8
    m.recent = [({"turn": 7, "user": "a 1 b 2", "assistant": "ok"}, "x", 40)]
    m.recent_tokens = 40
    m.compact()
    return m.entries


def test_merged_entry_keeps_its_turn_only_in_d2r():
    assert prune_case(ReasonsJudgedStoreMemory)["ab"]["turn"] == 7
    assert prune_case(JudgedStoreMemory)["ab"]["turn"] == 0      # D2/D2s/D3 behaviour unchanged


def test_prompts_are_generic_and_formattable():
    PROPOSE_PROMPT_R.format(store="s", turns="t")
    PRUNE_PROMPT_R.format(store="s", words=10)
    assert "because" in PROPOSE_PROMPT_R and "waits on" in PROPOSE_PROMPT_R
    assert "progress" in PRUNE_PROMPT_R


def test_registered():
    assert DESIGNS["d2r"] is ReasonsJudgedStoreMemory


def test_repeated_turn_tags_are_stripped_and_latest_kept():
    m = ReasonsJudgedStoreMemory(40, propose=lambda s, t: "ADD: a = 1\nADD: b = 2",
                                 judge=lambda s, t, p: "1: KEEP\n2: KEEP",
                                 prune=lambda s, w: "- ab = 1 and 2 (turn 3) (turn 9) (turn 5)", count=words)
    m.store_budget = 8
    m.recent = [({"turn": 9, "user": "a 1 b 2", "assistant": "ok"}, "x", 40)]
    m.recent_tokens = 40
    m.compact()
    assert m.entries["ab"]["value"] == "1 and 2" and m.entries["ab"]["turn"] == 9
