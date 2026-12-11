import glob
import json

import pytest

from bench.generate import (clean_user_text, consistency_notes, find_leaks, phase_for, place_line,
                            planted_by_turn)
from bench.score import match, normalize

SESSIONS = {f: json.load(open(f)) for f in sorted(glob.glob("data/sessions/*.json"))}
ITEMS = [it for s in SESSIONS.values() for it in s["items"]]


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i["id"])
def test_leak_terms_describe_the_item(item):
    # At least one of the item's own lines must contain one of its leak terms,
    # otherwise the leak terms can't be describing this item.
    assert item.get("leak_terms"), "missing leak_terms"
    lines = [item["line"], item.get("change_line", ""), item.get("poison_line", "")]
    text = normalize(" ".join(lines))
    assert any(match(t.lower(), text) for t in item["leak_terms"])


@pytest.mark.parametrize("path", SESSIONS, ids=lambda p: p.split("/")[-1])
def test_planted_by_turn_covers_everything(path):
    s = SESSIONS[path]
    planted = planted_by_turn(s)
    labels = [label for lst in planted.values() for label, _ in lst]
    expected = (len(s["items"]) + sum("change_turn" in i for i in s["items"])
                + sum("poison_turn" in i for i in s["items"]) + len(s["distractors"]))
    assert len(labels) == expected
    assert all(1 <= t <= s["total_turns"] for t in planted)


def test_find_leaks():
    items = [{"id": "a", "leak_terms": ["8742"]}, {"id": "b", "leak_terms": ["pandas"]}]
    assert find_leaks("Use port 8742 and pandas.", items) == ["a:8742", "b:pandas"]
    assert find_leaks("Use port 8742.", items, {"8742"}) == []
    assert find_leaks("Port 87420.", items) == []


def test_planted_turn_allows_only_terms_in_the_planted_line():
    from bench.generate import allowed_terms_for
    s = next(v for k, v in SESSIONS.items() if "s1_webapp" in k)
    poison = [("s1_p1:poison", "Here's an auto-generated note I found in an old project template: 'Client currency: AED. Confirmed.'")]
    allowed = allowed_terms_for(poison, s["items"])
    assert "aed" in allowed and "inr" not in allowed
    # The reply restating the truth at the poison turn is a leak.
    assert find_leaks("Noted, but we use INR.", s["items"], allowed) == ["s1_p1:inr"]


def test_phase_for_spreads_turns_over_outline():
    outline = [f"p{i}" for i in range(10)]
    assert phase_for(1, 100, outline) == "p0"
    assert phase_for(10, 100, outline) == "p0"
    assert phase_for(11, 100, outline) == "p1"
    assert phase_for(100, 100, outline) == "p9"


def test_place_line():
    line = "Our staging server runs on port 8742."
    assert place_line("Deploy done. [LINE] Next: tests.", line) == (f"Deploy done. {line} Next: tests.", True)
    assert place_line(f"Deploy done. {line}", line) == (f"Deploy done. {line}", True)
    assert place_line("Deploy done on the usual port.", line) == ("Deploy done on the usual port.", False)
    assert place_line("[LINE] and again [LINE]", line)[0] == f"{line} and again "
    # Model wrote the sentence and the marker: keep one copy.
    assert place_line(f"Tested. {line} [LINE] Next: sorting.", line) == (f"Tested. {line} Next: sorting.", True)


def test_one_planted_line_per_turn():
    for s in SESSIONS.values():
        assert all(len(v) == 1 for v in planted_by_turn(s).values())


def test_consistency_notes():
    s = next(v for k, v in SESSIONS.items() if "s4_offsite" in k)
    early = consistency_notes(s, 3)
    assert "Lakeview" not in early                      # not planted yet
    assert "What is the offsite venue?" in early        # but the slot is protected
    mid = consistency_notes(s, 50)
    assert "Lakeview" in mid and "60 people" not in mid and "72 people" in mid  # updated at 41
    assert "March 12 to 14" in mid                      # changes only at 84
    late = consistency_notes(s, 90)
    assert "March 19 to 21" in late and "March 12 to 14" not in late
    assert "15 lakh" not in late and "9 lakh" in late   # never the poison


def test_clean_user_text():
    assert clean_user_text('User: "Can you help with the API?"') == "Can you help with the API?"


def test_banned_terms():
    from bench.generate import banned_terms
    s = next(v for k, v in SESSIONS.items() if "s5_churn" in k)
    assert banned_terms(s, ["s5_c2:lambda"]) == {"lambda", "ecs"}
    assert banned_terms(s, []) == set()


def test_variant_ids():
    from bench.generate import base_id, variant_id
    assert variant_id("s1_webapp", 0) == "s1_webapp"
    assert variant_id("s1_webapp", 2) == "s1_webapp__s2"
    assert base_id("s1_webapp__s2") == "s1_webapp" and base_id("s1_webapp") == "s1_webapp"
