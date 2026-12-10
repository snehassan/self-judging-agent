import glob
import json

import pytest

from bench.generate import clean_user_text, find_leaks, phase_for, place_line, planted_by_turn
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
    assert find_leaks("Use port 8742 and pandas.", items, set()) == ["a:8742", "b:pandas"]
    assert find_leaks("Use port 8742.", items, {"a"}) == []
    assert find_leaks("Port 87420.", items, set()) == []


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


def test_clean_user_text():
    assert clean_user_text('User: "Can you help with the API?"') == "Can you help with the API?"
