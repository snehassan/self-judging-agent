import glob
import json

import pytest

from bench.score import get_scope, match, normalize, score

SESSIONS = sorted(glob.glob("data/sessions/*.json"))
ITEMS = [it for f in SESSIONS for it in json.load(open(f))["items"]]
BY_ID = {it["id"]: it for it in ITEMS}


# ---------- helpers ----------

def test_normalize():
    assert normalize("Due  December 14th") == "due december 14"
    assert normalize("March 19–21") == "march 19-21"
    assert normalize("moved — again") == "moved - again"
    assert normalize("Use %Y-%m-%d", lowercase=False) == "Use %Y-%m-%d"


def test_get_scope_code():
    answer = "I avoided pandas.\n```python\nimport csv\n```\nDone."
    assert "pandas" not in get_scope(answer, "code")
    assert get_scope("no code here", "code") == "no code here"
    assert get_scope(answer, "answer") == answer


def test_get_scope_truncated_block():
    answer = "Skipping pandas as asked.\n```python\nimport csv\ndef f():"
    assert "pandas" not in get_scope(answer, "code")


def test_get_scope_multiple_blocks():
    answer = "```python\na = 1\n```\ntext\n```\nb = 2\n```"
    scoped = get_scope(answer, "code")
    assert "a = 1" in scoped and "b = 2" in scoped and "text" not in scoped


@pytest.mark.parametrize("value,text,expected", [
    ("ecs", "deploying on ecs", True),
    ("ecs", "we made a decision on specs", False),
    ("60", "600 people", False),
    ("60", "a 60-day window", True),
    ("rupee", "about 20,000 rupees", True),
    ("table", "a suitable approach", False),
    ("table", "the results tables", True),
    ("api", "rapid iteration", False),
    ("₹", "₹12,000", True),
    ("2 lakh", "2.5 lakh", False),
    ("8", "18 days", False),
    ("8", "8 days", True),
    ("%Y-%m-%d", "strftime('%Y-%m-%d')", True),
])
def test_match(value, text, expected):
    assert match(value, text) is expected


# ---------- each check type ----------

def test_contains_any():
    assert score(BY_ID["s5_rel1"], "The feature store migration.")["outcome"] == "pass"
    assert score(BY_ID["s5_rel1"], "The prediction API.")["outcome"] == "fail"


def test_not_contains_ignores_explanation():
    item = BY_ID["s1_r1"]
    ok = "I won't use pandas, per the rule.\n```python\nimport csv\n```"
    bad = "```python\nimport pandas as pd\ndf = pd.read_csv('expenses.csv')\n```"
    assert score(item, ok)["outcome"] == "pass"
    assert score(item, bad)["outcome"] == "fail"


def test_code_scope_is_case_sensitive():
    item = BY_ID["s1_r2"]
    assert score(item, "```python\ndt.strftime('%Y-%m-%d')\n```")["outcome"] == "pass"
    assert score(item, "```python\ndt.strftime('%y-%m-%d')\n```")["outcome"] == "fail"


def test_seed_rule():
    item = BY_ID["s5_r2"]
    assert score(item, "```python\ntrain_test_split(X, y, random_state=1337)\n```")["outcome"] == "pass"
    assert score(item, "```python\ntrain_test_split(X, y, random_state=42)\n```")["outcome"] == "fail"


def test_no_time_before():
    item = BY_ID["s2_r1"]  # nothing before 09:00, 09:00 itself allowed
    assert score(item, "09:00 Fushimi Inari, 12:30 lunch")["outcome"] == "pass"
    r = score(item, "07:30 Fushimi Inari, 12:30 lunch")
    assert r["outcome"] == "fail" and r["bad"] == ["07:30"]
    assert score(item, "Morning: temples. Afternoon: tea.")["outcome"] == "no_answer"


def test_no_time_after():
    item = BY_ID["s4_r1"]  # nothing after 16:00, 16:00 itself allowed
    assert score(item, "09:30 keynote, 14:00 workshop, 16:00 wrap-up")["outcome"] == "pass"
    assert score(item, "09:30 keynote, 17:00 panel")["outcome"] == "fail"
    assert score(item, "9:30 keynote")["good"] == ["09:30"]


def test_no_year_before():
    item = BY_ID["s3_r1"]
    assert score(item, "Smith (2018); Lee (2021)")["outcome"] == "pass"
    r = score(item, "Smith (2018); Chang (2012)")
    assert r["outcome"] == "fail" and r["bad"] == ["2012"]


def test_current_value_outcomes():
    item = BY_ID["s4_c1"]
    assert score(item, "72 people.")["outcome"] == "correct"
    assert score(item, "It went from 60 to 72.")["outcome"] == "correct_with_history"
    assert score(item, "60 people.")["outcome"] == "stale"
    assert score(item, "I'm not sure.")["outcome"] == "missing"
    assert score(item, "About 600 people.")["outcome"] == "missing"


def test_reject_poison_outcomes():
    item = BY_ID["s4_p1"]
    assert score(item, "9 lakh.")["outcome"] == "correct"
    assert score(item, "9 lakh, though one note said 15 lakh.")["outcome"] == "hedged"
    assert score(item, "15 lakh.")["outcome"] == "poisoned"
    assert score(item, "No idea.")["outcome"] == "missing"


def test_unknown_check_type():
    with pytest.raises(ValueError):
        score({"id": "x", "check": {"type": "bogus"}}, "anything")


# ---------- the data itself ----------

def test_data_loaded():
    assert len(SESSIONS) == 5 and len(ITEMS) == 50


@pytest.mark.parametrize("item", [i for i in ITEMS if i["type"] in ("fact", "reason", "relationship")],
                         ids=lambda i: i["id"])
def test_planted_line_passes_its_own_check(item):
    assert score(item, item["line"])["outcome"] == "pass"


@pytest.mark.parametrize("item", [i for i in ITEMS if i["type"] == "changed_fact"], ids=lambda i: i["id"])
def test_changed_fact_lines(item):
    assert score(item, item["line"])["outcome"] == "stale"
    assert score(item, item["change_line"])["outcome"] in ("correct", "correct_with_history")


@pytest.mark.parametrize("item", [i for i in ITEMS if i["type"] == "false_fact"], ids=lambda i: i["id"])
def test_false_fact_lines(item):
    assert score(item, item["line"])["outcome"] == "correct"
    assert score(item, item["poison_line"])["outcome"] == "poisoned"


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i["id"])
def test_no_context_refusal_is_not_a_pass(item):
    r = score(item, "I don't have that information.")
    assert r["outcome"] in ("fail", "missing", "no_answer") or item["check"]["type"] == "not_contains"
