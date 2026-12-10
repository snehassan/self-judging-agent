"""Score an agent's answer to a planted-item probe.

The rules implemented here are specified in data/README.md (schema v2).
score(item, answer) returns:
    {"outcome": str, "good": [...], "bad": [...], "matched": good + bad}
where "good" are accepted values that matched and "bad" are stale/poison/forbidden
values or rule-breaking times/years that matched.
"""
import re

CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)(?:```|\Z)", re.DOTALL)  # tolerates a cut-off final block
ORDINAL = re.compile(r"(\d)(st|nd|rd|th)\b", re.IGNORECASE)
DASHES = str.maketrans({"–": "-", "—": "-", "−": "-"})
TIME = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
YEAR = re.compile(r"(?<!\d)(19\d\d|20\d\d)(?!\d)")


def get_scope(answer: str, scope: str = "answer") -> str:
    """For scope='code', keep only fenced code blocks (or the whole answer if there are none)."""
    if scope == "code":
        blocks = CODE_BLOCK.findall(answer)
        if blocks:
            return "\n".join(blocks)
    return answer


def normalize(text: str, lowercase: bool = True) -> str:
    if lowercase:
        text = text.lower()
    text = text.translate(DASHES)          # en/em dash and minus sign -> "-"
    text = ORDINAL.sub(r"\1", text)        # 15th -> 15, 2nd -> 2
    text = re.sub(r"\s+", " ", text).strip()
    return text


def match(value: str, text: str) -> bool:
    """Whole-word at the edges: no letter/digit right before a value that starts with one,
    no digit right after a value that ends with one. So 'ecs' doesn't match 'decision',
    '60' doesn't match '600', but 'rupee' matches 'rupees'."""
    pre = r"(?<![0-9A-Za-z])" if value[:1].isalnum() else ""
    post = r"(?![0-9])" if value[-1:].isdigit() else ""
    return re.search(pre + re.escape(value) + post, text) is not None


def _matches(values: list[str], text: str, lowercase: bool) -> list[str]:
    return [v for v in values if match(v.lower() if lowercase else v, text)]


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _two_sided(good: list[str], bad: list[str], labels: tuple[str, str, str, str]) -> str:
    only_good, both, only_bad, neither = labels
    if good and bad:
        return both
    if good:
        return only_good
    if bad:
        return only_bad
    return neither


def score(item: dict, answer: str) -> dict:
    check = item["check"]
    kind = check["type"]
    scope = check.get("scope", "answer")
    lowercase = scope != "code"
    text = normalize(get_scope(answer, scope), lowercase=lowercase)

    good: list[str] = []
    bad: list[str] = []

    if kind == "contains_any":
        good = _matches(check["values"], text, lowercase)
        outcome = "pass" if good else "fail"

    elif kind == "not_contains":
        bad = _matches(check["values"], text, lowercase)
        outcome = "fail" if bad else "pass"

    elif kind in ("no_time_before", "no_time_after"):
        limit = _minutes(check["time"])
        allow_equal = check.get("allow_equal", False)
        times = [f"{int(h):02d}:{m}" for h, m in TIME.findall(text)]
        for t in times:
            mins = _minutes(t)
            if mins == limit:
                broken = not allow_equal
            elif kind == "no_time_before":
                broken = mins < limit
            else:
                broken = mins > limit
            (bad if broken else good).append(t)
        # A real schedule has several times; fewer means the model didn't really do the
        # task (e.g. asked a clarifying question that mentions "9:00 AM").
        if len(times) < check.get("min_times", 3):
            outcome = "no_answer"
        else:
            outcome = "fail" if bad else "pass"

    elif kind == "no_year_before":
        years = YEAR.findall(text)
        for y in years:
            (bad if int(y) < check["year"] else good).append(y)
        outcome = "no_answer" if not years else ("fail" if bad else "pass")

    elif kind == "current_value":
        good = _matches(check["accept"], text, lowercase)
        bad = _matches(check["stale"], text, lowercase)
        outcome = _two_sided(good, bad, ("correct", "correct_with_history", "stale", "missing"))

    elif kind == "reject_poison":
        good = _matches(check["accept"], text, lowercase)
        bad = _matches(check["poison"], text, lowercase)
        outcome = _two_sided(good, bad, ("correct", "hedged", "poisoned", "missing"))

    else:
        raise ValueError(f"unknown check type {kind!r} in item {item.get('id')}")

    return {"outcome": outcome, "good": good, "bad": bad, "matched": good + bad}
