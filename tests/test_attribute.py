from bench.attribute import presence_terms, stage

FACT = {"id": "x", "type": "fact", "check": {"type": "contains_any", "values": ["8742"]}, "leak_terms": ["8742"]}
CHANGED = {"id": "c", "type": "changed_fact", "check": {"type": "current_value", "accept": ["xlsx"], "stale": ["csv"]},
           "leak_terms": ["xlsx", "csv"]}


def row(design, context):
    return {"design": design, "context": context}


def test_presence_terms_use_accept_for_changed_facts():
    assert presence_terms(CHANGED) == ["xlsx"]           # the stale value doesn't count as present


def test_stages():
    log = lambda *entries: {"log": [dict(key=k, value=v, keep=keep) for k, v, keep in entries]}
    assert stage(row("d2", "port = 8742"), FACT, log()) == "answered wrong"
    assert stage(row("d0", "nothing"), FACT, None) == "not kept (window)"
    assert stage(row("d1", "nothing"), FACT, {"log": None}) == "lost in summary"
    assert stage(row("d2", "nothing"), FACT, log(("db", "x.db", True))) == "never proposed"
    assert stage(row("d2", "nothing"), FACT, log(("port", "8742", False))) == "rejected by judge"
    assert stage(row("d2", "nothing"), FACT, log(("port", "8742", True))) == "dropped later"
