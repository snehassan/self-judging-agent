from designs.d2_judged_store import JudgedStoreMemory, parse_ops, parse_verdicts


def words(text: str) -> int:
    return len(text.split())


def turn(n: int, text: str = "", size: int = 5) -> dict:
    filler = " ".join([f"u{n}"] * size)
    return {"turn": n, "user": f"{text} {filler}".strip(), "assistant": " ".join([f"a{n}"] * size)}


def test_parse_ops():
    text = """ADD: database path = data/expenses.db
- UPDATE: export format = xlsx
3. DELETE: old deadline
ADD: missing equals sign
NONE"""
    assert parse_ops(text) == [("ADD", "database path", "data/expenses.db"),
                               ("UPDATE", "export format", "xlsx"),
                               ("DELETE", "old deadline", "")]


def test_parse_verdicts_defaults_to_keep_when_missing():
    v = parse_verdicts("1: KEEP\n2: REJECT - doubtful source", 3)
    assert v[0] == (True, "")
    assert v[1] == (False, "doubtful source")
    assert v[2][0] is True and "default" in v[2][1]


def make(budget=120, propose=None, judge=None):
    # Proposes one entry per planted "FACT key=value" seen in the leaving turns.
    def fake_propose(store, turns):
        lines = []
        for part in turns.split("FACT ")[1:]:
            kv = part.split()[0]
            k, v = kv.split("=")
            lines.append(f"ADD: {k} = {v}")
        return "\n".join(lines) or "NONE"

    def keep_all(store, turns, proposals):
        return "\n".join(f"{i}: KEEP" for i in range(1, proposals.count("\n") + 2))

    return JudgedStoreMemory(budget, propose=propose or fake_propose, judge=judge or keep_all,
                             prune=lambda s, w: s, count=words)


def test_d2_stores_facts_from_turns_leaving_the_window():
    m = make()
    m.write(turn(1, "FACT port=8742"))
    for n in range(2, 20):
        m.write(turn(n))
    ctx = m.retrieve("q")
    assert "port = 8742 (turn 1)" in ctx
    assert "u19" in ctx and "u1 " not in ctx
    assert m.cost()["kept"] == 1


def test_d2_judge_rejection_keeps_fact_out_of_memory():
    def reject_all(store, turns, proposals):
        return "\n".join(f"{i}: REJECT - doubtful" for i in range(1, proposals.count("\n") + 2))
    m = make(judge=reject_all)
    m.write(turn(1, "FACT currency=AED"))
    for n in range(2, 20):
        m.write(turn(n))
    assert "AED" not in m.retrieve("q")
    assert m.cost()["rejected"] == 1 and m.log[0]["reason"] == "doubtful"


def test_d2_update_replaces_and_delete_removes():
    m = make()
    m._apply("ADD", "Deadline", "Jan 15", 20)
    m._apply("UPDATE", "deadline", "Feb 2", 88)
    assert len(m.entries) == 1 and m.entries["deadline"]["value"] == "Feb 2"
    m._apply("DELETE", "DEADLINE", "", 90)
    assert m.entries == {}


def test_d2_store_stays_within_budget():
    m = make(budget=200)
    for i in range(60):
        m._apply("ADD", f"key{i}", "some fairly long value here", i)
    m._fit_store()
    assert words(m.render_store()) <= m.store_budget


def test_d2_context_within_budget():
    m = make(budget=150)
    for n in range(1, 60):
        m.write(turn(n, f"FACT k{n}=v{n}" if n % 3 == 0 else ""))
    assert words(m.retrieve("q")) <= 150 + 30


def test_d2_judges_long_batches_in_chunks():
    seen = []

    def judge(store, turns, proposals):
        n = proposals.count("\n") + 1
        seen.append(n)
        return "\n".join(f"{i}: KEEP" for i in range(1, n + 1))

    m = JudgedStoreMemory(1000, propose=lambda s, t: "\n".join(f"ADD: k{i} = {i}" for i in range(10)),
                          judge=judge, prune=lambda s, w: s, count=words)
    m.recent = [({"turn": 1, "user": "x", "assistant": "y"}, "x y", 1000)]
    m.recent_tokens = 1000
    m.compact()
    assert seen == [8, 2] and len(m.entries) == 10 and all("default" not in r["reason"] for r in m.log)


def test_d2_logs_pruning_steps():
    # Prune keeps only the first entry; the rest count as dropped by the model.
    def prune(store, w):
        return store.splitlines()[0]

    m = JudgedStoreMemory(40, propose=lambda s, t: "ADD: a = 1\nADD: b = 2\nADD: c = 3",
                          judge=lambda s, t, p: "1: KEEP\n2: KEEP\n3: KEEP", prune=prune, count=words)
    m.store_budget = 6
    m.recent = [({"turn": 1, "user": "x", "assistant": "y"}, "x y", 40)]
    m.recent_tokens = 40
    m.compact()
    p = m.prune_log[0]
    assert [e["key"] for e in p["before"]] == ["a", "b", "c"]
    assert [e["key"] for e in p["kept"]] == ["a"]
    assert sorted(e["key"] for e in p["dropped_by_model"]) == ["b", "c"]
    assert p["dropped_oldest_fallback"] == [] and p["model_output_parsed"]


def test_prune_log_survives_fallback_deleting_a_new_entry():
    # The pruner renames entries (new keys, turn 0) but stays over budget, so the fallback
    # deletes the new entries: logging must not look them up afterwards.
    m = JudgedStoreMemory(40, propose=lambda s, t: "ADD: a = 1 2 3 4\nADD: b = 5 6 7 8",
                          judge=lambda s, t, p: "1: KEEP\n2: KEEP",
                          prune=lambda s, w: "- x = 1 2 3 4\n- y = 5 6 7 8", count=words)
    m.store_budget = 7
    m.recent = [({"turn": 1, "user": "x", "assistant": "y"}, "x y", 40)]
    m.recent_tokens = 40
    m.compact()
    p = m.prune_log[0]
    assert {e["key"] for e in p["new_by_model"]} == {"x", "y"}
    assert len(p["dropped_oldest_fallback"]) >= 1
