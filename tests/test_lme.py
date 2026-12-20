from bench.lme import max_shared, report, turns_of


def test_turns_of_pairs_messages_and_numbers_turns():
    sessions = [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                 {"role": "user", "content": "bye"}],
                [{"role": "assistant", "content": "welcome back"}, {"role": "user", "content": "thanks"},
                 {"role": "assistant", "content": "sure"}]]
    t = turns_of(sessions)
    assert [(x["user"], x["assistant"]) for x in t] == [("hi", "hello"), ("bye", ""), ("", "welcome back"),
                                                        ("thanks", "sure")]
    assert [x["turn"] for x in t] == [1, 2, 3, 4]


def test_max_shared_counts_content_words_per_evidence_message():
    assert max_shared("What degree did I graduate with?", ["I graduated with a degree in Business",
                                                          "degree"]) == 1
    assert max_shared("Which pet do I own?", ["my dog is Biscuit"]) == 0


def test_report_keeps_only_valid_pairs(capsys):
    rows = []
    for qid, oracle_ok, none_ok in (("a", True, False), ("b", False, False), ("c", True, True)):
        for which in ("original", "reworded"):
            rows += [{"design": "oracle", "question_id": qid, "probes": which, "correct": oracle_ok},
                     {"design": "none", "question_id": qid, "probes": which, "correct": none_ok},
                     {"design": "d5a", "question_id": qid, "probes": which, "correct": which == "original"}]
    report(rows, ["none", "oracle", "d5a"])
    out = capsys.readouterr().out
    assert "1 valid" in out
    valid = out.split("valid pairs (n=1)")[1].split("all pairs")[0]
    assert [line.split() for line in valid.splitlines() if line.startswith("d5a")] == [["d5a", "100%", "0%", "-100"]]


def test_reword_one_records_a_failure_when_every_try_changes_the_meaning(monkeypatch):
    import bench.lme as lme
    q = {"question_id": "x", "question_type": "single-session-user", "question": "What breed is my dog?",
         "answer": "beagle", "haystack_sessions": [[{"role": "user", "content": "my dog is a beagle",
                                                     "has_answer": True}]]}
    monkeypatch.setattr(lme, "chat", lambda prompt, **kw: "no" if "Answer yes or no" in prompt
                        else "Which animal companion do I have?")
    r = lme.reword_one(q, tries=2)
    assert r["ok"] is False and r["changed_meaning"] and r["reworded"] == "Which animal companion do I have?"
