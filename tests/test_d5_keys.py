import designs.embed as embed
from designs import DESIGNS
from designs.d5_keys import rank_turns, split_questions


def words(t):
    return len(t.split())


def turn(n, text=""):
    return {"turn": n, "user": f"{text} " + " ".join([f"u{n}"] * 5), "assistant": " ".join([f"a{n}"] * 5)}


def build(name, reply, monkeypatch):
    monkeypatch.setattr(embed, "_embed_remote", lambda ts: [[1.0, 0.0] for _ in ts])
    monkeypatch.setattr(embed, "_cache", {})
    m = DESIGNS[name](200, count=words)
    m.llm = lambda prompt, **kw: reply(prompt)
    for n in range(1, 40):
        m.write(turn(n, "server port 8742" if n == 9 else ""))
    return m


def test_question_key_finds_raw_turn(monkeypatch):
    m = build("d5ameq", lambda p: "Which gate opens onto the rehearsal box?" if "8742" in p else "NONE", monkeypatch)
    assert len(m.keys) == len(m.archive) and m.keys[8]
    out = m.retrieve("rehearsal box gate")
    assert "[turn 9]" in out and "8742" in out
    assert "rehearsal" not in out            # keys are never shown to the answering model
    assert words(out) <= 200


def test_note_keys_and_one_turn_per_call(monkeypatch):
    seen = []
    m = build("d5amen", lambda p: seen.append(p) or "ADD: staging_port = 8742", monkeypatch)
    writes = [p for p in seen if "Propose changes" in p]
    assert len(writes) == len(m.archive) and all(p.count("[turn ") == 1 for p in writes)
    assert m.keys[0] == ["staging port = 8742"]


def test_cache_counts_cost(monkeypatch, tmp_path):
    monkeypatch.setenv("KEYS_CACHE", str(tmp_path))
    build("d5ameq", lambda p: "Where is it?", monkeypatch)
    m = build("d5ameq", lambda p: 1 / 0, monkeypatch)
    assert m.llm_calls == len(m.archive) and m.keys[0] == ["Where is it?"]


def test_rank_turns_takes_best_entry_and_split():
    assert rank_turns("violet gate", ["red", "blue"], [[], ["violet gate?", "violet"]]) == [1]
    assert split_questions("1. Where?\n- Who is it?\nnot a question") == ["Where?", "Who is it?"]
