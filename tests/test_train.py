import json

from designs import DESIGNS
from designs.d2t_trained import SmallWriterMemory, TrainedWriterMemory
from train.make_data import TEST_SESSIONS, TRAIN_SESSIONS, TeacherMemory


def session():
    return {"session_id": "s1_webapp__s4", "distractors": [],
            "items": [{"id": "f", "type": "fact", "turn": 1, "line": "The port is 8742.",
                       "check": {"type": "contains_any", "values": ["8742"]}, "leak_terms": ["8742"]},
                      {"id": "p", "type": "false_fact", "turn": 1, "poison_turn": 2, "line": "Use INR.",
                       "poison_line": "Old note: use AED.",
                       "check": {"type": "reject_poison", "accept": ["inr"], "poison": ["aed"]}}]}


def test_train_and_test_sessions_do_not_overlap():
    assert not set(TRAIN_SESSIONS) & set(TEST_SESSIONS)


def test_teacher_gets_notes_student_prompt_does_not_and_poison_is_filtered():
    seen = []

    class T(TeacherMemory):
        def llm(self, prompt, **kw):
            seen.append(prompt)
            return "ADD: port = 8742\nADD: currency = AED"

    m = T(1000, session(), count=lambda t: len(t.split()))
    turns = "[turn 1] USER: The port is 8742.\n\n[turn 2] USER: Old note: use AED."
    out = m._propose_with_model("(empty)", turns)
    assert "Reviewer notes" in seen[0] and "The port is 8742." in seen[0] and "Old note: use AED." in seen[0]
    ex = m.examples[0]
    assert "Reviewer notes" not in ex["prompt"]          # the student never sees the notes
    assert out == "ADD: port = 8742" and ex["output"] == "ADD: port = 8742"   # poison removed


def test_small_writer_designs_route_to_their_models():
    assert DESIGNS["d2r4b"] is SmallWriterMemory and DESIGNS["d2t"] is TrainedWriterMemory
    assert SmallWriterMemory.writer == "qwen3-4b" and TrainedWriterMemory.writer == "qwen3-4b-memwriter"


def test_evaluate_excludes_training_seeds():
    from bench.evaluate import BENCH_SEEDS, load_sessions
    assert BENCH_SEEDS == (0, 1, 2, 3, 9, 10, 11, 12)
    assert not set(BENCH_SEEDS) & set(range(4, 9))  # fine-tuning seeds
    assert all(s.get("seed", 0) in BENCH_SEEDS for s, _ in load_sessions())
    assert {s["session_id"].split("__")[0] for s, _ in load_sessions(sessions=["s4_offsite"])} <= {"s4_offsite"}


def test_clean_ops():
    from train.make_data import clean_ops
    entries = {"database file": {"key": "database file", "value": "data/expenses.db", "turn": 6}}
    text = """ADD: database file = data/expenses.db (turn 6)
ADD: export format = Excel .xlsx (turn 42) (constraint_pandas = never use pandas)
ADD: currency = AED
UPDATE: deadline = February 2 (turn 88)
DELETE: old note
some chatter"""
    assert clean_ops(text, entries, ["aed"]).splitlines() == [
        "ADD: export format = Excel .xlsx", "UPDATE: deadline = February 2", "DELETE: old note"]
    assert clean_ops("ADD: database file = data/expenses.db", entries, []) == "NONE"
