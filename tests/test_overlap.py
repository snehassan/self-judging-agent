import glob
import json

from bench.evaluate import use_probes
from bench.overlap import answer_rank, shared_words


def test_use_probes_swaps_reworded_and_keeps_rules():
    s = {"items": [{"id": "a", "type": "fact", "probe": "old?", "probe_reworded": "new?"},
                   {"id": "r", "type": "rule", "probe": "task"}]}
    assert use_probes([(s, [])], "original")[0][0]["items"][0]["probe"] == "old?"
    items = use_probes([(s, [])], "reworded")[0][0]["items"]
    assert [i["probe"] for i in items] == ["new?", "task"]
    assert s["items"][0]["probe"] == "old?"          # original not mutated


def test_answer_rank():
    turns = [{"turn": 1, "user": "the port is 8742", "assistant": "ok"},
             {"turn": 2, "user": "lunch plans", "assistant": "pizza"}]
    assert answer_rank("which port?", turns, 1) == 1
    assert answer_rank("which port?", turns, 2) is None


def test_every_question_item_is_reworded_with_little_overlap():
    for f in glob.glob("data/sessions/*.json"):
        for it in json.load(open(f))["items"]:
            if it["type"] == "rule":
                continue
            assert it.get("probe_reworded"), it["id"]
            line = it.get("change_line", it["line"])
            # Reworded questions may keep at most one content word of the source line
            # (e.g. a name the question can't be asked without) and share fewer than the original.
            assert shared_words(it["probe_reworded"], line) <= 1, it["id"]
            assert shared_words(it["probe_reworded"], line) <= shared_words(it["probe"], line), it["id"]


def test_unique_stamp_never_reuses_a_name(tmp_path):
    from bench.evaluate import unique_stamp
    a, b = unique_stamp(tmp_path), unique_stamp(tmp_path)
    assert a != b and (tmp_path / f"eval_{a}.jsonl").exists() and (tmp_path / f"eval_{b}.jsonl").exists()


def test_external_evidence_rank_and_loaders():
    from bench.overlap_external import evidence_rank, locomo_items, longmemeval_items
    docs = ["we talked about the weather", "my dog is called Biscuit", "lunch was pasta"]
    assert evidence_rank("What is my dog called?", docs, {1}) == 1
    assert evidence_rank("Which pet do I own?", docs, {1}) is None
    loc = [{"conversation": {"session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "hi"},
                                           {"speaker": "B", "dia_id": "D1:2", "text": "my dog is Biscuit"}]},
            "qa": [{"question": "dog name?", "evidence": ["D1:2"], "category": 4},
                   {"question": "no evidence", "evidence": [], "category": 5}]}]
    items = list(locomo_items(loc))
    assert len(items) == 1 and items[0][0] == "category 4" and items[0][3] == {1}
    lme = [{"question_type": "single-session-user", "question": "dog name?",
            "haystack_sessions": [[{"role": "user", "content": "hi"}],
                                  [{"role": "user", "content": "my dog is Biscuit", "has_answer": True}]]},
           {"question_type": "x_abs", "question": "?", "haystack_sessions": [[{"role": "user", "content": "a"}]]}]
    items = list(longmemeval_items(lme))
    assert len(items) == 1 and items[0][3] == {1}
