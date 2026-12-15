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
