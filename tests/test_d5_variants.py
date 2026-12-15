from designs import DESIGNS
from designs.d5_variants import ExpandedArchiveMemory, TrainedWriterLayeredMemory


def words(t):
    return len(t.split())


def turn(n, text="", size=5):
    return {"turn": n, "user": f"{text} " + " ".join([f"u{n}"] * size), "assistant": " ".join([f"a{n}"] * size)}


def test_registered():
    for name in ("d5ax", "d5x", "d5r4b", "d5t"):
        assert name in DESIGNS


def fill(m):
    m.write(turn(1, "our staging server listens on 8742"))
    for n in range(2, 30):
        m.write(turn(n))


def test_expansion_finds_turn_the_plain_question_misses():
    class Fake(ExpandedArchiveMemory):
        def llm(self, prompt, **kw):
            assert "pre-production" in prompt
            self.llm_calls += 1
            return "staging, server, port, listens, url"

    q = "If I want to hit the pre-production box, what number goes after the colon?"
    plain = DESIGNS["d5a"](100, count=words)
    fill(plain)
    assert "8742" not in plain.retrieve(q)
    m = Fake(100, count=words)
    fill(m)
    assert "8742" in m.retrieve(q) and m.cost()["llm_calls"] == 1


def test_expansion_failure_falls_back_to_question():
    class Broken(ExpandedArchiveMemory):
        def llm(self, prompt, **kw):
            raise RuntimeError("server down")

    m = Broken(100, count=words)
    fill(m)
    assert "8742" in m.retrieve("Which port does staging listen on? 8742")


def test_trained_writer_puts_everything_in_core():
    m = TrainedWriterLayeredMemory(4000, count=words)
    assert m.work_budget == 0 and m.core_budget == 1000
    assert m.writer == "qwen3-4b-memwriter"


def test_interleave_keeps_first_ranking_leading():
    from designs.archive import interleave
    assert interleave([[1, 2, 3], [9, 2, 8]]) == [1, 9, 2, 3, 8]
    assert interleave([[], [4]]) == [4] and interleave([]) == []


def test_merged_search_keeps_the_question_top_hit_and_adds_expansion_hits():
    from designs.archive import search_archive
    archive = [turn(1, "the staging port is 8742")] + \
              [turn(n, "server url colon number box notes") for n in range(2, 6)]
    found = search_archive(["staging port", "server url colon number box"], archive, 39, words)
    assert "8742" in found and "[turn 2]" in found       # one of each, budget fits two
    assert search_archive(["staging port", ""], archive, 39, words) == \
        search_archive("staging port", archive, 39, words)  # empty expansion = plain search


def test_cautious_header_replaces_plain_one():
    from designs.d5_variants import CAUTION_HEADER, CautiousMergedArchiveMemory

    class Fake(CautiousMergedArchiveMemory):
        def llm(self, prompt, **kw):
            return "staging, server, port"

    m = Fake(100, count=words)
    fill(m)
    ctx = m.retrieve("What number goes after the colon for pre-production?")
    assert ctx.startswith(CAUTION_HEADER) and "8742" in ctx
