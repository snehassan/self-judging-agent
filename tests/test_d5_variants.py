from designs import DESIGNS
from designs.d5_variants import ExpandedArchiveMemory, TrainedWriterLayeredMemory


def words(t):
    return len(t.split())


def turn(n, text="", size=5):
    return {"turn": n, "user": f"{text} " + " ".join([f"u{n}"] * size), "assistant": " ".join([f"a{n}"] * size)}


def test_registered():
    for name in ("d5ax", "d5x", "d5r4b", "d5t", "d5amn", "d5a2"):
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


def test_neighbors_follow_top_hits():
    from designs.archive import with_neighbors
    assert with_neighbors([5, 0, 9], 10, top=1) == [5, 4, 6, 0, 9]
    assert with_neighbors([0, 9], 10, top=2) == [0, 1, 9, 8]
    assert with_neighbors([3], 10, top=0) == [3]


def test_neighbor_design_brings_back_the_reason_next_door():
    from designs.d5_variants import NeighborMergedArchiveMemory

    class Fake(NeighborMergedArchiveMemory):
        def llm(self, prompt, **kw):
            return ""

    def build(cls):
        m = cls(200, count=words)
        for n in range(1, 30):
            text = {10: "we dropped the capital city", 11: "because of the wedding that weekend"}.get(n, "")
            m.write(turn(n, text))
        return m

    q = "Why did we drop the capital city?"
    assert "wedding" in build(Fake).retrieve(q)
    plain = build(DESIGNS["d5am"])
    plain.llm = lambda prompt, **kw: ""
    assert "wedding" not in plain.retrieve(q)


def test_two_step_searches_for_what_the_first_pass_points_to():
    from designs.d5_variants import TwoStepArchiveMemory

    class Fake(TwoStepArchiveMemory):
        def llm(self, prompt, **kw):
            self.llm_calls += 1
            if "excerpts" in prompt:
                assert "Ravi" in prompt  # the follow-up sees what the first pass found
                return "Ravi, approval, sign-off"
            return "launch"

    m = Fake(200, count=words)
    for n in range(1, 30):
        text = {5: "the launch waits on Ravi", 17: "Ravi gives sign-off after the security audit"}.get(n, "")
        m.write(turn(n, text))
    out = m.retrieve("What is holding up the release?")
    assert "security audit" in out and m.cost()["llm_calls"] == 2


def test_two_step_skips_the_second_call_when_nothing_found():
    from designs.d5_variants import TwoStepArchiveMemory

    class Fake(TwoStepArchiveMemory):
        def llm(self, prompt, **kw):
            self.llm_calls += 1
            return ""

    m = Fake(100, count=words)
    fill(m)
    m.retrieve("zzz qqq")
    assert m.cost()["llm_calls"] == 1
