from designs import DESIGNS
from designs.archive import bm25_rank, search_archive
from designs.d5_layered import ArchiveMemory, LayeredMemory, split_layers


def words(t):
    return len(t.split())


def turn(n, text="", size=5):
    return {"turn": n, "user": f"{text} " + " ".join([f"u{n}"] * size), "assistant": " ".join([f"a{n}"] * size)}


def test_bm25_ranks_matching_doc_first_and_skips_unrelated():
    docs = ["we picked jaipur because goa was booked", "the cake is chocolate", "jaipur hotel has a pool"]
    ranked = bm25_rank("Why did we move away from Goa to Jaipur?", docs)
    assert ranked[0][1] == 0 and 1 not in [i for _, i in ranked]


def test_search_archive_respects_budget_and_turn_order():
    archive = [turn(1, "currency is INR"), turn(2, "lunch"), turn(3, "currency note AED")]
    out = search_archive("What currency?", archive, budget=40, count=words)
    assert "[turn 1]" in out and "[turn 3]" in out and "[turn 2]" not in out
    assert out.index("[turn 1]") < out.index("[turn 3]")
    assert search_archive("What currency?", archive, budget=5, count=words) == ""


def test_d5a_archives_old_turns_and_retrieves_by_question():
    m = ArchiveMemory(100, count=words)
    m.write(turn(1, "the port is 8742"))
    for n in range(2, 30):
        m.write(turn(n))
    ctx = m.retrieve("Which port does the server use?")
    assert "8742" in ctx and "Recent conversation:" in ctx
    assert words(ctx) <= 100 and m.cost()["llm_calls"] == 0


def test_split_layers():
    text, layers = split_layers("ADD CORE: venue = Jaipur because Goa booked\n- ADD WORK: draft = v2\nUPDATE: x = 1")
    assert text.splitlines() == ["ADD: venue = Jaipur because Goa booked", "- ADD: draft = v2", "UPDATE: x = 1"]
    assert layers == {"venue": "core", "draft": "work"}


def test_d5_drops_work_before_core_and_archives_leaving_turns():
    class Fake(LayeredMemory):
        def llm(self, prompt, **kw):
            raise AssertionError("no model call expected")

    proposals = iter(["ADD CORE: venue = Jaipur\nADD WORK: step = 1"] +
                     [f"ADD WORK: step{i} = progress note number {i}" for i in range(50)])
    m = Fake(400, propose=lambda s, t: next(proposals),
             judge=lambda s, t, p: "\n".join(f"{i}: KEEP" for i in range(1, p.count("\n") + 2)),
             prune=lambda s, w: s, count=words)
    for n in range(1, 60):
        m.write(turn(n))
    assert "venue" in m.entries and m.entries["venue"]["layer"] == "core"
    assert m.count(m._render(m._layer("work"))) <= m.work_budget
    assert m.archive and m.archive[0]["turn"] == 1
    ctx = m.retrieve("Where is the venue?")
    assert "Core memory" in ctx and "venue = Jaipur" in ctx and "Recent conversation:" in ctx


def test_registered():
    assert DESIGNS["d5a"] is ArchiveMemory and DESIGNS["d5"] is LayeredMemory
