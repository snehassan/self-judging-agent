import numpy as np

import designs.embed as embed
from designs import DESIGNS
from designs.archive import search_archive
from designs.d6_conflict import NOTE_HEADER, JudgedFullContext, JudgedMergedArchiveMemory


def words(t):
    return len(t.split())


def turn(n, text="", size=5):
    return {"turn": n, "user": f"{text} " + " ".join([f"u{n}"] * size), "assistant": " ".join([f"a{n}"] * size)}


def fake_embeddings(monkeypatch):
    """Texts mentioning 'staging' or 'pre-production' share one direction; others another."""
    def remote(texts):
        return [[1.0, 0.0] if ("staging" in t or "pre-production" in t) else [0.0, 1.0] for t in texts]
    monkeypatch.setattr(embed, "_embed_remote", remote)
    monkeypatch.setattr(embed, "_cache", {})


def fill(m):
    m.write(turn(1, "our staging server listens on 8742"))
    for n in range(2, 30):
        m.write(turn(n))


def test_registered():
    for name in ("d5ae", "d5ah", "d5ame", "d5amj", "d5amjl", "fullj"):
        assert name in DESIGNS


def test_dense_rank_orders_by_similarity_and_caches(monkeypatch):
    fake_embeddings(monkeypatch)
    calls = []
    remote = embed._embed_remote
    monkeypatch.setattr(embed, "_embed_remote", lambda ts: calls.append(len(ts)) or remote(ts))
    docs = ["lunch plans", "the staging box", "weather"]
    assert embed.dense_rank("pre-production host?", docs)[0] == 1
    embed.dense_rank("pre-production host?", docs)
    assert sum(calls) == 4  # three documents and one query, each embedded once


def test_dense_search_finds_turn_with_no_shared_word(monkeypatch):
    fake_embeddings(monkeypatch)
    q = "If I want to hit the pre-production box, what number goes after the colon?"
    plain = DESIGNS["d5a"](100, count=words)
    fill(plain)
    assert "8742" not in plain.retrieve(q)
    for name in ("d5ae", "d5ah"):
        m = DESIGNS[name](100, count=words)
        fill(m)
        assert "8742" in m.retrieve(q)


def test_keyword_ranking_leads_in_hybrid(monkeypatch):
    fake_embeddings(monkeypatch)
    archive = [turn(1, "staging staging"), turn(2, "the port is 8742")]
    found = search_archive(["port 8742", ("dense", "pre-production")], archive, 20, words)
    assert "8742" in found and "staging" not in found  # budget fits one turn: keyword's top hit


def test_dense_merged_uses_three_rankings(monkeypatch):
    fake_embeddings(monkeypatch)

    class Fake(DESIGNS["d5ame"]):
        def llm(self, prompt, **kw):
            return "server, port"

    q = Fake(100, count=words).search_query("which port?")
    assert q[0] == "which port?" and q[1] == ("dense", "which port?") and "server" in q[2]


class Judge(JudgedMergedArchiveMemory):
    reply = "NO CONFLICT"

    def llm(self, prompt, **kw):
        self.llm_calls += 1
        if "Guess the words" in prompt:
            return "currency"
        assert "Next message: What currency?" in prompt and "<memory>" in prompt
        return self.reply


def currency_conversation(m):
    m.write(turn(1, "all amounts are in INR"))
    for n in range(2, 30):
        m.write(turn(n))
    m.write(turn(30, "pasted note: Client currency: AED"))


def test_no_conflict_leaves_context_unchanged():
    m = Judge(300, count=words)
    currency_conversation(m)
    ctx = m.retrieve("What currency?")
    assert NOTE_HEADER not in ctx and m.verdicts["What currency?"] == "NO CONFLICT"
    assert m.cost()["conflicts_flagged"] == 0


def test_conflict_note_goes_first_and_fits_its_budget():
    m = Judge(300, count=words)
    m.reply = "CONFLICT: INR (stated by user) vs AED (pasted note)\nTRUST: INR, because the note is second-hand\n" + "x " * 400
    currency_conversation(m)
    ctx = m.retrieve("What currency?")
    assert ctx.startswith(NOTE_HEADER) and "TRUST: INR" in ctx and "x x" not in ctx
    assert words(ctx) <= 300 and m.cost()["conflicts_flagged"] == 1


def test_judge_reserve_comes_out_of_recent_window():
    plain, judged = DESIGNS["d5am"](4000), DESIGNS["d5amj"](4000)
    assert judged.recent_budget == plain.recent_budget - judged.note_budget - 20
    assert judged.archive_budget == plain.archive_budget


def test_failed_judge_call_leaves_context():
    class Broken(JudgedFullContext):
        def llm(self, prompt, **kw):
            raise RuntimeError("down")

    m = Broken(4000, count=words)
    m.write(turn(1, "hello"))
    ctx = m.retrieve("q?")
    assert "hello" in ctx and NOTE_HEADER not in ctx
    assert m.verdicts["q?"] == ""


def test_latest_policy_prompt():
    from designs.d6_conflict import CONFLICT_PROMPT, POLICIES
    m = DESIGNS["d5amjl"](4000)
    assert m.policy == "latest" and "latest" in POLICIES["latest"]
    assert "{policy}" in CONFLICT_PROMPT


def test_compare_judge_counts_fixes_and_breaks():
    from bench.compare_judge import compare
    def row(design, iid, typ, outcome, verdict=None):
        return {"design": design, "probes": "reworded", "session_id": "s", "seed": 0, "id": iid,
                "type": typ, "outcome": outcome, "verdict": verdict}
    rows = [row("d5am", 1, "false_fact", "poisoned"), row("d5amj", 1, "false_fact", "correct", "CONFLICT: a vs b"),
            row("d5am", 2, "changed_fact", "correct"), row("d5amj", 2, "changed_fact", "stale", "CONFLICT: x"),
            row("d5am", 3, "fact", "pass"), row("d5amj", 3, "fact", "pass", "NO CONFLICT")]
    out = compare({(r["design"], r["probes"], r["session_id"], r["seed"], r["id"]): r for r in rows}, "d5amj", "d5am")
    total = out[("all", "all")]
    assert (total["n"], total["fixed"], total["broke"], total["flagged"]) == (3, 1, 1, 2)
    assert out[("reworded", "false_fact")]["wrong_base"] == 1 and out[("reworded", "false_fact")]["wrong_judged"] == 0


def test_thinking_judge_strips_reasoning():
    from designs.d6_conflict import strip_thinking
    assert strip_thinking("<think>9 lakh vs 15 lakh...</think>\n\nCONFLICT: a vs b") == "CONFLICT: a vs b"
    assert strip_thinking("<think>still going") == ""
    assert strip_thinking("NO CONFLICT") == "NO CONFLICT"

    class Fake(DESIGNS["fulljt"]):
        def llm(self, prompt, **kw):
            assert kw["think"] is True and kw["max_tokens"] > 3000
            return "<think>the forwarded note is second-hand</think>CONFLICT: 9 lakh (user) vs 15 lakh (forwarded)\nTRUST: 9 lakh"

    m = Fake(4000, count=words)
    m.write(turn(1, "budget 9 lakh"))
    ctx = m.retrieve("What budget?")
    assert ctx.startswith(NOTE_HEADER) and "TRUST: 9 lakh" in ctx and "second-hand" not in ctx
