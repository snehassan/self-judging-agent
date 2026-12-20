"""Word overlap between questions and their evidence in public memory benchmarks.

The same check as bench/overlap.py, on LoCoMo and LongMemEval: rank every turn of the
conversation with BM25 against the question and report where the evidence turn lands.
If public benchmarks' questions share many words with their evidence, keyword search
looks good on them for the same reason it did on our original questions. No model calls.

    python -m bench.overlap_external --locomo locomo10.json --longmemeval longmemeval_s_cleaned.json

Downloads (not in the repo):
    https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
    https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (longmemeval_s_cleaned.json)

Units differ: our bench ranks turns (a user message plus the reply), LoCoMo ranks single
utterances, LongMemEval ranks single messages. Haystacks differ in size too, so ranks are
also reported as a percentile of the haystack.
"""
import argparse
import json
from collections import defaultdict
from statistics import median

from designs.archive import bm25_rank, tokenize


def evidence_rank(question: str, docs: list[str], evidence: set[int]) -> int | None:
    """1-based rank of the best-ranked evidence document; None if no evidence document
    shares a word with the question (search never returns it)."""
    for pos, (_, i) in enumerate(bm25_rank(question, docs), 1):
        if i in evidence:
            return pos
    return None


def shared_words(question: str, text: str) -> int:
    return len(set(tokenize(question)) & set(tokenize(text)))


def locomo_items(data: list[dict]):
    """(group, question, docs, evidence indices) per LoCoMo question with evidence."""
    for conv in data:
        c = conv["conversation"]
        docs, index = [], {}
        n = 1
        while f"session_{n}" in c:
            for u in c[f"session_{n}"]:
                index[u["dia_id"]] = len(docs)
                docs.append(f"{u['speaker']}: {u['text']}")
            n += 1
        for qa in conv["qa"]:
            ev = {index[e.strip()] for e in qa.get("evidence", []) if e.strip() in index}
            if ev and qa.get("question"):
                yield f"category {qa['category']}", qa["question"], docs, ev


def longmemeval_items(data: list[dict]):
    """(group, question, docs, evidence indices) per LongMemEval question with flagged
    evidence messages (abstention questions have none and are skipped)."""
    for q in data:
        docs, ev = [], set()
        for session in q["haystack_sessions"]:
            for m in session:
                if m.get("has_answer"):
                    ev.add(len(docs))
                docs.append(f"{m['role']}: {m['content']}")
        if ev:
            yield q["question_type"], q["question"], docs, ev


def our_items(which: str):
    """Our bench through the same code: rank turns, evidence = the turn with the answer."""
    from bench.evaluate import load_sessions, needed_turn, use_probes
    from designs.base import render_turn
    for sess, turns in use_probes(load_sessions(), which):
        docs = [render_turn(t) for t in turns]
        for it in sess["items"]:
            if it["type"] == "rule":  # task probes, not questions
                continue
            ev = {i for i, t in enumerate(turns) if t["turn"] == needed_turn(it)}
            yield it["type"], it["probe"], docs, ev


def summarize(rows: list[tuple[int | None, int, int]], top: int) -> dict:
    """rows: (rank or None, haystack size, words shared with the best evidence doc)."""
    found = [(r, n) for r, n, _ in rows if r is not None]
    return {
        "items": len(rows),
        "shared": sum(s for _, _, s in rows) / len(rows),
        "median_rank": median(r for r, _ in found) if found else None,
        "median_pct": median(100 * r / n for r, n in found) if found else None,
        "top": sum(1 for r, _ in found if r <= top) / len(rows),
        "not_found": (len(rows) - len(found)) / len(rows),
        "haystack": median(n for _, n, _ in rows),
    }


def table(name: str, items, top: int) -> None:
    groups = defaultdict(list)
    for group, question, docs, ev in items:
        row = (evidence_rank(question, docs, ev), len(docs),
               max(shared_words(question, docs[i]) for i in ev))
        groups[group].append(row)
        groups["all"].append(row)
    print(f"\n{name}")
    print(f"{'':28} {'items':>6} {'haystack':>9} {'words shared':>13} {'median rank':>12} "
          f"{'(% of haystack)':>16} {'top ' + str(top):>7} {'not found':>10}")
    for g in ["all"] + sorted(k for k in groups if k != "all"):
        s = summarize(groups[g], top)
        rank = "-" if s["median_rank"] is None else f"{s['median_rank']:g}"
        pct = "-" if s["median_pct"] is None else f"{s['median_pct']:.1f}%"
        print(f"{g:28} {s['items']:>6} {s['haystack']:>9g} {s['shared']:>13.1f} {rank:>12} "
              f"{pct:>16} {s['top']:>7.0%} {s['not_found']:>10.0%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--locomo", help="path to locomo10.json")
    ap.add_argument("--longmemeval", help="path to longmemeval_s_cleaned.json (or _oracle / _m)")
    ap.add_argument("--ours", action="store_true", help="also our bench, original and reworded")
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()
    if args.ours:
        for which in ("original", "reworded"):
            table(f"Our bench, {which} questions (unit: one turn)", our_items(which), args.top)
    if args.locomo:
        table("LoCoMo (unit: one utterance)", locomo_items(json.load(open(args.locomo))), args.top)
    if args.longmemeval:
        table("LongMemEval (unit: one message)", longmemeval_items(json.load(open(args.longmemeval))), args.top)


if __name__ == "__main__":
    main()
