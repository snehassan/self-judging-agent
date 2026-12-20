"""Does an answer-time judge (designs/d6_conflict.py) help? Paired comparison with its base.

For each question answered by both the judged design and its base (same conversation, seed,
item and question set), counts what the judge fixed and what it broke, by item type, and
how often it flagged a conflict. The question that matters: on changed facts the later value
is right, on false notes the earlier one is, so a judge that only learned a recency rule
fixes one type and breaks the other.

    python -m bench.compare_judge results/eval_A.jsonl [results/eval_B.jsonl ...] \\
        --pairs d5amj:d5am d5amjl:d5am fullj:full
"""
import argparse
import json
from collections import defaultdict

from bench.evaluate import RECALLED, WRONG

NO_CONFLICT = "NO CONFLICT"


def load(paths: list[str]) -> dict:
    rows = {}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            rows[(r["design"], r["probes"], r["session_id"], r.get("seed", 0), r["id"])] = r
    return rows


def flagged(r: dict) -> bool:
    v = (r.get("verdict") or "").strip()
    return bool(v) and not v.upper().startswith(NO_CONFLICT)


def compare(rows: dict, judged: str, base: str) -> dict:
    """{(probes, type): counts}; probes 'all' and type 'all' are totals."""
    out = defaultdict(lambda: defaultdict(int))
    for (design, probes, sid, seed, iid), r in rows.items():
        if design != judged:
            continue
        b = rows.get((base, probes, sid, seed, iid))
        if b is None or "error" in (r["outcome"], b["outcome"]):
            continue
        ok_j, ok_b = r["outcome"] in RECALLED, b["outcome"] in RECALLED
        bad_j, bad_b = r["outcome"] in WRONG, b["outcome"] in WRONG
        for key in ((probes, r["type"]), (probes, "all"), ("all", r["type"]), ("all", "all")):
            c = out[key]
            c["n"] += 1
            c["recall_base"] += ok_b
            c["recall_judged"] += ok_j
            c["wrong_base"] += bad_b
            c["wrong_judged"] += bad_j
            c["fixed"] += ok_j and not ok_b
            c["broke"] += ok_b and not ok_j
            c["flagged"] += flagged(r)
    return out


def table(out: dict, judged: str, base: str) -> str:
    lines = [f"{judged} vs {base}",
             f"{'questions':12} {'type':14} {'n':>4} {'recall':>13} {'stale/poisoned':>15} "
             f"{'fixed':>6} {'broke':>6} {'flagged':>8}"]
    for (probes, typ) in sorted(out, key=lambda k: (k[0] == "all", k[0], k[1] == "all", k[1])):
        c = out[(probes, typ)]
        n = c["n"]
        pct = lambda x: f"{100 * x / n:3.0f}%"
        lines.append(f"{probes:12} {typ:14} {n:4} {pct(c['recall_base']):>6}→{pct(c['recall_judged']):>5} "
                     f"{pct(c['wrong_base']):>7}→{pct(c['wrong_judged']):>5} "
                     f"{c['fixed']:6} {c['broke']:6} {pct(c['flagged']):>8}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+")
    ap.add_argument("--pairs", nargs="+", default=["d5amj:d5am", "d5amjl:d5am", "fullj:full"],
                    help="judged:base")
    args = ap.parse_args()
    rows = load(args.evals)
    for pair in args.pairs:
        judged, base = pair.split(":")
        out = compare(rows, judged, base)
        if out:
            print(table(out, judged, base), end="\n\n")


if __name__ == "__main__":
    main()
