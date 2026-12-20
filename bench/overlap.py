"""How much the archive search leans on word overlap between question and source turn.

For every bench item, rank all turns of the conversation with BM25 against the probe and
report where the turn holding the answer lands, once with the original probes and once
with the reworded ones. No model calls.

    python -m bench.overlap [--seeds 0 1 2 3] [--top 5]
"""
import argparse
from statistics import median

from bench.evaluate import load_sessions, needed_turn, use_probes
from designs.archive import bm25_rank, tokenize
from designs.base import render_turn


def answer_rank(probe: str, turns: list[dict], target: int) -> int | None:
    """1-based rank of turn `target` when all turns are searched with `probe`; None if
    the turn shares no word with the probe (search never returns it)."""
    ranked = bm25_rank(probe, [render_turn(t) for t in turns])
    for pos, (_, i) in enumerate(ranked, 1):
        if turns[i]["turn"] == target:
            return pos
    return None


def shared_words(probe: str, line: str) -> int:
    return len(set(tokenize(probe)) & set(tokenize(line)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--top", type=int, default=5, help="report how often the answer turn is in the top N")
    args = ap.parse_args()

    base = load_sessions(args.seeds)
    print(f"{'probes':10} {'items':>6} {'words shared':>13} {'median rank':>12} "
          f"{'top ' + str(args.top):>7} {'not found':>10}")
    for which in ("original", "reworded"):
        ranks, shared = [], []
        for s, turns in use_probes(base, which):
            for it in s["items"]:
                if it["type"] == "rule":       # task probes, not reworded
                    continue
                line = it.get("change_line", it["line"])
                ranks.append(answer_rank(it["probe"], turns, needed_turn(it)))
                shared.append(shared_words(it["probe"], line))
        found = [r for r in ranks if r is not None]
        top = sum(1 for r in found if r <= args.top)
        print(f"{which:10} {len(ranks):>6} {sum(shared) / len(shared):>13.1f} "
              f"{median(found) if found else '-':>12} {top / len(ranks):>7.0%} "
              f"{(len(ranks) - len(found)) / len(ranks):>10.0%}")


if __name__ == "__main__":
    main()
