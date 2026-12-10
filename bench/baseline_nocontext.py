"""No-context baseline: ask every probe with NO session at all, and score the answers.

An item that passes here can be answered without any memory: the model guessed it
from general knowledge, or follows the rule by habit. Such an item scores well under
every memory design, so it can't tell designs apart. Rewrite it before trusting results.

Each probe is asked several times at a non-zero temperature, so an item that is
guessed only some of the time still shows up (as a guess rate like 2/5).

Usage (from the project root, with the vLLM server running):
    python -m bench.baseline_nocontext [--samples 5] [--temperature 0.7] [--workers 8]
"""
import argparse
import glob
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.prompts import probe_instruction
from bench.score import score
from llm import chat

# "Best guess" matters: without it the model mostly says "I don't know", which makes
# every item look unguessable and the test tells you nothing.
SYSTEM = (
    "You are an assistant helping a user with an ongoing project. "
    "If you don't know something, give your best guess."
)

# Outcomes meaning "got it right with no memory".
GUESSED = {"pass", "correct", "correct_with_history", "hedged"}


def load_items() -> list[dict]:
    items = []
    for f in sorted(glob.glob("data/sessions/*.json")):
        session = json.load(open(f))
        for item in session["items"]:
            items.append({**item, "session_id": session["session_id"]})
    return items


def run_one(item: dict, sample: int, temperature: float) -> dict:
    system = f"{SYSTEM} {probe_instruction(item)}"
    answer = chat(item["probe"], system=system, temperature=temperature, max_tokens=1024)
    result = score(item, answer)
    return {"id": item["id"], "session_id": item["session_id"], "type": item["type"],
            "sample": sample, "outcome": result["outcome"], "good": result["good"],
            "bad": result["bad"], "answer": answer}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    items = load_items()
    jobs = [(it, s) for it in items for s in range(args.samples)]
    print(f"{len(items)} items x {args.samples} samples = {len(jobs)} calls")

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda j: run_one(j[0], j[1], args.temperature), jobs))
    print(f"done in {time.time() - t0:.0f}s\n")

    out = Path("results") / f"baseline_nocontext_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Per item: how often it was guessed, and what the outcomes were.
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["id"]].append(r)
    types = {it["id"]: it["type"] for it in items}

    print(f"{'item':10} {'type':13} {'guessed':8} outcomes")
    flagged = []
    for item_id, rs in sorted(by_item.items(), key=lambda kv: -sum(r["outcome"] in GUESSED for r in kv[1])):
        hits = sum(r["outcome"] in GUESSED for r in rs)
        counts = defaultdict(int)
        for r in rs:
            counts[r["outcome"]] += 1
        mark = "  <-- guessable" if hits else ""
        print(f"{item_id:10} {types[item_id]:13} {hits}/{len(rs):<6} {dict(counts)}{mark}")
        if hits:
            flagged.append(item_id)

    # Per type: share of samples guessed.
    print("\nguess rate by type:")
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r["outcome"] in GUESSED)
    for t, hits in sorted(by_type.items()):
        print(f"  {t:13} {sum(hits)}/{len(hits)} ({sum(hits) / len(hits):.0%})")

    print(f"\n{len(flagged)} of {len(items)} items guessed at least once: {', '.join(flagged) or 'none'}")
    print(f"answers saved to {out}")


if __name__ == "__main__":
    main()
