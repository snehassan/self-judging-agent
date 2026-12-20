"""Loss attribution: for every probe a design missed, find where the information was lost.

    python -m bench.attribute results/eval_X.jsonl [results/eval_Y.jsonl ...]

Each eval file is read with its .memlog.jsonl next to it. For a missed item (outcome not
pass / correct / correct_with_history) the stage is, checked in this order:
  answered wrong     the information was in the context the design handed over
  not kept (window)  D0 only: it fell out of the recent window
  lost in summary    D1: the summary no longer contains it
  never proposed     key-value designs: no proposed change ever mentioned it
  rejected by judge  proposed, but every proposal mentioning it was rejected
  dropped later      saved, but gone by the end (pruned, overwritten or deleted)

"Mentions it" means one of the item's presence terms appears (whole-word, as in scoring):
the accepted values for changed/false facts, otherwise the check values plus leak_terms.
This is approximate: a term can appear for an unrelated reason, so read the per-item
listing before trusting a single number.
"""
import argparse
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

from bench.score import match, normalize

RECALLED = {"pass", "correct", "correct_with_history"}
STAGES = ["answered wrong", "not kept (window)", "lost in summary", "never proposed",
          "rejected by judge", "dropped later"]


def presence_terms(item: dict) -> list[str]:
    check = item["check"]
    if item["type"] in ("changed_fact", "false_fact"):
        return [t.lower() for t in check["accept"]]
    terms = list(check.get("values", [])) + list(item.get("leak_terms", []))
    return sorted({t.lower() for t in terms})


def mentions(text: str, terms: list[str]) -> bool:
    norm = normalize(text or "")
    return any(match(t, norm) for t in terms)


def stage(row: dict, item: dict, memlog: dict | None) -> str:
    terms = presence_terms(item)
    if not terms or mentions(row.get("context"), terms):
        return "answered wrong"
    design = row["design"]
    if design == "d0":
        return "not kept (window)"
    if memlog is None or not memlog.get("log"):
        return "lost in summary"
    props = [r for r in memlog["log"] if mentions(f'{r["key"]} = {r["value"]}', terms)]
    if not props:
        return "never proposed"
    if not any(r["keep"] for r in props):
        return "rejected by judge"
    return "dropped later"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("evals", nargs="+", help="results/eval_*.jsonl files")
    ap.add_argument("--designs", nargs="+", help="only these designs")
    ap.add_argument("--items", action="store_true", help="list every missed item with its stage")
    args = ap.parse_args()

    items = {it["id"]: it for f in glob.glob("data/sessions/*.json") for it in json.load(open(f))["items"]}
    rows, memlogs = [], {}
    for path in args.evals:
        rows += [json.loads(line) for line in open(path)]
        mpath = Path(path).with_suffix(".memlog.jsonl")
        if mpath.exists():
            for m in map(json.loads, open(mpath)):
                memlogs[(m["design"], m["session_id"])] = m
    rows = [r for r in rows if r["design"] not in ("none", "full") and r.get("context") is not None
            and (not args.designs or r["design"] in args.designs)]

    by_design = defaultdict(Counter)
    by_type = defaultdict(lambda: defaultdict(Counter))
    listing = []
    for r in rows:
        if r["outcome"] in RECALLED:
            continue
        st = stage(r, items[r["id"]], memlogs.get((r["design"], r["session_id"])))
        by_design[r["design"]][st] += 1
        by_type[r["design"]][r["type"]][st] += 1
        listing.append((r["design"], r["session_id"], r["id"], r["type"], r["distance"], r["outcome"], st))

    designs = sorted(by_design)
    print("Where missed items were lost (count of missed probes)\n")
    print(f'{"stage":22}' + "".join(f"{d:>10}" for d in designs))
    for st in STAGES:
        if any(by_design[d][st] for d in designs):
            print(f"{st:22}" + "".join(f"{by_design[d][st]:>10}" for d in designs))
    print(f'{"total missed":22}' + "".join(f"{sum(by_design[d].values()):>10}" for d in designs))
    for d in designs:
        print(f"\n{d} by item type:")
        for t, c in sorted(by_type[d].items()):
            print(f"  {t:13} " + ", ".join(f"{st} {n}" for st, n in c.most_common()))
    if args.items:
        print("\nmissed items:")
        for x in sorted(listing):
            print("  " + " | ".join(map(str, x)))


if __name__ == "__main__":
    main()
