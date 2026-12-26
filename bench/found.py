"""Retrieval check without answering: is the turn a question needs in the context?

    python -m bench.found d5ame d5amen d5ameq [--probes reworded] [--out results/found.jsonl]
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from bench.evaluate import build_memory, load_sessions, needed_turn, use_probes
from designs import DESIGNS
from designs.base import render_turn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", nargs="+", choices=sorted(DESIGNS))
    ap.add_argument("--probes", choices=["original", "reworded"], default="reworded")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()
    sessions = use_probes(load_sessions(args.seeds), args.probes)
    for d in args.designs:
        with ThreadPoolExecutor(len(sessions)) as pool:
            mems = list(pool.map(lambda st: build_memory(d, 4000, st[1]), sessions))
        jobs = [(s, it, turns, m) for (s, turns), m in zip(sessions, mems) for it in s["items"]]

        def one(job):
            s, it, turns, m = job
            t = next(x for x in turns if x["turn"] == needed_turn(it))
            return {"design": d, "probes": args.probes, "session_id": s["session_id"], "id": it["id"],
                    "type": it["type"], "found": render_turn(t) in m.retrieve(it["probe"])}
        with ThreadPoolExecutor(16) as pool:
            rows = list(pool.map(one, jobs))
        by = defaultdict(list)
        for r in rows:
            by["all"].append(r["found"])
            by[r["type"]].append(r["found"])
        print(d, args.probes, {k: f"{sum(v)}/{len(v)}" for k, v in by.items()}, flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
