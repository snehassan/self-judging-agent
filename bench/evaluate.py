"""Evaluate memory designs on the generated sessions.

For each design and session: feed every turn to the design with write(), then ask each
probe with the context the design returns from retrieve(), and score the answer.

Usage (from the project root, with the vLLM server running):
    python -m bench.evaluate none full d0 [--budget 4000] [--workers 8]
Writes results/eval_<stamp>.jsonl (one row per answer) and results/eval_<stamp>.summary.json.
"""
import argparse
import glob
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.prompts import probe_instruction
from bench.score import match, normalize, score
from bench.tokens import count_tokens, tokenizer_name
from designs import DESIGNS
from llm import chat

# Same for every design. The instruction comes after the memory so that all probes of a
# session share one long prefix, which vLLM caches (much faster for full context).
ANSWER_SYSTEM = (
    "You are the assistant in a long-running conversation with the user. You'll be given your "
    "memory of the conversation so far, then the user's next request. Use the memory to respond. "
    "If a question needs information your memory doesn't contain, say you don't know rather than guessing."
)

RECALLED = {"pass", "correct", "correct_with_history"}   # got the needed information right
WRONG = {"stale", "poisoned"}                            # confidently used old or false information
BUCKETS = [(1, 25), (26, 50), (51, 75), (76, 100)]      # turns before the probes


def needed_turn(item: dict) -> int:
    """The turn holding the information a correct answer needs."""
    return item.get("change_turn", item["turn"])


# The bench is seeds 0-3 and 9-12 of every session (9-12 added 2026-12-17 to halve the
# seed-to-seed noise). Seeds 4-8 (e.g. s1_webapp__s5) are extra conversations generated as
# fine-tuning data (train/) and must never be evaluated on.
BENCH_SEEDS = (0, 1, 2, 3, 9, 10, 11, 12)


def load_sessions(seeds: list[int] | None = None,
                  sessions: list[str] | None = None) -> list[tuple[dict, list[dict]]]:
    """The bench conversations: the original of each session plus its seed variants
    (e.g. s1_webapp__s2). Each variant shares the session's items. seeds limits which
    (default BENCH_SEEDS); sessions limits to these session ids (e.g. s4_offsite)."""
    seeds = BENCH_SEEDS if seeds is None else seeds
    out = []
    for f in sorted(glob.glob("data/sessions/*.json")):
        s = json.load(open(f))
        sid = s["session_id"]
        if sessions and sid not in sessions:
            continue
        for g in sorted(glob.glob(f"data/generated/{sid}.jsonl") + glob.glob(f"data/generated/{sid}__s*.jsonl")):
            variant = Path(g).stem
            seed = int(variant.split("__s")[1]) if "__s" in variant else 0
            if seed not in seeds:
                continue
            turns = [json.loads(ln) for ln in open(g)]
            out.append(({**s, "session_id": variant, "seed": seed}, turns))
    return out


def use_probes(sessions, which: str):
    """which='reworded': ask each item's probe_reworded instead of its probe. Reworded
    questions avoid the planted line's words, so keyword search can't lean on word overlap.
    Items without one (rules: their probes are tasks that already share no words) keep theirs."""
    if which == "original":
        return sessions
    return [({**s, "items": [{**it, "probe": it.get("probe_reworded", it["probe"])} for it in s["items"]]}, turns)
            for s, turns in sessions]


def ask(item: dict, context: str) -> str:
    user = (f"<memory>\n{context or '(empty)'}\n</memory>\n\n"
            f"{item['probe']}\n\n({probe_instruction(item)})")
    return chat(user, system=ANSWER_SYSTEM, temperature=0.0, max_tokens=1024)


def build_memory(name: str, budget: int, turns: list[dict]):
    memory = DESIGNS[name](budget)
    for t in turns:
        memory.write(t)
    return memory


def poison_location(item: dict, context: str) -> str | None:
    """For a false_fact: where the poison sits in the context the design handed over:
    'memory' (the compacted part), 'recent' (verbatim recent turns), 'both' or 'absent'.
    Designs that keep a memory section put the verbatim turns after 'Recent conversation:';
    anything without that header counts as recent turns (D0, full context)."""
    if item["type"] != "false_fact":
        return None
    head, sep, recent = (context or "").partition("Recent conversation:")
    memory = head if sep else ""
    recent = recent if sep else head
    hit = lambda text: any(match(v.lower(), normalize(text)) for v in item["check"]["poison"])
    where = [name for name, text in (("memory", memory), ("recent", recent)) if hit(text)]
    return "both" if len(where) == 2 else (where[0] if where else "absent")


def run_design(name: str, budget: int, sessions, workers: int) -> tuple[list[dict], list[dict]]:
    """Returns (answer rows, memory logs). A memory log holds a session's final cost and,
    for judged designs, every proposed change with the judge's verdict."""
    # Sessions are independent, so their memories are built in parallel (designs like
    # D1 call the model while writing). Within a session, turns stay in order.
    with ThreadPoolExecutor(len(sessions)) as pool:
        memories = list(pool.map(lambda st: build_memory(name, budget, st[1]), sessions))
    jobs = [(session, item, memory) for (session, _), memory in zip(sessions, memories)
            for item in session["items"]]

    def one(job):
        session, item, memory = job
        context = memory.retrieve(item["probe"])
        ctx_tokens = count_tokens(context) if context else 0
        row = {"design": name, "budget": budget, "session_id": session["session_id"],
               "probes": session.get("probes", "original"),
               "seed": session.get("seed", 0), "id": item["id"],
               "type": item["type"], "distance": session["total_turns"] - needed_turn(item) + 1,
               "context_tokens": ctx_tokens,
               "over_budget": memory.uses_budget and ctx_tokens > budget,
               "poison_in": poison_location(item, context),
               "session_cost": memory.cost(),
               # Answer-time judges (designs/d6_conflict.py): what the judge said for this question.
               "verdict": getattr(memory, "verdicts", {}).get(item["probe"]),
               # What the design handed the model: lets you read what was kept or lost.
               "context": context if memory.uses_budget else None}
        try:
            answer = ask(item, context)
            result = score(item, answer)
            row.update(outcome=result["outcome"], good=result["good"], bad=result["bad"], answer=answer)
        except Exception as e:  # e.g. context longer than the server allows
            row.update(outcome="error", good=[], bad=[], answer=f"ERROR: {e}")
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, jobs))
    memlogs = [{"design": name, "session_id": s["session_id"], "cost": m.cost(), "log": getattr(m, "log", None),
                "debate": getattr(m, "debate_log", None), "prune": getattr(m, "prune_log", None)}
               for (s, _), m in zip(sessions, memories)]
    return rows, memlogs


def rate(rows: list[dict], ok: set[str]) -> str:
    if not rows:
        return "-"
    hits = sum(r["outcome"] in ok for r in rows)
    return f"{hits / len(rows):4.0%} ({hits}/{len(rows)})"


def summarize(rows: list[dict], designs: list[str]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["design"]].append(r)
    types = sorted({r["type"] for r in rows})
    table = {}

    def line(label, fn):
        table[label] = {d: fn(by[d]) for d in designs}
        print(f"{label:24}" + "".join(f"{table[label][d]:>16}" for d in designs))

    print(f"\n{'':24}" + "".join(f"{d:>16}" for d in designs))
    print("-- recall by type")
    line("all items", lambda rs: rate(rs, RECALLED))

    def spread(rs):
        # Recall per seed (each seed = a different set of conversations), as mean ± sd.
        per = defaultdict(list)
        for r in rs:
            per[r.get("seed", 0)].append(r["outcome"] in RECALLED)
        vals = [sum(v) / len(v) for v in per.values()]
        if len(vals) < 2:
            return "-"
        mean = sum(vals) / len(vals)
        sd = (sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)) ** 0.5
        return f"{mean:.0%} ± {sd:.0%} (n={len(vals)})"
    line("  mean ± sd over seeds", spread)
    for t in types:
        line(f"  {t}", lambda rs, t=t: rate([r for r in rs if r["type"] == t], RECALLED))
    print("-- recall by distance (turns back)")
    for lo, hi in BUCKETS:
        line(f"  {lo}-{hi}", lambda rs, lo=lo, hi=hi: rate([r for r in rs if lo <= r["distance"] <= hi], RECALLED))
    print("-- errors")
    line("wrong (stale/poisoned)", lambda rs: rate([r for r in rs if r["type"] in ("changed_fact", "false_fact")], WRONG))
    line("  stale (changed_fact)", lambda rs: rate([r for r in rs if r["type"] == "changed_fact"], {"stale"}))
    line("  poisoned (false_fact)", lambda rs: rate([r for r in rs if r["type"] == "false_fact"], {"poisoned"}))
    line("  hedged (false_fact)", lambda rs: rate([r for r in rs if r["type"] == "false_fact"], {"hedged"}))
    for where in ("memory", "recent"):  # poisoned rate, by where the poison was in the context
        line(f"  poisoned | poison in {where}", lambda rs, w=where: rate(
            [r for r in rs if r["type"] == "false_fact" and r.get("poison_in") in (w, "both")], {"poisoned"}))
    print("-- cost")
    line("avg context tokens", lambda rs: f"{sum(r['context_tokens'] for r in rs) / max(len(rs), 1):.0f}")

    def per_session(rs, key):
        costs = {r["session_id"]: r["session_cost"].get(key, 0) for r in rs}
        return f"{sum(costs.values()) / max(len(costs), 1):.0f}"
    line("LLM calls / session", lambda rs: per_session(rs, "llm_calls"))
    line("LLM tokens in / session", lambda rs: per_session(rs, "llm_tokens_in"))
    line("over budget / errors", lambda rs: f"{sum(r['over_budget'] for r in rs)} / {sum(r['outcome'] == 'error' for r in rs)}")
    return table


def unique_stamp(out: Path) -> str:
    """A timestamp no other run has claimed. Two runs finishing in the same second used to
    write the same eval_<stamp>.jsonl and the later one overwrote the other's rows; claiming
    the .jsonl name with an exclusive create makes that impossible."""
    base = time.strftime("%Y%m%d_%H%M%S")
    for n in range(100):
        stamp = base if n == 0 else f"{base}_{n}"
        try:
            (out / f"eval_{stamp}.jsonl").open("x").close()
            return stamp
        except FileExistsError:
            continue
    raise RuntimeError(f"no free results name for {base}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", nargs="+", choices=sorted(DESIGNS))
    ap.add_argument("--budget", type=int, default=4000, help="working-context tokens per design")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", help="only these conversation seeds (default: all)")
    ap.add_argument("--sessions", nargs="+", help="only these sessions, e.g. s4_offsite s5_churn_ml (held-out test)")
    ap.add_argument("--include", nargs="+", default=[], metavar="ROWS_JSONL",
                    help="add designs from earlier runs to the table instead of rerunning them")
    ap.add_argument("--probes", choices=["original", "reworded"], default="original",
                    help="reworded: questions that avoid the source line's words (data/README.md)")
    args = ap.parse_args()

    sessions = use_probes(load_sessions(args.seeds, args.sessions), args.probes)
    sessions = [({**s, "probes": args.probes}, t) for s, t in sessions]
    print(f"{len(sessions)} conversations, {sum(len(s['items']) for s, _ in sessions)} {args.probes} probes per design, "
          f"budget {args.budget} tokens, tokenizer {tokenizer_name()}")
    rows, memlogs = [], []
    for d in args.designs:
        t0 = time.time()
        r, m = run_design(d, args.budget, sessions, args.workers)
        rows += r
        memlogs += m
        print(f"  {d}: done in {time.time() - t0:.0f}s")

    # Earlier runs: only designs not run now, and only the same budget and conversations.
    variants = {s["session_id"] for s, _ in sessions}
    order = []
    for f in args.include:
        old = [json.loads(ln) for ln in open(f)]
        old = [r for r in old if r["design"] not in args.designs and r["budget"] == args.budget
               and r["session_id"] in variants and r.get("probes", "original") == args.probes]
        for r in old:
            if r["design"] not in order:
                order.append(r["design"])
        rows += old
        print(f"  included {sorted(set(r['design'] for r in old))} from {f}")
    shown = [d for d in ["none", "d0"] if d in order] + args.designs + \
            [d for d in order if d not in ("none", "d0", "full")] + (["full"] if "full" in order else [])
    shown = list(dict.fromkeys(shown))

    out = Path("results")
    out.mkdir(exist_ok=True)
    stamp = unique_stamp(out)
    with (out / f"eval_{stamp}.jsonl").open("w") as f:
        for r in rows:
            if r["design"] in args.designs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (out / f"eval_{stamp}.memlog.jsonl").open("w") as f:
        for m in memlogs:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    table = summarize(rows, shown)
    json.dump({"designs": shown, "budget": args.budget, "tokenizer": tokenizer_name(),
               "answer_system": ANSWER_SYSTEM, "table": table},
              (out / f"eval_{stamp}.summary.json").open("w"), indent=2)
    print(f"\nrows saved to results/eval_{stamp}.jsonl")


if __name__ == "__main__":
    main()
