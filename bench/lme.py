"""Does word overlap inflate retrieval memory on LongMemEval too? Reword and re-test.

The same protocol as our reworded bench, on LongMemEval-S (Wu et al., ICLR 2025):
1. `reword`: for every question of the single-detail types, the model rewrites it to avoid
   the content words it shares with the evidence messages. A rewording is kept only if it
   shares at most one word with any evidence message (and no more than the original), and a
   second call confirms it asks for exactly the same information.
2. `eval`: answer both versions with each design at a 4,000-token budget, grade with the
   model, and keep only valid pairs: the evidence-only reader ("oracle") answers both, and a
   reader with no memory answers neither (so the question can't be guessed).

    python -m bench.lme reword --data longmemeval_s_cleaned.json
    python -m bench.lme eval --data longmemeval_s_cleaned.json --oracle longmemeval_oracle.json

Grading uses Qwen3-8B with a yes/no prompt modelled on LongMemEval's, not their GPT-4o
judge: scores are not comparable to their leaderboard, but original and reworded questions
share the judge. Histories are ~115k tokens, so there is no full-context row; the oracle
(evidence sessions only) is the ceiling.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import time

from bench.evaluate import ANSWER_SYSTEM
from bench.overlap_external import evidence_rank
from bench.tokens import count_tokens
from designs import DESIGNS
from designs.archive import tokenize
from designs.base import render_turn
from llm import chat

TYPES = ("single-session-user", "single-session-assistant", "knowledge-update")
REWORDED = Path("data/external/longmemeval_reworded.json")
BUDGET = 4000

REWORD_PROMPT = """Rewrite a question so that it asks for exactly the same information and has exactly the same answer, but uses different words.

Question: {question}
Answer: {answer}

Do not use any of these words or their close forms: {banned}
Keep it specific enough that it still has only this one answer, and keep the speaker's point of view (I, my, you). Use synonyms, descriptions or a different sentence structure.
Output only the rewritten question."""

SAME_PROMPT = """Two questions from the same user about their own past conversations:
A: {a}
B: {b}
The correct answer to A is: {answer}

Does B ask for exactly the same information as A, so that this is also the correct and only answer to B? Answer no if B changes any detail (for example cousin vs sibling, or volleyball vs any ball game), is noticeably vaguer, or could reasonably refer to something else. Answer yes or no only."""

JUDGE_PROMPT = """I will give you a question, a correct answer, and a response from a model. Answer yes if the response contains the correct answer or something equivalent to it. Answer no if the response does not contain it, contains a different answer, or only contains part of the required information.{extra}

Question: {question}
Correct answer: {answer}
Model response: {response}

Is the model response correct? Answer yes or no only."""
UPDATE_NOTE = (" If the response contains some previous information along with an updated answer, it is "
               "correct as long as the updated answer is the required answer.")


def turns_of(sessions: list[list[dict]]) -> list[dict]:
    """Pair each session's messages into turns (user message + following assistant reply)."""
    turns = []
    for session in sessions:
        user = None
        for m in session:
            if m["role"] == "user":
                if user is not None:
                    turns.append({"user": user, "assistant": ""})
                user = m["content"]
            else:
                turns.append({"user": user or "", "assistant": m["content"]})
                user = None
        if user is not None:
            turns.append({"user": user, "assistant": ""})
    return [{**t, "turn": i + 1} for i, t in enumerate(turns)]


def evidence(q: dict) -> list[str]:
    return [m["content"] for s in q["haystack_sessions"] for m in s if m.get("has_answer")]


def max_shared(question: str, texts: list[str]) -> int:
    words = set(tokenize(question))
    return max((len(words & set(tokenize(t))) for t in texts), default=0)


def selected(data: list[dict]) -> list[dict]:
    return [q for q in data if q["question_type"] in TYPES and evidence(q)]


def same_question(a: str, b: str, answer: str, model: str | None = None) -> bool:
    """A second call checks the rewording kept the meaning: the overlap limit pushes the
    model toward vaguer or different questions (e.g. 'cousin' -> 'sibling')."""
    kw = {"model": model} if model else {}
    out = chat(SAME_PROMPT.format(a=a, b=b, answer=answer), temperature=0.0, max_tokens=5, **kw)
    return out.strip().lower().startswith("yes")


def cmd_check(args) -> None:
    """Second opinion from another model family on every kept rewording: 'strict' pairs are
    those it also judges to ask for exactly the same information."""
    answers = {q["question_id"]: str(q["answer"]) for q in json.load(open(args.data))}
    rows = json.load(open(REWORDED))
    ok = [r for r in rows if r["ok"]]
    with ThreadPoolExecutor(args.workers) as pool:
        verdicts = list(pool.map(lambda r: same_question(r["question"], r["reworded"],
                                                         answers[r["question_id"]], model=args.model), ok))
    for r, v in zip(ok, verdicts):
        r["strict"] = v
    json.dump(rows, open(REWORDED, "w"), indent=1, ensure_ascii=False)
    print(f"{sum(verdicts)}/{len(ok)} kept rewordings also pass {args.model}")


def reword_one(q: dict, tries: int = 4) -> dict:
    ev = evidence(q)
    before = max_shared(q["question"], ev)
    banned = sorted(set(tokenize(q["question"])) & set(tokenize(" ".join(ev))))
    best = None
    for attempt in range(tries):
        text = chat(REWORD_PROMPT.format(question=q["question"], answer=q["answer"],
                                         banned=", ".join(banned) or "(none)"),
                    temperature=0.0 if attempt == 0 else 0.8, seed=attempt, max_tokens=120)
        text = text.strip().strip('"').splitlines()[0].strip() if text.strip() else ""
        shared = max_shared(text, ev)
        cand = {"question_id": q["question_id"], "question_type": q["question_type"],
                "question": q["question"], "reworded": text, "shared_before": before,
                "shared_after": shared}
        if text and text.lower() != q["question"].lower() and shared <= 1 and shared <= before:
            if same_question(q["question"], text, q["answer"]):
                return {**cand, "ok": True}
            cand["changed_meaning"] = True
        if best is None or (text and shared < best["shared_after"]):
            best = cand
    return {**best, "ok": False}


def cmd_reword(args) -> None:
    qs = selected(json.load(open(args.data)))
    with ThreadPoolExecutor(args.workers) as pool:
        out = list(pool.map(reword_one, qs))
    REWORDED.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(REWORDED, "w"), indent=1, ensure_ascii=False)
    ok = [r for r in out if r["ok"]]
    by_id = {q["question_id"]: q for q in qs}
    print(f"{len(ok)}/{len(out)} reworded within the overlap limit -> {REWORDED}")
    for which in ("question", "reworded"):
        ranks = []
        for r in ok:
            q = by_id[r["question_id"]]
            docs, ev = [], set()
            for s in q["haystack_sessions"]:
                for m in s:
                    if m.get("has_answer"):
                        ev.add(len(docs))
                    docs.append(f"{m['role']}: {m['content']}")
            ranks.append(evidence_rank(r[which], docs, ev))
        found = sorted(x for x in ranks if x is not None)
        top5 = sum(1 for x in found if x <= 5) / len(ranks)
        med = found[len(found) // 2] if found else "-"
        print(f"  {which:9} words shared {sum(r['shared_before' if which == 'question' else 'shared_after'] for r in ok) / len(ok):.1f}"
              f"  median rank {med}  top 5 {top5:.0%}  not found {(len(ranks) - len(found)) / len(ranks):.0%}")


def answer(question: str, date: str, context: str) -> str:
    user = (f"<memory>\n{context or '(empty)'}\n</memory>\n\nToday is {date}.\n{question}\n\n"
            "(Answer in one or two sentences.)")
    return chat(user, system=ANSWER_SYSTEM, temperature=0.0, max_tokens=300)


def judge(q: dict, question: str, response: str) -> bool:
    extra = UPDATE_NOTE if q["question_type"] == "knowledge-update" else ""
    out = chat(JUDGE_PROMPT.format(extra=extra, question=question, answer=q["answer"], response=response),
               temperature=0.0, max_tokens=5)
    return out.strip().lower().startswith("yes")


def contexts(design: str, q: dict, oracle: dict, questions: list[str]) -> list[str]:
    """The context each design hands the reader, for each version of the question."""
    if design == "none":
        return ["" for _ in questions]
    if design == "oracle":
        text = "\n\n".join(render_turn(t) for t in turns_of(oracle[q["question_id"]]["haystack_sessions"]))
        return [text for _ in questions]
    memory = DESIGNS[design](BUDGET)
    for t in turns_of(q["haystack_sessions"]):
        memory.write(t)
    return [memory.retrieve(x) for x in questions]


def cmd_eval(args) -> None:
    data = {q["question_id"]: q for q in json.load(open(args.data))}
    oracle = {q["question_id"]: q for q in json.load(open(args.oracle))}
    pairs = [r for r in json.load(open(REWORDED)) if r["ok"]]
    if args.limit:
        pairs = pairs[:args.limit]
    designs = ["none", "oracle"] + args.designs

    def one(job):
        design, r = job
        q = data[r["question_id"]]
        versions = {"original": r["question"], "reworded": r["reworded"]}
        rows = []
        try:
            ctxs = contexts(design, q, oracle, list(versions.values()))
        except Exception as e:
            ctxs = [None] * len(versions)
            err = str(e)
        for (which, question), ctx in zip(versions.items(), ctxs):
            row = {"design": design, "question_id": q["question_id"], "type": q["question_type"],
                   "probes": which, "question": question}
            if ctx is None:
                row.update(correct=None, answer=f"ERROR: {err}")
            else:
                try:
                    resp = answer(question, q["question_date"], ctx)
                    row.update(correct=judge(q, question, resp), answer=resp, context_tokens=count_tokens(ctx))
                except Exception as e:
                    row.update(correct=None, answer=f"ERROR: {e}")
            rows.append(row)
        return rows

    jobs = [(d, r) for d in designs for r in pairs]
    with ThreadPoolExecutor(args.workers) as pool:
        rows = [row for rs in pool.map(one, jobs) for row in rs]
    out = Path("results")
    out.mkdir(exist_ok=True)
    path = claim(out)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    report(rows, designs)
    print(f"rows saved to {path}")


def claim(out: Path) -> Path:
    """results/lme_<stamp>.jsonl, created exclusively so parallel runs can't overwrite each other."""
    base = time.strftime("%Y%m%d_%H%M%S")
    for n in range(100):
        path = out / f"lme_{base if n == 0 else f'{base}_{n}'}.jsonl"
        try:
            path.open("x").close()
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"no free results name for {base}")


def report(rows: list[dict], designs: list[str]) -> None:
    get = {(r["design"], r["question_id"], r["probes"]): r["correct"] for r in rows}
    ids = sorted({r["question_id"] for r in rows})
    valid = [i for i in ids if get.get(("oracle", i, "original")) and get.get(("oracle", i, "reworded"))
             and get.get(("none", i, "original")) is False and get.get(("none", i, "reworded")) is False]
    errors = sum(r["correct"] is None for r in rows)
    print(f"{len(ids)} question pairs; {len(valid)} valid (oracle answers both versions, no-memory reader "
          f"answers neither); {errors} errors")
    strict_ids = {r["question_id"] for r in json.load(open(REWORDED)) if r.get("strict")} if REWORDED.exists() else set()
    strict = [i for i in valid if i in strict_ids]
    for label, keep in (("valid pairs", valid), ("valid and strict pairs (second model agrees on meaning)", strict),
                        ("all pairs", ids)):
        if not keep:
            continue
        print(f"\n{label} (n={len(keep)})")
        print(f"{'design':10} {'original':>9} {'reworded':>9} {'change':>8}")
        for d in designs:
            vals = []
            for which in ("original", "reworded"):
                v = [get.get((d, i, which)) for i in keep]
                vals.append(sum(1 for x in v if x) / len(keep) if keep else 0)
            print(f"{d:10} {vals[0]:>9.0%} {vals[1]:>9.0%} {100 * (vals[1] - vals[0]):>+7.0f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reword")
    r.add_argument("--data", required=True)
    r.add_argument("--workers", type=int, default=16)
    c = sub.add_parser("check")
    c.add_argument("--data", required=True)
    c.add_argument("--model", default="llama-3.1-8b")
    c.add_argument("--workers", type=int, default=16)
    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--oracle", required=True)
    e.add_argument("--designs", nargs="+", default=["d0", "d5a", "d5am"])
    e.add_argument("--limit", type=int)
    e.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    {"reword": cmd_reword, "check": cmd_check, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
