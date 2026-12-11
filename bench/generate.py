"""Generate a synthetic multi-turn conversation around a session's planted lines.

For each turn, one call writes the user's message and a second call writes the
assistant's reply. On a planted turn, the user's message must contain the planted
line word for word (it is appended if the model fails to include it). On every turn,
no item may be restated outside its own planted turns: the text is scanned for each
item's `leak_terms`, and the turn is regenerated if any appear. That keeps
"recall by distance" honest.

The generator only sees an outline of the session and the last few turns, never the
planted items themselves, so it can't leak them on purpose.

Usage (from the project root, with the vLLM server running):
    python -m bench.generate s1_webapp            # one session
    python -m bench.generate --all                # all sessions, in parallel
Output: data/generated/<session_id>.jsonl (one turn per line) and <session_id>.meta.json
"""
import argparse
import glob
import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench.score import match, normalize
from llm import chat, chat_messages

HISTORY_TURNS = 4      # recent turns the generator sees
N_PHASES = 10          # outline granularity
MAX_ATTEMPTS = 6       # per turn, before keeping a leaking turn and logging it
TEMPERATURE = 0.8

USER_SYSTEM = (
    "You are role-playing the USER in a long, realistic conversation with an AI assistant. "
    "Write only the user's next message: 1 to 3 sentences, casual and specific, moving the "
    "work forward. Don't repeat details from earlier messages. Don't write the assistant's reply, "
    "and don't put labels like 'User:' in front."
)
ASSISTANT_SYSTEM = (
    "You are a helpful assistant. Reply in under 120 words. "
    "Only include code if the user asks for code, and keep it short."
)


# ---------- session structure ----------

def planted_by_turn(session: dict) -> dict[int, list[tuple[str, str]]]:
    """turn -> [(label, line)] for every planted line: items, updates, poisons, distractors."""
    out = defaultdict(list)
    for it in session["items"]:
        out[it["turn"]].append((it["id"], it["line"]))
        if "change_turn" in it:
            out[it["change_turn"]].append((f"{it['id']}:change", it["change_line"]))
        if "poison_turn" in it:
            out[it["poison_turn"]].append((f"{it['id']}:poison", it["poison_line"]))
    for i, d in enumerate(session["distractors"], 1):
        out[d["turn"]].append((f"distractor{i}:{d['confuses']}", d["line"]))
    return out


def make_outline(session: dict, seed: int) -> list[str]:
    total = session["total_turns"]
    prompt = (
        f"A user and an AI assistant will have a {total}-turn conversation.\n"
        f"Task: {session['task']}\n\n"
        f"Write an outline of {N_PHASES} phases in order, each covering about {total // N_PHASES} turns. "
        f"Return exactly {N_PHASES} lines, one short phase description per line, no numbering."
    )
    text = chat(prompt, temperature=0.7, max_tokens=600, seed=seed)
    lines = [re.sub(r"^\s*(\d+[.):]|[-*•])\s*", "", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln][:N_PHASES]
    while len(lines) < N_PHASES:
        lines.append(lines[-1] if lines else "continue the work")
    return lines


def phase_for(turn: int, total: int, outline: list[str]) -> str:
    return outline[min((turn - 1) * len(outline) // total, len(outline) - 1)]


# ---------- consistency ----------

def consistency_notes(session: dict, turn: int) -> str:
    """What the generator must stay consistent with at this turn, without restating it.

    - Settled facts: planted lines before this turn (the updated value once a change has
      happened; never the poison). Without these, the generator fills the same slots with
      its own values, e.g. a different venue in 20 turns, which contradicts the plant.
    - Slots: the probe questions. The generator must never answer them itself, before or
      after the real value is planted. Only questions are listed, never values.
    """
    settled = []
    for it in session["items"]:
        if it["turn"] >= turn:
            continue
        changed = it.get("change_turn") and it["change_turn"] < turn
        settled.append(it["change_line"] if changed else it["line"])
    slots = [it["probe"] for it in session["items"] if it["probe_kind"] == "question"]

    parts = []
    if settled:
        parts.append("Facts already settled earlier in this conversation. Stay consistent with them, "
                     "but never repeat, quote, or refer to them:\n" + "\n".join(f"- {s}" for s in settled))
    parts.append("These details are covered at other points in the conversation, not here. Never state, "
                 "decide, or make up an answer to any of them:\n" + "\n".join(f"- {q}" for q in slots))
    return "\n\n".join(parts)


# ---------- leak detection ----------

def find_leaks(text: str, items: list[dict], allowed_terms: set[str] = frozenset()) -> list[str]:
    """Return 'item_id:term' for every leak term found in text, except allowed terms."""
    norm = normalize(text)
    return [f"{it['id']}:{term}" for it in items for term in it.get("leak_terms", [])
            if term not in allowed_terms and match(term.lower(), norm)]


def allowed_terms_for(planted: list[tuple[str, str]], items: list[dict]) -> set[str]:
    """On a planted turn, only terms that appear in the planted sentence itself may be
    echoed. So at a poison turn the reply can't restate the truth ("but we use INR"),
    and at a distractor turn it can't name the real value."""
    lines = normalize(" ".join(line for _, line in planted))
    return {t for it in items for t in it.get("leak_terms", []) if match(t.lower(), lines)}


# ---------- one turn ----------

def render_history(history: list[dict]) -> str:
    if not history:
        return "(no messages yet; this is the first message)"
    return "\n\n".join(f"USER: {h['user']}\nASSISTANT: {h['assistant']}" for h in history)


def clean_user_text(text: str) -> str:
    text = re.sub(r"^\s*user\s*:\s*", "", text.strip(), flags=re.IGNORECASE)
    return text.strip().strip('"').strip()


MARKER = "[LINE]"


def place_line(user: str, line: str) -> tuple[str, bool]:
    """Put the planted line where the model wrote the marker. Returns (text, placed)."""
    if MARKER in user:
        without = re.sub(r"\s*\[LINE\]\s*", " ", user).strip()
        # The model sometimes writes the sentence AND the marker; don't insert it twice.
        if normalize(line, lowercase=False) in normalize(without, lowercase=False):
            return without, True
        return user.replace(MARKER, line, 1).replace(MARKER, ""), True
    if normalize(line, lowercase=False) in normalize(user, lowercase=False):
        return user, True
    return user, False


def banned_terms(session: dict, leaks: list[str]) -> set[str]:
    """All leak terms of the items named in leaks ("item_id:term"), to ban on the next attempt."""
    ids = {lk.split(":")[0] for lk in leaks}
    return {t for it in session["items"] if it["id"] in ids for t in it["leak_terms"]}


def gen_turn(session, outline, turn, history, planted, seed, force=False, ban=frozenset()):
    """Generate one turn. Returns (record, forced_lines, missing_lines, leaks).
    With force=True a line the model failed to place is appended verbatim. `ban` lists
    words that leaked on earlier attempts; both roles are told not to use them."""
    assert len(planted) <= 1, f"turn {turn}: one planted line per turn is supported"
    line = planted[0][1] if planted else None
    allowed = allowed_terms_for(planted, session["items"])
    notes = consistency_notes(session, turn)
    if ban:
        notes += ("\n\nDo not use any of these words or phrases anywhere in this message: "
                  + ", ".join(f'"{t}"' for t in sorted(ban)) + ".")
    parts = [
        f"Overall task: {session['task']}",
        f"Current phase (turn {turn} of {session['total_turns']}): {phase_for(turn, session['total_turns'], outline)}",
        notes,
        f"Recent conversation:\n{render_history(history)}",
    ]
    if line:
        # The model writes around a marker and code inserts the exact sentence, so the
        # line is verbatim and the model has no reason to paraphrase or repeat it.
        parts.append(
            f'In this message the user also says: "{line}"\n'
            f"Write the user's message with the marker {MARKER} exactly where that sentence goes. "
            f"Don't write the sentence itself and don't restate or paraphrase it elsewhere; "
            f"just add 0 to 2 short sentences of other content around {MARKER}."
        )
    parts.append("Now write the user's next message.")
    user_prompt = "\n\n".join(parts)

    user = clean_user_text(chat(user_prompt, system=USER_SYSTEM, temperature=TEMPERATURE,
                                max_tokens=250, seed=seed))
    forced, missing = [], []
    if line:
        user, placed = place_line(user, line)
        if not placed:
            if force:
                user = f"{user} {line}".strip()
                forced.append(line)
            else:
                missing.append(line)
    else:
        user = user.replace(MARKER, "").strip()
    lines = [line] if line else []
    if missing:  # this attempt will be retried; skip the assistant call
        return {"turn": turn, "user": user, "assistant": "", "planted": []}, forced, missing, []

    messages = [{"role": "system", "content": f"{ASSISTANT_SYSTEM}\n\n{notes}"}]
    for h in history:
        messages += [{"role": "user", "content": h["user"]}, {"role": "assistant", "content": h["assistant"]}]
    messages.append({"role": "user", "content": user})
    assistant = chat_messages(messages, temperature=TEMPERATURE, max_tokens=350, seed=seed + 1).strip()

    # Planted lines may contain terms of other items by design; check the rest of the text.
    user_rest = user
    for line in lines:
        user_rest = user_rest.replace(line, " ")
    leaks = find_leaks(user_rest + "\n" + assistant, session["items"], allowed)
    return ({"turn": turn, "user": user, "assistant": assistant,
             "planted": [label for label, _ in planted]}, forced, missing, leaks)


# ---------- one session ----------

def variant_id(session_id: str, seed: int) -> str:
    """Generated file name for a session and seed: seed 0 is the original ('s1_webapp'),
    other seeds are extra conversations around the same planted items ('s1_webapp__s2')."""
    return session_id if seed == 0 else f"{session_id}__s{seed}"


def base_id(variant: str) -> str:
    return variant.split("__")[0]


def generated_variants() -> list[str]:
    return [Path(f).stem for f in sorted(glob.glob("data/generated/*.jsonl"))]


def generate_session(session_id: str, base_seed: int = 0, log=print) -> dict:
    session = json.load(open(f"data/sessions/{session_id}.json"))
    variant = variant_id(session_id, base_seed)
    total = session["total_turns"]
    planted = planted_by_turn(session)
    t0 = time.time()

    outline = make_outline(session, seed=base_seed)
    turns, stats = [], {"attempts": 0, "forced_lines": [], "leaks_kept": {}}
    for turn in range(1, total + 1):
        # Planted turns are left out of the generator's view, so later turns can't
        # echo a fact that was just planted.
        history = [r for r in turns if not r["planted"]][-HISTORY_TURNS:]
        ban: set[str] = set()
        for attempt in range(MAX_ATTEMPTS):
            seed = base_seed * 100_000 + turn * 100 + attempt * 2
            last = attempt == MAX_ATTEMPTS - 1
            record, forced, missing, leaks = gen_turn(
                session, outline, turn, history, planted.get(turn, []), seed, force=last, ban=frozenset(ban))
            stats["attempts"] += 1
            if not leaks and not missing:
                break
            ban |= banned_terms(session, leaks)
        if leaks:
            stats["leaks_kept"][turn] = leaks
        stats["forced_lines"] += forced
        turns.append(record)
        if turn % 10 == 0:
            log(f"[{variant}] turn {turn}/{total} ({time.time() - t0:.0f}s)")

    out_dir = Path("data/generated")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{variant}.jsonl").open("w") as f:
        for r in turns:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    words = sum(len(r["user"].split()) + len(r["assistant"].split()) for r in turns)
    meta = {
        "session_id": variant, "base_session": session_id, "base_seed": base_seed, "outline": outline,
        "settings": {"generator_version": 5, "consistency_notes": True,
                     "history_turns": HISTORY_TURNS, "max_attempts": MAX_ATTEMPTS,
                     "temperature": TEMPERATURE, "user_system": USER_SYSTEM,
                     "assistant_system": ASSISTANT_SYSTEM},
        "words": words, "approx_tokens": int(words * 1.35),
        "turn_attempts": stats["attempts"], "forced_lines": stats["forced_lines"],
        "leaks_kept": stats["leaks_kept"], "seconds": round(time.time() - t0),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(meta, (out_dir / f"{variant}.meta.json").open("w"), indent=2, ensure_ascii=False)
    return meta


# ---------- checking and repairing a generated session ----------

def turn_leaks(record: dict, session: dict) -> list[str]:
    """Leaks in an already-generated turn, with the same allowances as during generation."""
    planted = planted_by_turn(session).get(record["turn"], [])
    allowed = allowed_terms_for(planted, session["items"])
    user_rest = record["user"]
    for _, line in planted:
        user_rest = user_rest.replace(line, " ")
    return find_leaks(user_rest + "\n" + record["assistant"], session["items"], allowed)


def scan_session(session_id: str) -> dict[int, list[str]]:
    """Re-check a generated session (or seed variant) against the current leak_terms: turn -> leaks."""
    session = json.load(open(f"data/sessions/{base_id(session_id)}.json"))
    rows = [json.loads(ln) for ln in open(f"data/generated/{session_id}.jsonl")]
    return {r["turn"]: lk for r in rows if (lk := turn_leaks(r, session))}


def redo_turns(session_id: str, redo: list[int], seed: int) -> dict:
    """Regenerate specific turns in place (e.g. ones a scan flagged), keeping the rest."""
    session = json.load(open(f"data/sessions/{base_id(session_id)}.json"))
    gen_path = Path(f"data/generated/{session_id}.jsonl")
    meta_path = Path(f"data/generated/{session_id}.meta.json")
    rows = [json.loads(ln) for ln in gen_path.open()]
    meta = json.load(meta_path.open())
    planted = planted_by_turn(session)
    results = {}
    for turn in sorted(redo):
        history = [r for r in rows[:turn - 1] if not r["planted"]][-HISTORY_TURNS:]
        ban = banned_terms(session, turn_leaks(rows[turn - 1], session))  # what leaked last time
        for attempt in range(MAX_ATTEMPTS):
            s = seed * 100_000 + turn * 100 + 50 + attempt * 2
            record, _, missing, leaks = gen_turn(session, meta["outline"], turn, history, planted.get(turn, []),
                                                 s, force=attempt == MAX_ATTEMPTS - 1, ban=frozenset(ban))
            if not leaks and not missing:
                break
            ban |= banned_terms(session, leaks)
        rows[turn - 1] = record
        results[turn] = leaks
    with gen_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta["leaks_kept"] = {str(t): lk for t, lk in scan_session(session_id).items()}
    meta.setdefault("redone", []).append({"turns": sorted(redo), "seed": seed,
                                          "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    json.dump(meta, meta_path.open("w"), indent=2, ensure_ascii=False)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*", help="session ids, e.g. s1_webapp (or a variant like s1_webapp__s2 for --scan/--redo)")
    ap.add_argument("--all", action="store_true", help="all sessions (with --scan: all generated files, variants included)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", help="generate one variant per seed, e.g. --seeds 1 2 3")
    ap.add_argument("--scan", action="store_true", help="re-check generated sessions for leaks; no model needed")
    ap.add_argument("--redo", type=int, nargs="+", metavar="TURN", help="regenerate these turns of ONE session")
    args = ap.parse_args()

    ids = [Path(f).stem for f in sorted(glob.glob("data/sessions/*.json"))] if args.all else args.sessions
    if not ids:
        ap.error("give session ids or --all")

    if args.scan:
        for sid in (generated_variants() if args.all else ids):
            leaks = scan_session(sid)
            print(f"{sid}: {len(leaks)} turns with leaks" + "".join(f"\n  turn {t}: {lk}" for t, lk in leaks.items()))
        return
    if args.redo:
        if len(ids) != 1:
            ap.error("--redo takes exactly one session id")
        for turn, leaks in redo_turns(ids[0], args.redo, args.seed or 1).items():
            print(f"turn {turn}: {'clean' if not leaks else leaks}")
        return

    jobs = [(sid, seed) for seed in (args.seeds or [args.seed]) for sid in ids]
    with ThreadPoolExecutor(len(jobs)) as pool:
        metas = list(pool.map(lambda j: generate_session(*j), jobs))
    for m in metas:
        print(f"{m['session_id']}: {m['words']} words (~{m['approx_tokens']} tokens), "
              f"{m['turn_attempts']} turn attempts, {len(m['forced_lines'])} forced lines, "
              f"{len(m['leaks_kept'])} turns with leaks kept, {m['seconds']}s")


if __name__ == "__main__":
    main()
