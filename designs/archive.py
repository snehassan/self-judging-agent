"""Archive of raw turns, searched with the question (BM25), for D5a and D5.

Turns that leave the recent window are kept word for word outside the budget. At question
time, the turns that best match the question are brought back, best first, until the
archive's share of the budget is full, then shown in conversation order.
BM25 is plain keyword search: no extra model, deterministic, and the same for every design.
"""
import math
import re
from collections import Counter

from designs.base import render_turn

STOPWORDS = set("""a an and are as at be been but by can could did do does for from had has have
how i if in into is it its me my of on or our should so than that the their them then there
these they this to us was we were what when where which who why will with would you your""".split())
WORD = re.compile(r"[a-z0-9][a-z0-9.\-_/]*[a-z0-9]|[a-z0-9]")


def tokenize(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]


def bm25_rank(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[tuple[float, int]]:
    """[(score, doc index)] best first; documents with no query word are left out."""
    q = set(tokenize(query))
    toks = [tokenize(d) for d in docs]
    if not q or not toks:
        return []
    n = len(toks)
    avg = sum(map(len, toks)) / n or 1
    df = Counter(w for t in toks for w in set(t) if w in q)
    out = []
    for i, t in enumerate(toks):
        tf = Counter(w for w in t if w in q)
        score = sum(math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * (k1 + 1)
                    / (tf[w] + k1 * (1 - b + b * len(t) / avg)) for w in tf)
        if score > 0:
            out.append((score, i))
    return sorted(out, key=lambda x: (-x[0], x[1]))


def interleave(rankings: list[list[int]]) -> list[int]:
    """Merge rankings by taking turns: 1st of each, then 2nd of each, ..., skipping repeats.
    The first ranking leads every round, so its top hits are never pushed out by the others."""
    out, seen = [], set()
    for row in range(max(map(len, rankings), default=0)):
        for r in rankings:
            if row < len(r) and r[row] not in seen:
                seen.add(r[row])
                out.append(r[row])
    return out


def search_archive(query: str | list[str], archive: list[dict], budget: int, count) -> str:
    """The archived turns that best match the query, within `budget` tokens, in turn order.
    With several queries, each is ranked separately and the rankings are interleaved
    (the first query leads), so a later query can add turns but never displace the first's."""
    texts = [f"[turn {t['turn']}] {render_turn(t)}" for t in archive]
    queries = [query] if isinstance(query, str) else [q for q in query if q.strip()]
    order = interleave([[i for _, i in bm25_rank(q, texts)] for q in queries])
    chosen, used = [], 0
    for i in order:
        n = count(texts[i])
        if used + n > budget:
            continue
        chosen.append(i)
        used += n
    return "\n\n".join(texts[i] for i in sorted(chosen))
