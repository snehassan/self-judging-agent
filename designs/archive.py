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


def with_neighbors(order: list[int], n_docs: int, top: int) -> list[int]:
    """Put the turns just before and after each of the `top` best hits right after that hit.
    A reason or a link is often said in the turn next to the fact it explains."""
    out, seen = [], set()
    for rank, i in enumerate(order):
        for j in ([i, i - 1, i + 1] if rank < top else [i]):
            if 0 <= j < n_docs and j not in seen:
                seen.add(j)
                out.append(j)
    return out


def query_text(q: str | tuple[str, str]) -> str:
    return q[1] if isinstance(q, tuple) else q


def rank(q: str | tuple[str, str], texts: list[str]) -> list[int]:
    """A plain string is a keyword (BM25) query; ("dense", text) ranks by embedding similarity."""
    if isinstance(q, tuple):
        kind, text = q
        if kind != "dense":
            raise ValueError(f"unknown query kind {kind!r}")
        from designs.embed import dense_rank  # needs numpy and an embedding server
        return dense_rank(text, texts)
    return [i for _, i in bm25_rank(q, texts)]


def search_archive(query, archive: list[dict], budget: int, count,
                   neighbors_of_top: int = 0) -> str:
    """The archived turns that best match the query, within `budget` tokens, in turn order.
    A query is a string (keyword search) or ("dense", text) (embedding search, designs/embed.py).
    With several queries, each is ranked separately and the rankings are interleaved
    (the first query leads), so a later query can add turns but never displace the first's.
    With neighbors_of_top=k, the turns next to the k best hits come right after them."""
    texts = [f"[turn {t['turn']}] {render_turn(t)}" for t in archive]
    queries = [query] if isinstance(query, (str, tuple)) else list(query)
    order = interleave([rank(q, texts) for q in queries if query_text(q).strip()])
    if neighbors_of_top:
        order = with_neighbors(order, len(texts), neighbors_of_top)
    chosen, used = [], 0
    for i in order:
        n = count(texts[i])
        if used + n > budget:
            continue
        chosen.append(i)
        used += n
    return "\n\n".join(texts[i] for i in sorted(chosen))
