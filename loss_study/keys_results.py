"""Tables for the search-key experiment: python keys_results.py <eval files, .jsonl or .jsonl.gz>"""
import gzip, json, sys
from collections import defaultdict
from math import comb
from statistics import mean, stdev
OK = {"pass", "correct", "correct_with_history"}
D = defaultdict(dict)
for f in sys.argv[1:]:
    for r in map(json.loads, gzip.open(f, 'rt') if f.endswith('.gz') else open(f)):
        D[(r["probes"], r["design"])][(r["session_id"], r["id"])] = r
def p(g, l):
    n = g + l
    return min(1, 2 * sum(comb(n, i) for i in range(min(g, l) + 1)) / 2**n) if n else 1
for q in ("reworded", "original"):
    B = D[(q, "d5ame")]
    print("\n##", q)
    for d in ("d5ame", "d5amen", "d5ameq", "full"):
        H = D.get((q, d))
        if not H: continue
        ok = {k: r["outcome"] in OK for k, r in H.items()}
        b = {k: r["outcome"] in OK for k, r in B.items()}
        T = defaultdict(list); S = defaultdict(list); I = defaultdict(lambda: [0, 0])
        for k, r in H.items():
            T[r["type"]].append(ok[k]); S[r["seed"]].append(ok[k])
            I[r["id"]][0] += ok[k]; I[r["id"]][1] += b[k]
        g = sum(ok[k] and not b[k] for k in ok); l = sum(b[k] and not ok[k] for k in ok)
        sv = [mean(v) for v in S.values()]
        up = sum(x > y for x, y in I.values()); dn = sum(x < y for x, y in I.values())
        print(f"{d:7} {sum(ok.values())}/400 = {mean(ok.values()):.1%} sd {stdev(sv):.1%} | +{g}/-{l} | items better {up} worse {dn} p={p(up, dn):.4f} |",
              {t: sum(v) for t, v in T.items()}, "| poisoned", sum(r["outcome"] == "poisoned" for r in H.values()), "stale", sum(r["outcome"] == "stale" for r in H.values()))
        if q == "reworded" and d != "d5ame": print("        facts (new, d5ame) of 8:", {i: tuple(v) for i, v in I.items() if H[next(k for k in H if k[1] == i)]["type"] == "fact"})
        c = [r["session_cost"] for r in {r["session_id"]: r for r in H.values()}.values()]
        print("        cost/conv", {k: round(mean(x[k] for x in c)) for k in ("llm_calls", "llm_tokens_in", "llm_tokens_out")}, "over budget", sum(r["over_budget"] for r in H.values()))
