import json
from math import comb
from collections import defaultdict
r=[json.loads(l) for l in open('step2.jsonl')]; H=defaultdict(dict); ty={}
for x in r: H[x['cond']][(x['session'],x['id'])]=x['hit']; ty[x['id']]=x['type']
b=H['base']; print(len(r),'of 350')
for c,h in H.items():
    k=[i for i in h if i in b]; g=sum(h[i] and not b[i] for i in k); l=sum(b[i] and not h[i] for i in k); n=g+l
    p=min(1,2*sum(comb(n,i) for i in range(min(g,l)+1))/2**n) if n else 1
    t=defaultdict(list)
    for i in h: t[ty[i[1]]].append(h[i])
    print(f'{c:15} saved {sum(h.values())}/{len(h)} gained {g} lost {l} p={p:.3f}',{a:f'{sum(v)}/{len(v)}' for a,v in t.items()})
