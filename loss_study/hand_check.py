"""Hand corrections to the automatic keyword check, applied by one rule to every finished condition:
an item counts as saved only if a stored entry would let you answer the item's question."""
import json
from collections import defaultdict
from math import comb
NOT_REALLY_SAVED={ # (cond, item): why the keyword match was accidental or insufficient
 **{(c,'s2_r2'):'only sample prices in rupees, not the rule' for c in('base','first','last','own_message','flagged','alone')},
 ('base','s1_y1'):'matched "transaction blocks", not the reason',('first','s1_y1'):'matched "try-except blocks"',
 ('base','s3_rel1'):'mentions the results table, not what waits on it',('flagged','s3_rel1'):'describes the table layout only',
 ('base','s4_r1'):'one session before 4pm, not the rule',('flagged','s3_c2'):'consoles as a challenge, not the scope'}
REALLY_SAVED={('base','s3_r1'):'2015-2024 stored as study criteria',('first','s3_r1'):'studies from 2015-2024',
 ('first','s3_rel1'):'results table needed before discussion; approval required',('last','s4_y2'):'cut due to low scores'}
def sign(g,l): n=g+l; return min(1,2*sum(comb(n,i) for i in range(min(g,l)+1))/2**n) if n else 1
A=defaultdict(dict);B=defaultdict(dict);T={}
for x in map(json.loads,open('step2.jsonl')):
    k=(x['cond'],x['id']); T[x['id']]=x['type']; A[k[0]][k[1]]=x['hit']
    if k in NOT_REALLY_SAVED: assert x['hit'],k
    if k in REALLY_SAVED: assert not x['hit'],k
    B[k[0]][k[1]]=False if k in NOT_REALLY_SAVED else True if k in REALLY_SAVED else x['hit']
for name,H in(('automatic',A),('hand-checked',B)):
    print(name)
    for c in('base','first','last','own_message','flagged','alone'):
        h,b=H[c],H['base']; g=sum(h[i] and not b[i] for i in h); l=sum(b[i] and not h[i] for i in h)
        t=defaultdict(list); [t[T[i]].append(h[i]) for i in h]
        print(f'  {c:12}{sum(h.values())}/50 net {g-l:+d} (+{g}/-{l}) p={sign(g,l):.4f} x6={min(1,6*sign(g,l)):.3f}',{a:sum(v) for a,v in t.items()})
k=A['reasons_prompt']; print('reasons_prompt automatic',sum(k.values()),'/',len(k),'base same',sum(A['base'][i] for i in k))
