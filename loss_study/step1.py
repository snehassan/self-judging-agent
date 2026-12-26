import json,glob,sys,re
from collections import Counter,defaultdict
from statistics import median
from pathlib import Path
R=str(Path(__file__).resolve().parent.parent)+'/'  # repo root
sys.path.insert(0,R)
sys.modules['llm']=type(sys)('llm'); sys.modules['llm'].chat=None
from bench.attribute import presence_terms,mentions,RECALLED
from designs.archive import bm25_rank,tokenize
from designs.base import render_turn
items={it['id']:it for f in glob.glob(R+'data/sessions/*.json') for it in json.load(open(f))['items']}
conv={f.split('/')[-1][:-6]:[json.loads(l) for l in open(f)] for f in glob.glob(R+'data/generated/*.jsonl')}
def need(it): return it.get('change_turn',it['turn'])
rows=defaultdict(dict)
for f in sorted(glob.glob(R+'results/gce/results/eval_*.jsonl')):
    if 'memlog' in f: continue
    for l in open(f):
        r=json.loads(l); rows[(r['design'],r['probes'])][(r['session_id'],r['seed'],r['id'])]=r
print('item keys',Counter(k for i in items.values() for k in i))
full=rows[('full','reworded')]
def info(r):
    it=items[r['id']]; turns=conv[r['session_id']]; t=need(it)
    probe=it.get('probe_reworded',it['probe']) if r['probes']=='reworded' else it['probe']
    line=it.get('change_line',it['line'])
    T=next(x for x in turns if x['turn']==t)
    sh=len(set(tokenize(probe))&set(tokenize(render_turn(T))))
    rk=next((p for p,(s,i) in enumerate(bm25_rank(probe,[render_turn(x) for x in turns]),1) if turns[i]['turn']==t),None)
    return t,sh,rk,len(set(re.findall(r'\[turn (\d+)\]',r['context'] or '')))
for d in ('d5am','d5ame'):
    M=rows[(d,'reworded')]
    miss=[(k,r) for k,r in M.items() if r['outcome'] not in RECALLED and not mentions(r['context'],presence_terms(items[r['id']]))]
    print('\n##',d,'not retrieved',len(miss),'| full context got it right:',sum(full[k]['outcome'] in RECALLED for k,_ in miss))
    by=defaultdict(Counter); sh=Counter(); rks=[]; intc=0; nret=[]
    for k,r in miss:
        t,s,rk,n=info(r); by[r['type']]['n']+=1; by[r['type']]['full ok']+=full[k]['outcome'] in RECALLED
        sh[min(s,3)]+=1; rks.append(rk); nret.append(n); intc+= f'[turn {t}]' in r['context']
    print({k:dict(v) for k,v in by.items()}); print('shared words w/ answer turn',sorted(sh.items()),'| turn actually in context',intc,'| median excerpts',median(nret))
    print('keyword rank: none',rks.count(None),'median of rest',median([x for x in rks if x]))
    per=Counter(r['id'] for _,r in miss); print('items missed by #seeds:',per.most_common())
print('\n## recall by words shared between question and answer turn (rules excluded, both question sets)')
for d in ('d5am','d5ae','d5ah','d5ame','full'):
    c=defaultdict(lambda:[0,0])
    for p in('original','reworded'):
        for k,r in rows[(d,p)].items():
            if r['type']=='rule': continue
            rr=dict(r); rr['context']=r['context'] or ''
            s=min(info(rr)[1],4); c[s][1]+=1; c[s][0]+=r['outcome'] in RECALLED
    print(d,{s:f'{a}/{b}={a/b:.0%}' for s,(a,b) in sorted(c.items())})
