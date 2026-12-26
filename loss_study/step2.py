"""Writer test: same window, one thing changed. Resumable; one JSON line per call."""
import json,glob,sys,time,urllib.request,os
from pathlib import Path
R=str(Path(__file__).resolve().parent.parent)+'/'  # repo root
sys.path.insert(0,R); sys.modules['llm']=type(sys)('llm'); sys.modules['llm'].chat=None
from designs.d2_judged_store import PROPOSE_PROMPT,MEMORY_SYSTEM,parse_ops
from designs.d2r_reasons import PROPOSE_PROMPT_R
from designs.base import render_turn
from bench.attribute import presence_terms,mentions
OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'step2.jsonl')
CONDS=['base','first','last','own_message','flagged','alone','reasons_prompt']
def windows(seed):
    for f in sorted(glob.glob(R+'data/sessions/*.json')):
        s=json.load(open(f)); sid=s['session_id']; name=sid if seed==0 else f'{sid}__s{seed}'
        T=[json.loads(l) for l in open(f'{R}data/generated/{name}.jsonl')]
        ix={t['turn']:i for i,t in enumerate(T)}
        for it in s['items']:
            i=ix[it.get('change_turn',it['turn'])]; line=it.get('change_line',it['line'])
            lo=max(0,min(i-3,len(T)-7)); yield name,it,line,T[lo:lo+7],i-lo
def build(c,line,W,p):
    W=[dict(t) for t in W]; x=W[p]; assert line in x['user'],line
    if c=='own_message': x['user']=line
    if c=='flagged': x['user']=x['user'].replace(line,'Please remember this for later: '+line)
    if c=='alone': W=[x]
    if c in('first','last'):
        nums=[t['turn'] for t in W]; W.pop(p); W.insert(0 if c=='first' else 6,x)
        for t,n in zip(W,nums): t['turn']=n
    return '\n\n'.join(f"[turn {t['turn']}] {render_turn(t)}" for t in W)
def call(prompt):
    b=json.dumps({'model':'qwen3:8b','stream':False,'think':False,'messages':[{'role':'system','content':MEMORY_SYSTEM},{'role':'user','content':prompt}],'options':{'temperature':0,'num_predict':600,'num_ctx':6144}}).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request('http://localhost:11434/api/chat',b,{'Content-Type':'application/json'}),timeout=300))['message']['content']
def main(seed,limit=None):
    done=set()
    if os.path.exists(OUT): done={(r['session'],r['id'],r['cond']) for r in map(json.loads,open(OUT))}
    n=0
    for c in CONDS:
        for name,it,line,W,p in windows(seed):
            if (name,it['id'],c) in done: continue
            if limit and n>=limit: return
            P=PROPOSE_PROMPT_R if c=='reasons_prompt' else PROPOSE_PROMPT
            t=time.time(); out=call(P.format(store='(empty)',turns=build(c,line,W,p))); ops=parse_ops(out)
            hit=any(mentions(f'{k} = {v}',presence_terms(it)) for _,k,v in ops)
            open(OUT,'a').write(json.dumps({'session':name,'id':it['id'],'type':it['type'],'cond':c,'hit':hit,'line':line,'n_ops':len(ops),'out':out,'sec':round(time.time()-t,1)})+'\n'); n+=1
if __name__=='__main__': main(int(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else None)
