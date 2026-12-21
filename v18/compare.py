"""Compare the same fixed V16 cases. The original V15 holdout is not a new holdout for later training."""
import json
from ask import *
from model import infer

def run():
    data=json.loads((ROOT/'cases.json').read_text(encoding='utf-8'))
    net=load()
    rows=data['cases']
    prepared=[prepare(e['story'],e['q']) for e in rows]
    valid=[i for i,p in enumerate(prepared) if not p[3]]
    raw=infer(net,[prepared[i][:2] for i in valid])
    guess={i:(p if V<23 or prob>=.75 else 'unknown') for i,(p,prob,_) in zip(valid,raw)}
    for e in rows:e['new']='unknown'
    for i,label in guess.items():rows[i]['new']=label
    for group in data['summary']:
        group['current']=sum(e['expected']==e['new'] for e in rows if e['group']==group['group'])
    print(V,[g['current'] for g in data['summary']])
    (ROOT/'comparison.json').write_text(json.dumps(data,indent=2))
    (ROOT/'comparison.js').write_text('const comparison='+json.dumps(data['summary'])+';')

if __name__=='__main__':run()
