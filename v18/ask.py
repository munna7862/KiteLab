"""Local inference, evidence checks and retrieval. python ask.py [facts.txt]"""
from pathlib import Path
import re, math, json, sys
from model import Decoder, NAMES, COLORS, OBJECTS, words, infer
import torch

ROOT=Path(__file__).resolve().parent
V=int(ROOT.name[1:])

def load(stem='model'):
    shape=json.loads((ROOT/(stem+'.json')).read_text())['shape']
    net=Decoder(*shape)
    net.load_state_dict(torch.load(ROOT/(stem+'.pt'),weights_only=True,map_location='cpu'))
    return net.eval()

def split(text):
    return [s.strip() for s in re.split(r'[.!?\n]+',text) if s.strip()]

def member(text,group):
    return next((w for w in words(text) if w in group),'')

def resolve(q,previous):
    """Expand a short follow-up using the object in the last full question."""
    if V==25 and previous and not member(q,OBJECTS):
        person=member(q,NAMES)
        obj=member(previous,OBJECTS)
        if person and obj:
            return f"What color is {person}'s {obj}?"
    return q

def retrieve(lines,q):
    # Binary term frequency and smoothed inverse document frequency.
    terms=set(words(q)) & set(NAMES+OBJECTS+COLORS)
    bags=[set(words(s)) for s in lines]
    weight={w:1+math.log((1+len(lines))/(1+sum(w in b for b in bags))) for w in terms}
    scores=[sum(weight[w] for w in sorted(terms & bag)) for bag in bags]
    indices=sorted([i for i,s in enumerate(scores) if s>0],key=lambda i:-scores[i])[:6]
    return sorted(indices)

def prepare(text,q,previous=''):
    q=resolve(q,previous)
    lines=split(text)
    trace=[]
    # Replay explicit ownership changes in story order before retrieval.
    records=[]
    for i,s in enumerate(lines):
        ns=[w for w in words(s) if w in NAMES]
        obj=member(s,OBJECTS)
        color=member(s,COLORS)
        give=any(w in words(s) for w in ('gives','gave','passes','passed'))
        if V>=22 and give:
            if len(ns)!=2 or not obj:
                return [],q,trace,'Unsupported transfer'
            candidates=[r for r in records if r[0]==ns[0] and r[1]==obj]
            if len(candidates)!=1:
                return [],q,trace,'No unique source for the transfer'
            rec=candidates[0]
            rec[0]=ns[1]
            rec[3].append(i+1)
            trace.append(f'{ns[0]} → {ns[1]} ({obj})')
        elif len(ns)==1 and obj and color:
            records.append([ns[0],obj,color,[i+1]])
    facts=[f'{p} has a {c} {o}.' for p,o,c,_ in records]
    chosen=retrieve(facts,q) if V>=24 else list(range(len(facts)))
    context=[facts[i] for i in chosen]
    reverse='who' in words(q)
    obj=member(q,OBJECTS)
    key=member(q,COLORS if reverse else NAMES)
    matches=[i for i,(p,o,c,_) in enumerate(records) if o==obj and (c if reverse else p)==key]
    for i in chosen:
        trace.append('['+','.join(map(str,records[i][3]))+'] '+facts[i])
    if V>=23:
        if not key or not obj or not matches:
            return context,q,trace,'No supporting fact'
        if len({records[i][0 if reverse else 2] for i in matches})!=1:
            return context,q,trace,'Conflicting or multiple answers'
        if not any(i in chosen for i in matches):
            return context,q,trace,'Evidence outside retrieval window'
    if not context or len(context)>8:
        return [],q,trace,'Use one to eight supported facts'
    return context,q,trace,''

def answer(net,text,q,previous='',threshold=.75):
    context,q,trace,reason=prepare(text,q,previous)
    label,confidence='unknown',None
    if not reason:
        label,confidence,_=infer(net,[(context,q)])[0]
        if V>=23 and confidence<threshold:
            label,reason='unknown','Below confidence threshold'
    return dict(answer=label,question=q,score=confidence,reason=reason,evidence=trace)

if __name__=='__main__':
    source=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'example.txt'
    text=source.read_text(encoding='utf-8-sig')
    net=load()
    print(text)
    previous=''
    while True:
        try:
            question=input('Question (blank to exit) > ').strip()
        except EOFError:
            break
        if not question: break
        result=answer(net,text,question,previous)
        print(json.dumps(result,indent=2,ensure_ascii=False))
        previous=result['question']

