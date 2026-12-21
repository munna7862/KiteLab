"""Grade a checkpoint by question type.

python score.py                          included Learning model on the dev questions
python score.py model-experimental.pt    another checkpoint
python score.py --show new-name          print each answer for one type
"""
import argparse
from pathlib import Path
from evaluate import greedy
from questions import ROOT, SCORED, TYPES, read
from data import UNKNOWN
from train import load

def exact(answer,guess):
    return guess==answer

def lenient(answer,guess):
    """Ignore capital letters, extra spaces and a missing or extra final full stop."""
    tidy=lambda s:' '.join(s.split()).casefold().rstrip('.').rstrip()
    return tidy(guess)==tidy(answer)

def answers(net,tok,rows):
    return [greedy(net,tok,r['instruction'],True,history=r.get('history',()),limit=48) for r in rows]

def grade(rows,guesses):
    """Counts per type, the equally weighted overall score, and needless 'unknown.' answers."""
    if len(rows)!=len(guesses):raise ValueError('One answer per question, please.')
    types={}
    for kind in TYPES:
        pairs=[(r['answer'],g) for r,g in zip(rows,guesses) if r['type']==kind]
        types[kind]=dict(total=len(pairs),exact=sum(exact(*x) for x in pairs),lenient=sum(lenient(*x) for x in pairs))
    mean=lambda key:sum(types[k][key]/types[k]['total'] for k in SCORED)/len(SCORED)
    return dict(types=types,overall=mean('exact'),overall_lenient=mean('lenient'),
                needless_unknown=sum(lenient(UNKNOWN,g) for r,g in zip(rows,guesses) if r['answer']!=UNKNOWN),
                answerable=sum(r['answer']!=UNKNOWN for r in rows))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',nargs='?',type=Path,default=ROOT/'model-learning.pt')
    p.add_argument('--show',choices=TYPES)
    args=p.parse_args()
    # Final questions are scored by experiment.py only, so they cannot be used for tuning by accident.
    rows=read('dev')
    net,tok,_=load(args.checkpoint)
    guesses=answers(net,tok,rows)
    result=grade(rows,guesses)
    for kind,r in result['types'].items():print(f"{kind:17} {r['exact']:3}/{r['total']:<3} lenient {r['lenient']:3}   {TYPES[kind]}")
    print(f"overall           {result['overall']:.1%}   needless 'unknown.' {result['needless_unknown']}/{result['answerable']}")
    for r,g in zip(rows,guesses):
        if r['type']==args.show:print('ok  ' if exact(r['answer'],g) else 'MISS',r.get('history',''),r['instruction'],'->',g)
