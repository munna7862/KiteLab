"""Test questions by type. Dev is for looking at. Final is scored once, at the end.

dev.jsonl and final.jsonl are frozen. questions.lock.json holds their fingerprints and test.py checks them.
"""
import hashlib, json, re, sys
from pathlib import Path
from data import (NAMES, COLORS, THINGS, PLACES, SCIENCE, MORE_NAMES, MORE_COLORS, UNKNOWN_COUNTRIES,
    UNKNOWN, VARIANTS, fact, facts, variant)

ROOT=Path(__file__).resolve().parent
TYPES={
    'recall':'Exact questions from training',
    'familiar':'Known wording, new combination',
    'follow-up':'Second question in a chat',
    'reworded-capital':'Capital, new wording',
    'reworded-fact':'Owner or color, new wording',
    'new-name':'Name never seen in training',
    'new-color':'Color never seen in training',
    'new-object':'Object never seen in training',
    'two-facts':'Pick the right one of two facts',
    'unknown':'The story does not say',
}
# Every type except recall counts toward the overall score, with equal weight.
SCORED=[t for t in TYPES if t!='recall']

# Words and wordings reserved for testing. They never appear in any training variant.
SETS={
    'dev':dict(split='valid',
        names='Priya Omar Chen Rosa Ivan Tara Ben Zoe Kofi Mina'.split(),
        colors='silver pink black white brown'.split(),
        things='lamp drum hat cup robot'.split(),
        countries='Brazil Norway Peru Ghana Chile Poland'.split(),
        capital=['Name the capital of {c}.','Which city is the capital of {c}?',"What is {c}'s capital?",'Tell me the capital of {c}.'],
        color=['Tell me the color of the {o}.',"Which color is {p}'s {o}?"],
        owner=['Whose {o} is it?','Name the owner of the {o}.']),
    'final':dict(split='test',
        names='Hugo Amara Felix Yuki Diego Freya Sanjay Clara Tomas Ines'.split(),
        colors='teal crimson gold gray violet'.split(),
        things='chair guitar basket coat camera'.split(),
        countries='Mexico Sweden Greece Vietnam Morocco Cuba'.split(),
        capital=['What is the name of the capital of {c}?','The capital of {c} is which city?',"Which city is {c}'s capital?",'I want to know the capital of {c}.'],
        color=['The {o} is what color?',"What is the color of {p}'s {o}?"],
        owner=['Who owns the {o}?','Which person has the {o}?']),
}

def build(name):
    s=SETS[name]
    pool=facts(s['split'])          # combinations held out of training since V32
    pool=pool[::3]+pool[1::3]+pool[2::3]
    rows=[]
    def add(kind,q,a,**more):rows.append(dict(type=kind,instruction=q,answer=a,**more))
    for c,city in PLACES.items():add('recall',f'What is the capital of {c}?',f'{city} is the capital of {c}.')
    for q,a in SCIENCE:add('recall',q,a)
    for i in range(20):
        p,c,o=pool[i]
        form=['What color is the {o}?',"What color is {p}'s {o}?",'Who has the {o}?'][i%3].format(p=p,o=o)
        add('familiar',fact(p,c,o)+' '+form,(p if i%3==2 else c)+'.')
        p,c,o=pool[-1-i]
        add('follow-up','What color is it?',c+'.',history=[[fact(p,c,o)+f' Who has the {o}?',p+'.']])
        p,c,o=pool[(i*3+5)%len(pool)]
        form=(s['color']+s['owner'])[i%4].format(p=p,o=o)
        add('reworded-fact',fact(p,c,o)+' '+form,(p if i%4>1 else c)+'.')
        new=s['names'][i%10]
        add('new-name',fact(new,c,o)+f' Who has the {o}?',new+'.')
        new=s['colors'][i%5]
        add('new-color',fact(p,new,o)+(f' What color is the {o}?' if i%2 else f" What color is {p}'s {o}?"),new+'.')
        new=s['things'][i%5]
        add('new-object',fact(p,c,new)+(f' What color is the {new}?' if i%2 else f' Who has the {new}?'),(c if i%2 else p)+'.')
    for t in s['capital']:
        for c,city in PLACES.items():add('reworded-capital',t.format(c=c),f'{city} is the capital of {c}.')
    # Two facts: the needed one comes first or second equally often.
    pairs=[(a,b) for i,a in enumerate(pool) for b in pool[i+1:] if a[0]!=b[0] and a[1]!=b[1]]
    different=[x for x in pairs if x[0][2]!=x[1][2]]
    same=[x for x in pairs if x[0][2]==x[1][2]]
    for i in range(20):
        group=same if i%5<2 else different
        pair=group[(i*17+3)%len(group)]
        p,c,o=pair[i%2]
        story=fact(*pair[0])+' '+fact(*pair[1])
        if i%5<2:add('two-facts',story+f" What color is {p}'s {o}?",c+'.')
        elif i%5<4:add('two-facts',story+f' What color is the {o}?',c+'.')
        else:add('two-facts',story+f' Who has the {o}?',p+'.')
    for i in range(14):
        p,c,o=pool[(i*5+2)%len(pool)]
        if i<8:
            other=THINGS[(THINGS.index(o)+1+i%5)%6]
            add('unknown',fact(p,c,o)+(f' What color is the {other}?' if i%2 else f' Who has the {other}?'),UNKNOWN)
        else:
            other=NAMES[(NAMES.index(p)+1+i%9)%10]
            add('unknown',fact(p,c,o)+f" What color is {other}'s {o}?",UNKNOWN)
    for c in s['countries']:add('unknown',f'What is the capital of {c}?',UNKNOWN)
    return sorted(rows,key=lambda r:list(TYPES).index(r['type']))

def read(name,folder=ROOT):
    return [json.loads(s) for s in (folder/(name+'.jsonl')).read_text(encoding='utf8').splitlines()]

def fingerprint(rows):
    # Hash the parsed rows so Windows line endings make no difference.
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()

SLOTS=[('<name>',NAMES+MORE_NAMES+SETS['dev']['names']+SETS['final']['names']),
       ('<color>',COLORS+MORE_COLORS+SETS['dev']['colors']+SETS['final']['colors']),
       ('<thing>',THINGS+SETS['dev']['things']+SETS['final']['things']),
       ('<country>',list(PLACES)+UNKNOWN_COUNTRIES+SETS['dev']['countries']+SETS['final']['countries'])]
FACT=re.compile(r'\b(\w+) has an? (\w+) (\w+)\b')

def tidy(text):
    """Ignore capitals, extra spaces and the last punctuation mark."""
    return ' '.join(text.split()).casefold().rstrip('.?! ')

def texts(r):
    return [q for q,_ in r.get('history',[])]+[r['instruction']]

def key(r):
    return json.dumps([tidy(t) for t in texts(r)])

def shape(sentence):
    """The wording of one sentence: every known name, color, object and country is blanked."""
    for tag,words in SLOTS:sentence=re.sub(r'\b('+'|'.join(words)+r')\b',tag,sentence,flags=re.I)
    return tidy(sentence)

def sentences(r):
    return [s for t in texts(r) for s in re.split(r'(?<=[.?!])\s+',t.strip())]

def stated(r):
    """The person, color and object facts in a row, in any order."""
    return {tuple(w.casefold() for w in found) for t in texts(r) for found in FACT.findall(t)}

def leaks(training,tests,reserved,recall=True):
    """Reasons why a training text is not fair to a list of test questions."""
    rows=[json.loads(s) for s in training.splitlines()]
    seen={key(r) for r in rows}
    shapes={shape(s) for r in rows for s in sentences(r)}
    known=set().union(*(stated(r) for r in rows))
    words=set(re.findall(r'\w+',training.casefold()))
    found=[]
    for r in tests:
        if r['type']=='recall':
            if recall and key(r) not in seen:found.append('recall question is not in training: '+r['instruction'])
            continue
        if key(r) in seen:found.append('question is in training: '+r['instruction'])
        found+=['fact is in training: '+' '.join(f) for f in sorted(stated(r)&known)]
        if r['type'].startswith('reworded') and shape(sentences(r)[-1]) in shapes:found.append('wording is in training: '+r['instruction'])
    found+=['reserved word is in training: '+w for w in reserved if w.casefold() in words]
    return list(dict.fromkeys(found))

def reserved(name):
    s=SETS[name]
    return s['names']+s['colors']+s['things']+s['countries']

def check(folder=ROOT):
    lock=json.loads((folder/'questions.lock.json').read_text())
    base=(folder/'train.txt').read_text(encoding='utf8').casefold()
    problems=[]
    for name in SETS:
        rows=read(name,folder)
        if fingerprint(rows)!=lock[name]:problems.append(name+'.jsonl changed after it was frozen')
        problems+=[f'{w} is in the pretraining text' for w in reserved(name) if re.search(r'\b'+w.casefold()+r'\b',base)]
        for v in VARIANTS:problems+=[f'{name}/{v}: {x}' for x in leaks(variant(v,folder),rows,reserved(name))]
    dev,final=read('dev',folder),read('final',folder)
    # valid.jsonl only reports a loss during training, but it must not contain final questions either.
    # It does share facts with dev, on purpose.
    problems+=['final/valid: '+x for x in leaks((folder/'valid.jsonl').read_text(encoding='utf8'),final,reserved('final'),recall=False)]
    as_text=''.join(json.dumps(r)+'\n' for r in dev if r['type']!='recall')
    problems+=['final/dev: '+x for x in leaks(as_text,final,reserved('final'),recall=False)]
    return problems

if __name__=='__main__':
    if '--freeze' in sys.argv:
        if (ROOT/'questions.lock.json').exists():sys.exit('The questions are already frozen.')
        lock={}
        for name in SETS:
            rows=build(name)
            (ROOT/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
            lock[name]=fingerprint(rows)
        (ROOT/'questions.lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    problems=check()
    print('\n'.join(problems) or 'Questions are frozen and no variant leaks them.')
    sys.exit(bool(problems))
