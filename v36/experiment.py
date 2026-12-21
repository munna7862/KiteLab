"""Train every data variant with several seeds and compare the scores.

python experiment.py dev       train all variants (Learning size) and score the dev questions
python experiment.py final     pick the best variant, train both sizes, score the final questions ONCE
python experiment.py verify    train every published run again and compare all answers, without changing any result
python experiment.py report    rebuild the README tables and results.js from the saved results

Finished runs are kept in runs/ and reused while the data, the code and PyTorch stay the same.
Delete runs/ first to make verify train everything from the beginning.
"""
import hashlib, json, os, platform, shutil, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import torch
from data import VARIANTS, variant
from questions import ROOT, SCORED, TYPES, check, read
from score import answers, grade
from train import PRESETS, load, train

SEEDS=(1,2,3)
STEPS=1400
SHIPPED_SEED=1      # Chosen in advance, so the included model is not the luckiest one.
WORKERS=max(1,min(4,(os.cpu_count() or 2)//2))

def run_folder(name,preset,seed):
    # Hash text, not bytes, so Windows line endings make no difference.
    parts=[variant(name,ROOT),(ROOT/'valid.jsonl').read_text(encoding='utf8')]+[(ROOT/f).read_text(encoding='utf8') for f in ('train.py','model.py')]
    digest=hashlib.sha256('\0'.join(parts+[str(STEPS),torch.__version__]).encode()+(ROOT/f'base-{preset}.pt').read_bytes()).hexdigest()[:10]
    return ROOT/'runs'/f'{name}-{preset}-seed{seed}-{digest}'

def job(name,preset,seed,question_set):
    # One thread per run. The thread count can change rounding, so it is part of the recipe.
    torch.set_num_threads(1)
    folder=run_folder(name,preset,seed)
    path=folder/f'model-{preset}.pt'
    if not path.exists():
        folder.mkdir(parents=True,exist_ok=True)
        for f in ('valid.jsonl',f'base-{preset}.pt'):shutil.copyfile(ROOT/f,folder/f)
        train(preset,STEPS,custom=variant(name,ROOT),folder=folder,version=36,seed=seed)
    net,tok,state=load(path)
    rows=read(question_set)
    guesses=answers(net,tok,rows)
    return dict(variant=name,preset=preset,seed=seed,validation=state['history'][-1][-1],seconds=round(state['seconds'],1),
                **grade(rows,guesses),answers=guesses)

def run(jobs,question_set):
    problems=check()
    if problems:sys.exit('\n'.join(problems))
    done=[]
    with ProcessPoolExecutor(WORKERS) as pool:
        for f in as_completed([pool.submit(job,*j,question_set) for j in jobs]):
            r=f.result()
            done.append(r)
            print(f"{len(done)}/{len(jobs)} {r['variant']} {r['preset']} seed {r['seed']} overall {r['overall']:.1%}",flush=True)
    order=[(v,p,s) for p in PRESETS for v in VARIANTS for s in SEEDS]
    done.sort(key=lambda r:order.index((r['variant'],r['preset'],r['seed'])))
    return dict(questions=question_set,updates=STEPS,seeds=SEEDS,threads=1,torch=torch.__version__,python=platform.python_version(),runs=done)

def save(name,results):
    (ROOT/f'results-{name}.json').write_text(json.dumps(results,indent=1,ensure_ascii=False)+'\n',encoding='utf8')

def saved(name):
    return json.loads((ROOT/f'results-{name}.json').read_text(encoding='utf8'))

def group(results,name,preset):
    return [r for r in results['runs'] if (r['variant'],r['preset'])==(name,preset)]

def best(results):
    """Highest average overall score on dev. The rule was fixed before training."""
    average=lambda v:sum(r['overall'] for r in group(results,v,'learning'))/len(SEEDS)
    return max(VARIANTS[1:],key=average)

def cell(values):
    values=[round(100*v) for v in values]+[100*sum(values)/len(values)]
    *each,mean=values
    return f'{mean:.0f}% ({min(each)}–{max(each)})' if min(each)!=max(each) else f'{mean:.0f}%'

def table(results,columns):
    """Rows of text. Each cell is the average over seeds, then the lowest and highest run."""
    rows=[['Question type']+[title for title,_,_ in columns]]
    for kind in TYPES:
        rows.append([TYPES[kind]]+[cell([r['types'][kind]['exact']/r['types'][kind]['total'] for r in group(results,v,p)]) for _,v,p in columns])
    rows.append(['Overall (without the first row)']+[cell([r['overall'] for r in group(results,v,p)]) for _,v,p in columns])
    rows.append(['Overall, ignoring capitals and full stop']+[cell([r['overall_lenient'] for r in group(results,v,p)]) for _,v,p in columns])
    rows.append(['Said “unknown.” when an answer existed']+[cell([r['needless_unknown']/r['answerable'] for r in group(results,v,p)]) for _,v,p in columns])
    return rows

def tables():
    dev=saved('dev')
    result={'dev':table(dev,[(v,v,'learning') for v in VARIANTS])}
    if (ROOT/'results-final.json').exists():
        final=saved('final')
        name=best(dev)
        result['final']=table(final,[(f'{p} · {v}',v,p) for p in PRESETS for v in ('control',name)])
    return result

def markdown(rows):
    line=lambda r:'| '+' | '.join(r)+' |'
    return '\n'.join([line(rows[0]),'|---|'+'---:|'*(len(rows[0])-1)]+[line(r) for r in rows[1:]])

def fill(text,name,block):
    start,end=f'<!-- {name} table -->',f'<!-- end {name} table -->'
    before,rest=text.split(start)
    return before+start+'\n\n'+block+'\n\n'+end+rest.split(end)[1]

def report():
    built=tables()
    path=ROOT/'README.md'
    text=path.read_text(encoding='utf8')
    for name,rows in built.items():text=fill(text,name,markdown(rows))
    path.write_text(text,encoding='utf8')
    (ROOT/'results.js').write_text('const results='+json.dumps(built,ensure_ascii=False)+';\n',encoding='utf8')

def main(mode):
    if mode=='dev':
        if (ROOT/'results-dev.json').exists():sys.exit('results-dev.json exists. Use verify to repeat it, or delete it to start a new experiment.')
        save('dev',run([(v,'learning',s) for v in VARIANTS for s in SEEDS],'dev'))
        print('Best variant on dev:',best(saved('dev')))
    elif mode=='final':
        if (ROOT/'results-final.json').exists():sys.exit('The final questions were already scored. They are only fair once.')
        name=best(saved('dev'))
        save('final',run([(v,p,s) for p in PRESETS for v in ('control',name) for s in SEEDS],'final'))
        for p in PRESETS:
            for ext in ('.pt','.json'):shutil.copyfile(run_folder(name,p,SHIPPED_SEED)/f'model-{p}{ext}',ROOT/f'model-{p}{ext}')
        (ROOT/'train.jsonl').write_text(variant(name,ROOT),encoding='utf8')
    elif mode=='verify':
        different=0
        for name in ('dev','final'):
            old=saved(name)
            new=run([(r['variant'],r['preset'],r['seed']) for r in old['runs']],name)
            for a,b in zip(old['runs'],new['runs']):
                n=sum(x!=y for x,y in zip(a['answers'],b['answers']))
                different+=n
                if n:print(f"{name} {a['variant']} {a['preset']} seed {a['seed']}: {n} answers differ")
        print(f'{different} different answers')
        sys.exit(bool(different))
    elif mode=='report':report()
    else:sys.exit(__doc__)

if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else '')
