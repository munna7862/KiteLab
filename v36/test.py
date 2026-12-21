"""Run with python test.py inside the lesson. Existing checkpoints and results are never changed."""
import json, re, shutil, tempfile, threading
from pathlib import Path
import torch
import data as rows_module
import experiment, questions
from evaluate import greedy, int8_model
from model import ASSIST, prompt
from score import answers, exact, grade, lenient
from train import PRESETS, ROOT, collate, data, evaluate, load, read, train

def test_questions():
    assert questions.check()==[]
    final=questions.read('final')
    fair=rows_module.variant('all',ROOT)
    row=next(r for r in final if r['type']=='two-facts')
    # The guards must fail when something is wrong, not only pass when it is right.
    planted=lambda q:fair+json.dumps(dict(instruction=q,answer='x'))+'\n'
    assert questions.leaks(planted(row['instruction']),final,[])==['question is in training: '+row['instruction']]
    assert any('wording' in x for x in questions.leaks(planted('Lina has a red kite. Who owns the kite?'),final,[]))
    assert questions.leaks(planted('Hugo has a red kite.'),[],questions.reserved('final'))==['reserved word is in training: Hugo']
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        for f in ('dev.jsonl','final.jsonl','questions.lock.json','train.txt','train-v35.jsonl'):shutil.copyfile(ROOT/f,d/f)
        text=(d/'final.jsonl').read_text(encoding='utf8')
        (d/'final.jsonl').write_text(text.replace('"red."','"blue."',1),encoding='utf8')
        assert 'final.jsonl changed after it was frozen' in questions.check(d)

def test_grader():
    assert exact('red.','red.') and not exact('red.','Red')
    assert lenient('red.','Red') and lenient('red.',' red. ') and not lenient('red.','blue.') and not lenient('red.','')
    sample=questions.read('dev')
    perfect=grade(sample,[r['answer'] for r in sample])
    assert perfect['overall']==perfect['overall_lenient']==1 and perfect['needless_unknown']==0
    silent=grade(sample,['unknown.']*len(sample))
    assert abs(silent['overall']-1/len(questions.SCORED))<1e-9
    assert silent['needless_unknown']==silent['answerable']

def test_results():
    """Recount every published number from the stored answers."""
    dev,final=experiment.saved('dev'),experiment.saved('final')
    name=experiment.best(dev)
    expected=dict(dev={(v,'learning',s) for v in rows_module.VARIANTS for s in experiment.SEEDS},
                  final={(v,p,s) for p in PRESETS for v in ('control',name) for s in experiment.SEEDS})
    for results,kind in ((dev,'dev'),(final,'final')):
        assert {(r['variant'],r['preset'],r['seed']) for r in results['runs']}==expected[kind] and len(results['runs'])==len(expected[kind])
        for r in results['runs']:
            for key,value in grade(questions.read(kind),r['answers']).items():assert r[key]==value,(kind,r['variant'],r['seed'],key)
    readme=(ROOT/'README.md').read_text(encoding='utf8')
    built=experiment.tables()
    for block in built.values():assert experiment.markdown(block) in readme,'Run python experiment.py report'
    assert json.loads(re.sub(r'^const results=|;\s*$','',(ROOT/'results.js').read_text(encoding='utf8')))==built
    assert (ROOT/'train.jsonl').read_text(encoding='utf8')==rows_module.variant(name,ROOT)
    return name,final

def test_included_models(name,final):
    splits=[set(read(ROOT/(key+'.jsonl')).splitlines()) for key in ('train','valid','test')]
    assert not (splits[0]&splits[1] or splits[0]&splits[2] or splits[1]&splits[2])
    for preset in PRESETS:
        net,tok,state=load(ROOT/f'model-{preset}.pt')
        assert state['seed']==experiment.SHIPPED_SEED and state['parameters']==sum(p.numel() for p in net.parameters())
        assert tok.decode(tok.encode('café 🪁'))=='café 🪁'
        # The included weights must reproduce their row of the published final table.
        stored=next(r for r in final['runs'] if (r['variant'],r['preset'],r['seed'])==(name,preset,state['seed']))
        assert answers(net,tok,questions.read('final'))==stored['answers']
        ids=prompt(tok,'Maya has a red kite.',True)
        x=torch.tensor([ids])
        with torch.no_grad():
            full=net(x)[0]
            prefix,cache,_=net(x[:,:-1])
            last=net(x[:,-1:],cache)[0]
            assert torch.allclose(prefix,full[:,:-1],atol=2e-5) and torch.allclose(last,full[:,-1:],atol=2e-5)
            assert torch.isfinite(int8_model(net)(x)[0]).all()
        rows=data(tok,read(ROOT/'test.jsonl'),True,net.context)
        meta=json.loads((ROOT/f'evaluation-{preset}.json').read_text(encoding='utf8'))
        assert abs(evaluate(net,rows)-meta['loss']['test'])<.001
        for seq,start in rows:
            assert seq[start]==ASSIST and not collate([(seq,start)])[1][0,:start].any()
        assert greedy(net,tok,'Maya has a red kite. Who has the kite?',True)=='Maya.'

def test_training():
    """Same seed, same weights, with or without a pause. A different seed differs."""
    def weights(path):return load(path)[2]['weights']
    same=lambda a,b:all(torch.equal(a[k],b[k]) for k in a)
    with tempfile.TemporaryDirectory() as d:
        d=Path(d)
        for f in ('train.jsonl','valid.jsonl','base-learning.pt'):shutil.copyfile(ROOT/f,d/f)
        options=dict(preset='learning',steps=4,folder=d,version=36)
        train(**options,seed=2)
        first=weights(d/'model-learning.pt')
        train(**options,seed=1)
        assert not same(first,weights(d/'model-learning.pt'))
        event=threading.Event()
        event.set()
        assert train(**options,slot='practice',stop=event,seed=2)=='paused'
        # Resume must continue with the seed of the interrupted run, not the default.
        train(**options,slot='practice',resume=True)
        assert same(first,weights(d/'practice-learning.pt'))

if __name__=='__main__':
    test_questions()
    test_grader()
    name,final=test_results()
    test_included_models(name,final)
    test_training()
    print('PASS 36 questions, grader, published results, both presets and exact restart')
