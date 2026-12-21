"""Run with python test.py inside a lesson. No edits to existing checkpoints."""
import tempfile, threading, shutil, sys
from train import *
from model import generate,prompt,ASSIST
from evaluate import greedy,int8_model

def verify(folder=ROOT,version=VERSION):
    chat=version>=32
    ext='.jsonl' if chat else '.txt'
    splits=[set(read(folder/(key+ext)).splitlines()) for key in ('train','valid','test')]
    assert not (splits[0]&splits[1] or splits[0]&splits[2] or splits[1]&splits[2])
    for preset in PRESETS:
        net,tok,state=load(folder/f'model-{preset}.pt')
        assert state['parameters']==sum(p.numel() for p in net.parameters())
        assert tok.decode(tok.encode('Maya has a red kite.'))=='Maya has a red kite.'
        if version>=27:assert tok.decode(tok.encode('café 🪁'))=='café 🪁'
        ids=prompt(tok,'Maya has a red kite.',chat)
        x=torch.tensor([ids])
        with torch.no_grad():
            full=net(x)[0]
            prefix,cache,_=net(x[:,:-1])
            last=net(x[:,-1:],cache)[0]
            assert torch.allclose(prefix,full[:,:-1],atol=2e-5)
            assert torch.allclose(last,full[:,-1:],atol=2e-5)
            if version>=33:
                assert torch.isfinite(int8_model(net)(x)[0]).all()
        rows=data(tok,read(folder/('test'+ext)),chat,net.context)
        meta=json.loads((folder/f'evaluation-{preset}.json').read_text(encoding='utf8'))
        assert abs(evaluate(net,rows)-meta['loss']['test'])<.001
        if chat:
            for seq,start in rows:
                assert seq[start]==ASSIST
                assert not collate([(seq,start)])[1][0,:start].any()
            assert greedy(net,tok,'Maya has a red kite. What color is the kite?',True)=='red.'
            if version>=35:
                a=greedy(net,tok,'Maya has a red kite. Who has the kite?',True)
                assert a=='Maya.',a
                assert greedy(net,tok,'What color is it?',True,history=[('Maya has a red kite. Who has the kite?',a)])=='red.'
    if version>=29:
        # Interrupt after an update and compare every final weight with an uninterrupted run.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for f in ['train'+ext,'valid'+ext]+(['base-learning.pt'] if chat else []):
                shutil.copyfile(folder/f,root/f)
            options=dict(preset='learning',steps=4,folder=root,version=version)
            train(**options)
            event=threading.Event()
            event.set()
            assert train(**options,slot='practice',stop=event)=='paused'
            train(**options,slot='practice',resume=True)
            a=load(root/'model-learning.pt')[2]['weights']
            b=load(root/'practice-learning.pt')[2]['weights']
            assert all(torch.equal(a[k],b[k]) for k in a)
    print('PASS',version,'both presets')

if __name__=='__main__':verify()
