import json, random
from pathlib import Path
import torch
from model import batch, infer, example, score
from ask import load, answer, V, ROOT

def test():
    net=load()
    stats=json.loads((ROOT/'model.json').read_text())
    assert stats['weights']==sum(t.numel() for t in net.parameters())
    rng=random.Random(94080)
    validation=[example(rng,min(21,V)) for _ in range(400)]
    assert score(net,validation)==stats['hits']
    assert stats['hits']>=360
    if V==17:
        assert score(load('medium'),validation)>=360
    # Padding and causal invariance.
    a=(['Maya has a red kite.'],"What color is Maya's kite?")
    b=(['Leo has a blue kite.','Sam has a red ball.'],"Who has a red ball?")
    with torch.no_grad():
        single=net(*batch([a]))[0][0]
        joint=net(*batch([a,b]))[0][0]
        assert torch.allclose(single,joint,atol=1e-4)
        _,maps=net.blocks[0](torch.randn(1,4,32),torch.ones(4,4,dtype=torch.bool).triu(1))
        assert not maps.triu(1).any()
    demo=json.loads((ROOT/'demo.json').read_text())
    res=answer(net,*demo[:2])
    assert res['answer']==demo[2],res
    if V>=22:
        scene='Maya has a red kite. Maya gives her kite to Sam. Sam gives his kite to David.'
        assert answer(net,scene,"What color is David's kite?")['answer']=='red'
    if V>=23:
        assert answer(net,'Sam has a red kite. Sam has a blue kite.',a[1].replace('Maya','Sam'))['answer']=='unknown'
        assert answer(net,a[0][0],"What color is Leo's kite?")['answer']=='unknown'
    if V>=24:
        assert answer(net,'Maya has a blue ball. Sam has a red book.',"What color is Sam's book?")['answer']=='red'
    if V==25:
        assert answer(net,demo[0],"What about David?",demo[1])['answer']=='blue'
    print('PASS V',V,res['answer'],stats['hits'],'/400')

if __name__=='__main__':test()
