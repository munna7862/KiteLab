"""Run python train.py from any folder. Replaces only the local model and its exports."""
import json, time
from pathlib import Path
from model import *

HERE=Path(__file__).resolve().parent
V=int(HERE.name[1:])
STAGE=min(V,21)

def run(shape,steps,stem='model'):
    torch.manual_seed(123)
    net=Decoder(*shape)
    if STAGE==21:
        net.load_state_dict(torch.load(HERE/'base.pt',map_location='cpu',weights_only=True))
    r=random.Random(94080)
    test=[example(r,STAGE) for _ in range(400)]
    before=score(net,test)
    start=time.perf_counter()
    history=optimize(net,STAGE,steps)
    elapsed=time.perf_counter()-start
    hits=score(net,test)
    stats=dict(shape=shape,steps=steps,seconds=round(elapsed,2),weights=sum(p.numel() for p in net.parameters()),
               bytes=sum(p.numel()*p.element_size() for p in net.parameters()),before=before,hits=hits,n=len(test),history=history)
    print(V,stem,stats,flush=True)
    torch.save(net.state_dict(),HERE/(stem+'.pt'))
    (HERE/(stem+'.json')).write_text(json.dumps(stats,indent=2))
    data={'stats':stats,'labels':LABELS,'vocab':VOCAB,'params':{k:t.tolist() for k,t in net.state_dict().items()}}
    (HERE/(stem+'.js')).write_text('const '+stem+'Data='+json.dumps(data,separators=(',',':'))+';')

if __name__=='__main__':
    run((32,4),{17:450,18:450,19:650,20:1100,21:1800}[STAGE])
    if V==17:
        run((64,6),450,'medium')

