"""Checkpoint comparison, memorization probes and compact offline exports."""
import math, time, base64, io, statistics, warnings
from train import *
from model import generate,prompt

def greedy(net,tok,text,chat=False,history=(),**kw):
    return next_text(generate(net,tok,prompt(tok,text,chat,history),**kw))

def next_text(stream):
    answer=''
    for _,answer in stream:pass
    return answer

def int8_model(net):
    from torch.ao.quantization import quantize_dynamic
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return quantize_dynamic(net,{torch.nn.Linear},dtype=torch.qint8)

@torch.no_grad()
def speed(net,tok,chat,cached):
    ids=prompt(tok,'Maya has a red kite. What color is the kite?',chat)
    # Fixed token stream so each backend does the same work even after an end marker.
    ids=ids[-24:]
    tail=(tok.encode(' the sky is blue. ')*16)[:16]
    times=[]
    for rep in range(4):
        recent=ids.copy()
        past=None
        start=time.perf_counter()
        for t in tail:
            _,state,_=net(torch.tensor([recent if past is None else recent[-1:]]),past)
            if cached:past=state
            recent.append(t)
        if rep:times.append(time.perf_counter()-start)
    return round(len(tail)/statistics.median(times),1)

def inspect(path,folder,version):
    net,tok,state=load(path)
    chat=state['chat']
    split='.jsonl' if chat else '.txt'
    report={k:v for k,v in state.items() if k!='weights'}
    report['loss']={}
    for key in ['train','valid','test']:
        samples=data(tok,read(folder/(key+split)),chat,net.context)
        report['loss'][key]=evaluate(net,samples)
    report['perplexity']=math.exp(min(report['loss']['test'],30))
    report['examples']=[]
    if chat:
        for group in ['train','test']:
            examples=[json.loads(line) for line in read(folder/(group+split)).splitlines()]
            if group=='train':examples=examples[:80]
            hits=0
            for e in examples:
                guess=greedy(net,tok,e['instruction'],True,history=e.get('history',()),limit=48)
                hits+=guess==e['answer']
                report['examples'].append([group,' '.join(q+' '+a for q,a in e.get('history',[]))+' '+e['instruction'],e['answer'],guess])
            report[group+'Hits']=[hits,len(examples)]
        print(version,state['preset'],report['testHits'],greedy(net,tok,'Maya has a red kite. What color is the kite?',True),greedy(net,tok,'What is the capital of France?',True))
    else:
        for group in ['train','test']:
            lines=read(folder/(group+'.txt')).splitlines()[:12]
            for s in lines:
                words=s.split()
                start=' '.join(words[:3])
                guess=greedy(net,tok,start,limit=24)
                report['examples'].append([group,start,s,start+guess])
    if version>=33:
        import torch
        quant=int8_model(net)
        report['speed']=[speed(net,tok,True,False),speed(net,tok,True,True),speed(quant,tok,True,True)]
        report['sizes']=[]
        for model in (net,quant):
            buf=io.BytesIO()
            torch.save(model.state_dict(),buf)
            report['sizes'].append(buf.tell())
        report['int8loss']=evaluate(quant,samples)
        print('speed',report['speed'],'bytes',report['sizes'])
    return report

def pack(net):
    # Weight-only row-wise int8 for the offline JS viewer. Scales are floats.
    packed={}
    for name,w in net.state_dict().items():
        if w.ndim==1:packed[name]=w.tolist()
        else:
            scale=w.abs().amax(1).clamp_min(1e-12)/127
            raw=(w/scale[:,None]).round().clamp(-127,127).to(torch.int8)
            packed[name]=[scale.tolist(),base64.b64encode(raw.numpy().tobytes()).decode()]
    return packed

def export(folder=ROOT,version=VERSION):
    models={}
    for preset in PRESETS:
        path=folder/f'model-{preset}.pt'
        info=inspect(path,folder,version)
        (folder/f'evaluation-{preset}.json').write_text(json.dumps(info,indent=2),encoding='utf8')
        models[preset]=dict(info=info,weights=pack(load(path)[0]))
    (folder/'checkpoints.js').write_text('const checkpoints='+json.dumps(models,separators=(',',':'))+';',encoding='utf8')

if __name__=='__main__':export()

