"""Training and exact restart. Run python train.py --help."""
from pathlib import Path
import json, math, time, argparse, shutil
import torch
from torch.utils.data import DataLoader
from model import GPT, Tokenizer, config, BOS, END, USER, ASSIST, PAD
from torch.nn.functional import cross_entropy
ROOT=Path(__file__).resolve().parent
VERSION=int(ROOT.name[1:]) if ROOT.name.startswith("v") else 26
PRESETS=('learning','experimental')
DEFAULTS={26:220,27:220,28:220,29:220,30:200,31:450}
def read(path):
    return path.read_text(encoding='utf-8-sig').strip()

def data(tok,text,chat,context):
    rows=[]
    for line in text.splitlines():
        if not line.strip():continue
        if chat:
            item=json.loads(line)
            prefix=[BOS]
            for q,a in item.get('history',[]):
                prefix += [USER]+tok.encode(q)+[ASSIST]+tok.encode(a)+[END]
            prefix += [USER]+tok.encode(item['instruction'])+[ASSIST]
            ids=prefix+tok.encode(item['answer'])+[END]
            if len(ids)>context+1:raise ValueError('Instruction exceeds model context')
            rows.append((ids,len(prefix)-1))
        else:
            ids=[BOS]+tok.encode(line)+[END]
            for i in range(0,len(ids)-1,context):
                rows.append((ids[i:i+context+1],0))
    if not rows:raise ValueError('Empty data')
    return rows

def collate(rows):
    n=max(len(ids)-1 for ids,_ in rows)
    x=[];y=[]
    for ids,start in rows:
        pad=[PAD]*(n+1-len(ids))
        x.append(ids[:-1]+pad)
        y.append([PAD]*start+ids[start+1:]+pad)
    return torch.tensor(x),torch.tensor(y)

def objective(net,x,y,reduction='mean'):
    return cross_entropy(net(x)[0].flatten(0,1),y.flatten(),ignore_index=PAD,reduction=reduction)

@torch.no_grad()
def evaluate(net,rows):
    total=count=0
    for x,y in DataLoader(rows,batch_size=16,collate_fn=collate):
        total+=objective(net,x,y,'sum').item()
        count+=int((y!=PAD).sum())
    return total/count

def load(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    net=GPT(**state['config'])
    net.load_state_dict(state['weights'])
    return net.eval(),Tokenizer(state['tokenizer']),state

def atomic(state,path):
    temp=path.with_suffix('.tmp')
    torch.save(state,temp)
    temp.replace(path)

def train(preset,steps=None,resume=False,custom='',slot='model',progress=None,stop=None,folder=ROOT,version=VERSION,seed=1):
    assert preset in PRESETS and slot in ('model','practice')
    chat=version>=32
    ext='.jsonl' if chat else '.txt'
    path=folder/(slot+'-'+preset+'.pt')
    backup=folder/('resume-'+slot+'-'+preset+'.pt')
    torch.manual_seed(123)
    start=0
    history=[]
    elapsed=0.
    tokens=0
    steps=steps or DEFAULTS.get(version,1400)
    if resume:
        net,tok,old=load(backup)
        cfg=old['config']
        start,steps=old['step'],old['steps']
        elapsed,tokens,history=old['seconds'],old['tokens'],old['history']
        custom,seed=old['custom'],old['seed']
        if start>=steps:raise ValueError('Run already finished')
    text=custom.strip() or read(folder/('train'+ext))
    if not resume:
        if chat:
            net,tok,base=load(folder/('base-'+preset+'.pt'))
            cfg=base['config']
        else:
            tok=Tokenizer.fit(text,chars=version==26)
            cfg=config(version,preset,tok.size)
            net=GPT(**cfg)
    rows=data(tok,text,chat,net.context)
    val=data(tok,read(folder/('valid'+ext)),chat,net.context)
    if custom.strip():
        # Compare practice runs with a fixed reference set even for custom input.
        if not chat and version==26:val=rows[:min(32,len(rows))]
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    if resume:opt.load_state_dict(old['optimizer'])
    acc=2 if version>=29 else 1
    micro=6 if acc==2 else 12
    # Index by global update so pause/resume reproduces the same minibatches.
    stream=torch.Generator().manual_seed(seed)
    indices=torch.randint(len(rows),(steps,acc,micro),generator=stream)
    if not start:history.append([0,None,evaluate(net,val)])
    net.train()
    begin=time.perf_counter()
    rate=.003 if cfg['width']<100 else .0017
    if chat:rate*=.72
    for i in range(start,steps):
        if version>=29:
            warm=min(30,max(1,steps//10))
            factor=min(1,(i+1)/warm)*(.15+.85*(1+math.cos(math.pi*i/steps))/2)
            opt.param_groups[0]['lr']=rate*factor
        else:opt.param_groups[0]['lr']=rate
        opt.zero_grad(set_to_none=True)
        total=0.
        for batch in indices[i]:
            x,y=collate([rows[j] for j in batch.tolist()])
            tokens+=int((y!=PAD).sum())
            loss=objective(net,x,y)/acc
            loss.backward()
            total+=loss.item()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        step=i+1
        paused=stop is not None and stop.is_set() and step<steps
        if step%max(1,steps//10)==0 or step==steps or paused:
            history.append([step,total,evaluate(net,val)])
        if progress:progress(step,steps,total,history)
        if step==steps or paused or step%100==0:
            state=dict(config=cfg,tokenizer=tok.spec,weights=net.state_dict(),step=step,steps=steps,chat=chat,
                       seconds=elapsed+time.perf_counter()-begin,tokens=tokens,history=history,seed=seed,
                       parameters=sum(p.numel() for p in net.parameters()),version=version,preset=preset)
            if paused or step<steps or slot=='practice':
                atomic(dict(state,optimizer=opt.state_dict(),custom=custom),backup)
            if paused:return 'paused'
    atomic(state,path)
    info={k:v for k,v in state.items() if k not in ['tokenizer','weights']}
    path.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(version,preset,step,state['parameters'],round(state['seconds'],1),round(history[-1][-1],4),flush=True)
    return 'finished'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preset',choices=PRESETS,default='learning')
    p.add_argument('--steps',type=int)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dataset',type=Path)
    p.add_argument('--replace-demo',action='store_true')
    p.add_argument('--seed',type=int,default=1,help='Order of the training batches')
    args=p.parse_args()
    train(args.preset,args.steps,args.resume,read(args.dataset) if args.dataset else '',
          'model' if args.replace_demo else 'practice',seed=args.seed)

