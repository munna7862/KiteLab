"""Small causal Transformer over statements. A token here represents a clause."""
import random, re, torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
NAMES = 'maya leo sam ava eli nora david john lina noor'.split()
COLORS = 'red blue green yellow orange purple'.split()
OBJECTS = 'kite ball bicycle book'.split()
VOCAB = ['<pad>', '<fact>', '<ask>'] + NAMES + OBJECTS + COLORS + ['what','which','color','is','who','owns','have','does','tell','me','the','of','find','shade','for','has']
INDEX = {w:i for i,w in enumerate(VOCAB)}
LABELS = COLORS + NAMES
def words(text):
    return re.findall('[a-z]+', text.lower())

def ids(sentence, question=False):
    # Keep the full question vocabulary. A fact contributes its content words.
    keep = INDEX if question else NAMES + OBJECTS + COLORS
    return [2 if question else 1] + [INDEX[w] for w in words(sentence) if w in keep]

def batch(examples):
    seqs = [[ids(f) for f in facts]+[ids(q, True)] for facts,q,*_ in examples]
    n = max(map(len,seqs))
    k = max(len(row) for s in seqs for row in s)
    padded = [[row+[0]*(k-len(row)) for row in s]+[[0]*k]*(n-len(s)) for s in seqs]
    return torch.tensor(padded), torch.tensor([len(s)-1 for s in seqs])

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d,d*3)
        self.out = nn.Linear(d,d)
        self.ff = nn.Sequential(nn.Linear(d,4*d),nn.ReLU(),nn.Linear(4*d,d))
        self.heads = 4

    def forward(self,x,mask):
        b,n,d=x.shape
        q,k,v=self.qkv(self.ln1(x)).view(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        scores=(q@k.transpose(-1,-2))/(d//self.heads)**0.5
        weights=scores.masked_fill(mask,-torch.inf).softmax(-1)
        value=(weights@v).transpose(1,2).reshape(b,n,d)
        x=x+self.out(value)
        return x+self.ff(self.ln2(x)),weights

class Decoder(nn.Module):
    def __init__(self,d=32,depth=4):
        super().__init__()
        self.shape=(d,depth)
        self.embed=nn.Embedding(len(VOCAB),d,padding_idx=0)
        self.blocks=nn.ModuleList(Block(d) for _ in range(depth))
        self.norm=nn.LayerNorm(d)
        self.head=nn.Linear(d,len(LABELS))
        # Start with shared similarity features, then optimize Q and K separately.
        with torch.no_grad():
            self.blocks[0].qkv.weight[d:2*d].copy_(self.blocks[0].qkv.weight[:d])

    def forward(self,token_ids,last):
        x=self.embed(token_ids).sum(2)
        n=x.size(1)
        pad=token_ids[:,:,0].eq(0)
        mask=torch.ones(n,n,dtype=torch.bool).triu(1) | pad[:,None,None,:]
        for i,layer in enumerate(self.blocks):
            x,att=layer(x,mask)
            if i==0:
                first=att[torch.arange(len(x)),0,last]
        final=x[torch.arange(len(x)),last]
        return self.head(self.norm(final)),first

def example(r,stage):
    count=2 if stage<19 else r.randint(1,6)
    people=r.sample(NAMES,count)
    objects=['kite']*count if stage<20 else r.choices(OBJECTS,k=count)
    if stage>=20 and count>=2 and r.random()<.65:
        people[1]=people[0]
        objects[1]=r.choice([o for o in OBJECTS if o!=objects[0]])
    colors=r.sample(COLORS,count)
    facts=[f'{p} has a {c} {o}.' for p,c,o in zip(people,colors,objects)]
    j=r.randrange(count)
    p,c,o=people[j],colors[j],objects[j]
    q=f"What color is {p}'s {o}?"
    answer=c
    if stage>=21:
        q=r.choice([q,f"Which color is {p}'s {o}?",f'What color {o} does {p} have?',
                    f'Tell me the shade of the {o} for {p}.',f'Find the color of {p} {o}.'])
        if r.random()<.35:
            q=r.choice([f'Who owns the {c} {o}?',f'Who has a {c} {o}?'])
            answer=p
    return facts,q,answer,j

@torch.no_grad()
def infer(net,examples):
    net.eval()
    pred,att=net(*batch(examples))
    probs=pred.softmax(-1)
    return [(LABELS[int(p.argmax())],float(p.max()),a[:len(e[0])].tolist())
            for p,a,e in zip(probs,att,examples)]

def score(net,examples):
    return sum(p[0]==e[2] for p,e in zip(infer(net,examples),examples))

def optimize(net,stage,steps,seed=732):
    net.train()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    rng=random.Random(seed)
    history=[]
    for step in range(steps):
        samples=[example(rng,stage) for _ in range(48)]
        x,last=batch(samples)
        y=torch.tensor([LABELS.index(e[2]) for e in samples])
        logits,att=net(x,last)
        loss=F.cross_entropy(logits,y)
        if stage==17:
            target=torch.tensor([e[3] for e in samples])
            loss=loss+.35*F.nll_loss(att.clamp_min(1e-9).log(),target)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step%(max(steps//10,1))==0 or step==steps-1:
            history.append([step+1,round(float(loss.detach()),5)])
    return history

