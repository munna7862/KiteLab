"""KiteLab · causal language model, tokenizer and incremental decoding."""
import math, re, random
from collections import Counter
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(3)
TAGS = ['<pad>', '<bos>', '<end>', '<user>', '<assistant>', '<system>']
PAD, BOS, END, USER, ASSIST, SYSTEM = range(6)

class Tokenizer:
    """Character vocabulary or byte BPE learned only from the training split."""
    def __init__(self, spec):
        self.spec = spec
        self.chars = spec.get('chars')
        if self.chars:
            self.lookup = {s:i+7 for i,s in enumerate(self.chars)}
            self.size = len(self.chars)+7
        else:
            self.parts = [b'']*6+[bytes([i]) for i in range(256)]
            self.rules = {}
            for a,b in spec['merges']:
                self.rules[a,b]=len(self.parts)
                self.parts.append(self.parts[a]+self.parts[b])
            self.size = len(self.parts)

    @staticmethod
    def split(text):
        return re.findall(r" ?\w+| ?[^\w\s]|\s", text)

    @staticmethod
    def merge(row,a,b,new):
        out=[]
        i=0
        while i<len(row):
            if i+1<len(row) and (row[i],row[i+1])==(a,b):
                out.append(new)
                i+=2
            else:
                out.append(row[i])
                i+=1
        return out

    @classmethod
    def fit(cls,text,chars=False,size=512):
        if chars:
            return cls({'chars':sorted(set(text))})
        freq=Counter(cls.split(text))
        seq={s:[i+6 for i in s.encode()] for s in freq}
        rules=[]
        for new in range(262,size):
            pairs=Counter()
            for s,row in seq.items():
                for pair in zip(row,row[1:]):
                    pairs[pair]+=freq[s]
            if not pairs: break
            (a,b),count=pairs.most_common(1)[0]
            if count<2:break
            rules.append([a,b])
            seq={s:cls.merge(row,a,b,new) for s,row in seq.items()}
        return cls({'merges':rules})

    def encode(self,text):
        if self.chars:
            return [self.lookup.get(c,6) for c in text]
        out=[]
        for word in self.split(text):
            row=[i+6 for i in word.encode()]
            while len(row)>1:
                best=min((self.rules.get(p,self.size) for p in zip(row,row[1:])),default=self.size)
                if best==self.size:break
                a,b=self.spec['merges'][best-262]
                row=self.merge(row,a,b,best)
            out.extend(row)
        return out

    def decode(self,ids):
        if self.chars:
            return ''.join(self.chars[i-7] if i>=7 else '�' for i in ids if i>=6)
        return b''.join(self.parts[i] for i in ids).decode('utf8','replace')

    def show(self,i):
        return TAGS[i] if i<6 else self.decode([i])

def config(version,preset,vocab):
    big=preset=='experimental'
    if version<30:
        width,depth,ctx=(64,3,128) if big else (32,2,96)
    else:
        width,depth,ctx=(144,4,256) if big else (80,3,128)
    return dict(width=width,depth=depth,context=ctx,vocab=vocab,modern=version>=28)

class RMSNorm(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(d))
    def forward(self,x):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*self.weight

def rotate(x,offset):
    """RoPE rotates pairs of query/key coordinates by their absolute position."""
    n,d=x.shape[-2:]
    theta=torch.outer(torch.arange(offset,offset+n,device=x.device).float(),
                      10000**(-torch.arange(0,d,2,device=x.device).float()/d))
    a,b=x[...,::2],x[...,1::2]
    c,s=theta.cos(),theta.sin()
    return torch.stack((a*c-b*s,a*s+b*c),dim=-1).flatten(-2)

class Block(nn.Module):
    def __init__(self,width,modern):
        super().__init__()
        self.modern=modern
        self.heads=4
        norm=RMSNorm if modern else nn.LayerNorm
        self.n1,self.n2=norm(width),norm(width)
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.proj=nn.Linear(width,width,bias=False)
        h=round(8*width/3/8)*8 if modern else 4*width
        self.up=nn.Linear(width,h*(2 if modern else 1),bias=False)
        self.down=nn.Linear(h,width,bias=False)

    def forward(self,x,past=None,inspect=False):
        b,n,d=x.shape
        offset=0 if past is None else past[0].size(2)
        q,k,v=self.qkv(self.n1(x)).view(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        if self.modern:q,k=rotate(q,offset),rotate(k,offset)
        if past is not None:
            k=torch.cat([past[0],k],dim=2)
            v=torch.cat([past[1],v],dim=2)
        # The cached path appends exactly one new token, which can see the entire prefix.
        a=F.scaled_dot_product_attention(q,k,v,is_causal=past is None)
        attention=None
        if inspect:
            attention=((q[:,:,-1:]@k.transpose(-1,-2))/math.sqrt(d//self.heads)).softmax(-1)[0,:,0].tolist()
        x=x+self.proj(a.transpose(1,2).reshape(b,n,d))
        z=self.up(self.n2(x))
        if self.modern:
            gate,value=z.chunk(2,-1)
            z=F.silu(gate)*value
        else:z=F.gelu(z)
        return x+self.down(z),(k,v),attention

class GPT(nn.Module):
    def __init__(self,width,depth,context,vocab,modern):
        super().__init__()
        self.context=context
        self.emb=nn.Embedding(vocab,width)
        self.pos=None if modern else nn.Embedding(context,width)
        self.layers=nn.ModuleList(Block(width,modern) for _ in range(depth))
        self.norm=(RMSNorm if modern else nn.LayerNorm)(width)
        self.head=nn.Linear(width,vocab,bias=False)
        for p in self.parameters():
            if p.ndim>1:nn.init.normal_(p,std=.025)

    def forward(self,ids,cache=None,inspect=False):
        offset=0 if cache is None else cache[0][0].size(2)
        if cache is not None and ids.size(1)!=1:raise ValueError('Append a single token.')
        if offset+ids.size(1)>self.context:raise ValueError('Context full.')
        x=self.emb(ids)
        if self.pos is not None:x=x+self.pos(torch.arange(offset,offset+ids.size(1)))
        new,att=[],[]
        for i,block in enumerate(self.layers):
            x,kv,a=block(x,None if cache is None else cache[i],inspect)
            new.append(kv)
            if inspect:att.append(a)
        return self.head(self.norm(x)),new,att

def prompt(tok,text,chat=False,history=(),system=''):
    ids=[BOS]
    if chat:
        if system:ids+=[SYSTEM]+tok.encode(system)
        for q,a in history:
            ids+=[USER]+tok.encode(q)+[ASSIST]+tok.encode(a)+[END]
        ids+=[USER]+tok.encode(text)+[ASSIST]
    else:ids+=tok.encode(text)
    return ids

def generate(net,tok,ids,limit=40,temp=0,top_k=12,top_p=1.,cached=True,seed=42):
    """Yield each new token and the decoded prefix. Cache is local to this call."""
    rng=torch.Generator().manual_seed(seed)
    cache=None
    ids=ids[-net.context:]
    output=[]
    for _ in range(limit):
        with torch.no_grad():
            x=ids if cache is None else ids[-1:]
            logits,state,_=net(torch.tensor([x]),cache)
            scores=logits[0,-1].clone()
            scores[[PAD,BOS,USER,ASSIST,SYSTEM]]=-torch.inf
            if temp<=0: token=int(scores.argmax())
            else:
                vals,order=torch.sort(scores/temp,descending=True)
                if top_k>0:vals[top_k:]=-torch.inf
                probs=vals.softmax(-1)
                probs[probs.cumsum(0)-probs>=top_p]=0
                token=int(order[torch.multinomial(probs,1,generator=rng).item()])
            if token==END:break
            output.append(token)
            ids.append(token)
            cache=state if cached and len(ids)<=net.context else None
            ids=ids[-net.context:]
        yield token,tok.decode(output)

