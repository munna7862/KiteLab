'use strict';
// Row-wise int8 weight export from evaluate.py, with floating-point arithmetic.
class LocalGPT {
 constructor(bundle){
  this.info=bundle.info;
  this.c=this.info.config;
  this.w={};
  for(const [name,value] of Object.entries(bundle.weights)){
    if(typeof value[1]==='string'){
      const raw=atob(value[1]),m=value[0].length,n=raw.length/m;
      const out=new Float32Array(raw.length);
      for(let i=0;i<out.length;i++){
        const b=raw.charCodeAt(i);
        out[i]=(b>=128?b-256:b)*value[0][Math.floor(i/n)];
      }
      this.w[name]=out;
    }else this.w[name]=Float32Array.from(value);
  }
  this.t=this.info.tokenizer;
  if(!this.t.chars){
    this.bytes=Array.from({length:262},(_,i)=>[i-6]);
    this.merge=new Map();
    for(const [a,b] of this.t.merges){
      this.merge.set(a*1024+b,this.bytes.length);
      this.bytes.push([...this.bytes[a],...this.bytes[b]]);
    }
  }
 }
 encode(text){
  if(this.t.chars)return Array.from(text,c=>this.t.chars.indexOf(c)+7);
  const ids=[];
  for(const word of text.match(/ ?[\p{L}\p{N}_]+| ?[^\p{L}\p{N}_\s]|\s/gu)||[]){
    let row=Array.from(new TextEncoder().encode(word),i=>i+6);
    while(row.length>1){
      let best=Infinity;
      for(let i=1;i<row.length;i++)best=Math.min(best,this.merge.get(row[i-1]*1024+row[i])??Infinity);
      if(!Number.isFinite(best))break;
      const [a,b]=this.t.merges[best-262],next=[];
      for(let i=0;i<row.length;i++){
        if(row[i]===a&&row[i+1]===b){next.push(best);i++}else next.push(row[i]);
      }
      row=next;
    }
    ids.push(...row);
  }
  return ids;
 }
 decode(ids){
  if(this.t.chars)return ids.map(i=>i===6?'�':this.t.chars[i-7]||'').join('');
  return new TextDecoder().decode(Uint8Array.from(ids.flatMap(i=>this.bytes[i])));
 }
 label(id){return ['<pad>','<bos>','<end>','<user>','<assistant>','<system>'][id]??this.decode([id])}
 prompt(text,history,system){
  const ids=[1];
  if(this.info.chat){
    if(system)ids.push(5,...this.encode(system));
    for(const [q,a] of history)ids.push(3,...this.encode(q),4,...this.encode(a),2);
    ids.push(3,...this.encode(text),4);
  }else ids.push(...this.encode(text));
  return ids;
 }
 linear(x,k){
  const w=this.w[k+'.weight'],n=x.length,y=new Float32Array(w.length/n);
  for(let i=0;i<y.length;i++){
    let s=0;
    for(let j=0;j<n;j++)s+=x[j]*w[i*n+j];
    y[i]=s;
  }
  return y;
 }
 norm(x,k){
  const a=this.w[k+'.weight'],b=this.w[k+'.bias'];
  const mu=b?x.reduce((s,v)=>s+v,0)/x.length:0;
  const sd=Math.sqrt(x.reduce((s,v)=>s+(v-mu)**2,0)/x.length+(b?1e-5:1e-6));
  return x.map((v,i)=>(v-mu)*a[i]/sd+(b?b[i]:0));
 }
 step(id,cache,position){
  const {width:d,depth,modern}=this.c,span=d/4;
  let x=this.w['emb.weight'].slice(id*d,id*d+d);
  if(!modern)for(let i=0;i<d;i++)x[i]+=this.w['pos.weight'][position*d+i];
  this.maps=[];
  for(let l=0;l<depth;l++){
    const k='layers.'+l+'.';
    const qkv=this.linear(this.norm(x,k+'n1'),k+'qkv');
    if(modern)for(let i=0;i<2*d;i+=2){
      const theta=position*10000**(-(i%span)/span),u=qkv[i],v=qkv[i+1];
      qkv[i]=u*Math.cos(theta)-v*Math.sin(theta);
      qkv[i+1]=u*Math.sin(theta)+v*Math.cos(theta);
    }
    const memory=cache[l]??=[];
    memory.push(qkv);
    const result=new Float32Array(d),heads=[];
    for(let start=0;start<d;start+=span){
      const scores=memory.map(p=>{
        let sum=0;
        for(let j=start;j<start+span;j++)sum+=qkv[j]*p[j+d];
        return sum/Math.sqrt(span);
      });
      const peak=Math.max(...scores),exps=scores.map(s=>Math.exp(s-peak)),sum=exps.reduce((a,b)=>a+b);
      const a=exps.map(e=>e/sum);
      heads.push(a);
      memory.forEach((p,t)=>{for(let j=start;j<start+span;j++)result[j]+=a[t]*p[j+2*d]});
    }
    this.maps.push(heads);
    const proj=this.linear(result,k+'proj');
    x=x.map((v,i)=>v+proj[i]);
    const z=this.linear(this.norm(x,k+'n2'),k+'up');
    const hidden=modern?z.slice(0,z.length/2).map((v,i)=>v/(1+Math.exp(-v))*z[i+z.length/2]):
      z.map(v=>.5*v*(1+Math.tanh(.79788456*(v+.044715*v**3))));
    const ff=this.linear(hidden,k+'down');
    x=x.map((v,i)=>v+ff[i]);
  }
  return this.linear(this.norm(x,'norm'),'head');
 }
 start(ids){
  this.cache=[];this.prefix=ids.slice(-this.c.context);
  this.prefix.forEach((id,i)=>this.scores=this.step(id,this.cache,i));
 }
 append(id,cached){
  if(!cached||this.prefix.length===this.c.context)return this.start([...this.prefix,id]);
  this.scores=this.step(id,this.cache,this.prefix.length);
  this.prefix.push(id);
 }
 pick(temp,k,p){
  const pairs=Array.from(this.scores,(score,id)=>({id,score})).filter(a=>a.id===2||a.id>=6).sort((a,b)=>b.score-a.score);
  if(!temp)return pairs[0].id;
  const a=k?pairs.slice(0,k):pairs;
  let sum=0;
  for(const t of a)sum+=t.p=Math.exp((t.score-a[0].score)/temp);
  let mass=0;
  for(const t of a){mass+=t.p;if(mass>=p*sum)break}
  let r=Math.random()*mass;
  return (a.find(t=>(r-=t.p)<=0)||a[0]).id;
 }
}
if(typeof module!=='undefined')module.exports=LocalGPT;
