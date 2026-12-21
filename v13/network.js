'use strict';
// Tiny sequence network. Every operation records its own backward pass.
// Matrices use flat row-major storage, with a matching gradient buffer.
const Tiny = (() => {
  const width=16;
  function tensor(n,d) {
    return {n,d,x:new Float64Array(n*d),g:new Float64Array(n*d)};
  }
  function create(vocab,length,depth,seed=123,heads=1,norm=false) {
    const params={};
    function parameter(key,n,d,gain) {
      const t=tensor(n,d);
      t.m=new Float64Array(n*d);
      t.v=new Float64Array(n*d);
      for(let i=0;i<t.x.length;i++){
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        t.x[i]=(seed/2147483648-1)*gain;
      }
      params[key]=t;
    }
    parameter('word',vocab,width,.35);
    parameter('position',length,width,.35);
    for(let l=0;l<depth;l++){
      for(const name of ['q','k','v','projection']) parameter(name+l,width,width,.35);
      if(depth>1){
        parameter('expand'+l,width,width*2,.3);
        parameter('reduce'+l,width*2,width,.2);
      }
    }
    parameter('head',width,vocab,.35);
    return {params,heads,norm,depth,steps:0};
  }
  function multiply(a,b,tape) {
    const c=tensor(a.n,b.d);
    for(let i=0;i<a.n;i++)for(let k=0;k<a.d;k++){
      const v=a.x[i*a.d+k];
      for(let j=0;j<b.d;j++) c.x[i*b.d+j]+=v*b.x[k*b.d+j];
    }
    tape.push(()=>{
      for(let i=0;i<a.n;i++)for(let k=0;k<a.d;k++){
        const u=i*a.d+k;
        let grad=0;
        for(let j=0;j<b.d;j++){
          const g=c.g[i*b.d+j];
          grad+=g*b.x[k*b.d+j];
          b.g[k*b.d+j]+=a.x[u]*g;
        }
        a.g[u]+=grad;
      }
    });
    return c;
  }
  function add(a,b,tape) {
    const c=tensor(a.n,a.d);
    for(let i=0;i<c.x.length;i++) c.x[i]=a.x[i]+b.x[i];
    tape.push(()=>{
      for(let i=0;i<c.x.length;i++){a.g[i]+=c.g[i]; b.g[i]+=c.g[i];}
    });
    return c;
  }
  function activate(a,tape) {
    const b=tensor(a.n,a.d);
    for(let i=0;i<a.x.length;i++) b.x[i]=Math.tanh(a.x[i]);
    tape.push(()=>{
      for(let i=0;i<a.x.length;i++) a.g[i]+=b.g[i]*(1-b.x[i]**2);
    });
    return b;
  }
  function softmax(xs) {
    const top=Math.max(...xs);
    const exp=xs.map(x=>Math.exp(x-top));
    const sum=exp.reduce((a,b)=>a+b);
    return exp.map(v=>v/sum);
  }
  function normalize(a,tape){
    // Per-token layer normalization without affine gain or bias.
    const b=tensor(a.n,a.d), inv=[];
    for(let i=0;i<a.n;i++){
      const start=i*a.d;
      let sum=0,ss=0;
      for(let k=start;k<start+a.d;k++){sum+=a.x[k];ss+=a.x[k]**2;}
      const mean=sum/a.d;
      inv[i]=1/Math.sqrt(ss/a.d-mean*mean+1e-5);
      for(let k=start;k<start+a.d;k++)b.x[k]=(a.x[k]-mean)*inv[i];
    }
    tape.push(()=>{
      for(let i=0;i<a.n;i++){
        const start=i*a.d;
        let dy=0,dyx=0;
        for(let k=start;k<start+a.d;k++){dy+=b.g[k];dyx+=b.g[k]*b.x[k];}
        for(let k=start;k<start+a.d;k++)a.g[k]+=inv[i]*(b.g[k]-(dy+b.x[k]*dyx)/a.d);
      }
    });
    return b;
  }
  function attend(q,k,v,causal,tape,heads,hints) {
    const {n,d}=q, span=d/heads,scale=Math.sqrt(span),out=tensor(n,d),maps=[];
    for(let start=0;start<d;start+=span){
    const map=[];
    maps.push(map);
    for(let i=0;i<n;i++){
      const scores=[];
      for(let j=0;j<(causal?i+1:n);j++){
        let s=0;
        for(let h=start;h<start+span;h++) s+=q.x[i*d+h]*k.x[j*d+h];
        scores.push(s/scale);
      }
      const weights=softmax(scores);
      map.push(weights);
      for(let j=0;j<weights.length;j++)
        for(let h=start;h<start+span;h++) out.x[i*d+h]+=weights[j]*v.x[j*d+h];
    }
    tape.push(()=>{
      for(let i=0;i<n;i++){
        const weights=map[i];
        const da=weights.map((a,j)=>{
          let s=0;
          for(let h=start;h<start+span;h++){
            const g=out.g[i*d+h];
            s+=g*v.x[j*d+h];
            v.g[j*d+h]+=a*g;
          }
          return s;
        });
        const mean=da.reduce((s,g,j)=>s+g*weights[j],0);
        for(let j=0;j<weights.length;j++){
          let ds=weights[j]*(da[j]-mean)/scale;
            if(start===0 && hints[i]!==undefined)ds+=.25*(weights[j]-Number(j===hints[i]))/scale;
          for(let h=start;h<start+span;h++){
            q.g[i*d+h]+=ds*k.x[j*d+h];
            k.g[j*d+h]+=ds*q.x[i*d+h];
          }
        }
      }
    });
    }
    return {out,map:maps};
  }
  function run(net,ids,causal=true,targets=[],hints=[]) {
    const w=net.params,tape=[],maps=[];
    const input=tensor(ids.length,width);
    function eachIndex(fn){
      ids.forEach((id,i)=>{
        for(let j=0;j<width;j++)fn(i*width+j,id*width+j);
      });
    }
    eachIndex((u,v)=>input.x[u]=w.word.x[v]+w.position.x[u]);
    tape.push(()=>eachIndex((u,v)=>{
      w.word.g[v]+=input.g[u];
      w.position.g[u]+=input.g[u];
    }));
    let x=input;
    const linear=(a,key)=>multiply(a,w[key],tape);
    for(let l=0;l<net.depth;l++){
      const a=net.norm?normalize(x,tape):x;
      const {out,map}=attend(linear(a,'q'+l),linear(a,'k'+l),linear(a,'v'+l),causal,tape,net.heads,hints[l]||{});
      maps.push(map);
      x=add(x,linear(out,'projection'+l),tape);
      if(net.depth>1){
        const hidden=activate(linear(net.norm?normalize(x,tape):x,'expand'+l),tape);
        x=add(x,linear(hidden,'reduce'+l),tape);
      }
    }
    const logits=linear(net.norm?normalize(x,tape):x,'head');
    const probs=ids.map((_,i)=>softmax(Array.from(logits.x.subarray(i*logits.d,(i+1)*logits.d))));
    let loss=0;
    if(targets.length){
      for(const t of Object.values(w)) t.g.fill(0);
      for(const [i,y] of targets){
        loss-=Math.log(Math.max(1e-30,probs[i][y]))/targets.length;
        probs[i].forEach((p,j)=>logits.g[i*logits.d+j]=(p-Number(j===y))/targets.length);
      }
      hints.forEach((rows,l)=>{
        for(const [i,j] of Object.entries(rows))loss-=.25*Math.log(Math.max(1e-30,maps[l][0][i][j]));
      });
      for(let i=tape.length-1;i>=0;i--) tape[i]();
    }
    return {maps,probs,loss,ids:probs.map(row=>row.indexOf(Math.max(...row)))};
  }
  // Adam moments are saved so training can resume exactly.
  function update(net,rate=.004) {
    net.steps++;
    const lr=rate*Math.sqrt(1-.999**net.steps)/(1-.9**net.steps);
    for(const t of Object.values(net.params))for(let i=0;i<t.x.length;i++){
      const g=t.g[i];
      t.m[i]=.9*t.m[i]+.1*g;
      t.v[i]=.999*t.v[i]+.001*g*g;
      t.x[i]-=lr*t.m[i]/(Math.sqrt(t.v[i])+1e-8);
    }
  }
  function save(net) {
    const data={steps:net.steps};
    for(const [k,t] of Object.entries(net.params))
      data[k]=[...['x','m','v'].map(f=>Array.from(t[f]))];
    return data;
  }
  function load(net,data) {
    if(!Number.isSafeInteger(data?.steps)||data.steps<0)throw Error('Invalid steps');
    for(const [k,t] of Object.entries(net.params)){
      ['x','m','v'].forEach((f,i)=>{
        const a=data[k]?.[i];
        if(!Array.isArray(a)||a.length!==t.x.length||
          !a.every(v=>Number.isFinite(v)&&Math.abs(v)<1000&&(f!=='v'||v>=0)))throw Error('Invalid tensor');
        t[f].set(a);
      });
    }
    net.steps=data.steps;
    return net;
  }
  return {create,run,update,save,load};
})();
if(typeof module!=='undefined') module.exports=Tiny;


