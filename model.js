// Kite Lab | A single learned attention head, with no pretrained weights.
// Run "node model.js" to train from scratch, or open index.html.
'use strict';
const Kite = (() => {
  const names = ['Maya','Leo','Sam','Noor','Ava','Eli'];
  const colors = ['red','blue','green','yellow','purple','orange','unknown'];
  const D = 8, scale = Math.sqrt(D), NONE = 6;
  const range = n => Array.from({length:n}, (_,i)=>i);
  function random(seed) {
    return () => {
      seed = (Math.imul(seed,1664525)+1013904223) >>> 0;
      return seed / 4294967296;
    };
  }
  // Each row is a learned vector. Q and K start independently.
  function init(seed=42) {
    const rand=random(seed);
    const matrix=(n,m)=>range(n).map(()=>range(m).map(()=>rand()-.5));
    return {Q:matrix(6,D), K:matrix(7,D), V:matrix(7,7), steps:0};
  }
  const sum = xs => xs.reduce((a,b)=>a+b,0);
  const dot = (a,b) => sum(a.map((v,i)=>v*b[i]));
  function softmax(xs) {
    const max=Math.max(...xs), exps=xs.map(x=>Math.exp(x-max)), z=sum(exps);
    return exps.map(x=>x/z);
  }
  // The input contains a question token and three pairs of fact tokens.
  // A fourth slot lets the model learn to abstain when the name is absent.
  function predict(model, facts, question) {
    const slots=[...facts,[NONE,NONE]], q=model.Q[question];
    const attention=softmax(slots.map(([who])=>dot(q,model.K[who])/scale));
    const logits=range(7).map(j=>sum(slots.map(([,c],i)=>attention[i]*model.V[c][j])));
    const probs=softmax(logits);
    return {attention,probs,answer:probs.indexOf(Math.max(...probs))};
  }
  // The answer key exists only in the data generator, never in predict().
  function example(rand, heldOut=false, absent=rand()<.25) {
    const pick=n=>Math.floor(rand()*n);
    const question=pick(6), others=range(6).filter(x=>x!==question);
    const pos=absent ? -1 : pick(3);
    const facts=range(3).map(i=>{
      const who=i===pos ? question : others.splice(pick(others.length),1)[0];
      // Exclude each person's matching color index from ALL training facts.
      const color=heldOut && i===pos ? who : (who+1+pick(5))%6;
      return [who,color];
    });
    return {facts,question,label:absent ? NONE : facts[pos][1]};
  }
  function loss(p,label) { return -Math.log(Math.max(1e-30,p.probs[label])); }
  // Chain rule for cross entropy, then the weighted sum and attention softmax.
  function gradients(model,e) {
    const p=predict(model,e.facts,e.question), slots=[...e.facts,[NONE,NONE]];
    const dz=p.probs.map((prob,j)=>prob-Number(j===e.label));
    const da=slots.map(([,c])=>dot(dz,model.V[c]));
    const average=dot(da,p.attention);
    const ds=da.map((v,i)=>p.attention[i]*(v-average)/scale);
    return {slots,dz,ds,attention:p.attention,loss:loss(p,e.label)};
  }
  function update(model,e,rate=.22) {
    const g=gradients(model,e), q=model.Q[e.question], dq=Array(D).fill(0);
    g.slots.forEach(([who,c],i)=>{
      for(let d=0;d<D;d++) {
        dq[d]+=g.ds[i]*model.K[who][d];
        model.K[who][d]-=rate*g.ds[i]*q[d];
      }
      for(let j=0;j<7;j++) model.V[c][j]-=rate*g.attention[i]*g.dz[j];
    });
    for(let d=0;d<D;d++) q[d]-=rate*dq[d];
    model.steps++;
    return g.loss;
  }
  function train(model,n) {
    let total=0;
    for(let i=0;i<n;i++){
      const rand=random(Math.imul(model.steps+1,2654435761) ^ 12345);
      total+=update(model,example(rand));
    }
    return total/n;
  }
  // Fixed held-out task: unseen name/color pairings plus unanswered questions.
  function evaluate(model) {
    const rand=random(99817);
    let hits=0, missing=0, total=0;
    for(let i=0;i<800;i++) {
      const e=example(rand,true,i>=600), p=predict(model,e.facts,e.question);
      if(p.answer===e.label) { if(i>=600) missing++; else hits++; }
      total+=loss(p,e.label);
    }
    return {hits,missing,accuracy:(hits+missing)/800,loss:total/800};
  }
  function restore(m) {
    if(m?.format!=='kite-v1'||!Number.isSafeInteger(m.steps)||m.steps<0)throw Error('Invalid Kite Lab checkpoint');
    for(const [name,n,d] of [['Q',6,D],['K',7,D],['V',7,7]]) {
      const mat=m[name];
      if(!Array.isArray(mat)||mat.length!==n||!mat.every(r=>Array.isArray(r)&&r.length===d&&r.every(v=>Number.isFinite(v)&&Math.abs(v)<100))) throw Error('Invalid weight matrix');
    }
    return {Q:m.Q,K:m.K,V:m.V,steps:m.steps};
  }
  return {names,colors,init,train,evaluate,predict,restore,example,random,update,loss};
})();
if(typeof module!=='undefined') {
  module.exports=Kite;
  if(require.main===module) {
    const m=Kite.init();
    for(const step of [0,100,500,1000,2000,4000,8000]){
      if(step)Kite.train(m,step-m.steps);
      console.log(step,Kite.evaluate(m));
    }
  }
}
