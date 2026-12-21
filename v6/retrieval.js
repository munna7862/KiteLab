'use strict';
const KiteV3 = (() => {
  const names = ['Maya','Leo','Sam','Noor','Ava','Eli'];
  const objects = ['kite','bicycle','ball','book'];
  const colors = ['red','blue','green','yellow','purple','orange'];
  const types = ['What color','Who'];
  const D = 8, scale = Math.sqrt(D);
  const shape = {query:[6,D],key:[6,D],objectQ:[4,D],objectK:[4,D],
                 matchPerson:[2,1],returnPerson:[2,1],bias:[1,1]};
  const rows = (n,f) => Array.from({length:n},(_,i)=>f(i));
  function tables(fill) {
    return Object.fromEntries(Object.entries(shape).map(([k,[n,m]]) =>
      [k, rows(n,()=>rows(m,fill))]));
  }
  function random(seed) {
    return () => ((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  }
  function init(seed=42) {
    const rand=random(seed);
    return {format:'kite-v3',steps:0,weights:tables(()=>rand()-.5)};
  }
  function restore(data) {
    if(data?.format!=='kite-v3'||!Number.isSafeInteger(data.steps)||data.steps<0)
      throw Error('Choose a V3 checkpoint.');
    const model=init();
    for(const [k,[n,m]] of Object.entries(shape)){
      const a=data.weights?.[k];
      if(!Array.isArray(a)||a.length!==n||!a.every(row=>Array.isArray(row)&&
        row.length===m&&row.every(x=>Number.isFinite(x)&&Math.abs(x)<100)))
        throw Error('Invalid weights for '+k);
      model.weights[k]=a.map(row=>row.slice());
    }
    model.steps=data.steps;
    return model;
  }
  function check(ids,bounds) {
    if(!Array.isArray(ids)||ids.length!==bounds.length||
       !bounds.every((n,i)=>Number.isInteger(ids[i])&&ids[i]>=0&&ids[i]<n))
      throw Error('Check the numeric IDs.');
  }
  const sigmoid=x=>1/(1+Math.exp(-x));
  const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0)/scale;

  // Every question uses the same forward pass. No column swapping.
  function predict(model,facts,question,encoded=false) {
    check(question,[2,6,4]);
    if(!Array.isArray(facts)||facts.length!==4) throw Error('Enter four facts.');
    const seen=new Set();
    for(const f of facts){
      check(f,[6,4,6]);
      const id=f[0]*4+f[1];
      if(!encoded && seen.has(id)) throw Error('Use each person and object pair only once.');
      seen.add(id);
    }
    const w=model.weights, [type,x,o]=question;
    const matchPerson=sigmoid(w.matchPerson[type][0]);
    const returnPerson=sigmoid(w.returnPerson[type][0]);
    const matches=facts.map(([p,b,c])=>{
      const person=dot(w.query[x],w.key[p]);
      const color=dot(w.query[x],w.key[c]);
      const object=dot(w.objectQ[o],w.objectK[b]);
      const score=matchPerson*person+(1-matchPerson)*color+object+w.bias[0][0];
      return sigmoid(score);
    });
    // Independent decisions let two owners qualify. No hits means unknown.
    const selected=facts.filter((_,i)=>matches[i]>=.5);
    const answers=selected.map(([p,,c])=>returnPerson>=.5?names[p]:colors[c]);
    const unique=[...new Set(answers)].sort();
    return {matchPerson,returnPerson,matches,answers:unique,answer:unique.join(', ')||'unknown'};
  }

  // Only the teacher sees the matching rows and the output field.
  function teacher(facts,[type,x,o]) {
    const hits=facts.map(([p,b,c])=>Number(o===b && (type===0?p:c)===x));
    const expected=facts.filter((_,i)=>hits[i]).map(([p,,c])=>type===0?colors[c]:names[p]).sort();
    return {hits,owner:Number(type===1),expected};
  }
  const bce=(p,y)=>-Math.log(Math.max(1e-30,y?p:1-p));
  function loss(pred,label) {
    return pred.matches.reduce((s,p,i)=>s+bce(p,label.hits[i]),0)+
      bce(pred.returnPerson,label.owner);
  }
  function gradients(model,{facts,question,label}) {
    const w=model.weights, g=tables(()=>0);
    const pred=predict(model,facts,question);
    const [type,x,o]=question, a=pred.matchPerson;
    g.returnPerson[type][0]=pred.returnPerson-label.owner;
    facts.forEach(([p,b,c],i)=>{
      const ds=pred.matches[i]-label.hits[i];
      g.bias[0][0]+=ds;
      const delta=dot(w.query[x],w.key[p])-dot(w.query[x],w.key[c]);
      g.matchPerson[type][0]+=ds*delta*a*(1-a);
      for(let d=0;d<D;d++){
        const f=ds/scale;
        g.query[x][d]+=f*(a*w.key[p][d]+(1-a)*w.key[c][d]);
        g.key[p][d]+=f*a*w.query[x][d];
        g.key[c][d]+=f*(1-a)*w.query[x][d];
        g.objectQ[o][d]+=f*w.objectK[b][d];
        g.objectK[b][d]+=f*w.objectQ[o][d];
      }
    });
    return g;
  }

  // Hold out one color for every person-object pair.
  function example(rand,test=false,kind=Math.floor(rand()*5)) {
    const pick=n=>Math.floor(rand()*n);
    const p=pick(6),o=pick(4),held=(p+o)%6;
    const c=test?held:(held+1+pick(5))%6;
    const b=(o+1+pick(3))%4;
    let r;
    do { r=pick(6); } while(r===p||(r+o)%6===c);
    function other(a,obj,avoid) {
      let v;
      do { v=pick(6); } while(v===(a+obj)%6||v===avoid);
      return v;
    }
    // 0 color, 1 owner, 2 multiple owners, 3 missing person-object, 4 missing color-object.
    const type=Number(kind!==0&&kind!==3);
    const question=[type,type?c:p,o];
    const facts=[[p,b,(p+b)%6===c?other(p,b,-1):c],
                 [r,o,kind===2?c:other(r,o,c)],
                 [r,b,other(r,b,-1)]];
    if(kind===3){
      const s=pick(6);
      const choices=[0,1,2,3].filter(v=>v!==o&&v!==b);
      const obj=choices[pick(2)];
      facts.push([s,obj,other(s,obj,-1)]);
    } else facts.push([p,o,kind===4?other(p,o,c):c]);
    for(let i=3;i>0;i--){
      const j=pick(i+1);
      [facts[i],facts[j]]=[facts[j],facts[i]];
    }
    return {facts,question,label:teacher(facts,question)};
  }
  function train(model,count,rate=.22) {
    if(!Number.isSafeInteger(count)||count<0||!Number.isSafeInteger(model.steps+count))
      throw Error('Invalid training step count.');
    for(let i=0;i<count;i++){
      const rand=random(Math.imul(model.steps+1,2654435761)^12345);
      const g=gradients(model,example(rand));
      for(const [key,matrix] of Object.entries(model.weights))
        matrix.forEach((row,j)=>row.forEach((v,d)=>row[d]=v-rate*g[key][j][d]));
      model.steps++;
    }
    return model;
  }
  function evaluate(model) {
    const rand=random(97621),correct=[0,0,0,0,0];
    let total=0;
    for(let i=0;i<1000;i++){
      const e=example(rand,true,i%5);
      const pred=predict(model,e.facts,e.question);
      if(pred.answers.join()===e.label.expected.join()) correct[i%5]++;
      total+=loss(pred,e.label);
    }
    return {correct,loss:total/1000};
  }
  return {names,objects,colors,types,init,restore,predict,gradients,loss,train,evaluate,example,random,teacher};
})();
if(typeof module!=='undefined') module.exports=KiteV3;
