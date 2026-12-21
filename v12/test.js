'use strict';
const assert=require('node:assert/strict');
const K=require('./model'),T=K.T;
const m=K.restore(require('./checkpoint.json'));
assert.equal(m.qa,K.version===12?0:4000);
assert.equal(m.pre,K.version>=12?1200:0);
const phrases=new Set(K.D.train.map(e=>e.story));
for(const e of K.D.test)assert.ok(!phrases.has(e.story));
for(const e of K.D.train.concat(K.D.test)){
  assert.equal(K.tok.decode(K.tok.encode(e.story+' '+e.q)),(e.story+' '+e.q).toLowerCase());
  assert.equal(K.tok.encode(e.reply).length,1);
}
assert.throws(()=>K.restore({...K.save(m),format:'v0'}));
assert.throws(()=>K.generate(m,'maya '.repeat(70)));
const probe=K.init().net;
const x=[0,2,3,4,5,6];
const run=()=>T.run(probe,x,true,[[2,3],[4,6]], [{3:1},{4:2}]).loss;
run();
let checks=0;
for(const [k,t] of Object.entries(probe.params)){
  run();
  const i=t.g.reduce((best,g,j)=>Math.abs(g)>Math.abs(t.g[best])?j:best,0);
  const g=t.g[i],value=t.x[i],h=1e-5;
  t.x[i]=value+h;
  const hi=run();
  t.x[i]=value-h;
  const lo=run();
  t.x[i]=value;
  assert.ok(Math.abs(g-(hi-lo)/(2*h))<1e-5,k);
  checks++;
}
assert.deepEqual(T.run(m.net,x).probs.slice(0,4),T.run(m.net,[0,2,3,4,8,7]).probs.slice(0,4));
const a=K.init();
K.train(a,3);
const b=K.restore(JSON.parse(JSON.stringify(K.save(a))));
K.train(b,2);K.train(a,2);
assert.deepEqual(K.save(a),K.save(b));
if(K.version>=13){
  const pre=K.restore(require('./pretrained.json'),true);
  assert.equal(pre.qa,0);
  assert.equal(pre.pre,1200);
  assert.ok(K.evaluate(pre).loss>K.evaluate(m).loss);
}
assert.equal(K.distribution([0,.7,.2,.1],[],{temperature:1,topP:.6}).length,1);
assert.equal(K.distribution([0,.7,.2,.1],[],{temperature:1,topK:2}).length,2);
assert.equal(K.distribution([0,.55,.45],[1],{penalty:2})[0].id,2);
let complete=0,follow=0;
if(K.version!==12){
  for(const e of K.D.test){
    const text=e.story+' '+e.q;
    const r=K.generate(m,text);
    if(r.text===e.reply&&r.trace.at(-1).token==='<end>')complete++;
    if(K.version===15){
      const next=K.generate(m,text+' '+r.text+'. '+e.follow);
      if(next.text===e.other&&next.trace.at(-1).token==='<end>')follow++;
    }
  }
  assert.ok(complete>=24);
  if(K.version===15)assert.ok(follow>=24);
}else{
  assert.ok(K.generate(m,'Maya has a').text.includes('kite.'));
}
console.log('PASS V'+K.version,{checks,complete,follow});
