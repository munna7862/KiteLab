const assert=require('node:assert/strict');
const K=require('./model.js');
const model=K.restore(require('./checkpoint.json'));
const rand=K.random(51);
for(let i=0;i<3000;i++){
  const e=K.example(rand);
  assert(e.facts.every(([who,color])=>who!==color));
}
const test=K.evaluate(model);
assert.equal(test.hits,600);
assert.equal(test.missing,200);
const facts=[[0,0],[1,2],[2,3]];
const answer=(f,q)=>K.colors[K.predict(model,f,q).answer];
assert.equal(answer(facts,0),'red');
assert.equal(answer(facts,3),'unknown');
assert.equal(answer(facts.slice().reverse(),0),'red');
assert.equal(answer([[0,4],...facts.slice(1)],0),'purple');
assert.throws(()=>K.restore({format:'kite-v1',steps:4,Q:[]}));
const m=K.init();
K.train(m,100);
const resumed=K.restore(JSON.parse(JSON.stringify({format:'kite-v1',...m})));
K.train(resumed,1900);
assert.deepEqual(resumed,model);
// Compare every partial derivative against an independent finite difference.
const e={facts,question:0,label:0};
const before=K.init(), after=K.init(), eps=1e-5;
K.update(after,e,1);
const loss=()=>K.loss(K.predict(before,facts,0),0);
let count=0;
for(const key of ['Q','K','V'])before[key].forEach((row,i)=>row.forEach((x,j)=>{
  row[j]=x+eps; const plus=loss();
  row[j]=x-eps; const minus=loss();
  row[j]=x;
  assert(Math.abs((plus-minus)/(2*eps)-(x-after[key][i][j]))<1e-7);
  count++;
}));
assert.equal(count,153);
console.log('PASS: training exclusions, predictions, replay, checkpoint and 153 gradient checks.');
