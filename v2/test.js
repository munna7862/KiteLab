'use strict';
const K = require('./model');
const assert = require('node:assert/strict');
const m=K.init(), rand=K.random(4567);
for (let i=0; i<5000; i++) {
  const e=K.example(rand);
  for (const [p,o,c] of e.facts) assert.notEqual(c,(p+o)%6);
  assert.equal(e.label,e.facts.find(([p,o])=>p===e.question[0] && o===e.question[1])?.[2] ?? 6);
}
const facts=[[0,0,0],[0,1,1],[1,0,2],[2,2,3]];
let checks=0;
for (const [question,label] of [[[0,1],1],[[1,1],6]]) {
  const g=K.gradients(m,{facts,question,label});
  const loss=()=>K.loss(K.predict(m,facts,question),label);
  for (const [key,table] of Object.entries(m.weights)) table.forEach((row,i)=>{
    row.forEach((x,j)=>{
      const h=1e-5;
      row[j]=x+h;
      const high=loss();
      row[j]=x-h;
      const low=loss();
      row[j]=x;
      assert.ok(Math.abs((high-low)/(2*h)-g[key][i][j])<1e-7,key);
      checks++;
    });
  });
}
assert.equal(checks,420);
K.train(m,1000);
const resumed=K.restore(JSON.parse(JSON.stringify(m)));
K.train(resumed,5000);
assert.deepEqual(resumed,K.train(K.init(),6000));
assert.deepEqual(resumed,K.restore(require('./checkpoint.json')));
assert.throws(()=>K.restore({format:'kite-v1'}));
assert.throws(()=>K.restore({...m,weights:{}}));
assert.throws(()=>K.predict(m,[...facts.slice(0,3),facts[0]],[0,0]));
const report=K.evaluate(resumed);
assert.equal(report.held,600);
assert.equal(report.absent,200);
for (const [p,o,c] of [...facts,[1,1,6]]) {
  assert.equal(K.predict(resumed,facts,[p,o]).answer,c);
  assert.equal(K.predict(resumed,facts.slice().reverse(),[p,o]).answer,c);
}
// Test all four-pair subsets with the same color, a difficult absent case.
let cases=0, errors=0;
const pairs=Array.from({length:24},(_,i)=>[i>>2,i%4,0]);
for(let a=0;a<21;a++) for(let b=a+1;b<22;b++)
for(let c=b+1;c<23;c++) for(let d=c+1;d<24;d++){
  const group=[pairs[a],pairs[b],pairs[c],pairs[d]];
  for(const pair of pairs){
    const pred=K.predict(resumed,group,pair.slice(0,2));
    if(pred.answer!==(group.includes(pair)?0:6)) errors++;
    cases++;
  }
}
console.log({checks,report,cases,errors});
assert.equal(errors,0);
console.log('PASS: gradients, exclusions, lookup, missing pairs, checkpoint and replay.');
