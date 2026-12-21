'use strict';
const K=require('./model'),assert=require('node:assert/strict');
const facts=[[0,0,0],[0,1,1],[1,0,2],[2,0,0]];
const model=K.init(),rand=K.random(4291);
let checks=0;
for(const q of [[0,0,1],[1,0,0],[1,4,3]]){
  const label=K.teacher(facts,q);
  const g=K.gradients(model,{facts,question:q,label});
  const loss=()=>K.loss(K.predict(model,facts,q),label);
  for(const [key,matrix] of Object.entries(model.weights))
    matrix.forEach((row,i)=>row.forEach((x,j)=>{
      const h=1e-5;
      row[j]=x+h;
      const hi=loss();
      row[j]=x-h;
      const lo=loss();
      row[j]=x;
      assert.ok(Math.abs((hi-lo)/(2*h)-g[key][i][j])<1e-7,key);
      checks++;
    }));
}
assert.equal(checks,495);
for(let i=0;i<5000;i++){
  const e=K.example(rand,false,i%5);
  for(const [p,o,c] of e.facts) assert.notEqual((p+o)%6,c);
  assert.equal(e.label.expected.length,[1,1,2,0,0][i%5]);
}
const resumed=K.restore(JSON.parse(JSON.stringify(K.train(model,1500))));
K.train(resumed,4500);
const m=K.train(K.init(),6000);
assert.deepEqual(m,resumed);
assert.deepEqual(m,K.restore(require('./checkpoint.json')));
assert.throws(()=>K.restore({format:'kite-v2'}));
assert.throws(()=>K.restore({...m,weights:{}}));
assert.throws(()=>K.predict(m,[facts[0],...facts.slice(0,3)],[1,0,0]));
assert.throws(()=>K.predict(m,facts,[2,0,0]));
for(const [q,expected] of [[[0,0,1],'blue'],[[1,0,0],'Maya, Sam'],[[1,2,0],'Leo'],[[1,4,0],'unknown'],[[0,1,1],'unknown']]){
  assert.equal(K.predict(m,facts,q).answer,expected);
  assert.equal(K.predict(m,facts.slice().reverse(),q).answer,expected);
}
assert.equal(K.predict(m,[0,1,2,3].map(p=>[p,0,0]),[1,0,0]).answer,'Leo, Maya, Noor, Sam');
let comparisons=0;
// Scores are independent across rows, so test the complete row/question domain.
for(let p=0;p<6;p++)for(let o=0;o<4;o++)for(let c=0;c<6;c++){
  const group=[0,1,2,3].map(i=>[p,(o+i)%4,c]);
  for(let t=0;t<2;t++)for(let x=0;x<6;x++)for(let b=0;b<4;b++){
    const pred=K.predict(m,group,[t,x,b]);
    assert.equal(pred.matches[0]>=.5,b===o && (t===0?p:c)===x);
    assert.equal(pred.returnPerson>=.5,t===1);
    comparisons++;
  }
}
const report=K.evaluate(m);
assert.deepEqual(report.correct,[200,200,200,200,200]);
console.log('PASS', {checks,comparisons,report});
