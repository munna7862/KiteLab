'use strict';
const K=require('./model'),assert=require('node:assert/strict');
require('./test-retrieval');
const initial=K.init();
const resume=K.restore(JSON.parse(JSON.stringify(K.save(K.train(initial,1001)))));
const m=K.train(resume,4999);
assert.deepEqual(K.save(m),K.save(K.train(K.init(),6000)));
assert.deepEqual(K.save(m),K.save(K.restore(require('./checkpoint.json'))));
assert.throws(()=>K.restore({format:'kite-v1'}));
const prompt='Maya has a red kite. Maya owns a blue bicycle. Leo has a green kite. Sam has a red kite.';
assert.throws(()=>K.predict(m,prompt,'Who is Maya?'));
assert.throws(()=>K.predict(m,prompt.replace('blue','pink'),'Who has a red kite?'));
assert.throws(()=>K.predict(m,prompt.replace('bicycle','kite'),'Who has a red kite?'));
for(const [q,a] of [["What color is Maya's bicycle?",'blue'],['Who has a red kite?','Maya, Sam'],
  ['Who owns the green kite?','Leo'],['What colour is Leo’s bicycle?','unknown'],['Who has an orange ball?','unknown']]){
  const pred=K.predict(m,prompt,q);
  assert.equal(pred.answer,a);
  if(m.decoder)assert.equal(pred.generated.text,'Answer: '+a.replace(', ',' and ')+'.');
}
const report=K.evaluate(m);
assert.deepEqual(report.correct,[200,200,200,200,200]);
if(m.encoder)assert.equal(report.facts,144);
if(m.decoder)assert.equal(report.sentences,63);
console.log('PASS',m.format,report);
// Compare a sample from every matrix against central differences.
const T=require('./network');
for(const net of [initial.encoder,initial.decoder].filter(Boolean)){
  const causal=net===initial.decoder;
  const probe=T.create(net.params.word.n,net.params.position.n,net.depth);
  const run=()=>T.run(probe,[0,2,3,4,1,6],causal,[[1,0],[4,2],[5,3]]).loss;
  run();
  for(const [k,t] of Object.entries(probe.params)){
    const i=t.g.reduce((best,g,j)=>Math.abs(g)>Math.abs(t.g[best])?j:best,0);
    const g=t.g[i],x=t.x[i],h=1e-5;
    t.x[i]=x+h;
    const high=run();
    t.x[i]=x-h;
    const low=run();
    t.x[i]=x;
    assert.ok(Math.abs(g-(high-low)/(2*h))<1e-6,k);
  }
  if(causal){
    const a=T.run(net,[0,2,3,4,1,6],true);
    const b=T.run(net,[0,2,3,4,5,7],true);
    assert.deepEqual(a.probs.slice(0,4),b.probs.slice(0,4));
  }
}
