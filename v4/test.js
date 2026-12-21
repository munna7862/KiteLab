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
