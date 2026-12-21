const assert=require('node:assert/strict');
const {summary,cases}=require('./results.json');
assert.equal(cases.length,728);
assert.equal(summary.length,8);
for(const g of summary){
 const rows=cases.filter(e=>e.group===g.group);
 assert.equal(rows.length,g.n);
 for(const status of ['correct','wrong','tokenizer','length'])
  assert.equal(rows.filter(r=>r.status===status).length,g[status]);
}
assert.deepEqual(summary.map(g=>g.correct),[28,100,100,10,35,15,0,0]);
console.log('PASS V16, 728 trials');
