'use strict';
// Run against the original V15 weights without modifying the model or corpus.
const K=require('../v15/model'),fs=require('node:fs'),assert=require('node:assert/strict');
const m=K.restore(require('../v15/checkpoint.json'));
const {names,colors,train,test}=K.D;
const cases=[];
function add(group,story,q,expected){
  cases.push({group,story,q,expected});
}
for(const e of test)add('Held-out stories',e.story,e.q,e.reply);
for(let i=0;i<100;i++){
  const e=train[(i*73)%train.length];
  const person=e.q.split(' ')[3].split("'")[0];
  const others=names.filter(n=>!e.story.includes(n));
  const c=colors.filter(x=>!e.story.includes(x));
  add('Familiar prompts',e.story,e.q,e.reply);
  add('Reordered facts',e.story.slice(0,-1).split('. ').reverse().join('. ')+'.',e.q,e.reply);
  const name=['Nora','Eli','David','John'][i%4];
  add('New names',e.story.replace(person,name),e.q.replace(person,name),e.reply);
  add('Alternate wording',e.story,i%2?'Which color is '+person+"'s kite?":'What color kite does '+person+' have?',e.reply);
  const more=others.map((n,j)=>n+' has a '+c[j]+' kite.').join(' ');
  add('Four facts',i%2?more+' '+e.story:e.story+' '+more,i%3?e.q:"What color is "+others[0]+"'s kite?",i%3?e.reply:c[0]);
  add('Missing person',e.story,e.q.replace(person,others[0]),'unknown');
  add('Conflicting facts',e.story+' '+person+' has a '+c[0]+' kite.',e.q,'unknown');
}
for(const e of cases){
  try{
    const out=K.generate(m,e.story+' '+e.q);
    e.answer=out.text;
    e.status=out.text===e.expected&&out.trace.at(-1)?.token==='<end>'?'correct':'wrong';
  }catch(err){
    if(!/Unsupported token|exceeds 64/.test(err.message))throw err;
    e.answer=err.message;e.status=err.message.includes('64 tokens')?'length':'tokenizer';
  }
}
const summary=[...new Set(cases.map(e=>e.group))].map(group=>{
  const rows=cases.filter(e=>e.group===group);
  const count=s=>rows.filter(e=>e.status===s).length;
  return {group,n:rows.length,correct:count('correct'),wrong:count('wrong'),tokenizer:count('tokenizer'),length:count('length')};
});
assert.equal(cases.length,728);
assert.ok(summary.every(r=>r.correct+r.wrong+r.tokenizer+r.length===r.n));
fs.writeFileSync(__dirname+'/results.json',JSON.stringify({summary,cases},null,2));
fs.writeFileSync(__dirname+'/results.js','const report='+JSON.stringify({summary,cases})+';');
console.table(summary);
