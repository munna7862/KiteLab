const fs=require('node:fs'), K=require('./model.js');
const m=K.init();
const history=[];
for (const steps of [0,100,500,1000,2000]) {
  if(steps) K.train(m,steps-m.steps);
  history.push({steps,...K.evaluate(m)});
}
console.table(history);
fs.writeFileSync('checkpoint.json',JSON.stringify({format:'kite-v1',...m},null,2)+'\n');
