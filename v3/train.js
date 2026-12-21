'use strict';
const K=require('./model');
const model=K.init();
for(const n of [0,100,1000,3000,6000]){
  K.train(model,n-model.steps);
  console.log(n,K.evaluate(model));
}
require('node:fs').writeFileSync(__dirname+'/checkpoint.json',JSON.stringify(model,null,2)+'\n');
