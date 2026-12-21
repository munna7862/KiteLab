'use strict';
const K = require('./model');
const fs = require('node:fs');
const model = K.init();
for (const step of [0,100,1000,3000,6000]) {
  K.train(model,step-model.steps);
  console.log(step,K.evaluate(model));
}
fs.writeFileSync(__dirname+'/checkpoint.json',JSON.stringify(model,null,2)+'\n');
