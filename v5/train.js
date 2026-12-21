'use strict';
const K=require('./model');
const m=K.train(K.init(),6000);
require('node:fs').writeFileSync(__dirname+'/checkpoint.json',JSON.stringify(K.save(m))+'\n');
console.log(m.format,K.evaluate(m));
