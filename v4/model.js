'use strict';
const KiteV4=(()=>{
const R=typeof module==='undefined'?KiteV3:require('./retrieval');

const title=s=>s[0].toUpperCase()+s.slice(1);
function tokenize(s) {
  if(typeof s!=='string'||s.length>2000)throw Error('Enter a short text prompt.');
  return s.toLowerCase().replace(/’/g,"'").match(/[a-z]+|[^\sa-z]/g)||[];
}
function parse(text,ask) {
  const a=tokenize(text), sentences=[],facts=[];
  const bad='Use four sentences like “Maya has a red kite.”';
  while(a.length){
    const [name,verb,article,color,object,stop]=a.splice(0,6);
    const p=R.names.indexOf(title(name)),o=R.objects.indexOf(object),c=R.colors.indexOf(color);
    if(p<0||o<0||c<0||!['owns','has'].includes(verb)||!['a','an'].includes(article)||stop!=='.')
      throw Error(bad);
    sentences.push([R.names[p],'has','a',color,object,'.']);
    facts.push([p,o,c]);
  }
  if(facts.length!==4)throw Error(bad);
  if(new Set(facts.map(([p,o])=>4*p+o)).size!==4)throw Error('Use four different person and object pairs.');
  const q=tokenize(ask).join(' ').replace(/ \?$/,'');
  const color=/^what colo[u]?r is ([a-z]+) ' s ([a-z]+)$/.exec(q);
  const owner=/^who (?:has|owns) (?:a|an|the) ([a-z]+) ([a-z]+)$/.exec(q);
  const match=color||owner;
  const help='Try “What color is Maya’s kite?” or “Who has a red kite?”';
  if(!match)throw Error(help);
  const x=color?R.names.indexOf(title(match[1])):R.colors.indexOf(match[1]);
  const obj=R.objects.indexOf(match[2]);
  if(x<0||obj<0)throw Error(help);
  return {sentences,facts,question:[Number(!!owner),x,obj]};
}


function init(seed=42){
  return {format:'kite-v4',router:R.init(seed)};
}
function train(m,n){
  if(!Number.isSafeInteger(n)||n<0||m.router.steps+n>1e9)throw Error('Invalid step count');
  const start=m.router.steps;
  R.train(m.router,n);


  return m;
}
function predict(m,text,question){
  const parsed=parse(text,question);
  const facts=parsed.facts, trace=[];
  const result=R.predict(m.router,facts,parsed.question,true);
  return {...result,facts,trace,sentences:parsed.sentences,question:parsed.question};
}
function save(m){
  return {format:m.format,router:m.router};
}
function restore(data){
  const m=init();
  if(data?.format!==m.format)throw Error('Wrong version');
  m.router=R.restore(data.router);
  if(m.router.steps>1e9)throw Error('Invalid steps');


  return m;
}
function evaluate(m){
  const result=R.evaluate(m.router);


  return result;
}
return {init,train,predict,save,restore,evaluate,parse,tokenize,names:R.names,objects:R.objects,colors:R.colors};
})();
if(typeof module!=='undefined')module.exports=KiteV4;
