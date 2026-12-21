'use strict';
const KiteV7=(()=>{
const R=typeof module==='undefined'?KiteV3:require('./retrieval');
const T=typeof module==='undefined'?Tiny:require('./network');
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
const words=[...R.names,...R.colors,...R.objects,'has','a','.'];
const ids=tokens=>tokens.map(t=>words.indexOf(t));
function encode(net,tokens,train=false){
  const x=ids(tokens);
  const targets=[[1,x[0]],[2,x[3]],[5,x[4]]];
  const run=T.run(net,x,false,train?targets:[]);
  const read=(i,start,n)=>{const p=run.probs[i].slice(start,start+n);return p.indexOf(Math.max(...p))};
  return {fact:[read(1,0,6),read(5,12,4),read(2,6,6)],maps:run.maps,loss:run.loss};
}
function trainEncoder(net,n){
  for(let j=0;j<n;j++){
    const r=R.random(Math.imul(net.steps+5,13371337));
    const pick=a=>a[Math.floor(r()*a.length)];
    encode(net,[pick(R.names),'has','a',pick(R.colors),pick(R.objects),'.'],true);
    T.update(net,.0025);
  }
}
// Generate from the retrieved set. A four-slot prefix is padded before <go>.
const vocab=[...R.names,...R.colors,'unknown','<pad>','<go>','Answer',':','and','.','<end>'];
const tokenIds=a=>a.map(t=>vocab.indexOf(t));
function prefix(answers){
  const a=answers.length?answers.slice():['unknown'];
  while(a.length<4)a.push('<pad>');
  return tokenIds([...a,'<go>']);
}
function sets(){
  const all=[[],...R.colors.map(c=>[c])];
  for(let mask=1;mask<64;mask++){
    const set=R.names.filter((_,i)=>mask&(1<<i)).sort();
    if(set.length<=4)all.push(set);
  }
  return all;
}
function target(a){
  return ['Answer',':',...(a.length?a.join(' and ').split(' '):['unknown']),'.','<end>'];
}
function trainDecoder(net,n){
  const all=sets();
  for(let j=0;j<n;j++){
    const step=net.steps;
    const a=all[(step*31+Math.floor(step/all.length)*17)%all.length];
    const y=tokenIds(target(a));
    const x=prefix(a).concat(y.slice(0,-1));
    T.run(net,x,true,y.map((id,i)=>[4+i,id]));
    T.update(net,.003);
  }
}
function generate(net,a){
  const x=prefix(a),tokens=[],confidence=[];
  for(let i=0;i<11;i++){
    const run=T.run(net,x,true);
    const id=run.ids.at(-1);
    confidence.push(run.probs.at(-1)[id]);
    tokens.push(vocab[id]);
    if(vocab[id]==='<end>')break;
    x.push(id);
  }
  const text=tokens.filter(t=>t!=='<end>').join(' ').replace(/ ([.:])/g,'$1');
  return {tokens,confidence,text};
}
function init(seed=42){
  return {format:'kite-v7',router:R.init(seed),encoder:T.create(19,6,2,seed+81),decoder:T.create(20,16,1,seed+81)};
}
function train(m,n){
  if(!Number.isSafeInteger(n)||n<0||m.router.steps+n>1e9)throw Error('Invalid step count');
  const start=m.router.steps;
  R.train(m.router,n);
  trainEncoder(m.encoder,Math.floor((start+n)/3)-Math.floor(start/3));
  trainDecoder(m.decoder,Math.floor((start+n)/2)-Math.floor(start/2));
  return m;
}
function predict(m,text,question){
  const parsed=parse(text,question);
  const encoded=parsed.sentences.map(tokens=>encode(m.encoder,tokens));
  const facts=encoded.map(x=>x.fact);
  const trace=encoded[0].maps;
  const result=R.predict(m.router,facts,parsed.question,true);
  return {...result,facts,trace,sentences:parsed.sentences,question:parsed.question,generated:generate(m.decoder,result.answers)};
}
function save(m){
  return {format:m.format,router:m.router,encoder:T.save(m.encoder),decoder:T.save(m.decoder)};
}
function restore(data){
  const m=init();
  if(data?.format!==m.format)throw Error('Wrong version');
  m.router=R.restore(data.router);
  if(m.router.steps>1e9)throw Error('Invalid steps');
  T.load(m.encoder,data.encoder);
  if(m.encoder.steps!==Math.floor(m.router.steps/3))throw Error('Invalid encoder steps');
  T.load(m.decoder,data.decoder);
  if(m.decoder.steps!==Math.floor(m.router.steps/2))throw Error('Invalid decoder steps');
  return m;
}
function evaluate(m){
  const result=R.evaluate(m.router);
  result.facts=0;
  for(const p of R.names)for(const c of R.colors)for(const o of R.objects){
    const [a,b,d]=encode(m.encoder,[p,'has','a',c,o,'.']).fact;
    if(R.names[a]===p&&R.objects[b]===o&&R.colors[d]===c)result.facts++;
  }
  result.sentences=sets().filter(a=>generate(m.decoder,a).tokens.join()===target(a).join()).length;
  return result;
}
return {init,train,predict,save,restore,evaluate,parse,tokenize,names:R.names,objects:R.objects,colors:R.colors,encode,generate};
})();
if(typeof module!=='undefined')module.exports=KiteV7;
