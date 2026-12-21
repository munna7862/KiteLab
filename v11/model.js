'use strict';
const GPT=(()=>{
  const T=typeof module==='undefined'?Tiny:require('./network');
  const L=typeof module==='undefined'?Lex:require('./tokenizer');
  const D=typeof module==='undefined'?Data:require('./data');
  const version=11,context=64;
  const tok=L.build(D.lexicon,version>=11);
  const architecture=[tok.vocab.length,context,version<10?2:3,123,version<9?1:2,version>=10];
  function init(seed=123){
    const args=architecture.slice();
    args[3]=seed;
    const net=T.create(...args);
    return {net,pre:0,qa:0};
  }
  function save(m){
    return {format:'kite-v'+version,pre:m.pre,qa:m.qa,vocab:tok.vocab,model:T.save(m.net)};
  }
  function restore(data,base=false){
    if((base&&version<13)||data?.format!=='kite-v'+(base?12:version)||JSON.stringify(data.vocab)!==JSON.stringify(tok.vocab)||
       ![data.qa,data.pre].every(x=>Number.isSafeInteger(x)&&x>=0&&x<=1e8)||
       data.model?.steps!==data.pre+data.qa)throw Error('Incompatible checkpoint');
    const m=init();
    T.load(m.net,data.model);
    m.pre=data.pre;m.qa=data.qa;
    return m;
  }
  function example(e,chat=false){
    const prefix=e.story+' '+e.q;
    const ids=[0,...tok.encode(prefix)];
    const mask=ids.length-1;
    ids.push(...tok.encode(e.reply));
    if(chat)ids.push(...tok.encode('. '+e.follow+' '+e.other));
    ids.push(1);
    const targets=[];
    for(let i=mask;i<ids.length-1;i++){
      if(!chat||i===mask||i>=ids.length-3)targets.push([i,ids[i+1]]);
    }
    // Extra training labels guide head zero. No hints are supplied at inference.
    const first=e.q===D.ask(D.names.indexOf(e.story.split(' ')[0]));
    const read={4:1,10:7,[mask]:mask-4};
    const select={[mask]:first?4:10};
    if(chat){read[mask+10]=mask+6;select[mask+10]=first?10:4;}
    return {ids:ids.slice(0,-1),targets,hints:[read,select]};
  }
  const samples=D.train.map(e=>example(e));
  const chats=version===15?D.train.map(e=>example(e,true)):[];
  const books=D.corpus.map(text=>{
    const ids=[0,...tok.encode(text),1];
    return {ids:ids.slice(0,-1),targets:ids.slice(1).map((id,i)=>[i,id])};
  });
  function train(m,n,phase=version===12?'pre':'qa'){
    if(!Number.isSafeInteger(n)||n<0||n>100000||!['pre','qa'].includes(phase))throw Error('Invalid training options');
    let loss=0;
    for(let j=0;j<n;j++){
      const step=m[phase];
      const pre=phase==='pre';
      const pool=pre?books:version===15&&step%2?chats:samples;
      let x=Math.imul(step+13,0x9e3779b1)>>>0;
      x=Math.imul(x^(x>>>16),0x7feb352d)>>>0;
      const e=pool[x%pool.length];
      loss+=T.run(m.net,e.ids,true,e.targets,e.hints).loss;
      const rate=pre ? .0025:(version<10 ? .0015:.002)*(step<3000?1:.45);
      T.update(m.net,rate);
      m[phase]++;
    }
    return loss/Math.max(n,1);
  }
  function predict(m,text){
    const ids=[0,...tok.encode(text)];
    if(ids.length>context)throw Error('Prompt exceeds 64 tokens. Shorten the story or clear the chat.');
    const run=T.run(m.net,ids,true);
    return {ids,probs:run.probs.at(-1),maps:run.maps};
  }
  function evaluate(m,chat=false){
    let hits=0,loss=0;
    for(const e of D.test){
      const prompt=e.story+' '+e.q+(chat?' '+e.reply+'. '+e.follow:'');
      const y=tok.encode(chat?e.other:e.reply)[0];
      const p=predict(m,prompt).probs;
      hits+=Number(p.indexOf(Math.max(...p))===y);
      loss-=Math.log(Math.max(1e-30,p[y]));
    }
    return {hits,total:D.test.length,loss:loss/D.test.length};
  }
  function distribution(probs,history,options={}){
    const {temperature=0,topK=0,topP=1,penalty=1}=options;
    if(![temperature,topK,topP,penalty].every(Number.isFinite)||temperature<0||!Number.isInteger(topK)||topK<0||topP<=0||topP>1||penalty<1)throw Error('Invalid sampling settings.');
    const seen=new Set(history);
    const sorted=probs.map((p,id)=>({id,score:Math.log(Math.max(p,1e-40))*(seen.has(id)?penalty:1)}))
      .filter(v=>v.id!==0).sort((a,b)=>b.score-a.score);
    if(temperature===0)return [{id:sorted[0].id,p:1}];
    const pool=sorted.slice(0,topK||sorted.length);
    let sum=0;
    for(const v of pool){v.p=Math.exp((v.score-pool[0].score)/temperature);sum+=v.p;}
    let total=0;
    const kept=[];
    for(const v of pool){
      total+=v.p;kept.push(v);
      if(total>=topP*sum)break;
    }
    return kept.map(v=>({id:v.id,p:v.p/total}));
  }
  function generate(m,text,options={}){
    const ids=[0,...tok.encode(text)],generated=[],trace=[];
    if(ids.length>context)throw Error('Prompt exceeds 64 tokens. Shorten the story or clear the chat.');
    const limit=options.limit??(version===12?18:6);
    for(let i=0;i<limit&&ids.length<=context;i++){
      const probs=T.run(m.net,ids,true).probs.at(-1);
      const pool=distribution(probs,generated,options);
      let r=(options.random||Math.random)();
      const id=(pool.find(x=>(r-=x.p)<=0)||pool.at(-1)).id;
      trace.push({token:tok.vocab[id],prob:probs[id],choices:pool.length});
      if(id===1)break;
      ids.push(id);generated.push(id);
    }
    return {text:tok.decode(generated),trace};
  }
  return {version,init,save,restore,train,predict,evaluate,generate,distribution,tok,D,T};
})();
if(typeof module!=='undefined')module.exports=GPT;

