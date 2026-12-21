'use strict';
const K=GPT,V=K.version,$=id=>document.getElementById(id);
let model=K.restore(trained),current=null,historyText='',lastPrompt='';
const pct=p=>(p*100).toFixed(1)+'%';
const settings={};
function add(parent,tag,text,cls=''){
  const el=document.createElement(tag);el.className=cls;el.textContent=text;$(parent).append(el);return el;
}
if(V===12){
  $('label').textContent='Opening words';$('story').value='Maya has a';
  $('qa').hidden=$('swap').hidden=true;
}
if(V>=13){
  $('base').hidden=false;$('original').textContent='Fine-tuned';
}
if(V===15){$('run').textContent='Send';$('clear').hidden=false;}
if(V===14||V===12){
  $('sampling').hidden=false;
  for(const [name,title,min,max,step,value] of [
    ['temperature','Temperature',0,3,.1,V===12?.8:0],['topK','Top-k',0,20,1,6],
    ['topP','Top-p',.1,1,.05,1],['penalty','Repetition',1,2,.1,1]]){
    const l=add('controls','label','');
    const output=document.createElement('span'),input=document.createElement('input');
    input.id=name;input.type='range';input.min=min;input.max=max;input.step=step;input.value=value;
    input.oninput=()=>{output.textContent=title+' '+input.value;settings[name]=+input.value};
    l.append(output,input);input.oninput();
  }
}
if(V>=11){
  $('lex').hidden=false;
  $('word').oninput=()=>{
    $('pieces').replaceChildren();
    try{for(const id of K.tok.encode($('word').value.slice(0,100)))add('pieces','span',K.tok.vocab[id]+' · '+id)}
    catch(e){$('pieces').textContent=e.message}
  };
  $('word').oninput();
  $('rules').textContent=K.tok.rules.length+' learned merge rules. ▁ marks a word boundary. Splitting a word does not teach its meaning.';
}
for(const [id,n] of [['head',model.net.heads],['layer',model.net.depth]]){
  for(let i=0;i<n;i++)$(id).add(new Option(id+' '+(i+1),i));
  $(id).onchange=draw;
}
function draw(){
  $('attention').replaceChildren();
  if(!current)return;
  const row=current.maps[+$('layer').value][+$('head').value].at(-1);
  row.forEach((a,i)=>{
    const cell=add('attention','div',K.tok.vocab[current.ids[i]]+' '+Math.round(a*100)+'%');
    cell.style.background='rgba(17,99,83,'+(.06+.94*a)+')';
    if(a>.48)cell.style.color='white';
  });
  $('seen').textContent=current.ids.length+'/64 input tokens · Final position attends to the tokens above.';
}
function clearOutput(){
  current=null;
  for(const id of ['answer','bars','chips','stop','seen','err','attention'])$(id).replaceChildren();
}
function clearChat(){
  historyText='';$('log').replaceChildren();clearOutput();
}
function run(send=false){
  clearOutput();
  try{
    const story=$('story').value.trim(),question=$('q').value.trim();
    if(!story||(!question&&V!==12))throw Error('Enter a prompt.');
    lastPrompt=story+(V===12?'':' '+historyText+question);
    current=K.predict(model,lastPrompt);
    const result=K.generate(model,lastPrompt,settings);
    $('answer').textContent=result.text||'∅';
    current.probs.map((p,i)=>[p,i]).sort((a,b)=>b[0]-a[0]).slice(0,4).forEach(([p,i])=>{
      const line=add('bars','div',K.tok.vocab[i],'line');
      const value=document.createElement('span');value.textContent=pct(p);line.append(value);
      const bar=add('bars','div','','track');
      const fill=document.createElement('div');fill.style.width=pct(p);bar.append(fill);
    });
    result.trace.forEach(t=>add('chips','span',t.token+' '+pct(t.prob)));
    $('stop').textContent=result.trace.at(-1)?.token==='<end>'?'End token reached.':'Stopped at the token limit.';
    draw();
    if(V===15&&send){
      add('log','div',question,'user');add('log','div',result.text||'∅');
      historyText=question+' '+result.text+'. ';
      $('swap').textContent=question.includes('Leo')?'Ask about Maya':'Ask about Leo';
      $('log').scrollTop=$('log').scrollHeight;
    }
  }catch(e){$('err').textContent=e.message;}
}
function show(msg){
  clearChat();
  const r=K.evaluate(model);
  $('scores').replaceChildren();
  const cells=[['Weights',Object.values(model.net.params).reduce((s,t)=>s+t.x.length,0)],
    ['Story steps',model.pre],['QA steps',model.qa],['QA hits',r.hits+'/'+r.total]];
  if(V>=12){
    let sum=0,count=0;
    for(const story of new Set(K.D.test.map(e=>e.story))){
      const seq=[0,...K.tok.encode(story),1],p=K.T.run(model.net,seq.slice(0,-1)).probs;
      p.forEach((row,i)=>{sum-=Math.log(Math.max(1e-30,row[seq[i+1]]));count++});
    }
    cells.push(['Story loss',(sum/count).toFixed(3)]);
  }
  for(const [title,value] of cells){
    const box=add('scores','div','');
    const l=document.createElement('small'),b=document.createElement('b');
    l.textContent=title;b.textContent=value;box.append(l,b);
  }
  $('trail').textContent=msg;
  if(V!==15)run();else $('answer').textContent='Send a question to begin.';
}
$('form').onsubmit=e=>{e.preventDefault();run(true)};
$('swap').onclick=()=>{
  $('q').value=$('q').value.includes('Leo')?K.D.ask(0):K.D.ask(1);
  run(true);
};
$('swap').textContent='Switch person';
$('clear').onclick=()=>{clearChat();$('q').value=K.D.ask(0)};
$('story').oninput=clearChat;
$('q').oninput=clearOutput;
$('reset').onclick=()=>{model=K.init();show('Random weights, seed 123.')};
$('original').onclick=()=>{model=K.restore(trained);show('Restored the included model.')};
$('base').onclick=()=>{model=K.restore(pretrained,true);show('Loaded V12 before question training.')};
document.querySelectorAll('[data-n]').forEach(b=>b.onclick=async()=>{
  const buttons=document.querySelectorAll('button,input,textarea');
  buttons.forEach(x=>x.disabled=true);
  try{
    const n=+b.dataset.n;
    for(let i=0;i<n;i+=100){
      $('trail').textContent='Training '+(i+100)+' of '+n+' steps…';
      await new Promise(resolve=>setTimeout(resolve,5));
      K.train(model,100);
    }
    show('Updated in this tab. Save weights before leaving.');
  }finally{buttons.forEach(x=>x.disabled=false);}
});
$('save').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(K.save(model))],{type:'application/json'}));
  a.download='kite-v'+V+'-'+model.net.steps+'.json';a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
$('load').onclick=()=>$('file').click();
$('file').onchange=async()=>{
  const file=$('file').files[0];if(!file)return;
  try{
    if(file.size>3000000)throw Error();
    model=K.restore(JSON.parse(await file.text()));show('Loaded '+file.name);
  }catch{$('trail').textContent='Invalid V'+V+' checkpoint. Existing weights retained.'}
  $('file').value='';
};
show('Loaded offline weights. Reset to train from scratch.');
