'use strict';
const $=id=>document.getElementById(id);
const live=location.hostname==='127.0.0.1'&&location.protocol==='http:';
const chat=V>=32,presets=['learning','experimental'];
let preset='learning',net,historyRows=[],practice=false,abort,busy=false,seed=0;
const info=()=>net.info;
const pct=x=>(100*x).toFixed(1)+'%';
const say=msg=>$('notice').textContent=msg;
function add(id,tag,text,cls=''){
 const a=document.createElement(tag);a.textContent=text;a.className=cls;$(id).append(a);return a;
}
function table(id,cols,rows,mark=false){
 $(id).replaceChildren();
 for(const [i,row] of [cols,...rows].entries()){
  const tr=add(id,'tr','',mark&&i&&row[1]!==row[2]?'miss':'');
  row.forEach(value=>{const td=document.createElement(i?'td':'th');td.textContent=value;tr.append(td)});
 }
}
function draw(data){
 if(!data.length)return;
 const max=Math.max(.01,...data.flatMap(a=>a.slice(1)).filter(Number.isFinite));
 const path=i=>data.filter(row=>row[i]!==null).map(row=>(12+330*row[0]/Math.max(1,data.at(-1)[0]))+','+(147-135*row[i]/max)).join(' ');
 $('plot').innerHTML='<svg viewBox="0 0 358 168" role="img" aria-label="Training and validation losses"><path stroke="#bfcfc7" fill="none" d="M12 9V147H343 M12 80H343"/><polyline stroke="#b1671e" stroke-width="2" fill="none" points="'+path(1)+'"/><polyline stroke="#0f7761" stroke-width="2.5" fill="none" points="'+path(2)+'"/><text x="12" y="163" font-size="11">0</text><text x="343" y="163" font-size="11" text-anchor="end">'+data.at(-1)[0]+' updates</text></svg>';
 $('runinfo').textContent='Green · validation '+data[0][2].toFixed(4)+' → '+data.at(-1)[2].toFixed(4)+'   |   Amber · training '+(data.at(-1)[1]??0).toFixed(4);
}
function metrics(){
 const s=info();
 $('summary').replaceChildren();
 for(const [key,n] of [['Parameters',s.parameters.toLocaleString()],['Context',s.config.context+' tokens'],['Vocabulary',s.config.vocab],['Updates',s.step]]){
  const box=add('summary','div','');
  for(const tag of ['small','b']){const u=document.createElement(tag);u.textContent=tag==='b'?n:key;box.append(u)}
 }
 draw(s.history);
 const rows=presets.map(p=>checkpoints[p].info);
 table('comparison',['Included preset','Width','Blocks','Updates','CPU time','Targets/s'],rows.map((r,i)=>[presets[i],r.config.width,r.config.depth,r.steps,r.seconds.toFixed(1)+' s',Math.round(r.tokens/r.seconds)]));
 table('metrics',['Included preset','Train loss','Validation','Test loss','Perplexity','Exact answers'],rows.map((r,i)=>[presets[i],...Object.values(r.loss).map(n=>n.toFixed(4)),r.perplexity.toFixed(3),r.testHits?r.testHits.join('/'):'—']));
 $('scope').textContent=chat?'This is V35’s test set, kept for comparison. It has 112 familiar questions and 8 reworded capitals, so one score hides the difference. See the question types above. The loss covers answer and stop tokens only. Results refer to included PyTorch weights.':'Loss is measured per next token. Many continuations are possible for each prompt. Perplexity is comparable only with the same tokenizer and split.';
 $('speedSection').hidden=V<33;
 if(V>=33){
  const r=checkpoints[preset].info;
  $('speed').textContent='Median CPU throughput for a fixed 16-token continuation · full prefix '+r.speed[0]+' tokens/s · KV cache '+r.speed[1]+' · int8 with cache '+r.speed[2]+'. Serialized weights '+r.sizes.map(n=>(n/1048576).toFixed(2)+' MiB').join(' → ')+'. Int8 test loss '+r.int8loss.toFixed(4)+'.';
 }
 examples();byType();
 $('matrix').replaceChildren();$('head').replaceChildren();$('layer').replaceChildren();
 Object.keys(net.w).forEach(k=>$('matrix').add(new Option(k,k)));
 for(let i=0;i<s.config.depth;i++)$('layer').add(new Option('Layer '+(i+1),i));
 for(let i=0;i<4;i++)$('head').add(new Option('Head '+(i+1),i));
 $('mode').textContent=(practice?'Practice · ':'Included · ')+(live?'Local PyTorch':'Offline browser');
 histogram();explore();
}
function examples(){
 const rows=checkpoints[preset].info.examples.filter(e=>e[0]===$('split').value);
 table('examples',['Prompt','Reference','Greedy output'],rows.map(e=>e.slice(1)),chat);
}
function byType(){
 // Saved by experiment.py. Each cell is the average over three seeds, then the lowest and highest run.
 for(const name of ['final','dev'])if(results[name])table(name+'Types',results[name][0],results[name].slice(1));
}
function histogram(){
 const x=net.w[$('matrix').value],b=Array(32).fill(0);
 let lo=Infinity,hi=-Infinity;
 for(const v of x){lo=Math.min(v,lo);hi=Math.max(v,hi)}
 for(const v of x)b[Math.floor(31*(v-lo)/(hi-lo||1))]++;
 $('hist').replaceChildren();
 for(const n of b){const bar=add('hist','div','');bar.style.height=100*n/Math.max(...b)+'%';bar.title=n+' weights'}
 $('dist').textContent=x.length.toLocaleString()+' weights · '+lo.toFixed(5)+' to '+hi.toFixed(5);
}
function explore(){
 const ids=net.encode($('explore').value.slice(0,350));
 $('pieces').replaceChildren();for(const i of ids)add('pieces','span',net.label(i)+' · '+i);
 $('vocab').textContent=ids.length+' tokens · '+(V===26?'Unseen characters map to �.':net.t.merges.length+' BPE merges. A single byte can display as � before the remaining bytes arrive.');
}
function inspect(){
 $('att').replaceChildren();
 if(!net.preview)return;
 const {ids,maps}=net.preview;
 maps[+$('layer').value][+$('head').value].forEach((p,i)=>{
   const box=add('att','span',net.label(ids[i])+' '+pct(p));
   box.style.background='rgba(15,112,87,'+(.06+.9*p)+')';if(p>.5)box.style.color='white';
 });
}
function preview(ids){
 net.start(ids);
 net.preview={ids:net.prefix.slice(),maps:net.maps};inspect();
 $('length').textContent=ids.length+' prompt tokens · '+(ids.length>net.c.context?'Oldest tokens truncated':'Context '+net.c.context);
 $('probs').replaceChildren();
 const top=Math.max(...net.scores),p=Array.from(net.scores,v=>Math.exp(v-top)),sum=p.reduce((a,b)=>a+b);
 p.map((v,i)=>[v/sum,i]).sort((a,b)=>b[0]-a[0]).slice(0,4).forEach(([v,i])=>{
  add('probs','div',net.label(i)+'   '+pct(v),'line');
  const track=add('probs','div','','track'),bar=document.createElement('div');bar.style.width=pct(v);track.append(bar);
 });
}
async function api(path,body){
 const res=await fetch('/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-KiteLab':'1'},body:JSON.stringify({preset,...body})});
 const data=await res.json();if(data.error)throw Error(data.error);return data;
}
async function generate(){
 if(busy)return;
 const text=$('input').value;
 if(!text.trim())return;
 say('');busy=true;abort=new AbortController();
 for(const b of document.querySelectorAll('[data-size],#go,#reset,#clear,#follow,#practice,#original'))b.disabled=true;
 $('stop').hidden=false;$('answer').textContent='';$('time').textContent='';$('chips').replaceChildren();
 const opts={preset,text,practice,history:historyRows.slice(-3),system:$('system').value,temp:+$('temperature').value,k:+$('k').value,p:+$('p').value,limit:+$('limit').value,cached:$('cache').checked,quant:$('quant').checked,seed:42+seed++};
 const ids=net.prompt(text,opts.history,opts.system);
 let output='',n=0;
 function emit(token,s){output=s;n++;$('answer').textContent=s;add('chips','span',net.label(token))}
 try{
  preview(ids);
  const start=performance.now();
  if(live){
   const res=await fetch('/generate',{method:'POST',headers:{'Content-Type':'application/json','X-KiteLab':'1'},body:JSON.stringify(opts),signal:abort.signal});
   if(!res.ok)throw Error((await res.json()).error);
   const reader=res.body.pipeThrough(new TextDecoderStream()).getReader();
   let buf='';
   for(;;){
    const part=await reader.read();if(part.done)break;
    buf+=part.value;const lines=buf.split('\n');buf=lines.pop();
    for(const line of lines)if(line)emit(...JSON.parse(line));
   }
  }else{
   const result=[];
   for(let i=0;i<opts.limit;i++){
    if(abort.signal.aborted)break;
    const id=net.pick(opts.temp,opts.k,opts.p);
    if(id===2)break;
    result.push(id);emit(id,net.decode(result));
    if(i%2===0)await new Promise(r=>setTimeout(r,10));
    net.append(id,opts.cached);
   }
  }
  $('time').textContent=n+' output tokens · '+((performance.now()-start)/1000).toFixed(2)+' s including display';
  if(!n)$('answer').textContent='End token';
  if(V>=35&&output&&!abort.signal.aborted){
    historyRows.push([text,output]);add('transcript','div',text,'user');add('transcript','div',output);
    $('transcript').scrollTop=$('transcript').scrollHeight;$('input').value='';
  }
 }catch(e){if(e.name!=='AbortError')say(e.message)}
 finally{busy=false;$('stop').hidden=true;for(const b of document.querySelectorAll('[data-size],#go,#reset,#clear,#follow,#original'))b.disabled=false}
}
function reset(){
 historyRows=[];$('transcript').replaceChildren();$('system').value='';$('input').value=initial;
 generate();
}
function select(name,bundle){
 preset=name;practice=!!bundle;net=new LocalGPT(bundle||checkpoints[name]);
 document.querySelectorAll('[data-size]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.size===name)));
 metrics();reset();
}
$('split').onchange=examples;$('matrix').onchange=histogram;$('head').onchange=$('layer').onchange=inspect;$('explore').oninput=explore;
$('form').onsubmit=e=>{e.preventDefault();generate()};
$('stop').onclick=()=>abort.abort();$('reset').onclick=reset;
$('clear').hidden=$('follow').hidden=$('systemBox').hidden=V<35;
$('clear').onclick=()=>{
 historyRows=[];say('');
 for(const id of ['answer','transcript','chips','probs','time','length','att'])$(id).replaceChildren();
 $('input').value='';$('input').focus();
};
$('follow').onclick=()=>{$('input').value='What color is it?';generate()};
$('mainTitle').textContent=V>=35?'Conversation':chat?'Ask the model':'Continue the text';
$('what').textContent=chat?'Instruction':'Prompt';
$('go').textContent=V>=35?'Send':'Generate';
$('engine').textContent=(live?'Local PyTorch generates the answer.':'This page runs the compact int8 weight export locally.')+' The inspector uses browser weights. Temperature zero selects the most likely token. Older context rolls off at the model limit.';
$('origin').textContent=chat?'Both presets start from V31. Practice fine-tuning uses train.jsonl or your own file and preserves the included checkpoints.':'Training starts with random weights. Practice models are saved separately for each preset.';
$('quantBox').hidden=!(live&&V>=33);
for(const id of ['temperature','p','k','limit']){
 $(id).oninput=()=>$(id+'Out').textContent=$(id).value;$(id).oninput();
}
document.querySelectorAll('[data-size]').forEach(b=>b.onclick=()=>select(b.dataset.size));
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('[data-tab]').forEach(t=>{t.setAttribute('aria-pressed',String(b===t));$(t.dataset.tab).hidden=t!==b});
});
$('offline').hidden=live;$('live').hidden=!live;
if(live){
 $('hint').textContent=chat?'Optional UTF-8 JSONL with instruction and answer strings. Leave blank to use train.jsonl.':'Optional UTF-8 text, one document per line. Leave blank to use train.txt.';
 async function poll(){
  try{
   const s=await(await fetch('/status')).json(),running=s.state==='training';
   $('state').textContent=[s.preset,s.state,s.step?s.step+' / '+s.steps:'',s.message].filter(Boolean).join(' · ');
   $('progress').value=s.steps?s.step/s.steps:0;
   $('train').disabled=running;$('pause').disabled=!running;$('resume').disabled=running||!s.available[preset][1]||s.state==='finished'&&s.preset===preset;
   $('practice').disabled=busy||!s.available[preset][0];
   if(s.history&&s.preset===preset&&running)draw(s.history);
  }catch{say('Local server stopped. Start it again to continue.')}
 }
 async function train(resume){
  try{
   const file=$('dataset').files[0];
   if(!resume&&file?.size>500000)throw Error('Choose a dataset under 500 KB.');
   await api('train',{steps:+$('steps').value,text:!resume&&file?await file.text():'',resume});poll();
  }catch(e){say(e.message)}
 }
 $('train').onclick=()=>train(false);$('resume').onclick=()=>train(true);$('pause').onclick=()=>api('pause',{});
 $('practice').onclick=async()=>{try{select(preset,await api('practice',{}))}catch(e){say(e.message)}};
 $('original').onclick=()=>select(preset);setInterval(poll,1000);poll();
}
select('learning');
