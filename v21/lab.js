'use strict';
const el=id=>document.getElementById(id);
let previous='';
function add(parent,tag,text,cls=''){
 const x=document.createElement(tag);x.className=cls;x.textContent=text;
 el(parent).append(x);return x;
}
const pct=x=>(100*x).toFixed(2)+'%';
function clear(){
 previous='';
 for(const id of ['chat','answer','error','trace','bars','message','resolved'])el(id).replaceChildren();
}
function run(send=false){
 el('error').textContent='';
 const net=el('size').value==='medium'?mediumData:modelData;
 let q=el('q').value.trim();
 if(version===25)q=Engine.resolve(q,previous);
 const res=Engine.answer(net,version,el('story').value,q,+el('min').value);
 el('answer').textContent=res.label;
 el('message').textContent=res.reason||(pct(res.score)+' model score');
 el('resolved').textContent=q;
 el('trace').replaceChildren();el('bars').replaceChildren();
 if(res.trace.length)add('trace','p',res.trace.join('   •   '));
 res.facts.forEach((f,i)=>{
   const ref='['+res.refs[i].join(', ')+'] ';
   if(res.attention){
     add('bars','div',ref+f+'   '+pct(res.attention[i]));
     const bar=add('bars','div','','meter'),fill=document.createElement('div');
     fill.style.width=pct(res.attention[i]);bar.append(fill);
   }
   add('trace','div',ref+res.refs[i].map(n=>res.lines[n-1]).join(' → '));
 });
 if(!res.facts.length)add('trace','p',res.reason);
 if(version===25&&send){
   add('chat','div',el('q').value,'user');add('chat','div',res.label+' · '+(res.reason||q));
   previous=q;el('chat').scrollTop=el('chat').scrollHeight;
 }
 const s=net.stats;el('stats').replaceChildren();
 for(const [key,value] of [['Weights',s.weights.toLocaleString()],['Weight memory',(s.bytes/1024).toFixed(0)+' KiB'],['Updates',s.steps],['Time',s.seconds+' s'],['Validation',s.hits+'/'+s.n]]){
   const box=add('stats','div','');
   const label=document.createElement('small'),b=document.createElement('b');
   label.textContent=key;b.textContent=value;box.append(label,b);
 }
 el('run').textContent=(version>=22?'V21 checkpoint reused. ':'')+'Before training '+s.before+'/'+s.n+' on a fixed synthetic sample. Each statement becomes one token. This prompt uses '+(res.facts.length+1)+' tokens after preprocessing.';
}
function restore(){clear();el('story').value=demo[0];el('q').value=demo[1];el('min').value=.75;el('cut').textContent='75%';run(version===25)}
el('ask').onsubmit=e=>{e.preventDefault();run(true)};
el('restore').onclick=restore;
el('story').oninput=clear;
el('threshold').hidden=version<23;
el('min').oninput=()=>{el('cut').textContent=pct(+el('min').value);run()};
el('follow').hidden=version!==25;
el('follow').onclick=()=>{el('q').value='What about David?';run(true)};
el('size').hidden=version!==17;
el('size').onchange=()=>run();
el('browse').hidden=version<24;
el('browse').onclick=()=>el('file').click();
el('file').onchange=async()=>{
 const f=el('file').files[0];if(!f)return;
 el('file').value='';
 if(f.size>100000){el('error').textContent='Choose a text document under 100 KB.';return}
 clear();el('story').value=await f.text();el('q').value='';el('q').focus();
};
for(const g of comparison){
 const row=add('compare','tr','');
 for(const x of [g.group,g.correct,g.current,g.n]){
   const cell=document.createElement('td');cell.textContent=x;row.append(cell);
 }
}
restore();
