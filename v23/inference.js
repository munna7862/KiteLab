'use strict';
// CPU inference over PyTorch state_dict arrays. All training lives in Python.
const Engine=(()=>{
const names='maya leo sam ava eli nora david john lina noor'.split(' ');
const colors='red blue green yellow orange purple'.split(' ');
const objects='kite ball bicycle book'.split(' ');
const words=s=>s.toLowerCase().match(/[a-z]+/g)||[];
const member=(s,list)=>words(s).find(w=>list.includes(w))||'';
const dot=(x,y)=>x.reduce((s,v,i)=>s+v*y[i],0);
const add=(x,y)=>x.map((a,i)=>a+y[i]);
function softmax(x){
 const m=Math.max(...x),a=x.map(v=>Math.exp(v-m)),z=a.reduce((x,y)=>x+y);
 return a.map(v=>v/z);
}
function infer(data,facts,q){
 const w=data.params,[d,depth]=data.stats.shape,h=d/4;
 const linear=(x,k)=>w[k+'.weight'].map((row,i)=>dot(x,row)+w[k+'.bias'][i]);
 function norm(x,k){
   const mean=x.reduce((a,b)=>a+b)/d;
   const sd=Math.sqrt(x.reduce((a,b)=>a+(b-mean)**2,0)/d+1e-5);
   return x.map((v,i)=>(v-mean)/sd*w[k+'.weight'][i]+w[k+'.bias'][i]);
 }
 let x=[...facts,q].map((s,i)=>{
   const ask=i===facts.length;
   const ids=words(s).filter(t=>ask||[...names,...colors,...objects].includes(t)).map(t=>data.vocab.indexOf(t)).filter(t=>t>=0);
   return [ask?2:1,...ids].map(id=>w['embed.weight'][id]).reduce(add);
 });
 let attention;
 for(let l=0;l<depth;l++){
   const key='blocks.'+l+'.';
   const all=x.map(row=>linear(norm(row,key+'ln1'),key+'qkv'));
   x=x.map((row,i)=>{
     const combined=[];
     for(let j=0;j<d;j+=h){
       const query=all[i].slice(j,j+h);
       const p=softmax(all.slice(0,i+1).map(y=>dot(query,y.slice(d+j,d+j+h))/Math.sqrt(h)));
       if(!l&&!j&&i===facts.length)attention=p.slice(0,i);
       for(let k=0;k<h;k++)combined.push(p.reduce((s,a,r)=>s+a*all[r][2*d+j+k],0));
     }
     const a=add(row,linear(combined,key+'out'));
     const hidden=linear(norm(a,key+'ln2'),key+'ff.0').map(v=>Math.max(0,v));
     return add(a,linear(hidden,key+'ff.2'));
   });
 }
 const p=softmax(linear(norm(x.at(-1),'norm'),'head')),score=Math.max(...p);
 return {label:data.labels[p.indexOf(score)],score,attention};
}
function resolve(q,previous){
 if(previous&&!member(q,objects)){
   const p=member(q,names),o=member(previous,objects);
   if(p&&o)return 'What color is '+p+"'s "+o+'?';
 }
 return q;
}
function prepare(text,q,v){
 const lines=text.split(/[.!?\n]+/).map(s=>s.trim()).filter(Boolean);
 const records=[],trace=[];
 const stop=reason=>({reason,trace,lines,facts:[],refs:[]});
 for(let i=0;i<lines.length;i++){
   const s=lines[i],tokens=words(s),ns=tokens.filter(w=>names.includes(w));
   const o=member(s,objects),c=member(s,colors);
   if(v>=22&&tokens.some(w=>['gives','gave','passes','passed'].includes(w))){
     if(ns.length!==2||!o)return stop('Unsupported transfer');
     const sources=records.filter(r=>r.p===ns[0]&&r.o===o);
     if(sources.length!==1)return stop('No unique source for the transfer');
     sources[0].p=ns[1];sources[0].refs.push(i+1);
     trace.push(ns[0]+' → '+ns[1]+' ('+o+')');
   }else if(ns.length===1&&o&&c)records.push({p:ns[0],o,c,refs:[i+1]});
 }
 const reverse=words(q).includes('who'),obj=member(q,objects),key=member(q,reverse?colors:names);
 const supports=r=>r.o===obj&&(reverse?r.c:r.p)===key;
 let picked=records;
 if(v>=24){
   const terms=[...new Set(words(q).filter(w=>[...names,...objects,...colors].includes(w)))].sort();
   const bags=records.map(r=>[r.p,r.o,r.c]);
   const idf=terms.map(w=>1+Math.log((1+records.length)/(1+bags.filter(b=>b.includes(w)).length)));
   records.forEach((r,i)=>{r.rank=terms.reduce((sum,t,j)=>sum+(bags[i].includes(t)?idf[j]:0),0)});
   picked=records.filter(r=>r.rank>0).sort((a,b)=>b.rank-a.rank).slice(0,6).sort((a,b)=>a.refs[0]-b.refs[0]);
 }
 const facts=picked.map(r=>r.p+' has a '+r.c+' '+r.o+'.');
 const refs=picked.map(r=>r.refs);
 let reason='';
 if(v>=23){
   const match=records.filter(supports);
   if(!key||!obj||!match.length)reason='No supporting fact';
   else if(new Set(match.map(r=>reverse?r.p:r.c)).size!==1)reason='Conflicting or multiple answers';
   else if(!picked.some(supports))reason='Evidence outside retrieval window';
 }
 if(!reason&&(!facts.length||facts.length>8))reason='Use one to eight supported facts';
 return {facts,refs,trace,lines,reason};
}
function answer(data,v,text,q,threshold=.75){
 const dataIn=prepare(text,q,v);
 if(dataIn.reason)return {...dataIn,label:'unknown'};
 const out=infer(data,dataIn.facts,q);
 if(v>=23&&out.score<threshold){out.label='unknown';dataIn.reason='Below confidence threshold'}
 return {...dataIn,...out};
}
return {answer,resolve};
})();
if(typeof module!=='undefined')module.exports=Engine;
