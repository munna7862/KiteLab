'use strict';
const Data=(()=>{
  const names=['Maya','Leo','Sam','Ava'],colors=['red','blue','green','yellow'];
  const facts=(a,b,c,d)=>names[a]+' has a '+colors[c]+' kite. '+names[b]+' has a '+colors[d]+' kite.';
  const ask=a=>"What color is "+names[a]+"'s kite?";
  const corpus=[],train=[],test=[];
  for(let a=0;a<4;a++)for(let b=0;b<4;b++)if(a!==b)
    for(let c=0;c<4;c++)for(let d=0;d<4;d++)if(c!==d){
      const story=facts(a,b,c,d);
      const held=(a*3+b*7+c*11+d*13)%9===0;
      if(!held)corpus.push(story);
      for(let i=0;i<2;i++){
        const q=ask(i?b:a),reply=colors[i?d:c];
        (held?test:train).push({story,q,reply,follow:ask(i?a:b),other:colors[i?c:d]});
      }
    }
  const lexicon=corpus.join(' ')+' '+names.map((_,i)=>ask(i)).join(' ').repeat(3)+' bicycle';
  return {names,colors,facts,ask,corpus,train,test,lexicon};
})();
if(typeof module!=='undefined')module.exports=Data;
