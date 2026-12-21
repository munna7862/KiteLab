'use strict';
const Lex=(()=>{
  const split=s=>s.toLowerCase().replace(/’/g,"'").match(/[a-z]+|[^\sa-z]/g)||[];
  const join=a=>a.join(' ').replace(/ ([.,?!:])/g,'$1').replace(/ ' s\b/g,"'s");
  function merge(row,a,b){
    const out=[];
    for(let i=0;i<row.length;i++){
      if(row[i]===a&&row[i+1]===b){out.push(a+b);i++;}
      else out.push(row[i]);
    }
    return out;
  }
  function build(corpus,bpe){
    const tokens=split(corpus);
    const chars=t=>Array.from('▁'+t);
    const vocab=['<start>','<end>',...new Set(bpe?tokens.flatMap(chars):tokens)];
    const rules=[];
    if(bpe){
      let rows=tokens.map(chars);
      while(rules.length<100){
        const counts=new Map();
        for(const row of rows)for(let i=1;i<row.length;i++){
          const pair=row[i-1]+' '+row[i];
          counts.set(pair,(counts.get(pair)||0)+1);
        }
        const best=[...counts].sort((a,b)=>b[1]-a[1])[0];
        if(!best||best[1]<2)break;
        const [a,b]=best[0].split(' ');
        rules.push([a,b]);
        if(!vocab.includes(a+b))vocab.push(a+b);
        rows=rows.map(row=>merge(row,a,b));
      }
    }
    function encode(text){
      const ids=[];
      for(const word of split(text)){
        let pieces=bpe?chars(word):[word];
        for(const [a,b] of rules)pieces=merge(pieces,a,b);
        for(const piece of pieces){
          const id=vocab.indexOf(piece);
          if(id<0)throw Error('Unsupported token in “'+word+'”. See the examples.');
          ids.push(id);
        }
      }
      return ids;
    }
    function decode(ids){
      const parts=ids.filter(i=>i>1).map(i=>vocab[i]);
      return join(bpe?parts.join('').split('▁').filter(Boolean):parts);
    }
    return {vocab,rules,encode,decode};
  }
  return {build};
})();
if(typeof module!=='undefined')module.exports=Lex;
