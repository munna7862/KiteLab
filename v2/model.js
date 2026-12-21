'use strict';
const KiteV2 = (() => {
  const names = ['Maya','Leo','Sam','Noor','Ava','Eli'];
  const objects = ['kite','bicycle','ball','book'];
  const colors = ['red','blue','green','yellow','purple','orange','unknown'];
  const UNKNOWN = 6, D = 8, scale = Math.sqrt(2 * D);
  const rows = (n, fn) => Array.from({length:n}, (_,i) => fn(i));
  const shape = {personQ:[6,D], personK:[6,D], objectQ:[4,D], objectK:[4,D],
                 values:[7,7], missing:[1,1]};
  function random(seed) {
    return () => {
      seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
  }
  function tables(fill) {
    const result = {};
    for (const [key,[n,m]] of Object.entries(shape))
      result[key] = rows(n, () => rows(m, fill));
    return result;
  }
  function init(seed=42) {
    const rand = random(seed);
    return {format:'kite-v2', steps:0, weights:tables(() => rand() - 0.5)};
  }
  function restore(data) {
    if (data?.format !== 'kite-v2' || !Number.isSafeInteger(data.steps) || data.steps < 0)
      throw Error('Choose a KiteLab V2 checkpoint.');
    const model = init();
    for (const [key,[n,m]] of Object.entries(shape)) {
      const a = data.weights?.[key];
      if (!Array.isArray(a) || a.length !== n || !a.every(row =>
        Array.isArray(row) && row.length === m &&
        row.every(v => Number.isFinite(v) && Math.abs(v) < 100)))
        throw Error('Invalid weights for ' + key);
      model.weights[key] = a.map(row => row.slice());
    }
    model.steps = data.steps;
    return model;
  }
  const dot = (a,b) => a.reduce((s,x,i) => s + x*b[i], 0);
  function softmax(scores) {
    const max = Math.max(...scores);
    const exp = scores.map(x => Math.exp(x - max));
    const sum = exp.reduce((a,b) => a+b);
    return exp.map(x => x/sum);
  }
  function check(ids, bounds) {
    if (!Array.isArray(ids) || ids.length !== bounds.length ||
        !bounds.every((n,i) => Number.isInteger(ids[i]) && ids[i]>=0 && ids[i]<n))
      throw Error('Check the person, object and color IDs.');
  }

  // Forward pass. Each fact is [person, object, color].
  function predict(model, facts, question) {
    check(question,[6,4]);
    if (!Array.isArray(facts) || facts.length !== 4) throw Error('Enter four facts.');
    const seen = new Set();
    for (const fact of facts) {
      check(fact,[6,4,6]);
      const id = fact[0]*4 + fact[1];
      if (seen.has(id)) throw Error('Use each person and object combination only once.');
      seen.add(id);
    }
    const w = model.weights, [p,o] = question;
    // Equivalent to concatenating the two vectors before taking a dot product.
    const scores = facts.map(([who,what]) => (
      dot(w.personQ[p], w.personK[who]) +
      dot(w.objectQ[o], w.objectK[what])
    ) / scale);
    scores.push(w.missing[0][0]); // A learned score for "no match".
    const attention = softmax(scores);
    const ids = [...facts.map(f => f[2]), UNKNOWN];
    const logits = rows(7, j => dot(attention, ids.map(c => w.values[c][j])));
    const probs = softmax(logits);
    return {scores,attention,probs,answer:probs.indexOf(Math.max(...probs))};
  }

  // Training data always includes near misses on both parts of the question.
  const heldColor = (p,o) => (p+o)%6;
  function example(rand, test=false, absent=rand()<0.35) {
    const pick = n => Math.floor(rand()*n);
    const p = pick(6), o = pick(4);
    const p2 = (p+1+pick(5))%6, o2 = (o+1+pick(3))%4;
    const pairs = [[p,o2],[p2,o],[p2,o2]];
    if (!absent) pairs.push([p,o]);
    else {
      let a,b;
      do { a=pick(6); b=pick(4); } while (a===p || a===p2 || b===o);
      pairs.push([a,b]);
    }
    const facts = pairs.map(([a,b]) => {
      const excluded = heldColor(a,b);
      const c = test && a===p && b===o ? excluded : (excluded+1+pick(5))%6;
      return [a,b,c];
    });
    const label = absent ? UNKNOWN : facts[3][2];
    for (let i=3; i>0; i--) {
      const j=pick(i+1);
      [facts[i],facts[j]] = [facts[j],facts[i]];
    }
    return {facts,question:[p,o],label};
  }
  function loss(pred,label) { return -Math.log(Math.max(1e-30,pred.probs[label])); }
  function gradients(model,e) {
    const {facts,question,label} = e, [p,o] = question;
    const w = model.weights, g = tables(() => 0);
    const pred = predict(model,facts,question);
    const dz = pred.probs.map((v,j) => v - Number(j===label));
    const ids = [...facts.map(f => f[2]), UNKNOWN];
    const da = ids.map((c,i) => {
      for (let j=0; j<7; j++) g.values[c][j] += pred.attention[i]*dz[j];
      return dot(w.values[c],dz);
    });
    const mean = dot(pred.attention,da);
    const ds = da.map((v,i) => pred.attention[i]*(v-mean));
    g.missing[0][0] = ds[4];
    facts.forEach(([a,b],i) => {
      const factor = ds[i]/scale;
      for (let d=0; d<D; d++) {
        g.personQ[p][d] += factor*w.personK[a][d];
        g.personK[a][d] += factor*w.personQ[p][d];
        g.objectQ[o][d] += factor*w.objectK[b][d];
        g.objectK[b][d] += factor*w.objectQ[o][d];
      }
    });
    return g;
  }
  function train(model,count,rate=0.32) {
    if (!Number.isSafeInteger(count) || count<0 || !Number.isSafeInteger(model.steps+count))
      throw Error('Invalid training step count.');
    for (let t=0; t<count; t++) {
      const rand = random(Math.imul(model.steps+1,2654435761)^12345);
      const g = gradients(model,example(rand));
      for (const [key,matrix] of Object.entries(model.weights))
        matrix.forEach((row,i) => {
          for (let j=0; j<row.length; j++) row[j] -= rate*g[key][i][j];
        });
      model.steps++;
    }
    return model;
  }
  function evaluate(model) {
    const rand = random(97851);
    let held=0, absent=0, total=0;
    for (let i=0; i<800; i++) {
      const e=example(rand,true,i>=600);
      const pred=predict(model,e.facts,e.question);
      if (pred.answer===e.label) i<600 ? held++ : absent++;
      total += loss(pred,e.label);
    }
    return {held,absent,loss:total/800};
  }
  return {names,objects,colors,init,predict,train,restore,gradients,random,example,loss,evaluate};
})();
if (typeof module!=='undefined') module.exports=KiteV2;
