const tokens = s => new Set(String(s || '').toLowerCase().match(/[\p{L}\p{N}]+/gu));
function overlap(a,b) {
  let n=0;
  for(const word of a) if(b.has(word)) n++;
  return n / Math.sqrt(Math.max(1,a.size*b.size));
}
function features({task,history,candidate_elements}) {
  const query=tokens(task), past=tokens((history||'').slice(-400));
  return JSON.parse(candidate_elements).map(({candidate_id:id,text,attrs,tag})=>{
    const label=tokens(text), fields=tokens(attrs);
    return {id, x:[overlap(query,label),overlap(query,fields),overlap(past,label),
      overlap(past,fields), ...['button','input','select','textarea','a','div','label'].map(t=>Number(tag===t))]};
  });
}
function rank(items,w) {
  const score = a => a.x.reduce((s,v,i)=>s+v*w[i],0);
  return items.map(a=>({...a,score:score(a)})).sort((a,b)=>b.score-a.score);
}
module.exports={features,rank};
