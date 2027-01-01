const {rank}=require('../reranker');
function shortlist(items,w,k){
  return rank(items,w).slice(0,k).map(a=>a.id);
}
// Decode a model response against this request's local, 1-based candidate IDs.
function decode({uid,op,value},ids){
  if(!Number.isInteger(uid)||uid<1||uid>ids.length) throw Error('Invalid uid');
  if(!['CLICK','TYPE','SELECT'].includes(op)) throw Error('Invalid op');
  if(op!=='CLICK' && (typeof value!=='string'||!value.trim())) throw Error('Missing value');
  return {op,target_id:ids[uid-1],value:op==='CLICK'?'':value};
}
module.exports={shortlist,decode};
