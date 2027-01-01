const {rank}=require('../reranker');
const {createHash}=require('node:crypto');
function fold(site,n){
  return createHash('sha256').update(site).digest().readUInt32BE(0)%n;
}
// Averaged structured perceptron. Update only when the top candidate is wrong.
function fit(rows,epochs){
  const w=rows[0].items[0].x.map(()=>0), sum=w.slice();
  for(let pass=0;pass<epochs;pass++){
    for(const {items,target} of rows){
      const best=rank(items,w)[0], truth=items.find(a=>a.id===target);
      for(let i=0;i<w.length;i++){
        w[i]+=truth.x[i]-best.x[i];
        sum[i]+=w[i];
      }
    }
  }
  return sum.map(v=>v/(epochs*rows.length));
}
module.exports={fold,fit};
