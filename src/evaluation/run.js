const cfg=require('../../configs/default.json');
const rows=require('../preprocessing/csv');
const {features}=require('../reranker');
const {fold,fit}=require('../training');
const {shortlist}=require('../inference');
const train=[],valid=[];
const source=process.argv[2]?rows(process.argv[2]):require('../../data/demo.json');
for(const r of source){
  const items=features(r);
  if(!r.site_token||!r.target_id||!items.some(a=>a.id===r.target_id)||
     new Set(items.map(a=>a.id)).size!==items.length) throw Error('Invalid labeled example');
  const dest=fold(r.site_token,cfg.folds)===cfg.validationFold?valid:train;
  dest.push({site:r.site_token,items,target:r.target_id,op:r.op});
}
if(!train.length||!valid.length) throw Error('Need sites in both splits');
for(const group of [train,valid]) console.log(group.length,'rows',new Set(group.map(r=>r.site)).size,'sites');
const w=fit(train,cfg.epochs);
function evaluate(name,weights,group=valid){
  const positions=group.map(r=>shortlist(r.items,weights,cfg.k).indexOf(r.target));
  const hits=positions.filter(i=>i===0).length, top=positions.filter(i=>i>=0).length;
  console.log(name,group.length,hits,top,...[hits,top].map(n=>(100*n/group.length).toFixed(2)+'%'));
}
console.log('model n hits@1 hits@'+cfg.k+' recall@1 recall@'+cfg.k);
evaluate('order',w.map(()=>0));
evaluate('overlap',w.map((_,i)=>Number(i<2)));
evaluate('perceptron',w);
for(const op of ['CLICK','TYPE','SELECT']){
  const group=valid.filter(r=>r.op===op);
  if(group.length) evaluate(op,w,group);
}
