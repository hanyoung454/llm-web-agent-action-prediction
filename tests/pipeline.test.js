const test=require('node:test');
const assert=require('node:assert/strict');
const {decode,shortlist}=require('../src/inference');
const {features}=require('../src/reranker');
const {fold,fit}=require('../src/training');
const demo=require('../data/demo.json');
test('UID is 1-based and scoped to the shortlist',()=>{
  assert.deepEqual(decode({uid:2,op:'CLICK'},['a','b']),{op:'CLICK',target_id:'b',value:''});
  assert.throws(()=>decode({uid:0,op:'CLICK'},['a']));
});
test('invalid actions and empty values fail closed',()=>{
  for(const op of ['TYPE','SELECT','OTHER']) assert.throws(()=>decode({uid:1,op,value:' '},['x']));
  assert.equal(decode({uid:1,op:'TYPE',value:'Oslo'},['x']).value,'Oslo');
});
test('labels do not enter candidate features',()=>{
  assert.deepEqual(features(demo[0]),features({...demo[0],target_id:'x',op:'CLICK'}));
});
test('site split and deterministic ranking',()=>{
  const train=demo.filter(r=>fold(r.site_token,5)!==0).map(r=>({items:features(r),target:r.target_id}));
  assert.equal(train.length,4);
  const w=fit(train,4);
  assert.deepEqual(w,fit(train,4));
  assert.deepEqual(shortlist(features(demo[3]),w,1),[demo[3].target_id]);
});
