const fs = require('node:fs');

// Parse quoted CSV fields, including embedded HTML, newlines and doubled quotes.
function* rows(path) {
  const s = fs.readFileSync(path,'utf8').replace(/^\uFEFF/,'');
  let start=0, quoted=false, fields=[], header;
  for(let i=0;i<=s.length;i++){
    if(s[i]==='"') quoted=!quoted;
    if(quoted || (i<s.length && s[i]!==',' && s[i]!=='\n')) continue;
    if(i===s.length && start===i && !fields.length) break;
    let v=s.slice(start,i).replace(/\r$/,'');
    fields.push(v.startsWith('"') ? v.slice(1,-1).replace(/""/g,'"') : v);
    start=i+1;
    if(s[i]===',') continue;
    if(!header) header=fields;
    else {
      if(fields.length!==header.length) throw Error('Invalid CSV width');
      yield Object.fromEntries(header.map((key,j)=>[key,fields[j]]));
    }
    fields=[];
  }
  if(quoted) throw Error('Unclosed quote');
}
module.exports = rows;
