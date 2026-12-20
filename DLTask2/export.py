import json, joblib
from pathlib import Path
trees=[]
for m in joblib.load('model.joblib').estimators_:
    t=m.tree_
    trees.append([[int(f),float(h),int(l),int(r)] if l>=0 else int(v.argmax()) for f,h,l,r,v in zip(t.feature,t.threshold,t.children_left,t.children_right,t.value)])
s=Path('index.html').read_text()
s=s[:s.index('async function api')]+f"""const trees={json.dumps(trees)},samples={Path('samples.json').read_text()},scores={Path('scores.json').read_text()}
pdf.href='DLTask2.pdf'
"""+"""async function api(path,body){
if(path==='/scores')return scores
let [,,g,i]=path.split('/'),[pixels,label]=body?[body.pixels,null]:samples[g][i],prob=Array(10).fill(0)
for(let t of trees){let n=t[0];while(Array.isArray(n))n=t[pixels[n[0]]<=n[1]?n[2]:n[3]];prob[n]++}
return {pixels,label,prob:prob.map(v=>v/trees.length)}}
"""+s[s.index('function route'):]
Path('DLTask2.html').write_text(s)
