"""Weakly supervised cell and operand ranking for a fixed FinQANet formula.

Inspired by Wang et al. (2022), arXiv:2206.08506. This experiment adds
position-specific binary cell labels and keeps the prior generator frozen.
"""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import time

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import candidate_reranker as cr
from operand_grpo_audit import classify

OUT = cr.ROOT / "cell_grounding_results"
WEIGHTS = cr.TMP / "finqa-cell-grounding.joblib"
STOP = set("the a an as and are on of is or was from by to for with during in at its what how much did year years fiscal ended total".split())
TOKEN = re.compile(r"[a-z]+|\d+")
NUM = re.compile(r"[-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%?")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
OPS = ["add(", "subtract(", "multiply(", "divide("]
def words(s):
    return {w.rstrip("s") for w in TOKEN.findall(s.lower()) if w not in STOP}
def match(a,b):
    common=len(a & b)
    return [common, common/max(1,len(a)), common/max(1,len(b))]
def as_numbers(s):
    for m in NUM.finditer(s):
        v=cr.atom(m.group().strip().replace(" ","").replace("−","-"))
        if isinstance(v,(float,int)):
            yield v,m.start(),m.end()
def occurrences(x):
    cells=[]
    for ri,(key,line) in enumerate(cr.net.rows_for(x)):
        if key.startswith("table_"):
            row=x["table"][int(key[6:])]
            for c,value in enumerate(row[1:],1):
                header=x["table"][0][c] if c<len(x["table"][0]) else ""
                for number,_,_ in as_numbers(value):
                    cells.append((number,True,row[0],header,ri,c))
                    if "(" in value and number>0:cells.append((-number,True,row[0],header,ri,c))
        else:
            for c,(number,i,j) in enumerate(as_numbers(line),1):
                left,right=line[:i],line[j:]
                y=YEAR.findall(left[-55:])[-1:] or YEAR.findall(right[:55])[:1]
                cells.append((number,False,left[-60:]+" "+right[:60]," ".join(y),ri,c))
    return cells
def features(x,op):
    q=x["qa"]["question"].lower()
    qwords=words(q)
    yq=list(map(int,YEAR.findall(q)))
    parts=re.split(r"\b(?:to|of|from|compared (?:to|with)|versus|over|divided by|and|between|relative to)\b",q)
    segments=list(map(words,[parts[0],parts[1] if len(parts)>1 else "",parts[-1],parts[-2] if len(parts)>1 else ""]))
    cells=occurrences(x)
    years=[int(i) for cell in cells for i in YEAR.findall(cell[3])]
    value_count=Counter(c[0] for c in cells)
    intent=cr.intent(q)+[int(bool(re.search(a,q))) for a in ["less|declin|decreas","more|increas|grow","how many times|multiple","income|profit","revenue|sale","percent|portion","during|as of","beginning|opening","ending|closing","prior|previous","per share","weighted","respectively"]]
    result=[]
    for v,is_table,label,head,r,c in cells:
        row=words(label); hdr=words(head)
        yh=YEAR.findall(head);year=int(yh[-1]) if yh else 0
        f=[is_table,r,c,len(cells),value_count[v],v<0,v==0,0<abs(v)<1,np.log1p(abs(v)),abs(v)%1==0,
           bool(YEAR.fullmatch(str(int(v)))) if abs(v)<1e6 else False,
           'total' in label.lower(),'net' in label.lower(),len(row),len(hdr),len(yq),
           year>0, year in yq, bool(yq and year==yq[0]),bool(yq and year==yq[-1]),
           bool(yq and year==min(yq)),bool(yq and year==max(yq)),bool(years and year==max(years)),bool(years and year==min(years)),
           bool(yq and year and yq[-1]-year==1),bool(yq and year and year-yq[0]==1),
           bool(year and yq and year==yq[0]-1),bool(yq and len(yq)>1 and yq[0]<yq[-1])]
        f+=match(row,qwords)+match(hdr,qwords)
        for part in segments:f+=match(row,part)+match(hdr,part)
        result.append((v,f+intent+[op==name for name in OPS]))
    return result
def fit(train):
    X=[]; y=[[],[]]; weights=[[],[]]
    for x in train:
        toks=cr.program_tokenization(x["qa"]["program"])
        if len(toks)<5 or toks[0] not in OPS:continue
        f=features(x,toks[0])
        if not f:continue
        X.extend(z for _,z in f)
        for p in (0,1):
            token=toks[p+1]
            target=cr.atom(token)
            ys=[int((target==v) and not token.startswith(("#","const_"))) for v,_ in f]
            y[p].extend(ys)
            n=sum(ys)
            weights[p].extend([1/max(n,1) if a else 1/max(1,len(ys)-n) for a in ys])
    models=[]
    for p in (0,1):
        clf=HistGradientBoostingClassifier(max_iter=140,min_samples_leaf=35,max_leaf_nodes=18,
            l2_regularization=3,learning_rate=.07,early_stopping=False,random_state=279)
        models.append(clf.fit(X,y[p],sample_weight=weights[p]))
    return models,len(X)
def choices(x,base,models):
    tokens,ans,logits=base
    if len(tokens)<5 or tokens[0] not in OPS:return (tokens,ans),[]
    feats=features(x,tokens[0])
    if not feats:return (tokens,ans),[]
    matrix=np.asarray([f for _,f in feats])
    cellvals=[v for v,_ in feats]
    scored=[]
    for p,model in enumerate(models):
        scores=defaultdict(lambda:-8.)
        for value,s in zip(cellvals,model.decision_function(matrix)):
            scores[value]=max(scores[value],float(s))
        ranked=logits[p]
        old=tokens[p+1]
        if old.startswith(('#','const_')) or not isinstance(cr.atom(old),(float,int)):
            scored.append([(old,0.,0.)]);continue
        oldraw=ranked.get(old,max(ranked.values(),default=0.))
        scored.append([(t,s-oldraw,scores[cr.atom(t)]-scores[cr.atom(old)])
                       for t,s in dict(ranked,**{old:oldraw}).items() if isinstance(cr.atom(t),(float,int))])
    pairs=[]
    for a,la,ca in scored[0]:
        for b,lb,cb in scored[1]:
            if (a,b)==tuple(tokens[1:3]):continue
            # Preserve the learned program graph; duplicated or split operands
            # create ambiguity in later references, so skip these substitutions.
            if tokens[1]==tokens[2] and a!=b and tokens[1] in tokens[5:]:continue
            new=list(tokens)
            for i in range(5,len(new)-1):
                if i%4 in (1,2):
                    if new[i]==tokens[1]:new[i]=a
                    elif new[i]==tokens[2]:new[i]=b
            new[1:3]=[a,b]
            pairs.append((la+lb,ca+cb,new))
    return (tokens,ans),pairs
def choose(x,pack,w,margin):
    base,pairs=pack
    if w==0 or not pairs:return base
    a,b,t=max(pairs,key=lambda e:e[0]+w*e[1])
    if a+w*b<=margin:return base
    v=cr.program_output(t,x["table"])
    return (t,v) if v is not None else base
def run():
    source=cr.sources()
    split=json.loads((cr.net.OUT/'split.json').read_text())
    train=[source[k] for k in split['train']]
    profiles=[(0.,0.)]+[(w,m) for w in (.25,.5,1.,2.,4.,8.) for m in (0.,1.,3.,6.)]
    models,examples=fit(train)
    gen=cr.init_model()
    packs=[]
    for k in split['validation']:
        x=source[k]; packs.append((x,choices(x,cr.infer_batch(gen,[x])[0],models)))
    val={p:sum(cr.net.same(choose(x,pack,*p)[1], x['qa']['exe_ans']) for x,pack in packs) for p in profiles}
    active=max(profiles[1:],key=lambda p:(val[p],p[1],-p[0]))
    deploy=active if val[active]>val[profiles[0]] else profiles[0]
    OUT.mkdir(exist_ok=True)
    joblib.dump((models,active,deploy),WEIGHTS)
    (OUT/'validation.json').write_text(json.dumps(dict(training_questions=len(train),supervised_cell_occurrences=examples,
        score_by_parameters={str(k):v for k,v in val.items()},best_active=active,deployment=deploy),indent=2))
    net=cr.net
    net.tok.tokenize=net.tok.tokenize.__wrapped__
    print("validation",val[profiles[0]],val[active],active,deploy,flush=True)
    sets={'original':split['test'],'confirmation':list(dict.fromkeys(json.loads(l)['id'] for l in (cr.OUT/'confirmation/predictions.jsonl').read_text().splitlines()))}
    rng=random.Random(54912)
    for name,ids in sets.items():
        assert len(ids)==120 and not {k.rsplit('/',1)[0] for k in ids}&{k.rsplit('/',1)[0] for k in split['train']+split['validation']}
        records={}
        for rep in range(3):
            order=list(ids);rng.shuffle(order)
            for k in order:
                x=source[k]; arms=['base','cell'];rng.shuffle(arms)
                for arm in arms:
                    net.torch.cuda.synchronize();start=time.perf_counter()
                    base=cr.infer_batch(gen,[x])[0]
                    t,v=(base[0],base[1]) if arm=='base' else choose(x,choices(x,base,models),*active)
                    net.torch.cuda.synchronize();ms=1000*(time.perf_counter()-start)
                    if (k,arm) not in records:
                        qa=x['qa'];gold=cr.program_tokenization(qa['program'])
                        err=classify(qa['exe_ans'],t,v,gold,cr.program_output(gold,x['table']))
                        records[k,arm]=dict(id=k,variant=arm,tokens=t,answer=v,gold=qa['exe_ans'],error=err,ms=[])
                    rec=records[k,arm]; assert (t,v)==(rec['tokens'],rec['answer'])
                    rec['ms'].append(ms)
        result={}
        for arm in ['base','cell']:
            rows=[r for (k,n),r in records.items() if n==arm]
            result[arm]=dict(errors=Counter(r['error'] for r in rows),p95_ms=cr.percentile95([median(r['ms']) for r in rows]))
        result['gain']=sum(records[k,'base']['error']!='correct' and records[k,'cell']['error']=='correct' for k in ids)
        result['loss']=sum(records[k,'base']['error']=='correct' and records[k,'cell']['error']!='correct' for k in ids)
        (OUT/(name+'-summary.json')).write_text(json.dumps(result,indent=2))
        (OUT/(name+'-predictions.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in records.values()))
        print(name,result,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):
        run()
