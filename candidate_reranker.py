"""Fit an execution-supervised verifier for FinQANet candidate programs.

Training labels use FinQA execution answers; no test programs or answers enter
retrieval, candidate generation or scoring. The model receives annotated rows.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from threadpoolctl import threadpool_limits

import operand_grpo_experiment as net
from operand_grpo_policy import rollout
from operand_grpo_audit import atom, classify, percentile95
from evaluate import program_tokenization

ROOT, TMP = net.ROOT, net.TMP
OUT = ROOT / "candidate-rerank"
MODEL_FILE = TMP / "finqa-candidate-reranker.joblib"
CACHE = TMP / "finqa-candidate-train.joblib"
ARITH = {"add(", "subtract(", "divide(", "multiply("}
YEAR = re.compile(r"(?:19|20)\d{2}")
WORD = re.compile(r"[a-z0-9]+")
NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?%?")
def sources():
    return {x["id"]:x for s in ["train","dev","test"] for x in json.loads((net.SRC/"dataset"/(s+".json")).read_text())}

def program_output(tokens, table):
    invalid,value=net.eval_program(tokens,table)
    return value if not invalid and type(value) in (int,float) and math.isfinite(value) else None

def init_model():
    net.torch.set_num_threads(2)
    net.torch.set_float32_matmul_precision("high")
    model=net.Bert_model(1,768,.1,net.L,net.P,net.ops,net.const).cuda()
    model.load_state_dict(net.torch.load(net.CKPT,weights_only=True))
    return model.eval().requires_grad_(False)

def infer_batch(model, items, *, return_entries=False):
    entries=[net.feature(x) for x in items]
    ids,scores=rollout(model,entries,return_scores=True)
    out=[]
    for i,entry,score in zip(ids,entries,scores):
        tokens,answer=net.decode(i,entry,score)
        ex=entry[1]
        options=[{} for _ in range(2)]
        for pos in range(2):
            if score.shape[0]<=pos+1: continue
            for n,idx in zip(ex.numbers,ex.number_indices):
                if idx>=net.L: continue
                s=score[pos+1,len(net.ops)+len(net.const)+idx].item()
                if s > -1e7 and isinstance(atom(n),(int,float)):
                    options[pos][n]=max(options[pos].get(n,-1e8),s)
        out.append((tokens,answer,options))
    return (out, entries) if return_entries else out

def cache_train():
    model=init_model(); source=sources()
    split=json.loads((net.OUT/'split.json').read_text())
    rng=random.Random(1443)
    rows=[source[k] for k in split['train'] if type(source[k]['qa']['exe_ans']) in (float,int)]
    rng.shuffle(rows); rows=rows[:2600]
    cache={}
    for j in range(0,len(rows),12):
        group=rows[j:j+12]
        for x,p in zip(group,infer_batch(model,group)): cache[x['id']]=p
    joblib.dump(cache,CACHE)
    print("Cached",len(cache),"training predictions",flush=True)

if __name__=='__main__' and 'cache' in __import__('sys').argv:
    cache_train()
    raise SystemExit()
def skeleton(tokens):
    """Abstract up to two distinct source numbers; preserve references and constants."""
    if tokens[-1:]!=['EOF'] or (len(tokens)-1)%4: return None
    nums=[]
    result=[]
    for i,t in enumerate(tokens):
        if i%4 in (1,2) and not t.startswith(('#','const_')):
            if not isinstance(atom(t),(int,float)): return None
            if t not in nums: nums.append(t)
            if len(nums)>2: return None
            t='A' if nums.index(t)==0 else 'B'
        result.append(t)
    return tuple(result) if nums else None

def normalized(text):
    return YEAR.sub(' year ', text.lower())

class TemplateIndex:
    def __init__(self, items):
        entries=[(x,skeleton(program_tokenization(x['qa']['program']))) for x in items]
        entries=[(x,t) for x,t in entries if t is not None]
        self.reports=np.array([x['id'].rsplit('/',1)[0] for x,_ in entries])
        self.templates=[t for _,t in entries]
        self.vector=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
        self.index=self.vector.fit_transform(normalized(x['qa']['question']) for x,_ in entries)
    def neighbors(self,x):
        # Excluding the entire report also prevents retrieving the same
        # training question when constructing features for training candidates.
        q=self.vector.transform([normalized(x['qa']['question'])])
        scores=(self.index@q.T).toarray().ravel()
        scores[self.reports==x['id'].rsplit('/',1)[0]]=-1
        ids=np.argpartition(-scores,12)[:12]
        by_template=defaultdict(float)
        for i in ids:
            by_template[self.templates[i]]+=float(scores[i])**3
        norm=max(sum(by_template.values()),1e-7)
        return {k:v/norm for k,v in by_template.items()}

def intent(q):
    specs=['percent|ratio|portion|share','change|growth|increase|decrease|decline','average|mean','total|sum|combined','difference|more|less','million','billion','margin|yield|return','from .+ to','compared|versus']
    return [int(bool(re.search(p,q))) for p in specs]

def grounding(x):
    """Provenance of candidate numbers: row label, column and calendar year."""
    q=x['qa']['question'].lower()
    qw=set(WORD.findall(q))
    years=[int(y) for y in YEAR.findall(q)]
    cells=defaultdict(list)
    for key,text in net.rows_for(x):
        rowkey=key.split('_')
        if rowkey[0]=='table':
            row=x['table'][int(rowkey[1])]
            row_words=set(WORD.findall(row[0].lower()))
            overlap=len(row_words & qw)/max(1,len(row_words))
            for col,cell in enumerate(row[1:],1):
                header=x['table'][0][col] if col<len(x['table'][0]) else ''
                yrs=YEAR.findall(header)
                year=int(yrs[-1]) if yrs else 0
                for num in NUMBER.findall(cell):
                    val=atom(num)
                    cells[val].append((int(rowkey[1]),col,year,overlap))
                    if '(' in cell and isinstance(val,(float,int)):
                        cells[-abs(val)].append((int(rowkey[1]),col,year,overlap))
    return years,cells

def candidate_set(x, baseline, index, extra_programs=()):
    tok,ans,logits=baseline
    q=x['qa']['question'].lower()
    years,cells=grounding(x)
    templ_scores=index.neighbors(x)
    sk=skeleton(tok); flags=intent(q)
    ranked=[sorted(s,key=s.get,reverse=True) for s in logits]
    opts=[]
    for pos in range(2):
        available=ranked[pos][:4]+ranked[1-pos][:2]
        if len(tok)>2: available+=list(tok[1:3])
        opts.append([n for n in dict.fromkeys(available) if isinstance(atom(n),(int,float))][:6])
    candidates={tuple(tok):ans}
    templates=list(sorted(templ_scores,key=templ_scores.get,reverse=True)[:3])
    if sk and sk not in templates: templates.append(sk)
    if len(tok)>=5 and tok[0] in ARITH:
        for a,b in product(*opts):
            tt=tok.copy()
            tt[1:3]=[a,b]
            for k in range(5,len(tt)-1):
                if k%4 not in (1,2):continue
                if tt[k]==tok[2]: tt[k]=b
                elif tt[k]==tok[1]: tt[k]=a
            candidates.setdefault(tuple(tt),None)
    for t in templates:
        for a,b in product(opts[0],opts[1] if 'B' in t else ['']):
            tt=tuple(a if v=='A' else b if v=='B' else v for v in t)
            candidates.setdefault(tt,None)
    # Extra labeled candidates are supplied only by the semantic training experiment.
    for program in extra_programs:
        candidates.setdefault(tuple(program), None)
    scores=[]; outs=[]; tokens=[]
    for tt in candidates:
        v=candidates[tt] if tt==tuple(tok) else program_output(list(tt),x['table'])
        if v is None and tt!=tuple(tok):continue
        t=skeleton(tt)
        nums=list(dict.fromkeys(a for a in tt if isinstance(atom(a),(int,float)) and not a.startswith('const_')))
        a,b=(list(tt[1:3])+['',''])[:2]
        va,vb=atom(a),atom(b)
        av=float(va) if isinstance(va,(float,int)) else 0
        bv=float(vb) if isinstance(vb,(float,int)) else 0
        f=[tt==tuple(tok), t==sk, templ_scores.get(t,0), len(tt)//4,len(nums),len(tt)==len(tok),
           v is not None and v<0, v is not None and abs(v)<=1,v==1,v==0,a==b,av<bv,
           np.log1p(abs(av)),np.log1p(abs(bv)),np.log1p(abs(v or 0)),av<0,bv<0]
        f.extend(flags)
        for op in ['add(','subtract(','multiply(','divide(','table_sum(','table_average(']:
            f.extend([tt[0]==op,op in tt])
        for pos,z in enumerate((a,b)):
            d=logits[pos]
            f.extend([d.get(z,-40)-max(d.values(),default=0),ranked[pos].index(z) if z in d else 50,z==tok[pos+1] if len(tok)>2 else False])
        ga=cells.get(va,[]);gb=cells.get(vb,[])
        for group in (ga,gb):
            f.extend([len(group),max((g[3] for g in group),default=0),any(g[2] in years for g in group),any(years and g[2]==years[0] for g in group),any(years and g[2]==years[-1] for g in group)])
        pairs=[(u,vv) for u in ga for vv in gb]
        f.extend([any(u[0]==vv[0] for u,vv in pairs),any(u[1]==vv[1] for u,vv in pairs),any(u[2]>vv[2]>0 for u,vv in pairs),any(vv[2]>u[2]>0 for u,vv in pairs)])
        scores.append(f);outs.append(v);tokens.append(tt)
    return np.asarray(scores,dtype='float32'),outs,tokens

def choose(model, table, margin):
    matrix,answers,tokens=table
    probs=model.decision_function(matrix)
    probs[0]+=margin
    best=int(np.argmax(probs))
    return list(tokens[best]),answers[best]

def fit(source,split):
    cache=joblib.load(CACHE)
    train=[source[k] for k in split['train'] if type(source[k]['qa']['exe_ans']) in (float,int)]
    assert set(cache)<=set(split['train'])
    index=TemplateIndex(train)
    X=[]; y=[]; weights=[]
    for n,(key,base) in enumerate(cache.items()):
        x=source[key]
        features,ans,_=candidate_set(x,base,index)
        target=np.array([net.same(v,x['qa']['exe_ans']) for v in ans])
        # Equalize questions, limit the weight of groups without correct programs.
        weights.extend(np.where(target,1/max(1,target.sum()),1/max(1,(~target).sum())))
        X.append(features);y.extend(target)
    model=HistGradientBoostingClassifier(max_iter=125,max_leaf_nodes=23,min_samples_leaf=45,
                       learning_rate=.09,l2_regularization=1,early_stopping=False,random_state=33)
    model.fit(np.concatenate(X),y,sample_weight=weights)
    val=[source[k] for k in split['validation']]
    generator=init_model()
    margins=[0,.25,.5,1,2,3]
    scores=Counter()
    base_score=0
    for x in val:
        base=infer_batch(generator,[x])[0]
        table=candidate_set(x,base,index)
        base_score+=net.same(base[1],x['qa']['exe_ans'])
        for m in margins:
            _,a=choose(model,table,m)
            scores[m]+=net.same(a,x['qa']['exe_ans'])
    margin=max(margins,key=lambda m:(scores[m],m))
    joblib.dump((index,model,margin),MODEL_FILE)
    OUT.mkdir(exist_ok=True)
    (OUT/'training.json').write_text(json.dumps(dict(train_examples=len(cache),template_library_examples=len(train),validation_correct=scores,baseline_validation=base_score,margin=margin),indent=2))
    print('Validation baseline',base_score,'scores',scores,'chosen',margin,flush=True)

def test(source, ids, output):
    model=init_model(); index,verifier,margin=joblib.load(MODEL_FILE)
    split=json.loads((net.OUT/'split.json').read_text())
    forbidden={k.rsplit('/',1)[0] for k in split['train']+split['validation']}
    assert not forbidden & {k.rsplit('/',1)[0] for k in ids}
    assert len(set(ids))==len(ids)
    for x in [source[k] for k in split['validation'][:5]]:
        base=infer_batch(model,[x])[0]
        choose(verifier,candidate_set(x,base,index),margin)
    net.tok.tokenize=net.tok.tokenize.__wrapped__
    rng=random.Random(321); records={}
    for rep in range(3):
        order=ids.copy();rng.shuffle(order)
        for key in order:
            x=source[key]
            arms=['base','verifier'];rng.shuffle(arms)
            for arm in arms:
                net.torch.cuda.synchronize()
                start=time.perf_counter()
                base=infer_batch(model,[x])[0]
                if arm=='verifier':tokens,answer=choose(verifier,candidate_set(x,base,index),margin)
                else:tokens,answer,_=base
                net.torch.cuda.synchronize();elapsed=1000*(time.perf_counter()-start)
                if (key,arm) not in records:
                    qa=x['qa'];gold_tokens=program_tokenization(qa['program'])
                    label=classify(qa['exe_ans'],tokens,answer,gold_tokens,program_output(gold_tokens,x['table']))
                    records[(key,arm)]=dict(id=key,variant=arm,tokens=tokens,answer=answer,gold=qa['exe_ans'],error=label,trials_ms=[])
                r=records[key,arm]
                assert (r['tokens'],r['answer'])==(tokens,answer)
                r['trials_ms'].append(elapsed)
    summary={}
    for variant in arms:
        rows=[r for (_,a),r in records.items() if a==variant]
        summary[variant]=dict(errors=Counter(r['error'] for r in rows),p95_ms=percentile95([median(r['trials_ms']) for r in rows]))
    summary['paired']=dict(gain=sum(records[k,'base']['error']!='correct' and records[k,'verifier']['error']=='correct' for k in ids),loss=sum(records[k,'base']['error']=='correct' and records[k,'verifier']['error']!='correct' for k in ids))
    previous={r['id']:r for r in map(json.loads,(net.OUT/'predictions.jsonl').read_text().splitlines()) if r['variant']=='base'}
    known=set(ids)&set(previous)
    summary['matched_baseline_programs']=sum(records[k,'base']['tokens']==previous[k]['tokens'] for k in known)
    summary['previously_measured_questions']=len(known)
    output.mkdir(parents=True,exist_ok=True)
    (output/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records.values()))
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

def coverage(source,ids,output):
    """Post-evaluation oracle: how often did any candidate execute correctly?"""
    model=init_model()
    index,verifier,margin=joblib.load(MODEL_FILE)
    records={}
    for line in (output/"predictions.jsonl").read_text().splitlines():
        r=json.loads(line)
        records[r["id"],r["variant"]]=r
    hits=0
    base=0
    reranked=0
    candidate_counts=[]
    details=[]
    for key in ids:
        x=source[key]
        pred=infer_batch(model,[x])[0]
        table=candidate_set(x,pred,index)
        _,answer=choose(verifier,table,margin)
        assert answer==records[key,"verifier"]["answer"]
        gold=x["qa"]["exe_ans"]
        correct=[t for t,v in zip(table[2],table[1]) if net.same(gold,v)]
        hits+=bool(correct)
        base+=net.same(gold,pred[1])
        reranked+=net.same(gold,answer)
        candidate_counts.append(len(table[1]))
        details.append(dict(id=key,candidates=len(table[1]),any_correct=bool(correct)))
    result=dict(n=len(ids),any_correct=hits,base_correct=base,verifier_correct=reranked,
                covered_but_missed=hits-reranked,no_correct_candidate=len(ids)-hits,
                median_candidate_count=median(candidate_counts))
    (output/"coverage.json").write_text(json.dumps(dict(summary=result,questions=details),indent=2))
    print(result,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['cache','fit','test','coverage'])
    parser.add_argument('--ids',type=Path)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    if args.stage=='cache':
        cache_train()
        raise SystemExit()
    split=json.loads((net.OUT/'split.json').read_text());source=sources()
    with threadpool_limits(limits=2):
        if args.stage=='fit': fit(source,split)
        else:
            ids=json.loads(args.ids.read_text()) if args.ids else split['test']
            if args.stage=='coverage': coverage(source,ids,args.output)
            else: test(source,ids,args.output)
