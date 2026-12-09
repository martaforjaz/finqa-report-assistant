import hashlib
import random
import json
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from structured import ROOT, DATA, template, candidates, rows_for, query, gold_expression
from operand_selection import render_joint
from coordinate_selection import explicit
from relation_selection import choose
from number_binding import bind
from multistep import resolve
from benchmark import evaluate_expr
from oracle_audit import breakdown

def page(identifier):
    return identifier.rsplit("-",1)[0]

def norm(q):
    return " ".join(q.lower().split())

def read(name):
    return json.loads((DATA/name).read_text())

old=[json.loads(l) for l in (ROOT/"multistep-results.jsonl").read_text().splitlines()]
train=read("train.json")
test={x["id"]:x for x in read("test.json")}
old_pages={page(r["id"]) for r in old}
excluded=old_pages | {page(x["id"]) for x in train}
seen={norm(r["question"]) for r in old} | {norm(x["qa"]["question"]) for x in train}
pool=list(test.values())
random.Random(20261210).shuffle(pool)
sample=[]
for item in pool:
    qa=item["qa"]
    if page(item["id"]) in excluded or norm(qa["question"]) in seen or type(qa["exe_ans"]) not in (int,float):
        continue
    if set(qa["gold_inds"])!={k for k,_ in rows_for(item)}:
        continue
    sample.append(item)
    seen.add(norm(qa["question"]))
    if len(sample)==120:
        break
assert len(sample)==120
files="structured operand_selection coordinate_selection relation_selection number_binding multistep benchmark analyze oracle_audit".split()
manifest={"seed":20261210,"ids":[i["id"] for i in sample],"sha256":{f:hashlib.sha256((ROOT/(f+".py")).read_bytes()).hexdigest() for f in files}}
(ROOT/"fresh120-manifest.json").write_text(json.dumps(manifest,indent=2))

bank=[]
for i in train:
    if page(i["id"]) in old_pages:
        continue
    q=i["qa"]["question"]
    rows=rows_for(i)
    try:
        tree=template(gold_expression(i["qa"]["program"]),candidates(rows,q,True))
    except (ValueError,IndexError):
        continue
    bank.append((query(q,rows),tree))
v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
matrix=v.fit_transform([s for s,_ in bank])
def execute(expr):
    try:
        return evaluate_expr(expr)
    except (SyntaxError,ValueError,ZeroDivisionError,OverflowError):
        return None,[]
def predict(q,rows):
    nums=candidates(rows,q,True)
    sim=(matrix @ v.transform([query(q,rows)]).T).toarray().ravel()
    votes=Counter()
    if nums:
        for idx in np.argsort(-sim,kind="stable")[:9]:
            votes[render_joint(bank[idx][1],nums)]+=sim[idx]**3
    expr=max(votes,key=votes.get) if votes else ""
    expr=explicit(q,rows) or expr
    _,leaves=execute(expr)
    expr,_=choose(q,rows,{"raw":expr,"leaves":leaves})
    expr=bind(q,rows,expr) or expr
    expr=resolve(q,rows) or expr
    value,leaves=execute(expr)
    return dict(raw=expr,answer=value,executed=value,leaves=leaves)
for r in old:
    p=predict(r["question"],rows_for(test[r["id"]]))
    assert p["raw"]==r["raw"] and p["answer"]==r["answer"],(r["id"],p,r["raw"],r["answer"])
results=[]
for i in sample:
    qa=i["qa"]
    rows=rows_for(i)
    p=predict(qa["question"],rows)
    p.update(id=i["id"],question=qa["question"],rows=[k for k,_ in rows],gold=qa["exe_ans"],program=qa["program"])
    p["category"]=next(iter(breakdown([p])))
    results.append(p)
(ROOT/"fresh120-results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results))
print(breakdown(results))

