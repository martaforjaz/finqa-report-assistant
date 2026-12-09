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
first=[json.loads(l) for l in (ROOT/"fresh120-results.jsonl").read_text().splitlines()]
excluded={page(r["id"]) for r in first} | old_pages | {page(x["id"]) for x in train}
seen={norm(r["question"]) for r in old} | {norm(x["qa"]["question"]) for x in train}
seen.update(norm(r["question"]) for r in first)
prior=[json.loads(l) for l in (ROOT/"role-results.jsonl").read_text().splitlines()]
excluded.update(page(r["id"]) for r in prior)
seen.update(norm(r["question"]) for r in prior)
last=[json.loads(l) for l in (ROOT/"heldout-role-results.jsonl").read_text().splitlines()]
excluded.update(page(r["id"]) for r in last)
seen.update(norm(r["question"]) for r in last)
dev=read("dev.json")
excluded.add(page(dev[0]["id"]))
seen.add(norm(dev[0]["qa"]["question"]))
diagnosis=[json.loads(l) for l in (ROOT/"formula-holdout-results.jsonl").read_text().splitlines()]
excluded.update(page(r["id"]) for r in diagnosis)
seen.update(norm(r["question"]) for r in diagnosis)
previous=[json.loads(l) for l in (ROOT/"learned-holdout-results.jsonl").read_text().splitlines()]
excluded.update(page(r["id"]) for r in previous)
seen.update(norm(r["question"]) for r in previous)
recent=[json.loads(l) for l in (ROOT/"identity-holdout-results.jsonl").read_text().splitlines()]
excluded.update(page(r["id"]) for r in recent)
seen.update(norm(r["question"]) for r in recent)
diag=[json.loads(l) for l in (ROOT/"analogy-results.jsonl").read_text().splitlines()]
excluded.update(page(r["id"]) for r in diag)
seen.update(norm(r["question"]) for r in diag)
pool=list(dev)+list(test.values())
random.Random(20261217).shuffle(pool)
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
strict_count=len(sample)
train_pages={page(x["id"]) for x in train}
for item in pool:
    if len(sample)==120:
        break
    qa=item["qa"]
    if page(item["id"]) in train_pages or norm(qa["question"]) in seen or type(qa["exe_ans"]) not in (int,float):
        continue
    if not qa["gold_inds"] or set(qa["gold_inds"])!={k for k,_ in rows_for(item)}:
        continue
    sample.append(item)
    seen.add(norm(qa["question"]))
assert len(sample)==120
print("New questions on previously unseen pages:",strict_count)
files="structured operand_selection coordinate_selection relation_selection number_binding multistep benchmark analyze oracle_audit dated_series role_grounding formula_intent pointer_programs".split()
manifest={"split":"dev+test","unseen_page_questions":strict_count,"seed":20261217,"ids":[i["id"] for i in sample],"sha256":{f:hashlib.sha256((ROOT/(f+".py")).read_bytes()).hexdigest() for f in files}}
(ROOT/"pointer-manifest.json").write_text(json.dumps(manifest,indent=2))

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
from dated_series import clean, series_expression
def predict(q,rows,enhanced=False):
    nums=candidates(clean(rows) if enhanced else rows,q,True)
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
    if enhanced:
        expr=series_expression(q,rows) or expr
    value,leaves=execute(expr)
    return dict(raw=expr,answer=value,executed=value,leaves=leaves)

from role_grounding import ground
from formula_intent import revise
from pointer_programs import PointerPrograms
ranker=PointerPrograms(train)
results=[]
for item in sample:
    qa=item["qa"]
    rows=rows_for(item)
    baseline=predict(qa["question"],rows,True)
    expr=ground(qa["question"],rows)
    if expr:
        value,leaves=execute(expr)
        baseline.update(raw=expr,executed=value,answer=value,leaves=leaves)
    expr=revise(qa['question'],rows,baseline)
    if expr:
        value,leaves=execute(expr)
        baseline.update(raw=expr,executed=value,answer=value,leaves=leaves)
    for enhanced in (False,True):
        p=baseline.copy()
        if enhanced:
            expr=ranker.propose(qa["question"],rows,p)
            if expr:
                value,leaves=execute(expr)
                p.update(raw=expr,executed=value,answer=value,leaves=leaves)
        p.update(id=item["id"],question=qa["question"],rows=[k for k,_ in rows],gold=qa["exe_ans"],program=qa["program"],enhanced=enhanced)
        p["category"]=next(iter(breakdown([p])))
        results.append(p)
(ROOT/"pointer-results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results))
for enhanced in (False,True):
    print(breakdown([r for r in results if r["enhanced"]==enhanced]))
print(Counter((a["category"]=="correct",b["category"]=="correct") for a,b in zip(results[::2],results[1::2])))
