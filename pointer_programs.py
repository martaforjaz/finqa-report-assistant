"""Predict an executable program with pointers into an ordered list of evidence values."""
import re
from collections import Counter
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from structured import candidates, rows_for, gold_expression
from dated_series import clean
from benchmark import evaluate_expr

def slots(q,rows):
    numbers=candidates(clean(rows),q,True)
    return list(dict.fromkeys(float(n) for n,_ in numbers))

def features(q,rows,vals):
    tokens=re.findall(r"[a-z]+|\d+",q.lower())
    tokens=["YEAR" if t.isdigit() and len(t)==4 else t for t in tokens]
    f={"q:"+t:1 for t in tokens}
    f.update({"phrase:"+a+" "+b:1 for a,b in zip(tokens,tokens[1:])})
    f["count:"+str(len(vals))]=1
    for k,line in rows:
        f["source:"+k.split("_")[0]]=1
        for t in set(re.findall(r"[a-z]+",line.lower())):
            f["e:"+t]=0.3
    return f

def code(t,vals):
    if len(t)==2:
        if t[0]=="constant":
            return str(t[1])
        return "@"+str(next(i for i,v in enumerate(vals) if abs(v-t[1])<1e-8))
    return "("+code(t[1],vals)+t[0]+code(t[2],vals)+")"

class PointerPrograms:
    def __init__(self,train):
        X=[]
        labels=[]
        for item in train:
            q=item["qa"]["question"]
            rows=rows_for(item)
            vals=slots(q,rows)
            if not 1<=len(vals)<=12:
                continue
            try:
                label=code(gold_expression(item["qa"]["program"]),vals)
            except (StopIteration,TypeError,ValueError,IndexError):
                label="unknown"
            X.append(features(q,rows,vals))
            labels.append(label)
        counts=Counter(labels)
        self.encoder=DictVectorizer()
        self.model=LogisticRegression(C=4,max_iter=300)
        self.model.fit(self.encoder.fit_transform(X),[l if counts[l]>=6 else "unknown" for l in labels])

    def propose(self,q,rows,prior):
        vals=slots(q,rows)
        if not 1<=len(vals)<=12:
            return None
        probs=self.model.predict_proba(self.encoder.transform([features(q,rows,vals)]))[0]
        idx=probs.argmax()
        label=self.model.classes_[idx]
        if probs[idx]<0.45 or label=="unknown":
            return None
        try:
            expr=re.sub(r"@(\d+)",lambda m:str(vals[int(m[1])]),label)
            evaluate_expr(expr)
        except (IndexError,ValueError,ZeroDivisionError,OverflowError):
            return None
        return expr
