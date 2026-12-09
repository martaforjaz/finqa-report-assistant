import json,re
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from learned_formula import inputs,pattern,normalize
from structured import rows_for,gold_expression
from benchmark import evaluate_expr

def context(rows):
    return re.sub(r"[\d,.]+"," NUM "," ".join(v for k,v in rows))

class Analogies:
    def __init__(self,train):
        questions,contexts,self.forms=[],[],[]
        for item in train:
            try:
                t=gold_expression(item["qa"]["program"])
                vals=sorted(inputs(t)) if t else []
                if len(vals)!=2:
                    continue
                f=pattern(t,vals)
            except (ValueError,IndexError):
                continue
            questions.append(normalize(item["qa"]["question"]))
            contexts.append(context(rows_for(item)))
            self.forms.append(f)
        self.qv=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
        self.cv=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
        self.qm=self.qv.fit_transform(questions)
        self.cm=self.cv.fit_transform(contexts)

    def propose(self,q,rows,p):
        vals=sorted(set(p["leaves"]))
        if len(vals)!=2:
            return None
        scores=(0.75*self.qm@self.qv.transform([normalize(q)]).T+0.25*self.cm@self.cv.transform([context(rows)]).T).toarray().ravel()
        votes=Counter()
        for i in np.argsort(-scores,kind="stable")[:12]:
            votes[self.forms[i]]+=float(scores[i])**4
        form,weight=votes.most_common(1)[0]
        if weight<0.5*sum(votes.values()) or scores.max()<0.26:
            return None
        expr=form.replace("a",str(vals[0])).replace("b",str(vals[1]))
        try:
            evaluate_expr(expr)
        except (ValueError,ZeroDivisionError,OverflowError,SyntaxError):
            return None
        return expr
