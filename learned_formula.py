"""Learn the operation and operand order for two distinct source values."""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from analyze import gold_expression

def pattern(tree,values):
    if len(tree)==2:
        if tree[0]=="constant":
            return str(tree[1])
        return "a" if tree[1]==values[0] else "b"
    return "("+pattern(tree[1],values)+tree[0]+pattern(tree[2],values)+")"

def inputs(tree):
    if len(tree)==2:
        return {tree[1]} if tree[0]=="input" else set()
    return inputs(tree[1]) | inputs(tree[2])

def normalize(q):
    return re.sub(r"\b(?:19|20)\d\d\b","YEAR",q.lower())

class FormulaSelector:
    def __init__(self,items):
        from collections import Counter
        examples=[]
        for item in items:
            qa=item["qa"]
            try:
                tree=gold_expression(qa["program"])
                if tree is None:
                    continue
                vals=sorted(inputs(tree))
                if len(vals)!=2:
                    continue
                examples.append((normalize(qa["question"]),pattern(tree,vals)))
            except (IndexError,ValueError):
                continue
        counts=Counter(label for _,label in examples)
        self.model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True),
            CalibratedClassifierCV(LinearSVC(random_state=42),cv=3))
        self.model.fit([q for q,_ in examples],[label if counts[label]>=15 else "other" for _,label in examples])

    def select(self,q,p):
        vals=sorted(set(p["leaves"]))
        if len(vals)!=2:
            return None
        probs=self.model.predict_proba([normalize(q)])[0]
        idx=probs.argmax()
        label=self.model.classes_[idx]
        if probs[idx]<0.55 or label=="other":
            return None
        return label.replace("a",str(vals[0])).replace("b",str(vals[1]))
