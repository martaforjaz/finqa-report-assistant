"""Transfer arithmetic trees and operand roles from annotated training examples."""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from analyze import gold_expression
from benchmark import evidence, evaluate_expr

ROOT = Path(__file__).parent
DATA = ROOT.parent / "tmp/finqa-source/dataset"
NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*%?")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")

def candidates(rows, question, joint=False):
    years = [int(y) for y in YEAR.findall(question)]
    result = []
    for i, (key, line) in enumerate(rows):
        for j, cell in enumerate(line.split(" | ")):
            header, _, value = cell.partition(": ") if j else ("", "", cell)
            hits = list(NUMBER.finditer(value))
            for k, m in enumerate(hits):
                token = m[0].strip().replace(",", "")
                percent = token.endswith("%")
                number = float(token.rstrip("%")) / (100 if percent else 1)
                if YEAR.fullmatch(token):
                    continue
                tags = {"table" if key.startswith("table") else "text", f"row{i}", f"col{j}", f"pos{k}", f"end{len(hits)-k}",f"pct{percent}"}
                local_years = YEAR.findall(header)
                if not local_years:
                    mentions = list(YEAR.finditer(value))
                    if mentions:
                        local_years = [min(mentions,key=lambda y: abs(y.start()-m.start()))[0]]
                if joint and "respectively" in value:
                    ordered_years = YEAR.findall(value)
                    quantities = [h for h in hits if not YEAR.fullmatch(h[0].strip())]
                    if ordered_years and len(ordered_years) == len(quantities):
                        local_years = [ordered_years[quantities.index(m)]]
                if years and local_years:
                    offset = int(local_years[0])-max(years)
                    tags.add(f"year_offset{offset}")
                context = line.split(" | ")[0] if j else value[max(0,m.start()-45):m.start()]
                tags.update("word_"+w for w in re.findall("[a-z]+",context.lower()))
                result.append((number,tags))
    return result

def template(tree, nums):
    if tree is None:
        raise ValueError()
    if tree[0]=="constant":
        return ("constant",tree[1])
    if tree[0]=="input":
        for number,tags in nums:
            if abs(number-tree[1])<1e-8:
                return ("slot",tags)
        raise ValueError()
    return (tree[0],template(tree[1],nums),template(tree[2],nums))

def render(tree,nums):
    if tree[0]=="constant":
        return str(tree[1])
    if tree[0]=="slot":
        def score(candidate):
            common = tree[1] & candidate[1]
            return sum(4 if t.startswith("year_offset") else 0.65 if t.startswith("word_") else 1 for t in common)
        return str(max(nums,key=score)[0])
    return f"({render(tree[1],nums)}{tree[0]}{render(tree[2],nums)})"

def rows_for(item):
    return [(k,v) for k,v in evidence(item) if k in item["qa"]["gold_inds"]]

def query(question,rows):
    return YEAR.sub("year",question.lower())+" "+" ".join(k.split("_")[0]+"source" for k,_ in rows)

def main(joint=False):
    from operand_selection import render_joint
    renderer = render_joint if joint else render
    prior=[json.loads(l) for l in (ROOT/"oracle-results.jsonl").read_text().splitlines()]
    heldout_docs={r["id"].rsplit("-",1)[0] for r in prior}
    bank=[]
    for item in json.loads((DATA/"train.json").read_text()):
        if item["id"].rsplit("-",1)[0] in heldout_docs:
            continue
        q=item["qa"]["question"]
        rows=rows_for(item)
        try:
            tree=template(gold_expression(item["qa"]["program"]),candidates(rows,q,joint))
        except (ValueError,IndexError):
            continue
        bank.append((query(q,rows),tree))
    vectorizer=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    matrix=vectorizer.fit_transform([q for q,_ in bank])
    test={i["id"]:i for i in json.loads((DATA/"test.json").read_text())}
    output_name = "joint-results.jsonl" if joint else "structured-results.jsonl"
    with (ROOT/output_name).open("w") as out:
        for old in prior:
            item=test[old["id"]]
            rows=rows_for(item)
            assert [k for k,_ in rows]==old["rows"]
            q=old["question"]
            nums=candidates(rows,q,joint)
            sim=(matrix @ vectorizer.transform([query(q,rows)]).T).toarray().ravel()
            votes=Counter()
            for idx in np.argsort(-sim,kind="stable")[:9]:
                if not nums:
                    break
                expr=renderer(bank[idx][1],nums)
                votes[expr]+=sim[idx]**3
            expr= max(votes,key=votes.get) if votes else ""
            try:
                value,leaves=evaluate_expr(expr)
            except (SyntaxError,ValueError,ZeroDivisionError,OverflowError):
                value,leaves=None,[]
            record={k:old[k] for k in ("id","question","gold","program","rows")}
            record.update(raw=expr,answer=value,executed=value,leaves=leaves)
            print(json.dumps(record),file=out)
    print("Training templates:",len(bank))

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--joint', action='store_true')
    main(parser.parse_args().joint)
