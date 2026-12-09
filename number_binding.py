"""Bind financial amounts by unit, period and named column before falling back."""
import json
import re
from relation_selection import MONEY
from coordinate_selection import read_cells, words
from structured import ROOT, DATA, YEAR, rows_for
from benchmark import evaluate_expr

def bind(q, rows, previous):
    years=sorted(set(map(int,YEAR.findall(q))))
    cells=read_cells(rows)
    texts=[v.lower() for k,v in rows if k.startswith("text")]
    def amounts(s):
        return [float(v.replace(",","")) for v in MONEY.findall(s)]
    def change(a,b):
        return f"({b}-{a})/{a}" if a else None
    # In parallel lists, the nth amount belongs to the nth reporting year.
    dated=[]
    for line in texts:
        dates=list(map(int,YEAR.findall(line)))
        money=amounts(line)
        if "respectively" in line and len(dates)==len(money) and len(set(dates))==len(dates):
            dated.append((len(words(line)&words(q)),dict(zip(dates,money))))
    if years and dated:
        score,series=max(dated,key=lambda pair:pair[0])
        if score and set(years)<=series.keys():
            if len(years)==2 and re.search(r"percent(?:age)? (?:change|decline)|growth rate",q):
                return change(series[years[0]],series[years[-1]])
            if "average amount" in q and len(years)>=2:
                values=[str(series[y]) for y in range(years[0],years[-1]+1) if y in series]
                return "("+"+".join(values)+")/"+str(len(values))
            if "as a percentage of" in q and len(years)==1:
                denom=[v for y,_,label,_,v in cells if y==years[0] and len(words(label)&words(q.split("as a percentage of")[-1]))>=2 and v]
                if len(denom)==1:
                    return f"{series[years[0]]}/{denom[0]}"
    if len(rows)==1 and texts:
        line=texts[0]
        money=amounts(line)
        if len(money)==2 and "+" in previous and not any(op in previous for op in "*/"):
            return f"{money[0]}+{money[1]}"
        shares=re.search(r"purchase ([\d,]+) shares.*?exercise price of \$ ([\d,.]+)",line)
        if shares and "total value" in q:
            return shares[1].replace(",","")+"*"+shares[2].replace(",","")
        bounds=re.search(r"ranging from ([\d.]+) to ([\d.]+)",line)
        if bounds and "range" in q:
            return bounds[2]+"-"+bounds[1]
    if len(texts)==len(rows)>1 and "total" in q and "+" in previous:
        first=[amounts(t) for t in texts]
        if all(first) and all(len(m)==1 or len(set(m))==1 for m in first):
            return "+".join(str(m[0]) for m in first)
    headers={h for _,_,_,h,_ in cells}
    if "without" in q or "excluding" in q:
        match=[h for h in headers if words(h) and words(h)<=words(q)]
        eligible=[c for c in cells if len(headers)==1 or c[3] in match]
        if len(eligible)==2:
            a,b=sorted([c[-1] for c in eligible],reverse=True)
            if b>=0:
                return f"{a}-{b}"
    if re.search(r"portion|percent",q):
        totals=[v for _,_,_,h,v in cells if h.strip()=="total" and v]
        due=re.search(r"due in (\d{4})",q)
        if len(totals)==1:
            parts=[v for _,_,_,h,v in cells if (due and h==due[1]) or ("next 12 months" in q and "less than 1 year" in h)]
            if len(parts)==1:
                return f"{parts[0]}/{totals[0]}"
        if len(rows)==1 and len(cells)==1:
            _,_,_,h,v=cells[0]
            money=amounts(h)
            if len(money)==1 and 0<money[0]<v and "portion" in q:
                return f"{money[0]}/{v}"
        for h in headers:
            compact=re.sub(r"[^a-z]","",h)
            if len(compact)<5 or compact not in re.sub(r"[^a-z]","",q):
                continue
            parts=[v for _,_,label,col,v in cells if col==h and YEAR.fullmatch(label) and int(label) in years]
            totals=[v for _,_,label,col,v in cells if col==h and "total" in label and v]
            if len(parts)==len(totals)==1:
                return f"{parts[0]}/{totals[0]}"
    return None

def main():
    docs={i["id"]:i for i in json.loads((DATA/"test.json").read_text())}
    with (ROOT/"bound-results.jsonl").open("w") as out:
        for line in (ROOT/"relation-results.jsonl").read_text().splitlines():
            r=json.loads(line)
            rows=rows_for(docs[r["id"]])
            assert [k for k,_ in rows]==r["rows"]
            expr=bind(r["question"],rows,r["raw"])
            if expr:
                value,leaves=evaluate_expr(expr)
                r.update(raw=expr,executed=value,answer=value,leaves=leaves)
            print(json.dumps(r),file=out)
if __name__=="__main__":
    main()
