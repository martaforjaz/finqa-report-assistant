"""Use explicit question intent and table coordinates before template transfer."""
import json
import re
from collections import defaultdict
from structured import ROOT, DATA, NUMBER, YEAR, rows_for
from benchmark import evaluate_expr

STOP = set("what is the in of for to and was a as at on by how or from during were amount total millions million year years".split())

def words(label):
    return set(re.findall("[a-z]+", label.lower())) - STOP

def read_cells(rows):
    cells = []
    for key, line in rows:
        if not key.startswith("table_"):
            continue
        label, *columns = line.lower().split(" | ")
        for col in columns:
            header, separator, value = col.rpartition(": ")
            match = NUMBER.search(value)
            if not separator or not match:
                continue
            raw = match[0].strip().replace(",", "")
            number = float(raw.rstrip("%")) / (100 if raw.endswith("%") else 1)
            if re.match(r"^\s*\(\s*[$€]?\s*\d", value):
                number = -abs(number)
            row_year = YEAR.fullmatch(label.strip())
            years = YEAR.findall(header)
            year = int(row_year[0]) if row_year else int(years[-1]) if years else None
            metric = header if row_year else label
            cells.append((year, metric, label, header, number))
    return cells

def explicit(question, rows):
    q = question.lower()
    cells = read_cells(rows)
    if not cells or any(k.startswith("text_") for k,_ in rows):
        return None
    series = defaultdict(dict)
    for year,metric,_,_,v in cells:
        if year is not None:
            series[metric].setdefault(year, []).append(v)
    years = sorted(set(map(int,YEAR.findall(q))))
    terms = words(q)
    ranked = sorted(series, key=lambda m:len(words(m)&terms), reverse=True)
    if ranked:
        best = ranked[0]
        scores = [len(words(m)&terms) for m in ranked]
        unique = len(scores)==1 or scores[0]>scores[1]
        indexed = series[best]
        if unique and all(len(v)==1 for v in indexed.values()):
            values = {y:v[0] for y,v in indexed.items()}
            selected = [values[y] for y in (years or sorted(values)) if y in values]
            if selected and (not years or len(selected)==len(years)):
                if re.search(r"\b(minimum|lowest|maximum|greatest|highest)\b",q) and not re.search(r"\b(change|growth|percentage of)\b",q):
                    return str((min if re.search(r"\b(minimum|lowest)\b",q) else max)(selected))
                if "average" in q and len(selected)>1 and not re.search(r"weighted|change|growth|decline|increase|decrease",q):
                    return "("+"+".join(map(str,selected))+")/"+str(len(selected))
            if years:
                end=years[-1]
                start=years[0] if len(years)>1 else end-1
                if start in values and end in values and start!=end:
                    a,b=values[start],values[end]
                    delta=f"({b}-{a})"
                    if re.search(r"growth rate|percent growth|percent(?:age)? (?:change|improvement|decline|increase|decrease)|by what percentage",q) and a:
                        return f"{delta}/{a}"
                    if re.search(r"net change|change in|difference between",q) and not re.search("percent|ratio",q):
                        return delta
    if re.search(r"portion|percent|fraction|share of",q):
        totals = {(h,v) for _,_,label,h,v in cells if label.strip()=="total" and v}
        parts = [(len(words(h)&terms),v,t) for _,_,label,h,v in cells if label.strip()!="total" for th,t in totals if h==th]
        if parts:
            winners=[p for p in parts if p[0]==max(a[0] for a in parts)]
            if len(winners)==1 and winners[0][0]>0:
                _,v,t=winners[0]
                return f"{v}/{t}"
    return None

def main():
    items={i["id"]:i for i in json.loads((DATA/"test.json").read_text())}
    with (ROOT/"coordinate-results.jsonl").open("w") as out:
        for line in (ROOT/"joint-results.jsonl").read_text().splitlines():
            r=json.loads(line)
            rows=rows_for(items[r["id"]])
            assert [k for k,_ in rows]==r["rows"]
            expr=explicit(r["question"],rows)
            r["selection"]="table" if expr is not None else "joint"
            if expr is not None:
                value,leaves=evaluate_expr(expr)
                r.update(raw=expr,answer=value,executed=value,leaves=leaves)
            print(json.dumps(r),file=out)
if __name__=="__main__":
    main()
