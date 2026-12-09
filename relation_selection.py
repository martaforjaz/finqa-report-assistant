"""Constrain the operation using the question and relationships in its evidence."""
import json
import re
from structured import ROOT, DATA, YEAR, rows_for
from coordinate_selection import read_cells
from benchmark import evaluate_expr

MONEY = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)")
def choose(q, rows, prior):
    q=q.lower()
    lines=" ".join(line.lower() for _,line in rows)
    values=list(dict.fromkeys(prior["leaves"]))
    years=list(map(int,YEAR.findall(q)))
    cells=read_cells(rows)
    if "net change" in q and len(values)==2 and "/" in prior["raw"]:
        opening=[v for y,_,label,_,v in cells if y in years and "january 1" in label]
        closing=[v for y,_,label,_,v in cells if y in years and "december 31" in label]
        if len(opening)==len(closing)==1:
            return f"{closing[0]}-{opening[0]}", "opening_to_closing"
    if "growth rate" in q or "percent return" in q:
        dated=[(y,v) for y,_,_,_,v in cells if y and v in values and (not years or y in years)]
        dated=sorted(set(dated))
        if len(dated)==2 and dated[0][0]!=dated[1][0] and dated[0][1]:
            a,b=[v for _,v in dated]
            return f"({b}-{a})/{a}", "relative_change"
    if re.search(r"\b(portion|percentage of total)\b",q) and len(values)==2 and min(values)>0:
        if not re.search(r"\b(outside|excluding|except)\b",lines) and re.search(r"\b(total|including)\b",lines):
            return f"{min(values)}/{max(values)}", "part_of_total"
    if "how many total" in q and "periods" in q and len(values)==2 and len(rows)==2:
        return f"{values[0]}+{values[1]}", "sum_periods"
    if "sum of" in q and years and len(rows)==1 and rows[0][0].startswith("text"):
        amounts=[float(s.replace(",","")) for s in MONEY.findall(lines)]
        dated=list(map(int,YEAR.findall(lines)))
        if len(amounts)==len(dated) and len(set(dated))==len(dated):
            terms=[str(v) for y,v in zip(dated,amounts) if min(years)<=y<=max(years)]
            if terms:
                return "+".join(terms), "sum_periods"
    if len(years)==1 and len(rows)==1:
        change=re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:\([^)]*\)\s*)?(higher|lower) than\s+(\d{4})",lines)
        amounts=MONEY.findall(lines)
        if change and len(amounts)==1 and int(change[3])==years[0]:
            sign=1 if change[2]=="higher" else -1
            factor=sign*float(change[1])/100
            if factor!=-1:
                return f"{float(amounts[0].replace(',',''))}/(1+{factor})", "reverse_change"
    return prior["raw"], "fallback"

def main():
    items={r["id"]:r for r in json.loads((DATA/"test.json").read_text())}
    with (ROOT/"relation-results.jsonl").open("w") as out:
        for line in (ROOT/"coordinate-results.jsonl").read_text().splitlines():
            record=json.loads(line)
            rows=rows_for(items[record["id"]])
            assert [k for k,_ in rows]==record["rows"]
            expr,rule=choose(record["question"],rows,{k:record[k] for k in ("leaves","raw")})
            if rule!="fallback":
                value,leaves=evaluate_expr(expr)
                record.update(raw=expr,executed=value,answer=value,leaves=leaves)
            record["relation_rule"]=rule
            print(json.dumps(record),file=out)
if __name__=="__main__":
    main()
