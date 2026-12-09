"""Resolve explicit units, dated series and intermediate totals in gold evidence."""
import json
import re
from number_binding import ROOT, DATA, YEAR, MONEY, rows_for, read_cells, evaluate_expr

SCALE={"thousand":1e3,"million":1e6,"billion":1e9}

def resolve(q,rows):
    lines=[s.lower() for k,s in rows if k.startswith("text")]
    cells=read_cells(rows)
    years=sorted(set(map(int,YEAR.findall(q))))
    def amounts(s):
        return [float(n.replace(",","")) for n in MONEY.findall(s)]
    if "net effect" in q:
        before=[v for _,_,label,_,v in cells if "previously reported" in label]
        after=[v for _,_,label,_,v in cells if "as adjusted" in label]
        if len(before)==len(after)==1:
            return f"{after[0]}-{before[0]}"
    for s in lines:
        dates=list(map(int,YEAR.findall(s)))
        cash=amounts(s)
        if "respectively" in s and len(years)==2 and len(cash)==len(dates)==len(set(dates)) and set(years)<=set(dates):
            a,b=[cash[dates.index(y)] for y in years]
            if "net change" in q:
                return f"{b}-{a}"
            if "decrease observed" in q and a:
                return f"({b}-{a})/{a}"
        if len(years)==2 and len(cash)==1 and "in each of the years" in s and "total amount" in q:
            interval=set(range(years[0],years[1]+1))
            unit=re.search(r"\$\s*[\d.,]+\s+(million|billion|thousand)",s)
            target=re.search(r"in (millions|billions|thousands)",q)
            if interval<=set(dates) and unit and target:
                return f"{cash[0]}*{len(interval)}*{SCALE[unit[1]]/SCALE[target[1][:-1]]}"
        if "portion" in q and "remaining" in s:
            pair=re.search(r"total ([\d,]+) (square feet|shares|units).*?remaining ([\d,]+) \2",s)
            if pair and float(pair[1].replace(",","")):
                return pair[3].replace(",","")+"/"+pair[1].replace(",","")
        if "as a percentage of" in q and len(cash)>=2:
            subject=q.split("as a percentage of")[0].removeprefix("what is the ").strip()
            part=re.search(re.escape(subject)+r"\s*\(\s*\$\s*([\d,.]+)\s+(million|billion|thousand)",s)
            total=re.search(r"increased\s+\$\s*([\d,.]+)\s+(million|billion|thousand)",s)
            if part and total and float(total[1].replace(",","")):
                return f"({part[1].replace(',','')}*{SCALE[part[2]]})/({total[1].replace(',','')}*{SCALE[total[2]]})"
    if "cash outflow" in q and "share" in q:
        count=[v for _,_,_,h,v in cells if h.replace(" ","")=="sharespurchased"]
        price=[v for _,_,_,h,v in cells if "pricepershare" in h.replace(" ","")]
        if len(count)==len(price)==1:
            unit=next((scale for u,scale in SCALE.items() if "in "+u+"s" in q),1)
            return f"{count[0]}*{price[0]}/{unit}"
    if len(years)==2 and re.search(r"^what (?:was|is|were) the average\b",q) and "from" in q and len(rows)==1:
        vals=[v for y,_,_,_,v in cells if y and years[0]<=y<=years[1]]
        if len(vals)==years[1]-years[0]+1 and len({y for y,_,_,_,_ in cells if y and years[0]<=y<=years[1]})==len(vals):
            return "("+"+".join(map(str,vals))+f")/{len(vals)}"
    if len(years)==1:
        group=[(label,v) for y,_,label,_,v in cells if y==years[0]]
        if len(group)==2 and "after-tax" in q:
            costs=[v for label,v in group if "cost" in label]
            tax=[v for label,v in group if "tax benefit" in label]
            if len(costs)==len(tax)==1:
                return f"{costs[0]}-{abs(tax[0])}"
        if len(group)==2 and "percent of the total" in q:
            totals=[v for label,v in group if label.startswith("total") and v]
            parts=[v for label,v in group if not label.startswith("total") and label in q]
            if len(totals)==len(parts)==1:
                return f"{parts[0]}/{totals[0]}"
    if "difference between the growth" in q and len(years)==2:
        rates=[]
        for y in years:
            begin=[v for year,_,label,_,v in cells if year==y and "beginning" in label]
            end=[v for year,_,label,_,v in cells if year==y and "balance" in label and "beginning" not in label]
            if len(begin)==len(end)==1 and begin[0]:
                rates.append(f"({end[0]}/{begin[0]}-1)")
        if len(rates)==2:
            return "-".join(rates)
    if "shares were issued" in q and len(years)==2:
        endpoints=[[v for _,_,label,h,v in cells if str(y) in label and h=="shares issued"] for y in years]
        if all(len(a)==1 for a in endpoints):
            return f"{endpoints[1][0]}-{endpoints[0][0]}"
    return None

def main():
    docs={i["id"]:i for i in json.loads((DATA/"test.json").read_text())}
    with (ROOT/"multistep-results.jsonl").open("w") as out:
        for line in (ROOT/"bound-results.jsonl").read_text().splitlines():
            r=json.loads(line)
            rows=rows_for(docs[r["id"]])
            assert [k for k,_ in rows]==r["rows"]
            expr=resolve(r["question"],rows)
            if expr:
                value,leaves=evaluate_expr(expr)
                r.update(raw=expr,executed=value,answer=value,leaves=leaves)
            print(json.dumps(r),file=out)
if __name__=="__main__":
    main()

