"""Ground the two sides of comparisons independently in labelled financial cells."""
import json
import re
from coordinate_selection import read_cells, words
from structured import ROOT, DATA, YEAR, rows_for
from benchmark import evaluate_expr
from oracle_audit import breakdown

def ground(question, rows):
    q=question.lower()
    years=list(map(int,YEAR.findall(q)))
    cells=read_cells(rows)
    dated=[c for c in cells if not years or c[0] in years or c[0] is None]
    def select(phrase):
        ranked=[]
        for c in dated:
            year,metric,label,header,value=c
            match=len(words(phrase)&words(label+" "+header))
            for field in (label,header):
                compact=re.sub("[^a-z]","",field)
                if len(compact)>3 and compact in re.sub("[^a-z]","",phrase):
                    match+=3
            if match:
                ranked.append((match,c))
        if ranked:
            top=max(s for s,_ in ranked)
            best=[c for s,c in ranked if s==top]
            if len(best)==1:
                return best[0]
    patterns=[(r"ratio of (.+?) to (.+)","/"),(r"(.+?) (?:was|were) what percent of (.+)","/"),(r"difference between (.+?) and (.+)","-")]
    for pattern,op in patterns:
        m=re.search(pattern,q)
        if m:
            a,b=map(select,m.groups())
            if a and b and a!=b and (op!=" /".strip() or b[-1]):
                return f"{a[-1]}{op}{b[-1]}"
    if len(rows)==1 and len(cells)==1:
        _,_,_,header,value=cells[0]
        m=re.fullmatch(r"\$\s*([\d,.]+)",header)
        if m and value:
            prior=float(m[1].replace(",",""))
            if "percent" in q and "increase" in q and prior:
                return f"({value}-{prior})/{prior}"
            if "percentage of total" in q:
                return f"{prior}/{value}"
    if len(set(years))==1 and re.search("percentage decline|percent change|percentual increase",q):
        start=[c[-1] for c in dated if "beginning" in c[2]]
        end=[c[-1] for c in dated if "end of year" in c[2]]
        if len(start)==len(end)==1 and start[0]:
            return f"({end[0]}-{start[0]})/{start[0]}"
    if len(years)==2:
        if "combined" in q and len(dated)==2 and {c[0] for c in dated}==set(years):
            return f"{dated[0][-1]}+{dated[1][-1]}"
        if "percent" in q and "change" in q:
            for key,line in rows:
                if key.startswith("text"):
                    pairs=re.findall(r"\$\s*([\d.]+)\s+(million|billion).*?\b((?:19|20)\d\d)\b",line)
                    amounts={int(y):float(n) for n,u,y in pairs}
                    if len(set(u for n,u,y in pairs))==1 and set(years)<=amounts.keys() and amounts[min(years)]:
                        a,b=amounts[min(years)],amounts[max(years)]
                        return f"({b}-{a})/{a}"
    if "same pace" in q and years:
        latest=min(years)
        vals={c[0]:c[-1] for c in cells}
        if len(vals)==len(cells) and latest in vals and vals.get(latest-1):
            return f"{vals[latest]}*({vals[latest]}/{vals[latest-1]})"
    if "offset" in q and "loss" in q and len(dated)==2:
        loss=[abs(c[-1]) for c in dated if "loss" in c[2]]
        gain=[c[-1] for c in dated if "loss" not in c[2]]
        if len(loss)==len(gain)==1 and loss[0]:
            return f"{gain[0]}/{loss[0]}"
    return None

def main():
    docs={x["id"]:x for x in json.loads((DATA/"test.json").read_text())}
    old=[r for line in (ROOT/"paired120-results.jsonl").read_text().splitlines() if (r:=json.loads(line))["enhanced"]]
    assert len(old)==len({r["id"] for r in old})==120
    new=[]
    for r in old:
        rows=rows_for(docs[r["id"]])
        assert [k for k,_ in rows]==r["rows"]
        p=r.copy()
        expr=ground(r["question"],rows)
        if expr:
            value,leaves=evaluate_expr(expr)
            p.update(raw=expr,executed=value,answer=value,leaves=leaves)
        p["category"]=next(iter(breakdown([p])))
        new.append(p)
    (ROOT/"role-results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in new))
    from collections import Counter
    print(breakdown(old),breakdown(new))
    print(Counter((a["category"],b["category"]) for a,b in zip(old,new) if a["category"]!=b["category"]))
if __name__=="__main__":
    main()
