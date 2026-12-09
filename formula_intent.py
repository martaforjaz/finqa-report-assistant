"""Select a two-value operation from explicit financial question language."""
import re
from coordinate_selection import read_cells
from structured import YEAR

def revise(q,rows,p):
    q=q.lower()
    vals=list(dict.fromkeys(p["leaves"]))
    if len(vals)!=2:
        return None
    a,b=vals
    years=list(map(int,YEAR.findall(q)))
    cells=read_cells(rows)
    series={}
    for year,_,_,_,value in cells:
        if year and value in vals:
            series.setdefault(year,set()).add(value)
    if len(years)==2 and all(len(series.get(y,()))==1 for y in years):
        first,last=[next(iter(series[y])) for y in years]
        if first!=last:
            if "ratio" in q and last:
                return f"{first}/{last}"
            start,end=(first,last) if years[0]<years[1] else (last,first)
            if start and re.search(r"percent(?:age)? (?:increase|decrease|change)",q):
                return f"({end}-{start})/{start}"
            if re.search(r"\b(?:difference|change)\b",q) and not re.search(r"percent|rate of|growth",q):
                return f"{end}-{start}"
    if "midpoint" in q:
        return f"({a}+{b})/2"
    if re.search(r"difference|range",q) and "high" in q and "low" in q:
        return f"{max(vals)}-{min(vals)}"
    if re.search(r"percent(?:age)? lower",q) and min(vals)>0:
        return f"1-{min(vals)}/{max(vals)}"
    if "percentage decrease" in q and max(vals)>0 and "/" not in p["raw"]:
        return f"({min(vals)}-{max(vals)})/{max(vals)}"
    if "tax expense" in q and min(vals)>0 and min(vals)<1<max(vals) and "%" in str(rows):
        return f"{a}*{b}"
    if re.search(r"total (?:exposure|number|amount|cost|expenses)",q) and not re.search(r"percent|ratio|change|average|per share|difference",q):
        if len(rows)==2 and all(k.startswith("table") and "total" not in s.split(" | ")[0].lower() for k,s in rows):
            return f"{a}+{b}"
    if re.search(r"annual interest (?:cost|expense)",q) and not re.search("in millions|in thousands",q):
        evidence=" ".join(s.lower() for _,s in rows)
        if "million" in evidence and "%" in evidence and 0<min(vals)<1<max(vals):
            return f"{a}*{b}*1000000"
    return None
