"""Select dated amounts from labelled series and keep calendar days out of templates."""
import re
from collections import defaultdict
from coordinate_selection import read_cells, words
from structured import YEAR

DAY=re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+(?:[12]?\d|3[01])\b",re.I)

def clean(rows):
    return [(key,DAY.sub(r"\1",line)) for key,line in rows]

def series_expression(q,rows):
    years=list(map(int,YEAR.findall(q)))
    series=defaultdict(lambda:defaultdict(list))
    for y,metric,label,header,val in read_cells(rows):
        # FinQA often represents the year in a dated row rather than a column.
        dates=YEAR.findall(label)
        if not y and len(dates)==1:
            y=int(dates[0])
            metric=re.sub(r"\b(?:19|20)\d\d\b","",DAY.sub("",label))+" "+header
        if y:
            series[metric][y].append(val)
    scored=[]
    for label,group in series.items():
        if any(len(v)!=1 for v in group.values()):
            continue
        overlap=len(words(q)&words(label))
        scored.append((overlap,label,{y:v[0] for y,v in group.items()}))
    scored.sort(key=lambda x:-x[0])
    if not scored or len(scored)>1 and scored[0][0]==scored[1][0]:
        return None
    _,_,values=scored[0]
    if not years:
        return None
    if len(years)>=2 and re.search(r"average|range|sum",q) and not re.search(r"change|growth|weighted",q):
        window=range(min(years),max(years)+1)
        if len(window)>=2 and all(y in values for y in window):
            numbers=[values[y] for y in window]
            if "range" in q:
                return f"{max(numbers)}-{min(numbers)}"
            if "sum" in q or re.search(r"\baverage\b",q):
                total="("+"+".join(map(str,numbers))+")"
                return total if "sum" in q else total+"/"+str(len(numbers))
    end=max(years)
    start=min(years) if len(set(years))>1 else end-1
    if end not in values:
        return None
    if "cumulative" in q and "return" in q and 100 in values.values():
        return f"({values[end]}-100)/100"
    if start not in values:
        return None
    before,after=values[start],values[end]
    delta=f"({after}-{before})"
    if before and re.search(r"growth rate|percent(?:age)? change|rate of change",q):
        return delta+"/"+str(before)
    if re.search(r"change in millions|net change|variation observed",q):
        return delta
    return None
