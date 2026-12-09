"""Construct identities only when the evidence names roles for the operands."""
import re
from coordinate_selection import read_cells
from structured import YEAR

MONEY = r"\$\s*([\d,]+(?:\.\d+)?)\s*(million|billion|thousand)?"
def number(s):
    return float(s.replace(",",""))

def identity(q,rows):
    q=q.lower()
    texts=[s.lower() for k,s in rows if k.startswith("text")]
    for s in texts:
        cash=list(re.finditer(MONEY,s))
        if len(cash)!=2 or cash[0][2]!=cash[1][2]:
            continue
        first,second=(number(m[1]) for m in cash)
        between=s[cash[0].end():cash[1].start()]
        if "net of" in between and "allowance" in between:
            if "gross" in q:
                return f"{first}+{second}"
            if "allowance" in q and "percent" in q and first+second:
                return f"{second}/({first}+{second})"
        if "percent" in q and re.search(r"\b(increased|decreased) by\b",between):
            delta=second if "increased" in between else -second
            if first!=delta:
                return f"{delta}/({first}-{delta})"
    cells=read_cells(rows)
    years={int(y) for y in YEAR.findall(q)}
    selected=[c for c in cells if not years or c[0] is None or c[0] in years]
    def unique(terms):
        vals={c[-1] for c in selected if any(term in (c[2]+" "+c[3]) for term in terms)}
        return vals.pop() if len(vals)==1 else None
    if "percent higher" in q and " than " in q:
        lhs=q.split("higher",1)[1].split("than")[0].strip(" ?").removeprefix("is ").removeprefix("the ")
        rhs=q.split("than",1)[1].strip(" ?").removeprefix("the ")
        a,b=unique([lhs]),unique([rhs])
        if a is not None and b:
            return f"({a}-{b})/{b}"
    if "average price" in q or "midpoint" in q:
        a,b=unique(["high"]),unique(["low"])
        if a is not None and b is not None:
            return f"({a}+{b})/2"
    if "net change" in q and len(selected)==2:
        a,b=selected
        if a[-1]*b[-1]<0 and any("increase" in c[2] for c in selected) and any("decrease" in c[2] for c in selected):
            return f"{a[-1]}+{b[-1]}"
    if re.search(r"\bnet\b",q) and "assets" in q and "liabilit" in q:
        a,b=unique(["assets"]),unique(["liabilit"])
        if a is not None and b is not None:
            return f"{a}-{b}"
    return None
