"""Use the previous audit on both systems; separate removable scale conversions."""
import ast
import json
from collections import Counter
from pathlib import Path
from analyze import gold_expression, gold_value, model_expression
from benchmark import same, evaluate_expr
from oracle_audit import breakdown

ROOT=Path(__file__).resolve().parent
def read(name):
    return [json.loads(l) for l in (ROOT/name).read_text().splitlines()]

def to_expr(tokens):
    if not tokens or tokens[-1]!="EOF":
        return None
    steps=[t+" "+a+", "+b+")" for t,a,b,close in zip(tokens[:-1:4],tokens[1::4],tokens[2::4],tokens[3::4]) if close==")"]
    program=", ".join(steps).replace("( ","(")
    try:
        tree=gold_expression(program)
        def render(node):
            if len(node)==2:
                return str(node[1])
            return "("+render(node[1])+node[0]+render(node[2])+")"
        return render(tree) if tree else None
    except (ValueError,IndexError,KeyError):
        return None

scale_values={100,1000,1_000_000,1_000_000_000}
def canonical(tree,strip_scale=False):
    if len(tree)==2:
        return ("v",round(tree[1],9))
    op,left,right=tree
    if strip_scale and op in ("*","/"):
        if len(right)==2 and right[1] in scale_values:
            return canonical(left,True)
        if op=="*" and len(left)==2 and left[1] in scale_values:
            return canonical(right,True)
    l,r=canonical(left,strip_scale),canonical(right,strip_scale)
    if op in ("+","*"):
        l,r=sorted([l,r],key=str)
    return (op,l,r)

def category(row,reference):
    if same(row["answer"],reference["gold"]):
        return "correct"
    if row["answer"] is None:
        return "invalid"
    expr=row["raw"]
    if not expr:
        return "mixed_or_unresolved"
    try:
        g=gold_expression(reference["program"])
        p=model_expression(expr)
        if g and same(gold_value(g),reference["gold"]) and canonical(g)!=canonical(p) and canonical(g,True)==canonical(p,True):
            return "scale"
        _,leaves=evaluate_expr(expr)
        label=next(iter(breakdown([dict(reference,answer=row["answer"],executed=row["answer"],raw=expr,leaves=leaves)])))
        return {"operand_only":"operands","wrong_formula_with_reference_numbers":"operation","other":"mixed_or_unresolved"}.get(label,label)
    except (ValueError,IndexError,ZeroDivisionError,KeyError,SyntaxError):
        return "mixed_or_unresolved"

if __name__=="__main__":
    originals=read("finqanet-comparison-baseline.jsonl")
    predictions=read("finqanet-trained-results.jsonl")
    assert len(originals)==len(predictions)==len({r["id"] for r in originals})==120
    results=[]
    for original,p in zip(originals,predictions):
        assert original["id"]==p["id"]
        result=dict(id=p["id"],question=original["question"],rows=original["rows"],gold=original["gold"],reference_program=original["program"],baseline_expression=original["raw"],baseline_answer=original["answer"],finqanet_tokens=p["tokens"],finqanet_answer=p["answer"])
        result["baseline_error"]=category(original,original)
        result["finqanet_error"]=category(dict(p,raw=to_expr(p["tokens"])),original)
        results.append(result)
    (ROOT/"finqanet-paired-audit.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results))
    print({k:dict(Counter(r[k] for r in results)) for k in ("baseline_error","finqanet_error")})
    print(Counter((r["baseline_error"]=="correct",r["finqanet_error"]=="correct") for r in results))
