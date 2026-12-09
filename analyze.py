"""Conservative, disjoint error attribution using the released reasoning programs."""
import ast
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sys
from benchmark import SYMBOL, evaluate_expr, same

def gold_expression(program):
    steps=[]
    def parse(arg):
        if arg.startswith('#'):return steps[int(arg[1:])]
        constant=arg.startswith('const_')
        cleaned=arg.replace('const_m1','-1').replace('const_','').replace(',','')
        val=float(cleaned[:-1])/100 if cleaned.endswith('%') else float(cleaned)
        return ('constant' if constant else 'input',val)
    for op,args in re.findall(r'(\w+)\(([^()]*)\)',program):
        if op not in SYMBOL:return None
        a,b=args.rsplit(', ',1)
        steps.append((SYMBOL[op],parse(a),parse(b)))
    return steps[-1] if steps else None

def model_expression(expr):
    def convert(n):
        if isinstance(n,ast.BinOp):
            return ({ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/'}[type(n.op)],convert(n.left),convert(n.right))
        if isinstance(n,ast.Constant):return ('value',float(n.value))
        return ('value',evaluate_expr(ast.unparse(n))[0])
    return convert(ast.parse(expr.strip(),mode='eval').body)

def gold_value(g):
    if len(g)==2:return g[1]
    a=gold_value(g[1]);b=gold_value(g[2])
    if g[0]=='+':return a+b
    if g[0]=='-':return a-b
    if g[0]=='*':return a*b
    return a/b

def aligns(g,p):
    if len(g)==2:
        return len(p)==2 and (g[0]=='input' or same(g[1],p[1]))
    if g[0]!=p[0]:return False
    return (aligns(g[1],p[1]) and aligns(g[2],p[2])) or (g[0] in '+*' and aligns(g[1],p[2]) and aligns(g[2],p[1]))

def audit(r):
    if same(r['answer'],r['gold']):return 'correct'
    if r['answer'] is None or r['executed'] is None:return 'invalid'
    if same(r['executed'],r['gold']):return 'calculation_only'
    # Separate a wrong operation (or scale) from wrong source numbers when possible.
    try:
        gold=gold_expression(r['program'])
        pred=model_expression(r['raw'].split('=')[0])
        aligned=gold is not None and same(gold_value(gold),r['gold']) and aligns(gold,pred)
    except (ValueError,IndexError,KeyError,ZeroDivisionError,OverflowError):aligned=False
    calc_error=not same(r['answer'],r['executed'])
    if aligned:return 'operand_and_calculation' if calc_error else 'operand_only'
    return 'other_and_calculation' if calc_error else 'other'

def main():
    root=Path(sys.argv[1]).resolve().parent
    rows=[json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines()]
    groups={v:{r['id']:r for r in rows if r['variant']==v} for v in ['full','retrieved','python']}
    ids=list(groups['full'])
    assert ids and all(set(group)==set(ids) for group in groups.values()) and len(rows)==3*len(ids)
    stats={}
    annotations=[]
    for v,group in groups.items():
        counts=Counter()
        for i in ids:
            r=group[i]
            outcome=audit(r);counts[outcome]+=1
            annotations.append(dict(id=i,question=r['question'],variant=v,gold=r['gold'],reference=r['program'],output=r['raw'],answer=r['answer'],recomputed=r['executed'],category=outcome,ms=round(r['ms'],3)))
        times=sorted(x['ms'] for x in group.values())
        stats[v]=dict(n=len(ids),counts=dict(counts),p95_ms=round(times[math.ceil(.95*len(times))-1],3))
    for a,b in [('full','retrieved'),('retrieved','python')]:
        pairs=[(audit(groups[a][k])=='correct',audit(groups[b][k])=='correct') for k in ids]
        stats[a+'_to_'+b]=dict(gained=pairs.count((False,True)),lost=pairs.count((True,False)),delta_p95_ms=round(stats[b]['p95_ms']-stats[a]['p95_ms'],3))
    stats['all_gold_rows_in_top6']=sum(r['all_gold_rows_retrieved'] for r in groups['retrieved'].values())
    with (root/'audit.csv').open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=annotations[0]);w.writeheader();w.writerows(annotations)
    (root/'summary.json').write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
