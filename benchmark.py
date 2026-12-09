"""Paired FinQA benchmark. Run against llama.cpp's local completion endpoint."""
import argparse
import ast
import collections
import json
import math
import operator
from pathlib import Path
import random
import re
import time

import requests

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
SYMBOL = {'add': '+', 'subtract': '-', 'multiply': '*', 'divide': '/'}
GRAMMAR = r'''expr ::= term (" " ? op " " ? term)*
term ::= num | "(" expr ")"
op ::= "+" | "-" | "*" | "/"
num ::= "-"? [0-9]+ ("." [0-9]+)?
'''
SYSTEM = """Answer the financial question using only the report. Give a calculation using literal numbers from the relevant period, then its numeric result. Use decimal ratios for proportions and percent changes (e.g. 0.25, not 25). Match units requested. Do not put thousands separators in numbers.
Examples: Net change from 105 to 120: 120-105=15
Relative growth from 80 to 100: (100-80)/80=0.25
Share of 18 out of 90: 18/90=0.2
Return only the arithmetic expression and result."""
def evidence(item):
    table = item['table']
    rows = [('text_'+str(i),line) for i,line in enumerate(item['pre_text']+item['post_text']) if line.strip() not in ('','.')]
    # Include column headings with each row so a retrieved value retains its year.
    for i,row in enumerate(table):
        if i:
            cells = [f'{col}: {value}' for col,value in zip(table[0][1:],row[1:])]
            rows.append((f'table_{i}',row[0]+' | '+' | '.join(cells)))
    return rows

def tokens(text):
    return re.findall(r'[a-z]+|\d+',text.lower())

def retrieve(rows,question,k=6):
    docs=[collections.Counter(tokens(s)) for _,s in rows]
    query=set(tokens(question))
    n=len(docs)
    avg=sum(map(lambda x:sum(x.values()),docs))/max(n,1)
    df={t:sum(t in d for d in docs) for t in query}
    def score(i):
        d=docs[i]
        norm=1.2*(0.25+0.75*sum(d.values())/max(avg,1))
        return sum(math.log(1+(n-df[t]+0.5)/(df[t]+0.5))*d[t]*2.2/(d[t]+norm) for t in query)
    chosen=sorted(range(n),key=score,reverse=True)[:k]
    return [rows[i] for i in sorted(chosen)]

def evaluate_expr(expr):
    leaves=[]
    def walk(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            leaves.append(float(node.value))
            return node.value
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub) and isinstance(node.operand,ast.Constant):
            leaves.append(-float(node.operand.value))
            return -node.operand.value
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left),walk(node.right))
        raise ValueError('Unsupported expression')
    value=walk(ast.parse(expr.strip(),mode='eval').body)
    if not math.isfinite(value): raise ValueError('Nonfinite')
    return value,leaves

def generate(session,rows,question,calc):
    context='\n'.join('['+key+'] '+line for key,line in rows)
    prompt='<|im_start|>system\n'+SYSTEM+'<|im_end|>\n<|im_start|>user\n'+context+'\nQuestion: '+question+'<|im_end|>\n<|im_start|>assistant\n'
    grammar='root ::= expr "=" num\n'+GRAMMAR
    response=session.post('http://127.0.0.1:18671/completion',json=dict(prompt=prompt,grammar=grammar,temperature=0,seed=42,n_predict=96,cache_prompt=False,stop=['='] if calc else ['\n']),timeout=180)
    response.raise_for_status()
    data=response.json()
    if data.get('truncated'):raise RuntimeError('Context truncated')
    if 'stop_type' not in data and 'stopped_limit' not in data:
        raise RuntimeError('Server did not report its stop reason')
    return data['content'].strip(),data.get('stop_type')=='limit' or data.get('stopped_limit',False)

def run(session,item,variant):
    start=time.perf_counter()
    question=item['qa']['question']
    rows=evidence(item)
    if variant!='full':rows=retrieve(rows,question)
    raw,limited=generate(session,rows,question,variant=='python')
    expr,sep,reported=raw.partition('=')
    try: executed,leaves=evaluate_expr(expr)
    except (ValueError,ZeroDivisionError,SyntaxError,OverflowError,RecursionError):executed,leaves=None,[]
    try: answer=executed if variant=='python' else float(reported)
    except ValueError:answer=None
    if limited:answer=None
    return dict(variant=variant,raw=raw,limited=limited,executed=executed,leaves=leaves,answer=answer,ms=1000*(time.perf_counter()-start),rows=[k for k,_ in rows])

def same(x,y):
    return x is not None and y is not None and round(x,5)==round(y,5)

def reference_leaves(program):
    steps=[]
    for op,args in re.findall(r'(\w+)\(([^()]*)\)',program):
        if op not in SYMBOL:return None
        aa,bb=args.rsplit(', ',1)
        def val(arg):
            if arg.startswith('#'):return steps[int(arg[1:])]
            arg=arg.replace(',','').replace('const_m1','-1').replace('const_','')
            return [float(arg[:-1])/100 if arg.endswith('%') else float(arg)]
        steps.append(val(aa)+val(bb))
    return steps[-1] if steps else None

def classify(r,qa):
    if same(r['answer'],qa['exe_ans']):return 'correct'
    if r['answer'] is None or r['executed'] is None:return 'invalid'
    if same(r['executed'],qa['exe_ans']):return 'calculation_only'
    try:gold=reference_leaves(qa['program'])
    except (ValueError,IndexError):gold=None
    mismatch=not same(r['answer'],r['executed'])
    if gold is None:return 'other_mixed' if mismatch else 'other'
    different=set(gold)!=set(r['leaves'])
    label='different_operands' if different else 'formula_or_order'
    return label+('_and_calc' if mismatch else '')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',type=Path)
    ap.add_argument('--count',type=int,default=120)
    ap.add_argument('--output',type=Path,default=Path('finqa-results.jsonl'))
    args=ap.parse_args()
    items=json.loads((args.dataset/'test.json').read_text())
    eligible=[x for x in items if type(x['qa']['exe_ans']) in (float,int)]
    selected=random.Random(20261209).sample(eligible,args.count)
    session=requests.Session()
    dev=json.loads((args.dataset/'dev.json').read_text())[0]
    for v in ('full','retrieved','python'):run(session,dev,v)
    with args.output.open('x',encoding='utf8') as out:
        for i,item in enumerate(selected):
            order=['full','retrieved','python']
            random.Random(71+i).shuffle(order)
            for v in order:
                r=run(session,item,v)
                qa=item['qa']
                r.update(id=item['id'],question=qa['question'],gold=qa['exe_ans'],program=qa['program'],diagnosis=classify(r,qa))
                if v!='full':r['all_gold_rows_retrieved']=set(qa['gold_inds'])<=set(r['rows'])
                out.write(json.dumps(r)+'\n')
                out.flush()
            if (i+1)%10==0:print(i+1,'/',len(selected),flush=True)
if __name__=='__main__':main()
