from collections import Counter
from pathlib import Path
import json
from analyze import audit, gold_expression, gold_value, same

def inputs(node):
    if len(node)==2:
        return {node[1]} if node[0]=="input" else set()
    return inputs(node[1]) | inputs(node[2])

def breakdown(rows):
    counts=Counter()
    for r in rows:
        category=audit(r)
        if category=="other":
            try:
                tree=gold_expression(r["program"])
                if tree and same(gold_value(tree),r["gold"]):
                    used=set(r["leaves"])
                    required=inputs(tree)
                    if required <= used and used-required <= {1,100,0,-1}:
                        category="wrong_formula_with_reference_numbers"
            except (IndexError,ValueError,ZeroDivisionError):
                pass
        counts[category]+=1
    return counts

root=Path(__file__).parent
def load(name):
    return [json.loads(l) for l in (root/name).read_text().splitlines()]
oracle=load("oracle-results.jsonl")
base=[r for r in load("verified.jsonl") if r["variant"]=="python"]
assert [r["id"] for r in oracle]==[r["id"] for r in base]
print(breakdown(base),breakdown(oracle))
print(Counter((r["baseline_category"]=="correct",r["category"]=="correct") for r in oracle))
