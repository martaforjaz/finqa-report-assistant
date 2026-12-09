from pathlib import Path
import json
from collections import Counter
import requests
from benchmark import evidence, generate, evaluate_expr, reference_leaves
from analyze import audit

root = Path(__file__).parent
items = {x["id"]: x for x in json.loads((root.parent/"tmp/finqa-source/dataset/test.json").read_text())}
baseline = [r for line in (root/"verified.jsonl").read_text().splitlines() if (r := json.loads(line))["variant"] == "python"]
assert len(set(r["id"] for r in baseline)) == len(baseline) == 120
session = requests.Session()
with (root/"oracle-results.jsonl").open("w", encoding="utf8") as out:
    for old in baseline:
        item = items[old["id"]]
        annotations = item["qa"]["gold_inds"]
        rows = [(k,v) for k,v in evidence(item) if k in annotations]
        assert set(annotations) == {k for k,v in rows}
        raw, limited = generate(session, rows, old["question"], True)
        try:
            value, leaves = evaluate_expr(raw)
        except (ValueError, ZeroDivisionError, SyntaxError, OverflowError, RecursionError):
            value, leaves = None, []
        r = dict(id=old["id"], question=old["question"], program=old["program"], gold=old["gold"], raw=raw, limited=limited, executed=value, leaves=leaves, answer=None if limited else value, rows=[k for k,v in rows])
        r["category"] = audit(r)
        r["baseline_category"] = audit(old)
        print(json.dumps(r),file=out,flush=True)
