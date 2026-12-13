"""Audit the saved LoRA predictions with the same FinQA numerical and symbolic criteria."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from diverse_sample import family
from grounded_tatqa_split import program_tokenization, eval_program
from evaluate import equal_program
from benchmark import same

root = Path("lora-transfer")
records = [json.loads(line) for line in (root/"predictions.jsonl").read_text().splitlines()]
sources = {x["id"]:x for f in ("lora-fresh.json","diverse-frozen-eval.json")
           for x in json.loads((Path("../tmp")/f).read_bytes())}
assert len(records) == len(sources) == len({r["id"] for r in records})
groups = defaultdict(list)
for r in records:
    x = sources[r["id"]]
    tokens = program_tokenization(r["program"] or "")
    gold = program_tokenization(x["qa"]["program"])
    bad, val = eval_program(tokens,x["table"])
    assert r["correct"] == (not bad and same(val,x["qa"]["exe_ans"]))
    symbolic = bool(r["correct"] and (gold == tokens or equal_program(gold,tokens)))
    group = family(x["qa"]["program"],x["qa"]["question"])
    for label in (r["split"], r["split"]+"/"+group):
        groups[label].append((r["correct"],symbolic,r["ms"]))
summary = {k:dict(questions=len(rows),correct=sum(r[0] for r in rows),equivalent=sum(r[1] for r in rows),
                  p95_ms=float(np.percentile([r[2] for r in rows],95))) for k,rows in groups.items()}
(root/"summary.json").write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
