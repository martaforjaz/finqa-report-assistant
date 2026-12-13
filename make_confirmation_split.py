"""Select fresh numeric questions on reports already withheld from both training stages."""
import json
import random
from collections import defaultdict
from pathlib import Path
from benchmark import evidence
from operand_grpo_split import DATA, report, question, ROOT

def select():
    split=json.loads((ROOT/"operand-grpo/split.json").read_text())
    test_reports={report(k) for k in split["test"]}
    seen=set(split["test"]+split["validation"]+split["train"])
    for p in ROOT.glob("*.jsonl"):
        seen.update(json.loads(line).get("id") for line in p.read_text().splitlines())
    for path in [ROOT/"argument-set-split.json",ROOT/"agent-tool-results/split.json"]:
        manifest=json.loads(path.read_text())
        seen.update(manifest["test"]+manifest["validation"])
    pool=[x for part in ("train","dev","test") for x in json.loads((DATA/f"{part}.json").read_text())]
    excluded_questions={question(x) for x in pool if x["id"] in seen}
    rng=random.Random(559101)
    rng.shuffle(pool)
    groups=defaultdict(list)
    for x in pool:
        rid=report(x["id"])
        if rid not in test_reports or x["id"] in seen or question(x) in excluded_questions:continue
        if type(x["qa"]["exe_ans"]) not in (int,float):continue
        if not x["qa"]["gold_inds"] or set(x["qa"]["gold_inds"])-{k for k,_ in evidence(x)}:continue
        groups[rid].append(x)
        excluded_questions.add(question(x))
    keys=list(groups); rng.shuffle(keys)
    result=[]
    while len(result)<120 and any(groups.values()):
        for k in keys:
            if groups[k]:result.append(groups[k].pop()["id"])
            if len(result)==120:break
    assert len(result)==120
    assert not set(result)&seen
    return result
if __name__=="__main__":
    ids=select()
    path=ROOT/"operand-grpo/confirmation-ids.json"
    path.write_text(json.dumps(ids,indent=2))
    print(len(ids),len(set(map(report,ids))))
