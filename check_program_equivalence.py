"""Audit numerically correct programs against the official FinQA equivalence check."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "tmp" / "finqa-source"
sys.path.insert(0, str(SRC / "code" / "evaluate"))
from evaluate import equal_program, eval_program, program_tokenization
from benchmark import same

def audit(folder, source):
    counts = {}
    exceptions = []
    for line in (folder / "predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        question = source[key]["qa"]
        invalid, answer = eval_program(row["tokens"], source[key]["table"])
        correct = not invalid and type(answer) in (int,float) and same(answer, question["exe_ans"])
        assert correct == (row["error"] == "correct")
        count = counts.setdefault(row["variant"], Counter())
        count["questions"] += 1
        if not correct:
            continue
        count["correct_answer"] += 1
        ref = program_tokenization(question["program"])
        if row["tokens"][-1:] == ["EOF"] and equal_program(ref, row["tokens"]):
            count["correct_answer_and_equivalent_program"] += 1
        else:
            exceptions.append(dict(id=key,variant=row["variant"],program=row["tokens"],reference=ref))
    result = dict(counts=counts, numeric_only=exceptions)
    (folder / "program-audit.json").write_text(json.dumps(result,indent=2))
    print(folder,counts)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders",type=Path,nargs="+")
    data={x["id"]:x for s in ("train","dev","test") for x in json.loads((SRC/"dataset"/(s+".json")).read_text())}
    for folder in parser.parse_args().folders: audit(folder,data)
