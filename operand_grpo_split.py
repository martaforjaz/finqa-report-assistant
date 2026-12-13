"""Lock one numeric question per issuer/year before training either model."""
import json
from pathlib import Path
import random
from collections import defaultdict
from benchmark import evidence

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "tmp/finqa-source/dataset"
OUT = ROOT / "operand-grpo"
SEED = 893741

def report(key):
    return key.rsplit("/", 1)[0]

def question(x):
    return " ".join(x["qa"]["question"].casefold().split())

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def generate():
    train = load(DATA / "train.json")
    pool = train + load(DATA / "dev.json") + load(DATA / "test.json")
    old = set()
    for path in ROOT.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            key = json.loads(line).get("id")
            if key:
                old.add(key)
    for path in [ROOT / "argument-set-split.json", ROOT / "agent-tool-results/split.json"]:
        split = load(path)
        old.update(split["test"])
        old.update(split["validation"])
    old.update(load(ROOT / "finqanet-training-summary.json")["validation"])
    previous = {report(key) for key in old}
    by_report = defaultdict(list)
    for x in pool:
        if type(x["qa"]["exe_ans"]) in (int, float):
            keys = set(x["qa"]["gold_inds"])
            if keys and keys <= {k for k, _ in evidence(x)}:
                by_report[report(x["id"])].append(x)
    rng = random.Random(SEED)
    seen_questions = set()
    def choose(reports, n):
        keys = sorted(reports)
        rng.shuffle(keys)
        selected = []
        for k in keys:
            choices = [x for x in by_report[k] if question(x) not in seen_questions]
            if choices:
                x = rng.choice(choices)
                selected.append(x)
                seen_questions.add(question(x))
            if len(selected) == n:
                break
        assert len(selected) == n
        return selected
    test = choose(set(by_report) - previous, 120)
    validation = choose(set(by_report) & previous, 120)
    reserved = {report(x["id"]) for x in test + validation}
    training = [x for x in train if report(x["id"]) not in reserved and question(x) not in seen_questions]
    rng.shuffle(training)
    manifest = {name:[x["id"] for x in group] for name, group in
                [("train",training), ("validation",validation), ("test",test)]}
    manifest["seed"] = SEED
    manifest["historical_evaluation_reports"] = sorted(previous)
    assert not ({report(i) for i in manifest["test"]} & previous)
    assert len(reserved) == 240
    OUT.mkdir(exist_ok=True)
    (OUT / "split.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print({k:len(manifest[k]) for k in ("train","validation","test")})

if __name__ == "__main__":
    generate()
