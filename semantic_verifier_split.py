"""Freeze remaining FinQA issuer/year reports before training the semantic verifier.

A report used in any previously logged evaluation or model-selection split is
ineligible for testing. Older training exposure is resolved by retraining the
generator and both verifiers from checkpoints without FinQA task supervision.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from operand_grpo_split import DATA, ROOT, evidence, load, report, question

SEED = 913517
OUT = ROOT / "semantic-verifier"


def page_content(item):
    return json.dumps([item["pre_text"], item["table"], item["post_text"]], ensure_ascii=False)


def generate():
    rng = random.Random(SEED)
    old_split = load(ROOT / "operand-grpo/split.json")
    used_reports = set(old_split["historical_evaluation_reports"])
    used_reports.update(map(report, old_split["test"] + old_split["validation"]))
    used_reports.update(map(report, load(ROOT / "operand-grpo/confirmation-ids.json")))
    train_partition = load(DATA / "train.json")
    pool = train_partition + load(DATA / "dev.json") + load(DATA / "test.json")
    grouped = defaultdict(list)
    for item in pool:
        qa = item["qa"]
        keys = set(qa["gold_inds"])
        if type(qa["exe_ans"]) in (int, float) and keys and keys <= {k for k,_ in evidence(item)}:
            grouped[report(item["id"])].append(item)

    unseen = sorted(set(grouped) - used_reports)
    rng.shuffle(unseen)
    for name in unseen:
        rng.shuffle(grouped[name])
    # Round robin avoids concentrating the new evaluation on the largest reports.
    seen_questions = set()
    testing = []
    for depth in range(max(len(grouped[r]) for r in unseen)):
        for name in unseen:
            if len(grouped[name]) <= depth:
                continue
            item = grouped[name][depth]
            if question(item) not in seen_questions:
                testing.append(item)
                seen_questions.add(question(item))
            if len(testing) == 120:
                break
        if len(testing) == 120:
            break
    assert len(testing) == 120
    assert set(map(report,(i["id"] for i in testing))) == set(unseen)
    valid_reports = sorted(set(grouped) & used_reports)
    rng.shuffle(valid_reports)
    validation = []
    test_pages = {page_content(x) for x in testing}
    for name in valid_reports:
        options = [x for x in grouped[name] if question(x) not in seen_questions and page_content(x) not in test_pages]
        if options:
            item = rng.choice(options)
            validation.append(item)
            seen_questions.add(question(item))
        if len(validation) == 120:
            break
    assert len(validation) == 120
    banned_reports = {report(x["id"]) for x in testing + validation}
    banned_pages = test_pages | {page_content(x) for x in validation}
    training = [x for x in train_partition if report(x["id"]) not in banned_reports
                and question(x) not in seen_questions and page_content(x) not in banned_pages]
    rng.shuffle(training)

    manifest = {key: [x["id"] for x in items] for key,items in
                [("train",training),("validation",validation),("test",testing)]}
    manifest.update(seed=SEED, previously_evaluated_reports=sorted(used_reports),
                    remaining_eligible_reports=sorted(unseen),
                    eligible_questions_on_remaining_reports=sum(len(grouped[r]) for r in unseen))
    OUT.mkdir(exist_ok=True)
    (OUT/"split.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print({k:(len(manifest[k]),len(set(map(report,manifest[k])))) for k in ("train","validation","test")})
    print("Eligible before sampling:",manifest["eligible_questions_on_remaining_reports"])
    print("Questions per test report:", sorted(Counter(map(report,manifest["test"])).values()))

if __name__ == "__main__":
    generate()
