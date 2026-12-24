"""Run a counterbalanced, paired comparison with an identical prebuilt source index."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from report_ask import (
    CACHE,
    OUT,
    Assistant,
    dump,
    items,
    load,
    threadpool_limits,
    torch,
)

# isort: split
from followup_split import HERE
from report_audit import equivalent

ARMS = ("original", "bundles")


def timed(system, q, docs, index, arm):
    torch.cuda.synchronize()
    start = perf_counter()
    result = system.ask(q, docs, index, fast=True, bundles=arm == "bundles")
    torch.cuda.synchronize()
    result["ms"] = round((perf_counter() - start) * 1000, 3)
    result["sources"] = list(result["sources"])
    return result


def score(row, answer):
    correct = row["answer"] == answer["value"]
    complete = set(row["evidence"]) <= set(answer["sources"])
    try:
        formula = correct and equivalent(row["program"], answer["program"])
    except (ValueError, ArithmeticError, IndexError, TypeError, KeyError):
        formula = False
    status = (
        "correct"
        if correct
        else "invalid"
        if answer["value"] is None
        else "missing_source"
        if not complete
        else "generation"
    )
    return dict(
        answer, correct=correct, complete=complete, formula=formula, status=status
    )


def summary(pairs):
    output = {"n": len(pairs)}
    for arm in ARMS:
        rows = [x[arm] for x in pairs]
        output[arm] = {
            "counts": {
                k: sum(int(r[k]) for r in rows)
                for k in ("correct", "formula", "complete", "review")
            },
            "breakdown": dict(Counter(r["status"] for r in rows)),
            "ms": {
                str(p): round(float(np.percentile([r["ms"] for r in rows], p)), 2)
                for p in (50, 95, 99)
            },
            "reviewed_correct": sum(r["review"] and r["correct"] for r in rows),
        }
    output["changed"] = sum(x["bundles"]["changed"] for x in pairs)
    output["second_search"] = sum(bool(x["bundles"]["expanded"]) for x in pairs)
    output["beyond_40"] = sum(bool(x["bundles"]["new"]) for x in pairs)
    output["gains"] = sum(
        x["bundles"]["correct"] and not x["original"]["correct"] for x in pairs
    )
    output["losses"] = sum(
        x["original"]["correct"] and not x["bundles"]["correct"] for x in pairs
    )
    return output


def run(validation):
    old = items()
    val = [old[k] for k in load(OUT / "split.json")["validation"]]
    dataset = val[:validation] if validation else load(CACHE / "followup-data.json")
    if not validation:
        assert [row["id"] for row in dataset] == [
            r["id"] for r in load(HERE / "cohort.json")["rows"]
        ]
    files = (
        "report_ask.py",
        "evidence_router.py",
        "followup_run.py",
        "followup_split.py",
    )
    origin = {
        k: hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
        for k in files
    }
    directory = CACHE / "bundle-validation" if validation else HERE
    directory.mkdir(parents=True, exist_ok=True)
    config = {
        "source": origin,
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "n": len(dataset),
        "indexed": True,
        "arms": list(ARMS),
    }
    dump(directory / "config.json", config)
    print(config)
    system = Assistant(projected=True)
    for x in val[-2:]:
        index = system.index(x["docs"])
        for arm in ARMS:
            timed(system, x["question"], x["docs"], index, arm)
    predictions = []
    for i, x in enumerate(dataset):
        index = system.index(x["docs"])
        pair = {"id": x["id"]}
        for arm in ARMS[::-1] if i % 2 else ARMS:
            pair[arm] = timed(system, x["question"], x["docs"], index, arm)
        predictions.append(pair)
        if (i + 1) % 10 == 0:
            print("Finished", i + 1)
            dump(directory / "predictions.json", predictions)
    dump(directory / "predictions.json", predictions)
    # Read the answers and annotated evidence only once inference is over.
    scored = []
    for x, pair in zip(dataset, predictions):
        scored.append(
            dict(
                id=x["id"],
                prior_material=x.get("prior_material"),
                family=x["family"],
                **{arm: score(x, pair[arm]) for arm in ARMS},
            )
        )
    dump(directory / "predictions.json", scored)
    result = {"all": summary(scored)}
    if not validation:
        result["no_earlier_fingerprints"] = summary(
            [x for x in scored if not x["prior_material"]]
        )
    result["by_family"] = {
        f: summary([x for x in scored if x["family"] == f])
        for f in sorted(set(x["family"] for x in scored))
    }
    dump(directory / "summary.json", result)
    print(result["all"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--validation", type=int, default=0)
    with threadpool_limits(limits=3):
        run(cli.parse_args().validation)
