"""Rebuild source citations and answer scores after the GPU run. No model required."""

from collections import Counter
from math import comb

from evidence_router import choose, parse
from followup_split import HERE
from report_audit import equivalent
from report_split import CACHE, load
from report_verify import verify


def check(condition, *detail):
    if not condition:
        raise ValueError(detail)


def main():
    predictions = load(HERE / "predictions.json")
    inputs = load(CACHE / "followup-data.json")
    frozen = load(HERE / "cohort.json")["rows"]
    check(len(inputs) == len(predictions) == len(frozen), "incomplete cohort")
    for x, p, item in zip(inputs, predictions, frozen):
        check(
            all(x[k] == p[k] == item[k] for k in ("family", "id", "prior_material")),
            x["id"],
        )
        check(x["context"] == item["context"], x["id"])
        for arm in ("original", "bundles"):
            r = p[arm]
            docs = {k: x["docs"][k] for k in r["sources"]}
            check(0 < len(docs) == len(r["sources"]) <= 8, x["id"], arm)
            if arm == "original":
                trace = verify(r["program"], docs)
            else:
                result, trace, changed = choose(
                    r["proposed"], docs, r["priority"], parse(x["docs"]), r["kind"]
                )
                check(
                    result == r["program"] and changed == r["changed"],
                    x["id"],
                    "verifier",
                )
            check(all(r[k] == v for k, v in trace.items()), x["id"], arm, "execution")
            correct = x["answer"] == trace["value"]
            formula = correct and equivalent(x["program"], r["program"])
            complete = set(x["evidence"]) <= docs.keys()
            check(
                (correct, formula, complete)
                == (r["correct"], r["formula"], r["complete"]),
                x["id"],
                arm,
            )
    for cohort in ("all", "no_earlier_fingerprints"):
        rows = [r for r in predictions if cohort == "all" or not r["prior_material"]]
        summary = load(HERE / "summary.json")[cohort]
        paired = Counter(
            (p["original"]["correct"], p["bundles"]["correct"]) for p in rows
        )
        gains, losses = paired[False, True], paired[True, False]
        check(
            (gains, losses) == (summary["gains"], summary["losses"]), cohort, "paired"
        )
        for arm in ("original", "bundles"):
            counts = Counter(p[arm]["status"] for p in rows)
            check(dict(counts) == summary[arm]["breakdown"], cohort, arm)
            print(cohort, arm, dict(counts))
        n = gains + losses
        pv = min(
            1.0, 2 * sum(comb(n, k) for k in range(min(gains, losses) + 1)) / (2**n)
        )
        print(
            "Gains", gains, "losses", losses, "exact two-sided paired p", round(pv, 5)
        )
        before = Counter(
            (
                verify(p["bundles"]["proposed"], {})["value"] == x["answer"],
                p["bundles"]["correct"],
            )
            for p, x in zip(predictions, inputs)
            if cohort == "all" or not p["prior_material"]
        )
        print("Verifier gains", before[False, True], "losses", before[True, False])


if __name__ == "__main__":
    main()
