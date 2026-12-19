"""Paired report-level evaluation and failure analysis. No model fitting on test records."""

import argparse
import json
import re
from collections import Counter
from decimal import Decimal

import numpy as np

from report_index import items
from report_split import CACHE, OUT, dump, load, program_tokenization
from report_verify import review, verify


def equivalent(reference, program):
    from evaluate import equal_program

    def symbols(p):
        # Canonicalize presentation-only zeros, preserving the difference
        # between model constants and values from a financial statement.
        def decimal(m):
            return format(Decimal(m[0]).normalize(), "f")

        return program_tokenization(re.sub(r"(?<=[( ])-?(?:\d+(?:\.\d*)?|\.\d+)", decimal, p))

    a, b = symbols(reference), symbols(re.sub(r",\s*", ", ", program))
    try:
        return a == b or bool(equal_program(a, b))
    except (ValueError, IndexError, KeyError, ZeroDivisionError, AssertionError):
        return False


def coverage(row, retrieved):
    truth = set(row["evidence"])
    return len(truth.intersection(retrieved)) / len(truth)


def measure(data, split, rankings, part, name):
    path = CACHE / f"report-{part}-{name}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == len(split) and set(x["id"] for x in records) == set(split)
    outcomes = {}
    for row in records:
        uid = row["id"]
        x = data[uid]
        trace = verify(row["program"], {k: x["docs"][k] for k in row["sources"]})
        value = trace["value"]
        correct = value == x["answer"]
        formula = correct and equivalent(x["program"], row["program"])
        complete = coverage(x, row["sources"]) == 1.0
        cited = {k for keys in trace["citations"].values() for k in keys}
        literal_match = bool(cited) and not trace["flags"]
        grounded = formula and literal_match and cited.issubset(x["evidence"])
        failure = (
            "correct"
            if correct
            else "invalid"
            if value is None
            else "missing_evidence"
            if not complete
            else "generation"
        )
        outcomes[uid] = dict(
            program=row["program"],
            sources=row["sources"],
            correct=correct,
            formula=formula,
            grounded=grounded,
            family=x["family"],
            outcome=failure,
            all_sources=complete,
            citations=trace["citations"],
            flags=trace["flags"],
        )
    return outcomes


def filtered(rows, rankings, threshold):
    return {
        uid: r for uid, r in rows.items() if not review(r, rankings[uid]["cross_scores"], threshold)
    }


def totals(rows):
    return dict(
        n=len(rows),
        answers=sum(r["correct"] for r in rows.values()),
        formulas=sum(r["formula"] for r in rows.values()),
        formulas_with_unique_gold_sources=sum(r["grounded"] for r in rows.values()),
        all_sources=sum(r["all_sources"] for r in rows.values()),
        outcomes=Counter(r["outcome"] for r in rows.values()),
    )


def paired(a, b):
    diffs = np.array([int(b[uid]["correct"]) - int(a[uid]["correct"]) for uid in sorted(a)])
    rng = np.random.default_rng(2412)
    delta = rng.choice(diffs, (10000, len(diffs))).mean(1)
    return dict(
        gains=int((diffs > 0).sum()),
        losses=int((diffs < 0).sum()),
        change_pp=round(100 * diffs.mean(), 2),
        bootstrap_95_pp=np.round(100 * np.quantile(delta, [0.025, 0.975]), 2).tolist(),
    )


def run(part, names):
    data = items()
    split = load(OUT / "split.json")[part]
    ranks = load(CACHE / f"report-cross-{part}.json")
    retrieval = {}
    for key in ranks[split[0]]["orders"]:
        recall = [coverage(data[uid], ranks[uid]["orders"][key]) for uid in split]
        retrieval[key] = dict(
            macro_recall=round(float(np.mean(recall)), 5), all_sources=recall.count(1)
        )
    print(retrieval, flush=True)
    results = {}
    metrics = {}
    for name in names:
        outputs = measure(data, split, ranks, part, name)
        results[name] = outputs
        metrics[name] = totals(outputs)
        metrics[name]["families"] = {
            family: totals({i: r for i, r in outputs.items() if r["family"] == family})
            for family in sorted({r["family"] for r in outputs.values()})
        }
        print(name, totals(outputs), flush=True)
    contrasts = [
        ("public-bm25", "public-combined"),
        ("public-combined", "tuned-combined"),
        ("public-oracle", "tuned-oracle"),
        ("tuned-combined", "tuned-oracle"),
    ]
    summary = dict(
        retrieval=retrieval,
        metrics=metrics,
        paired={
            f"{a}_to_{b}": paired(results[a], results[b])
            for a, b in contrasts
            if a in results and b in results
        },
    )
    if "tuned-combined" in results:
        rows = results["tuned-combined"]
        summary["vs_bm25"] = paired(results["public-bm25"], rows)
        # Set the screening rule on validation only. Never suppress errors
        # from the all-query headline score.
        rule = OUT / "threshold.json"
        if part == "validation":
            candidates = []
            for t in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
                m = totals(filtered(rows, ranks, t))
                candidates.append(dict(threshold=t, **m))
            eligible = [m for m in candidates if m["n"] >= len(rows) * 0.30]
            best = max(
                eligible or candidates, key=lambda m: (m["answers"] / max(1, m["n"]), m["n"])
            )
            dump(rule, dict(threshold=best["threshold"], options=candidates))
        threshold = load(rule)["threshold"]
        accepted = filtered(rows, ranks, threshold)
        summary["screening"] = dict(
            threshold=threshold, retained=totals(accepted), for_review=len(rows) - len(accepted)
        )
        for uid, r in rows.items():
            r["review"] = uid not in accepted
        print(summary["screening"])
    dump(OUT / f"{part}-metrics.json", summary)
    with (OUT / f"{part}-predictions.jsonl").open("w") as f:
        for uid in split:
            f.write(
                json.dumps(
                    dict(
                        id=uid,
                        retrieval=ranks[uid]["orders"],
                        scores={
                            k: ranks[uid]["cross_scores"][k]
                            for k in ranks[uid]["orders"]["combined"]
                        },
                        arms={name: result[uid] for name, result in results.items()},
                    ),
                    separators=(",", ":"),
                )
                + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["test", "validation"])
    p.add_argument(
        "--arms",
        nargs="+",
        default=[
            "public-bm25",
            "public-combined",
            "tuned-combined",
            "public-oracle",
            "tuned-oracle",
        ],
    )
    args = p.parse_args()
    run(args.part, args.arms)
