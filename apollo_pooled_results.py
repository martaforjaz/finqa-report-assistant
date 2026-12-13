"""Combine the two locked, non-overlapping cohorts from question-level outcomes."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median, quantiles

import numpy as np

ROOT = Path(__file__).resolve().parent / "apollo-augmentation"
COHORTS = (("new-multistep.json", "external-multistep"),
           ("new-confirmation.json", "external-confirmation"))
METRICS = ("any_equivalent_candidate", "top_k_equivalent_candidate", "execution_correct",
           "execution_and_formula_correct", "greedy_execution_and_formula_correct")


def load_cohort(manifest, directory):
    ids = json.loads((ROOT / manifest).read_text(encoding="utf8"))["test"]
    rows = [json.loads(line) for line in (ROOT / directory / "predictions.jsonl").read_text(encoding="utf8").splitlines()]
    summary = json.loads((ROOT / directory / "summary.json").read_text(encoding="utf8"))
    assert len(ids) == len(set(ids)) == summary["question_count"]
    paired = {key: {} for key in ids}
    matched_budget = dict.fromkeys(ids, 10)
    for row in rows:
        key = row["id"]
        matched_budget[key] = min(matched_budget[key], row["candidate_count"])
        arm = row["variant"]
        assert arm not in paired[row["id"]]
        assert row["reference_steps"] >= 2 and len(row["trials_ms"]) == 3
        assert min(row["trials_ms"]) > 0
        assert row["execution_and_formula_correct"] <= row["execution_correct"]
        assert row["execution_and_formula_correct"] <= row["top_k_equivalent_candidate"] <= row["any_equivalent_candidate"]
        paired[row["id"]][arm] = row
    for key in ids:
        a, b = (paired[key][arm] for arm in ("current", "augmented"))
        assert a["reference_steps"] == b["reference_steps"]
        assert a["eligible_top_k"] == b["eligible_top_k"] == matched_budget[key]
    for arm in summary["variants"]:
        totals = summary["variants"][arm]
        for metric in METRICS:
            assert sum(paired[key][arm][metric] for key in ids) == totals[metric]
        latency = [median(paired[key][arm]["trials_ms"]) for key in ids]
        assert abs(quantiles(latency, n=100, method="inclusive")[94] - totals["p95_ms"]) < 1e-6
    return paired, summary


def paired_differences(cohorts, before, after, total):
    comparisons = {}
    rng = np.random.default_rng(93156)
    for metric in METRICS:
        changes = np.zeros(50000, dtype=int)
        gained = lost = 0
        for rows, _ in cohorts:
            differences = [int(v[after][metric]) - int(v[before][metric]) for v in rows.values()]
            n = len(differences)
            a, b = differences.count(1), differences.count(-1)
            gained += a
            lost += b
            # One question per table. Resample tables within each pre-locked cohort.
            draws = rng.multinomial(n, np.array([a, b, n-a-b]) / n, size=len(changes))
            changes += draws[:, 0] - draws[:, 1]
        comparisons[metric] = dict(gained=gained, lost=lost,
            change_pp=100*(gained-lost)/total,
            ci95_pp=np.percentile(100*changes/total, [2.5,97.5]).tolist())
    return comparisons


def summarize():
    cohorts = [load_cohort(*cohort) for cohort in COHORTS]
    pooled = {}
    used_tables = set()
    for rows, summary in cohorts:
        tables = {k.rsplit("/", 1)[0] for k in rows}
        assert not (used_tables & tables) and len(tables) == len(rows)
        used_tables.update(tables)
        pooled.update(rows)
    arms = list(cohorts[0][1]["variants"])
    assert all(list(s["variants"]) == arms for _, s in cohorts)
    for name in ("training_split", "verifier", *arms):
        assert len({s["file_sha256"][name] for _, s in cohorts}) == 1
    assert len({s["verifier_margin"] for _, s in cohorts}) == 1
    assert len({s["gpu"] for _, s in cohorts}) == 1
    families = json.loads((ROOT / "reference-families.json").read_text(encoding="utf8"))
    assert set(families) >= set(pooled)
    metrics, by_family = {}, {}
    for arm in arms:
        rows = [arms[arm] for arms in pooled.values()]
        counts = {metric: sum(row[metric] for row in rows) for metric in METRICS}
        counts["p95_ms"] = quantiles([median(r["trials_ms"]) for r in rows], n=100, method="inclusive")[94]
        counts["mean_candidates"] = mean(r["candidate_count"] for r in rows)
        counts["median_candidates"] = median(r["candidate_count"] for r in rows)
        counts["selected_first_program"] = sum(r["selected_rank_in_generation_order"] == 1 for r in rows)
        metrics[arm] = counts
        for group in sorted({families[r["id"]]["family"] for r in rows}):
            subset = [r for r in rows if families[r["id"]]["family"] == group]
            by_family.setdefault(group, {})[arm] = {
                "questions": len(subset), **{metric: sum(r[metric] for r in subset) for metric in METRICS}}
    comparisons = {f"augmented_minus_{arm}": paired_differences(cohorts, arm, "augmented", len(pooled))
                   for arm in arms if arm != "augmented"}
    return dict(questions=len(pooled), distinct_tables=len(used_tables),
                reference_steps=Counter(v["current"]["reference_steps"] for v in pooled.values()),
                cohorts={d:len(rows) for (_,d),(rows,_) in zip(COHORTS,cohorts)},
                variants=metrics, by_reference_family=by_family, paired=comparisons,
                gpu=cohorts[0][1]["gpu"], bootstrap_draws=50000, bootstrap_seed=93156)


if __name__ == "__main__":
    result = summarize()
    (ROOT/"pooled.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps(result, indent=2))
