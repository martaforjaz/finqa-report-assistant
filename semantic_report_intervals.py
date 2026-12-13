"""Paired question-accuracy differences with a percentile bootstrap over whole reports."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def cluster_intervals(rows, seed=73189, repetitions=50000, arms=("base", "numeric", "semantic"),
                      metrics=("execution_correct", "execution_and_formula_correct")):
    by_id = {}
    for row in rows:
        assert row["report"] == row["id"].rsplit("/", 1)[0]
        variant = by_id.setdefault(row["id"], {})
        assert row["variant"] not in variant
        assert all(isinstance(row[m], bool) for m in metrics)
        variant[row["variant"]] = [int(row[m]) for m in metrics]
    assert all(set(variants) == set(arms) for variants in by_id.values())
    cluster_names = sorted({key.rsplit("/", 1)[0] for key in by_id})
    positions = {name: i for i, name in enumerate(cluster_names)}
    observations = np.zeros((len(positions), len(arms), len(metrics)), dtype=int)
    sizes = np.zeros(len(positions), dtype=int)
    for key,variants in by_id.items():
        j = positions[key.rsplit("/", 1)[0]]
        sizes[j] += 1
        for a, name in enumerate(arms):
            observations[j, a] += variants[name]
    # Each resampled unit is a full issuer/year. Weight each question equally.
    rng = np.random.default_rng(seed)
    k = len(positions)
    weights = rng.multinomial(k, np.full(k, 1/k), repetitions)
    denominators = weights @ sizes
    differences = {}
    for a,b in itertools.combinations(range(len(arms)), 2):
        summed = observations[:, b] - observations[:, a]
        changes = 100 * (weights @ summed) / denominators[:, None]
        intervals = np.percentile(changes, [2.5, 97.5], axis=0)
        differences[f"{arms[b]}_minus_{arms[a]}"] = {
            metric: dict(change_pp=round(float(100*summed[:,m].sum()/sizes.sum()),3),
                         ci95_pp=[round(float(v),3) for v in intervals[:,m]],
                         reports_positive=int((summed[:,m]>0).sum()),
                         reports_negative=int((summed[:,m]<0).sum()))
            for m,metric in enumerate(metrics)}
    return dict(seed=seed, repetitions=repetitions, questions=int(sizes.sum()), reports=k,
                unit="issuer/year", estimand="paired question-weighted accuracy difference in percentage points",
                comparisons=differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    path = parser.parse_args().predictions
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    result = cluster_intervals(rows)
    (path.parent/"paired-intervals.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2))
