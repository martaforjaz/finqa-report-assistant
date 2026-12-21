"""Pair requests by the frozen reference and compute descriptive bootstrap intervals."""

import sys
import json
import hashlib
import os
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent
osplit = R.parents[1] / "split.json"
R = Path(os.getenv("FINQA_OUTPUT", R))
ids = json.loads(osplit.read_bytes())["test"]


def read(tag):
    rows = [json.loads(s) for s in (R / (tag + ".jsonl")).read_text().splitlines()]
    summary = json.loads((R / (tag + "-summary.json")).read_bytes())
    assert ids == [r["id"] for r in rows] and len(ids) == len(set(ids)) == 500
    assert (
        sum(r["correct"] for r in rows) == summary["correct"]
        and not summary["fallback"]
    )
    assert np.isclose(summary["p95_ms"], np.percentile([r["ms"] for r in rows], 95))
    return rows, summary


def digest(s):
    return hashlib.sha256(s).hexdigest()


a, sa = read(sys.argv[1] if len(sys.argv) > 1 else "projected")
b, sb = read(sys.argv[2] if len(sys.argv) > 2 else "trt")
same = {
    k: sum(r[k] == s[k] for r, s in zip(a, b))
    for k in ("id", "evidence", "prompt", "program", "correct")
}
assert all(same[k] == 500 for k in ("id", "evidence", "prompt"))
f = {
    k: sum(bool(x["correct"]) == u and bool(y["correct"]) == v for x, y in zip(a, b))
    for k, u, v in [
        ("both_correct", True, True),
        ("gained", False, True),
        ("lost", True, False),
        ("both_wrong", False, False),
    ]
}
assert f["gained"] - f["lost"] == sb["correct"] - sa["correct"]
ta, tb = (np.array([r["ms"] for r in rows]) for rows in (a, b))
rng = np.random.default_rng(319)
draws = []
for _ in range(20):
    sel = rng.integers(0, 500, (500, 500))
    draws.extend(
        np.percentile(tb[sel], 95, axis=1) - np.percentile(ta[sel], 95, axis=1)
    )
diff = dict(
    p95_ms=sb["p95_ms"] - sa["p95_ms"],
    p95_change_pct=100 * (sb["p95_ms"] / sa["p95_ms"] - 1),
    p95_delta_paired_ci95_ms=list(np.percentile(draws, [2.5, 97.5])),
    faster=sum(int(x < y) for x, y in zip(tb, ta)),
    peak_above_idle_mib=sb["peak_above_idle_mib"] - sa["peak_above_idle_mib"],
    memory_change_pct=100 * (sb["peak_above_idle_mib"] / sa["peak_above_idle_mib"] - 1),
)
data = dict(
    dataset="MultiHiertt",
    split_sha256=digest(osplit.read_bytes()),
    same=same,
    outcomes=f,
    current=sa,
    trt_llm=sb,
    change=diff,
)
(R / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
print(json.dumps(data, indent=2))
