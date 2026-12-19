"""Compute paired uncertainty summaries from stored timings and correctness flags."""

import json
from pathlib import Path

import numpy as np

GPU = Path(__file__).resolve().parent / "report-evaluation" / "gpu"


def interval(values):
    return [round(float(value), 3) for value in np.quantile(values, [0.025, 0.975])]


def latency(data):
    candidate = data["candidate"]
    times = np.asarray(
        [[r[name]["ms"] for r in data["requests"]] for name in ("graph", candidate)]
    )
    rng = np.random.default_rng(511)
    idx = rng.integers(0, times.shape[1], size=(5000, times.shape[1]))
    results = {}
    for q in (0.5, 0.95):
        # Same resampled requests for each implementation, quantiles computed separately.
        sampled = np.quantile(times[:, idx], q, axis=-1)
        measured = np.quantile(times, q, axis=1)
        results[f"p{int(q * 100)}"] = {
            "delta_ms": round(float(measured[1] - measured[0]), 3),
            "ci95_ms": interval(sampled[1] - sampled[0]),
        }
    results["faster"] = int((times[1] < times[0]).sum())
    return results


if __name__ == "__main__":
    online = json.loads((GPU / "online.json").read_bytes())
    output = {"online": latency(online)}
    text = json.dumps(output, indent=2, sort_keys=True) + "\n"
    (GPU / "paired.json").write_text(text, encoding="utf8")
    print(text)
