"""Recheck stored records without loading any model, data or GPU libraries."""

from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def percentile(values, p):
    x = sorted(values)
    pos = p * (len(x) - 1)
    left = math.floor(pos)
    return x[left] + (pos - left) * (x[math.ceil(pos)] - x[left])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify():
    split = read("../../split.json")
    ids = split["test"]
    require(len(ids) == len(set(ids)) == 500, "Invalid test set")
    require(set(ids).isdisjoint(split["validation"]), "Validation leak")
    report = read("comparison.json")
    reference = read("../online.json")["requests"]
    require([x["id"] for x in reference] == ids, "Wrong reference IDs")
    vocab = read("service/vocabulary.json")
    require(
        len(vocab) == len(set(vocab)) == 2709 and {151643, 151645}.issubset(vocab),
        "Wrong vocabulary",
    )
    runs = {}
    for name in ["projected", "trt", "reference-during-setup"]:
        rows = [
            json.loads(line)
            for line in (ROOT / (name + ".jsonl")).read_text().splitlines()
        ]
        summary = read(name + "-summary.json")
        warmup = read(name + "-validation.json")
        require(
            [r["id"] for r in warmup] == split["validation"][:5], "Unexpected warm-up"
        )
        require(
            [r["id"] for r in rows] == ids and summary["n"] == len(ids),
            name + " ID mismatch",
        )
        for flag in ("correct", "invalid", "fallback", "review"):
            require(sum(r[flag] for r in rows) == summary[flag], name + " " + flag)
        require(
            summary["fallback"] == 0
            and all(0 < r["generation_ms"] <= r["ms"] for r in rows),
            "Check timing boundaries",
        )
        for p in (50, 95):
            for k in ("ms", "generation_ms"):
                actual = percentile([r[k] for r in rows], p / 100)
                require(
                    math.isclose(actual, summary[f"p{p}_{k}"], abs_tol=1e-6),
                    name + " p" + str(p),
                )
        require(
            summary["samples"] > 500
            and summary["peak_mib"] >= max(r["memory_mib"] for r in rows),
            "Invalid memory samples",
        )
        require(
            math.isclose(
                summary["peak_mib"] - summary["base_mib"],
                summary["peak_above_idle_mib"],
            ),
            "Wrong VRAM delta",
        )
        if name == "trt":
            require(
                all(0 < r["server_ms"] <= r["generation_ms"] + 1 for r in rows),
                "Server timing mismatch",
            )
            require(report["trt_llm"] == summary, "TRT summary mismatch")
        elif name == "projected":
            require(report["current"] == summary, "Reference summary mismatch")
        runs[name] = rows
    a, b, first = runs.values()
    for k in ("id", "prompt", "evidence", "program", "correct"):
        n = sum(r[k] == s[k] for r, s in zip(a, b))
        require(n == report["same"][k], "Paired mismatch for " + k)
        if k in ("id", "prompt", "evidence"):
            require(
                n == 500 and all(r[k] == s[k] for r, s in zip(a, first)),
                "Inputs changed",
            )
    gains = sum(y["correct"] and not x["correct"] for x, y in zip(a, b))
    losses = sum(x["correct"] and not y["correct"] for x, y in zip(a, b))
    require(
        gains == report["outcomes"]["gained"] and losses == report["outcomes"]["lost"],
        "Gains or losses incorrect",
    )
    require(
        sum(y["ms"] < x["ms"] for x, y in zip(a, b)) == report["change"]["faster"],
        "Paired times incorrect",
    )
    print(
        "Verified all 500 paired IDs, prompts, sources, flags, timing quantiles and memory fields."
    )
    print(
        "Initial vs clean reference program matches",
        sum(r["program"] == s["program"] for r, s in zip(first, a)),
    )
    print(
        "Reference vs TRT confirmed answers",
        sum(r["correct"] for r in a),
        sum(r["correct"] for r in b),
    )
    print("TRT gained", gains, "lost", losses)


if __name__ == "__main__":
    verify()
