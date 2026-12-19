"""CPU recheck of archived predictions against the two source files, no model or ML libraries."""

import hashlib
import json
from collections import Counter
from pathlib import Path

from report_verify import review, verify

OUT = Path(__file__).resolve().parent / "report-evaluation"
CACHE = OUT.parent.parent / "tmp"


def load(path):
    return json.loads(path.read_bytes())


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    split = load(OUT / "split.json")
    references = {}
    for name, digest in split["source_hashes"].items():
        raw = (CACHE / f"multihiertt-{name}.json").read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, name)
        for x in json.loads(raw):
            if x["uid"] in split["metadata"]:
                references[x["uid"]] = x
    minimum = load(OUT / "threshold.json")["threshold"]
    for part in ("validation", "test"):
        metrics = load(OUT / f"{part}-metrics.json")
        rows = [
            json.loads(line)
            for line in (OUT / f"{part}-predictions.jsonl").read_text().splitlines()
        ]
        require([r["id"] for r in rows] == split[part], part)
        totals = Counter()
        retained = []
        coverage = {n: [] for n in metrics["retrieval"]}
        for row in rows:
            uid = row["id"]
            ref = references[uid]
            qa = ref["qa"]
            gold = set(qa["table_evidence"]) | {f"p{i}" for i in qa["text_evidence"]}
            docs = dict(ref["table_description"])
            docs.update({f"p{i}": v for i, v in enumerate(ref["paragraphs"])})
            for name, sources in row["retrieval"].items():
                require(len(sources) == len(set(sources)) <= 8 and set(sources) <= docs.keys(), uid)
                coverage[name].append(len(gold.intersection(sources)) / len(gold))
            for name, result in row["arms"].items():
                arm = name.split("-")[-1]
                keys = sorted(gold) if arm == "oracle" else row["retrieval"][arm]
                require(result["sources"] == keys, uid)
                trace = verify(result["program"], {k: docs[k] for k in keys})
                require(
                    trace["citations"] == result["citations"] and trace["flags"] == result["flags"],
                    uid,
                )
                ok = trace["value"] == round(qa["answer"], 5)
                require(ok == result["correct"], uid)
                totals[name] += int(ok)
                if name == "tuned-combined":
                    flag = review(trace, row["scores"], minimum)
                    require(flag == result["review"], uid)
                    if not flag:
                        retained.append(ok)
        for name, ratios in coverage.items():
            counts = metrics["retrieval"][name]
            require(counts["all_sources"] == ratios.count(1), name)
            require(abs(counts["macro_recall"] - sum(ratios) / len(rows)) < 0.000006, name)
        for name, result in metrics["metrics"].items():
            require(totals[name] == result["answers"], name)
        screen = metrics["screening"]["retained"]
        require((sum(retained), len(retained)) == (screen["answers"], screen["n"]), part)
        print(part, len(rows), dict(totals), "accepted", sum(retained), "/", len(retained))


if __name__ == "__main__":
    main()
