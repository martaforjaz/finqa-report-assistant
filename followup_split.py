"""Lock a second paired evaluation before inference, without changing the original split."""

import random
import re
from collections import Counter
from hashlib import sha256

from report_index import items
from report_split import (
    CACHE,
    OUT,
    SOURCE_HASHES,
    assess,
    documents,
    dump,
    earlier_work,
    fingerprints,
    load,
    source_records,
    text_key,
)

HERE = OUT / "evidence-followup"


def build():
    known = items()
    first = load(OUT / "split.json")
    train = set(first["train"])
    assert set(known) == train.union(first["test"], first["validation"])
    seen = {x["context"] for x in known.values()}
    questions, prior = earlier_work()
    questions.update(text_key(x["question"]) for x in known.values())
    marks = {}
    trained = set()
    candidates = []
    for raw in source_records():
        key = sha256("\n".join(raw["tables"]).encode()).hexdigest()[:24]
        if key not in marks:
            rows = (
                re.sub("<[^>]+>", " ", r)
                for t in raw["tables"]
                for r in t.split("</tr>")
            )
            marks[key] = fingerprints(rows, raw["paragraphs"]) | {
                ("table", sha256(t.encode()).hexdigest())
                for t in raw["tables"]
                if len(t) > 200
            }
        if raw["uid"] in train:
            trained.update(marks[key])
        if key in seen or text_key(raw["qa"]["question"]) in questions:
            continue
        entry = assess(raw)
        if entry and entry["family"]:
            candidates.append(
                dict(**entry, docs=documents(raw), id=raw["uid"], context=key)
            )

    rng = random.Random(61987)
    rng.shuffle(candidates)
    candidates.sort(key=lambda row: bool(marks[row["context"]] & prior))
    selected = []
    blocked = set(trained)
    for x in candidates:
        k, q = x["context"], text_key(x["question"])
        if k in seen or marks[k] & blocked or q in questions:
            continue
        x["prior_material"] = bool(marks[k] & prior)
        selected.append(x)
        seen.add(k)
        questions.add(q)
        blocked.update(marks[k])
    rng.shuffle(selected)
    manifest = {
        "seed": 61987,
        "source_hashes": SOURCE_HASHES,
        "rows": [
            {k: row[k] for k in ("id", "context", "family", "prior_material")}
            for row in selected
        ],
    }
    HERE.mkdir(parents=True, exist_ok=True)
    frozen = HERE / "cohort.json"
    if frozen.exists() and manifest != load(frozen):
        raise ValueError("Existing cohort differs")
    dump(frozen, manifest)
    dump(CACHE / "followup-data.json", selected)
    print(
        len(selected),
        Counter(x["family"] for x in selected),
        Counter(x["prior_material"] for x in selected),
    )


if __name__ == "__main__":
    build()
