"""Build a reproducible transfer split from MultiHiertt, without model outputs."""

import json
import random
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from diverse_sample import family
from grounded_tatqa_split import DATA, eval_program, program_tokenization, text_key

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / "tmp"
OUT = ROOT / "report-evaluation"
SOURCE_HASHES = {
    "train": "dc17d75b5b3d155a44522bf8f9c2660afea60c7f5cf55048ccf0f927332f99c7",
    "dev": "0100d9d6832901d0c8ffa3141e548e51c98ecf3ac144407f90d8182ab3bcb0a7",
}
SEED = 35581


def load(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
    )


def fingerprints(rows, paragraphs):
    # Ignore repeated headings, reporting dates and ubiquitous boilerplate.
    marks = set()
    for row in rows:
        values = re.findall(r"\d+(?:\.\d+)?", row.replace(",", ""))
        significant = [n for n in values if len(n) >= 3 and not re.fullmatch(r"(19|20)\d\d", n)]
        if len(significant) >= 3:
            marks.add(("row", *significant))
    for text in paragraphs:
        if len(text) >= 100 and len(re.findall(r"\d{3,}", text)) >= 3:
            marks.add(("text", text_key(text)))
    return marks


def earlier_work():
    questions, marks = set(), set()
    for part in ("train", "dev", "test"):
        for x in load(DATA / (part + ".json")):
            questions.add(text_key(x["qa"]["question"]))
            marks.update(
                fingerprints(
                    (" ".join(row) for row in x["table"][1:]), x["pre_text"] + x["post_text"]
                )
            )
    for part in ("train", "dev", "test_gold"):
        for x in load(CACHE / f"tatqa_dataset_{part}.json"):
            questions.update(text_key(q["question"]) for q in x["questions"])
            marks.update(
                fingerprints(
                    (" ".join(row) for row in x["table"]["table"][1:]),
                    [p["text"] for p in x["paragraphs"]],
                )
            )
    return questions, marks


def normalize(program):
    return re.sub(r",\s*", ", ", program.strip())


def source_records():
    for part, digest in SOURCE_HASHES.items():
        data = (CACHE / f"multihiertt-{part}.json").read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected revision of {part}")
        for x in json.loads(data):
            x["part"] = part
            yield x


def documents(x):
    return {**x["table_description"], **{f"p{i}": v for i, v in enumerate(x["paragraphs"])}}


def assess(x):
    q = x["qa"]
    program = normalize(q["program"])
    if not program or not isinstance(q["answer"], (int, float)):
        return None
    tokens = program_tokenization(program)
    bad, result = eval_program(tokens, [])
    if bad or not isinstance(result, (int, float)) or round(q["answer"], 5) != result:
        return None
    evidence = sorted(set(q["table_evidence"]) | {f"p{i}" for i in q["text_evidence"]})
    if not evidence or not set(evidence).issubset(documents(x)):
        return None
    return dict(
        question=q["question"],
        program=program,
        answer=result,
        evidence=evidence,
        family=family(program, q["question"]),
        part=x["part"],
    )


def main():
    prior_questions, prior_marks = earlier_work()
    groups, group_marks, eligible = defaultdict(list), {}, {}
    excluded = Counter()
    for x in source_records():
        key = sha256("\n".join(x["tables"]).encode()).hexdigest()[:24]
        if key not in group_marks:
            rows = (re.sub("<[^>]+>", " ", r) for t in x["tables"] for r in t.split("</tr>"))
            group_marks[key] = fingerprints(rows, x["paragraphs"]) | {
                ("table", sha256(t.encode()).hexdigest()) for t in x["tables"] if len(t) > 200
            }
        row = assess(x)
        if row is None:
            excluded["missing_or_inconsistent_reference"] += 1
            continue
        row["context"] = key
        groups[key].append(x["uid"])
        eligible[x["uid"]] = row

    buckets = defaultdict(list)
    development = defaultdict(list)
    for uid, row in eligible.items():
        if row["family"]:
            if (
                group_marks[row["context"]] & prior_marks
                or text_key(row["question"]) in prior_questions
            ):
                excluded["test_excluded_for_prior_content"] += 1
                development[row["family"]].append(uid)
            else:
                buckets[row["family"]].append(uid)
    print(
        "Available", len(groups), len(eligible), excluded, {k: len(v) for k, v in buckets.items()}
    )
    rng = random.Random(SEED)
    order = sorted(buckets, key=lambda f: (len(buckets[f]), f))
    for name in order:
        rng.shuffle(buckets[name])
    occupied, marks, wording = set(), set(), set()

    def draw(n):
        ids = []
        while len(ids) < n:
            before = len(ids)
            for name in order:
                while buckets[name]:
                    uid = buckets[name].pop()
                    row = eligible[uid]
                    context = row["context"]
                    question = text_key(row["question"])
                    if context in occupied or question in wording or group_marks[context] & marks:
                        continue
                    occupied.add(context)
                    marks.update(group_marks[context])
                    wording.add(question)
                    ids.append(uid)
                    break
                if len(ids) == n:
                    break
            if before == len(ids):
                raise ValueError(f"Only {before} unique examples")
        rng.shuffle(ids)
        print(len(ids), Counter(eligible[i]["family"] for i in ids))
        return ids

    test = draw(500)
    # Development can reuse previously encountered report material, but cannot
    # share any of the held-out tables, row fingerprints or question strings.
    buckets = development
    order = sorted(buckets)
    for name in order:
        rng.shuffle(buckets[name])
    validation = draw(80)
    train = [
        uid
        for k, uids in groups.items()
        if k not in occupied and not group_marks[k] & marks
        for uid in uids
        if text_key(eligible[uid]["question"]) not in wording
    ]
    print("Train", len(train), "distinct contexts", len({eligible[i]["context"] for i in train}))
    assert len(set(train + validation + test)) == len(train) + 580
    OUT.mkdir(exist_ok=True)
    manifest = dict(
        train=train,
        validation=validation,
        test=test,
        seed=SEED,
        source_hashes=SOURCE_HASHES,
        exclusions=excluded,
        metadata={
            i: {k: eligible[i][k] for k in ("family", "context", "part")} for i in validation + test
        },
    )
    dump(OUT / "split.json", manifest)
    selected = set(train + validation + test)
    with (CACHE / "report-items.jsonl").open("w", encoding="utf8") as out:
        for x in source_records():
            if x["uid"] in selected:
                out.write(
                    json.dumps(dict(id=x["uid"], docs=documents(x), **eligible[x["uid"]])) + "\n"
                )


if __name__ == "__main__":
    main()
