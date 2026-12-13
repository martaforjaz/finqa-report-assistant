"""Lock an unseen, external multi-step arithmetic test before model evaluation."""
from collections import Counter, defaultdict
import hashlib
import json
import random

from grounded_tatqa_dev import DIGEST as DEV_DIGEST, SOURCE as DEV_SOURCE, long_passages, recover_rows
from grounded_tatqa_split import (
    ALLOWED_SCALES, DATA, DIGEST as TEST_DIGEST, REVISION, ROOT, TAT_SOURCE,
    load, numeric_row_key, program_tokenization, table_key, text_key,
)

SOURCE = ROOT.parent / "tmp/tatqa_dataset_train.json"
DIGEST = "2df6e722cdbaaa37efcbfb280f5c9a15be29a6ec18f618ef936fe63cc6d07c69"
URL = f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{REVISION}/dataset_raw/tatqa_dataset_train.json"
EXPORT = ROOT.parent / "tmp/apollo-multistep-finqa.json"
MANIFEST = ROOT / "apollo-augmentation/new-multistep.json"
CONFIRM_EXPORT = ROOT.parent / "tmp/apollo-confirmation-finqa.json"
CONFIRM_MANIFEST = ROOT / "apollo-augmentation/new-confirmation.json"
FAMILIES = ROOT / "apollo-augmentation/reference-families.json"
SEED = 816193
LIMIT = 120


class Overlap:
    def __init__(self):
        self.tables = set()
        self.rows = set()
        self.passages = set()
        self.table_ids = set()
        self.question_ids = set()
        self.questions = set()

    def add_context(self, table, passages, uid=None):
        self.tables.add(table_key(table))
        self.rows.update(key for row in table[1:] if (key := numeric_row_key(row)) is not None)
        self.passages.update(long_passages(passages))
        if uid is not None:
            self.table_ids.add(uid)

    def includes_context(self, context):
        table = context["table"]["table"]
        return (
            context["table"]["uid"] in self.table_ids
            or table_key(table) in self.tables
            or any(numeric_row_key(r) in self.rows for r in table[1:])
            or bool(long_passages(p["text"] for p in context["paragraphs"]) & self.passages)
        )

    def add_tatqa(self, context):
        self.add_context(context["table"]["table"], (p["text"] for p in context["paragraphs"]),
                         context["table"]["uid"])
        self.questions.update(text_key(q["question"]) for q in context["questions"])
        self.question_ids.update(q["uid"] for q in context["questions"])

    def includes_question(self, q):
        return q["uid"] in self.question_ids or text_key(q["question"]) in self.questions


def checked_source(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected source revision for {path.name}")
    return json.loads(raw)


def previous_data():
    previous = Overlap()
    for partition in ("train", "dev", "test"):
        for item in load(DATA / f"{partition}.json"):
            previous.add_context(item["table"], item["pre_text"] + item["post_text"])
            previous.questions.add(text_key(item["qa"]["question"]))
    for path, digest in ((DEV_SOURCE, DEV_DIGEST), (TAT_SOURCE, TEST_DIGEST)):
        for context in checked_source(path, digest):
            previous.add_tatqa(context)
    return previous


def reference_family(item):
    """Mark literal arithmetic means from the annotated expression tree only."""
    tokens = program_tokenization(item["qa"]["program"])
    terms = []
    steps = [tokens[i:i+4] for i in range(0, len(tokens)-1,4)]
    def leaf_count(arg):
        if arg.startswith("#"):
            return terms[int(arg[1:])]
        return None if arg.startswith("const_") else 1
    for op, a, b, _ in steps:
        left, right = leaf_count(a), leaf_count(b)
        terms.append(left+right if op == "add(" and left and right else None)
    op, a, b, _ = steps[-1]
    total = terms[int(a[1:])] if a.startswith("#") else None
    arithmetic_mean = (op == "divide(" and total is not None and b == f"const_{total}"
                       and all(step[0] == "add(" for step in steps[:-1]))
    return dict(family="arithmetic_mean" if arithmetic_mean else "other",
                reference_steps=len(steps), evidence_rows=len(item["qa"]["gold_inds"]))


def main():
    previous = previous_data()
    contexts = checked_source(SOURCE, DIGEST)
    eligible = defaultdict(list)
    counts = Counter()
    contexts_by_id = {ctx["table"]["uid"]: ctx for ctx in contexts}
    assert len(contexts_by_id) == len(contexts)
    for context in contexts:
        duplicate = previous.includes_context(context)
        for q in context["questions"]:
            counts["release_questions"] += 1
            if (q["answer_type"] != "arithmetic" or q["answer_from"] != "table"
                    or q["scale"] not in ALLOWED_SCALES):
                continue
            counts["arithmetic_from_table_nonpercent"] += 1
            if duplicate or previous.includes_question(q):
                counts["overlap_with_finqa_or_previous_tatqa_partitions"] += 1
                continue
            try:
                item = recover_rows(context, q)
            except ValueError as exc:
                counts[str(exc)] += 1
                continue
            tokens = program_tokenization(item["qa"]["program"])
            steps = (len(tokens)-1)//4
            if steps < 2:
                counts["single_step_reference"] += 1
                continue
            counts["eligible_multistep_questions"] += 1
            eligible[item["tatqa_table_id"]].append((item, q, steps))
    counts["eligible_tables"] = len(eligible)
    tables = sorted(eligible)
    rng = random.Random(SEED)
    rng.shuffle(tables)
    selected = Overlap()
    chosen = []
    for key in tables:
        ctx = contexts_by_id[key]
        if selected.includes_context(ctx):
            continue
        options = [(item, q, n) for item, q, n in eligible[key] if not selected.includes_question(q)]
        if not options:
            continue
        item, q, n = rng.choice(sorted(options, key=lambda entry: entry[0]["id"]))
        chosen.append((item, n))
        selected.add_context(ctx["table"]["table"], (p["text"] for p in ctx["paragraphs"]), key)
        selected.question_ids.add(q["uid"])
        selected.questions.add(text_key(q["question"]))
    assert len(chosen) >= LIMIT and len(chosen) == len({x["tatqa_table_id"] for x, _ in chosen})
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    for block, meta_path, data_path in ((chosen[:LIMIT], MANIFEST, EXPORT),
                                        (chosen[LIMIT:], CONFIRM_MANIFEST, CONFIRM_EXPORT)):
        items = [item for item, _ in block]
        lengths = Counter(n for _, n in block)
        scales = Counter(item["tatqa_scale"] or "unscaled" for item in items)
        manifest = dict(source_url=URL, sha256=DIGEST, excluded_tatqa_source_hashes=[DEV_DIGEST, TEST_DIGEST],
                        seed=SEED, counts={**counts, "selected":len(items)},
                        reference_steps=dict(sorted(lengths.items())), output_scales=dict(sorted(scales.items())),
                        test=[x["id"] for x in items])
        if meta_path == CONFIRM_MANIFEST:
            manifest["after_primary_questions"] = LIMIT
        meta_path.write_text(json.dumps(manifest, indent=2)+"\n",encoding="utf8")
        data_path.write_text(json.dumps(items),encoding="utf8")
        print(meta_path.name, len(items), dict(lengths))
    family = {item["id"]: reference_family(item) for item, _ in chosen}
    FAMILIES.write_text(json.dumps(family, indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
